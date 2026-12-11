//! Inkling 2 (Thinking Machines): no RoPE; positions come from a learned relative bias per
//! head. Sliding-window layers alternate with full layers whose q/k/v inputs each attend over
//! earlier block outputs (block attention residuals); keys and values pass through short
//! convolutions (input-dependent taps in full layers) and L2 clips; per-head attention sinks,
//! sigmoid output gate, softcapped SwiGLU experts, softcapped logits.
//! Inkling 2 Loop (Mini) re-runs a middle span of layers for extra passes, each pass with its
//! own caches, its layer inputs gated with "messages" read from the previous pass.
//! Reference: transformers/models/inkling2{,_loop}/modeling_*.py; tensor names are the
//! original checkpoint's (`model.llm.*`), which transformers renames on load.
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");

const Mat = model.Mat;

const Attn = struct {
    full: bool,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    /// Keys a query sees: the window for sliding layers, the context for full ones.
    cap: usize,
    /// Relative distances with a learned bias.
    extent: usize,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wo: Mat,
    gate: Mat,
    sink: Mat,
    wr: Mat,
    q_scale: []f32,
    r_scale: []f32,
    /// [d_rel][extent]
    proj: []f32,
    /// Sliding: Conv1d taps [channels][k]. Full: static taps [k][channels] plus per-head
    /// taps from `*_dyn`.
    k_conv: []f32,
    v_conv: []f32,
    k_dyn: ?Mat,
    v_dyn: ?Mat,
};

/// Per-sequence state of a layer (one per loop pass for looped layers).
const State = struct {
    kv: kernels.KvCache,
    k_state: []f32,
    v_state: []f32,
    attn_state: []f32,
    mlp_state: []f32,
};

/// Loop message gate: (1 - tanh(forget d)) * x + tanh(gain d) * msg, d = down [rms x, rms msg].
const Gate = struct { down: Mat, forget: Mat, gain: Mat };

const Layer = struct {
    attn: Attn,
    /// Block-residual queries: one (sliding) or three (full: q, k, v inputs); none in layer 0.
    attn_q: ?[]f32,
    mlp_q: []f32,
    norm_q: []f32,
    norm_k: ?[]f32,
    norm_v: ?[]f32,
    mlp_norm: []f32,
    attn_conv: []f32,
    mlp_conv: []f32,
    states: []State,
    /// Looped layers: q, k, v and mlp message gates.
    gates: ?[4]Gate,
    router: Mat,
    bias: ?[]f32,
    boundary: bool,
};

pub const Inkling2 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    embed_norm: []f32,
    norm: []f32,
    head: Mat,
    out_q: []f32,
    router: c.Router,
    act: c.Act,
    hidden: usize,
    eps: f32,
    kn: usize,
    d_rel: usize,
    qk_clip: f32,
    rel_clip: f32,
    log_alpha: f32,
    log_floor: f32,
    final_cap: f32,
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    /// Per loop layer: (query, mlp) rows and (key, value) rows of the message queries.
    msg_q: ?[]f32,
    msg_kv: ?[]f32,
    // scratch
    h: []f32,
    blocks: []f32,
    n_blocks: usize,
    normed: []f32,
    xin: []f32,
    xq: []f32,
    xk: []f32,
    xv: []f32,
    q: []f32,
    raw: []f32,
    k: []f32,
    v: []f32,
    dyn: []f32,
    rel: []f32,
    rel_logits: []f32,
    sinks: []f32,
    att: []f32,
    gate: []f32,
    out: []f32,
    y: []f32,
    probs: []f32,
    scores: []f32,
    msgs: []f32,
    prev_blocks: []f32,
    prev_h: []f32,
    pre_h: []f32,
    cat: []f32,
    low: []f32,
    fg: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*Inkling2 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Inkling2);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        const kn = cfg.usize_("conv_kernel_size", 4);
        const d_rel = cfg.usize_("d_rel", 16);
        const window = cfg.usize_("sliding_window_size", cfg.usize_("sliding_window", 1024));
        const rel_extent = cfg.usize_("rel_extent", 1024);
        const per_block = cfg.usize_("n_layers_per_attn_res_block", 6);
        const max_ctx = m.opts.max_ctx;
        const types = cfg.strs("layer_types");
        var widest: usize = 0;
        var max_heads: usize = 0;
        var max_extent: usize = 0;
        for (0..n_layers) |i| {
            const full = if (types) |t| !std.mem.eql(u8, t[i].string, "hybrid_sliding") else (i + 1) % 6 == 0;
            const h = if (full) cfg.usize_("num_attention_heads", 48) else cfg.usize_("swa_num_attention_heads", 48);
            const hd = if (full) cfg.usize_("head_dim", 128) else cfg.usize_("swa_head_dim", 128);
            widest = @max(widest, h * hd);
            max_heads = @max(max_heads, h);
            max_extent = @max(max_extent, if (full) rel_extent else window);
        }
        const ff = cfg.usize_("moe_intermediate_size", cfg.usize_("intermediate_size", 0));
        const vocab = cfg.usize_("unpadded_vocab_size", cfg.usize_("vocab_size", 0));
        const head_t = m.info("model.llm.unembed.weight") orelse return error.MissingTensor;
        var head = try m.mat("model.llm.unembed.weight");
        head.rows = @min(vocab, @as(usize, @intCast(head_t.rows())));
        const max_blocks = n_layers / per_block + 2;
        const loop = cfg.obj("loop_config");
        const loop_start = if (loop) |lc| lc.usize_("core_start", 0) else cfg.usize_("loop_layer_index_start", 0);
        const loop_end = if (loop) |lc| lc.usize_("core_end", 0) else cfg.usize_("loop_layer_index_end", 0);
        const passes = if (loop_end > loop_start) (if (loop) |lc| lc.usize_("num_passes", 1) else cfg.usize_("loop_num_passes", 1)) else 1;
        const rank = if (loop) |lc| lc.usize_("gate_rank", 64) else cfg.usize_("loop_gate_rank", 64);
        if (loop_end > loop_start and (loop_start == 0 or loop_start % per_block != 0)) return error.UnsupportedModel;
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.llm.embed.weight"),
            .embed_norm = try m.vec("model.llm.embed_norm.weight"),
            .norm = try m.vec("model.llm.norm.weight"),
            .head = head,
            .out_q = try m.vec("model.llm.attn_res.output_query"),
            .router = .{ .top_k = cfg.usize_("num_experts_per_tok", 8), .scaling = @floatCast(cfg.float("route_scale", cfg.float("routed_scaling_factor", 8))) },
            .act = .{ .softcapped_swiglu = .{ .gate = @floatCast(cfg.float("mlp_gate_softcap", 4)), .up = @floatCast(cfg.float("mlp_up_softcap", 25)) } },
            .hidden = hidden,
            .eps = eps,
            .kn = kn,
            .d_rel = d_rel,
            .qk_clip = @floatCast(cfg.float("qk_l2_clip_threshold", 22.627416997969522)),
            .rel_clip = @floatCast(cfg.float("rel_l2_clip_threshold", 8)),
            .log_alpha = @floatCast(cfg.float("log_scaling_alpha", 0.1)),
            .log_floor = @floatCast(cfg.float("log_scaling_n_floor", 128000)),
            .final_cap = @floatCast(cfg.float("final_logit_softcapping", 30)),
            .loop_start = loop_start,
            .loop_end = loop_end,
            .passes = passes,
            .msg_q = if (passes > 1) try m.vec("model.llm.middle_cycle_cross_pass_queries") else null,
            .msg_kv = if (passes > 1) try m.vec("model.llm.middle_cycle_cross_pass_kv_queries") else null,
            .h = try gpa.alloc(f32, hidden),
            .blocks = try gpa.alloc(f32, max_blocks * hidden),
            .n_blocks = 0,
            .normed = try gpa.alloc(f32, (max_blocks + 1) * hidden),
            .xin = try gpa.alloc(f32, 3 * hidden),
            .xq = try gpa.alloc(f32, hidden),
            .xk = try gpa.alloc(f32, hidden),
            .xv = try gpa.alloc(f32, hidden),
            .q = try gpa.alloc(f32, widest),
            .raw = try gpa.alloc(f32, widest),
            .k = try gpa.alloc(f32, widest),
            .v = try gpa.alloc(f32, widest),
            .dyn = try gpa.alloc(f32, max_heads * kn),
            .rel = try gpa.alloc(f32, max_heads * d_rel),
            .rel_logits = try gpa.alloc(f32, max_heads * max_extent),
            .sinks = try gpa.alloc(f32, max_heads),
            .att = try gpa.alloc(f32, widest),
            .gate = try gpa.alloc(f32, widest),
            .out = try gpa.alloc(f32, hidden),
            .y = try gpa.alloc(f32, hidden),
            .probs = try gpa.alloc(f32, n_expert),
            .scores = try gpa.alloc(f32, max_heads * (max_ctx + 1)),
            .msgs = try gpa.alloc(f32, 4 * hidden),
            .prev_blocks = try gpa.alloc(f32, max_blocks * hidden),
            .prev_h = try gpa.alloc(f32, hidden),
            .pre_h = try gpa.alloc(f32, hidden),
            .cat = try gpa.alloc(f32, 2 * hidden),
            .low = try gpa.alloc(f32, rank),
            .fg = try gpa.alloc(f32, 2 * hidden),
            .s = try .init(gpa, ff, hidden),
        };
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const full = if (types) |t| !std.mem.eql(u8, t[i].string, "hybrid_sliding") else (i + 1) % 6 == 0;
            var pb: [64]u8 = undefined;
            const pre = c.name(&pb, "model.llm.layers.{d}", i);
            const looped = passes > 1 and i >= loop_start and i < loop_end;
            const attn = try self.attention(m, pre, full, if (full) rel_extent else window, if (full) max_ctx else @min(window, max_ctx));
            const states = try gpa.alloc(State, if (looped) passes else 1);
            const kvd = attn.n_kv * attn.hd;
            for (states) |*st| st.* = .{
                .kv = try .init(gpa, attn.cap, kvd, kvd),
                .k_state = try gpa.alloc(f32, (kn - 1) * kvd),
                .v_state = try gpa.alloc(f32, (kn - 1) * kvd),
                .attn_state = try gpa.alloc(f32, (kn - 1) * hidden),
                .mlp_state = try gpa.alloc(f32, (kn - 1) * hidden),
            };
            var gates: ?[4]Gate = null;
            if (looped) {
                var gs: [4]Gate = undefined;
                for (&gs, [_][]const u8{ "attn", "k", "v", "mlp" }) |*g, nm| g.* = .{
                    .down = try m.mat(try std.fmt.bufPrint(&b, "{s}.controllers.{s}.down_weight", .{ pre, nm })),
                    .forget = try m.mat(try std.fmt.bufPrint(&b, "{s}.controllers.{s}.forget_weight", .{ pre, nm })),
                    .gain = try m.mat(try std.fmt.bufPrint(&b, "{s}.controllers.{s}.gain_weight", .{ pre, nm })),
                };
                gates = gs;
            }
            l.* = .{
                .attn = attn,
                .attn_q = if (i == 0) null else try m.vec(c.name(&b, "model.llm.attn_res.attn_queries.{d}", i - 1)),
                .mlp_q = try m.vec(c.name(&b, "model.llm.attn_res.mlp_queries.{d}", i)),
                .norm_q = try m.vec(try std.fmt.bufPrint(&b, "{s}.{s}.weight", .{ pre, if (full) "q_input_norm" else "attn_norm" })),
                .norm_k = if (full) try m.vec(try std.fmt.bufPrint(&b, "{s}.k_input_norm.weight", .{pre})) else null,
                .norm_v = if (full) try m.vec(try std.fmt.bufPrint(&b, "{s}.v_input_norm.weight", .{pre})) else null,
                .mlp_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.mlp_norm.weight", .{pre})),
                .attn_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn_sconv.weight", .{pre})),
                .mlp_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.mlp_sconv.weight", .{pre})),
                .states = states,
                .gates = gates,
                .router = try m.mat(try std.fmt.bufPrint(&b, "{s}.mlp.gate.weight", .{pre})),
                .bias = try m.optVec(try std.fmt.bufPrint(&b, "{s}.mlp.gate.bias", .{pre})),
                .boundary = i % per_block == 0,
            };
            experts[i] = try c.fusedExpertLayer(
                m,
                n_expert,
                try std.fmt.bufPrint(&b, "{s}.mlp.experts.w13_weight", .{pre}),
                try std.fmt.bufPrint(&b2, "{s}.mlp.experts.w2_weight", .{pre}),
                true,
            );
            experts[i].?.router = .{ .w = l.router, .score = .sigmoid, .bias = l.bias };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    fn attention(self: *Inkling2, m: *c.Model, pre: []const u8, full: bool, extent: usize, cap: usize) !Attn {
        _ = self;
        const cfg = m.cfg;
        const n_head = if (full) cfg.usize_("num_attention_heads", 48) else cfg.usize_("swa_num_attention_heads", 48);
        const n_kv = if (full) cfg.usize_("num_key_value_heads", 8) else cfg.usize_("swa_num_key_value_heads", 8);
        const hd = if (full) cfg.usize_("head_dim", 128) else cfg.usize_("swa_head_dim", 128);
        var b: [160]u8 = undefined;
        const conv = if (full) "static_w" else "weight";
        return .{
            .full = full,
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .cap = cap,
            .extent = extent,
            .wq = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wq_du.weight", .{pre})),
            .wk = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wk_dv.weight", .{pre})),
            .wv = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wv_dv.weight", .{pre})),
            .wo = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wo_ud.weight", .{pre})),
            .gate = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.gate_attn.weight", .{pre})),
            .sink = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.attn_sink_proj.weight", .{pre})),
            .wr = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wr_du.weight", .{pre})),
            .q_scale = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.q_l2_clip.scale", .{pre})),
            .r_scale = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.rel_l2_clip.scale", .{pre})),
            .proj = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.rel_logits_proj.proj", .{pre})),
            .k_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.k_sconv.{s}", .{ pre, conv })),
            .v_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.v_sconv.{s}", .{ pre, conv })),
            .k_dyn = if (full) try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.k_sconv.weight_proj", .{pre})) else null,
            .v_dyn = if (full) try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.v_sconv.weight_proj", .{pre})) else null,
        };
    }

    /// Convolution states start empty for a new sequence.
    pub fn reset(self: *Inkling2) void {
        for (self.layers) |*l| for (l.states) |st| {
            @memset(st.attn_state, 0);
            @memset(st.mlp_state, 0);
            @memset(st.k_state, 0);
            @memset(st.v_state, 0);
        };
    }

    /// x * min(thr / (|x| + 1e-6), 1)
    fn clip(x: []f32, thr: f32) void {
        const n = @sqrt(simd.sumSquares(x));
        simd.scale(x, @min(thr / (n + 1e-6), 1));
    }

    fn logScale(self: *Inkling2, pos: usize) f32 {
        const r = @as(f32, @floatFromInt(pos + 1)) / self.log_floor;
        return 1 + self.log_alpha * @log(@max(r, 1));
    }

    /// Softmax attention of one query over the block outputs so far plus `partial`, with
    /// RMS-normalized states as both keys and values.
    fn blockResidual(self: *Inkling2, query: []const f32, partial: []const f32, out: []f32) void {
        self.attnRes(self.blocks, self.n_blocks, query, partial, out);
    }

    fn attnRes(self: *Inkling2, blocks: []const f32, nb: usize, query: []const f32, partial: []const f32, out: []f32) void {
        const hd = self.hidden;
        const n = nb + 1;
        var w: [64]f32 = undefined;
        const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (0..n) |i| {
            const src = if (i < nb) blocks[i * hd ..][0..hd] else partial;
            const dst = self.normed[i * hd ..][0..hd];
            kernels.rmsnorm(dst, src, null, 1e-6);
            w[i] = simd.dot(query, dst) * sc;
        }
        kernels.softmax(w[0..n]);
        @memset(out, 0);
        for (0..n) |i| simd.axpy(out, w[i], self.normed[i * hd ..][0..hd]);
    }

    /// (conv(x) + x) / sqrt(k + 1)
    fn shortConv(self: *Inkling2, x: []const f32, w: []const f32, state: []f32, out: []f32) void {
        kernels.causalConv(x, state, w, self.kn, out);
        const r = 1.0 / @sqrt(@as(f32, @floatFromInt(self.kn + 1)));
        for (out[0..x.len], x) |*o, v| o.* = (o.* + v) * r;
    }

    /// Input-dependent taps: tap j (on x[t-j]) = static[j][ch] + dyn[head][j];
    /// (sum + x) / sqrt(2k + 1).
    fn dynConv(self: *Inkling2, x: []const f32, static: []const f32, dyn: []const f32, hd: usize, state: []f32, out: []f32) void {
        const kn = self.kn;
        const n = x.len;
        const r = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * kn + 1)));
        for (0..n) |ch| {
            const head = ch / hd;
            var acc = (static[ch] + dyn[head * kn]) * x[ch];
            for (1..kn) |j| acc += (static[j * n + ch] + dyn[head * kn + j]) * state[(kn - 1 - j) * n + ch];
            out[ch] = (acc + x[ch]) * r;
        }
        kernels.pushConvState(state, x, kn);
    }

    fn msgGate(self: *Inkling2, g: Gate, x: []f32, msg: []const f32) void {
        const hd = self.hidden;
        kernels.rmsnorm(self.cat[0..hd], x, null, self.eps);
        kernels.rmsnorm(self.cat[hd..], msg, null, self.eps);
        model.matvec(g.down, self.cat, self.low);
        const f = self.fg[0..hd];
        const gn = self.fg[hd..];
        model.project(&.{ .{ .w = g.forget, .x = self.low, .y = f }, .{ .w = g.gain, .x = self.low, .y = gn } });
        for (x, msg, f, gn) |*v, mv, fv, gv| v.* = (1 - std.math.tanh(fv)) * v.* + std.math.tanh(gv) * mv;
    }

    const HeadCtx = struct { self: *Inkling2, a: *const Attn, st: *const State, pos: usize };

    fn heads(cx: HeadCtx, hs: usize, he: usize) void {
        const s = cx.self;
        const a = cx.a;
        const hd = a.hd;
        const pos = cx.pos;
        const first = if (a.full) 0 else (pos + 1) -| a.cap;
        const n = pos + 1 - first;
        const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (hs..he) |h| {
            const kvh = h / (a.n_head / a.n_kv);
            const q = s.q[h * hd ..][0..hd];
            const w = s.scores[h * (s.m.opts.max_ctx + 1) ..][0 .. n + 1];
            for (0..n) |i| {
                const t = first + i;
                const d = pos - t;
                const bias = if (d < a.extent) s.rel_logits[h * a.extent + d] else 0;
                w[i] = simd.dot(q, cx.st.kv.kAt(t)[kvh * hd ..][0..hd]) * sc + bias;
            }
            w[n] = s.sinks[h];
            kernels.softmax(w);
            const o = s.att[h * hd ..][0..hd];
            @memset(o, 0);
            for (0..n) |i| simd.axpy(o, w[i], cx.st.kv.vAt(first + i)[kvh * hd ..][0..hd]);
        }
    }

    fn attend(self: *Inkling2, a: *const Attn, st: *const State, pos: usize) void {
        const hd = a.hd;
        const qd = a.n_head * hd;
        const kvd = a.n_kv * hd;
        const log_s = if (a.full) self.logScale(pos) else 1;
        // Every projection of the query input in one call: queries, relative positions, sinks, gate.
        const q = self.q[0..qd];
        const dr = self.d_rel;
        const rel = self.rel[0 .. a.n_head * dr];
        model.project(&.{
            .{ .w = a.wq, .x = self.xq, .y = q },
            .{ .w = a.wr, .x = self.xq, .y = rel },
            .{ .w = a.sink, .x = self.xq, .y = self.sinks[0..a.n_head] },
            .{ .w = a.gate, .x = self.xq, .y = self.gate[0..qd] },
        });
        // Queries: per-head scale, L2 clip, log scaling in full layers.
        for (0..a.n_head) |h| {
            const qh = q[h * hd ..][0..hd];
            for (qh, a.q_scale[h * hd ..][0..hd]) |*v, g| v.* *= g;
            clip(qh, self.qk_clip);
            simd.scale(qh, log_s);
        }
        // Keys and values: projection, short convolution, then clip / RMS norm per head.
        const k = self.k[0..kvd];
        const v = self.v[0..kvd];
        model.matvec(a.wk, self.xk, self.raw[0..kvd]);
        if (a.k_dyn) |dw| {
            model.matvec(dw, self.xk, self.dyn[0 .. a.n_kv * self.kn]);
            self.dynConv(self.raw[0..kvd], a.k_conv, self.dyn, hd, st.k_state, k);
        } else self.shortConv(self.raw[0..kvd], a.k_conv, st.k_state, k);
        model.matvec(a.wv, self.xv, self.raw[0..kvd]);
        if (a.v_dyn) |dw| {
            model.matvec(dw, self.xv, self.dyn[0 .. a.n_kv * self.kn]);
            self.dynConv(self.raw[0..kvd], a.v_conv, self.dyn, hd, st.v_state, v);
        } else self.shortConv(self.raw[0..kvd], a.v_conv, st.v_state, v);
        for (0..a.n_kv) |h| {
            clip(k[h * hd ..][0..hd], self.qk_clip);
            kernels.rmsnorm(v[h * hd ..][0..hd], v[h * hd ..][0..hd], null, self.eps);
        }
        st.kv.store(pos, k, v);
        // Relative-position logits for distances 0..extent.
        for (0..a.n_head) |h| {
            const rh = rel[h * dr ..][0..dr];
            for (rh, a.r_scale[h * dr ..][0..dr]) |*x, g| x.* *= g;
            clip(rh, self.rel_clip);
            simd.scale(rh, log_s);
            const out = self.rel_logits[h * a.extent ..][0..a.extent];
            @memset(out, 0);
            for (rh, 0..) |x, i| simd.axpy(out, x, a.proj[i * a.extent ..][0..a.extent]);
        }
        pool.parallelFor(a.n_head, 1, HeadCtx{ .self = self, .a = a, .st = st, .pos = pos }, heads);
        for (self.att[0..qd], self.gate[0..qd]) |*o, g| o.* *= kernels.sigmoid(g);
        model.matvec(a.wo, self.att[0..qd], self.out);
    }

    /// One decoder layer on `self.h`; `msgs` (q, k, v, mlp) gate the inputs in later loop passes.
    fn layer(self: *Inkling2, li: usize, pass: usize, msgs: ?[]const f32, pos: usize) !void {
        const hd = self.hidden;
        const l = &self.layers[li];
        const a = &l.attn;
        const st = &l.states[pass];
        if (a.full) {
            for (0..3) |j| {
                const dst = self.xin[j * hd ..][0..hd];
                if (l.attn_q) |aq| self.blockResidual(aq[j * hd ..][0..hd], self.h, dst) else @memcpy(dst, self.h);
                if (msgs) |mm| self.msgGate(l.gates.?[j], dst, mm[j * hd ..][0..hd]);
            }
            kernels.rmsnorm(self.xq, self.xin[0..hd], l.norm_q, self.eps);
            kernels.rmsnorm(self.xk, self.xin[hd .. 2 * hd], l.norm_k.?, self.eps);
            kernels.rmsnorm(self.xv, self.xin[2 * hd ..], l.norm_v.?, self.eps);
        } else {
            const x = self.xin[0..hd];
            if (l.attn_q) |aq| self.blockResidual(aq, self.h, x) else @memcpy(x, self.h);
            if (msgs) |mm| {
                const outs = [_][]f32{ self.xq, self.xk, self.xv };
                for (outs, 0..) |o, j| {
                    const t = self.xin[(1 + j % 2) * hd ..][0..hd];
                    @memcpy(t, x);
                    self.msgGate(l.gates.?[j], t, mm[j * hd ..][0..hd]);
                    kernels.rmsnorm(o, t, l.norm_q, self.eps);
                }
            } else {
                kernels.rmsnorm(self.xq, x, l.norm_q, self.eps);
                @memcpy(self.xk, self.xq);
                @memcpy(self.xv, self.xq);
            }
        }
        self.attend(a, st, pos);
        self.shortConv(self.out, l.attn_conv, st.attn_state, self.y);
        // At a block boundary the layer input is saved as a block output and the
        // attention output starts the new partial block; otherwise it adds to it.
        if (l.boundary) {
            @memcpy(self.blocks[self.n_blocks * hd ..][0..hd], self.h);
            self.n_blocks += 1;
        } else simd.add(self.y, self.h);
        const z = self.xin[0..hd];
        self.blockResidual(l.mlp_q, self.y, z);
        if (msgs) |mm| self.msgGate(l.gates.?[3], z, mm[3 * hd ..][0..hd]);
        kernels.rmsnorm(self.xq, z, l.mlp_norm, self.eps);
        const lg = self.probs[0..l.router.rows];
        model.matvec(l.router, self.xq, lg);
        var ids: [64]u32 = undefined;
        var w: [64]f32 = undefined;
        self.router.route(lg, l.bias, &ids, &w);
        try c.routedExperts(self.m, li, self.xq, ids[0..self.router.top_k], w[0..self.router.top_k], self.out, self.act, self.s);
        self.shortConv(self.out, l.mlp_conv, st.mlp_state, self.h);
        simd.add(self.h, self.y);
    }

    pub fn forward(self: *Inkling2, token: u32, pos: usize, logits: []f32) !void {
        const hd = self.hidden;
        try self.emb.lookup(self.m, token, self.y);
        kernels.rmsnorm(self.h, self.y, self.embed_norm, self.eps);
        self.n_blocks = 0;
        const ls = self.loop_start;
        const le = if (self.passes > 1) self.loop_end else ls;
        for (0..ls) |li| try self.layer(li, 0, null, pos);
        @memcpy(self.pre_h, self.h);
        const pre_nb = self.n_blocks;
        for (ls..le) |li| try self.layer(li, 0, null, pos);
        for (1..self.passes) |pass| {
            // The previous pass's blocks (past the saved pre-loop state) and output.
            const prev_n = self.n_blocks - (pre_nb + 1);
            @memcpy(self.prev_blocks[0 .. prev_n * hd], self.blocks[(pre_nb + 1) * hd ..][0 .. prev_n * hd]);
            @memcpy(self.prev_h, self.h);
            @memcpy(self.h, self.pre_h);
            self.n_blocks = pre_nb;
            for (ls..le, 0..) |li, j| {
                const mq = self.msg_q.?;
                const mkv = self.msg_kv.?;
                const queries = [_][]const f32{ mq[(2 * j) * hd ..][0..hd], mkv[(2 * j) * hd ..][0..hd], mkv[(2 * j + 1) * hd ..][0..hd], mq[(2 * j + 1) * hd ..][0..hd] };
                for (queries, 0..) |q, k| self.attnRes(self.prev_blocks, prev_n, q, self.prev_h, self.msgs[k * hd ..][0..hd]);
                try self.layer(li, pass, self.msgs, pos);
            }
        }
        for (le..self.layers.len) |li| try self.layer(li, 0, null, pos);
        const z = self.xin[0..hd];
        self.blockResidual(self.out_q, self.h, z);
        kernels.rmsnorm(self.xq, z, self.norm, self.eps);
        const nv = self.head.rows;
        model.matvec(self.head, self.xq, logits[0..nv]);
        for (logits[0..nv]) |*v| v.* = self.final_cap * std.math.tanh(v.* / self.final_cap);
        @memset(logits[nv..], -std.math.inf(f32));
    }
};

//! GLM-5.3 (glm5_next, e.g. GLM-5.3-Flash): Kimi delta attention (per-channel forget gate,
//! short convolutions, sigmoid-gated output norm) in most layers, NoPE latent attention over
//! pooled-indexer picks in the rest, manifold-constrained hyper-connections around every
//! sublayer, clamped SwiGLU experts with sigmoid group-limited routing.
//! Reference: transformers/models/glm5_next/modeling_glm5_next.py (text model only).
const std = @import("std");
const c = @import("common.zig");
const dsa = @import("glm_moe_dsa.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");

const Mat = model.Mat;

const Kda = struct {
    q: Mat,
    k: Mat,
    v: Mat,
    q_conv: []f32,
    k_conv: []f32,
    v_conv: []f32,
    q_state: []f32,
    k_state: []f32,
    v_state: []f32,
    f_a: Mat,
    f_b: Mat,
    dt_bias: []f32,
    a_log: []f32,
    b: Mat,
    g_a: Mat,
    g_b: Mat,
    o_norm: []f32,
    o: Mat,
    /// Per head a head_dim x head_dim state.
    state: []f32,
};

const Layer = struct {
    attn_hc: c.Hc,
    ffn_hc: c.Hc,
    in_norm: []f32,
    post_norm: []f32,
    mixer: union(enum) { linear: Kda, dsa: dsa.Attn },
    mlp: union(enum) { dense: c.Mlp, moe: dsa.Moe },
};

pub const Glm5Next = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    hyper: c.Hyper,
    dsa: dsa.Dsa,
    router: dsa.Router,
    act: c.Act,
    eps: f32,
    nh: usize,
    dh: usize,
    kernel: usize,
    lower_bound: ?f32,
    gguf: bool,
    x: []f32,
    xn: []f32,
    out: []f32,
    shared_out: []f32,
    probs: []f32,
    raw: []f32,
    qkv: []f32,
    gate: []f32,
    low: []f32,
    low_g: []f32,
    beta: []f32,
    att: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*Glm5Next {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Glm5Next);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-5));
        const nh = cfg.usize_("linear_num_heads", 64);
        const dh = cfg.usize_("linear_head_dim", 128);
        const kernel = cfg.usize_("linear_conv_kernel_dim", 4);
        const qkv = nh * dh;
        const moe_ff = cfg.usize_("moe_intermediate_size", 0);
        const ff = @max(cfg.usize_("intermediate_size", 0), moe_ff * @max(cfg.usize_("n_shared_experts", 1), 1));
        // Multimodal checkpoints nest the text model under model.language_model.
        const lm = m.has("model.language_model.embed_tokens.weight");
        const root: []const u8 = if (lm) "model.language_model" else "model";
        var b: [192]u8 = undefined;
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, try std.fmt.bufPrint(&b, "{s}.embed_tokens.weight", .{root})),
            .head = undefined,
            .hyper = try .init(gpa, cfg.usize_("hc_mult", 4), hidden, cfg.usize_("hc_sinkhorn_iters", 20), @floatCast(cfg.float("hc_eps", 1e-6)), eps),
            .dsa = try .init(m, .{ .rope = false, .norm_eps = eps }),
            .router = .init(cfg),
            .act = .{ .clamped_silu = @floatCast(cfg.float("swiglu_limit", 10)) },
            .eps = eps,
            .nh = nh,
            .dh = dh,
            .kernel = kernel,
            .lower_bound = if (cfg.get("linear_lower_bound")) |v| (if (v == .null) null else @floatCast(cfg.float("linear_lower_bound", -5))) else -5,
            .gguf = m.idx.format == .gguf,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .probs = try gpa.alloc(f32, n_expert),
            .raw = try gpa.alloc(f32, 3 * qkv),
            .qkv = try gpa.alloc(f32, 3 * qkv),
            .gate = try gpa.alloc(f32, 2 * qkv),
            .low = try gpa.alloc(f32, dh),
            .low_g = try gpa.alloc(f32, dh),
            .beta = try gpa.alloc(f32, nh),
            .att = try gpa.alloc(f32, qkv),
            .s = try .init(gpa, ff, hidden),
        };
        var nb: [192]u8 = undefined;
        var eb: [192]u8 = undefined;
        self.head = try .init(m, try std.fmt.bufPrint(&nb, "{s}.norm.weight", .{root}), "lm_head.weight", try std.fmt.bufPrint(&eb, "{s}.embed_tokens.weight", .{root}), eps);
        const types = cfg.strs("layer_types");
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var seen_full = false;
        for (self.layers, 0..) |*l, i| {
            var pb: [96]u8 = undefined;
            const pre = try std.fmt.bufPrint(&pb, "{s}.layers.{d}", .{ root, i });
            var ab: [128]u8 = undefined;
            const attn = try std.fmt.bufPrint(&ab, "{s}.self_attn", .{pre});
            const is_linear = if (types) |t|
                std.mem.eql(u8, t[i].string, "linear_attention")
            else if (m.idx.format == .gguf)
                m.has(try std.fmt.bufPrint(&b, "{s}.q_conv1d.weight", .{attn}))
            else
                i % 4 != 3;
            const sparse = if (m.idx.format == .gguf and cfg.strs("mlp_layer_types") == null)
                m.has(try std.fmt.bufPrint(&b, "{s}.mlp.gate.weight", .{pre}))
            else
                dsa.sparseMlp(cfg, i);
            const full = if (m.idx.format == .gguf and cfg.strs("indexer_types") == null and cfg.str("index_topk_pattern") == null)
                m.has(try std.fmt.bufPrint(&b, "{s}.indexer.wq_b.weight", .{attn}))
            else
                dsa.fullIndexer(cfg, i);
            if (!is_linear and !full and !seen_full) return error.UnsupportedModel;
            if (!is_linear and full) seen_full = true;
            l.* = .{
                .attn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_attn_", .{pre})),
                .ffn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_ffn_", .{pre})),
                .in_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.input_layernorm.weight", .{pre})),
                .post_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_layernorm.weight", .{pre})),
                .mixer = if (is_linear) .{ .linear = try self.kda(m, attn) } else .{ .dsa = try self.dsa.layer(m, attn, full) },
                .mlp = if (sparse)
                    .{ .moe = try .init(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre})) }
                else
                    .{ .dense = try c.Mlp.init(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre})) },
            };
            experts[i] = if (!sparse) null else if (lm)
                try c.expertLayer(m, i, n_expert, "model.language_model.layers.{d}.mlp")
            else
                try c.expertLayer(m, i, n_expert, "model.layers.{d}.mlp");
            if (sparse) experts[i].?.router = l.mlp.moe.weights();
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    fn kda(self: *Glm5Next, m: *c.Model, pre: []const u8) !Kda {
        const gpa = m.gpa;
        const qkv = self.nh * self.dh;
        const st = (self.kernel - 1) * qkv;
        var b: [192]u8 = undefined;
        return .{
            .q = try m.mat(try std.fmt.bufPrint(&b, "{s}.q_proj.weight", .{pre})),
            .k = try m.mat(try std.fmt.bufPrint(&b, "{s}.k_proj.weight", .{pre})),
            .v = try m.mat(try std.fmt.bufPrint(&b, "{s}.v_proj.weight", .{pre})),
            .q_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.q_conv1d.weight", .{pre})),
            .k_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.k_conv1d.weight", .{pre})),
            .v_conv = try m.vec(try std.fmt.bufPrint(&b, "{s}.v_conv1d.weight", .{pre})),
            .q_state = try gpa.alloc(f32, st),
            .k_state = try gpa.alloc(f32, st),
            .v_state = try gpa.alloc(f32, st),
            .f_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.f_a_proj.weight", .{pre})),
            .f_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.f_b_proj.weight", .{pre})),
            .dt_bias = try m.vec(try std.fmt.bufPrint(&b, "{s}.dt_bias", .{pre})),
            .a_log = try m.vec(try std.fmt.bufPrint(&b, "{s}.A_log", .{pre})),
            .b = try m.mat(try std.fmt.bufPrint(&b, "{s}.b_proj.weight", .{pre})),
            .g_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.g_a_proj.weight", .{pre})),
            .g_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.g_b_proj.weight", .{pre})),
            .o_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.o_norm.weight", .{pre})),
            .o = try m.mat(try std.fmt.bufPrint(&b, "{s}.o_proj.weight", .{pre})),
            .state = try gpa.alloc(f32, self.nh * self.dh * self.dh),
        };
    }

    /// Recurrent and convolution states start empty for a new sequence.
    pub fn reset(self: *Glm5Next) void {
        for (self.layers) |*l| switch (l.mixer) {
            .linear => |*k| {
                @memset(k.state, 0);
                @memset(k.q_state, 0);
                @memset(k.k_state, 0);
                @memset(k.v_state, 0);
            },
            .dsa => {},
        };
    }

    const HeadCtx = struct { self: *Glm5Next, k: *Kda };

    fn heads(cx: HeadCtx, hs: usize, he: usize) void {
        const s = cx.self;
        const dh = s.dh;
        const qkv = s.nh * dh;
        for (hs..he) |h| {
            const q = s.qkv[h * dh ..][0..dh];
            const k = s.qkv[qkv + h * dh ..][0..dh];
            const v = s.qkv[2 * qkv + h * dh ..][0..dh];
            const decay = s.gate[h * dh ..][0..dh];
            const o = s.att[h * dh ..][0..dh];
            kernels.deltaStep(cx.k.state[h * dh * dh ..][0 .. dh * dh], q, k, v, decay, s.beta[h], o);
            // Sigmoid-gated RMSNorm with the low-rank output gate.
            kernels.rmsnorm(o, o, cx.k.o_norm, s.eps);
            for (o, s.gate[qkv + h * dh ..][0..dh]) |*a, g| a.* *= kernels.sigmoid(g);
        }
    }

    fn linear(self: *Glm5Next, k: *Kda) void {
        const dh = self.dh;
        const qkv = self.nh * dh;
        const xn = self.xn;
        const raw = self.raw;
        // Batch all 6 independent xn projections into 1 GPU submission, then both low-rank expansions into 1.
        model.project(&.{
            .{ .w = k.q, .x = xn, .y = raw[0..qkv] },
            .{ .w = k.k, .x = xn, .y = raw[qkv .. 2 * qkv] },
            .{ .w = k.v, .x = xn, .y = raw[2 * qkv ..] },
            .{ .w = k.f_a, .x = xn, .y = self.low },
            .{ .w = k.b, .x = xn, .y = self.beta },
            .{ .w = k.g_a, .x = xn, .y = self.low_g },
        });
        const f = self.gate[0..qkv];
        model.project(&.{
            .{ .w = k.f_b, .x = self.low, .y = f },
            .{ .w = k.g_b, .x = self.low_g, .y = self.gate[qkv..] },
        });
        kernels.causalConvSilu(raw[0..qkv], k.q_state, k.q_conv, self.kernel, self.qkv[0..qkv]);
        kernels.causalConvSilu(raw[qkv .. 2 * qkv], k.k_state, k.k_conv, self.kernel, self.qkv[qkv .. 2 * qkv]);
        kernels.causalConvSilu(raw[2 * qkv ..], k.v_state, k.v_conv, self.kernel, self.qkv[2 * qkv ..]);
        const qs = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        for (0..self.nh) |h| {
            const q = self.qkv[h * dh ..][0..dh];
            const kk = self.qkv[qkv + h * dh ..][0..dh];
            simd.scale(q, qs / @sqrt(simd.sumSquares(q) + 1e-6));
            simd.scale(kk, 1.0 / @sqrt(simd.sumSquares(kk) + 1e-6));
        }
        // Forget gate: per channel, safe-gated into (lower_bound, 0) or -exp(A) softplus.
        for (0..self.nh) |h| {
            const rate = if (self.gguf) -k.a_log[h] else @exp(k.a_log[h]);
            for (f[h * dh ..][0..dh], k.dt_bias[h * dh ..][0..dh]) |*g, bias| {
                const x = g.* + bias;
                const lg = if (self.lower_bound) |lb| lb * kernels.sigmoid(rate * x) else -rate * kernels.softplus(x);
                g.* = @exp(lg);
            }
        }
        for (self.beta) |*v| v.* = kernels.sigmoid(v.*);
        pool.parallelFor(self.nh, 1, HeadCtx{ .self = self, .k = k }, heads);
        model.matvec(k.o, self.att, self.out);
    }

    pub fn forward(self: *Glm5Next, token: u32, pos: usize, logits: []f32) !void {
        const hy = self.hyper;
        const n = hy.n;
        try self.emb.lookup(self.m, token, self.x);
        hy.fill(self.x);
        var post: [8]f32 = undefined;
        var comb: [64]f32 = undefined;
        for (self.layers, 0..) |*l, li| {
            hy.pre(l.attn_hc, post[0..n], comb[0 .. n * n], self.x);
            kernels.rmsnorm(self.xn, self.x, l.in_norm, self.eps);
            switch (l.mixer) {
                .linear => |*k| self.linear(k),
                .dsa => |*a| self.dsa.forward(a, self.xn, self.out, pos),
            }
            hy.post(post[0..n], comb[0 .. n * n], self.out);

            hy.pre(l.ffn_hc, post[0..n], comb[0 .. n * n], self.x);
            kernels.rmsnorm(self.xn, self.x, l.post_norm, self.eps);
            switch (l.mlp) {
                .dense => |d| d.forward(self.xn, self.out, self.act, self.s),
                .moe => |mo| try mo.forward(self.m, self.router, li, self.xn, self.out, self.shared_out, self.probs, self.act, self.act, self.s),
            }
            hy.post(post[0..n], comb[0 .. n * n], self.out);
        }
        // Hyper head: the mean of the streams.
        @memset(self.x, 0);
        for (0..n) |s| simd.axpy(self.x, 1.0 / @as(f32, @floatFromInt(n)), hy.streams[s * hy.hidden ..][0..hy.hidden]);
        self.head.logits(self.x, self.xn, logits);
    }
};

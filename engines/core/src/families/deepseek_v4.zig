//! DeepSeek V4 (V4 Flash / V4.1 Flash): MQA over a sliding window plus compressed keys
//! (compressed sparse attention with a lightning indexer, or heavily compressed attention),
//! grouped output projection, manifold-constrained hyper-connections, hash-routed MoE
//! bootstrap layers and sqrt-softplus routed experts.
//! Reference: transformers/models/deepseek_v4/modeling_deepseek_v4.py
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");
const v41 = @import("deepseek_v41.zig");

/// Learned weighted pooling of `rate` consecutive tokens into one key (with `overlap`, a
/// window of the previous and current group, each with its own half of the projections).
const Compressor = struct {
    wkv: c.Mat,
    wgate: c.Mat,
    ape: []f32,
    norm: []f32,
    rate: usize,
    overlap: bool,
    dim: usize,
    eps: f32,
    /// Projections of the last 2*rate tokens: [2*rate][proj] for kv, then gate.
    kv_hist: []f32,
    gate_hist: []f32,
    /// Compressed keys, one per completed group.
    keys: []f32,

    fn init(m: *c.Model, prefix: []const u8, rate: usize, overlap: bool, dim: usize, max_groups: usize) !Compressor {
        var b: [160]u8 = undefined;
        const width = (@as(usize, @intFromBool(overlap)) + 1) * dim;
        return .{
            .wkv = try m.mat(try std.fmt.bufPrint(&b, "{s}.wkv.weight", .{prefix})),
            .wgate = try m.mat(try std.fmt.bufPrint(&b, "{s}.wgate.weight", .{prefix})),
            .ape = try m.vec(try std.fmt.bufPrint(&b, "{s}.ape", .{prefix})),
            .norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.norm.weight", .{prefix})),
            .rate = rate,
            .overlap = overlap,
            .dim = dim,
            .eps = @floatCast(m.cfg.float("rms_norm_eps", 1e-6)),
            .kv_hist = try m.gpa.alloc(f32, 2 * rate * width),
            .gate_hist = try m.gpa.alloc(f32, 2 * rate * width),
            .keys = try m.gpa.alloc(f32, @max(max_groups, 1) * dim),
        };
    }

    fn proj(self: Compressor) usize {
        return self.wkv.rows;
    }

    /// Record token `pos`; when it completes a group, write that group's key.
    fn push(self: *Compressor, x: []const f32, pos: usize, rope: kernels.Rope) void {
        const p = self.proj();
        const slot = pos % (2 * self.rate);
        model.project(&.{
            .{ .w = self.wkv, .x = x, .y = self.kv_hist[slot * p ..][0..p] },
            .{ .w = self.wgate, .x = x, .y = self.gate_hist[slot * p ..][0..p] },
        });
        if ((pos + 1) % self.rate != 0) return;
        const g = pos / self.rate;
        const d = self.dim;
        const out = self.keys[g * d ..][0..d];
        const r = self.rate;
        for (0..d) |ch| {
            // Candidates: (history slot, channel offset, bias row).
            var logit: [2 * 128]f32 = undefined;
            var val: [2 * 128]f32 = undefined;
            var n: usize = 0;
            if (self.overlap and g > 0) {
                for (0..r) |t| {
                    const s = ((g - 1) * r + t) % (2 * r);
                    logit[n] = self.gate_hist[s * p + ch] + self.ape[t * p + ch];
                    val[n] = self.kv_hist[s * p + ch];
                    n += 1;
                }
            }
            const off: usize = if (self.overlap) d else 0;
            for (0..r) |t| {
                const s = (g * r + t) % (2 * r);
                logit[n] = self.gate_hist[s * p + off + ch] + self.ape[t * p + off + ch];
                val[n] = self.kv_hist[s * p + off + ch];
                n += 1;
            }
            kernels.softmax(logit[0..n]);
            var acc: f32 = 0;
            for (logit[0..n], val[0..n]) |w, v| acc += w * v;
            out[ch] = acc;
        }
        kernels.rmsnorm(out, out, self.norm, self.eps);
        rope.apply(out, d, g * r);
    }
};

const Indexer = struct {
    comp: Compressor,
    wq_b: c.Mat,
    weights: c.Mat,
    n_heads: usize,
    dim: usize,
    topk: usize,
};

const Attention = struct {
    sparse: ?v41.Sparse,
    wq_a: c.Mat,
    q_norm: []f32,
    wq_b: c.Mat,
    wkv: c.Mat,
    kv_norm: []f32,
    wo_a: c.Mat,
    wo_b: c.Mat,
    sinks: []f32,
    rope: *const kernels.Rope,
    /// Sliding-window keys (keys double as values).
    win: kernels.KvCache,
    comp: ?Compressor,
    indexer: ?Indexer,
};

const Hc = c.Hc;

const Layer = struct {
    engram: ?v41.Engram,
    attn_norm: []f32,
    ffn_norm: []f32,
    attn: Attention,
    hc_attn: Hc,
    hc_ffn: Hc,
    router: c.Mat,
    bias: ?[]f32,
    tid2eid: ?[]f32,
    shared: c.Mlp,
};

pub const DeepseekV4 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    norm: []f32,
    head: c.Mat,
    hc_head: ?Hc,
    shared: ?v41.Shared,
    recent: [4]u32 = undefined,
    rope_main: kernels.Rope,
    rope_comp: kernels.Rope,
    hidden: usize,
    n_head: usize,
    hd: usize,
    window: usize,
    o_groups: usize,
    o_rank: usize,
    top_k: usize,
    scaling: f32,
    limit: f32,
    eps: f32,
    // scratch
    hyper: c.Hyper,
    x: []f32,
    xn: []f32,
    q_res: []f32,
    q: []f32,
    kv: []f32,
    att: []f32,
    grouped: []f32,
    out: []f32,
    shared_out: []f32,
    scores: []f32,
    probs: []f32,
    iq: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*DeepseekV4 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(DeepseekV4);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const hd = cfg.usize_("head_dim", 512);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        const hc = cfg.usize_("hc_mult", 4);
        const variant = std.mem.startsWith(u8, cfg.str("model_type") orelse "", "deepseek_v41");
        const rp = cfg.obj("rope_parameters");
        const partial = cfg.float("partial_rotary_factor", cfg.float("qk_rope_head_dim", 64) / @as(f64, @floatFromInt(hd)));
        var rope_main = try kernels.Rope.init(gpa, cfg, hd, .{ .params = if (rp) |r| r.obj("main") else if (variant) cfg else null, .partial = partial });
        var rope_comp = try kernels.Rope.init(gpa, cfg, hd, .{ .theta = if (variant) cfg.float("compress_rope_theta", 160000) else null, .params = if (rp) |r| r.obj("compress") else null, .partial = partial });
        if (variant) rope_comp.mscale = 1;
        rope_main.interleaved = true;
        rope_main.tail = true;
        rope_comp.interleaved = true;
        rope_comp.tail = true;
        const rates = cfg.obj("compress_rates");
        const csa_rate: usize = if (rates) |r| r.usize_("compressed_sparse_attention", 4) else 4;
        const hca_rate: usize = if (rates) |r| r.usize_("heavily_compressed_attention", 128) else 128;
        const window = cfg.usize_("sliding_window", 128);
        const max_ctx = m.opts.max_ctx;
        const ihd = cfg.usize_("index_head_dim", 128);
        const n_ih = cfg.usize_("index_n_heads", 64);
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, if (variant) "embed.weight" else "model.embed_tokens.weight"),
            .norm = try m.vec(if (variant) "norm.weight" else "model.norm.weight"),
            .head = if (m.has("head.weight")) try m.mat("head.weight") else try m.mat("lm_head.weight"),
            .hc_head = if (variant) null else try .init(m, "model.hc_head.hc_"),
            .shared = if (variant) try .init(m) else null,
            .rope_main = rope_main,
            .rope_comp = rope_comp,
            .hidden = hidden,
            .n_head = n_head,
            .hd = hd,
            .window = window,
            .o_groups = cfg.usize_("o_groups", 8),
            .o_rank = cfg.usize_("o_lora_rank", 1024),
            .top_k = cfg.usize_("num_experts_per_tok", 6),
            .scaling = @floatCast(cfg.float("routed_scaling_factor", 1.5)),
            .limit = @floatCast(cfg.float("swiglu_limit", 10)),
            .eps = eps,
            .hyper = try .init(gpa, hc, hidden, cfg.usize_("hc_sinkhorn_iters", 20), @floatCast(cfg.float("hc_eps", 1e-6)), eps),
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .q_res = try gpa.alloc(f32, cfg.usize_("q_lora_rank", 1024)),
            .q = try gpa.alloc(f32, n_head * hd),
            .kv = try gpa.alloc(f32, hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .grouped = undefined,
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * (window + max_ctx)),
            .probs = try gpa.alloc(f32, n_expert),
            .iq = try gpa.alloc(f32, n_ih * ihd + @max(max_ctx, n_ih)),
            .s = try .init(gpa, cfg.usize_("moe_intermediate_size", 0), hidden),
        };
        self.grouped = try gpa.alloc(f32, self.o_groups * self.o_rank);
        const types = cfg.strs("layer_types");
        const mlp_types = cfg.strs("mlp_layer_types");
        const ratios = try cfg.ints(gpa, "compress_ratios");
        const engrams = try cfg.ints(gpa, "engram_layer_ids");
        if (variant and (ratios == null or ratios.?.len < n_layers)) return error.BadShape;
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const lt = if (types) |t| t[i].string else "sliding_attention";
            const csa = std.mem.eql(u8, lt, "compressed_sparse_attention");
            const hca = std.mem.eql(u8, lt, "heavily_compressed_attention");
            const hash = if (mlp_types) |t| std.mem.eql(u8, t[i].string, "hash_moe") else false;
            const pre = if (variant) c.name(&b, "layers.{d}", i) else c.name(&b, "model.layers.{d}", i);
            var pb: [64]u8 = undefined;
            const p = pb[0..pre.len];
            @memcpy(p, pre);
            const rate = if (csa) csa_rate else hca_rate;
            const ratio: usize = if (variant) @intCast(ratios.?[i]) else 0;
            l.* = .{
                .engram = if (!variant) null else if (std.mem.indexOfScalar(i64, engrams orelse &.{}, @intCast(i))) |ordinal| try .init(m, p, i, ordinal) else null,
                .attn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn_norm.weight", .{p})),
                .ffn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.ffn_norm.weight", .{p})),
                .attn = .{
                    .sparse = if (ratio > 0) try .init(m, p, i, ratio) else null,
                    .wq_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wq_a.weight", .{p})),
                    .q_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.q_norm.weight", .{p})),
                    .wq_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wq_b.weight", .{p})),
                    .wkv = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wkv.weight", .{p})),
                    .kv_norm = if (variant) try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.kv_norm.weight", .{p})) else try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.norm.weight", .{p})),
                    .wo_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wo_a.weight", .{p})),
                    .wo_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.wo_b.weight", .{p})),
                    .sinks = try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.attn_sink", .{p})),
                    .rope = if (csa or hca or ratio > 0) &self.rope_comp else &self.rope_main,
                    .win = try .init(gpa, window, hd, hd),
                    .comp = if (csa or hca) try Compressor.init(m, try std.fmt.bufPrint(&b, "{s}.attn.compressor", .{p}), rate, csa, hd, max_ctx / rate + 1) else null,
                    .indexer = if (csa) .{
                        .comp = try Compressor.init(m, try std.fmt.bufPrint(&b, "{s}.attn.indexer.compressor", .{p}), rate, true, ihd, max_ctx / rate + 1),
                        .wq_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.indexer.wq_b.weight", .{p})),
                        .weights = try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.indexer.weights_proj.weight", .{p})),
                        .n_heads = n_ih,
                        .dim = ihd,
                        .topk = cfg.usize_("index_topk", 512),
                    } else null,
                },
                .hc_attn = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_attn_", .{p})),
                .hc_ffn = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_ffn_", .{p})),
                .router = try m.mat(try std.fmt.bufPrint(&b, "{s}.ffn.gate.weight", .{p})),
                .bias = if (hash) null else try m.optVec(try std.fmt.bufPrint(&b, "{s}.ffn.gate.bias", .{p})),
                .tid2eid = if (hash) try m.vec(try std.fmt.bufPrint(&b, "{s}.ffn.gate.tid2eid", .{p})) else null,
                .shared = try c.Mlp.initNamed(m, try std.fmt.bufPrint(&b, "{s}.ffn.shared_experts", .{p}), c.w123),
            };
            experts[i] = if (variant) try c.expertLayerNamed(m, i, n_expert, "layers.{d}.ffn", c.w123) else try c.expertLayerNamed(m, i, n_expert, "model.layers.{d}.ffn", c.w123);
            if (!hash) experts[i].?.router = .{ .w = l.router, .score = .sqrt_softplus, .bias = l.bias };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 6), hidden);
        return self;
    }

    fn attention(self: *DeepseekV4, a: *Attention, pos: usize) void {
        const hd = self.hd;
        model.matvec(a.wq_a, self.xn, self.q_res);
        kernels.rmsnorm(self.q_res, self.q_res, a.q_norm, self.eps);
        model.matvec(a.wq_b, self.q_res, self.q);
        if (self.shared == null) kernels.rmsnormHeads(self.q, hd, null, self.eps);
        a.rope.apply(self.q, hd, pos);
        model.matvec(a.wkv, self.xn, self.kv);
        kernels.rmsnorm(self.kv, self.kv, a.kv_norm, self.eps);
        a.rope.apply(self.kv, hd, pos);
        a.win.store(pos, self.kv, self.kv);

        // Compressed keys visible at this position: every completed group, or the
        // indexer's top-k of them.
        var n_comp: usize = 0;
        var sel: []u32 = &.{};
        var sel_buf: [4096]u32 = undefined;
        if (a.comp) |*cp| {
            cp.push(self.xn, pos, self.rope_comp);
            n_comp = (pos + 1) / cp.rate;
            if (a.indexer) |*ix| {
                ix.comp.push(self.xn, pos, self.rope_comp);
                if (n_comp > ix.topk) {
                    const iq = self.iq[0 .. ix.n_heads * ix.dim];
                    model.matvec(ix.wq_b, self.q_res, iq);
                    self.rope_comp.apply(iq, ix.dim, pos);
                    var w: [256]f32 = undefined;
                    model.matvec(ix.weights, self.xn, w[0..ix.n_heads]);
                    const scores = self.iq[ix.n_heads * ix.dim ..][0..n_comp];
                    const sm = 1.0 / @sqrt(@as(f32, @floatFromInt(ix.dim)));
                    const ws = 1.0 / @sqrt(@as(f32, @floatFromInt(ix.n_heads)));
                    for (scores, 0..) |*sc, t| {
                        const k = ix.comp.keys[t * ix.dim ..][0..ix.dim];
                        var acc: f32 = 0;
                        for (0..ix.n_heads) |h| acc += @max(simd.dot(iq[h * ix.dim ..][0..ix.dim], k), 0) * sm * w[h] * ws;
                        sc.* = acc;
                    }
                    sel = sel_buf[0..ix.topk];
                    kernels.topk(scores, ix.topk, sel);
                }
            }
            if (sel.len == 0) {
                sel = sel_buf[0..n_comp];
                for (sel, 0..) |*v, i| v.* = @intCast(i);
            }
        }

        var compressed: []const f32 = &.{};
        if (a.sparse) |sp| {
            sp.select(&self.shared.?, self.xn, self.q_res, self.iq, self.rope_comp, pos, self.eps);
            compressed = self.shared.?.keys;
            sel = self.shared.?.selection;
        } else if (a.comp) |cp| compressed = cp.keys;
        const first = pos + 1 - @min(pos + 1, self.window);
        const n_win = pos + 1 - first;
        const keys_n = n_win + sel.len;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (0..self.n_head) |h| {
            const q = self.q[h * hd ..][0..hd];
            const sc = self.scores[h * (self.window + self.m.opts.max_ctx) ..][0..keys_n];
            for (0..n_win) |i| sc[i] = simd.dot(q, a.win.kAt(first + i)) * scale;
            for (sel, 0..) |g, i| sc[n_win + i] = simd.dot(q, compressed[g * hd ..][0..hd]) * scale;
            var mx: f32 = a.sinks[h];
            for (sc) |v| mx = @max(mx, v);
            var sum: f32 = @exp(a.sinks[h] - mx);
            for (sc) |*v| {
                v.* = @exp(v.* - mx);
                sum += v.*;
            }
            const o = self.att[h * hd ..][0..hd];
            @memset(o, 0);
            for (0..n_win) |i| simd.axpy(o, sc[i] / sum, a.win.kAt(first + i));
            for (sel, 0..) |g, i| simd.axpy(o, sc[n_win + i] / sum, compressed[g * hd ..][0..hd]);
        }
        a.rope.unapply(self.att, hd, pos);
        // Grouped output projection: each group of heads through its own slice of wo_a.
        const in_pg = self.n_head * hd / self.o_groups;
        for (0..self.o_groups) |g| {
            var wg = a.wo_a;
            wg.rows = self.o_rank;
            wg.data = a.wo_a.data + g * self.o_rank * a.wo_a.row_bytes;
            wg.gpu_off += @intCast(g * self.o_rank * wg.row_bytes);
            if (wg.dtype.isSplit()) wg.scales += g * self.o_rank / wg.dtype.scaleRowDiv() * wg.scale_row_bytes;
            model.matvec(wg, self.att[g * in_pg ..][0..in_pg], self.grouped[g * self.o_rank ..][0..self.o_rank]);
        }
        model.matvec(a.wo_b, self.grouped, self.out);
    }

    fn moe(self: *DeepseekV4, l: *Layer, li: usize, token: u32) !void {
        const probs = self.probs[0..l.router.rows];
        model.matvec(l.router, self.xn, probs);
        for (probs) |*v| v.* = @sqrt(kernels.softplus(v.*));
        var ids: [64]u32 = undefined;
        var w: [64]f32 = undefined;
        const k = self.top_k;
        if (l.tid2eid) |t| {
            for (0..k) |j| ids[j] = @intFromFloat(t[token * k + j]);
        } else {
            var biased: [1024]f32 = undefined;
            for (probs, 0..) |v, e| biased[e] = v + (if (l.bias) |b| b[e] else 0);
            kernels.topk(biased[0..probs.len], k, ids[0..k]);
        }
        var sum: f32 = 0;
        for (0..k) |j| {
            w[j] = probs[ids[j]];
            sum += w[j];
        }
        for (w[0..k]) |*v| v.* = v.* / (sum + 1e-20) * self.scaling;
        try c.routedExperts(self.m, li, self.xn, ids[0..k], w[0..k], self.out, .{ .clamped_silu = self.limit }, self.s);
        l.shared.forward(self.xn, self.shared_out, .{ .clamped_silu = self.limit }, self.s);
        simd.add(self.out, self.shared_out);
    }

    pub fn forward(self: *DeepseekV4, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        try self.emb.lookup(m, token, self.x);
        const hy = self.hyper;
        hy.fill(self.x);
        var post: [8]f32 = undefined;
        var comb: [64]f32 = undefined;
        const n = hy.n;
        var previous: [8]f32 = @splat(0);
        previous[0] = 1;
        if (self.shared != null) {
            if (pos == 0) @memset(&self.recent, try v41.compressedId(@intCast(m.cfg.usize_("engram_pad_token_id", 2))));
            self.recent = .{ try v41.compressedId(token), self.recent[0], self.recent[1], self.recent[2] };
        }
        for (self.layers, 0..) |*l, li| {
            if (l.engram) |engram| try engram.apply(self.recent, hy);
            self.mixInput(l.hc_attn, &previous, post[0..n], comb[0 .. n * n]);
            kernels.rmsnorm(self.xn, self.x, l.attn_norm, self.eps);
            self.attention(&l.attn, pos);
            hy.post(post[0..n], comb[0 .. n * n], self.out);

            self.mixInput(l.hc_ffn, &previous, post[0..n], comb[0 .. n * n]);
            kernels.rmsnorm(self.xn, self.x, l.ffn_norm, self.eps);
            try self.moe(l, li, token);
            hy.post(post[0..n], comb[0 .. n * n], self.out);
        }
        // Hyper head: collapse the streams, then the final norm and unembedding.
        if (self.hc_head) |h| hy.collapse(h, self.x) else hy.merge(previous[0..n], self.x);
        kernels.rmsnorm(self.xn, self.x, self.norm, self.eps);
        model.matvec(self.head, self.xn, logits);
    }

    fn mixInput(self: *DeepseekV4, h: Hc, previous: *[8]f32, post: []f32, comb: []f32) void {
        const hy = self.hyper;
        if (self.shared == null) return hy.pre(h, post, comb, self.x);
        hy.merge(previous[0..hy.n], self.x);
        hy.mixes(h, post, comb, previous[0..hy.n]);
    }
};

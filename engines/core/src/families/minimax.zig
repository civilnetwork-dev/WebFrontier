//! MiniMax-Text-01 and MiniMax-M1: lightning attention (linear attention with a per-head
//! exponential decay, gated output) interleaved with softmax GQA layers, post-norm residuals
//! scaled by alpha/beta, softmax top-k routing to SwiGLU experts.
//! Reference: transformers/models/minimax/modeling_minimax.py, and the release's own
//! modeling_minimax_text_01.py for the partial RoPE (`rotary_dim`) the transformers port drops.
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");

const Full = struct { q: c.Mat, k: c.Mat, v: c.Mat, o: c.Mat, kv: kernels.KvCache };

const Lightning = struct {
    qkv: c.Mat,
    gate: c.Mat,
    out: c.Mat,
    norm: []f32,
    /// Per-head decay exp(-slope).
    ratio: []f32,
    /// Per-head key-value state, [heads][hd][hd].
    state: []f32,
};

const Layer = struct {
    attn_norm: []f32,
    ffn_norm: []f32,
    mixer: union(enum) { full: Full, lightning: Lightning },
    alpha: f32,
    beta: f32,
    router: c.Mat,
};

pub const MiniMax = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    rope: kernels.Rope,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    top_k: usize,
    eps: f32,
    mlp_alpha: f32,
    mlp_beta: f32,
    x: []f32,
    xn: []f32,
    qkv: []f32,
    g: []f32,
    att: []f32,
    out: []f32,
    scores: []f32,
    probs: []f32,
    s: c.MoeScratch,

    /// The transformers name of an alpha/beta factor, or the release's.
    fn factor(cfg: model.Config, hf: []const u8, release: []const u8) f32 {
        return @floatCast(cfg.float(hf, cfg.float(release, 1)));
    }

    pub fn load(m: *c.Model) !*MiniMax {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(MiniMax);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const n_kv = cfg.usize_("num_key_value_heads", n_head);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_local_experts", 0);
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-5));
        const rot = cfg.usize_("rotary_dim", hd);
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .rope = try .init(gpa, cfg, hd, .{ .partial = @as(f64, @floatFromInt(rot)) / @as(f64, @floatFromInt(hd)) }),
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .top_k = cfg.usize_("num_experts_per_tok", 2),
            .eps = eps,
            .mlp_alpha = factor(cfg, "mlp_alpha_factor", "layernorm_mlp_alpha"),
            .mlp_beta = factor(cfg, "mlp_beta_factor", "layernorm_mlp_beta"),
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .qkv = try gpa.alloc(f32, 3 * n_head * hd),
            .g = try gpa.alloc(f32, n_head * hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * m.opts.max_ctx),
            .probs = try gpa.alloc(f32, n_expert),
            .s = try .init(gpa, cfg.usize_("intermediate_size", 0), hidden),
        };
        const types = cfg.strs("layer_types");
        // The release's attn_type_list: 0 lightning, 1 softmax.
        const type_list = try cfg.ints(gpa, "attn_type_list");
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [128]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const linear = if (types) |t| std.mem.eql(u8, t[i].string, "linear_attention") else if (type_list) |t| t[i] == 0 else i % 2 == 0;
            l.attn_norm = try m.vec(c.name(&b, "model.layers.{d}.input_layernorm.weight", i));
            l.ffn_norm = try m.vec(c.name(&b, "model.layers.{d}.post_attention_layernorm.weight", i));
            l.router = try m.mat(c.name(&b, "model.layers.{d}.block_sparse_moe.gate.weight", i));
            if (linear) {
                l.alpha = factor(cfg, "linear_attn_alpha_factor", "layernorm_linear_attention_alpha");
                l.beta = factor(cfg, "linear_attn_beta_factor", "layernorm_linear_attention_beta");
                const ratio = try gpa.alloc(f32, n_head);
                // slope_h = 2^(-8/H)^(h+1), scaled down with depth (transformers' formula).
                const base = 1.0 / std.math.pow(f64, 2, 8.0 / @as(f64, @floatFromInt(n_head)));
                const depth = 1 - @as(f64, @floatFromInt(i)) / (@as(f64, @floatFromInt(n_layers)) - 1 + 1e-5) + 1e-5;
                for (ratio, 0..) |*r, h| r.* = @floatCast(@exp(-std.math.pow(f64, base, @floatFromInt(h + 1)) * depth));
                l.mixer = .{ .lightning = .{
                    .qkv = try m.mat(c.name(&b, "model.layers.{d}.self_attn.qkv_proj.weight", i)),
                    .gate = try m.mat(c.name(&b, "model.layers.{d}.self_attn.output_gate.weight", i)),
                    .out = try m.mat(c.name(&b, "model.layers.{d}.self_attn.out_proj.weight", i)),
                    .norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.norm.weight", i)),
                    .ratio = ratio,
                    .state = try gpa.alloc(f32, n_head * hd * hd),
                } };
            } else {
                l.alpha = factor(cfg, "full_attn_alpha_factor", "layernorm_full_attention_alpha");
                l.beta = factor(cfg, "full_attn_beta_factor", "layernorm_full_attention_beta");
                l.mixer = .{ .full = .{
                    .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                    .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                    .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                    .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                    .kv = try .init(gpa, m.opts.max_ctx, n_kv * hd, n_kv * hd),
                } };
            }
            experts[i] = try c.expertLayerNamed(m, i, n_expert, "model.layers.{d}.block_sparse_moe", c.w123);
            experts[i].?.router = .{ .w = l.router };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, self.top_k, hidden);
        self.reset();
        return self;
    }

    pub fn reset(self: *MiniMax) void {
        for (self.layers) |*l| switch (l.mixer) {
            .lightning => |*x| @memset(x.state, 0),
            .full => {},
        };
    }

    fn full(self: *MiniMax, f: *Full, pos: usize) void {
        const hd = self.hd;
        const q = self.qkv[0 .. self.n_head * hd];
        const k = self.qkv[self.n_head * hd ..][0 .. self.n_kv * hd];
        const v = self.qkv[(self.n_head + self.n_kv) * hd ..][0 .. self.n_kv * hd];
        model.project(&.{ .{ .w = f.q, .x = self.xn, .y = q }, .{ .w = f.k, .x = self.xn, .y = k }, .{ .w = f.v, .x = self.xn, .y = v } });
        self.rope.apply(q, hd, pos);
        self.rope.apply(k, hd, pos);
        f.kv.store(pos, k, v);
        kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = hd, .hd_v = hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))) }, q, f.kv, pos, self.att, self.scores);
        model.matvec(f.o, self.att, self.out);
    }

    const HeadsCtx = struct { self: *MiniMax, lin: *Lightning };

    /// S = ratio * S + k v^T; out = S^T q, per head.
    fn heads(cx: HeadsCtx, hs: usize, he: usize) void {
        const hd = cx.self.hd;
        for (hs..he) |h| {
            const qkv = cx.self.qkv[h * 3 * hd ..][0 .. 3 * hd];
            const q = qkv[0..hd];
            const k = qkv[hd .. 2 * hd];
            const v = qkv[2 * hd ..];
            const st = cx.lin.state[h * hd * hd ..][0 .. hd * hd];
            const o = cx.self.att[h * hd ..][0..hd];
            const r = cx.lin.ratio[h];
            @memset(o, 0);
            for (0..hd) |i| {
                const row = st[i * hd ..][0..hd];
                simd.scale(row, r);
                simd.axpy(row, k[i], v);
                simd.axpy(o, q[i], row);
            }
        }
    }

    fn lightning(self: *MiniMax, lin: *Lightning) void {
        const n = self.n_head * self.hd;
        model.project(&.{ .{ .w = lin.qkv, .x = self.xn, .y = self.qkv }, .{ .w = lin.gate, .x = self.xn, .y = self.g } });
        for (self.qkv) |*x| x.* = kernels.silu(x.*);
        pool.parallelFor(self.n_head, 1, HeadsCtx{ .self = self, .lin = lin }, heads);
        const att = self.att[0..n];
        kernels.rmsnorm(att, att, lin.norm, 1e-6);
        for (att, self.g) |*a, g| a.* *= kernels.sigmoid(g);
        model.matvec(lin.out, att, self.out);
    }

    /// x = a * x + b * y
    fn mix(x: []f32, a: f32, b: f32, y: []const f32) void {
        for (x, y) |*p, q| p.* = a * p.* + b * q;
    }

    pub fn forward(self: *MiniMax, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        try self.emb.lookup(m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            // Post-norm: the residual is the normalized input.
            kernels.rmsnorm(self.x, self.x, l.attn_norm, self.eps);
            @memcpy(self.xn, self.x);
            switch (l.mixer) {
                .full => |*f| self.full(f, pos),
                .lightning => |*x| self.lightning(x),
            }
            mix(self.x, l.alpha, l.beta, self.out);

            kernels.rmsnorm(self.x, self.x, l.ffn_norm, self.eps);
            model.matvec(l.router, self.x, self.probs);
            kernels.softmax(self.probs);
            var ids: [64]u32 = undefined;
            var w: [64]f32 = undefined;
            const k = self.top_k;
            kernels.topk(self.probs, k, ids[0..k]);
            var sum: f32 = 0;
            for (0..k) |j| {
                w[j] = self.probs[ids[j]];
                sum += w[j];
            }
            for (w[0..k]) |*v| v.* /= sum;
            try c.routedExperts(m, li, self.x, ids[0..k], w[0..k], self.out, .silu, self.s);
            mix(self.x, self.mlp_alpha, self.mlp_beta, self.out);
        }
        self.head.logits(self.x, self.xn, logits);
    }
};

//! MiniMax-M2 (M2, M2.1, M2.5, M2.7): GQA with q/k RMSNorm over all heads at once, partial
//! rotate-half RoPE (`rotary_dim` of each head), sigmoid routing whose correction bias only
//! steers the choice, normalized top-k weights, no shared experts.
//! Reference: transformers/models/minimax_m2/modeling_minimax_m2.py; tensor names are the
//! released checkpoint's (`block_sparse_moe.experts.{e}.w1/w2/w3`).
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");

const Layer = struct {
    attn_norm: []f32,
    ffn_norm: []f32,
    q: c.Mat,
    k: c.Mat,
    v: c.Mat,
    o: c.Mat,
    q_norm: []f32,
    k_norm: []f32,
    router: c.Mat,
    bias: []f32,
    kv: kernels.KvCache,
};

pub const MiniMaxM2 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    rope: kernels.Rope,
    router: c.Router,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    x: []f32,
    xn: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    out: []f32,
    scores: []f32,
    probs: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*MiniMaxM2 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(MiniMaxM2);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const n_kv = cfg.usize_("num_key_value_heads", n_head);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_local_experts", 0);
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        // Released configs give the rotated width as `rotary_dim`.
        const rot = cfg.usize_("rotary_dim", 0);
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .rope = try .init(gpa, cfg, hd, .{ .partial = if (rot > 0) @as(f64, @floatFromInt(rot)) / @as(f64, @floatFromInt(hd)) else null }),
            .router = .init(cfg),
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .eps = eps,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .q = try gpa.alloc(f32, n_head * hd),
            .k = try gpa.alloc(f32, n_kv * hd),
            .v = try gpa.alloc(f32, n_kv * hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * m.opts.max_ctx),
            .probs = try gpa.alloc(f32, n_expert),
            .s = try .init(gpa, cfg.usize_("intermediate_size", 0), hidden),
        };
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [128]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            l.* = .{
                .attn_norm = try m.vec(c.name(&b, "model.layers.{d}.input_layernorm.weight", i)),
                .ffn_norm = try m.vec(c.name(&b, "model.layers.{d}.post_attention_layernorm.weight", i)),
                .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.q_norm.weight", i)),
                .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.k_norm.weight", i)),
                .router = try m.mat(c.name(&b, "model.layers.{d}.block_sparse_moe.gate.weight", i)),
                .bias = try m.vec(c.name(&b, "model.layers.{d}.block_sparse_moe.e_score_correction_bias", i)),
                .kv = try .init(gpa, m.opts.max_ctx, n_kv * hd, n_kv * hd),
            };
            experts[i] = try c.expertLayerNamed(m, i, n_expert, "model.layers.{d}.block_sparse_moe", c.w123);
            experts[i].?.router = .{ .w = l.router, .score = .sigmoid, .bias = l.bias };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, self.router.top_k, hidden);
        return self;
    }

    pub fn forward(self: *MiniMaxM2, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        try self.emb.lookup(m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            kernels.rmsnorm(self.xn, self.x, l.attn_norm, self.eps);
            model.project(&.{
                .{ .w = l.q, .x = self.xn, .y = self.q },
                .{ .w = l.k, .x = self.xn, .y = self.k },
                .{ .w = l.v, .x = self.xn, .y = self.v },
            });
            kernels.rmsnorm(self.q, self.q, l.q_norm, self.eps);
            kernels.rmsnorm(self.k, self.k, l.k_norm, self.eps);
            self.rope.apply(self.q, self.hd, pos);
            self.rope.apply(self.k, self.hd, pos);
            l.kv.store(pos, self.k, self.v);
            kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = self.hd, .hd_v = self.hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.hd))) }, self.q, l.kv, pos, self.att, self.scores);
            model.matvec(l.o, self.att, self.out);
            simd.add(self.x, self.out);

            kernels.rmsnorm(self.xn, self.x, l.ffn_norm, self.eps);
            model.matvec(l.router, self.xn, self.probs);
            var ids: [64]u32 = undefined;
            var w: [64]f32 = undefined;
            const k = self.router.top_k;
            self.router.route(self.probs, l.bias, ids[0..k], w[0..k]);
            try c.routedExperts(m, li, self.xn, ids[0..k], w[0..k], self.out, .silu, self.s);
            simd.add(self.x, self.out);
        }
        self.head.logits(self.x, self.xn, logits);
    }
};

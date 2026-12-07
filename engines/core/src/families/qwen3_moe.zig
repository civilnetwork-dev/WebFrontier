//! Qwen3 MoE (Qwen3-Coder-30B-A3B and the Qwen3-*-A*B family): GQA with per-head q/k RMSNorm,
//! rotate-half RoPE, softmax top-k routing without shared experts.
//! Reference: transformers/models/qwen3_moe/modeling_qwen3_moe.py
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
    router: ?c.Mat,
    dense: ?c.Mlp,
    kv: kernels.KvCache,
};

pub const Qwen3Moe = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    rope: kernels.Rope,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    top_k: usize,
    norm_topk: bool,
    eps: f32,
    // scratch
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

    pub fn load(m: *c.Model) !*Qwen3Moe {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Qwen3Moe);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .rope = try .init(gpa, cfg, hd, .{}),
            .hidden = hidden,
            .n_head = n_head,
            .n_kv = cfg.usize_("num_key_value_heads", n_head),
            .hd = hd,
            .top_k = cfg.usize_("num_experts_per_tok", 8),
            .norm_topk = cfg.flag("norm_topk_prob", false),
            .eps = eps,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .q = try gpa.alloc(f32, n_head * hd),
            .k = undefined,
            .v = undefined,
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * m.opts.max_ctx),
            .probs = try gpa.alloc(f32, @max(n_expert, 1)),
            .s = try .init(gpa, @max(cfg.usize_("intermediate_size", 0), cfg.usize_("moe_intermediate_size", 0)), hidden),
        };
        self.k = try gpa.alloc(f32, self.n_kv * hd);
        self.v = try gpa.alloc(f32, self.n_kv * hd);
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [128]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            // A router marks a sparse layer (decoder_sparse_step and mlp_only_layers have no GGUF keys).
            const moe = n_expert > 0 and m.has(c.name(&b, "model.layers.{d}.mlp.gate.weight", i));
            l.* = .{
                .attn_norm = try m.vec(c.name(&b, "model.layers.{d}.input_layernorm.weight", i)),
                .ffn_norm = try m.vec(c.name(&b, "model.layers.{d}.post_attention_layernorm.weight", i)),
                .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.q_norm.weight", i)),
                .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.k_norm.weight", i)),
                .router = if (moe) try m.mat(c.name(&b, "model.layers.{d}.mlp.gate.weight", i)) else null,
                .dense = if (moe) null else try c.Mlp.init(m, c.name(&b, "model.layers.{d}.mlp", i)),
                .kv = try .init(gpa, m.opts.max_ctx, self.n_kv * hd, self.n_kv * hd),
            };
            experts[i] = if (moe) try c.expertLayer(m, i, n_expert, "model.layers.{d}.mlp") else null;
            if (experts[i]) |*x| x.router = .{ .w = l.router.? };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    pub fn forward(self: *Qwen3Moe, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        try self.emb.lookup(m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            kernels.rmsnorm(self.xn, self.x, l.attn_norm, self.eps);
            model.project(&.{
                .{ .w = l.q, .x = self.xn, .y = self.q },
                .{ .w = l.k, .x = self.xn, .y = self.k },
                .{ .w = l.v, .x = self.xn, .y = self.v },
            });
            kernels.rmsnormHeads(self.q, self.hd, l.q_norm, self.eps);
            kernels.rmsnormHeads(self.k, self.hd, l.k_norm, self.eps);
            self.rope.apply(self.q, self.hd, pos);
            self.rope.apply(self.k, self.hd, pos);
            l.kv.store(pos, self.k, self.v);
            kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = self.hd, .hd_v = self.hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.hd))) }, self.q, l.kv, pos, self.att, self.scores);
            model.matvec(l.o, self.att, self.out);
            simd.add(self.x, self.out);

            kernels.rmsnorm(self.xn, self.x, l.ffn_norm, self.eps);
            if (l.router) |r| {
                const probs = self.probs[0..r.rows];
                model.matvec(r, self.xn, probs);
                kernels.softmax(probs);
                var ids: [64]u32 = undefined;
                var w: [64]f32 = undefined;
                kernels.topk(probs, self.top_k, ids[0..self.top_k]);
                var sum: f32 = 0;
                for (0..self.top_k) |j| {
                    w[j] = probs[ids[j]];
                    sum += w[j];
                }
                if (self.norm_topk) for (w[0..self.top_k]) |*v| {
                    v.* /= sum;
                };
                try c.routedExperts(m, li, self.xn, ids[0..self.top_k], w[0..self.top_k], self.out, .silu, self.s);
            } else {
                l.dense.?.forward(self.xn, self.out, .silu, self.s);
            }
            simd.add(self.x, self.out);
        }
        self.head.logits(self.x, self.xn, logits);
    }
};

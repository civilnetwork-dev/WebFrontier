//! Hy4 (Tencent, hy_v4): GLM-5-style latent attention over lightning-indexer picks (shared
//! across layers), with learned per-head sinks and a sigmoid output gate; hyper-connections
//! whose streams keep their own residuals (no Sinkhorn comb); sigmoid group-limited routing
//! to clamped-SwiGLU experts plus plain shared experts.
//! Reference: transformers/models/hy_v4/modeling_hy_v4.py (Hy4-preview) and
//! hy_v4_vl/modeling_hy_v4_vl.py (Hy4: the same text model under model.language_model, whose
//! interleaved M-RoPE is plain RoPE for text); tensor names are the released checkpoint's
//! (`hc_pre.*`, `linear_gate`, `learnable_sink_param`).
const std = @import("std");
const c = @import("common.zig");
const dsa = @import("glm_moe_dsa.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");

const gated: c.ProjNames = .{ .gate = "linear_gate" };

const Layer = struct {
    attn_hc: c.Hc,
    ffn_hc: c.Hc,
    in_norm: []f32,
    post_norm: []f32,
    attn: dsa.Attn,
    mlp: union(enum) { dense: c.Mlp, moe: dsa.Moe },
};

pub const HyV4 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    hc_head: c.Hc,
    hyper: c.Hyper,
    dsa: dsa.Dsa,
    router: c.Router,
    act: c.Act,
    eps: f32,
    x: []f32,
    xn: []f32,
    out: []f32,
    shared_out: []f32,
    probs: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*HyV4 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(HyV4);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-5));
        const moe_ff = cfg.usize_("moe_intermediate_size", 0);
        const ff = @max(cfg.usize_("intermediate_size", 0), moe_ff * @max(cfg.usize_("n_shared_experts", 1), 1));
        const hc_eps: f32 = @floatCast(cfg.float("hc_eps", 1e-6));
        var hyper = try c.Hyper.init(gpa, cfg.usize_("hc_mult", 4), hidden, 0, hc_eps, eps);
        hyper.comb = false;
        hyper.post_mag = @floatCast(cfg.float("hc_magnitude", 2));
        hyper.post_eps = hc_eps;
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .hc_head = try .init(m, if (m.has("model.hc_pre.hc_head.hc_head_fn")) "model.hc_pre.hc_head.hc_head_" else "model.hc_head.hc_pre.hc_head_"),
            .hyper = hyper,
            // The Hy4 release (hy_v4_vl) gives the latent norms the checkpoint's eps; Hy4-preview kept 1e-6.
            .dsa = try .init(m, .{ .rope = true, .norm_eps = if (cfg.root.get("text_config") != null) eps else 1e-6, .index_rope_tail = true, .index_eps = eps }),
            .router = .init(cfg),
            .act = .{ .clamped_silu = @floatCast(cfg.float("swiglu_limit", 10)) },
            .eps = eps,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .probs = try gpa.alloc(f32, n_expert),
            .s = try .init(gpa, ff, hidden),
        };
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const sparse = dsa.sparseMlp(cfg, i);
            const full = if (cfg.strs("indexer_types")) |t| std.mem.eql(u8, t[i].string, "full") else i == 0 or (i - 1) % 4 == 0;
            if (i == 0 and !full) return error.UnsupportedModel;
            var pb: [64]u8 = undefined;
            const pre = c.name(&pb, "model.layers.{d}", i);
            l.* = .{
                .attn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_pre.hc_attn_layer.hc_", .{pre})),
                .ffn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.hc_pre.hc_mlp_layer.hc_", .{pre})),
                .in_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.input_layernorm.weight", .{pre})),
                .post_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_layernorm.weight", .{pre})),
                .attn = try self.dsa.layer(m, try std.fmt.bufPrint(&b, "{s}.self_attn", .{pre}), full),
                .mlp = if (sparse)
                    .{ .moe = try .initNamed(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre}), gated) }
                else
                    .{ .dense = try c.Mlp.initNamed(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre}), gated) },
            };
            experts[i] = if (!sparse) null else if (m.has(try std.fmt.bufPrint(&b, "{s}.mlp.experts.gate_up_proj", .{pre})))
                try c.fusedExpertLayer(m, n_expert, try std.fmt.bufPrint(&b, "{s}.mlp.experts.gate_up_proj", .{pre}), try std.fmt.bufPrint(&b2, "{s}.mlp.experts.down_proj", .{pre}), false)
            else
                try c.expertLayerNamed(m, i, n_expert, "model.layers.{d}.mlp", gated);
            if (sparse) experts[i].?.router = l.mlp.moe.weights();
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    pub fn forward(self: *HyV4, token: u32, pos: usize, logits: []f32) !void {
        const hy = self.hyper;
        const n = hy.n;
        try self.emb.lookup(self.m, token, self.x);
        hy.fill(self.x);
        var post: [8]f32 = undefined;
        for (self.layers, 0..) |*l, li| {
            hy.pre(l.attn_hc, post[0..n], &.{}, self.x);
            kernels.rmsnorm(self.xn, self.x, l.in_norm, self.eps);
            self.dsa.forward(&l.attn, self.xn, self.out, pos);
            hy.post(post[0..n], &.{}, self.out);

            hy.pre(l.ffn_hc, post[0..n], &.{}, self.x);
            kernels.rmsnorm(self.xn, self.x, l.post_norm, self.eps);
            switch (l.mlp) {
                .dense => |d| d.forward(self.xn, self.out, .silu, self.s),
                .moe => |mo| try mo.forward(self.m, self.router, li, self.xn, self.out, self.shared_out, self.probs, self.act, .silu, self.s),
            }
            hy.post(post[0..n], &.{}, self.out);
        }
        hy.collapse(self.hc_head, self.x);
        self.head.logits(self.x, self.xn, logits);
    }
};

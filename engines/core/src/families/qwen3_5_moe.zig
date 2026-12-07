//! Qwen3.5 / Qwen3.6 / Qwen3.8 (Qwen3.5-35B-A3B, Qwen3.8-2.4T-A95B, dense Qwen3.8-27B):
//! gated DeltaNet linear attention interleaved with gated full attention, zero-centered
//! RMSNorm, partial RoPE (text positions make the interleaved M-RoPE plain RoPE), and either
//! routed experts plus a sigmoid-gated shared expert or (qwen3_5) a dense gated FFN.
//! Reference: transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py, qwen3_5/modeling_qwen3_5.py
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const deltanet = @import("deltanet.zig");

const Full = struct {
    q: c.Mat,
    k: c.Mat,
    v: c.Mat,
    o: c.Mat,
    q_norm: []f32,
    k_norm: []f32,
    kv: kernels.KvCache,
};

const Layer = struct {
    attn_norm: []f32,
    ffn_norm: []f32,
    mixer: union(enum) { full: Full, linear: deltanet.DeltaNet },
    ffn: union(enum) {
        moe: struct { router: c.Mat, shared: c.Mlp, shared_gate: c.Mat },
        dense: c.Mlp,
    },
};

pub const Qwen3_5Moe = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    final_norm: []f32,
    lm_head: c.Mat,
    rope: kernels.Rope,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    delta: deltanet.Dims,
    top_k: usize,
    eps: f32,
    /// llama.cpp GGUF bakes the +1 into Qwen3.5/3.8 RMSNorm weights.
    gguf: bool,
    x: []f32,
    xn: []f32,
    qg: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    out: []f32,
    shared_out: []f32,
    scores: []f32,
    probs: []f32,
    ds: deltanet.Scratch,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*Qwen3_5Moe {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Qwen3_5Moe);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_experts", 0);
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        var delta: deltanet.Dims = .init(cfg);
        delta.gguf = m.idx.format == .gguf;
        const ff = @max(cfg.usize_("moe_intermediate_size", 0), cfg.usize_("shared_expert_intermediate_size", 0), cfg.usize_("intermediate_size", 0));
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .final_norm = try m.vec("model.norm.weight"),
            .lm_head = if (m.has("lm_head.weight") and !cfg.flag("tie_word_embeddings", false)) try m.mat("lm_head.weight") else try m.mat("model.embed_tokens.weight"),
            .rope = try .init(gpa, cfg, hd, .{ .partial = cfg.float("partial_rotary_factor", (if (cfg.obj("rope_parameters")) |p| p.float("partial_rotary_factor", 0.25) else 0.25)) }),
            .hidden = hidden,
            .n_head = n_head,
            .n_kv = cfg.usize_("num_key_value_heads", n_head),
            .hd = hd,
            .delta = delta,
            .top_k = cfg.usize_("num_experts_per_tok", 8),
            .eps = eps,
            .gguf = m.idx.format == .gguf,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .qg = try gpa.alloc(f32, 2 * n_head * hd),
            .q = try gpa.alloc(f32, n_head * hd),
            .k = undefined,
            .v = undefined,
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * m.opts.max_ctx),
            .probs = try gpa.alloc(f32, @max(n_expert, 1)),
            .ds = try .init(gpa, delta),
            .s = try .init(gpa, ff, hidden),
        };
        const n_kv = self.n_kv;
        self.k = try gpa.alloc(f32, n_kv * hd);
        self.v = try gpa.alloc(f32, n_kv * hd);
        const types = cfg.strs("layer_types");
        const interval = cfg.usize_("full_attention_interval", 4);
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [128]u8 = undefined;
        var b2: [128]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const full = if (types) |t|
                std.mem.eql(u8, t[i].string, "full_attention")
            else if (m.idx.format == .gguf)
                m.has(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i))
            else
                (i + 1) % interval == 0;
            l.attn_norm = try m.vec(c.name(&b, "model.layers.{d}.input_layernorm.weight", i));
            l.ffn_norm = try m.vec(c.name(&b, "model.layers.{d}.post_attention_layernorm.weight", i));
            const moe = m.has(c.name(&b, "model.layers.{d}.mlp.gate.weight", i));
            l.ffn = if (moe) .{ .moe = .{
                .router = try m.mat(c.name(&b, "model.layers.{d}.mlp.gate.weight", i)),
                .shared = try c.Mlp.init(m, c.name(&b, "model.layers.{d}.mlp.shared_expert", i)),
                .shared_gate = try m.mat(c.name(&b, "model.layers.{d}.mlp.shared_expert_gate.weight", i)),
            } } else .{ .dense = try c.Mlp.init(m, c.name(&b, "model.layers.{d}.mlp", i)) };
            if (full) {
                l.mixer = .{ .full = .{
                    .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                    .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                    .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                    .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                    .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.q_norm.weight", i)),
                    .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.k_norm.weight", i)),
                    .kv = try .init(gpa, m.opts.max_ctx, n_kv * hd, n_kv * hd),
                } };
            } else {
                l.mixer = .{ .linear = try .init(m, i, delta) };
            }
            experts[i] = switch (l.ffn) {
                .moe => |f| x: {
                    var e = if (m.has(c.name(&b, "model.layers.{d}.mlp.experts.gate_up_proj", i)))
                        try c.fusedExpertLayer(m, n_expert, c.name(&b, "model.layers.{d}.mlp.experts.gate_up_proj", i), c.name(&b2, "model.layers.{d}.mlp.experts.down_proj", i), false)
                    else
                        try c.expertLayer(m, i, n_expert, "model.layers.{d}.mlp");
                    e.router = .{ .w = f.router };
                    break :x e;
                },
                .dense => null,
            };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        self.reset();
        return self;
    }

    pub fn reset(self: *Qwen3_5Moe) void {
        for (self.layers) |*l| switch (l.mixer) {
            .linear => |*lin| lin.reset(),
            .full => {},
        };
    }

    fn norm(self: *const Qwen3_5Moe, out: []f32, x: []const f32, w: []const f32) void {
        if (self.gguf) kernels.rmsnorm(out, x, w, self.eps) else kernels.rmsnormPlusOne(out, x, w, self.eps);
    }

    fn fullAttention(self: *Qwen3_5Moe, f: *Full, pos: usize) void {
        const hd = self.hd;
        model.project(&.{
            .{ .w = f.q, .x = self.xn, .y = self.qg },
            .{ .w = f.k, .x = self.xn, .y = self.k },
            .{ .w = f.v, .x = self.xn, .y = self.v },
        });
        // q_proj packs each head as [query | gate].
        for (0..self.n_head) |h| @memcpy(self.q[h * hd ..][0..hd], self.qg[2 * h * hd ..][0..hd]);
        for (0..self.n_head) |h| self.norm(self.q[h * hd ..][0..hd], self.q[h * hd ..][0..hd], f.q_norm);
        for (0..self.n_kv) |h| self.norm(self.k[h * hd ..][0..hd], self.k[h * hd ..][0..hd], f.k_norm);
        self.rope.apply(self.q, hd, pos);
        self.rope.apply(self.k, hd, pos);
        f.kv.store(pos, self.k, self.v);
        const att = self.att[0 .. self.n_head * hd];
        kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = hd, .hd_v = hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))) }, self.q, f.kv, pos, att, self.scores);
        for (0..self.n_head) |h| {
            const gate = self.qg[(2 * h + 1) * hd ..][0..hd];
            for (att[h * hd ..][0..hd], gate) |*a, g| a.* *= kernels.sigmoid(g);
        }
        model.matvec(f.o, att, self.out);
    }

    pub fn forward(self: *Qwen3_5Moe, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        try self.emb.lookup(m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            self.norm(self.xn, self.x, l.attn_norm);
            switch (l.mixer) {
                .full => |*f| self.fullAttention(f, pos),
                .linear => |*lin| lin.forward(self.delta, self.ds, self.xn, self.out),
            }
            simd.add(self.x, self.out);

            self.norm(self.xn, self.x, l.ffn_norm);
            const f = switch (l.ffn) {
                .dense => |d| {
                    d.forward(self.xn, self.out, .silu, self.s);
                    simd.add(self.x, self.out);
                    continue;
                },
                .moe => |mo| mo,
            };
            const probs = self.probs[0..f.router.rows];
            var sg: [1]f32 = undefined;
            model.project(&.{ .{ .w = f.router, .x = self.xn, .y = probs }, .{ .w = f.shared_gate, .x = self.xn, .y = &sg } });
            kernels.softmax(probs);
            var ids: [64]u32 = undefined;
            var w: [64]f32 = undefined;
            kernels.topk(probs, self.top_k, ids[0..self.top_k]);
            var sum: f32 = 0;
            for (0..self.top_k) |j| {
                w[j] = probs[ids[j]];
                sum += w[j];
            }
            for (w[0..self.top_k]) |*x| x.* /= sum;
            try c.routedExpertsWithShared(m, li, self.xn, ids[0..self.top_k], w[0..self.top_k], self.out, .silu, f.shared, .silu, self.shared_out, self.s);
            simd.axpy(self.out, kernels.sigmoid(sg[0]), self.shared_out);
            simd.add(self.x, self.out);
        }
        self.norm(self.xn, self.x, self.final_norm);
        model.matvec(self.lm_head, self.xn, logits);
    }
};

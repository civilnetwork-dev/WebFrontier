//! MiniMax M3 and M3.1 Flash (minimax_m3_vl; the engines run its text model): GQA with
//! per-head Gemma q/k norms and partial RoPE; on indexed layers a lightning indexer picks,
//! per KV head, the key blocks to attend (max-pooled scores, the newest blocks first); dense
//! SwiGLU-OAI FFNs on the first layers, then sigmoid-routed experts (scaled) plus a shared one.
//! Reference: transformers/models/minimax_m3_vl/modeling_minimax_m3_vl.py; tensor names are the
//! released checkpoint's (`block_sparse_moe.*`, `self_attn.index_*`).
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");

const Indexer = struct {
    q: c.Mat,
    k: c.Mat,
    q_norm: []f32,
    k_norm: []f32,
    /// Indexer keys per position, [cap][dim].
    keys: []f32,
};

const Layer = struct {
    attn_norm: []f32,
    ffn_norm: []f32,
    q: c.Mat,
    k: c.Mat,
    v: c.Mat,
    o: c.Mat,
    q_norm: []f32,
    k_norm: []f32,
    kv: kernels.KvCache,
    indexer: ?Indexer,
    ffn: union(enum) {
        dense: c.Mlp,
        moe: struct { router: c.Mat, bias: []f32, shared: c.Mlp },
    },
};

pub const MiniMaxM3 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    final_norm: []f32,
    lm_head: c.Mat,
    rope: kernels.Rope,
    router: c.Router,
    act: c.Act,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    ix_heads: usize,
    ix_dim: usize,
    block: usize,
    topk_blocks: usize,
    local_blocks: usize,
    x: []f32,
    xn: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    out: []f32,
    shared_out: []f32,
    scores: []f32,
    probs: []f32,
    iq: []f32,
    blocks: []f32,
    allow: []bool,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*MiniMaxM3 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(MiniMaxM3);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const n_kv = cfg.usize_("num_key_value_heads", n_head);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_local_experts", 0);
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-6));
        const cap = m.opts.max_ctx;
        // Released configs keep the indexer settings in sparse_attention_config.
        const sp = cfg.obj("sparse_attention_config");
        const ix = struct {
            fn get(cf: model.Config, s: ?model.Config, hf: []const u8, release: []const u8, d: usize) usize {
                return cf.usize_(hf, if (s) |x| x.usize_(release, d) else d);
            }
        }.get;
        const ix_heads = ix(cfg, sp, "index_n_heads", "sparse_num_index_heads", n_kv);
        const ix_dim = ix(cfg, sp, "index_head_dim", "sparse_index_dim", 128);
        const block = ix(cfg, sp, "index_block_size", "sparse_block_size", 128);
        if (ix_heads != n_kv) return error.UnsupportedModel; // each KV head uses one indexer head
        const rot = cfg.usize_("rotary_dim", 0);
        const ff = @max(cfg.usize_("intermediate_size", 0), cfg.usize_("dense_intermediate_size", 0), cfg.usize_("shared_intermediate_size", 0));
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .final_norm = try m.vec("model.norm.weight"),
            .lm_head = if (m.has("lm_head.weight") and !cfg.flag("tie_word_embeddings", false)) try m.mat("lm_head.weight") else try m.mat("model.embed_tokens.weight"),
            .rope = try .init(gpa, cfg, hd, .{ .partial = if (rot > 0) @as(f64, @floatFromInt(rot)) / @as(f64, @floatFromInt(hd)) else null }),
            .router = .init(cfg),
            .act = .{ .swiglu_oai = .{ .alpha = @floatCast(cfg.float("swiglu_alpha", 1.702)), .limit = @floatCast(cfg.float("swiglu_limit", 7)) } },
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .eps = eps,
            .ix_heads = ix_heads,
            .ix_dim = ix_dim,
            .block = block,
            .topk_blocks = ix(cfg, sp, "index_topk_blocks", "sparse_topk_blocks", 16),
            .local_blocks = ix(cfg, sp, "index_local_blocks", "sparse_local_block", 1),
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .q = try gpa.alloc(f32, n_head * hd),
            .k = try gpa.alloc(f32, n_kv * hd),
            .v = try gpa.alloc(f32, n_kv * hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .scores = try gpa.alloc(f32, n_head * cap),
            .probs = try gpa.alloc(f32, @max(n_expert, 1)),
            .iq = try gpa.alloc(f32, ix_heads * ix_dim + ix_dim),
            .blocks = try gpa.alloc(f32, cap / block + 1),
            .allow = try gpa.alloc(bool, n_kv * cap),
            .s = try .init(gpa, ff, hidden),
        };
        const types = cfg.strs("layer_types");
        const sparse_freq = if (sp) |x| try x.ints(gpa, "sparse_attention_freq") else null;
        const mlp_types = cfg.strs("mlp_layer_types");
        const moe_freq = try cfg.ints(gpa, "moe_layer_freq");
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const indexed = if (types) |t| std.mem.eql(u8, t[i].string, "indexed_attention") else if (sparse_freq) |f| f[i] != 0 else false;
            const sparse = if (mlp_types) |t| std.mem.eql(u8, t[i].string, "sparse") else if (moe_freq) |f| f[i] != 0 else true;
            l.* = .{
                .attn_norm = try m.vec(c.name(&b, "model.layers.{d}.input_layernorm.weight", i)),
                .ffn_norm = try m.vec(c.name(&b, "model.layers.{d}.post_attention_layernorm.weight", i)),
                .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.q_norm.weight", i)),
                .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.k_norm.weight", i)),
                .kv = try .init(gpa, cap, n_kv * hd, n_kv * hd),
                .indexer = if (indexed) .{
                    .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.index_q_proj.weight", i)),
                    .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.index_k_proj.weight", i)),
                    .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.index_q_norm.weight", i)),
                    .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.index_k_norm.weight", i)),
                    .keys = try gpa.alloc(f32, cap * ix_dim),
                } else null,
                .ffn = if (sparse) .{ .moe = .{
                    .router = try m.mat(c.name(&b, "model.layers.{d}.block_sparse_moe.gate.weight", i)),
                    .bias = try m.vec(c.name(&b, "model.layers.{d}.block_sparse_moe.e_score_correction_bias", i)),
                    .shared = try c.Mlp.init(m, c.name(&b, "model.layers.{d}.block_sparse_moe.shared_experts", i)),
                } } else .{ .dense = try c.Mlp.init(m, c.name(&b, "model.layers.{d}.mlp", i)) },
            };
            experts[i] = switch (l.ffn) {
                .dense => null,
                .moe => |f| x: {
                    var e = try c.expertLayerNamed(m, i, n_expert, "model.layers.{d}.block_sparse_moe", c.w123);
                    e.router = .{ .w = f.router, .score = .sigmoid, .bias = f.bias };
                    break :x e;
                },
            };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, self.router.top_k, hidden);
        return self;
    }

    /// Per KV head: the key blocks the indexer keeps for the query at `pos`, as `allow` flags.
    fn select(self: *MiniMaxM3, ix: *Indexer, pos: usize) void {
        const d = self.ix_dim;
        const iq = self.iq[0 .. self.ix_heads * d];
        const ik = self.iq[self.ix_heads * d ..][0..d];
        model.project(&.{ .{ .w = ix.q, .x = self.xn, .y = iq }, .{ .w = ix.k, .x = self.xn, .y = ik } });
        var h: usize = 0;
        while (h < iq.len) : (h += d) kernels.rmsnormPlusOne(iq[h..][0..d], iq[h..][0..d], ix.q_norm, self.eps);
        kernels.rmsnormPlusOne(ik, ik, ix.k_norm, self.eps);
        self.rope.apply(iq, d, pos);
        self.rope.apply(ik, d, pos);
        @memcpy(ix.keys[pos * d ..][0..d], ik);

        const cap = self.m.opts.max_ctx;
        const nb = pos / self.block + 1;
        const blocks = self.blocks[0..nb];
        for (0..self.ix_heads) |hh| {
            const q = iq[hh * d ..][0..d];
            @memset(blocks, -std.math.inf(f32));
            for (0..pos + 1) |j| {
                const s = simd.dot(q, ix.keys[j * d ..][0..d]);
                blocks[j / self.block] = @max(blocks[j / self.block], s);
            }
            // The newest `local_blocks` blocks come first.
            for (0..@min(self.local_blocks, nb)) |back| blocks[nb - 1 - back] = std.math.inf(f32);
            var keep: [256]u32 = undefined;
            const k = @min(self.topk_blocks, nb, keep.len);
            kernels.topk(blocks, k, keep[0..k]);
            const allow = self.allow[hh * cap ..][0 .. pos + 1];
            @memset(allow, false);
            for (keep[0..k]) |bi| {
                const start = bi * self.block;
                @memset(allow[start..@min(start + self.block, pos + 1)], true);
            }
        }
    }

    pub fn forward(self: *MiniMaxM3, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        const hd = self.hd;
        try self.emb.lookup(m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            kernels.rmsnormPlusOne(self.xn, self.x, l.attn_norm, self.eps);
            model.project(&.{
                .{ .w = l.q, .x = self.xn, .y = self.q },
                .{ .w = l.k, .x = self.xn, .y = self.k },
                .{ .w = l.v, .x = self.xn, .y = self.v },
            });
            var h: usize = 0;
            while (h < self.q.len) : (h += hd) kernels.rmsnormPlusOne(self.q[h..][0..hd], self.q[h..][0..hd], l.q_norm, self.eps);
            h = 0;
            while (h < self.k.len) : (h += hd) kernels.rmsnormPlusOne(self.k[h..][0..hd], self.k[h..][0..hd], l.k_norm, self.eps);
            self.rope.apply(self.q, hd, pos);
            self.rope.apply(self.k, hd, pos);
            l.kv.store(pos, self.k, self.v);
            if (l.indexer) |*ix| self.select(ix, pos);
            kernels.attend(.{
                .n_head = self.n_head,
                .n_kv = self.n_kv,
                .hd_k = hd,
                .hd_v = hd,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                .allow = if (l.indexer != null) self.allow else null,
            }, self.q, l.kv, pos, self.att, self.scores);
            model.matvec(l.o, self.att, self.out);
            simd.add(self.x, self.out);

            kernels.rmsnormPlusOne(self.xn, self.x, l.ffn_norm, self.eps);
            switch (l.ffn) {
                .dense => |d| d.forward(self.xn, self.out, self.act, self.s),
                .moe => |f| {
                    model.matvec(f.router, self.xn, self.probs);
                    var ids: [64]u32 = undefined;
                    var w: [64]f32 = undefined;
                    const k = self.router.top_k;
                    self.router.route(self.probs, f.bias, ids[0..k], w[0..k]);
                    try c.routedExpertsWithShared(m, li, self.xn, ids[0..k], w[0..k], self.out, self.act, f.shared, self.act, self.shared_out, self.s);
                    simd.add(self.out, self.shared_out);
                },
            }
            simd.add(self.x, self.out);
        }
        kernels.rmsnormPlusOne(self.xn, self.x, self.final_norm, self.eps);
        model.matvec(self.lm_head, self.xn, logits);
    }
};

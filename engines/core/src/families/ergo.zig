//! Amazon Ergo: GQA with per-head q/k RMSNorm, RoPE only in sliding-window layers (global
//! layers are NoPE, optionally with a q/k scale), sandwich norms with learned residual gates,
//! squared-ReLU FFNs, sigmoid-routed experts each followed by its own output RMSNorm, and a
//! normalized shared expert. Reference: transformers/models/ergo/modeling_ergo.py; tensor
//! names and (in, out) layouts are the original checkpoint's.
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const quant = @import("../quant.zig");
const simd = @import("../simd.zig");

const Mat = model.Mat;

const Moe = struct {
    /// [hidden][experts]
    router: Mat,
    bias: ?[]f32,
    /// [experts][hidden]
    expert_norm: Mat,
    /// [hidden][shared_ff] and [shared_ff][hidden]
    shared_up: Mat,
    shared_down: Mat,
    shared_norm: []f32,
};

const Layer = struct {
    sliding: bool,
    qkv: Mat,
    o: Mat,
    q_norm: []f32,
    k_norm: []f32,
    kv: kernels.KvCache,
    attn_norm: []f32,
    post_attn_norm: []f32,
    ffn_norm: []f32,
    post_ffn_norm: []f32,
    attn_gate: []f32,
    ffn_gate: []f32,
    mlp: union(enum) { dense: struct { up: Mat, down: Mat }, moe: Moe },
};

pub const Ergo = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    rope: ?kernels.Rope,
    router: c.Router,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    window: usize,
    qk_scale: f32,
    eps: f32,
    x: []f32,
    xn: []f32,
    qkv: []f32,
    att: []f32,
    out: []f32,
    acc: []f32,
    ff: []f32,
    probs: []f32,
    scores: []f32,

    pub fn load(m: *c.Model) !*Ergo {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Ergo);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const n_kv = cfg.usize_("num_key_value_heads", n_head);
        const hd = hidden / n_head;
        const n_expert = cfg.usize_("num_experts", 0);
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-12));
        const window = cfg.usize_("sliding_window", cfg.usize_("local_attention_window", 512));
        const max_ctx = m.opts.max_ctx;
        const every = cfg.usize_("global_attention_every_n_layers", 4);
        const n_dense = cfg.usize_("num_dense_blocks", 1);
        const ff = @max(cfg.usize_("first_dense_intermediate_size", 0), @max(cfg.usize_("moe_intermediate_size", 0), cfg.usize_("shared_intermediate_size", 0)));
        // rope_parameters per layer type; global layers carry none.
        var rope: ?kernels.Rope = null;
        const rp = cfg.obj("rope_parameters");
        const sliding_rp = if (rp) |p| p.obj("sliding_attention") orelse (if (p.get("rope_type") != null) p else null) else null;
        if (sliding_rp) |p| {
            rope = try kernels.Rope.init(gpa, cfg, hd, .{ .params = p, .theta = p.float("rope_theta", 1e6), .partial = 1 });
            rope.?.interleaved = true;
        }
        const gscale = cfg.float("global_attention_scale", 0);
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "tok_embeddings.weight"),
            .head = try .init(m, "norm.weight", "output.weight", "tok_embeddings.weight", eps),
            .rope = rope,
            .router = .{ .top_k = cfg.usize_("num_experts_per_tok", 8), .scaling = @floatCast(cfg.float("moe_routed_scaling_factor", @sqrt(8.0))) },
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .window = window,
            .qk_scale = if (gscale > 0) @floatCast(@sqrt(gscale)) else 1,
            .eps = eps,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .qkv = try gpa.alloc(f32, (n_head + 2 * n_kv) * hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .out = try gpa.alloc(f32, hidden),
            .acc = try gpa.alloc(f32, hidden),
            .ff = try gpa.alloc(f32, ff),
            .probs = try gpa.alloc(f32, n_expert),
            .scores = try gpa.alloc(f32, n_head * max_ctx),
        };
        const types = cfg.strs("layer_types");
        const mlp_types = cfg.strs("mlp_layer_types");
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const sliding = if (types) |t| std.mem.eql(u8, t[i].string, "sliding_attention") else (i + 1) % every != 0;
            const dense = if (mlp_types) |t| std.mem.eql(u8, t[i].string, "dense") else i < n_dense;
            var pb: [64]u8 = undefined;
            const pre = c.name(&pb, "layers.{d}", i);
            l.* = .{
                .sliding = sliding,
                .qkv = try m.mat(try std.fmt.bufPrint(&b, "{s}.attention.wqkv.weight", .{pre})),
                .o = try m.mat(try std.fmt.bufPrint(&b, "{s}.attention.wo.weight", .{pre})),
                .q_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.attention.q_norm.weight", .{pre})),
                .k_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.attention.k_norm.weight", .{pre})),
                .kv = try .init(gpa, if (sliding) @min(window, max_ctx) else max_ctx, n_kv * hd, n_kv * hd),
                .attn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.attention_norm.weight", .{pre})),
                .post_attn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_norm.weight", .{pre})),
                .ffn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.ffn_norm.weight", .{pre})),
                .post_ffn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_ffn_norm.weight", .{pre})),
                .attn_gate = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_residual.scale", .{pre})),
                .ffn_gate = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_ffn_residual.scale", .{pre})),
                .mlp = if (dense) .{ .dense = .{
                    .up = try m.mat(try std.fmt.bufPrint(&b, "{s}.feed_forward.up.weight", .{pre})),
                    .down = try m.mat(try std.fmt.bufPrint(&b, "{s}.feed_forward.down.weight", .{pre})),
                } } else .{ .moe = .{
                    .router = try m.mat(try std.fmt.bufPrint(&b, "{s}.feed_forward.gate_kernel", .{pre})),
                    .bias = try m.optVec(try std.fmt.bufPrint(&b, "{s}.feed_forward.router_bias", .{pre})),
                    .expert_norm = try m.matCpu(try std.fmt.bufPrint(&b, "{s}.feed_forward.expert_output_norm.scale", .{pre})),
                    .shared_up = try m.mat(try std.fmt.bufPrint(&b, "{s}.feed_forward.shared_up_proj", .{pre})),
                    .shared_down = try m.mat(try std.fmt.bufPrint(&b, "{s}.feed_forward.shared_down_proj", .{pre})),
                    .shared_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.feed_forward.shared_expert_output_norm.scale", .{pre})),
                } },
            };
            experts[i] = if (dense) null else .{
                .n = n_expert,
                .up = (try model.expertProj(m, n_expert, &.{}, try std.fmt.bufPrint(&b, "{s}.feed_forward.up_proj", .{pre}))) orelse return error.MissingTensor,
                .down = (try model.expertProj(m, n_expert, &.{}, try std.fmt.bufPrint(&b2, "{s}.feed_forward.down_proj", .{pre}))) orelse return error.MissingTensor,
                .router = .{ .w = l.mlp.moe.router, .transposed = true, .score = .sigmoid, .bias = l.mlp.moe.bias },
            };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    fn relu2(x: []f32) void {
        for (x) |*v| v.* = if (v.* > 0) v.* * v.* else 0;
    }

    /// h = branch * y + residual_gate * h, branch = sigmoid(w), residual_gate =
    /// sqrt(1 + branch) * exp(-softplus(w) / 2)
    fn residualGate(w: []const f32, y: []const f32, h: []f32) void {
        for (h, y, w) |*r, v, g| {
            const br = kernels.sigmoid(g);
            r.* = br * v + @sqrt(1 + br) * @exp(-0.5 * kernels.softplus(g)) * r.*;
        }
    }

    fn attention(self: *Ergo, l: *Layer, pos: usize) void {
        const hd = self.hd;
        const q = self.qkv[0 .. self.n_head * hd];
        const k = self.qkv[self.n_head * hd ..][0 .. self.n_kv * hd];
        const v = self.qkv[(self.n_head + self.n_kv) * hd ..][0 .. self.n_kv * hd];
        model.matvec(l.qkv, self.xn, self.qkv);
        kernels.rmsnormHeads(q, hd, l.q_norm, self.eps);
        kernels.rmsnormHeads(k, hd, l.k_norm, self.eps);
        if (l.sliding) {
            if (self.rope) |r| {
                r.apply(q, hd, pos);
                r.apply(k, hd, pos);
            }
        } else if (self.qk_scale != 1) {
            simd.scale(q, self.qk_scale);
            simd.scale(k, self.qk_scale);
        }
        l.kv.store(pos, k, v);
        const first = if (l.sliding) (pos + 1) -| self.window else 0;
        kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = hd, .hd_v = hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .first = first }, q, l.kv, pos, self.att, self.scores);
        model.matvec(l.o, self.att, self.out);
    }

    fn moe(self: *Ergo, mo: Moe, li: usize) !void {
        const hdim = self.out.len;
        const lg = self.probs[0..mo.router.cols];
        model.matvecT(mo.router, self.xn, lg);
        var ids: [64]u32 = undefined;
        var w: [64]f32 = undefined;
        const k = self.router.top_k;
        self.router.route(lg, mo.bias, &ids, &w);
        var views: [64]model.ExpertView = undefined;
        try self.m.experts.fetch(&self.m.stats, li, ids[0..k], self.xn, views[0..k]);
        var norm_w: [16384]f32 = undefined;
        var jobs: [64]model.Projection = undefined;
        for (views[0..k], 0..) |view, i| {
            // Quantized checkpoints store experts (out, in); bf16 ones (in, out).
            const rowmajor = view.up.dtype.isSplit();
            const ff = if (rowmajor) view.up.rows else view.up.cols;
            jobs[i] = .{ .w = view.up, .x = self.xn, .y = self.m.experts.activations[i * ff ..][0..ff], .transposed = !rowmajor };
        }
        model.project(jobs[0..k]);
        for (views[0..k], jobs[0..k], 0..) |view, *j, i| {
            relu2(j.y);
            j.* = .{ .w = view.down, .x = j.y, .y = self.m.experts.outputs[i * hdim ..][0..hdim], .transposed = j.transposed };
        }
        model.project(jobs[0..k]);
        @memset(self.out, 0);
        for (jobs[0..k], ids[0..k], w[0..k]) |j, e, we| {
            mo.expert_norm.dequant(e, 0, norm_w[0..hdim]);
            kernels.rmsnorm(j.y, j.y, norm_w[0..hdim], self.eps);
            simd.axpy(self.out, we, j.y);
        }
        const sf = self.ff[0..mo.shared_up.cols];
        model.matvecT(mo.shared_up, self.xn, sf);
        relu2(sf);
        model.matvecT(mo.shared_down, sf, self.acc);
        kernels.rmsnorm(self.acc, self.acc, mo.shared_norm, self.eps);
        simd.add(self.out, self.acc);
    }

    pub fn forward(self: *Ergo, token: u32, pos: usize, logits: []f32) !void {
        try self.emb.lookup(self.m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            kernels.rmsnorm(self.xn, self.x, l.attn_norm, self.eps);
            self.attention(l, pos);
            kernels.rmsnorm(self.out, self.out, l.post_attn_norm, self.eps);
            residualGate(l.attn_gate, self.out, self.x);
            kernels.rmsnorm(self.xn, self.x, l.ffn_norm, self.eps);
            switch (l.mlp) {
                .dense => |d| {
                    const f = self.ff[0..d.up.rows];
                    model.matvec(d.up, self.xn, f);
                    relu2(f);
                    model.matvec(d.down, f, self.out);
                },
                .moe => |mo| try self.moe(mo, li),
            }
            kernels.rmsnorm(self.out, self.out, l.post_ffn_norm, self.eps);
            residualGate(l.ffn_gate, self.out, self.x);
        }
        self.head.logits(self.x, self.xn, logits);
    }
};

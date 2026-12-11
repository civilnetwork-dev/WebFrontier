//! GLM MoE DSA (GLM-5.x): multi-head latent attention restricted to the tokens a lightning
//! indexer picks (DeepSeek sparse attention), with "shared" layers reusing the previous
//! indexer's pick; sigmoid group-limited routing with a correction bias plus shared experts.
//! Reference: transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py
//!
//! `Dsa` and `Moe` are shared with GLM-5.3 (glm5_next.zig: no RoPE, pooled indexer keys)
//! and Hy4 (hy_v4.zig: learned sinks, sigmoid output gate, indexer RoPE on the tail dims).
//!
//! Attention runs in the absorbed form: the cache holds the normalized latent (kv_lora_rank)
//! and the rotated shared key (qk_rope_head_dim) per token, queries are mapped into the latent
//! space through kv_b_proj's key rows, and values come back out through its value rows.
//! The interleaved RoPE of the reference only permutes the rotated dims of q and k alike, so
//! adjacent-pair rotation gives the same dot products.
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const quant = @import("../quant.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");
const gpu = @import("../gpu.zig");
const pager = @import("../pager.zig");

const Mat = model.Mat;
const max_latent = 8192;

pub const Indexer = struct {
    wq_b: Mat,
    wk: Mat,
    k_norm_w: []f32,
    k_norm_b: ?[]f32,
    weights: Mat,
    /// Pooled indexers: per-channel softmax gate and position bias of each group member.
    gate: ?Mat,
    ape: ?[]f32,
    /// Pooled indexers: the current group's keys and gates.
    tail_k: []f32,
    tail_g: []f32,
    /// Key of every position (or of every complete group when pooled).
    keys: []f32,
};

pub const Attn = struct {
    q_a: Mat,
    q_a_b: ?[]f32,
    q_a_norm: []f32,
    q_b: Mat,
    kv_a: Mat,
    kv_a_b: ?[]f32,
    kv_a_norm: []f32,
    /// Fused `[n_head*(nope+vd), lora]` (safetensors), or split `k_b` `[n_head*lora, nope]` + `v_b` `[n_head*vd, lora]` (GGUF).
    kv_b: ?Mat,
    k_b: ?Mat,
    v_b: ?Mat,
    o: Mat,
    o_b: ?[]f32,
    /// Hy4: per-head sink logit and sigmoid output gate (n_head * v_head_dim).
    sinks: ?[]f32,
    gate: ?Mat,
    /// Normalized latent of every position (kv_lora_rank each).
    lat: []f32,
    /// Rotated shared rope key of every position.
    kr: []f32,
    indexer: ?Indexer,
};

/// Latent attention over indexer-selected positions, with its scratch.
pub const Dsa = struct {
    n_head: usize,
    nope: usize,
    rd: usize,
    vd: usize,
    lora: usize,
    scale: f32,
    norm_eps: f32,
    ih: usize,
    ihd: usize,
    topk_tokens: usize,
    /// Positions per indexer key (1: every token is a candidate).
    group: usize,
    max_ctx: usize,
    rope_q: ?kernels.Rope,
    rope_k: ?kernels.Rope,
    rope_i: ?kernels.Rope,
    index_eps: f32,
    q_res: []f32,
    q: []f32,
    kv: []f32,
    qc: []f32,
    ctx: []f32,
    att: []f32,
    gate: []f32,
    scores: []f32,
    max_sel: usize,
    iq: []f32,
    iw: []f32,
    iscore: []f32,
    gidx: []u32,
    sel_buf: []u32,
    /// The last full indexer's pick, reused by "shared" layers.
    sel: []u32,

    /// `rope`: GLM-5 rotates qk_rope_head_dim dims; GLM-5.3 is NoPE. `norm_eps` is the
    /// q_a/kv_a RMSNorm epsilon; the indexer rotates its first (or `index_rope_tail`: last)
    /// dims and normalizes keys with `index_eps`. Hy4-flash overrides the head count, the RoPE
    /// parameters and the most positions one query may see per layer type.
    pub fn init(m: *c.Model, o: struct { rope: bool, norm_eps: f32, index_rope_tail: bool = false, index_eps: f32 = 1e-6, n_head: ?usize = null, rope_params: ?model.Config = null, max_sel: ?usize = null }) !Dsa {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const n_head = o.n_head orelse cfg.usize_("num_attention_heads", 0);
        const nope = cfg.usize_("qk_nope_head_dim", 192);
        const rd = if (o.rope) cfg.usize_("qk_rope_head_dim", 64) else 0;
        const vd = cfg.usize_("v_head_dim", 256);
        const lora = cfg.usize_("kv_lora_rank", 512);
        if (lora > max_latent) return error.UnsupportedModel;
        const max_ctx = m.opts.max_ctx;
        const ih = cfg.usize_("index_n_heads", 32);
        const ihd = cfg.usize_("index_head_dim", 128);
        const topk_tokens = cfg.usize_("index_topk", 2048);
        const group = @max(cfg.usize_("index_kpool", 1), 1);
        if (group > 1 and !cfg.flag("index_kpool_always_select_tail", true)) return error.UnsupportedModel;
        const max_sel = @min(o.max_sel orelse topk_tokens + group - 1, max_ctx);

        var rope_q: ?kernels.Rope = null;
        var rope_k: ?kernels.Rope = null;
        var rope_i: ?kernels.Rope = null;
        var scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(nope + rd)));
        if (o.rope) {
            var r = try kernels.Rope.init(gpa, cfg, rd, .{ .partial = 1, .params = o.rope_params });
            r.interleaved = true;
            rope_k = r;
            rope_i = r;
            rope_i.?.tail = o.index_rope_tail;
            r.tail = true;
            rope_q = r;
            // yarn folds mscale_all_dim into the softmax scale as well (yarn_apply_mscale).
            if (o.rope_params orelse cfg.obj("rope_parameters") orelse cfg.obj("rope_scaling")) |p| {
                const kind = p.str("rope_type") orelse p.str("type") orelse "default";
                const mad = p.float("mscale_all_dim", 0);
                const factor = p.float("factor", 1);
                if (!std.mem.eql(u8, kind, "default") and mad != 0 and factor > 1) {
                    const ms = 0.1 * mad * @log(factor) + 1;
                    scale *= ms * ms;
                }
            }
        }
        const n_groups = max_ctx / group + 1;
        return .{
            .n_head = n_head,
            .nope = nope,
            .rd = rd,
            .vd = vd,
            .lora = lora,
            .scale = @floatCast(scale),
            .norm_eps = o.norm_eps,
            .ih = ih,
            .ihd = ihd,
            .topk_tokens = topk_tokens,
            .group = group,
            .max_ctx = max_ctx,
            .rope_q = rope_q,
            .rope_k = rope_k,
            .rope_i = rope_i,
            .index_eps = o.index_eps,
            .q_res = try gpa.alloc(f32, cfg.usize_("q_lora_rank", 2048)),
            .q = try gpa.alloc(f32, n_head * (nope + rd)),
            .kv = try gpa.alloc(f32, lora + rd),
            .qc = try gpa.alloc(f32, n_head * lora),
            .ctx = try gpa.alloc(f32, n_head * lora),
            .att = try gpa.alloc(f32, n_head * vd),
            .gate = try gpa.alloc(f32, n_head * vd),
            .scores = try gpa.alloc(f32, n_head * (max_sel + 1)),
            .max_sel = max_sel,
            .iq = try gpa.alloc(f32, ih * ihd),
            .iw = try gpa.alloc(f32, ih),
            .iscore = try gpa.alloc(f32, n_groups),
            .gidx = try gpa.alloc(u32, n_groups),
            .sel_buf = try gpa.alloc(u32, max_ctx),
            .sel = &.{},
        };
    }

    /// One layer's weights and caches under `pre` (`...layers.N.self_attn`).
    pub fn layer(self: *const Dsa, m: *c.Model, pre: []const u8, full: bool) !Attn {
        const gpa = m.gpa;
        const ihd = self.ihd;
        var b: [192]u8 = undefined;
        const pooled = self.group > 1;
        const has_kvb = m.has(try std.fmt.bufPrint(&b, "{s}.kv_b_proj.weight", .{pre}));
        const a: Attn = .{
            .q_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.q_a_proj.weight", .{pre})),
            .q_a_b = try m.optVec(try std.fmt.bufPrint(&b, "{s}.q_a_proj.bias", .{pre})),
            .q_a_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.q_a_layernorm.weight", .{pre})),
            .q_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.q_b_proj.weight", .{pre})),
            .kv_a = try m.mat(try std.fmt.bufPrint(&b, "{s}.kv_a_proj_with_mqa.weight", .{pre})),
            .kv_a_b = try m.optVec(try std.fmt.bufPrint(&b, "{s}.kv_a_proj_with_mqa.bias", .{pre})),
            .kv_a_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.kv_a_layernorm.weight", .{pre})),
            .kv_b = if (has_kvb) try m.mat(try std.fmt.bufPrint(&b, "{s}.kv_b_proj.weight", .{pre})) else null,
            .k_b = if (!has_kvb) try m.mat(try std.fmt.bufPrint(&b, "{s}.k_b_proj.weight", .{pre})) else null,
            .v_b = if (!has_kvb) try m.mat(try std.fmt.bufPrint(&b, "{s}.v_b_proj.weight", .{pre})) else null,
            .o = try m.mat(try std.fmt.bufPrint(&b, "{s}.o_proj.weight", .{pre})),
            .o_b = try m.optVec(try std.fmt.bufPrint(&b, "{s}.o_proj.bias", .{pre})),
            .sinks = (try m.optVec(try std.fmt.bufPrint(&b, "{s}.learnable_sink_param", .{pre}))) orelse try m.optVec(try std.fmt.bufPrint(&b, "{s}.sinks", .{pre})),
            .gate = (try m.optMat(try std.fmt.bufPrint(&b, "{s}.linear_gate.weight", .{pre}))) orelse try m.optMat(try std.fmt.bufPrint(&b, "{s}.gate_proj.weight", .{pre})),
            // shortcut: f32 latent cache, 2.3 KB per token per layer at GLM-5 sizes; store bf16 if memory binds.
            .lat = try gpa.alloc(f32, self.max_ctx * self.lora),
            .kr = try gpa.alloc(f32, self.max_ctx * self.rd),
            .indexer = if (full) .{
                .wq_b = try m.mat(try std.fmt.bufPrint(&b, "{s}.indexer.wq_b.weight", .{pre})),
                .wk = try m.mat(try std.fmt.bufPrint(&b, "{s}.indexer.wk.weight", .{pre})),
                .k_norm_w = try m.vec(try std.fmt.bufPrint(&b, "{s}.indexer.k_norm.weight", .{pre})),
                .k_norm_b = try m.optVec(try std.fmt.bufPrint(&b, "{s}.indexer.k_norm.bias", .{pre})),
                .weights = try m.mat(try std.fmt.bufPrint(&b, "{s}.indexer.weights_proj.weight", .{pre})),
                .gate = if (pooled) try m.mat(try std.fmt.bufPrint(&b, "{s}.indexer.index_kpool_compress_gate", .{pre})) else null,
                .ape = if (pooled) try m.vec(try std.fmt.bufPrint(&b, "{s}.indexer.index_kpool_compress_ape", .{pre})) else null,
                .tail_k = try gpa.alloc(f32, self.group * ihd),
                .tail_g = try gpa.alloc(f32, self.group * ihd),
                .keys = try gpa.alloc(f32, (self.max_ctx / self.group + 1) * ihd),
            } else null,
        };
        // Every head reads its own rows of these at once.
        for ([_]?Mat{ a.kv_b, a.k_b, a.v_b }) |w| if (w) |x| pager.reserve(x, x.rows);
        return a;
    }

    const ScoreCtx = struct { self: *Dsa, keys: []const f32 };

    fn scoreRange(ctx: ScoreCtx, s: usize, e: usize) void {
        const d = ctx.self;
        const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(d.ihd)));
        for (s..e) |t| {
            const k = ctx.keys[t * d.ihd ..][0..d.ihd];
            var acc: f32 = 0;
            for (0..d.ih) |h| acc += d.iw[h] * @max(simd.dot(d.iq[h * d.ihd ..][0..d.ihd], k) * sc, 0);
            d.iscore[t] = acc;
        }
    }

    /// Lightning indexer: pick the positions this token attends to. Pooled indexers score
    /// complete groups (keys mixed by a per-channel softmax gate) and always keep the
    /// current partial group. When `preprojected` is true, `wq_b`, `wk`, `gate` and `weights`
    /// already ran in the caller's batched `model.project`.
    fn index(self: *Dsa, ix: Indexer, xn: []const f32, pos: usize, preprojected: bool) void {
        const ihd = self.ihd;
        const g = self.group;
        const k = if (g == 1) ix.keys[pos * ihd ..][0..ihd] else ix.tail_k[(pos % g) * ihd ..][0..ihd];
        if (!preprojected) {
            var pjobs: [3]model.Projection = undefined;
            var np: usize = 0;
            pjobs[np] = .{ .w = ix.wq_b, .x = self.q_res, .y = self.iq };
            np += 1;
            pjobs[np] = .{ .w = ix.wk, .x = xn, .y = k };
            np += 1;
            if (g > 1) {
                pjobs[np] = .{ .w = ix.gate.?, .x = xn, .y = ix.tail_g[(pos % g) * ihd ..][0..ihd] };
                np += 1;
            }
            model.project(pjobs[0..np]);
        }
        if (self.rope_i) |r| r.apply(self.iq, ihd, pos);
        kernels.layernorm(k, k, ix.k_norm_w, ix.k_norm_b, self.index_eps);
        if (self.rope_i) |r| r.apply(k, ihd, pos);
        if (g > 1) {
            if ((pos + 1) % g == 0) {
                const key = ix.keys[(pos / g) * ihd ..][0..ihd];
                var w: [64]f32 = undefined;
                for (0..ihd) |ch| {
                    for (0..g) |j| w[j] = ix.tail_g[j * ihd + ch] + ix.ape.?[j * ihd + ch];
                    kernels.softmax(w[0..g]);
                    var acc: f32 = 0;
                    for (0..g) |j| acc += w[j] * ix.tail_k[j * ihd + ch];
                    key[ch] = acc;
                }
            }
        }
        const n = pos + 1;
        const done = n / g;
        if (done <= self.topk_tokens / g) {
            for (self.sel_buf[0..n], 0..) |*v, t| v.* = @intCast(t);
            self.sel = self.sel_buf[0..n];
            return;
        }
        if (!preprojected) model.matvec(ix.weights, xn, self.iw);
        simd.scale(self.iw, 1.0 / @sqrt(@as(f32, @floatFromInt(self.ih))));
        pool.parallelFor(done, 64, ScoreCtx{ .self = self, .keys = ix.keys }, scoreRange);
        const picked = kernels.topkMany(self.iscore[0..done], self.topk_tokens / g, self.gidx);
        var len: usize = 0;
        for (picked) |gi| for (0..g) |j| {
            self.sel_buf[len] = @intCast(gi * g + j);
            len += 1;
        };
        for (done * g..n) |t| {
            self.sel_buf[len] = @intCast(t);
            len += 1;
        }
        self.sel = self.sel_buf[0..len];
    }

    /// `w`: the half of kv_b a pass over the heads uses.
    const HeadCtx = struct { self: *Dsa, a: *const Attn, w: Mat = undefined };

    fn headRange(ctx: HeadCtx, s: usize, e: usize) void {
        for (s..e) |h| ctx.self.attendHead(ctx.a, h);
    }

    fn headQueryRange(ctx: HeadCtx, s: usize, e: usize) void {
        for (s..e) |h| ctx.self.headQuery(ctx.a, ctx.w, h);
    }

    fn headValueRange(ctx: HeadCtx, s: usize, e: usize) void {
        for (s..e) |h| ctx.self.headValue(ctx.a, ctx.w, h);
    }

    fn headLatentRange(ctx: HeadCtx, s: usize, e: usize) void {
        for (s..e) |h| ctx.self.attendHeadLatent(ctx.a, h);
    }

    /// Softmax + latent aggregation for one head once `self.qc[h]` is ready.
    fn attendHeadLatent(self: *Dsa, a: *const Attn, h: usize) void {
        const L = self.lora;
        const qkd = self.nope + self.rd;
        const q_rot = self.q[h * qkd + self.nope ..][0..self.rd];
        const qc = self.qc[h * L ..][0..L];
        const n = self.sel.len;
        const with_sink = self.scores[h * (self.max_sel + 1) ..][0 .. n + @intFromBool(a.sinks != null)];
        const sc = with_sink[0..n];
        for (self.sel, sc) |t, *v| {
            var dot = simd.dot(qc, a.lat[t * L ..][0..L]);
            if (self.rd > 0) dot += simd.dot(q_rot, a.kr[t * self.rd ..][0..self.rd]);
            v.* = dot * self.scale;
        }
        if (a.sinks) |s| with_sink[n] = s[h];
        kernels.softmax(with_sink);
        const ctx = self.ctx[h * L ..][0..L];
        @memset(ctx, 0);
        for (self.sel, sc) |t, p| simd.axpy(ctx, p, a.lat[t * L ..][0..L]);
    }

    /// Head h's query in latent space: qc = k_b q, or kv_b^T q over the head's key rows.
    fn headQuery(self: *Dsa, a: *const Attn, w: Mat, h: usize) void {
        const L = self.lora;
        const q = self.q[h * (self.nope + self.rd) ..][0..self.nope];
        const qc = self.qc[h * L ..][0..L];
        if (a.kv_b == null) {
            for (qc, 0..) |*v, l| v.* = w.dot(h * L + l, q);
            return;
        }
        var row: [max_latent]f32 = undefined;
        @memset(qc, 0);
        for (q, 0..) |x, i| {
            w.dequant(h * (self.nope + self.vd) + i, 0, row[0..L]);
            simd.axpy(qc, x, row[0..L]);
        }
    }

    /// Head h's value out of its attended latent: att = v_b ctx.
    fn headValue(self: *Dsa, a: *const Attn, w: Mat, h: usize) void {
        const base = if (a.kv_b != null) h * (self.nope + self.vd) + self.nope else h * self.vd;
        const ctx = self.ctx[h * self.lora ..][0..self.lora];
        for (self.att[h * self.vd ..][0..self.vd], 0..) |*v, i| v.* = w.dot(base + i, ctx);
    }

    /// One head over the selected positions, in latent space.
    fn attendHead(self: *Dsa, a: *const Attn, h: usize) void {
        self.headQuery(a, a.kv_b orelse a.k_b.?, h);
        self.attendHeadLatent(a, h);
        self.headValue(a, a.kv_b orelse a.v_b.?, h);
        if (a.gate != null) for (self.att[h * self.vd ..][0..self.vd], self.gate[h * self.vd ..][0..self.vd]) |*v, g| {
            v.* *= kernels.sigmoid(g);
        };
    }

    fn runGpuKvB(self: *Dsa, a: *const Attn, transposed: bool) void {
        const L = self.lora;
        const qkd = self.nope + self.rd;
        var jobs: [256]gpu.Job = undefined;
        var h: usize = 0;
        while (h < self.n_head) {
            const batch = @min(jobs.len, self.n_head - h);
            for (0..batch) |k| {
                const hi = h + k;
                if (a.kv_b) |kvb| {
                    const base = hi * (self.nope + self.vd);
                    jobs[k] = if (transposed)
                        gpu.jobSlice(kvb, base, self.nope, self.q[hi * qkd ..][0..self.nope], self.qc[hi * L ..][0..L], true)
                    else
                        gpu.jobSlice(kvb, base + self.nope, self.vd, self.ctx[hi * L ..][0..L], self.att[hi * self.vd ..][0..self.vd], false);
                } else {
                    jobs[k] = if (transposed)
                        gpu.jobSlice(a.k_b.?, hi * L, L, self.q[hi * qkd ..][0..self.nope], self.qc[hi * L ..][0..L], false)
                    else
                        gpu.jobSlice(a.v_b.?, hi * self.vd, self.vd, self.ctx[hi * L ..][0..L], self.att[hi * self.vd ..][0..self.vd], false);
                }
            }
            gpu.run(jobs[0..batch]);
            h += batch;
        }
    }

    pub fn forward(self: *Dsa, a: *Attn, xn: []const f32, out: []f32, pos: usize) void {
        const L = self.lora;
        // Batch every projection reading `xn` (MLA + optional gate + optional indexer) into 1 GPU call.
        var p1: [6]model.Projection = undefined;
        var n1: usize = 0;
        p1[n1] = .{ .w = a.q_a, .x = xn, .y = self.q_res };
        n1 += 1;
        p1[n1] = .{ .w = a.kv_a, .x = xn, .y = self.kv };
        n1 += 1;
        if (a.gate) |g| {
            p1[n1] = .{ .w = g, .x = xn, .y = self.gate };
            n1 += 1;
        }
        const need_weights = (pos + 1) / self.group > self.topk_tokens / self.group;
        if (a.indexer) |ix| {
            const ihd = self.ihd;
            const g = self.group;
            const k = if (g == 1) ix.keys[pos * ihd ..][0..ihd] else ix.tail_k[(pos % g) * ihd ..][0..ihd];
            p1[n1] = .{ .w = ix.wk, .x = xn, .y = k };
            n1 += 1;
            if (g > 1) {
                p1[n1] = .{ .w = ix.gate.?, .x = xn, .y = ix.tail_g[(pos % g) * ihd ..][0..ihd] };
                n1 += 1;
            }
            if (need_weights) {
                p1[n1] = .{ .w = ix.weights, .x = xn, .y = self.iw };
                n1 += 1;
            }
        }
        model.project(p1[0..n1]);
        if (a.q_a_b) |b| simd.add(self.q_res, b);
        if (a.kv_a_b) |b| simd.add(self.kv, b);
        kernels.rmsnorm(self.q_res, self.q_res, a.q_a_norm, self.norm_eps);
        kernels.rmsnorm(a.lat[pos * L ..][0..L], self.kv[0..L], a.kv_a_norm, self.norm_eps);
        if (self.rope_k) |r| {
            const kr = a.kr[pos * self.rd ..][0..self.rd];
            @memcpy(kr, self.kv[L..][0..self.rd]);
            r.apply(kr, self.rd, pos);
        }
        // Batch q_b and indexer wq_b (both read normalized q_res).
        if (a.indexer) |ix| {
            model.project(&.{
                .{ .w = a.q_b, .x = self.q_res, .y = self.q },
                .{ .w = ix.wq_b, .x = self.q_res, .y = self.iq },
            });
            if (self.rope_q) |r| r.apply(self.q, self.nope + self.rd, pos);
            self.index(ix, xn, pos, true);
        } else {
            model.matvec(a.q_b, self.q_res, self.q);
            if (self.rope_q) |r| r.apply(self.q, self.nope + self.rd, pos);
        }
        self.attendSelected(a, xn, out);
    }

    /// The query, output gate, and the latent and rotated key of `pos` into the layer's cache.
    pub fn project(self: *Dsa, a: *Attn, xn: []const f32, pos: usize) void {
        const L = self.lora;
        var p1: [3]model.Projection = undefined;
        var n1: usize = 0;
        p1[n1] = .{ .w = a.q_a, .x = xn, .y = self.q_res };
        n1 += 1;
        p1[n1] = .{ .w = a.kv_a, .x = xn, .y = self.kv };
        n1 += 1;
        if (a.gate) |g| {
            p1[n1] = .{ .w = g, .x = xn, .y = self.gate };
            n1 += 1;
        }
        model.project(p1[0..n1]);
        if (a.q_a_b) |b| simd.add(self.q_res, b);
        if (a.kv_a_b) |b| simd.add(self.kv, b);
        kernels.rmsnorm(self.q_res, self.q_res, a.q_a_norm, self.norm_eps);
        model.matvec(a.q_b, self.q_res, self.q);
        if (self.rope_q) |r| r.apply(self.q, self.nope + self.rd, pos);
        kernels.rmsnorm(a.lat[pos * L ..][0..L], self.kv[0..L], a.kv_a_norm, self.norm_eps);
        if (self.rope_k) |r| {
            const kr = a.kr[pos * self.rd ..][0..self.rd];
            @memcpy(kr, self.kv[L..][0..self.rd]);
            r.apply(kr, self.rd, pos);
        }
    }

    /// Every head over the positions in `self.sel`, then the output projection.
    pub fn attendSelected(self: *Dsa, a: *Attn, _: []const f32, out: []f32) void {
        const kb = a.kv_b orelse a.k_b.?;
        const vb = a.kv_b orelse a.v_b.?;
        if (kb.gpu != 0 or vb.gpu != 0 or kb.page != null or vb.page != null) {
            // Each half where its matrix is: VRAM or RAM can run out between k_b and v_b.
            if (gpu.enabled and kb.gpu != 0) self.runGpuKvB(a, true) else pool.parallelFor(self.n_head, 1, HeadCtx{ .self = self, .a = a, .w = pager.whole(kb) }, headQueryRange);
            pool.parallelFor(self.n_head, 1, HeadCtx{ .self = self, .a = a }, headLatentRange);
            if (gpu.enabled and vb.gpu != 0) self.runGpuKvB(a, false) else pool.parallelFor(self.n_head, 1, HeadCtx{ .self = self, .a = a, .w = pager.whole(vb) }, headValueRange);
            if (a.gate != null) for (self.att[0 .. self.n_head * self.vd], self.gate[0 .. self.n_head * self.vd]) |*v, g| {
                v.* *= kernels.sigmoid(g);
            };
        } else {
            pool.parallelFor(self.n_head, 1, HeadCtx{ .self = self, .a = a }, headRange);
        }
        model.matvecBias(a.o, a.o_b, self.att, out);
    }
};

pub const Router = c.Router;

/// A sparse layer: router, its correction bias and the shared experts.
pub const Moe = struct {
    router: Mat,
    bias: ?[]f32,
    shared: c.Mlp,

    /// Under `pre` (`...layers.N.mlp`).
    pub fn init(m: *c.Model, pre: []const u8) !Moe {
        return initNamed(m, pre, .{});
    }

    pub fn initNamed(m: *c.Model, pre: []const u8, names: c.ProjNames) !Moe {
        var b: [192]u8 = undefined;
        return .{
            .router = try m.mat(try std.fmt.bufPrint(&b, "{s}.gate.weight", .{pre})),
            .bias = try m.optVec(try std.fmt.bufPrint(&b, "{s}.gate.e_score_correction_bias", .{pre})),
            .shared = try c.Mlp.initNamed(m, try std.fmt.bufPrint(&b, "{s}.shared_experts", .{pre}), names),
        };
    }

    /// For the expert cache's read-ahead: the router as it scores (sigmoid, plus the bias).
    pub fn weights(self: Moe) model.RouterWeights {
        return .{ .w = self.router, .score = .sigmoid, .bias = self.bias };
    }

    /// out = routed experts (`act`) + shared experts (`shared_act`) of `xn`.
    pub fn forward(self: Moe, m: *c.Model, r: Router, li: usize, xn: []const f32, out: []f32, tmp: []f32, logits: []f32, act: c.Act, shared_act: c.Act, s: c.MoeScratch) !void {
        const lg = logits[0..self.router.rows];
        model.matvec(self.router, xn, lg);
        var ids: [64]u32 = undefined;
        var w: [64]f32 = undefined;
        r.route(lg, self.bias, &ids, &w);
        try c.routedExpertsWithShared(m, li, xn, ids[0..r.top_k], w[0..r.top_k], out, act, self.shared, shared_act, tmp, s);
        simd.add(out, tmp);
    }
};

const Layer = struct {
    in_norm: []f32,
    post_norm: []f32,
    attn: Attn,
    mlp: union(enum) { dense: c.Mlp, moe: Moe },
};

/// Per-layer indexer mode: explicit list, an "FS" pattern, or the freq/offset schedule.
pub fn fullIndexer(cfg: model.Config, i: usize) bool {
    if (cfg.strs("indexer_types")) |t| return std.mem.eql(u8, t[i].string, "full");
    if (cfg.str("index_topk_pattern")) |p| return p[i] == 'F';
    const freq = @max(cfg.usize_("index_topk_freq", 1), 1);
    const offset = cfg.usize_("index_skip_topk_offset", 2);
    return (@max(i + 1, offset) - offset) % freq == 0;
}

/// Per-layer FFN kind: explicit list, else the first `first_k_dense_replace` are dense.
pub fn sparseMlp(cfg: model.Config, i: usize) bool {
    if (cfg.strs("mlp_layer_types")) |t| return std.mem.eql(u8, t[i].string, "sparse");
    return i >= cfg.usize_("first_k_dense_replace", 3);
}

pub const GlmMoeDsa = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    dsa: Dsa,
    router: Router,
    eps: f32,
    x: []f32,
    xn: []f32,
    out: []f32,
    shared_out: []f32,
    probs: []f32,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*GlmMoeDsa {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(GlmMoeDsa);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-5));
        const moe_ff = cfg.usize_("moe_intermediate_size", 0);
        const ff = @max(cfg.usize_("intermediate_size", 0), moe_ff * @max(cfg.usize_("n_shared_experts", 1), 1));
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .dsa = try .init(m, .{ .rope = true, .norm_eps = 1e-6 }),
            .router = .init(cfg),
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
        for (self.layers, 0..) |*l, i| {
            var pb: [64]u8 = undefined;
            const pre = c.name(&pb, "model.layers.{d}", i);
            const sparse = if (m.idx.format == .gguf and cfg.strs("mlp_layer_types") == null)
                m.has(try std.fmt.bufPrint(&b, "{s}.mlp.gate.weight", .{pre}))
            else
                sparseMlp(cfg, i);
            const full = if (m.idx.format == .gguf and cfg.strs("indexer_types") == null and cfg.str("index_topk_pattern") == null)
                m.has(try std.fmt.bufPrint(&b, "{s}.self_attn.indexer.wq_b.weight", .{pre}))
            else
                fullIndexer(cfg, i);
            if (i == 0 and !full) return error.UnsupportedModel;
            l.* = .{
                .in_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.input_layernorm.weight", .{pre})),
                .post_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_layernorm.weight", .{pre})),
                .attn = try self.dsa.layer(m, try std.fmt.bufPrint(&b, "{s}.self_attn", .{pre}), full),
                .mlp = if (sparse)
                    .{ .moe = try .init(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre})) }
                else
                    .{ .dense = try c.Mlp.init(m, try std.fmt.bufPrint(&b, "{s}.mlp", .{pre})) },
            };
            experts[i] = if (sparse) try c.expertLayer(m, i, n_expert, "model.layers.{d}.mlp") else null;
            if (sparse) experts[i].?.router = l.mlp.moe.weights();
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), hidden);
        return self;
    }

    pub fn forward(self: *GlmMoeDsa, token: u32, pos: usize, logits: []f32) !void {
        try self.emb.lookup(self.m, token, self.x);
        for (self.layers, 0..) |*l, li| {
            kernels.rmsnorm(self.xn, self.x, l.in_norm, self.eps);
            self.dsa.forward(&l.attn, self.xn, self.out, pos);
            simd.add(self.x, self.out);
            kernels.rmsnorm(self.xn, self.x, l.post_norm, self.eps);
            switch (l.mlp) {
                .dense => |d| d.forward(self.xn, self.out, .silu, self.s),
                .moe => |mo| try mo.forward(self.m, self.router, li, self.xn, self.out, self.shared_out, self.probs, .silu, .silu, self.s),
            }
            simd.add(self.x, self.out);
        }
        self.head.logits(self.x, self.xn, logits);
    }
};

//! Hy4-flash (Tencent, hy_v4_flash): Hy4's gated latent attention with sinks and its
//! comb-free hyper-connections, now with three sliding-window layers (more heads, their own
//! RoPE base) per indexed layer, a pooled compressed indexer in every indexed layer, sandwich
//! norms, routed experts that run in a narrower latent width, and Engram n-gram memories
//! added to the streams.
//! Reference: transformers PR #50903, models/hy_v4_flash/modeling_hy_v4_flash.py. Tensor names
//! are the released checkpoint's (tencent/Hy4-flash), with the transformers names as fallback.
const std = @import("std");
const c = @import("common.zig");
const dsa = @import("glm_moe_dsa.zig");
const model = @import("../model.zig");
const index = @import("../index.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const quant = @import("../quant.zig");
const npy_rng = @import("../npy_rng.zig");

/// torch.nn.RMSNorm's default epsilon for float32 (Engram's norms leave eps unset).
const f32_eps = std.math.floatEps(f32);
const max_ngram = 8;

/// Compressed indexer: token keys pooled per `kpool` positions by a softmax gate, scored
/// against per-head queries; a query keeps the best complete groups plus its own.
const Indexer = struct {
    query: c.Mat,
    head_w: c.Mat,
    token_k: c.Mat,
    token_k_norm: []f32,
    value: c.Mat,
    gate: c.Mat,
    k_norm: []f32,
    /// Gate bias of each group member, [kpool][head_dim].
    ape: []f32,
    /// Normed key of every position, [max_ctx][head_dim].
    tokens: []f32,
    /// Pooled, normed, roped key of every complete group.
    groups: []f32,
};

/// Engram memory: hashed n-grams of the current token index per-head tables; the result is
/// gated per stream by how well the stream matches the memory's key.
const Engram = struct {
    table: index.TensorInfo,
    /// Hash modulus and table offset of each head, n-gram-major.
    sizes: []u64,
    offsets: []u64,
    mult: [max_ngram]u64,
    /// Token id to its normalized-vocabulary id.
    map: []u32,
    head_norms: [][]f32,
    value: c.Mat,
    value_b: []f32,
    keys: []c.Mat,
    keys_b: [][]f32,
    norm_key: [][]f32,
    norm_query: [][]f32,
    pre_gamma: []f32,
    scales: [][]f32,

    fn compressed(self: Engram, t: u32, pad: u32) u64 {
        return self.map[if (t < self.map.len) t else pad];
    }
};

const Layer = struct {
    attn_hc: c.Hc,
    ffn_hc: c.Hc,
    in_norm: []f32,
    attn_norm: []f32,
    ffn_norm: []f32,
    sliding: bool,
    attn: dsa.Attn,
    indexer: ?Indexer,
    mlp: union(enum) {
        dense: struct { mlp: c.Mlp, norm: []f32 },
        moe: struct { moe: dsa.Moe, pre: c.Mat, post: c.Mat, norm: []f32 },
    },
    engram: ?Engram,
};

pub const HyV4Flash = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    head: c.Head,
    hc_head: c.Hc,
    hyper: c.Hyper,
    full: dsa.Dsa,
    swa: dsa.Dsa,
    rope_i: kernels.Rope,
    router: c.Router,
    act: c.Act,
    eps: f32,
    hidden: usize,
    window: usize,
    topk: usize,
    kpool: usize,
    ih: usize,
    ihd: usize,
    ngram: usize,
    heads_per_ngram: usize,
    engram_hd: usize,
    engram_fp8: bool,
    pad: u32,
    masked: [3]u32,
    /// Previous tokens, newest first.
    prev: [max_ngram]u32,
    x: []f32,
    xn: []f32,
    out: []f32,
    shared_out: []f32,
    lat_in: []f32,
    lat_out: []f32,
    probs: []f32,
    iq: []f32,
    iw: []f32,
    iscore: []f32,
    gidx: []u32,
    pv: []f32,
    pg: []f32,
    e: []f32,
    ev: []f32,
    ek: []f32,
    eq: []f32,
    s: c.MoeScratch,

    fn ropeParams(cfg: model.Config, sliding: bool) ?model.Config {
        const all = cfg.obj("rope_parameters") orelse return null;
        if (sliding) return all.obj("sliding_attention");
        return all.obj("indexed_attention") orelse all.obj("deepseek_sparse_attention") orelse all.obj("full_attention");
    }

    fn isSliding(cfg: model.Config, i: usize) bool {
        if (cfg.strs("layer_types")) |t| return std.mem.eql(u8, t[i].string, "sliding_attention");
        return !(i < 2 or (i - 1) % 4 == 0);
    }

    fn swaHeads(cfg: model.Config, n_head: usize) usize {
        if (cfg.get("swa_num_attention_heads")) |_| return cfg.usize_("swa_num_attention_heads", n_head);
        // transformers' saved configs keep it per layer
        if (cfg.obj("per_layer_config")) |p| {
            var it = p.text.iterator();
            while (it.next()) |e| if (e.value_ptr.* == .object) {
                const lc: model.Config = .{ .root = e.value_ptr.object, .text = e.value_ptr.object };
                if (lc.get("num_attention_heads")) |_| return lc.usize_("num_attention_heads", n_head);
            };
        }
        return 64;
    }

    pub fn load(m: *c.Model) !*HyV4Flash {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(HyV4Flash);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const n_expert = cfg.usize_("n_routed_experts", cfg.usize_("num_local_experts", 0));
        const eps: f32 = @floatCast(cfg.float("rms_norm_eps", 1e-5));
        const latent = cfg.usize_("moe_hidden_size", cfg.usize_("routed_expert_hidden_size", 1536));
        const moe_ff = cfg.usize_("moe_intermediate_size", 0);
        const ff = @max(cfg.usize_("intermediate_size", 0), moe_ff * @max(cfg.usize_("n_shared_experts", 1), 1));
        const hc_eps: f32 = @floatCast(cfg.float("hc_eps", 1e-6));
        const window = cfg.usize_("sliding_window", 512);
        const topk = cfg.usize_("index_topk", 2048);
        const kpool = cfg.usize_("index_kpool", cfg.usize_("compressed_indexer_compress_ratio", 4));
        if (kpool == 0 or topk % kpool != 0 or kpool > 64) return error.UnsupportedModel;
        const ih = cfg.usize_("index_n_heads", 16);
        const ihd = cfg.usize_("index_head_dim", 128);
        const rd = cfg.usize_("qk_rope_head_dim", 64);
        for ([_][]const u8{ "swa_qk_nope_head_dim", "swa_qk_rope_head_dim", "swa_v_head_dim" }, [_][]const u8{ "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim" }) |sk, k|
            if (cfg.get(sk) != null and cfg.usize_(sk, 0) != cfg.usize_(k, 0)) return error.UnsupportedModel;
        const engram_fp8 = cfg.flag("engram_fp8_embedding", true);
        var hyper = try c.Hyper.init(gpa, cfg.usize_("hc_mult", 4), hidden, 0, hc_eps, eps);
        hyper.comb = false;
        hyper.post_mag = @floatCast(cfg.float("hc_magnitude", 2));
        hyper.post_eps = hc_eps;
        var rope_i = try kernels.Rope.init(gpa, cfg, rd, .{ .partial = 1, .params = ropeParams(cfg, false) });
        rope_i.interleaved = true;
        rope_i.tail = true;
        const ngram = cfg.usize_("engram_max_ngram_size", 3);
        if (ngram < 2 or ngram > max_ngram) return error.UnsupportedModel;
        const heads_per_ngram = cfg.usize_("engram_n_head_per_ngram", 8);
        const engram_hd = cfg.usize_("engram_n_embed_per_ngram", 768) / heads_per_ngram;
        const engram_dim = (ngram - 1) * heads_per_ngram * engram_hd;
        const max_groups = m.opts.max_ctx / kpool + 1;
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .head = try .init(m, "model.norm.weight", "lm_head.weight", "model.embed_tokens.weight", eps),
            .hc_head = try .init(m, if (m.has("model.hc_head.hc_head_fn")) "model.hc_head.hc_head_" else "model.hc_head.hc_"),
            .hyper = hyper,
            .full = try .init(m, .{ .rope = true, .norm_eps = eps, .rope_params = ropeParams(cfg, false), .max_sel = topk }),
            .swa = try .init(m, .{ .rope = true, .norm_eps = eps, .n_head = swaHeads(cfg, n_head), .rope_params = ropeParams(cfg, true), .max_sel = window }),
            .rope_i = rope_i,
            .router = .init(cfg),
            .act = .{ .clamped_silu = @floatCast(cfg.float("swiglu_limit", 10)) },
            .eps = eps,
            .hidden = hidden,
            .window = window,
            .topk = topk,
            .kpool = kpool,
            .ih = ih,
            .ihd = ihd,
            .ngram = ngram,
            .heads_per_ngram = heads_per_ngram,
            .engram_hd = engram_hd,
            .engram_fp8 = engram_fp8,
            .pad = @intCast(cfg.usize_("engram_pad_id", 120002)),
            .masked = .{ @intCast(cfg.usize_("image_token_id", 120120)), @intCast(cfg.usize_("video_token_id", 120124)), @intCast(cfg.usize_("engram_pad_id", 120002)) },
            .prev = undefined,
            .x = try gpa.alloc(f32, hidden),
            .xn = try gpa.alloc(f32, hidden),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .lat_in = try gpa.alloc(f32, latent),
            .lat_out = try gpa.alloc(f32, latent),
            .probs = try gpa.alloc(f32, @max(n_expert, 1)),
            .iq = try gpa.alloc(f32, ih * ihd),
            .iw = try gpa.alloc(f32, ih),
            .iscore = try gpa.alloc(f32, max_groups),
            .gidx = try gpa.alloc(u32, max_groups),
            .pv = try gpa.alloc(f32, kpool * ihd),
            .pg = try gpa.alloc(f32, kpool * ihd),
            .e = try gpa.alloc(f32, engram_dim),
            .ev = try gpa.alloc(f32, hidden),
            .ek = try gpa.alloc(f32, hyper.n * hidden),
            .eq = try gpa.alloc(f32, hidden),
            .s = try .init(gpa, ff, hidden),
        };
        const engrams: []const i64 = try cfg.ints(gpa, "engram_layer_ids") orelse &.{};
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            var pb: [64]u8 = undefined;
            const pre = c.name(&pb, "model.layers.{d}", i);
            const sliding = isSliding(cfg, i);
            const d = if (sliding) &self.swa else &self.full;
            const release = m.has(try std.fmt.bufPrint(&b, "{s}.hc_attn_layer.hc_pre.hc_fn", .{pre}));
            l.* = .{
                .attn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.{s}", .{ pre, if (release) "hc_attn_layer.hc_pre.hc_" else "attn_hc." })),
                .ffn_hc = try .init(m, try std.fmt.bufPrint(&b, "{s}.{s}", .{ pre, if (release) "hc_mlp_layer.hc_pre.hc_" else "ffn_hc." })),
                .in_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.input_layernorm.weight", .{pre})),
                .attn_norm = try self.either(pre, "self_attn.post_proj_norm.weight", "post_self_attn_layernorm.weight"),
                .ffn_norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.post_attention_layernorm.weight", .{pre})),
                .sliding = sliding,
                .attn = try d.layer(m, try std.fmt.bufPrint(&b, "{s}.self_attn", .{pre}), false),
                .indexer = if (sliding) null else try self.loadIndexer(pre),
                .mlp = undefined,
                .engram = null,
            };
            const mp = try std.fmt.bufPrint(&b2, "{s}.mlp", .{pre});
            if (dsa.sparseMlp(cfg, i)) {
                l.mlp = .{ .moe = .{
                    .moe = try .init(m, mp),
                    .pre = try m.mat(try self.eitherName(&b, pre, "mlp.routed_expert_down_proj.weight", "mlp.pre_expert_proj.weight")),
                    .post = try m.mat(try self.eitherName(&b, pre, "mlp.routed_expert_up_proj.weight", "mlp.post_expert_proj.weight")),
                    .norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.mlp.combine_output_norm.weight", .{pre})),
                } };
                // No read-ahead router: the experts' input is the latent, not the router's input.
                experts[i] = try c.fusedExpertLayer(m, n_expert, try std.fmt.bufPrint(&b, "{s}.mlp.experts.gate_up_proj", .{pre}), try std.fmt.bufPrint(&b2, "{s}.mlp.experts.down_proj", .{pre}), false);
            } else {
                l.mlp = .{ .dense = .{
                    .mlp = try c.Mlp.init(m, mp),
                    .norm = try self.either(pre, "mlp.post_fc2_norm.weight", "post_mlp_layernorm.weight"),
                } };
                experts[i] = null;
            }
            for (engrams) |id| if (id == @as(i64, @intCast(i + 1))) {
                l.engram = try self.loadEngram(pre, i + 1);
            };
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, cfg.usize_("num_experts_per_tok", 8), latent);
        return self;
    }

    fn eitherName(self: *HyV4Flash, buf: []u8, pre: []const u8, a: []const u8, b: []const u8) ![]const u8 {
        const n = try std.fmt.bufPrint(buf, "{s}.{s}", .{ pre, a });
        return if (self.m.has(n)) n else try std.fmt.bufPrint(buf, "{s}.{s}", .{ pre, b });
    }

    fn either(self: *HyV4Flash, pre: []const u8, a: []const u8, b: []const u8) ![]f32 {
        var buf: [192]u8 = undefined;
        return self.m.vec(try self.eitherName(&buf, pre, a, b));
    }

    fn loadIndexer(self: *HyV4Flash, pre: []const u8) !Indexer {
        const m = self.m;
        var b: [192]u8 = undefined;
        const ix = "{s}.self_attn.compressed_indexer.";
        return .{
            .query = try m.mat(try std.fmt.bufPrint(&b, ix ++ "query_projection.weight", .{pre})),
            .head_w = try m.mat(try std.fmt.bufPrint(&b, ix ++ "head_weight_projection.weight", .{pre})),
            .token_k = try m.mat(try std.fmt.bufPrint(&b, ix ++ "token_key_projection.weight", .{pre})),
            .token_k_norm = try m.vec(try std.fmt.bufPrint(&b, ix ++ "token_key_norm.weight", .{pre})),
            .value = try m.mat(try std.fmt.bufPrint(&b, ix ++ "key_value_projection.weight", .{pre})),
            .gate = try m.mat(try std.fmt.bufPrint(&b, ix ++ "key_gate_projection.weight", .{pre})),
            .k_norm = try m.vec(try std.fmt.bufPrint(&b, ix ++ "key_norm.weight", .{pre})),
            .ape = try m.vec(try std.fmt.bufPrint(&b, ix ++ "intra_group_ape", .{pre})),
            .tokens = try m.gpa.alloc(f32, m.opts.max_ctx * self.ihd),
            .groups = try m.gpa.alloc(f32, (m.opts.max_ctx / self.kpool + 1) * self.ihd),
        };
    }

    /// `layer_id` is one-based, as engram_layer_ids and the hash seed count layers.
    fn loadEngram(self: *HyV4Flash, pre: []const u8, layer_id: usize) !Engram {
        const m = self.m;
        const gpa = m.gpa;
        const cfg = m.cfg;
        const n = self.hyper.n;
        var b: [192]u8 = undefined;
        const ep = "{s}.engram_layer.";
        // Hash moduli: engram_layer_head_vocab_sizes[str(layer_id)], one list per n-gram order.
        const all = cfg.get("engram_layer_head_vocab_sizes") orelse return error.MissingConfig;
        if (all != .object) return error.MissingConfig;
        const orders = all.object.get(try std.fmt.bufPrint(&b, "{d}", .{layer_id})) orelse return error.MissingConfig;
        const heads = (self.ngram - 1) * self.heads_per_ngram;
        const sizes = try gpa.alloc(u64, heads);
        const offsets = try gpa.alloc(u64, heads);
        if (orders != .array or orders.array.items.len != self.ngram - 1) return error.MissingConfig;
        var total: u64 = 0;
        for (orders.array.items, 0..) |o, oi| {
            if (o != .array or o.array.items.len != self.heads_per_ngram) return error.MissingConfig;
            for (o.array.items, 0..) |v, hi| {
                if (v != .integer) return error.MissingConfig;
                const h = oi * self.heads_per_ngram + hi;
                sizes[h] = @intCast(v.integer);
                offsets[h] = total;
                total += sizes[h];
            }
        }
        const table = m.info(try std.fmt.bufPrint(&b, ep ++ "multi_head_embedding.embedding.weight", .{pre})) orelse return error.MissingTensor;
        if (table.rows() < total or table.ne[0] != self.engram_hd) return error.BadShape;
        const raw = try m.vec(try std.fmt.bufPrint(&b, ep ++ "lookup_table", .{pre}));
        const map = try gpa.alloc(u32, raw.len);
        var top: u32 = 0;
        for (map, raw) |*d, v| {
            d.* = @intFromFloat(v);
            top = @max(top, d.*);
        }
        if (self.pad >= map.len) return error.BadShape;
        // The multipliers are drawn from the map the memory was trained with (its largest id + 1).
        var mult: [max_ngram]u64 = undefined;
        const seed: u64 = @intCast(cfg.int("engram_seed", 0) + 10007 * @as(i64, @intCast(layer_id)));
        try npy_rng.hashMultipliers(seed, top + 1, mult[0..self.ngram]);
        const head_norms = try gpa.alloc([]f32, heads);
        for (head_norms, 0..) |*w, h| w.* = try m.vec(try std.fmt.bufPrint(&b, ep ++ "lookup_per_head_norms.{d}.weight", .{ pre, h }));
        const keys = try gpa.alloc(c.Mat, n);
        const keys_b = try gpa.alloc([]f32, n);
        const norm_key = try gpa.alloc([]f32, n);
        const norm_query = try gpa.alloc([]f32, n);
        const scales = try gpa.alloc([]f32, n);
        for (0..n) |s| {
            keys[s] = try m.mat(try std.fmt.bufPrint(&b, ep ++ "key_projs.{d}.weight", .{ pre, s }));
            keys_b[s] = try m.vec(try std.fmt.bufPrint(&b, ep ++ "key_projs.{d}.bias", .{ pre, s }));
            norm_key[s] = try m.vec(try std.fmt.bufPrint(&b, ep ++ "norm_key.{d}.weight", .{ pre, s }));
            norm_query[s] = try m.vec(try std.fmt.bufPrint(&b, ep ++ "norm_query.{d}.weight", .{ pre, s }));
            scales[s] = try m.vec(try std.fmt.bufPrint(&b, ep ++ "unified_per_hc_scales.{d}", .{ pre, s }));
        }
        return .{
            .table = table,
            .sizes = sizes,
            .offsets = offsets,
            .mult = mult,
            .map = map,
            .head_norms = head_norms,
            .value = try m.mat(try std.fmt.bufPrint(&b, ep ++ "value_proj.weight", .{pre})),
            .value_b = try m.vec(try std.fmt.bufPrint(&b, ep ++ "value_proj.bias", .{pre})),
            .keys = keys,
            .keys_b = keys_b,
            .norm_key = norm_key,
            .norm_query = norm_query,
            .pre_gamma = try m.vec(try std.fmt.bufPrint(&b, ep ++ "unified_pre_gamma", .{pre})),
            .scales = scales,
        };
    }

    /// Add the memory of the n-gram ending at `token` to every stream.
    fn engram(self: *HyV4Flash, e: *const Engram, token: u32, pos: usize) !void {
        for (self.masked) |t| if (token == t) return;
        const hd = self.engram_hd;
        const hid = self.hidden;
        const hy = self.hyper;
        var mixed: [max_ngram]u64 = undefined;
        for (0..self.ngram) |s| {
            const t = if (s == 0) token else if (pos < s) self.pad else self.prev[s - 1];
            mixed[s] = e.compressed(t, self.pad) *% e.mult[s];
        }
        var head: usize = 0;
        for (2..self.ngram + 1) |len| {
            var mix = mixed[0];
            for (1..len) |o| mix ^= mixed[o];
            for (0..self.heads_per_ngram) |_| {
                const row = self.e[head * hd ..][0..hd];
                try self.m.tableRow(e.table, e.offsets[head] + mix % e.sizes[head], row);
                if (self.engram_fp8) quant.roundTripE4M3(row);
                kernels.rmsnorm(row, row, e.head_norms[head], f32_eps);
                head += 1;
            }
        }
        var jobs: [9]model.Projection = undefined;
        jobs[0] = .{ .w = e.value, .x = self.e, .y = self.ev };
        for (0..hy.n) |s| jobs[s + 1] = .{ .w = e.keys[s], .x = self.e, .y = self.ek[s * hid ..][0..hid] };
        model.project(jobs[0 .. hy.n + 1]);
        simd.add(self.ev, e.value_b);
        kernels.rmsnorm(self.ev, self.ev, e.pre_gamma, f32_eps);
        const rs = 1.0 / @sqrt(@as(f32, @floatFromInt(hid)));
        for (0..hy.n) |s| {
            const k = self.ek[s * hid ..][0..hid];
            simd.add(k, e.keys_b[s]);
            kernels.rmsnorm(k, k, e.norm_key[s], f32_eps);
            const h = hy.streams[s * hid ..][0..hid];
            kernels.rmsnorm(self.eq, h, e.norm_query[s], f32_eps);
            const g = simd.dot(k, self.eq) * rs;
            const gate = kernels.sigmoid(std.math.sign(g) * @sqrt(@max(@abs(g), 1e-6)));
            for (h, self.ev, e.scales[s]) |*o, v, sc| o.* += (gate + sc) * v;
        }
    }

    /// The positions an indexed layer's query at `pos` attends to, into `self.full.sel`.
    fn select(self: *HyV4Flash, ix: *const Indexer, pos: usize) void {
        const d = self.ihd;
        const r = self.kpool;
        const full = &self.full;
        const k = ix.tokens[pos * d ..][0..d];
        model.matvec(ix.token_k, self.xn, k);
        kernels.rmsnorm(k, k, ix.token_k_norm, self.eps);
        if ((pos + 1) % r == 0) {
            const g = pos / r;
            var pjobs: [128]model.Projection = undefined;
            for (0..r) |j| {
                const t = ix.tokens[(g * r + j) * d ..][0..d];
                pjobs[2 * j] = .{ .w = ix.value, .x = t, .y = self.pv[j * d ..][0..d] };
                pjobs[2 * j + 1] = .{ .w = ix.gate, .x = t, .y = self.pg[j * d ..][0..d] };
            }
            model.project(pjobs[0 .. 2 * r]);
            for (0..r) |j| simd.add(self.pg[j * d ..][0..d], ix.ape[j * d ..][0..d]);
            const key = ix.groups[g * d ..][0..d];
            var w: [64]f32 = undefined;
            for (key, 0..) |*o, ch| {
                for (0..r) |j| w[j] = self.pg[j * d + ch];
                kernels.softmax(w[0..r]);
                var acc: f32 = 0;
                for (0..r) |j| acc += w[j] * self.pv[j * d + ch];
                o.* = acc;
            }
            kernels.rmsnorm(key, key, ix.k_norm, self.eps);
            self.rope_i.apply(key, d, g * r);
        }
        const n = pos + 1;
        // Dense until the context outgrows the budget.
        if (n <= self.topk) {
            for (full.sel_buf[0..n], 0..) |*v, t| v.* = @intCast(t);
            full.sel = full.sel_buf[0..n];
            return;
        }
        model.project(&.{ .{ .w = ix.query, .x = full.q_res, .y = self.iq }, .{ .w = ix.head_w, .x = self.xn, .y = self.iw } });
        self.rope_i.apply(self.iq, d, pos);
        simd.scale(self.iw, 1.0 / @sqrt(@as(f32, @floatFromInt(self.ih * d))));
        const own = pos / r;
        for (self.iscore[0..own], 0..) |*sc, g| {
            var acc: f32 = 0;
            for (0..self.ih) |h| acc += self.iw[h] * @max(simd.dot(self.iq[h * d ..][0..d], ix.groups[g * d ..][0..d]), 0);
            sc.* = acc;
        }
        var len: usize = 0;
        for (kernels.topkMany(self.iscore[0..own], self.topk / r - 1, self.gidx)) |g| for (0..r) |j| {
            full.sel_buf[len] = @intCast(g * r + j);
            len += 1;
        };
        for (own * r..n) |t| {
            full.sel_buf[len] = @intCast(t);
            len += 1;
        }
        full.sel = full.sel_buf[0..len];
    }

    pub fn forward(self: *HyV4Flash, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        const hy = self.hyper;
        const n = hy.n;
        try self.emb.lookup(m, token, self.x);
        hy.fill(self.x);
        var post: [8]f32 = undefined;
        for (self.layers, 0..) |*l, li| {
            if (l.engram) |*e| try self.engram(e, token, pos);
            hy.pre(l.attn_hc, post[0..n], &.{}, self.x);
            kernels.rmsnorm(self.xn, self.x, l.in_norm, self.eps);
            const d = if (l.sliding) &self.swa else &self.full;
            d.project(&l.attn, self.xn, pos);
            if (l.indexer) |*ix| self.select(ix, pos) else {
                const first = (pos + 1) -| self.window;
                for (d.sel_buf[0 .. pos + 1 - first], first..) |*v, t| v.* = @intCast(t);
                d.sel = d.sel_buf[0 .. pos + 1 - first];
            }
            d.attendSelected(&l.attn, self.xn, self.out);
            kernels.rmsnorm(self.out, self.out, l.attn_norm, self.eps);
            hy.post(post[0..n], &.{}, self.out);

            hy.pre(l.ffn_hc, post[0..n], &.{}, self.x);
            kernels.rmsnorm(self.xn, self.x, l.ffn_norm, self.eps);
            switch (l.mlp) {
                .dense => |dn| {
                    dn.mlp.forward(self.xn, self.out, .silu, self.s);
                    kernels.rmsnorm(self.out, self.out, dn.norm, self.eps);
                },
                .moe => |mo| {
                    const lg = self.probs[0..mo.moe.router.rows];
                    model.project(&.{ .{ .w = mo.moe.router, .x = self.xn, .y = lg }, .{ .w = mo.pre, .x = self.xn, .y = self.lat_in } });
                    var ids: [64]u32 = undefined;
                    var w: [64]f32 = undefined;
                    self.router.route(lg, mo.moe.bias, &ids, &w);
                    try c.routedExperts(m, li, self.lat_in, ids[0..self.router.top_k], w[0..self.router.top_k], self.lat_out, self.act, self.s);
                    model.matvec(mo.post, self.lat_out, self.out);
                    mo.moe.shared.forward(self.xn, self.shared_out, .silu, self.s);
                    simd.add(self.out, self.shared_out);
                    kernels.rmsnorm(self.out, self.out, mo.norm, self.eps);
                },
            }
            hy.post(post[0..n], &.{}, self.out);
        }
        std.mem.copyBackwards(u32, self.prev[1..], self.prev[0 .. max_ngram - 1]);
        self.prev[0] = token;
        hy.collapse(self.hc_head, self.x);
        self.head.logits(self.x, self.xn, logits);
    }
};

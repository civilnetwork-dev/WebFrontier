//! Qwen4 / Qwen3.8-Flash-Next (qwen4_moe, qwen4_exp: one text model): Qwen3.5's gated
//! DeltaNet and gated attention run on `hc_count` residual streams joined by gated
//! hyper-connections (no pre-norms, no final norm). Attention layers see only the tokens a
//! compressed-key indexer (QSA) picks; PLE layers add hashed n-gram embeddings to the streams.
//! Reference: transformers/models/qwen4_moe/modeling_qwen4_moe.py
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const index = @import("../index.zig");
const deltanet = @import("deltanet.zig");
const host = @import("../host.zig");

/// Gated residual: mixes the normed streams into one sublayer input, and weighs the
/// sublayer's output back into each stream (`inject`; the final mixer has none).
const Gated = struct {
    norm: []f32,
    down: c.Mat,
    up: c.Mat,
    inject: ?c.Mat,

    fn init(m: *c.Model, prefix: []const u8) !Gated {
        var b: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&b, "{s}.block_inject_weight.weight", .{prefix});
        const inject = if (m.has(name)) try m.mat(name) else null;
        return .{
            .inject = inject,
            .norm = try m.vec(try std.fmt.bufPrint(&b, "{s}.hc_norm.weight", .{prefix})),
            .down = try m.mat(try std.fmt.bufPrint(&b, "{s}.input_mix_weight_down.weight", .{prefix})),
            .up = try m.mat(try std.fmt.bufPrint(&b, "{s}.input_mix_weight_up.weight", .{prefix})),
        };
    }
};

const Attn = struct {
    q: c.Mat,
    k: c.Mat,
    v: c.Mat,
    o: c.Mat,
    q_norm: []f32,
    k_norm: []f32,
    kv: kernels.KvCache,
    index_qk: c.Mat,
    index_q_norm: []f32,
    index_k_norm: []f32,
    /// Indexer keys of every position, [max_ctx][index_head_dim].
    keys: []f32,
    /// One normed, roped mean key per complete group of `compress_ratio` positions.
    groups: []f32,
};

/// Per-layer embedding: hashed n-gram ids index one table of `ngram_heads` sub-tables.
const Ple = struct {
    sizes: []u64,
    offsets: []u64,
    mult: [max_ngram]u64,
    /// The table, whole or in `split_ngram_parts` row shards.
    shards: []index.TensorInfo,
    shard_rows: u64,
    key: c.Mat,
    value: c.Mat,
    norm_key: []f32,
    norm_query: []f32,
    norm_conv: []f32,
    conv: []f32,
    /// The last (kernel-1)*ngram_size convolution inputs, [len][hc*hidden].
    conv_state: []f32,

    fn row(self: Ple, m: *c.Model, id: u64, out: []f32) !void {
        const s = id / self.shard_rows;
        if (s >= self.shards.len) return error.BadToken;
        try m.tableRow(self.shards[@intCast(s)], id % self.shard_rows, out);
    }
};

const Layer = struct {
    attn_hc: Gated,
    mlp_hc: Gated,
    mixer: union(enum) { attn: Attn, linear: deltanet.DeltaNet },
    router: c.Mat,
    shared: c.Mlp,
    shared_gate: c.Mat,
    ple: ?Ple,
};

const max_ngram = 8;

pub const Qwen4 = struct {
    m: *c.Model,
    layers: []Layer,
    emb: c.Embedding,
    mixer: Gated,
    lm_head: c.Mat,
    rope: kernels.Rope,
    hidden: usize,
    hc: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    top_k: usize,
    norm_topk: bool,
    delta: deltanet.Dims,
    index_heads: usize,
    index_hd: usize,
    budget: usize,
    ratio: usize,
    ngram: usize,
    heads_per_ngram: usize,
    ple_hd: usize,
    conv_kernel: usize,
    eos: u32,
    /// Previous tokens, newest first (eos before the sequence).
    prev: [max_ngram]u32,
    /// The current token shifted back 0..ngram-1 positions, eos across a document boundary.
    shifted: [max_ngram]u64,
    /// The residual streams, [hc][hidden].
    h: []f32,
    hn: []f32,
    low: []f32,
    mix: []f32,
    inj: []f32,
    x: []f32,
    out: []f32,
    shared_out: []f32,
    qg: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    scores: []f32,
    iqk: []f32,
    gscores: []f32,
    gids: []u32,
    allow: []bool,
    probs: []f32,
    e: []f32,
    key: []f32,
    value: []f32,
    gv: []f32,
    gvn: []f32,
    conv_out: []f32,
    ds: deltanet.Scratch,
    s: c.MoeScratch,

    pub fn load(m: *c.Model) !*Qwen4 {
        const gpa = m.gpa;
        const cfg = m.cfg;
        const self = try gpa.create(Qwen4);
        const hidden = cfg.usize_("hidden_size", 0);
        const n_head = cfg.usize_("num_attention_heads", 0);
        const hd = cfg.usize_("head_dim", hidden / n_head);
        const n_kv = cfg.usize_("num_key_value_heads", n_head);
        const n_layers = cfg.usize_("num_hidden_layers", 0);
        const n_expert = cfg.usize_("num_experts", 0);
        const hc = cfg.usize_("hc_count", 4);
        const cap = m.opts.max_ctx;
        const index_heads = cfg.usize_("indexer_n_heads", 4);
        const index_hd = cfg.usize_("indexer_head_dim", 256);
        const ratio = cfg.usize_("indexer_compress_ratio", 4);
        if (cfg.usize_("indexer_kv_heads", 1) != 1) return error.UnsupportedModel;
        const ngram = cfg.usize_("ngram_size", 3);
        if (ngram < 2 or ngram > max_ngram) return error.UnsupportedModel;
        const heads_per_ngram = cfg.usize_("heads_per_ngram", 8);
        const ngram_heads = (ngram - 1) * heads_per_ngram;
        const ple_dim = cfg.usize_("ple_embed_dim", hidden);
        const ff = @max(cfg.usize_("moe_intermediate_size", 0), cfg.usize_("shared_expert_intermediate_size", 0));
        var delta: deltanet.Dims = .init(cfg);
        delta.gguf = m.idx.format == .gguf;
        const eos: u32 = if (cfg.get("eos_token_id")) |v| switch (v) {
            .integer => |i| @intCast(i),
            .array => |a| if (a.items.len > 0 and a.items[0] == .integer) @intCast(a.items[0].integer) else 0,
            else => 0,
        } else 0;
        const conv_kernel = cfg.usize_("ple_conv_kernel_size", 4);
        const mixer: Gated = try .init(m, "model.hyper_connection_mixer");
        self.* = .{
            .m = m,
            .layers = try gpa.alloc(Layer, n_layers),
            .emb = try .init(m, "model.embed_tokens.weight"),
            .mixer = mixer,
            .lm_head = if (m.has("lm_head.weight") and !cfg.flag("tie_word_embeddings", false)) try m.mat("lm_head.weight") else try m.mat("model.embed_tokens.weight"),
            .rope = try .init(gpa, cfg, hd, .{}),
            .hidden = hidden,
            .hc = hc,
            .n_head = n_head,
            .n_kv = n_kv,
            .hd = hd,
            .eps = @floatCast(cfg.float("rms_norm_eps", 1e-6)),
            .top_k = cfg.usize_("num_experts_per_tok", 8),
            .norm_topk = cfg.flag("norm_topk_prob", true),
            .delta = delta,
            .index_heads = index_heads,
            .index_hd = index_hd,
            .budget = cfg.usize_("indexer_budget", 2048),
            .ratio = ratio,
            .ngram = ngram,
            .heads_per_ngram = heads_per_ngram,
            .ple_hd = ple_dim / ngram_heads,
            .conv_kernel = conv_kernel,
            .eos = eos,
            .prev = undefined,
            .shifted = undefined,
            .h = try gpa.alloc(f32, hc * hidden),
            .hn = try gpa.alloc(f32, hc * hidden),
            .low = try gpa.alloc(f32, mixer.down.rows),
            .mix = try gpa.alloc(f32, hc * hidden),
            .inj = try gpa.alloc(f32, hc),
            .x = try gpa.alloc(f32, hidden),
            .out = try gpa.alloc(f32, hidden),
            .shared_out = try gpa.alloc(f32, hidden),
            .qg = try gpa.alloc(f32, 2 * n_head * hd),
            .q = try gpa.alloc(f32, n_head * hd),
            .k = try gpa.alloc(f32, n_kv * hd),
            .v = try gpa.alloc(f32, n_kv * hd),
            .att = try gpa.alloc(f32, n_head * hd),
            .scores = try gpa.alloc(f32, n_head * cap),
            .iqk = try gpa.alloc(f32, (index_heads + 1) * index_hd),
            .gscores = try gpa.alloc(f32, cap / ratio + 1),
            .gids = try gpa.alloc(u32, cap / ratio + 1),
            .allow = try gpa.alloc(bool, n_kv * cap),
            .probs = try gpa.alloc(f32, @max(n_expert, 1)),
            .e = try gpa.alloc(f32, ple_dim),
            .key = try gpa.alloc(f32, hc * hidden),
            .value = try gpa.alloc(f32, hidden),
            .gv = try gpa.alloc(f32, hc * hidden),
            .gvn = try gpa.alloc(f32, hc * hidden),
            .conv_out = try gpa.alloc(f32, hc * hidden),
            .ds = try .init(gpa, delta),
            .s = try .init(gpa, ff, hidden),
        };

        // PLE sub-table sizes: the (n+1)-th prime from `ngram_vocab_size_base` for global head n.
        const ple_ids: []const i64 = try cfg.ints(gpa, "ple_layer_ids") orelse &.{};
        const primes = try gpa.alloc(u64, ple_ids.len * ngram_heads);
        var p: u64 = cfg.usize_("ngram_vocab_size_base", 20_000_000) - 1;
        for (primes) |*x| {
            p += 1;
            while (!isPrime(p)) p += 1;
            x.* = p;
        }

        const types = cfg.strs("layer_types");
        const experts = try gpa.alloc(?model.ExpertLayer, n_layers);
        var b: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        for (self.layers, 0..) |*l, i| {
            const linear = if (types) |t| std.mem.eql(u8, t[i].string, "linear_attention") else (i + 1) % 4 != 0;
            l.attn_hc = try .init(m, c.name(&b, "model.layers.{d}.attn_hyper_connection", i));
            l.mlp_hc = try .init(m, c.name(&b, "model.layers.{d}.mlp_hyper_connection", i));
            l.router = try m.mat(c.name(&b, "model.layers.{d}.mlp.gate.weight", i));
            l.shared = try c.Mlp.init(m, c.name(&b, "model.layers.{d}.mlp.shared_expert", i));
            l.shared_gate = try m.mat(c.name(&b, "model.layers.{d}.mlp.shared_expert_gate.weight", i));
            l.mixer = if (linear) .{ .linear = try .init(m, i, delta) } else .{ .attn = .{
                .q = try m.mat(c.name(&b, "model.layers.{d}.self_attn.q_proj.weight", i)),
                .k = try m.mat(c.name(&b, "model.layers.{d}.self_attn.k_proj.weight", i)),
                .v = try m.mat(c.name(&b, "model.layers.{d}.self_attn.v_proj.weight", i)),
                .o = try m.mat(c.name(&b, "model.layers.{d}.self_attn.o_proj.weight", i)),
                .q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.q_norm.weight", i)),
                .k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.k_norm.weight", i)),
                .kv = try .init(gpa, cap, n_kv * hd, n_kv * hd),
                .index_qk = try m.mat(c.name(&b, "model.layers.{d}.self_attn.indexer.index_qk_proj.weight", i)),
                .index_q_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.indexer.q_layernorm.weight", i)),
                .index_k_norm = try m.vec(c.name(&b, "model.layers.{d}.self_attn.indexer.k_layernorm.weight", i)),
                .keys = try gpa.alloc(f32, cap * index_hd),
                .groups = try gpa.alloc(f32, (cap / ratio + 1) * index_hd),
            } };
            l.ple = null;
            for (ple_ids, 0..) |id, pi| if (id == @as(i64, @intCast(i + 1))) {
                l.ple = try self.loadPle(i, pi, primes[pi * ngram_heads ..][0..ngram_heads]);
            };
            var e = if (m.has(c.name(&b, "model.layers.{d}.mlp.experts.gate_up_proj", i)))
                try c.fusedExpertLayer(m, n_expert, c.name(&b, "model.layers.{d}.mlp.experts.gate_up_proj", i), c.name(&b2, "model.layers.{d}.mlp.experts.down_proj", i), false)
            else
                try c.expertLayer(m, i, n_expert, "model.layers.{d}.mlp");
            e.router = .{ .w = l.router };
            experts[i] = e;
        }
        try m.experts.init(gpa, experts, m.opts.expert_cache_bytes, self.top_k, hidden);
        self.reset();
        return self;
    }

    fn loadPle(self: *Qwen4, layer: usize, ple_index: usize, sizes: []u64) !Ple {
        const m = self.m;
        const cfg = m.cfg;
        const hcd = self.hc * self.hidden;
        var b: [192]u8 = undefined;
        const pre = "model.layers.{d}.ple.";
        var shards: std.ArrayList(index.TensorInfo) = .empty;
        if (m.info(c.name(&b, pre ++ "ple_embedding.ngram_embedding.weight", layer))) |t| try shards.append(m.gpa, t) else while (true) {
            const n = try std.fmt.bufPrint(&b, pre ++ "ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer, shards.items.len });
            try shards.append(m.gpa, m.info(n) orelse break);
        }
        if (shards.items.len == 0) {
            host.log(.err, "missing tensor {s}", .{c.name(&b, pre ++ "ple_embedding.ngram_embedding.weight", layer)});
            return error.MissingTensor;
        }
        const table = try shards.toOwnedSlice(m.gpa);
        const offsets = try m.gpa.alloc(u64, sizes.len);
        var total: u64 = 0;
        for (sizes, offsets) |s, *o| {
            o.* = total;
            total += s;
        }
        // Odd multipliers below 2^63 / vocab, so token * multiplier never overflows.
        const vocab: u64 = @max(cfg.usize_("vocab_size", 1), 1);
        const half: u64 = @max(1, (@as(u64, std.math.maxInt(i64)) / vocab) / 2);
        const base: u64 = @as(u64, @intCast(cfg.int("seed", 1234))) +% 10007 * @as(u64, ple_index);
        var mult: [max_ngram]u64 = undefined;
        for (0..self.ngram) |i| mult[i] = 2 * (splitmix64(base +% 0x9E3779B97F4A7C15 *% @as(u64, i + 1)) % half) + 1;
        const kn = self.conv_kernel;
        return .{
            .sizes = try m.gpa.dupe(u64, sizes),
            .offsets = offsets,
            .mult = mult,
            .shards = table,
            .shard_rows = table[0].rows(),
            .key = try m.mat(c.name(&b, pre ++ "key_proj.weight", layer)),
            .value = try m.mat(c.name(&b, pre ++ "value_proj.weight", layer)),
            .norm_key = try m.vec(c.name(&b, pre ++ "norm_key.weight", layer)),
            .norm_query = try m.vec(c.name(&b, pre ++ "norm_query.weight", layer)),
            .norm_conv = try m.vec(c.name(&b, pre ++ "norm_conv.weight", layer)),
            .conv = try m.vec(c.name(&b, pre ++ "conv1d.weight", layer)),
            .conv_state = try m.gpa.alloc(f32, (kn - 1) * self.ngram * hcd),
        };
    }

    fn splitmix64(v: u64) u64 {
        var x = v +% 0x9E3779B97F4A7C15;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        return x ^ (x >> 31);
    }

    fn isPrime(n: u64) bool {
        if (n < 2) return false;
        if (n % 2 == 0) return n == 2;
        var d: u64 = 3;
        while (d * d <= n) : (d += 2) if (n % d == 0) return false;
        return true;
    }

    pub fn reset(self: *Qwen4) void {
        @memset(&self.prev, self.eos);
        for (self.layers) |*l| {
            switch (l.mixer) {
                .linear => |*lin| lin.reset(),
                .attn => {},
            }
            if (l.ple) |p| @memset(p.conv_state, 0);
        }
    }

    /// Per-stream Gemma RMSNorm of `x` ([hc][hidden]) into `out`.
    fn normStreams(self: *Qwen4, out: []f32, x: []const f32, w: []const f32) void {
        const n = self.hidden;
        for (0..self.hc) |s| kernels.rmsnormPlusOne(out[s * n ..][0..n], x[s * n ..][0..n], w[s * n ..][0..n], self.eps);
    }

    /// The sublayer input `self.x` from the streams; `self.inj` their output weights.
    fn gate(self: *Qwen4, g: Gated) void {
        const n = self.hidden;
        const inv = 1.0 / @as(f32, @floatFromInt(self.hc));
        self.normStreams(self.hn, self.h, g.norm);
        model.matvec(g.down, self.hn, self.low);
        for (self.low) |*v| v.* = kernels.silu(v.* * inv);
        model.matvec(g.up, self.low, self.mix);
        @memset(self.x, 0);
        for (0..self.hc) |s| for (self.x, self.mix[s * n ..][0..n], self.hn[s * n ..][0..n]) |*o, w, h| {
            o.* += kernels.sigmoid(w) * h;
        };
        simd.scale(self.x, inv);
        if (g.inject) |w| {
            model.matvec(w, self.hn, self.inj);
            for (self.inj) |*v| v.* = 2 * kernels.sigmoid(v.* * inv);
        }
    }

    fn inject(self: *Qwen4, y: []const f32) void {
        for (0..self.hc) |s| simd.axpy(self.h[s * self.hidden ..][0..self.hidden], self.inj[s], y);
    }

    /// Hashed n-gram features of the current token, gated per stream and added to the streams.
    fn ple(self: *Qwen4, p: *Ple) !void {
        const m = self.m;
        const n = self.hidden;
        const hd = self.ple_hd;
        var head: usize = 0;
        for (2..self.ngram + 1) |len| {
            var mixed = self.shifted[0] *% p.mult[0];
            for (1..len) |i| mixed ^= self.shifted[i] *% p.mult[i];
            for (0..self.heads_per_ngram) |_| {
                try p.row(m, mixed % p.sizes[head] + p.offsets[head], self.e[head * hd ..][0..hd]);
                head += 1;
            }
        }
        model.project(&.{ .{ .w = p.key, .x = self.e, .y = self.key }, .{ .w = p.value, .x = self.e, .y = self.value } });
        self.normStreams(self.key, self.key, p.norm_key);
        self.normStreams(self.hn, self.h, p.norm_query);
        const rs = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
        for (0..self.hc) |s| {
            const g = simd.dot(self.key[s * n ..][0..n], self.hn[s * n ..][0..n]) * rs;
            const sg = kernels.sigmoid(std.math.sign(g) * @sqrt(@max(@abs(g), 1e-6)));
            for (self.gv[s * n ..][0..n], self.value) |*o, v| o.* = sg * v;
        }
        self.normStreams(self.gvn, self.gv, p.norm_conv);
        kernels.causalConvDilated(self.gvn, p.conv_state, p.conv, self.conv_kernel, self.ngram, self.conv_out);
        for (self.h, self.gv, self.conv_out) |*h, g, cv| h.* += g + kernels.silu(cv);
    }

    fn attention(self: *Qwen4, a: *Attn, pos: usize) void {
        const hd = self.hd;
        model.project(&.{
            .{ .w = a.q, .x = self.x, .y = self.qg },
            .{ .w = a.k, .x = self.x, .y = self.k },
            .{ .w = a.v, .x = self.x, .y = self.v },
            .{ .w = a.index_qk, .x = self.x, .y = self.iqk },
        });
        // q_proj packs each head as [query | gate].
        for (0..self.n_head) |h| kernels.rmsnormPlusOne(self.q[h * hd ..][0..hd], self.qg[2 * h * hd ..][0..hd], a.q_norm, self.eps);
        for (0..self.n_kv) |h| kernels.rmsnormPlusOne(self.k[h * hd ..][0..hd], self.k[h * hd ..][0..hd], a.k_norm, self.eps);
        self.rope.apply(self.q, hd, pos);
        self.rope.apply(self.k, hd, pos);
        a.kv.store(pos, self.k, self.v);
        self.select(a, pos);
        kernels.attend(.{ .n_head = self.n_head, .n_kv = self.n_kv, .hd_k = hd, .hd_v = hd, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .allow = self.allow }, self.q, a.kv, pos, self.att, self.scores);
        for (0..self.n_head) |h| {
            for (self.att[h * hd ..][0..hd], self.qg[(2 * h + 1) * hd ..][0..hd]) |*o, g| o.* *= kernels.sigmoid(g);
        }
        model.matvec(a.o, self.att, self.out);
    }

    /// QSA: score each complete group's mean key against the indexer queries, keep the
    /// best `budget / ratio` groups plus the unfinished one, as `allow` flags (all KV heads).
    fn select(self: *Qwen4, a: *Attn, pos: usize) void {
        const d = self.index_hd;
        const r = self.ratio;
        const cap = a.kv.cap;
        const iq = self.iqk[0 .. self.index_heads * d];
        for (0..self.index_heads) |h| kernels.rmsnormPlusOne(iq[h * d ..][0..d], iq[h * d ..][0..d], a.index_q_norm, self.eps);
        self.rope.apply(iq, d, pos);
        @memcpy(a.keys[pos * d ..][0..d], self.iqk[self.index_heads * d ..][0..d]);
        const n_groups = (pos + 1) / r;
        if ((pos + 1) % r == 0) {
            const g = n_groups - 1;
            const kc = a.groups[g * d ..][0..d];
            @memset(kc, 0);
            for (0..r) |j| simd.add(kc, a.keys[(g * r + j) * d ..][0..d]);
            simd.scale(kc, 1.0 / @as(f32, @floatFromInt(r)));
            kernels.rmsnormPlusOne(kc, kc, a.index_k_norm, self.eps);
            self.rope.apply(kc, d, g * r);
        }
        const rs = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const sc = self.gscores[0..n_groups];
        for (sc, 0..) |*s, g| {
            var acc: f32 = 0;
            for (0..self.index_heads) |h| acc += @max(simd.dot(iq[h * d ..][0..d], a.groups[g * d ..][0..d]), 0);
            s.* = acc * rs;
        }
        const allow = self.allow[0 .. pos + 1];
        @memset(allow, false);
        for (kernels.topkMany(sc, self.budget / r, self.gids)) |g| @memset(allow[g * r ..][0..r], true);
        @memset(allow[n_groups * r ..], true);
        for (1..self.n_kv) |h| @memcpy(self.allow[h * cap ..][0 .. pos + 1], allow);
    }

    pub fn forward(self: *Qwen4, token: u32, pos: usize, logits: []f32) !void {
        const m = self.m;
        // N-gram context: token[p-s], or eos when an eos lies in [p-s, p-1].
        self.shifted[0] = token;
        var boundary = false;
        for (1..self.ngram) |s| {
            boundary = boundary or self.prev[s - 1] == self.eos;
            self.shifted[s] = if (boundary) self.eos else self.prev[s - 1];
        }
        std.mem.copyBackwards(u32, self.prev[1..], self.prev[0 .. max_ngram - 1]);
        self.prev[0] = token;

        try self.emb.lookup(m, token, self.x);
        for (0..self.hc) |s| @memcpy(self.h[s * self.hidden ..][0..self.hidden], self.x);
        for (self.layers, 0..) |*l, li| {
            if (l.ple) |*p| try self.ple(p);
            self.gate(l.attn_hc);
            switch (l.mixer) {
                .attn => |*a| self.attention(a, pos),
                .linear => |*lin| lin.forward(self.delta, self.ds, self.x, self.out),
            }
            self.inject(self.out);

            self.gate(l.mlp_hc);
            const probs = self.probs[0..l.router.rows];
            var sg: [1]f32 = undefined;
            model.project(&.{ .{ .w = l.router, .x = self.x, .y = probs }, .{ .w = l.shared_gate, .x = self.x, .y = &sg } });
            kernels.softmax(probs);
            var ids: [64]u32 = undefined;
            var w: [64]f32 = undefined;
            kernels.topk(probs, self.top_k, ids[0..self.top_k]);
            var sum: f32 = 0;
            for (0..self.top_k) |j| {
                w[j] = probs[ids[j]];
                sum += w[j];
            }
            if (self.norm_topk) for (w[0..self.top_k]) |*x| {
                x.* /= sum;
            };
            try c.routedExpertsWithShared(m, li, self.x, ids[0..self.top_k], w[0..self.top_k], self.out, .silu, l.shared, .silu, self.shared_out, self.s);
            simd.axpy(self.out, kernels.sigmoid(sg[0]), self.shared_out);
            self.inject(self.out);
        }
        self.gate(self.mixer);
        model.matvec(self.lm_head, self.x, logits);
    }
};

//! Text-only components of the DeepSeek V4.1 Flash 1017 checkpoint.
//! Reference: deepseek-ai/DeepSeek-V4.1-Flash-1017, inference/{model,engram}.py.
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const host = @import("../host.zig");
const index = @import("../index.zig");
const kernels = @import("../kernels.zig");
const quant = @import("../quant.zig");
const simd = @import("../simd.zig");
const npy_rng = @import("../npy_rng.zig");

const compressed_ids = @embedFile("deepseek_1017_tokens.bin");
pub fn compressedId(id: u32) !u32 {
    if (id >= compressed_ids.len / 4) return error.BadToken;
    return std.mem.readInt(u32, compressed_ids[@as(usize, id) * 4 ..][0..4], .little);
}

fn prime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var d: u64 = 3;
    while (d * d <= n) : (d += 2) if (n % d == 0) return false;
    return true;
}

/// N-gram hash lookups added into the residual streams (inference/engram.py): the 2- to 4-grams
/// ending at the current token, each hashed per head into its own prime-sized range of rows.
pub const Engram = struct {
    table: index.TensorInfo,
    wkv: c.Mat,
    weight: []f32,
    kv: []f32,
    multipliers: [4]u64,
    /// Bucket modulus of each (n-gram size, head) column.
    primes: []u64,
    heads: usize,
    dim: usize,
    reqs: []host.ReadReq,
    data: []u8,
    scales: []u8,
    values: []f32,

    /// `ordinal`: the layer's position in engram_layer_ids.
    pub fn init(m: *c.Model, prefix: []const u8, layer: usize, ordinal: usize) !Engram {
        const cfg = m.cfg;
        if (cfg.usize_("engram_max_ngram_size", 0) != 4 or cfg.usize_("engram_compressed_vocab_size", 0) != 99092) return error.UnsupportedEngramConfig;
        const heads = cfg.usize_("engram_n_heads", 0);
        const dim = cfg.usize_("engram_head_dim", 0);
        const columns = 3 * heads;
        if (heads == 0 or dim == 0 or dim % 32 != 0) return error.UnsupportedEngramConfig;
        var b: [160]u8 = undefined;
        const tensor = m.info(try std.fmt.bufPrint(&b, "{s}.engram.embed.weight", .{prefix})) orelse return error.MissingTensor;
        if (tensor.dtype != .mx8 or tensor.ne[0] != dim or tensor.scale == null) return error.UnsupportedEngramConfig;
        const wkv = try m.mat(try std.fmt.bufPrint(&b, "{s}.engram.wkv.weight", .{prefix}));
        const q = try m.vec(try std.fmt.bufPrint(&b, "{s}.engram.q_weight", .{prefix}));
        const k = try m.vec(try std.fmt.bufPrint(&b, "{s}.engram.k_weight", .{prefix}));
        const hidden = cfg.usize_("hidden_size", 0);
        if (q.len != k.len or q.len != hidden * cfg.usize_("hc_mult", 4) or wkv.rows != q.len + hidden or wkv.cols != columns * dim) return error.BadShape;
        for (q, k) |*qw, kw| qw.* *= kw;
        // Odd multipliers from NumPy's default_rng(10007 * layer_id), bounded by the compressed vocabulary.
        var multipliers: [4]u64 = undefined;
        try npy_rng.hashMultipliers(10007 * @as(u64, layer), 99092, &multipliers);
        // The consecutive primes from engram_vocab_size on, handed out in layer order.
        const gpa = m.gpa;
        const primes = try gpa.alloc(u64, columns);
        var candidate: u64 = cfg.usize_("engram_vocab_size", 0);
        for (0..(ordinal + 1) * columns) |i| {
            while (!prime(candidate)) candidate += 1;
            primes[i % columns] = candidate;
            candidate += 1;
        }
        var total: u64 = 0;
        for (primes) |p| total += p;
        if (tensor.rows() != total) return error.BadShape;
        return .{
            .table = tensor,
            .wkv = wkv,
            .weight = q,
            .kv = try gpa.alloc(f32, wkv.rows),
            .multipliers = multipliers,
            .primes = primes,
            .heads = heads,
            .dim = dim,
            .reqs = try gpa.alloc(host.ReadReq, 2 * columns),
            .data = try gpa.alloc(u8, columns * dim),
            .scales = try gpa.alloc(u8, columns * dim / 32),
            .values = try gpa.alloc(f32, columns * dim),
        };
    }

    /// Row of each column for the compressed ids of the current token and the three before it.
    pub fn rows(self: Engram, tokens: [4]u32, out: []u64) void {
        var hash: u64 = tokens[0] * self.multipliers[0];
        var offset: u64 = 0;
        for (self.primes, out, 0..) |p, *row, i| {
            if (i % self.heads == 0) {
                const j = i / self.heads + 1;
                hash ^= tokens[j] * self.multipliers[j];
            }
            row.* = offset + hash % p;
            offset += p;
        }
    }

    pub fn apply(self: Engram, tokens: [4]u32, hyper: c.Hyper) !void {
        const dim = self.dim;
        const s = self.table.scale.?;
        var found: [96]u64 = undefined;
        const at = found[0..self.primes.len];
        self.rows(tokens, at);
        for (at, 0..) |row, i| {
            self.reqs[2 * i] = .{ .file = self.table.file, .flags = host.on_demand, .offset = self.table.offset + row * dim, .len = dim, .dst = @intFromPtr(self.data[i * dim ..].ptr) };
            self.reqs[2 * i + 1] = .{ .file = s.file, .flags = host.on_demand, .offset = s.offset + row * (dim / 32), .len = dim / 32, .dst = @intFromPtr(self.scales[i * (dim / 32) ..].ptr) };
        }
        try host.read(self.reqs);
        for (0..at.len) |i| quant.splitDequant(.mx8, self.data[i * dim ..].ptr, self.scales[i * (dim / 32) ..].ptr, 0, self.values[i * dim ..][0..dim]);
        model.matvec(self.wkv, self.values, self.kv);
        const d = hyper.hidden;
        const df: f32 = @floatFromInt(d);
        for (0..hyper.n) |i| {
            const x = hyper.streams[i * d ..][0..d];
            const k = self.kv[i * d ..][0..d];
            var dot: f32 = 0;
            for (x, k, self.weight[i * d ..][0..d]) |v, key, w| dot += v * key * w;
            dot /= @sqrt((simd.sumSquares(x) / df + hyper.norm_eps) * (simd.sumSquares(k) / df + hyper.norm_eps) * df);
            const gate = kernels.sigmoid(std.math.copysign(@sqrt(@max(@abs(dot), 1e-6)), dot));
            simd.axpy(x, gate, self.kv[hyper.n * d ..]);
        }
    }
};

/// A source layer writes the compressed keys, the index keys, or the selected positions.
/// Subsequent layers reuse those values for the same token.
pub const Shared = struct {
    keys: []f32 = &.{},
    index_keys: []f32 = &.{},
    selection: []u32 = &.{},
    candidates: []bool,
    scores: []f32,
    order: []u32,
    blocks: []f32,
    block_order: []u32,
    block_size: usize,
    keep_blocks: usize,
    candidate_layer: usize,

    pub fn init(m: *c.Model) !Shared {
        const n = m.opts.max_ctx;
        const size = m.cfg.usize_("candidate_block_size", 8);
        if (size == 0) return error.BadShape;
        const blocks = std.math.divCeil(usize, n, size) catch unreachable;
        return .{ .scores = try m.gpa.alloc(f32, n), .order = try m.gpa.alloc(u32, n), .blocks = try m.gpa.alloc(f32, blocks), .block_order = try m.gpa.alloc(u32, blocks), .candidates = try m.gpa.alloc(bool, blocks), .block_size = size, .keep_blocks = m.cfg.usize_("candidate_topk_blocks", 2048), .candidate_layer = m.cfg.usize_("candidate_source_layer_id", 20) };
    }
};

pub const Sparse = struct {
    rate: usize,
    layer: usize,
    wkv: ?c.Mat,
    wgate: ?c.Mat,
    norm: []f32,
    wk: ?c.Mat,
    k_norm: []f32,
    wq: ?c.Mat,
    weights: ?c.Mat,
    projected: []f32,
    gates: []f32,
    keys: []f32,
    index_keys: []f32,
    ih: usize,
    id: usize,
    topk: usize,

    pub fn init(m: *c.Model, prefix: []const u8, layer: usize, rate: usize) !Sparse {
        if (rate == 0 or rate > 2) return error.UnsupportedCompressionRatio;
        var b: [160]u8 = undefined;
        const wkv = try m.optMat(try std.fmt.bufPrint(&b, "{s}.attn.compressor.wkv.weight", .{prefix}));
        const wk = try m.optMat(try std.fmt.bufPrint(&b, "{s}.attn.indexer.wk.weight", .{prefix}));
        const wq = try m.optMat(try std.fmt.bufPrint(&b, "{s}.attn.indexer.wq_b.weight", .{prefix}));
        const d = m.cfg.usize_("head_dim", 512);
        const id = m.cfg.usize_("index_head_dim", 128);
        const groups = m.opts.max_ctx / rate;
        return .{
            .rate = rate,
            .layer = layer,
            .wkv = wkv,
            .wk = wk,
            .wq = wq,
            .norm = if (wkv != null) try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.compressor.norm.weight", .{prefix})) else &.{},
            .wgate = if (wkv != null and rate > 1) try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.compressor.wgate.weight", .{prefix})) else null,
            .k_norm = if (wk != null) try m.vec(try std.fmt.bufPrint(&b, "{s}.attn.indexer.k_norm.weight", .{prefix})) else &.{},
            .weights = if (wq != null) try m.mat(try std.fmt.bufPrint(&b, "{s}.attn.indexer.weights_proj.weight", .{prefix})) else null,
            .projected = if (wkv != null) try m.gpa.alloc(f32, rate * d) else &.{},
            .gates = if (wkv != null and rate > 1) try m.gpa.alloc(f32, rate * d) else &.{},
            .keys = if (wkv != null) try m.gpa.alloc(f32, groups * d) else &.{},
            .index_keys = if (wk != null) try m.gpa.alloc(f32, groups * id) else &.{},
            .ih = m.cfg.usize_("index_n_heads", 32),
            .id = id,
            .topk = m.cfg.usize_("index_topk", 512),
        };
    }

    pub fn select(self: Sparse, shared: *Shared, x: []f32, qr: []f32, iq: []f32, rope: kernels.Rope, pos: usize, eps: f32) void {
        const groups = (pos + 1) / self.rate;
        if (self.wkv) |wkv| {
            const d = wkv.rows;
            const slot = pos % self.rate;
            const kv: model.Projection = .{ .w = wkv, .x = x, .y = self.projected[slot * d ..][0..d] };
            if (self.wgate) |wg|
                model.project(&.{ kv, .{ .w = wg, .x = x, .y = self.gates[slot * d ..][0..d] } })
            else
                model.project(&.{kv});
            if (slot + 1 == self.rate) {
                const key = self.keys[(groups - 1) * d ..][0..d];
                if (self.rate == 1) @memcpy(key, self.projected) else for (key, 0..) |*v, i| {
                    const w = kernels.sigmoid(self.gates[i] - self.gates[d + i]);
                    v.* = w * self.projected[i] + (1 - w) * self.projected[d + i];
                }
                kernels.rmsnorm(key, key, self.norm, eps);
                if (self.wk) |wk| {
                    const k = self.index_keys[(groups - 1) * self.id ..][0..self.id];
                    model.matvec(wk, key, k);
                    kernels.rmsnorm(k, k, self.k_norm, eps);
                    rope.apply(k, self.id, (groups - 1) * self.rate);
                }
                rope.apply(key, d, (groups - 1) * self.rate);
            }
            shared.keys = self.keys;
            shared.index_keys = self.index_keys;
        }
        if (self.wq) |wq| {
            if (groups <= self.topk and groups <= shared.keep_blocks * shared.block_size) {
                shared.selection = shared.order[0..groups];
                for (shared.selection, 0..) |*v, i| v.* = @intCast(i);
                return;
            }
            const q = iq[0 .. self.ih * self.id];
            model.matvec(wq, qr, q);
            rope.apply(q, self.id, pos);
            const weights = iq[q.len..][0..self.ih];
            model.matvec(self.weights.?, x, weights);
            const scores = shared.scores[0..groups];
            for (scores, 0..) |*s, t| {
                s.* = 0;
                const k = shared.index_keys[t * self.id ..][0..self.id];
                for (weights, 0..) |w, h| s.* += w * @max(0, simd.dot(k, q[h * self.id ..][0..self.id]));
            }
            const nb = (groups + shared.block_size - 1) / shared.block_size;
            if (nb > shared.keep_blocks) {
                if (self.layer == shared.candidate_layer) {
                    const blocks = shared.blocks[0..nb];
                    @memset(blocks, -std.math.inf(f32));
                    for (scores, 0..) |s, i| blocks[i / shared.block_size] = @max(blocks[i / shared.block_size], s);
                    blocks[nb - 1] = std.math.inf(f32);
                    @memset(shared.candidates[0..nb], false);
                    for (kernels.topkMany(blocks, shared.keep_blocks, shared.block_order)) |i| shared.candidates[i] = true;
                } else if (self.layer > shared.candidate_layer) {
                    for (scores, 0..) |*s, i| if (!shared.candidates[i / shared.block_size]) {
                        s.* = -std.math.inf(f32);
                    };
                }
            }
            shared.selection = kernels.topkMany(scores, @min(self.topk, groups), shared.order);
            std.mem.sort(u32, shared.selection, {}, std.sort.asc(u32));
        }
    }
};

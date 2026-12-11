//! Weights as the families see them: resident matrices and vectors, embedding rows read on
//! demand, and routed experts behind a cache that streams them from the host (Colibri's
//! design: the dense part in RAM, the experts read when the router asks for them).
const std = @import("std");
const host = @import("host.zig");
const mem = @import("mem.zig");
const pool = @import("pool.zig");
const quant = @import("quant.zig");
const simd = @import("simd.zig");
const index = @import("index.zig");
const gpu = @import("gpu.zig");
const kernels = @import("kernels.zig");
const pager = @import("pager.zig");
const DType = quant.DType;

pub const Mat = struct {
    dtype: DType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    data: [*]const u8,
    /// Split-scale dtypes: scale row of row r at `scales + r / dtype.scaleRowDiv() * scale_row_bytes`.
    scales: [*]const u8 = undefined,
    scale_row_bytes: usize = 0,
    /// Per-matrix factor of split formats (NVFP4's amax / outer scale denominator).
    factor: f32 = 1,
    /// GPU buffer holding this matrix (Maya), and byte offsets of `data` and `scales` in it; 0 when none.
    gpu: u32 = 0,
    gpu_off: u32 = 0,
    gpu_scale_off: u32 = 0,
    /// Not in memory: where `pager` reads it from for every product (`data` is undefined), and
    /// this matrix's first row there.
    page: ?*const index.TensorInfo = null,
    page_row: usize = 0,

    /// Rows [r0, r0 + n), `r0` a multiple of the rows that share scales.
    pub fn slice(self: Mat, r0: usize, n: usize) Mat {
        var m = self;
        m.rows = n;
        const at = r0 * self.row_bytes;
        const scales_at = r0 / self.dtype.scaleRowDiv() * self.scale_row_bytes;
        if (self.page != null) {
            m.page_row += r0;
        } else if (self.gpu != 0) {
            m.gpu_off += @intCast(at);
            m.gpu_scale_off += @intCast(scales_at);
        } else {
            m.data += at;
            if (self.dtype.isSplit()) m.scales += scales_at;
        }
        return m;
    }

    pub fn row(self: Mat, r: usize) [*]const u8 {
        return self.data + r * self.row_bytes;
    }

    fn scaleRow(self: Mat, r: usize) [*]const u8 {
        return self.scales + r / self.dtype.scaleRowDiv() * self.scale_row_bytes;
    }

    /// Row r times x.
    pub fn dot(self: Mat, r: usize, x: []const f32) f32 {
        if (!self.dtype.isSplit()) return quant.dotRow(self.dtype, self.row(r), x);
        return self.factor * quant.splitDot(self.dtype, self.row(r), self.scaleRow(r), x);
    }

    /// Columns [c0, c0 + out.len) of row r as f32 (`c0` a multiple of 256).
    pub fn dequant(self: Mat, r: usize, c0: usize, out: []f32) void {
        if (!self.dtype.isSplit()) return quant.dequantRow(self.dtype, self.row(r) + @as(usize, @intCast(self.dtype.rowBytes(c0))), out);
        quant.splitDequant(self.dtype, self.row(r), self.scaleRow(r), c0, out);
        if (self.factor != 1) simd.scale(out, self.factor);
    }
};

/// Hyperparameters from config.json (or a GGUF translated to the same keys).
pub const Config = struct {
    root: std.json.ObjectMap,
    text: std.json.ObjectMap,

    pub fn init(v: std.json.Value) Config {
        const root = v.object;
        const text = if (root.get("text_config")) |t| (if (t == .object) t.object else root) else root;
        return .{ .root = root, .text = text };
    }

    pub fn get(self: Config, key: []const u8) ?std.json.Value {
        if (self.text.get(key)) |v| if (v != .null) return v;
        if (self.root.get(key)) |v| if (v != .null) return v;
        return null;
    }

    pub fn int(self: Config, key: []const u8, default: i64) i64 {
        const v = self.get(key) orelse return default;
        return switch (v) {
            .integer => |i| i,
            .float => |f| @intFromFloat(f),
            .bool => |b| @intFromBool(b),
            else => default,
        };
    }

    pub fn usize_(self: Config, key: []const u8, default: usize) usize {
        return @intCast(self.int(key, @intCast(default)));
    }

    pub fn float(self: Config, key: []const u8, default: f64) f64 {
        const v = self.get(key) orelse return default;
        return switch (v) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => default,
        };
    }

    pub fn flag(self: Config, key: []const u8, default: bool) bool {
        const v = self.get(key) orelse return default;
        return switch (v) {
            .bool => |b| b,
            .integer => |i| i != 0,
            else => default,
        };
    }

    pub fn str(self: Config, key: []const u8) ?[]const u8 {
        const v = self.get(key) orelse return null;
        return if (v == .string) v.string else null;
    }

    pub fn obj(self: Config, key: []const u8) ?Config {
        const v = self.get(key) orelse return null;
        if (v != .object) return null;
        return .{ .root = v.object, .text = v.object };
    }

    /// Integer list, or null when absent.
    pub fn ints(self: Config, gpa: std.mem.Allocator, key: []const u8) !?[]i64 {
        const v = self.get(key) orelse return null;
        if (v != .array) return null;
        const out = try gpa.alloc(i64, v.array.items.len);
        for (v.array.items, out) |x, *o| o.* = switch (x) {
            .integer => |i| i,
            .float => |f| @intFromFloat(f),
            .bool => |b| @intFromBool(b),
            else => 0,
        };
        return out;
    }

    /// String list, or null when absent.
    pub fn strs(self: Config, key: []const u8) ?[]const std.json.Value {
        const v = self.get(key) orelse return null;
        return if (v == .array) v.array.items else null;
    }
};

pub const Options = struct {
    max_ctx: usize = 4096,
    /// VRAM for weights (Maya); 0 keeps everything on the CPU.
    gpu_bytes: u64 = 0,
    /// Bytes for routed experts held in memory; 0 means every expert stays resident.
    expert_cache_bytes: u64 = 0,
    /// RAM for the matrices every token uses; the rest are read again for each token (`pager`).
    /// 0 means all of them stay resident.
    dense_cache_bytes: u64 = 0,
    /// Bytes the pager reads at a time.
    page_bytes: usize = 16 << 20,
    threads: usize = 1,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    idx: index.Index,
    cfg: Config,
    opts: Options,
    experts: ExpertCache = .{},
    stats: Stats = .{},

    pub fn info(self: *Model, name: []const u8) ?index.TensorInfo {
        return self.idx.get(name);
    }

    pub fn has(self: *Model, name: []const u8) bool {
        return self.idx.get(name) != null;
    }

    /// The tensor's bytes, then (split dtypes) its scales at `scaleStart(nbytes)`.
    fn loadBytes(self: *Model, t: index.TensorInfo) ![]u8 {
        const sn: usize = if (t.scale) |s| @intCast(s.nbytes) else 0;
        const so = scaleStart(@intCast(t.nbytes));
        const buf = try self.gpa.alignedAlloc(u8, .@"64", if (sn == 0) @intCast(t.nbytes) else so + sn);
        var reqs: [2]host.ReadReq = .{
            .{ .file = t.file, .offset = t.offset, .len = t.nbytes, .dst = @intFromPtr(buf.ptr) },
            undefined,
        };
        if (t.scale) |s| reqs[1] = .{ .file = s.file, .offset = s.offset, .len = s.nbytes, .dst = @intFromPtr(buf.ptr) + so };
        try host.read(reqs[0..if (sn == 0) 1 else 2]);
        self.stats.resident_bytes += buf.len;
        return buf;
    }

    /// NVFP4's per-matrix factor: ModelOpt's `weight_scale_2`, compressed-tensors'
    /// `1 / weight_global_scale` or Inkling's `amax / outer_scale_denominator`, one per expert (or one).
    pub fn factors(self: *Model, name: []const u8) !?[]f32 {
        var b1: [512]u8 = undefined;
        var b2: [512]u8 = undefined;
        if (try self.optVec(try std.fmt.bufPrint(&b1, "{s}_scale_2", .{name}))) |s2| return s2;
        if (try self.optVec(try std.fmt.bufPrint(&b1, "{s}_global_scale", .{name}))) |gs| {
            for (gs) |*g| g.* = 1 / g.*;
            return gs;
        }
        const amax = (try self.optVec(try std.fmt.bufPrint(&b1, "{s}_amax", .{name}))) orelse return null;
        const den = try self.optVec(try std.fmt.bufPrint(&b2, "{s}_outer_scale_denominator", .{name}));
        if (den) |d| for (amax) |*a| {
            a.* /= d[0];
        };
        return amax;
    }

    /// A resident 2D matrix kept in CPU RAM (for matrices read element-by-element on the CPU).
    pub fn matCpu(self: *Model, name: []const u8) anyerror!Mat {
        const t = self.info(name) orelse {
            host.log(.err, "missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (!t.dtype.supported()) return error.UnsupportedDType;
        const data = try self.loadBytes(t);
        var m: Mat = .{ .dtype = t.dtype, .rows = @intCast(t.rows()), .cols = @intCast(t.ne[0]), .row_bytes = @intCast(t.dtype.rowBytes(t.ne[0])), .data = data.ptr };
        if (t.scale != null) {
            m.scales = data.ptr + scaleStart(@intCast(t.nbytes));
            m.scale_row_bytes = @intCast(t.dtype.scaleRowBytes(t.ne[0]));
            if (try self.factors(name)) |f| m.factor = f[0];
        }
        return m;
    }

    /// A 2D (or flattened) matrix every token uses: streamed straight to WebGPU VRAM on Maya
    /// (zero WASM RAM) when within the VRAM budget, otherwise kept in RAM, and past that budget
    /// left on the host.
    pub fn mat(self: *Model, name: []const u8) anyerror!Mat {
        const t = self.info(name) orelse {
            host.log(.err, "missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (!t.dtype.supported()) return error.UnsupportedDType;
        var m: Mat = .{ .dtype = t.dtype, .rows = @intCast(t.rows()), .cols = @intCast(t.ne[0]), .row_bytes = @intCast(t.dtype.rowBytes(t.ne[0])), .data = undefined };
        if (t.scale != null) {
            m.scale_row_bytes = @intCast(t.dtype.scaleRowBytes(t.ne[0]));
            if (try self.factors(name)) |f| m.factor = f[0];
        }
        const sn: u64 = if (t.scale) |s| s.nbytes else 0;
        const so: u64 = scaleStart64(t.nbytes);
        const total: u64 = if (sn == 0) t.nbytes else so + sn;
        if (gpu.enabled and gpu.supports(t.dtype) and total >= gpu.min_bytes) {
            const id = gpu.loadFromHost(.{
                .file = t.file,
                .scale_file = if (t.scale) |s| s.file else 0,
                .offset = t.offset,
                .nbytes = t.nbytes,
                .scale_offset = if (t.scale) |s| s.offset else 0,
                .scale_nbytes = sn,
                .row_bytes = @intCast(m.row_bytes),
                .rows = @intCast(m.rows),
                .scale_row_bytes = @intCast(m.scale_row_bytes),
                .scale_row_div = @intCast(t.dtype.scaleRowDiv()),
            }, total);
            if (id != 0) {
                m.gpu = id;
                m.gpu_off = 0;
                m.gpu_scale_off = if (sn != 0 and so <= std.math.maxInt(u32)) @intCast(so) else 0;
                return m;
            }
        }
        const budget = self.opts.dense_cache_bytes;
        if (budget != 0 and total >= @min(pager.min_bytes, budget) and self.stats.resident_bytes + total > budget) {
            try pager.add(self.gpa, &m, t);
            return m;
        }
        const data = try self.loadBytes(t);
        m.data = data.ptr;
        if (t.scale != null) m.scales = data.ptr + scaleStart(@intCast(t.nbytes));
        return m;
    }

    pub fn optMat(self: *Model, name: []const u8) !?Mat {
        return if (self.has(name)) try self.mat(name) else null;
    }

    /// A small tensor decoded to f32 (norm weights, biases, scales).
    pub fn vec(self: *Model, name: []const u8) anyerror![]f32 {
        const t = self.info(name) orelse {
            host.log(.err, "missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const n: usize = @intCast(t.ne[0] * t.rows());
        if (t.scale != null) {
            const m = try self.matCpu(name);
            const out = try self.gpa.alloc(f32, n);
            for (0..m.rows) |r| m.dequant(r, 0, out[r * m.cols ..][0..m.cols]);
            return out;
        }
        const raw = try self.gpa.alloc(u8, @intCast(t.nbytes));
        defer self.gpa.free(raw);
        try host.readInto(t.file, t.offset, raw);
        const out = try self.gpa.alloc(f32, n);
        quant.dequantRow(t.dtype, raw.ptr, out);
        return out;
    }

    pub fn optVec(self: *Model, name: []const u8) !?[]f32 {
        return if (self.has(name)) try self.vec(name) else null;
    }

    /// One row of a large table (the token embeddings, Engram/PLE tables), read on demand into `out`.
    pub fn tableRow(self: *Model, t: index.TensorInfo, r: u64, out: []f32) !void {
        if (t.scale != null) return error.UnsupportedDType;
        const rb: usize = @intCast(t.dtype.rowBytes(t.ne[0]));
        var buf: [1 << 16]u8 align(64) = undefined;
        const tmp = if (rb <= buf.len) buf[0..rb] else try self.gpa.alloc(u8, rb);
        defer if (rb > buf.len) self.gpa.free(tmp);
        try host.readInto(t.file, t.offset + r * @as(u64, rb), tmp);
        quant.dequantRow(t.dtype, tmp.ptr, out[0..@intCast(t.ne[0])]);
    }
};

pub const Stats = struct {
    resident_bytes: u64 = 0,
    expert_hits: u64 = 0,
    expert_misses: u64 = 0,
    expert_bytes_read: u64 = 0,
    tokens: u64 = 0,
};

// ---------------------------------------------------------------- matrix-vector products

const MvCtx = struct { w: Mat, x: []const f32, y: []f32 };

fn mvRows(c: MvCtx, s: usize, e: usize) void {
    for (s..e) |r| c.y[r] = c.w.dot(r, c.x);
}

/// y = W x (rows of W split across the pool).
pub fn matvec(w: Mat, x: []const f32, y: []f32) void {
    std.debug.assert(x.len >= w.cols and y.len >= w.rows);
    if (gpu.enabled and w.gpu != 0) return gpu.matvec(w, x, y, false);
    var it: pager.Pieces = .{ .w = w };
    while (it.next()) |p| pool.parallelFor(p.w.rows, 8, MvCtx{ .w = p.w, .x = x[0..w.cols], .y = y[p.r..] }, mvRows);
}

const MvtCtx = struct { w: Mat, x: []const f32, y: []f32 };
const mvt_chunk = 256;

fn mvtCols(c: MvtCtx, s: usize, e: usize) void {
    var buf: [mvt_chunk]f32 = undefined;
    for (s..e) |ci| {
        const c0 = ci * mvt_chunk;
        const n = @min(mvt_chunk, c.w.cols - c0);
        const out = c.y[c0..][0..n];
        for (0..c.w.rows) |r| {
            c.w.dequant(r, c0, buf[0..n]);
            simd.axpy(out, c.x[r], buf[0..n]);
        }
    }
}

/// y = W^T x for W stored [in][out] (checkpoints that keep (in, out) layouts): output
/// columns split across the pool in 256-wide chunks.
pub fn matvecT(w: Mat, x: []const f32, y: []f32) void {
    std.debug.assert(x.len >= w.rows and y.len >= w.cols);
    if (gpu.enabled and w.gpu != 0) return gpu.matvec(w, x, y, true);
    @memset(y[0..w.cols], 0);
    var it: pager.Pieces = .{ .w = w };
    while (it.next()) |p| pool.parallelFor((w.cols + mvt_chunk - 1) / mvt_chunk, 1, MvtCtx{ .w = p.w, .x = x[p.r..], .y = y }, mvtCols);
}

pub fn matvecBias(w: Mat, b: ?[]const f32, x: []const f32, y: []f32) void {
    matvec(w, x, y);
    if (b) |bias| simd.add(y[0..w.rows], bias);
}

pub const Projection = struct { w: Mat, x: []const f32, y: []f32, transposed: bool = false };

/// Independent projections share one GPU submission and one CPU worker wake-up.
pub fn project(jobs: []const Projection) void {
    var gpu_jobs: [256]gpu.Job = undefined;
    var cpu_jobs: [256]Projection = undefined;
    var ng: usize = 0;
    var nc: usize = 0;
    var total: usize = 0;
    for (jobs) |j| {
        if (gpu.enabled and j.w.gpu != 0) {
            if (ng == gpu_jobs.len) {
                gpu.run(gpu_jobs[0..ng]);
                ng = 0;
            }
            gpu_jobs[ng] = gpu.job(j.w, j.x, j.y, j.transposed);
            ng += 1;
        } else if (j.transposed) {
            matvecT(j.w, j.x, j.y);
        } else if (j.w.page != null) {
            matvec(j.w, j.x, j.y);
        } else {
            if (nc == cpu_jobs.len) {
                pool.parallelFor(total, 8, @as([]const Projection, cpu_jobs[0..nc]), projectRows);
                nc = 0;
                total = 0;
            }
            cpu_jobs[nc] = j;
            nc += 1;
            total += j.w.rows;
        }
    }
    // Mixed batches (hot experts in VRAM, cold ones in RAM) run GPU and CPU side by side.
    if (gpu.enabled and ng > 0) {
        if (nc == 0) return gpu.run(gpu_jobs[0..ng]);
        gpu.submit(gpu_jobs[0..ng]);
    }
    if (nc > 0) pool.parallelFor(total, 8, @as([]const Projection, cpu_jobs[0..nc]), projectRows);
    if (gpu.enabled and ng > 0) gpu.wait();
}

fn projectRows(jobs: []const Projection, start: usize, end: usize) void {
    var base: usize = 0;
    for (jobs) |j| {
        if (base >= end) break;
        const next = base + j.w.rows;
        if (next > start) mvRows(.{ .w = j.w, .x = j.x[0..j.w.cols], .y = j.y }, start -| base, @min(end, next) - base);
        base = next;
    }
}

// ---------------------------------------------------------------- routed experts

/// Where one projection of every expert of a layer lives.
pub const ExpertProj = struct {
    dtype: DType,
    rows: usize,
    cols: usize,
    nbytes: usize,
    /// Per expert: file and absolute offset.
    file: []u32,
    offset: []u64,
    /// Split dtypes: per-expert scales (same layout as file/offset) and NVFP4 factors.
    scale_nbytes: usize = 0,
    scale_file: []u32 = &.{},
    scale_offset: []u64 = &.{},
    factor: ?[]f32 = null,

    /// Bytes one expert of this projection takes in a cache slot.
    fn slotBytes(self: ExpertProj) usize {
        return if (self.scale_nbytes == 0) self.nbytes else scaleStart(self.nbytes) + std.mem.alignForward(usize, self.scale_nbytes, 64);
    }
};

/// Where a split matrix's scales start after `nbytes` of values.
pub fn scaleStart(nbytes: usize) usize {
    return std.mem.alignForward(usize, nbytes, 64);
}

fn scaleStart64(nbytes: u64) u64 {
    return std.mem.alignForward(u64, nbytes, 64);
}

/// A sparse layer's router: logits = w·x (or wᵀ·x), the score routers rank by (softmax ranks
/// like the logits) and the correction bias added to it.
pub const RouterWeights = struct {
    w: Mat,
    transposed: bool = false,
    score: enum { logit, sigmoid, sqrt_softplus } = .logit,
    bias: ?[]const f32 = null,
};

pub const ExpertLayer = struct {
    n: usize,
    /// Lets the layer before guess this layer's experts and read them early (see `prefetchNext`).
    router: ?RouterWeights = null,
    /// gate and up are separate, or `gate_up` holds both (gate rows first).
    gate: ?ExpertProj = null,
    up: ?ExpertProj = null,
    gate_up: ?ExpertProj = null,
    /// `gate_up` rows alternate gate, up (Inkling's w13) instead of all gate rows first.
    interleaved: bool = false,
    down: ExpertProj,

    pub fn unitBytes(self: ExpertLayer) usize {
        var n = self.down.slotBytes();
        if (self.gate) |p| n += p.slotBytes();
        if (self.up) |p| n += p.slotBytes();
        if (self.gate_up) |p| n += p.slotBytes();
        return n;
    }

    pub fn ffDim(self: ExpertLayer) usize {
        return if (self.gate_up) |p| p.rows / 2 else if (self.gate) |p| p.rows else self.down.cols;
    }
};

/// One expert's weights in memory, as matrices (`gate` undefined for gate-less experts).
pub const ExpertView = struct { gate: Mat, up: Mat, down: Mat };

pub const ExpertCache = struct {
    activations: []f32 = &.{},
    outputs: []f32 = &.{},
    layers: []?ExpertLayer = &.{},
    slot_bytes: usize = 0,
    n_slots: usize = 0,
    data: []align(64) u8 = &.{},
    /// slot per (layer, expert), none = maxInt
    slot_of: []u32 = &.{},
    /// key held by a slot, or none
    owner: []u32 = &.{},
    stamp: []u32 = &.{},
    clock: u32 = 1,
    /// Routing counts per (layer, expert): the history a usage profile is built from.
    usage: []u32 = &.{},
    max_expert: usize = 0,
    /// Maya's VRAM tier: GPU buffer per (layer, expert), 0 when not on the GPU.
    gpu_of: []u32 = &.{},
    /// Staging slot for experts promoted to the GPU without being resident in RAM.
    staging: []align(64) u8 = &.{},
    top_k: usize = 0,
    /// Every expert has a slot: nothing to read ahead.
    all_resident: bool = false,
    /// Router scores of the next sparse layer, for `prefetchNext`.
    guess: []f32 = &.{},

    const none = std.math.maxInt(u32);

    fn key(self: *const ExpertCache, layer: usize, e: usize) usize {
        return layer * self.max_expert + e;
    }

    pub fn init(self: *ExpertCache, gpa: std.mem.Allocator, layers: []?ExpertLayer, budget: u64, top_k: usize, hidden: usize) !void {
        self.layers = layers;
        var total: usize = 0;
        if (top_k == 0 or top_k > 64) return error.BadExpertCount;
        var widest: usize = 0;
        for (layers) |l| if (l) |x| {
            self.slot_bytes = @max(self.slot_bytes, std.mem.alignForward(usize, x.unitBytes(), 64));
            self.max_expert = @max(self.max_expert, x.n);
            const dim = if (x.gate == null and x.gate_up == null)
                (if (x.up.?.dtype.isSplit()) x.up.?.rows else x.up.?.cols)
            else
                x.ffDim();
            widest = @max(widest, dim);
            total += x.n;
        };
        if (total == 0) return;
        self.activations = try gpa.alloc(f32, top_k * widest * 2);
        self.outputs = try gpa.alloc(f32, top_k * hidden);
        self.n_slots = if (budget == 0) total else @intCast(@min(total, @max(top_k, budget / self.slot_bytes)));
        self.top_k = top_k;
        self.all_resident = self.n_slots == total;
        self.guess = try gpa.alloc(f32, self.max_expert);
        self.data = try gpa.alignedAlloc(u8, .@"64", self.n_slots * self.slot_bytes);
        const keys = layers.len * self.max_expert;
        self.slot_of = try gpa.alloc(u32, keys);
        @memset(self.slot_of, none);
        self.usage = try gpa.alloc(u32, keys);
        @memset(self.usage, 0);
        self.owner = try gpa.alloc(u32, self.n_slots);
        @memset(self.owner, none);
        self.stamp = try gpa.alloc(u32, self.n_slots);
        @memset(self.stamp, 0);
        if (gpu.enabled and gpu.budget > gpu.used and gpuReady(layers)) {
            self.gpu_of = try gpa.alloc(u32, keys);
            @memset(self.gpu_of, 0);
            self.staging = try gpa.alignedAlloc(u8, .@"64", self.slot_bytes);
        }
    }

    /// The VRAM tier needs a kernel for every expert projection's format.
    fn gpuReady(layers: []const ?ExpertLayer) bool {
        for (layers) |l| if (l) |x| for ([_]?ExpertProj{ x.gate_up, x.gate, x.up, x.down }) |p| {
            if (p) |q| if (!gpu.supports(q.dtype)) return false;
        };
        return true;
    }

    /// The read requests that bring expert `e` of layer `l` to memory at `dst`.
    fn unitReqs(l: ExpertLayer, e: usize, dst0: usize, reqs: []host.ReadReq) usize {
        var nr: usize = 0;
        var dst = dst0;
        const projs = [_]?ExpertProj{ l.gate_up, l.gate, l.up, l.down };
        for (projs) |pp| if (pp) |p| {
            reqs[nr] = .{ .file = p.file[e], .flags = host.on_demand, .offset = p.offset[e], .len = p.nbytes, .dst = dst };
            nr += 1;
            if (p.scale_nbytes != 0) {
                reqs[nr] = .{ .file = p.scale_file[e], .flags = host.on_demand, .offset = p.scale_offset[e], .len = p.scale_nbytes, .dst = dst + scaleStart(p.nbytes) };
                nr += 1;
            }
            dst += p.slotBytes();
        };
        return nr;
    }

    /// Maya's self-tuning: fill free VRAM rapidly from RAM-resident experts, then promote
    /// hot experts by evicting ones routed far less.
    pub fn promote(self: *ExpertCache, stats: *Stats) !void {
        if (!gpu.enabled or self.gpu_of.len == 0) return;
        const filling = gpu.used + self.slot_bytes <= gpu.budget;
        const limit: usize = if (filling) 32 else 4;
        for (0..limit) |_| {
            var best: usize = none;
            var best_use: u32 = 0;
            const has_room = gpu.used + self.slot_bytes <= gpu.budget;
            for (self.usage, self.gpu_of, self.slot_of, 0..) |u, g, sl, k| {
                if (g != 0 or u == 0) continue;
                if (has_room) {
                    if (sl != none and u > best_use) {
                        best = k;
                        best_use = u;
                    }
                } else if (u >= 2 and u > best_use) {
                    best = k;
                    best_use = u;
                }
            }
            if (best == none and has_room) {
                for (self.usage, self.gpu_of, 0..) |u, g, k| if (g == 0 and u >= 2 and u > best_use) {
                    best = k;
                    best_use = u;
                };
            }
            if (best == none) return;
            const l = self.layers[best / self.max_expert].?;
            const unit = l.unitBytes();
            if (gpu.used + unit > gpu.budget) {
                var cold: usize = none;
                var cold_use: u32 = none;
                for (self.usage, self.gpu_of, 0..) |u, g, k| if (g != 0 and u < cold_use) {
                    cold = k;
                    cold_use = u;
                };
                if (cold == none or cold_use * 2 >= best_use) return;
                gpu.free(self.gpu_of[cold], self.layers[cold / self.max_expert].?.unitBytes());
                self.gpu_of[cold] = 0;
                if (gpu.used + unit > gpu.budget) return;
            }
            const slot = self.slot_of[best];
            const bytes = if (slot != none) self.data[slot * self.slot_bytes ..][0..unit] else blk: {
                var reqs: [8]host.ReadReq = undefined;
                const nr = unitReqs(l, best % self.max_expert, @intFromPtr(self.staging.ptr), &reqs);
                try host.read(reqs[0..nr]);
                stats.expert_bytes_read += unit;
                break :blk self.staging[0..unit];
            };
            self.gpu_of[best] = gpu.upload(bytes);
            if (self.gpu_of[best] == 0) {
                // Device hit its real VRAM limit: tighten budget so future calls evict instead of stalling.
                gpu.budget = gpu.used;
                return;
            }
        }
    }

    fn victim(self: *ExpertCache, next_free: *usize) usize {
        if (next_free.* < self.n_slots and self.owner[next_free.*] == none) {
            defer next_free.* += 1;
            return next_free.*;
        }
        var best: usize = 0;
        var best_stamp: u32 = none;
        for (self.stamp, 0..) |s, i| {
            if (s < best_stamp and s != self.clock) {
                best = i;
                best_stamp = s;
            }
        }
        return best;
    }

    /// An expert held only on the GPU: views laid out as in slot 0, never read on the CPU.
    fn gpuView(self: *ExpertCache, l: ExpertLayer, e: usize, id: u32) ExpertView {
        var v = self.view(l, 0, e);
        const base = @intFromPtr(self.data.ptr);
        const has_gate = l.gate != null or l.gate_up != null;
        inline for (.{ &v.gate, &v.up, &v.down }, 0..) |m, i| if (i != 0 or has_gate) {
            m.gpu = id;
            m.gpu_off = @intCast(@intFromPtr(m.data) - base);
            if (m.dtype.isSplit()) m.gpu_scale_off = @intCast(@intFromPtr(m.scales) - base);
        };
        return v;
    }

    fn view(self: *ExpertCache, l: ExpertLayer, slot: usize, e: usize) ExpertView {
        var p: [*]const u8 = self.data.ptr + slot * self.slot_bytes;
        const mk = struct {
            fn f(pp: *[*]const u8, proj: ExpertProj, ex: usize) Mat {
                defer pp.* += proj.slotBytes();
                var m: Mat = .{ .dtype = proj.dtype, .rows = proj.rows, .cols = proj.cols, .row_bytes = @intCast(proj.dtype.rowBytes(proj.cols)), .data = pp.* };
                if (proj.scale_nbytes != 0) {
                    m.scales = pp.* + scaleStart(proj.nbytes);
                    m.scale_row_bytes = @intCast(proj.dtype.scaleRowBytes(proj.cols));
                    if (proj.factor) |fs| m.factor = fs[ex];
                }
                return m;
            }
        }.f;
        var v: ExpertView = undefined;
        if (l.gate_up) |gu| {
            const m = mk(&p, gu, e);
            const half = gu.rows / 2;
            v.gate = m;
            v.gate.rows = half;
            v.up = v.gate;
            if (l.interleaved) {
                v.gate.row_bytes *= 2;
                v.up.row_bytes *= 2;
                v.gate.scale_row_bytes *= 2;
                v.up.scale_row_bytes *= 2;
                v.up.data = m.data + m.row_bytes;
                v.up.scales = m.scales + m.scale_row_bytes;
            } else {
                v.up.data = m.data + half * m.row_bytes;
                v.up.scales = m.scales + half / m.dtype.scaleRowDiv() * m.scale_row_bytes;
            }
        } else {
            if (l.gate) |g| v.gate = mk(&p, g, e);
            v.up = mk(&p, l.up.?, e);
        }
        v.down = mk(&p, l.down, e);
        return v;
    }

    /// Guess the next sparse layer's experts by running its router on this layer's FFN input
    /// (the residual stream changes little from one layer to the next), and ask the host to
    /// start reading the ones not resident while this layer computes. A wrong guess costs
    /// bandwidth only: the cache itself is untouched until `fetch`.
    fn prefetchNext(self: *ExpertCache, layer: usize, x: []const f32) void {
        if (self.all_resident) return;
        var n = layer + 1;
        const l = while (n < self.layers.len) : (n += 1) {
            if (self.layers[n]) |nl| break nl;
        } else return;
        const r = l.router orelse return; // e.g. hash-routed: experts follow the token id
        const scores = self.guess[0..l.n];
        if (r.transposed) matvecT(r.w, x, scores) else matvec(r.w, x, scores);
        for (scores, 0..) |*s, e| {
            s.* = switch (r.score) {
                .logit => s.*,
                .sigmoid => kernels.sigmoid(s.*),
                .sqrt_softplus => @sqrt(kernels.softplus(s.*)),
            } + if (r.bias) |b| b[e] else 0;
        }
        var ids: [64]u32 = undefined;
        const k = @min(self.top_k, l.n);
        kernels.topk(scores, k, ids[0..k]);
        var reqs: [64 * 8]host.ReadReq = undefined;
        var nr: usize = 0;
        for (ids[0..k]) |e| {
            const kk = self.key(n, e);
            if (self.slot_of[kk] != none or (self.gpu_of.len != 0 and self.gpu_of[kk] != 0)) continue;
            nr += unitReqs(l, e, 0, reqs[nr..]); // dst 0: a prefetch only warms the host's side
        }
        host.prefetch(reqs[0..nr]);
    }

    /// Make the given experts of `layer` resident (one batched host read for the misses), then
    /// start reading the next sparse layer's likely experts. `x` is this layer's FFN input.
    pub fn fetch(self: *ExpertCache, stats: *Stats, layer: usize, ids: []const u32, x: []const f32, out: []ExpertView) !void {
        if (pager.failed) return error.HostRead; // `x` came from a product that could not read its weights
        const l = self.layers[layer].?;
        self.clock +%= 1;
        var reqs: [64 * 8]host.ReadReq = undefined;
        var nr: usize = 0;
        var next_free: usize = 0;
        while (next_free < self.n_slots and self.owner[next_free] != none) next_free += 1;
        for (ids, 0..) |e, i| {
            const k = self.key(layer, e);
            self.usage[k] +|= 1;
            if (gpu.enabled and self.gpu_of.len != 0 and self.gpu_of[k] != 0) {
                stats.expert_hits += 1;
                out[i] = self.gpuView(l, e, self.gpu_of[k]);
                continue;
            }
            var slot = self.slot_of[k];
            if (slot != none) {
                stats.expert_hits += 1;
            } else {
                stats.expert_misses += 1;
                const s = self.victim(&next_free);
                if (self.owner[s] != none) self.slot_of[self.owner[s]] = none;
                self.owner[s] = @intCast(k);
                self.slot_of[k] = @intCast(s);
                slot = @intCast(s);
                nr += unitReqs(l, e, @intFromPtr(self.data.ptr) + s * self.slot_bytes, reqs[nr..]);
                stats.expert_bytes_read += l.unitBytes();
            }
            self.stamp[slot] = self.clock;
            out[i] = self.view(l, slot, e);
        }
        host.read(reqs[0..nr]) catch |err| {
            // The bytes never came: a later token must not take these slots for loaded experts.
            for (ids) |e| {
                const k = self.key(layer, e);
                if (self.slot_of[k] == none) continue;
                self.owner[self.slot_of[k]] = none;
                self.slot_of[k] = none;
            }
            return err;
        };
        self.prefetchNext(layer, x);
    }
};

/// Collect a layer's experts from per-expert tensors (`fmt` has `{d}` for the layer and
/// `{e}`-style expert index) or from merged 3D tensors (GGUF's `*_exps`).
pub fn expertProj(m: *Model, n: usize, per_expert: []const []const u8, merged: ?[]const u8) !?ExpertProj {
    if (merged) |name| if (m.info(name)) |t| {
        const per: usize = @intCast(t.nbytes / t.ne[2]);
        var p: ExpertProj = .{ .dtype = t.dtype, .rows = @intCast(t.ne[1]), .cols = @intCast(t.ne[0]), .nbytes = per, .file = try m.gpa.alloc(u32, n), .offset = try m.gpa.alloc(u64, n) };
        for (0..n) |e| {
            p.file[e] = t.file;
            p.offset[e] = t.offset + @as(u64, e) * per;
        }
        if (t.scale) |s| {
            p.scale_nbytes = @intCast(s.nbytes / t.ne[2]);
            p.scale_file = try m.gpa.alloc(u32, n);
            p.scale_offset = try m.gpa.alloc(u64, n);
            for (0..n) |e| {
                p.scale_file[e] = s.file;
                p.scale_offset[e] = s.offset + @as(u64, e) * p.scale_nbytes;
            }
            p.factor = try m.factors(name);
        }
        return p;
    };
    if (per_expert.len == 0) return null;
    const t0 = m.info(per_expert[0]) orelse return null;
    var p: ExpertProj = .{ .dtype = t0.dtype, .rows = @intCast(t0.rows()), .cols = @intCast(t0.ne[0]), .nbytes = @intCast(t0.nbytes), .file = try m.gpa.alloc(u32, n), .offset = try m.gpa.alloc(u64, n) };
    if (t0.scale) |s| {
        p.scale_nbytes = @intCast(s.nbytes);
        p.scale_file = try m.gpa.alloc(u32, n);
        p.scale_offset = try m.gpa.alloc(u64, n);
    }
    var fac: ?[]f32 = null;
    for (per_expert, 0..) |name, e| {
        const t = m.info(name) orelse return error.MissingTensor;
        if (t.nbytes != p.nbytes) return error.UnevenExperts;
        p.file[e] = t.file;
        p.offset[e] = t.offset;
        if (t.scale) |s| {
            p.scale_file[e] = s.file;
            p.scale_offset[e] = s.offset;
            if (try m.factors(name)) |f| {
                if (fac == null) {
                    fac = try m.gpa.alloc(f32, n);
                    @memset(fac.?, 1);
                }
                fac.?[e] = f[0];
            }
        }
    }
    p.factor = fac;
    return p;
}

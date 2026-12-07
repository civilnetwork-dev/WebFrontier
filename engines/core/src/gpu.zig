//! Maya's WebGPU offload. Matrices uploaded to VRAM (dense weights within the budget, then
//! the hottest routed experts) run their matrix-vector products on the GPU; the host worker
//! executes each call as one command submission. Only the Maya build turns this on.
const std = @import("std");
const builtin = @import("builtin");
const root = @import("root");
const quant = @import("quant.zig");
const qt = @import("quant_tables.zig");
const Mat = @import("model.zig").Mat;

pub const enabled = builtin.cpu.arch.isWasm() and @hasDecl(root, "maya_gpu") and root.maya_gpu;

extern fn host_gpu_alloc(src: [*]const u8, len: usize) u32;
extern fn host_gpu_load(desc: *const LoadDesc) u32;
extern fn host_gpu_free(id: u32) i32;
extern fn host_gpu_run(jobs: [*]const Job, n: u32) i32;
extern fn host_gpu_submit(jobs: [*]const Job, n: u32) i32;
extern fn host_gpu_wait() i32;

/// Stream one dense matrix (and optional scales) straight from the host's model reader into
/// VRAM without passing through engine linear memory (packages/sdk/src/gpu.ts).
pub const LoadDesc = extern struct {
    file: u32,
    scale_file: u32,
    offset: u64,
    nbytes: u64,
    scale_offset: u64,
    scale_nbytes: u64,
    row_bytes: u32,
    rows: u32,
    scale_row_bytes: u32,
    scale_row_div: u32,
};

/// Job.flags
pub const transposed_flag: u32 = 1;
/// `x` is a float offset into the batch's GPU temp buffer, not a host address.
pub const x_temp: u32 = 2;
/// `y` is a float offset into the temp buffer: the result stays on the GPU.
pub const y_temp: u32 = 4;
/// Elementwise gated activation in the temp buffer: temp[x + i] = act(temp[x + i], temp[y + i])
/// for i < rows; `dtype` is the activation, `factor` and `cols` (f32 bits) its two parameters.
pub const act_flag: u32 = 8;

/// One matrix-vector product (or activation), as the host worker reads it (packages/sdk/src/gpu.ts).
pub const Job = extern struct {
    buf: u32,
    dtype: u32,
    rows: u32,
    cols: u32,
    data_off: u32,
    row_bytes: u32,
    scale_off: u32,
    scale_row_bytes: u32,
    scale_row_div: u32,
    flags: u32,
    factor: f32,
    /// Starting row within the matrix (for head slices such as MLA's kv_b).
    row0: u32 = 0,
    /// GPU buffer of the IQ lattices (`grid_bytes`), read by the dtypes that decode through them.
    aux: u32 = 0,
    x: u64,
    y: u64,
};

pub var budget: u64 = 0;
pub var used: u64 = 0;

/// The IQ lattices back to back, at the byte offsets the kernels use (packages/sdk/src/gpu.ts).
const grid_bytes = @as([2048]u8, @bitCast(qt.iq2xxs_grid)) ++ @as([4096]u8, @bitCast(qt.iq2xs_grid)) ++
    @as([8192]u8, @bitCast(qt.iq2s_grid)) ++ @as([1024]u8, @bitCast(qt.iq3xxs_grid)) ++
    @as([2048]u8, @bitCast(qt.iq3s_grid)) ++ @as([16384]u8, @bitCast(qt.iq1s_grid));
var grid_buf: u32 = 0;
var grid_tried = false;

/// The lattice buffer, uploaded the first time a matrix needs it; 0 when it did not fit.
fn grids() u32 {
    if (!grid_tried) {
        grid_tried = true;
        grid_buf = upload(&grid_bytes);
    }
    return grid_buf;
}

/// Smaller matrices stay in RAM: the CPU finishes them (~0.1 ms) long before one GPU round
/// trip returns (~3.5 ms in Chrome on D3D12), and alone in a call they would each cost one.
/// shortcut: fixed for that latency; measure it per device if fast-sync GPUs regress.
pub const min_bytes: u64 = 1 << 20;

/// Whether matrices of `dt` can run on the GPU. Call it only while no batch is in flight
/// (model load): the IQ dtypes upload their lattices on first use.
pub fn supports(dt: quant.DType) bool {
    return switch (dt) {
        .f32, .f16, .bf16, .q4_0, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs => true,
        .mx4, .nv4, .mx8, .f8b, .f8be, .f8be32 => true,
        .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => grids() != 0,
        else => false,
    };
}

/// Copy `bytes` into a new GPU buffer; 0 when off, over budget or refused by the device.
pub fn upload(bytes: []const u8) u32 {
    if (!enabled or used + bytes.len > budget) return 0;
    const id = host_gpu_alloc(bytes.ptr, bytes.len);
    if (id != 0) used += std.mem.alignForward(u64, bytes.len, 4);
    return id;
}

/// Stream a matrix directly from host storage into VRAM; 0 when off, over budget or refused.
pub fn loadFromHost(desc: LoadDesc, total_bytes: u64) u32 {
    if (!enabled or used + total_bytes > budget) return 0;
    const id = host_gpu_load(&desc);
    if (id != 0) used += std.mem.alignForward(u64, total_bytes, 4);
    return id;
}

pub fn free(id: u32, len: usize) void {
    if (!enabled or id == 0) return;
    _ = host_gpu_free(id);
    used -|= std.mem.alignForward(u64, len, 4);
}

pub fn job(w: Mat, x: []const f32, y: []f32, transposed: bool) Job {
    return jobSlice(w, 0, w.rows, x, y, transposed);
}

pub fn jobSlice(w: Mat, row0: usize, rows: usize, x: []const f32, y: []f32, transposed: bool) Job {
    const split = w.dtype.isSplit();
    return .{
        .buf = w.gpu,
        .dtype = @backingInt(w.dtype),
        .rows = @intCast(rows),
        .cols = @intCast(w.cols),
        .data_off = w.gpu_off,
        .row_bytes = @intCast(w.row_bytes),
        .scale_off = if (split) w.gpu_scale_off else 0,
        .scale_row_bytes = if (split) @intCast(w.scale_row_bytes) else 0,
        .scale_row_div = @intCast(w.dtype.scaleRowDiv()),
        .flags = if (transposed) transposed_flag else 0,
        .factor = w.factor,
        .row0 = @intCast(row0),
        .aux = grid_buf,
        .x = @intFromPtr(x.ptr),
        .y = @intFromPtr(y.ptr),
    };
}

pub fn run(jobs: []const Job) void {
    if (host_gpu_run(jobs.ptr, @intCast(jobs.len)) != 0) @panic("GPU matrix-vector product failed");
}

/// Start `jobs` and return once the host has copied their inputs, so the CPU can work
/// meanwhile. Outputs are valid only after `wait`; no other GPU call may come in between.
pub fn submit(jobs: []const Job) void {
    if (host_gpu_submit(jobs.ptr, @intCast(jobs.len)) != 0) @panic("GPU matrix-vector product failed");
}

pub fn wait() void {
    if (host_gpu_wait() != 0) @panic("GPU matrix-vector product failed");
}

pub fn matvec(w: Mat, x: []const f32, y: []f32, transposed: bool) void {
    run(&.{job(w, x, y, transposed)});
}

/// Gated activations the GPU applies between FFN projections (common.Act).
pub const Act = struct { kind: u32, a: f32 = 0, b: f32 = 0 };

/// One submission of dependent work: FFNs whose gate/up results and activations stay in GPU
/// memory, so only each FFN's output is read back.
pub const Chain = struct {
    jobs: [272]Job = undefined,
    n: usize = 0,
    /// Floats of temp buffer handed out so far.
    temp: u32 = 0,

    /// out = down(act(gate x, up x)); every matrix must be in VRAM.
    pub fn ffn(self: *Chain, gate: Mat, up: Mat, down: Mat, x: []const f32, out: []f32, act: Act) void {
        std.debug.assert(self.n + 4 <= self.jobs.len);
        const ff: u32 = @intCast(gate.rows);
        const g = self.temp;
        const u = g + ff;
        self.temp = u + ff;
        var jg = job(gate, x, out, false);
        jg.flags = y_temp;
        jg.y = g;
        var ju = job(up, x, out, false);
        ju.flags = y_temp;
        ju.y = u;
        var jd = job(down, x, out, false);
        jd.flags = x_temp;
        jd.x = g;
        self.jobs[self.n..][0..4].* = .{ jg, ju, .{
            .buf = 0,
            .dtype = act.kind,
            .rows = ff,
            .cols = @bitCast(act.b),
            .data_off = 0,
            .row_bytes = 0,
            .scale_off = 0,
            .scale_row_bytes = 0,
            .scale_row_div = 1,
            .flags = act_flag,
            .factor = act.a,
            .x = g,
            .y = u,
        }, jd };
        self.n += 4;
    }

    pub fn run(self: *const Chain) void {
        if (enabled and self.n > 0) gpu_run(self.jobs[0..self.n]);
    }

    pub fn submit(self: *const Chain) void {
        if (enabled and self.n > 0) gpu_submit(self.jobs[0..self.n]);
    }
};

const gpu_run = run;
const gpu_submit = submit;

/// Every matrix of an FFN in VRAM, so `Chain.ffn` can run it.
pub fn resident(mats: []const Mat) bool {
    if (!enabled) return false;
    for (mats) |m| if (m.gpu == 0) return false;
    return true;
}

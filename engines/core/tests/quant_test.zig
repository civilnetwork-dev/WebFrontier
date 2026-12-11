const std = @import("std");
const core = @import("core");
const options = @import("options");

const DType = core.quant.DType;

fn check(io: std.Io, comptime name: []const u8, dt: DType) !void {
    const gpa = std.testing.allocator;
    var dir = try std.Io.Dir.cwd().openDir(io, options.fixtures ++ "/quant", .{});
    defer dir.close(io);
    const blocks = try dir.readFileAlloc(io, name ++ ".blocks", gpa, .unlimited);
    defer gpa.free(blocks);
    const ref_bytes = try dir.readFileAlloc(io, name ++ ".f32", gpa, .unlimited);
    defer gpa.free(ref_bytes);
    const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref_bytes);

    const out = try gpa.alloc(f32, ref.len);
    defer gpa.free(out);
    core.quant.dequantRow(dt, blocks.ptr, out);
    for (ref, out, 0..) |r, o, i| {
        if (@abs(r - o) > 1e-6 * @max(1.0, @abs(r))) {
            std.debug.print("{s}[{d}]: want {d} got {d}\n", .{ name, i, r, o });
            return error.Mismatch;
        }
    }
    // dotRow must agree with decode-then-dot.
    const x = try gpa.alloc(f32, ref.len);
    defer gpa.free(x);
    for (x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    var want: f64 = 0;
    for (ref, x) |r, xv| want += r * xv;
    const got = core.quant.dotRow(dt, blocks.ptr, x);
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(want)), got, 1e-4);
}

test "dequantization matches gguf-py" {
    const io = std.testing.io;
    inline for (.{
        .{ "q4_0", DType.q4_0 },     .{ "q4_1", DType.q4_1 },       .{ "q5_0", DType.q5_0 },
        .{ "q5_1", DType.q5_1 },     .{ "q8_0", DType.q8_0 },       .{ "q2_k", DType.q2_k },
        .{ "q3_k", DType.q3_k },     .{ "q4_k", DType.q4_k },       .{ "q5_k", DType.q5_k },
        .{ "q6_k", DType.q6_k },     .{ "iq2_xxs", DType.iq2_xxs }, .{ "iq2_xs", DType.iq2_xs },
        .{ "iq2_s", DType.iq2_s },   .{ "iq3_xxs", DType.iq3_xxs }, .{ "iq3_s", DType.iq3_s },
        .{ "iq1_s", DType.iq1_s },   .{ "iq1_m", DType.iq1_m },     .{ "iq4_nl", DType.iq4_nl },
        .{ "iq4_xs", DType.iq4_xs }, .{ "tq1_0", DType.tq1_0 },     .{ "tq2_0", DType.tq2_0 },
        .{ "mxfp4", DType.mxfp4 },   .{ "nvfp4", DType.nvfp4 },     .{ "bf16", DType.bf16 },
        .{ "f16", DType.f16 },
    }) |c| try check(io, c[0], c[1]);
}

fn checkSplit(io: std.Io, comptime name: []const u8, dt: DType, factor: f32) !void {
    const gpa = std.testing.allocator;
    const n = 256;
    var dir = try std.Io.Dir.cwd().openDir(io, options.fixtures ++ "/quant", .{});
    defer dir.close(io);
    const values = try dir.readFileAlloc(io, "split_" ++ name ++ ".values", gpa, .unlimited);
    defer gpa.free(values);
    const scales = try dir.readFileAlloc(io, "split_" ++ name ++ ".scales", gpa, .unlimited);
    defer gpa.free(scales);
    const ref_bytes = try dir.readFileAlloc(io, "split_" ++ name ++ ".f32", gpa, .unlimited);
    defer gpa.free(ref_bytes);
    const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref_bytes);
    const w: core.model.Mat = .{
        .dtype = dt,
        .rows = n,
        .cols = n,
        .row_bytes = @intCast(dt.rowBytes(n)),
        .data = values.ptr,
        .scales = scales.ptr,
        .scale_row_bytes = @intCast(dt.scaleRowBytes(n)),
        .factor = factor,
    };
    var row: [n]f32 = undefined;
    var x: [n]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    for (0..n) |r| {
        w.dequant(r, 0, &row);
        var want: f64 = 0;
        for (ref[r * n ..][0..n], row, x) |a, b, xv| {
            if (@abs(a - b) > 1e-6 * @max(1.0, @abs(a))) {
                std.debug.print("split {s}[{d}]: want {d} got {d}\n", .{ name, r, a, b });
                return error.Mismatch;
            }
            want += a * xv;
        }
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), w.dot(r, &x), 1e-3 * @max(1.0, @abs(@as(f32, @floatCast(want)))));
    }
    try checkPaged(io, name, w, &x);
}

/// Left on the host and read a few rows at a time, `w` gives the same products.
fn checkPaged(io: std.Io, comptime name: []const u8, w: core.model.Mat, x: []const f32) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    try core.host_native.open(core.mem.gpa, io, options.fixtures ++ "/quant");
    var t: core.index.TensorInfo = .{ .dtype = w.dtype, .ne = .{ w.cols, w.rows, 1, 1 }, .n_dims = 2, .file = 0, .offset = 0, .nbytes = w.rows * w.row_bytes };
    for (try core.host.files(gpa)) |f| {
        if (std.mem.eql(u8, f.name, "split_" ++ name ++ ".values")) t.file = f.index;
        if (std.mem.eql(u8, f.name, "split_" ++ name ++ ".scales")) t.scale = .{ .file = f.index, .offset = 0, .nbytes = f.size };
    }
    core.pager.init(1); // as few rows at a time as share their scales
    var p = w;
    var lost = w;
    try core.pager.add(gpa, &p, t);
    t.offset = 1 << 40;
    try core.pager.add(gpa, &lost, t);
    core.pager.reserve(p, p.rows);
    try core.pager.ready(gpa);
    for (0..2) |_| { // the second token reads ahead in the first one's order
        core.pager.begin();
        try sameProducts(w, p, x);
        try sameProducts(w.slice(128, 128), p.slice(128, 128), x);
        try sameProducts(w, core.pager.whole(p), x);
        try std.testing.expect(!core.pager.failed);
    }
    var y: [256]f32 = undefined;
    core.model.matvec(lost, x, &y);
    try std.testing.expect(core.pager.failed);
}

fn sameProducts(a: core.model.Mat, b: core.model.Mat, x: []const f32) !void {
    var ya: [256]f32 = undefined;
    var yb: [256]f32 = undefined;
    core.model.matvec(a, x, &ya);
    core.model.matvec(b, x, &yb);
    try std.testing.expectEqualSlices(f32, ya[0..a.rows], yb[0..a.rows]);
    core.model.matvecT(a, x, &ya);
    core.model.matvecT(b, x, &yb);
    try std.testing.expectEqualSlices(f32, ya[0..a.cols], yb[0..a.cols]);
}

test "split-scale formats match transformers" {
    const io = std.testing.io;
    try checkSplit(io, "mx4", .mx4, 1);
    try checkSplit(io, "nv4", .nv4, 1.5);
    try checkSplit(io, "mx8", .mx8, 1);
    try checkSplit(io, "f8b", .f8b, 1);
    try checkSplit(io, "f8be", .f8be, 1);
    try checkSplit(io, "f8be32", .f8be32, 1);
}

test "compressed-tensors NVFP4 names load as NVFP4" {
    const io = std.testing.io;
    const gpa = core.mem.gpa;
    try core.host_native.open(gpa, io, options.fixtures ++ "/quant/packed");
    var m: core.model.Model = .{ .gpa = gpa, .idx = try core.index.open(gpa), .cfg = undefined, .opts = .{} };
    const got = try m.vec("w.weight");
    const want = try std.Io.Dir.cwd().readFileAlloc(io, options.fixtures ++ "/quant/split_nv4.f32", gpa, .unlimited);
    const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, want);
    try std.testing.expectEqual(ref.len, got.len);
    for (ref, got) |r, g| try std.testing.expectApproxEqAbs(r, g, 1e-6 * @max(1.0, @abs(r)));
}

test "E4M3FN round-trip preserves dynamic range and signs" {
    var v = [_]f32{ 0.0, 1.0, -1.0, 0.5, -0.25, 2.0, -2.0, 0.01 };
    core.quant.roundTripE4M3(&v);
    try std.testing.expectEqual(@as(f32, 0.0), v[0]);
    try std.testing.expectApproxEqRel(@as(f32, 2.0), v[5], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, -2.0), v[6], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, 1.0), v[1], 1e-6);
    try std.testing.expectApproxEqRel(@as(f32, -1.0), v[2], 1e-6);
    try std.testing.expect(v[4] < 0 and v[7] > 0);
    var zero = [_]f32{ 0, 0, 0, 0 };
    core.quant.roundTripE4M3(&zero);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &zero);
}

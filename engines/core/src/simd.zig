//! Portable SIMD: @Vector lowers to simd128 on WebAssembly and to SSE/AVX/NEON natively.
const std = @import("std");

pub const VL = std.simd.suggestVectorLength(f32) orelse 4;
pub const V = @Vector(VL, f32);

inline fn load(s: []const f32, i: usize) V {
    return s[i..][0..VL].*;
}

pub fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    // Four independent sums: one chain would wait on the add latency every step.
    var acc: [4]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * VL <= a.len) : (i += 4 * VL) {
        inline for (&acc, 0..) |*s, k| s.* += load(a, i + k * VL) * load(b, i + k * VL);
    }
    while (i + VL <= a.len) : (i += VL) acc[0] += load(a, i) * load(b, i);
    var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

pub fn dotUnaligned(a: []align(1) const f32, b: []const f32) f32 {
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + VL <= a.len) : (i += VL) {
        const va: V = a[i..][0..VL].*;
        acc += va * load(b, i);
    }
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

inline fn f16x(w: [*]align(1) const f16, i: usize) V {
    const h: @Vector(VL, f16) = w[i..][0..VL].*;
    return @floatCast(h);
}

pub fn dotF16(src: [*]const u8, x: []const f32) f32 {
    const w: [*]align(1) const f16 = @ptrCast(src);
    var acc: [4]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * VL <= x.len) : (i += 4 * VL) {
        inline for (&acc, 0..) |*s, k| s.* += f16x(w, i + k * VL) * load(x, i + k * VL);
    }
    while (i + VL <= x.len) : (i += VL) acc[0] += f16x(w, i) * load(x, i);
    var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < x.len) : (i += 1) s += @as(f32, @floatCast(w[i])) * x[i];
    return s;
}

inline fn bf16x(w: [*]align(1) const u16, i: usize) V {
    const h: @Vector(VL, u16) = w[i..][0..VL].*;
    return @bitCast(@as(@Vector(VL, u32), h) << @splat(16));
}

pub fn dotBf16(src: [*]const u8, x: []const f32) f32 {
    const w: [*]align(1) const u16 = @ptrCast(src);
    var acc: [4]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * VL <= x.len) : (i += 4 * VL) {
        inline for (&acc, 0..) |*s, k| s.* += bf16x(w, i + k * VL) * load(x, i + k * VL);
    }
    while (i + VL <= x.len) : (i += VL) acc[0] += bf16x(w, i) * load(x, i);
    var s = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < x.len) : (i += 1) s += @as(f32, @bitCast(@as(u32, w[i]) << 16)) * x[i];
    return s;
}

/// y += a * x
pub fn axpy(y: []f32, a: f32, x: []const f32) void {
    const va: V = @splat(a);
    var i: usize = 0;
    while (i + VL <= y.len) : (i += VL) y[i..][0..VL].* = load(y, i) + va * load(x, i);
    while (i < y.len) : (i += 1) y[i] += a * x[i];
}

pub fn scale(y: []f32, a: f32) void {
    for (y) |*v| v.* *= a;
}

pub fn add(y: []f32, x: []const f32) void {
    var i: usize = 0;
    while (i + VL <= y.len) : (i += VL) y[i..][0..VL].* = load(y, i) + load(x, i);
    while (i < y.len) : (i += 1) y[i] += x[i];
}

pub fn sumSquares(x: []const f32) f32 {
    return dot(x, x);
}

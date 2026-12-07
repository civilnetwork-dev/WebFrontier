//! Weight storage formats: GGUF's block quantizations plus the plain float types of
//! safetensors checkpoints. Layouts and decoding follow ggml (dequantize_row_*), checked
//! against gguf-py in tests/quant_test.zig.
const std = @import("std");
const builtin = @import("builtin");
const t = @import("quant_tables.zig");
const simd = @import("simd.zig");

pub const QK_K = 256;

/// GGML type ids, so a GGUF tensor's type maps without translation.
pub const DType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    // Not GGML: raw bytes of checkpoint formats that keep values and scales in separate
    // tensors. A split matrix's scales live beside it (Mat.scales); see `splitDot`.
    /// E2M1 pairs, even element in the low nibble; E8M0 scale per 32 (MXFP4).
    mx4 = 0x100,
    /// E2M1 pairs; E4M3 scale per 16, times a per-matrix factor (NVFP4).
    nv4 = 0x101,
    /// E4M3 values; E8M0 scale per 32 (MXFP8).
    mx8 = 0x102,
    /// E4M3 values; f32 scale per 128x128 block (`weight_scale_inv`).
    f8b = 0x103,
    /// E4M3 values; E8M0 scale per 128x128 block.
    f8be = 0x104,
    /// E4M3 values with an E8M0 scale per 32x32 block (DeepSeek V4.1).
    f8be32 = 0x105,
    /// Unscaled E4M3, unsigned bytes and E8M0 exponents as stored in safetensors.
    f8 = 0x110,
    u8 = 0x111,
    e8m0 = 0x112,
    _,

    /// Weights per block.
    pub fn blockSize(self: DType) u32 {
        return switch (self) {
            .f32, .f16, .bf16, .i8, .i16, .i32, .i64 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .iq4_nl, .mxfp4 => 32,
            .nvfp4 => 64,
            .mx4, .nv4 => 2,
            .mx8, .f8b, .f8be, .f8be32, .f8, .u8, .e8m0 => 1,
            else => QK_K,
        };
    }

    /// Bytes per block; 0 for a type this engine cannot read.
    pub fn typeSize(self: DType) u32 {
        return switch (self) {
            .i64 => 8,
            .f32, .i32 => 4,
            .f16, .bf16, .i16 => 2,
            .i8, .mx4, .nv4, .mx8, .f8b, .f8be, .f8be32, .f8, .u8, .e8m0 => 1,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq4_nl => 18,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .iq1_m => 56,
            .tq1_0 => 54,
            .tq2_0 => 66,
            .mxfp4 => 17,
            .nvfp4 => 36,
            else => 0,
        };
    }

    pub fn rowBytes(self: DType, n: u64) u64 {
        return n / self.blockSize() * self.typeSize();
    }

    pub fn supported(self: DType) bool {
        return self.typeSize() != 0;
    }

    pub fn isSplit(self: DType) bool {
        return switch (self) {
            .mx4, .nv4, .mx8, .f8b, .f8be, .f8be32 => true,
            else => false,
        };
    }

    /// Columns sharing one scale.
    pub fn scaleGroup(self: DType) u32 {
        return switch (self) {
            .nv4 => 16,
            .mx4, .mx8, .f8be32 => 32,
            else => 128,
        };
    }

    /// Rows sharing one scale row (128 for block-scaled FP8).
    pub fn scaleRowDiv(self: DType) usize {
        return switch (self) {
            .f8b, .f8be => 128,
            .f8be32 => 32,
            else => 1,
        };
    }

    /// Bytes of one scale row for `cols` columns.
    pub fn scaleRowBytes(self: DType, cols: u64) u64 {
        const groups = (cols + self.scaleGroup() - 1) / self.scaleGroup();
        return if (self == .f8b) groups * 4 else groups;
    }
};

inline fn f16At(p: [*]const u8, o: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[o..][0..2], .little))));
}

inline fn u16At(p: [*]const u8, o: usize) u16 {
    return std.mem.readInt(u16, p[o..][0..2], .little);
}

inline fn u32At(p: [*]const u8, o: usize) u32 {
    return std.mem.readInt(u32, p[o..][0..4], .little);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    // Round to nearest even, as torch does.
    const u: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((u >> 16) | 0x40);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn e8m0Half(x: u8) f32 {
    const bits: u32 = if (x < 2) @as(u32, 0x00200000) << @intCast(x) else (@as(u32, x) - 1) << 23;
    return @bitCast(bits);
}

fn ue4m3Half(x: u8) f32 {
    if (x == 0 or x == 0x7f) return 0;
    const e: i32 = (x >> 3) & 0xf;
    const m: f32 = @floatFromInt(x & 7);
    const raw = if (e == 0) m * std.math.pow(f32, 2, -9) else (1.0 + m / 8.0) * std.math.pow(f32, 2, @floatFromInt(e - 7));
    return raw * 0.5;
}

fn e8m0(x: u8) f32 {
    const bits: u32 = if (x == 0) 0x00400000 else @as(u32, x) << 23;
    return @bitCast(bits);
}

/// E4M3 (finite, NaN at 0x7f/0xff) to f32, for every byte.
const e4m3_table: [256]f32 = blk: {
    @setEvalBranchQuota(1_000_000);
    var tab: [256]f32 = undefined;
    for (0..256) |i| {
        const e: i32 = (i >> 3) & 0xf;
        const m: f32 = @floatFromInt(i & 7);
        const mag = if (e == 0) m * std.math.pow(f32, 2, -9) else (1.0 + m / 8.0) * std.math.pow(f32, 2, @floatFromInt(e - 7));
        tab[i] = if (i & 0x7f == 0x7f) std.math.nan(f32) else if (i & 0x80 != 0) -mag else mag;
    }
    break :blk tab;
};

pub inline fn e4m3(x: u8) f32 {
    return e4m3_table[x];
}

/// Round a vector through OCP float8_e4m3fn with per-vector dynamic absmax scaling.
pub fn roundTripE4M3(v: []f32) void {
    var amax: f32 = 0;
    for (v) |x| amax = @max(amax, @abs(x));
    if (amax == 0) return;
    const scale = amax / 448.0;
    const inv = 448.0 / amax;
    for (v) |*x| {
        const mag = @min(@abs(x.* * inv), 448.0);
        var lo: usize = 0;
        var hi: usize = 126;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (e4m3_table[mid] < mag) lo = mid + 1 else hi = mid;
        }
        var idx = lo;
        if (idx > 0) {
            const d_lo = mag - e4m3_table[idx - 1];
            const d_hi = e4m3_table[idx] - mag;
            if (d_lo < d_hi or (d_lo == d_hi and (idx & 1) == 1)) idx -= 1;
        }
        x.* = std.math.copysign(e4m3_table[idx] * scale, x.*);
    }
}

const e2m1_values = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

/// Both E2M1 values of each byte, low nibble first.
const e2m1_pairs: [256][2]f32 = blk: {
    var tab: [256][2]f32 = undefined;
    for (0..256) |i| tab[i] = .{ e2m1_values[i & 0xf], e2m1_values[i >> 4] };
    break :blk tab;
};

fn splitScale(dt: DType, s: [*]const u8, g: usize) f32 {
    return switch (dt) {
        .nv4 => e4m3(s[g]),
        .f8b => @bitCast(u32At(s, 4 * g)),
        else => e8m0(s[g]),
    };
}

/// Decode columns [c0, c0 + y.len) of a split row (`c0` a multiple of the scale group).
pub fn splitDequant(dt: DType, src: [*]const u8, scales: [*]const u8, c0: usize, y: []f32) void {
    const gs = dt.scaleGroup();
    var c: usize = 0;
    while (c < y.len) {
        const n = @min(gs, y.len - c);
        const d = splitScale(dt, scales, (c0 + c) / gs);
        decodeValues(dt, src, c0 + c, y[c..][0..n]);
        for (y[c..][0..n]) |*v| v.* *= d;
        c += n;
    }
}

fn decodeValues(dt: DType, src: [*]const u8, c0: usize, y: []f32) void {
    switch (dt) {
        .mx4, .nv4 => {
            // c0 and y.len are even: whole bytes.
            const b = src + c0 / 2;
            for (0..y.len / 2) |i| {
                const p = e2m1_pairs[b[i]];
                y[2 * i] = p[0];
                y[2 * i + 1] = p[1];
            }
        },
        else => for (y, 0..) |*v, i| {
            v.* = e4m3(src[c0 + i]);
        },
    }
}

/// Dot product of a split row with `x`. E2M1 and E4M3 rows decode 16 weights at a time into
/// vectors (table shuffle and bit moves, exact); other cases decode a group, then reduce.
pub fn splitDot(dt: DType, src: [*]const u8, scales: [*]const u8, x: []const f32) f32 {
    const gs = dt.scaleGroup();
    if (x.len % 32 == 0 and x.len % gs == 0) switch (dt) {
        .mx4, .nv4 => return e2m1Dot(dt, src, scales, x),
        .mx8, .f8b, .f8be, .f8be32 => return e4m3Dot(dt, src, scales, x),
        else => {},
    };
    var buf: [128]f32 align(64) = undefined;
    var acc: f32 = 0;
    var c: usize = 0;
    while (c < x.len) {
        const n = @min(gs, x.len - c);
        decodeValues(dt, src, c, buf[0..n]);
        acc += splitScale(dt, scales, c / gs) * simd.dot(buf[0..n], x[c..][0..n]);
        c += n;
    }
    return acc;
}

const F4 = @Vector(4, f32);
const U16 = @Vector(16, u8);

extern fn @"llvm.wasm.swizzle"(U16, U16) U16;

/// `table[idx]` per byte (indices below 16), one instruction where the target has one.
inline fn lookup16(table: U16, idx: U16) U16 {
    if (comptime builtin.cpu.arch.isWasm() and std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128))
        return @"llvm.wasm.swizzle"(table, idx);
    if (comptime builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .ssse3))
        return asm ("pshufb %[idx], %[out]"
            : [out] "=x" (-> U16),
            : [tab] "0" (table),
              [idx] "x" (idx),
        );
    const tab: [16]u8 = table;
    const ix: [16]u8 = idx;
    var out: [16]u8 = undefined;
    for (&out, ix) |*o, k| o.* = tab[k];
    return out;
}

/// Lanes 0..7 (zip_lo) or 8..15 (zip_hi) of two vectors, interleaved: a0 b0 a1 b1 ...
const zip_lo = [16]i32{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
const zip_hi = [16]i32{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 };

/// The upper 16 bits of each E2M1 value as an f32 (the lower 16 are zero), as low and high bytes.
const e2m1_top_lo: U16 = .{ 0x00, 0x00, 0x80, 0xc0, 0x00, 0x40, 0x80, 0xc0, 0x00, 0x00, 0x80, 0xc0, 0x00, 0x40, 0x80, 0xc0 };
const e2m1_top_hi: U16 = .{ 0x00, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0 };
/// High byte of an E4M3 code's f32 upper half by the code's high nibble: sign, then exponent bits.
const e4m3_top_hi: U16 = .{ 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87 };

/// Four f32 whose upper halves are words 4k..4k+3 of `w` (lower halves zero). A @bitCast between
/// lane counts lowers byte by byte, so the words are read back through memory (free once inlined).
inline fn widenTop(w: U16, comptime k: usize) F4 {
    const words: @Vector(8, u16) = @as(*align(1) const @Vector(8, u16), @ptrCast(&w)).*;
    const half: @Vector(4, u16) = @shuffle(u16, words, undefined, [4]i32{ 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3 });
    return @bitCast(@as(@Vector(4, u32), half) << @splat(16));
}

/// Lane sums of 16 weights times x[0..16], the weights given as the low and high bytes of their
/// f32 upper halves and multiplied by `m` (a power of two, so exact).
inline fn topDot(lo: U16, hi: U16, m: F4, x: *const [16]f32) F4 {
    const w0 = @shuffle(u8, lo, hi, zip_lo);
    const w1 = @shuffle(u8, lo, hi, zip_hi);
    const p0 = widenTop(w0, 0) * m * @as(F4, x[0..4].*);
    const p1 = widenTop(w0, 1) * m * @as(F4, x[4..8].*);
    const p2 = widenTop(w1, 0) * m * @as(F4, x[8..12].*);
    const p3 = widenTop(w1, 1) * m * @as(F4, x[12..16].*);
    return (p0 + p1) + (p2 + p3);
}

/// MXFP4 / NVFP4: 32 weights per 16 bytes. Each nibble indexes the bytes of its exact f32 value.
fn e2m1Dot(dt: DType, src: [*]const u8, scales: [*]const u8, x: []const f32) f32 {
    const low: U16 = @splat(0x0f);
    const four: @Vector(16, u3) = @splat(4);
    const one: F4 = @splat(1);
    var acc: F4 = @splat(0);
    var c: usize = 0;
    while (c < x.len) : (c += 32) {
        const b: U16 = src[c / 2 ..][0..16].*;
        const codes0 = @shuffle(u8, b & low, b >> four, zip_lo);
        const codes1 = @shuffle(u8, b & low, b >> four, zip_hi);
        const d0 = topDot(lookup16(e2m1_top_lo, codes0), lookup16(e2m1_top_hi, codes0), one, x[c..][0..16]);
        const d1 = topDot(lookup16(e2m1_top_lo, codes1), lookup16(e2m1_top_hi, codes1), one, x[c + 16 ..][0..16]);
        if (dt == .mx4) {
            acc += @as(F4, @splat(splitScale(dt, scales, c / 32))) * (d0 + d1);
        } else {
            acc += @as(F4, @splat(splitScale(dt, scales, c / 16))) * d0 + @as(F4, @splat(splitScale(dt, scales, c / 16 + 1))) * d1;
        }
    }
    return @reduce(.Add, acc);
}

/// MXFP8 and FP8 block formats: E4M3 weights, one scale per group. The sign, exponent and
/// mantissa bits move into an f32 whose exponent bias is off by 120; scaling by 2^120 is exact for
/// normals and subnormals alike. (The NaN codes 0x7f/0xff decode as +-480: never in weights.)
fn e4m3Dot(dt: DType, src: [*]const u8, scales: [*]const u8, x: []const f32) f32 {
    const gs = dt.scaleGroup();
    const four: @Vector(16, u3) = @splat(4);
    const bias: F4 = @splat(0x1p120);
    var acc: F4 = @splat(0);
    var c: usize = 0;
    while (c < x.len) : (c += gs) {
        var g: F4 = @splat(0);
        var k: usize = 0;
        while (k < gs) : (k += 16) {
            const b: U16 = src[c + k ..][0..16].*;
            g += topDot(b << four, lookup16(e4m3_top_hi, b >> four), bias, x[c + k ..][0..16]);
        }
        acc += @as(F4, @splat(splitScale(dt, scales, c / gs))) * g;
    }
    return @reduce(.Add, acc);
}

fn scaleMinK4(j: usize, q: [*]const u8) [2]u8 {
    if (j < 4) return .{ q[j] & 63, q[j + 4] & 63 };
    return .{ (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4) };
}

/// Decode one block at `b` into `y` (blockSize values).
pub fn dequantBlock(dt: DType, b: [*]const u8, y: []f32) void {
    switch (dt) {
        .f32 => y[0] = @bitCast(u32At(b, 0)),
        .f16 => y[0] = f16At(b, 0),
        .bf16 => y[0] = bf16ToF32(u16At(b, 0)),
        .i8 => y[0] = @floatFromInt(@as(i8, @bitCast(b[0]))),
        .i16 => y[0] = @floatFromInt(@as(i16, @bitCast(u16At(b, 0)))),
        .i32 => y[0] = @floatFromInt(@as(i32, @bitCast(u32At(b, 0)))),
        .i64 => y[0] = @floatFromInt(@as(i64, @bitCast(std.mem.readInt(u64, b[0..8], .little)))),
        .q4_0 => {
            const d = f16At(b, 0);
            for (0..16) |j| {
                y[j] = (@as(f32, @floatFromInt(b[2 + j] & 0xf)) - 8) * d;
                y[j + 16] = (@as(f32, @floatFromInt(b[2 + j] >> 4)) - 8) * d;
            }
        },
        .q4_1 => {
            const d = f16At(b, 0);
            const m = f16At(b, 2);
            for (0..16) |j| {
                y[j] = @as(f32, @floatFromInt(b[4 + j] & 0xf)) * d + m;
                y[j + 16] = @as(f32, @floatFromInt(b[4 + j] >> 4)) * d + m;
            }
        },
        .q5_0, .q5_1 => {
            const has_min = dt == .q5_1;
            const d = f16At(b, 0);
            const m: f32 = if (has_min) f16At(b, 2) else 0;
            const o: usize = if (has_min) 4 else 2;
            const qh = u32At(b, o);
            const qs = b + o + 4;
            const bias: f32 = if (has_min) 0 else 16;
            for (0..16) |j| {
                const sh: u5 = @intCast(j);
                const h0: u8 = @intCast(((qh >> sh) << 4) & 0x10);
                const h1: u8 = @intCast((qh >> (sh + 12)) & 0x10);
                y[j] = (@as(f32, @floatFromInt((qs[j] & 0xf) | h0)) - bias) * d + m;
                y[j + 16] = (@as(f32, @floatFromInt((qs[j] >> 4) | h1)) - bias) * d + m;
            }
        },
        .q8_0 => {
            const d = f16At(b, 0);
            for (0..32) |j| y[j] = @as(f32, @floatFromInt(@as(i8, @bitCast(b[2 + j])))) * d;
        },
        .q2_k => {
            const scales = b;
            var q = b + 16;
            const d = f16At(b, 80);
            const dmin = f16At(b, 82);
            var is: usize = 0;
            var yi: usize = 0;
            for (0..2) |_| {
                var shift: u3 = 0;
                for (0..4) |_| {
                    inline for (0..2) |half| {
                        const sc = scales[is];
                        is += 1;
                        const dl = d * @as(f32, @floatFromInt(sc & 0xf));
                        const ml = dmin * @as(f32, @floatFromInt(sc >> 4));
                        for (0..16) |l| {
                            y[yi] = dl * @as(f32, @floatFromInt((q[l + 16 * half] >> shift) & 3)) - ml;
                            yi += 1;
                        }
                    }
                    shift +%= 2;
                }
                q += 32;
            }
        },
        .q3_k => {
            const hm = b;
            var q = b + 32;
            const d = f16At(b, 108);
            var aux: [4]u32 = undefined;
            @memcpy(std.mem.sliceAsBytes(aux[0..3]), b[96..108]);
            const tmp = aux[2];
            const k1: u32 = 0x03030303;
            const k2: u32 = 0x0f0f0f0f;
            aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
            aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
            aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
            aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
            const sc: [*]const i8 = @ptrCast(&aux);
            var is: usize = 0;
            var yi: usize = 0;
            var m: u8 = 1;
            for (0..2) |n| {
                var shift: u3 = 0;
                for (0..4) |_| {
                    inline for (0..2) |half| {
                        const dl = d * @as(f32, @floatFromInt(@as(i32, sc[is]) - 32));
                        is += 1;
                        for (0..16) |l| {
                            const qv: i32 = (q[l + 16 * half] >> shift) & 3;
                            const hv: i32 = if (hm[l + 16 * half] & m != 0) 0 else 4;
                            y[yi] = dl * @as(f32, @floatFromInt(qv - hv));
                            yi += 1;
                        }
                    }
                    shift +%= 2;
                    m <<= 1;
                }
                q += 32;
                _ = n;
            }
        },
        .q4_k, .q5_k => {
            const d = f16At(b, 0);
            const dmin = f16At(b, 2);
            const scales = b + 4;
            const five = dt == .q5_k;
            const qh = b + 16;
            var ql = if (five) b + 48 else b + 16;
            var is: usize = 0;
            var yi: usize = 0;
            var m_lo: u8 = 1;
            var m_hi: u8 = 2;
            for (0..4) |_| {
                const a = scaleMinK4(is, scales);
                const c = scaleMinK4(is + 1, scales);
                const d1 = d * @as(f32, @floatFromInt(a[0]));
                const m1 = dmin * @as(f32, @floatFromInt(a[1]));
                const d2 = d * @as(f32, @floatFromInt(c[0]));
                const m2 = dmin * @as(f32, @floatFromInt(c[1]));
                for (0..32) |l| {
                    const h: u8 = if (five and qh[l] & m_lo != 0) 16 else 0;
                    y[yi + l] = d1 * @as(f32, @floatFromInt((ql[l] & 0xf) + h)) - m1;
                }
                for (0..32) |l| {
                    const h: u8 = if (five and qh[l] & m_hi != 0) 16 else 0;
                    y[yi + 32 + l] = d2 * @as(f32, @floatFromInt((ql[l] >> 4) + h)) - m2;
                }
                yi += 64;
                ql += 32;
                is += 2;
                m_lo <<= 2;
                m_hi <<= 2;
            }
        },
        .q6_k => {
            var ql = b;
            var qh = b + 128;
            var sc: [*]const i8 = @ptrCast(b + 192);
            const d = f16At(b, 208);
            var yi: usize = 0;
            for (0..2) |_| {
                for (0..32) |l| {
                    const is = l / 16;
                    const q1: i32 = @as(i32, (ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const q2: i32 = @as(i32, (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[yi + l] = d * @as(f32, @floatFromInt(sc[is] * q1));
                    y[yi + l + 32] = d * @as(f32, @floatFromInt(sc[is + 2] * q2));
                    y[yi + l + 64] = d * @as(f32, @floatFromInt(sc[is + 4] * q3));
                    y[yi + l + 96] = d * @as(f32, @floatFromInt(sc[is + 6] * q4));
                }
                yi += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        },
        .iq2_xxs => {
            const d = f16At(b, 0);
            for (0..8) |ib| {
                const a0 = u32At(b, 2 + 8 * ib);
                const a1 = u32At(b, 2 + 8 * ib + 4);
                const db = d * (0.5 + @as(f32, @floatFromInt(a1 >> 28))) * 0.25;
                for (0..4) |l| {
                    const g = &t.iq2xxs_grid[(a0 >> @intCast(8 * l)) & 0xff];
                    const s = t.ksigns_iq2xs[(a1 >> @intCast(7 * l)) & 127];
                    for (0..8) |j| y[32 * ib + 8 * l + j] = db * @as(f32, @floatFromInt(g[j])) * sign(s, j);
                }
            }
        },
        .iq2_xs => {
            const d = f16At(b, 0);
            for (0..8) |ib| {
                const sc = b[66 + ib];
                const db = [2]f32{ d * (0.5 + @as(f32, @floatFromInt(sc & 0xf))) * 0.25, d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25 };
                for (0..4) |l| {
                    const q = u16At(b, 2 + 2 * (4 * ib + l));
                    const g = &t.iq2xs_grid[q & 511];
                    const s = t.ksigns_iq2xs[q >> 9];
                    for (0..8) |j| y[32 * ib + 8 * l + j] = db[l / 2] * @as(f32, @floatFromInt(g[j])) * sign(s, j);
                }
            }
        },
        .iq2_s => {
            const d = f16At(b, 0);
            const qs = b + 2;
            const signs = b + 34;
            const qh = b + 66;
            const scales = b + 74;
            for (0..8) |ib| {
                const sc = scales[ib];
                const db = [2]f32{ d * (0.5 + @as(f32, @floatFromInt(sc & 0xf))) * 0.25, d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25 };
                for (0..4) |l| {
                    const idx = @as(u16, qs[4 * ib + l]) | ((@as(u16, qh[ib]) << @intCast(8 - 2 * l)) & 0x300);
                    const g = &t.iq2s_grid[idx];
                    const s = signs[4 * ib + l];
                    for (0..8) |j| y[32 * ib + 8 * l + j] = db[l / 2] * @as(f32, @floatFromInt(g[j])) * sign(s, j);
                }
            }
        },
        .iq3_xxs => {
            const d = f16At(b, 0);
            const qs = b + 2;
            for (0..8) |ib| {
                const a = u32At(b, 66 + 4 * ib);
                const db = d * (0.5 + @as(f32, @floatFromInt(a >> 28))) * 0.5;
                for (0..4) |l| {
                    const s = t.ksigns_iq2xs[(a >> @intCast(7 * l)) & 127];
                    const g1 = &t.iq3xxs_grid[qs[8 * ib + 2 * l]];
                    const g2 = &t.iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                    for (0..4) |j| {
                        y[32 * ib + 8 * l + j] = db * @as(f32, @floatFromInt(g1[j])) * sign(s, j);
                        y[32 * ib + 8 * l + 4 + j] = db * @as(f32, @floatFromInt(g2[j])) * sign(s, j + 4);
                    }
                }
            }
        },
        .iq3_s => {
            const d = f16At(b, 0);
            const qs = b + 2;
            const qh = b + 66;
            const signs = b + 74;
            const scales = b + 106;
            for (0..8) |ib| {
                const sc = (scales[ib / 2] >> @intCast(4 * (ib % 2))) & 0xf;
                const db = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, sc)));
                for (0..8) |k| {
                    const gi = 8 * ib + k;
                    const idx = @as(u16, qs[gi]) | (@as(u16, (qh[gi / 8] >> @intCast(gi % 8)) & 1) << 8);
                    const g = &t.iq3s_grid[idx];
                    for (0..4) |j| {
                        const wi = 32 * ib + 4 * k + j;
                        y[wi] = db * @as(f32, @floatFromInt(g[j])) * sign(signs[wi / 8], wi % 8);
                    }
                }
            }
        },
        .iq1_s => {
            const d = f16At(b, 0);
            const qs = b + 2;
            for (0..8) |ib| {
                const qh = u16At(b, 34 + 2 * ib);
                const dl = d * @as(f32, @floatFromInt(2 * ((qh >> 12) & 7) + 1));
                const delta: f32 = if (qh & 0x8000 != 0) -0.125 else 0.125;
                for (0..4) |l| {
                    const idx = @as(u16, qs[4 * ib + l]) | (((qh >> @intCast(3 * l)) & 7) << 8);
                    const g = &t.iq1s_grid[idx];
                    for (0..8) |j| y[32 * ib + 8 * l + j] = dl * (@as(f32, @floatFromInt(g[j])) + delta);
                }
            }
        },
        .iq1_m => {
            const qs = b;
            const qh = b + 32;
            var sc: [4]u16 = undefined;
            for (0..4) |i| sc[i] = u16At(b, 48 + 2 * i);
            const dbits: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
            const d: f32 = @floatCast(@as(f16, @bitCast(dbits)));
            for (0..8) |ib| {
                for (0..2) |h| {
                    const si = 2 * ib + h;
                    const s3 = (sc[si / 4] >> @intCast(3 * (si % 4))) & 7;
                    const dl = d * @as(f32, @floatFromInt(2 * s3 + 1));
                    for (0..2) |g| {
                        const k = 4 * ib + 2 * h + g;
                        const nib = (qh[k / 2] >> @intCast(4 * (k % 2))) & 0xf;
                        const idx = @as(u16, qs[k]) | (@as(u16, nib & 7) << 8);
                        const delta: f32 = if (nib & 8 != 0) -0.125 else 0.125;
                        const gr = &t.iq1s_grid[idx];
                        for (0..8) |j| y[16 * si + 8 * g + j] = dl * (@as(f32, @floatFromInt(gr[j])) + delta);
                    }
                }
            }
        },
        .iq4_nl => {
            const d = f16At(b, 0);
            for (0..16) |j| {
                y[j] = d * @as(f32, @floatFromInt(t.kvalues_iq4nl[b[2 + j] & 0xf]));
                y[j + 16] = d * @as(f32, @floatFromInt(t.kvalues_iq4nl[b[2 + j] >> 4]));
            }
        },
        .iq4_xs => {
            const d = f16At(b, 0);
            const sh = u16At(b, 2);
            for (0..8) |ib| {
                const lo = (b[4 + ib / 2] >> @intCast(4 * (ib % 2))) & 0xf;
                const hi: u8 = @intCast((sh >> @intCast(2 * ib)) & 3);
                const dl = d * @as(f32, @floatFromInt(@as(i32, lo | (hi << 4)) - 32));
                const qs = b + 8 + 16 * ib;
                for (0..16) |j| {
                    y[32 * ib + j] = dl * @as(f32, @floatFromInt(t.kvalues_iq4nl[qs[j] & 0xf]));
                    y[32 * ib + 16 + j] = dl * @as(f32, @floatFromInt(t.kvalues_iq4nl[qs[j] >> 4]));
                }
            }
        },
        .mxfp4 => {
            const d = e8m0Half(b[0]);
            for (0..16) |j| {
                y[j] = d * @as(f32, @floatFromInt(t.kvalues_fp4[b[1 + j] & 0xf]));
                y[j + 16] = d * @as(f32, @floatFromInt(t.kvalues_fp4[b[1 + j] >> 4]));
            }
        },
        .nvfp4 => {
            for (0..4) |s| {
                const d = ue4m3Half(b[s]);
                const qs = b + 4 + 8 * s;
                for (0..8) |j| {
                    y[16 * s + j] = d * @as(f32, @floatFromInt(t.kvalues_fp4[qs[j] & 0xf]));
                    y[16 * s + 8 + j] = d * @as(f32, @floatFromInt(t.kvalues_fp4[qs[j] >> 4]));
                }
            }
        },
        .tq1_0 => {
            const qs = b;
            const qh = b + 48;
            const d = f16At(b, 52);
            const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
            var yi: usize = 0;
            for (0..5) |p| for (0..32) |i| {
                y[yi] = d * tern(qs[i] *% pow3[p]);
                yi += 1;
            };
            for (0..5) |p| for (0..16) |i| {
                y[yi] = d * tern(qs[32 + i] *% pow3[p]);
                yi += 1;
            };
            for (0..4) |p| for (0..4) |i| {
                y[yi] = d * tern(qh[i] *% pow3[p]);
                yi += 1;
            };
        },
        .tq2_0 => {
            const d = f16At(b, 64);
            for (0..2) |c| for (0..4) |s| for (0..32) |i| {
                const v: i32 = (b[32 * c + i] >> @intCast(2 * s)) & 3;
                y[128 * c + 32 * s + i] = d * @as(f32, @floatFromInt(v - 1));
            };
        },
        .f8 => y[0] = e4m3(b[0]),
        .u8 => y[0] = @floatFromInt(b[0]),
        .e8m0 => y[0] = e8m0(b[0]),
        else => unreachable,
    }
}

inline fn tern(q: u8) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast((@as(u16, q) * 3) >> 8)) - 1));
}

inline fn sign(s: u8, j: usize) f32 {
    return if ((s >> @intCast(j)) & 1 != 0) -1 else 1;
}

/// Decode `n` weights (a multiple of the block size) starting at `src`.
pub fn dequantRow(dt: DType, src: [*]const u8, y: []f32) void {
    const bs = dt.blockSize();
    const ts = dt.typeSize();
    switch (dt) {
        .f32 => @memcpy(std.mem.sliceAsBytes(y), src[0 .. 4 * y.len]),
        .f16 => for (y, 0..) |*v, i| {
            v.* = f16At(src, 2 * i);
        },
        .bf16 => for (y, 0..) |*v, i| {
            v.* = bf16ToF32(u16At(src, 2 * i));
        },
        else => {
            var i: usize = 0;
            var p = src;
            while (i < y.len) : (i += bs) {
                dequantBlock(dt, p, y[i .. i + bs]);
                p += ts;
            }
        },
    }
}

/// Dot product of one stored row of `x.len` weights with `x`.
pub fn dotRow(dt: DType, src: [*]const u8, x: []const f32) f32 {
    switch (dt) {
        .f32 => {
            const w: [*]align(1) const f32 = @ptrCast(src);
            return simd.dotUnaligned(w[0..x.len], x);
        },
        .f16 => return simd.dotF16(src, x),
        .bf16 => return simd.dotBf16(src, x),
        else => {},
    }
    const bs = dt.blockSize();
    const ts = dt.typeSize();
    var buf: [QK_K]f32 align(64) = undefined;
    var acc: f32 = 0;
    var i: usize = 0;
    var p = src;
    // Decode a block, then reduce it with the SIMD dot.
    while (i < x.len) : (i += bs) {
        dequantBlock(dt, p, buf[0..bs]);
        acc += simd.dot(buf[0..bs], x[i .. i + bs]);
        p += ts;
    }
    return acc;
}

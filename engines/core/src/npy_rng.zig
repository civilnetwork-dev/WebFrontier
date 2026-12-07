//! NumPy's `default_rng(seed).integers(0, high, size, dtype=int64)`: SeedSequence entropy
//! mixing, PCG64 (XSL-RR 128/64) and Lemire's bounded draw. Engram layers (DeepSeek V4.1,
//! Hy4-flash) draw their n-gram hash multipliers this way, so the hash must match bit for bit.
//! Reference: numpy/random/bit_generator.pyx (SeedSequence), src/pcg64/pcg64.h,
//! src/distributions/distributions.c (bounded_lemire_uint64).
const std = @import("std");

const Pcg64 = struct {
    state: u128,
    inc: u128,

    const mult: u128 = (2549297995355413924 << 64) + 4865540595714422341;

    fn init(seed: u64) Pcg64 {
        const w = seedSequence(seed);
        var r: Pcg64 = .{ .state = 0, .inc = ((@as(u128, w[2]) << 64 | w[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, w[0]) << 64 | w[1];
        r.step();
        return r;
    }

    fn step(self: *Pcg64) void {
        self.state = self.state *% mult +% self.inc;
    }

    fn next(self: *Pcg64) u64 {
        self.step();
        const x: u64 = @as(u64, @truncate(self.state >> 64)) ^ @as(u64, @truncate(self.state));
        return std.math.rotr(u64, x, @as(u6, @intCast(self.state >> 122)));
    }
};

/// SeedSequence(seed).generate_state(4, uint64), for a seed below 2^64.
fn seedSequence(seed: u64) [4]u64 {
    const xshift = 16;
    const entropy: [2]u32 = .{ @truncate(seed), @truncate(seed >> 32) };
    const n_entropy: usize = if (seed >> 32 != 0) 2 else 1;
    var hash_const: u32 = 0x43b0d7e5;
    const hashmix = struct {
        fn f(v: u32, h: *u32) u32 {
            var x = v ^ h.*;
            h.* *%= 0x931e8875;
            x *%= h.*;
            return x ^ (x >> xshift);
        }
    }.f;
    const mix = struct {
        fn f(x: u32, y: u32) u32 {
            const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
            return r ^ (r >> xshift);
        }
    }.f;
    var pool: [4]u32 = undefined;
    for (&pool, 0..) |*p, i| p.* = hashmix(if (i < n_entropy) entropy[i] else 0, &hash_const);
    for (0..4) |src| for (0..4) |dst| if (src != dst) {
        pool[dst] = mix(pool[dst], hashmix(pool[src], &hash_const));
    };
    var out: [8]u32 = undefined;
    var hb: u32 = 0x8b51f9dd;
    for (&out, 0..) |*o, i| {
        var v = pool[i % 4] ^ hb;
        hb *%= 0x58f38ded;
        v *%= hb;
        o.* = v ^ (v >> xshift);
    }
    var w: [4]u64 = undefined;
    for (&w, 0..) |*x, i| x.* = @as(u64, out[2 * i + 1]) << 32 | out[2 * i];
    return w;
}

/// `out.len` draws from [0, high) as `default_rng(seed).integers(0, high, dtype=int64)`.
pub fn integers(seed: u64, high: u64, out: []u64) !void {
    const rng = high - 1;
    // Ranges below 2^32 take NumPy's buffered 32-bit path, which engram bounds never reach.
    if (rng <= 0xFFFFFFFF) return error.Unsupported;
    var g: Pcg64 = .init(seed);
    const excl = rng +% 1;
    for (out) |*o| {
        var m = @as(u128, g.next()) * excl;
        if (@as(u64, @truncate(m)) < excl) {
            const threshold = (std.math.maxInt(u64) - rng) % excl;
            while (@as(u64, @truncate(m)) < threshold) m = @as(u128, g.next()) * excl;
        }
        o.* = @truncate(m >> 64);
    }
}

/// Engram hash multipliers: odd, below 2^63 / vocab so token * multiplier never overflows int64.
pub fn hashMultipliers(seed: u64, vocab: u64, out: []u64) !void {
    try integers(seed, @max(1, @as(u64, std.math.maxInt(i64)) / vocab / 2), out);
    for (out) |*v| v.* = 2 * v.* + 1;
}

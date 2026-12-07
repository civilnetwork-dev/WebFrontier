//! Vector kernels shared by the families: norms, rotary embeddings, decode attention,
//! activations, routing helpers. Formulas follow the families' transformers code.
const std = @import("std");
const simd = @import("simd.zig");
const pool = @import("pool.zig");
const Config = @import("model.zig").Config;

pub fn rmsnorm(out: []f32, x: []const f32, w: ?[]const f32, eps: f32) void {
    const ms = simd.sumSquares(x) / @as(f32, @floatFromInt(x.len));
    const r = 1.0 / @sqrt(ms + eps);
    if (w) |ww| {
        for (out, x, ww) |*o, v, g| o.* = v * r * g;
    } else for (out, x) |*o, v| {
        o.* = v * r;
    }
}

/// RMSNorm whose weight is stored as an offset from one (`(1 + w) * x̂`).
pub fn rmsnormPlusOne(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const ms = simd.sumSquares(x) / @as(f32, @floatFromInt(x.len));
    const r = 1.0 / @sqrt(ms + eps);
    for (out, x, w) |*o, v, g| o.* = v * r * (1 + g);
}

/// LayerNorm with optional affine weight and bias.
pub fn layernorm(out: []f32, x: []const f32, w: ?[]const f32, b: ?[]const f32, eps: f32) void {
    const n: f32 = @floatFromInt(x.len);
    var mean: f32 = 0;
    for (x) |v| mean += v;
    mean /= n;
    var vs: f32 = 0;
    for (x) |v| vs += (v - mean) * (v - mean);
    const r = 1.0 / @sqrt(vs / n + eps);
    for (out, x, 0..) |*o, v, i| o.* = (v - mean) * r * (if (w) |ww| ww[i] else 1) + (if (b) |bb| bb[i] else 0);
}

/// Normalize each `dim`-sized head of `x` in place.
pub fn rmsnormHeads(x: []f32, dim: usize, w: ?[]const f32, eps: f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += dim) rmsnorm(x[i .. i + dim], x[i .. i + dim], w, eps);
}

pub fn l2norm(x: []f32, eps: f32) void {
    const n = @sqrt(simd.sumSquares(x));
    const r = 1.0 / @max(n, eps);
    for (x) |*v| v.* *= r;
}

pub inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn softplus(x: f32) f32 {
    return if (x > 20) x else @log(1.0 + @exp(x));
}

pub inline fn geluTanh(x: f32) f32 {
    const c: f32 = 0.7978845608028654;
    return 0.5 * x * (1 + std.math.tanh(c * (x + 0.044715 * x * x * x)));
}

/// out = act(gate) * up
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    for (out, gate, up) |*o, g, u| o.* = silu(g) * u;
}

pub fn softmax(x: []f32) void {
    var m: f32 = -std.math.inf(f32);
    for (x) |v| m = @max(m, v);
    var s: f32 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - m);
        s += v.*;
    }
    const r = 1.0 / s;
    for (x) |*v| v.* *= r;
}

/// Indices of the k largest values (ties go to the lower index, as torch.topk on CPU).
pub fn topk(vals: []const f32, k: usize, idx: []u32) void {
    for (0..k) |j| {
        var best: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        var found = false;
        for (vals, 0..) |v, i| {
            var taken = false;
            for (idx[0..j]) |p| if (p == i) {
                taken = true;
                break;
            };
            if (taken) continue;
            if (!found or v > bv) {
                bv = v;
                best = i;
                found = true;
            }
        }
        idx[j] = @intCast(best);
    }
}

/// Indices of the k largest of many values in O(n log n), ties to the lower index.
/// `idx` must hold vals.len entries; returns the first min(k, n) of them.
pub fn topkMany(vals: []const f32, k: usize, idx: []u32) []u32 {
    for (idx[0..vals.len], 0..) |*v, i| v.* = @intCast(i);
    if (k >= vals.len) return idx[0..vals.len];
    std.sort.pdq(u32, idx[0..vals.len], vals, struct {
        fn gt(v: []const f32, a: u32, b: u32) bool {
            return v[a] > v[b] or (v[a] == v[b] and a < b);
        }
    }.gt);
    return idx[0..k];
}

// ---------------------------------------------------------------- linear attention

/// Gated delta rule for one token and head: the dk x dv state decays by `decay` (one value,
/// or one per key row), stores `v` at `k` with strength `beta`, then o = S^T q.
pub fn deltaStep(st: []f32, q: []const f32, k: []const f32, v: []const f32, decay: []const f32, beta: f32, o: []f32) void {
    const dk = k.len;
    const dv = v.len;
    if (decay.len == 1) simd.scale(st, decay[0]) else for (0..dk) |i| simd.scale(st[i * dv ..][0..dv], decay[i]);
    var delta: [1024]f32 = undefined;
    @memset(delta[0..dv], 0);
    for (0..dk) |i| simd.axpy(delta[0..dv], k[i], st[i * dv ..][0..dv]);
    for (0..dv) |j| delta[j] = (v[j] - delta[j]) * beta;
    for (0..dk) |i| simd.axpy(st[i * dv ..][0..dv], k[i], delta[0..dv]);
    @memset(o, 0);
    for (0..dk) |i| simd.axpy(o, q[i], st[i * dv ..][0..dv]);
}

/// Causal depthwise convolution of the newest input `x` over a `kn`-tap window (tap kn-1 is
/// the newest, as torch's Conv1d). `state` holds the previous kn-1 inputs, oldest first
/// ([kn-1][channels]), and is shifted.
pub fn causalConv(x: []const f32, state: []f32, w: []const f32, kn: usize, out: []f32) void {
    causalConvDilated(x, state, w, kn, 1, out);
}

/// `causalConv` with taps `dil` inputs apart: `state` holds the previous (kn-1)*dil inputs.
pub fn causalConvDilated(x: []const f32, state: []f32, w: []const f32, kn: usize, dil: usize, out: []f32) void {
    const n = x.len;
    for (0..n) |ch| {
        const wc = w[ch * kn ..][0..kn];
        var acc = wc[kn - 1] * x[ch];
        for (0..kn - 1) |j| acc += wc[j] * state[j * dil * n + ch];
        out[ch] = acc;
    }
    pushConvState(state, x, (kn - 1) * dil + 1);
}

pub fn pushConvState(state: []f32, x: []const f32, kn: usize) void {
    const n = x.len;
    if (kn > 1) {
        std.mem.copyForwards(f32, state[0 .. (kn - 2) * n], state[n .. (kn - 1) * n]);
        @memcpy(state[(kn - 2) * n ..][0..n], x);
    }
}

/// `causalConv` then SiLU.
pub fn causalConvSilu(x: []const f32, state: []f32, w: []const f32, kn: usize, out: []f32) void {
    causalConv(x, state, w, kn, out);
    for (out[0..x.len]) |*v| v.* = silu(v.*);
}

// ---------------------------------------------------------------- rotary embeddings

pub const Rope = struct {
    /// Rotated dimensions per head (head_dim times partial_rotary_factor).
    dim: usize,
    inv_freq: []f32,
    /// Multiplies cos and sin (YaRN's attention factor), 1 otherwise.
    mscale: f32 = 1,
    /// Pairs (i, i + dim/2) as transformers' rotate_half, or adjacent pairs (2i, 2i+1).
    interleaved: bool = false,
    /// Rotate the last `dim` values of each head instead of the first.
    tail: bool = false,

    /// From a `rope_parameters` (or legacy rope_theta/rope_scaling) config.
    pub fn init(gpa: std.mem.Allocator, cfg: Config, head_dim: usize, overrides: struct { theta: ?f64 = null, params: ?Config = null, partial: ?f64 = null }) !Rope {
        const params = overrides.params orelse cfg.obj("rope_parameters") orelse cfg.obj("rope_scaling");
        const theta = overrides.theta orelse (if (params) |p| p.float("rope_theta", cfg.float("rope_theta", 10000)) else cfg.float("rope_theta", 10000));
        const partial = overrides.partial orelse (if (params) |p| p.float("partial_rotary_factor", cfg.float("partial_rotary_factor", 1)) else cfg.float("partial_rotary_factor", 1));
        const dim: usize = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * partial);
        const half = dim / 2;
        const inv = try gpa.alloc(f32, half);
        for (inv, 0..) |*f, i| f.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dim))));
        var r: Rope = .{ .dim = dim, .inv_freq = inv };
        const kind = if (params) |p| (p.str("rope_type") orelse p.str("type") orelse "default") else "default";
        if (std.mem.eql(u8, kind, "linear")) {
            const f: f32 = @floatCast(params.?.float("factor", 1));
            for (inv) |*v| v.* /= f;
        } else if (std.mem.eql(u8, kind, "yarn")) {
            r.applyYarn(params.?, cfg, theta);
        }
        return r;
    }

    fn yarnMscale(scale: f64, m: f64) f64 {
        return if (scale <= 1) 1 else 0.1 * m * @log(scale) + 1;
    }

    fn applyYarn(self: *Rope, p: Config, cfg: Config, theta: f64) void {
        const factor = p.float("factor", 1);
        const dimf: f64 = @floatFromInt(self.dim);
        const orig = p.float("original_max_position_embeddings", cfg.float("max_position_embeddings", 4096) / factor);
        const beta_fast = p.float("beta_fast", 32);
        const beta_slow = p.float("beta_slow", 1);
        const corr = struct {
            fn f(rot: f64, d: f64, base: f64, maxp: f64) f64 {
                return (d * @log(maxp / (rot * 2 * std.math.pi))) / (2 * @log(base));
            }
        }.f;
        var low = corr(beta_fast, dimf, theta, orig);
        var high = corr(beta_slow, dimf, theta, orig);
        if (p.flag("truncate", true)) {
            low = @floor(low);
            high = @ceil(high);
        }
        low = @max(low, 0);
        high = @min(high, dimf - 1);
        if (low == high) high += 0.001;
        for (self.inv_freq, 0..) |*f, i| {
            const extra = f.*;
            const interp = extra / @as(f32, @floatCast(factor));
            const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) / (high - low), 0, 1);
            const ef: f32 = @floatCast(1 - ramp);
            f.* = interp * (1 - ef) + extra * ef;
        }
        const m = p.float("mscale", 0);
        const mad = p.float("mscale_all_dim", 0);
        const af = if (p.get("attention_factor")) |_| p.float("attention_factor", 1) else if (m != 0 and mad != 0) yarnMscale(factor, m) / yarnMscale(factor, mad) else yarnMscale(factor, 1);
        self.mscale = @floatCast(af);
    }

    /// Rotate the first `dim` values of each `head_dim`-sized head of `x` for position `pos`.
    pub fn apply(self: Rope, x: []f32, head_dim: usize, pos: usize) void {
        self.rotate(x, head_dim, pos, 1);
    }

    /// Rotate by -angle (undo `apply`).
    pub fn unapply(self: Rope, x: []f32, head_dim: usize, pos: usize) void {
        self.rotate(x, head_dim, pos, -1);
    }

    fn rotate(self: Rope, x: []f32, head_dim: usize, pos: usize, dir: f32) void {
        const half = self.dim / 2;
        var cs: [512]f32 = undefined;
        var sn: [512]f32 = undefined;
        const p: f32 = @floatFromInt(pos);
        for (0..half) |i| {
            const a = p * self.inv_freq[i];
            cs[i] = @cos(a) * self.mscale;
            sn[i] = @sin(a) * self.mscale * dir;
        }
        const off = if (self.tail) head_dim - self.dim else 0;
        var h: usize = 0;
        while (h < x.len) : (h += head_dim) {
            const v = x[h + off .. h + off + self.dim];
            if (self.interleaved) {
                for (0..half) |i| {
                    const a = v[2 * i];
                    const b = v[2 * i + 1];
                    v[2 * i] = a * cs[i] - b * sn[i];
                    v[2 * i + 1] = b * cs[i] + a * sn[i];
                }
            } else {
                for (0..half) |i| {
                    const a = v[i];
                    const b = v[i + half];
                    v[i] = a * cs[i] - b * sn[i];
                    v[i + half] = b * cs[i] + a * sn[i];
                }
            }
        }
    }
};

// ---------------------------------------------------------------- attention

/// A layer's key/value cache: `cap` positions of `n_kv * dim` values each, used as a ring
/// when the layer only looks back a window.
pub const KvCache = struct {
    k: []f32,
    v: []f32,
    cap: usize,
    k_stride: usize,
    v_stride: usize,

    pub fn init(gpa: std.mem.Allocator, cap: usize, k_stride: usize, v_stride: usize) !KvCache {
        return .{ .k = try gpa.alloc(f32, cap * k_stride), .v = try gpa.alloc(f32, cap * v_stride), .cap = cap, .k_stride = k_stride, .v_stride = v_stride };
    }

    pub fn store(self: KvCache, pos: usize, k: []const f32, v: []const f32) void {
        const s = pos % self.cap;
        @memcpy(self.k[s * self.k_stride ..][0..k.len], k);
        @memcpy(self.v[s * self.v_stride ..][0..v.len], v);
    }

    pub fn kAt(self: KvCache, pos: usize) []f32 {
        return self.k[(pos % self.cap) * self.k_stride ..][0..self.k_stride];
    }

    pub fn vAt(self: KvCache, pos: usize) []f32 {
        return self.v[(pos % self.cap) * self.v_stride ..][0..self.v_stride];
    }
};

pub const Attn = struct {
    n_head: usize,
    n_kv: usize,
    hd_k: usize,
    hd_v: usize,
    scale: f32,
    /// Positions before this are masked (sliding window).
    first: usize = 0,
    softcap: f32 = 0,
    /// Per-head learned sink logits joining the softmax.
    sinks: ?[]const f32 = null,
    /// Block-sparse selection: [n_kv][kv.cap] flags, the positions each KV head may attend.
    allow: ?[]const bool = null,
};

const AttnCtx = struct { a: Attn, q: []const f32, kv: KvCache, pos: usize, out: []f32, scores: []f32 };

fn attnHeads(c: AttnCtx, hs: usize, he: usize) void {
    const a = c.a;
    const group = a.n_head / a.n_kv;
    const n = c.pos + 1 - a.first;
    for (hs..he) |h| {
        const kvh = h / group;
        const q = c.q[h * a.hd_k ..][0..a.hd_k];
        const sc = c.scores[h * c.kv.cap ..][0..n];
        var m: f32 = -std.math.inf(f32);
        for (sc, 0..) |*s, i| {
            if (a.allow) |al| if (!al[kvh * c.kv.cap + a.first + i]) {
                s.* = -std.math.inf(f32);
                continue;
            };
            const k = c.kv.kAt(a.first + i)[kvh * a.hd_k ..][0..a.hd_k];
            var v = simd.dot(q, k) * a.scale;
            if (a.softcap > 0) v = a.softcap * std.math.tanh(v / a.softcap);
            s.* = v;
            m = @max(m, v);
        }
        if (a.sinks) |sk| m = @max(m, sk[h]);
        var sum: f32 = 0;
        for (sc) |*s| {
            s.* = @exp(s.* - m);
            sum += s.*;
        }
        if (a.sinks) |sk| sum += @exp(sk[h] - m);
        const o = c.out[h * a.hd_v ..][0..a.hd_v];
        @memset(o, 0);
        for (sc, 0..) |s, i| simd.axpy(o, s / sum, c.kv.vAt(a.first + i)[kvh * a.hd_v ..][0..a.hd_v]);
    }
}

/// Decode attention of one query position over the cache, all heads in parallel.
/// `scores` needs n_head * kv.cap floats.
pub fn attend(a: Attn, q: []const f32, kv: KvCache, pos: usize, out: []f32, scores: []f32) void {
    pool.parallelFor(a.n_head, 1, AttnCtx{ .a = a, .q = q, .kv = kv, .pos = pos, .out = out, .scores = scores }, attnHeads);
}

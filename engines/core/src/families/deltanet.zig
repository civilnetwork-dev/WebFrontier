//! Gated DeltaNet linear attention (Qwen3.5 / Qwen3.8 / Qwen4): a causal depthwise
//! convolution + SiLU over [q | k | v], L2-normed q and k, a decaying delta-rule state per
//! value head, then RMSNorm(o) * w * act(z) and the output projection.
//! Reference: transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py (Qwen3_5MoeGatedDeltaNet)
const std = @import("std");
const c = @import("common.zig");
const model = @import("../model.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const pool = @import("../pool.zig");

pub const Dims = struct {
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    kernel: usize,
    eps: f32,
    /// Output gate activation: SiLU, or sigmoid (Qwen4's `output_gate_type`).
    sigmoid_gate: bool,
    /// llama.cpp GGUF: `ssm_a` stores `-exp(A_log)` directly and value heads are tiled (`h % nk`).
    gguf: bool = false,

    pub fn init(cfg: model.Config) Dims {
        const gate = cfg.str("output_gate_type") orelse cfg.str("hidden_act") orelse "silu";
        return .{
            .nk = cfg.usize_("linear_num_key_heads", 16),
            .nv = cfg.usize_("linear_num_value_heads", 32),
            .dk = cfg.usize_("linear_key_head_dim", 128),
            .dv = cfg.usize_("linear_value_head_dim", 128),
            .kernel = cfg.usize_("linear_conv_kernel_dim", 4),
            .eps = @floatCast(cfg.float("rms_norm_eps", 1e-6)),
            .sigmoid_gate = std.mem.eql(u8, gate, "sigmoid"),
        };
    }

    fn convDim(d: Dims) usize {
        return 2 * d.nk * d.dk + d.nv * d.dv;
    }
};

/// Working memory shared by a model's DeltaNet layers.
pub const Scratch = struct {
    mixed: []f32,
    z: []f32,
    att: []f32,

    pub fn init(gpa: std.mem.Allocator, d: Dims) !Scratch {
        return .{ .mixed = try gpa.alloc(f32, 2 * d.convDim()), .z = try gpa.alloc(f32, d.nv * d.dv), .att = try gpa.alloc(f32, d.nv * d.dv) };
    }
};

pub const DeltaNet = struct {
    qkv: c.Mat,
    z: c.Mat,
    a: c.Mat,
    b: c.Mat,
    out: c.Mat,
    conv: []f32,
    a_log: []f32,
    dt_bias: []f32,
    norm: []f32,
    /// Last kernel-1 inputs of the convolution, [kernel-1][conv_dim].
    conv_state: []f32,
    /// Recurrent state per value head, [nv][dk][dv].
    state: []f32,

    /// The `model.layers.{layer}.linear_attn` weights.
    pub fn init(m: *c.Model, layer: usize, d: Dims) !DeltaNet {
        var b: [128]u8 = undefined;
        return .{
            .qkv = try m.mat(c.name(&b, "model.layers.{d}.linear_attn.in_proj_qkv.weight", layer)),
            .z = try m.mat(c.name(&b, "model.layers.{d}.linear_attn.in_proj_z.weight", layer)),
            .a = try m.mat(c.name(&b, "model.layers.{d}.linear_attn.in_proj_a.weight", layer)),
            .b = try m.mat(c.name(&b, "model.layers.{d}.linear_attn.in_proj_b.weight", layer)),
            .out = try m.mat(c.name(&b, "model.layers.{d}.linear_attn.out_proj.weight", layer)),
            .conv = try m.vec(c.name(&b, "model.layers.{d}.linear_attn.conv1d.weight", layer)),
            .a_log = try m.vec(c.name(&b, "model.layers.{d}.linear_attn.A_log", layer)),
            .dt_bias = try m.vec(c.name(&b, "model.layers.{d}.linear_attn.dt_bias", layer)),
            .norm = try m.vec(c.name(&b, "model.layers.{d}.linear_attn.norm.weight", layer)),
            .conv_state = try m.gpa.alloc(f32, (d.kernel - 1) * d.convDim()),
            .state = try m.gpa.alloc(f32, d.nv * d.dk * d.dv),
        };
    }

    pub fn reset(self: *DeltaNet) void {
        @memset(self.conv_state, 0);
        @memset(self.state, 0);
    }

    const Ctx = struct { self: *DeltaNet, d: Dims, s: Scratch, q: []f32, k: []f32, v: []f32, beta: []f32, decay: []f32 };

    fn heads(cx: Ctx, hs: usize, he: usize) void {
        const d = cx.d;
        const rep = d.nv / d.nk;
        for (hs..he) |h| {
            const kh = if (d.gguf) h % d.nk else h / rep;
            const o = cx.s.att[h * d.dv ..][0..d.dv];
            kernels.deltaStep(cx.self.state[h * d.dk * d.dv ..][0 .. d.dk * d.dv], cx.q[kh * d.dk ..][0..d.dk], cx.k[kh * d.dk ..][0..d.dk], cx.v[h * d.dv ..][0..d.dv], cx.decay[h..][0..1], cx.beta[h], o);
            // Gated RMSNorm: norm(o) * w * act(z)
            kernels.rmsnorm(o, o, cx.self.norm, d.eps);
            for (o, cx.s.z[h * d.dv ..][0..d.dv]) |*a, z| a.* *= if (d.sigmoid_gate) kernels.sigmoid(z) else kernels.silu(z);
        }
    }

    /// One token: `out` = DeltaNet(x).
    pub fn forward(self: *DeltaNet, d: Dims, s: Scratch, x: []const f32, out: []f32) void {
        const key_dim = d.nk * d.dk;
        const conv_dim = d.convDim();
        const mixed = s.mixed[0..conv_dim];
        const conv_out = s.mixed[conv_dim .. 2 * conv_dim];
        var ab: [2 * 256]f32 = undefined;
        const a = ab[0..d.nv];
        const bb = ab[d.nv .. 2 * d.nv];
        model.project(&.{ .{ .w = self.qkv, .x = x, .y = mixed }, .{ .w = self.z, .x = x, .y = s.z }, .{ .w = self.a, .x = x, .y = a }, .{ .w = self.b, .x = x, .y = bb } });
        kernels.causalConvSilu(mixed, self.conv_state, self.conv, d.kernel, conv_out);
        const q = conv_out[0..key_dim];
        const k = conv_out[key_dim .. 2 * key_dim];
        const v = conv_out[2 * key_dim .. conv_dim];
        const qs = 1.0 / @sqrt(@as(f32, @floatFromInt(d.dk)));
        for (0..d.nk) |h| {
            l2normEps(q[h * d.dk ..][0..d.dk]);
            l2normEps(k[h * d.dk ..][0..d.dk]);
            for (q[h * d.dk ..][0..d.dk]) |*e| e.* *= qs;
        }
        var decay: [256]f32 = undefined;
        for (0..d.nv) |h| {
            const a_rate = if (d.gguf) self.a_log[h] else -@exp(self.a_log[h]);
            decay[h] = @exp(a_rate * kernels.softplus(a[h] + self.dt_bias[h]));
            bb[h] = kernels.sigmoid(bb[h]);
        }
        pool.parallelFor(d.nv, 1, Ctx{ .self = self, .d = d, .s = s, .q = q, .k = k, .v = v, .beta = bb, .decay = decay[0..d.nv] }, heads);
        model.matvec(self.out, s.att, out);
    }

    fn l2normEps(x: []f32) void {
        const r = 1.0 / @sqrt(simd.sumSquares(x) + 1e-6);
        for (x) |*v| v.* *= r;
    }
};

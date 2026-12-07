//! Pieces most families share: embedding rows, the output head, routed-expert FFNs.
const std = @import("std");
const model = @import("../model.zig");
const host = @import("../host.zig");
const kernels = @import("../kernels.zig");
const simd = @import("../simd.zig");
const index = @import("../index.zig");
const gpu = @import("../gpu.zig");

pub const Model = model.Model;
pub const Mat = model.Mat;

/// `fmt` with every `{L}` replaced by the layer number.
pub fn name(buf: []u8, comptime fmt: []const u8, layer: usize) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{layer}) catch unreachable;
}

pub const Embedding = struct {
    info: index.TensorInfo,
    scale: f32 = 1,

    pub fn init(m: *Model, tensor: []const u8) !Embedding {
        return .{ .info = m.info(tensor) orelse {
            host.log(.err, "missing tensor {s}", .{tensor});
            return error.MissingTensor;
        } };
    }

    pub fn lookup(self: Embedding, m: *Model, token: u32, out: []f32) !void {
        try m.tableRow(self.info, token, out);
        if (self.scale != 1) simd.scale(out, self.scale);
    }
};

/// Final norm and unembedding.
pub const Head = struct {
    norm: []f32,
    out: Mat,
    eps: f32,

    pub fn init(m: *Model, norm: []const u8, out: []const u8, tied: []const u8, eps: f32) !Head {
        const w = if (m.has(out) and !m.cfg.flag("tie_word_embeddings", false)) try m.mat(out) else try m.mat(tied);
        return .{ .norm = try m.vec(norm), .out = w, .eps = eps };
    }

    pub fn logits(self: Head, x: []f32, tmp: []f32, out: []f32) void {
        kernels.rmsnorm(tmp, x, self.norm, self.eps);
        model.matvec(self.out, tmp, out);
    }
};

pub const Act = union(enum) {
    silu,
    /// DeepSeek V4: silu(min(g, limit)) * clamp(u, -limit, limit)
    clamped_silu: f32,
    /// Inkling 2: softcap(g) * sigmoid(g) * softcap(u), softcap(x) = cap * tanh(x / cap)
    softcapped_swiglu: struct { gate: f32, up: f32 },
    gelu_tanh,
    /// MiniMax M3 (GPT-OSS's, gate and up not interleaved): g = min(g, limit),
    /// u = clamp(u, -limit, limit), g * sigmoid(alpha * g) * (u + 1)
    swiglu_oai: struct { alpha: f32, limit: f32 },
};

/// Scratch for expert FFNs, sized to the widest expert.
pub const MoeScratch = struct {
    g: []f32,
    u: []f32,
    d: []f32,

    pub fn init(gpa: std.mem.Allocator, ff: usize, hidden: usize) !MoeScratch {
        return .{ .g = try gpa.alloc(f32, ff), .u = try gpa.alloc(f32, ff), .d = try gpa.alloc(f32, hidden) };
    }
};

pub fn applyAct(act: Act, g: []f32, u: []const f32) void {
    switch (act) {
        .silu => for (g, u) |*a, b| {
            a.* = kernels.silu(a.*) * b;
        },
        .clamped_silu => |lim| for (g, u) |*a, b| {
            a.* = kernels.silu(@min(a.*, lim)) * std.math.clamp(b, -lim, lim);
        },
        .softcapped_swiglu => |cap| for (g, u) |*a, b| {
            a.* = cap.gate * std.math.tanh(a.* / cap.gate) * kernels.sigmoid(a.*) * cap.up * std.math.tanh(b / cap.up);
        },
        .gelu_tanh => for (g, u) |*a, b| {
            a.* = kernels.geluTanh(a.*) * b;
        },
        .swiglu_oai => |p| for (g, u) |*a, b| {
            const x = @min(a.*, p.limit);
            a.* = x * kernels.sigmoid(p.alpha * x) * (std.math.clamp(b, -p.limit, p.limit) + 1);
        },
    }
}

/// The same activation for the GPU (packages/sdk/src/gpu.ts `actShader`).
fn gpuAct(act: Act) gpu.Act {
    return switch (act) {
        .silu => .{ .kind = 0 },
        .clamped_silu => |lim| .{ .kind = 1, .a = lim },
        .softcapped_swiglu => |cap| .{ .kind = 2, .a = cap.gate, .b = cap.up },
        .gelu_tanh => .{ .kind = 3 },
        .swiglu_oai => |p| .{ .kind = 4, .a = p.alpha, .b = p.limit },
    };
}

fn onGpu(m: Mat) bool {
    return m.gpu != 0;
}

/// out = sum_k w[k] * expert_{ids[k]}(x) for the routed experts of `layer`.
pub fn routedExperts(m: *Model, layer: usize, x: []const f32, ids: []const u32, w: []const f32, out: []f32, act: Act, s: MoeScratch) !void {
    try routedExpertsWithShared(m, layer, x, ids, w, out, act, null, .silu, &.{}, s);
}

/// Routed experts plus an optional shared expert. Those wholly in VRAM run as one GPU chain
/// (one round trip); the rest share two batched `model.project` calls on the CPU path, run
/// while the GPU works when none of their matrices is in VRAM.
pub fn routedExpertsWithShared(
    m: *Model,
    layer: usize,
    x: []const f32,
    ids: []const u32,
    w: []const f32,
    out: []f32,
    act: Act,
    shared: ?Mlp,
    shared_act: Act,
    shared_out: []f32,
    s: MoeScratch,
) !void {
    var views: [64]model.ExpertView = undefined;
    try m.experts.fetch(&m.stats, layer, ids, x, views[0..ids.len]);
    const outs = m.experts.outputs;
    var ch: gpu.Chain = .{};
    var on_gpu: [64]bool = undefined;
    var cpu_uses_gpu = false;
    for (views[0..ids.len], 0..) |v, i| {
        on_gpu[i] = gpu.resident(&.{ v.gate, v.up, v.down });
        if (on_gpu[i])
            ch.ffn(v.gate, v.up, v.down, x, outs[i * out.len ..][0..out.len], gpuAct(act))
        else
            cpu_uses_gpu = cpu_uses_gpu or onGpu(v.gate) or onGpu(v.up) or onGpu(v.down);
    }
    const sh_gpu = if (shared) |sh| gpu.resident(&.{ sh.gate, sh.up, sh.down }) else false;
    if (shared) |sh| {
        if (sh_gpu) ch.ffn(sh.gate, sh.up, sh.down, x, shared_out, gpuAct(shared_act)) else cpu_uses_gpu = cpu_uses_gpu or onGpu(sh.gate) or onGpu(sh.up) or onGpu(sh.down);
    }
    // The CPU path's own GPU calls would have to wait for the chain anyway.
    const overlap = gpu.enabled and ch.n > 0 and !cpu_uses_gpu;
    if (overlap) ch.submit() else ch.run();

    var jobs: [130]model.Projection = undefined;
    var idx: [64]usize = undefined;
    var nc: usize = 0;
    for (views[0..ids.len], 0..) |v, i| if (!on_gpu[i]) {
        const ff = v.gate.rows;
        const pair = m.experts.activations[2 * i * ff ..][0 .. 2 * ff];
        jobs[2 * nc] = .{ .w = v.gate, .x = x, .y = pair[0..ff] };
        jobs[2 * nc + 1] = .{ .w = v.up, .x = x, .y = pair[ff..] };
        idx[nc] = i;
        nc += 1;
    };
    var n1 = 2 * nc;
    const sh_cpu = shared != null and !sh_gpu;
    if (sh_cpu) {
        const sh = shared.?;
        const sff = sh.gate.rows;
        jobs[n1] = .{ .w = sh.gate, .x = x, .y = s.g[0..sff] };
        jobs[n1 + 1] = .{ .w = sh.up, .x = x, .y = s.u[0..sff] };
        n1 += 2;
    }
    if (n1 > 0) model.project(jobs[0..n1]);
    for (idx[0..nc], 0..) |i, k| {
        const g = jobs[2 * k].y;
        applyAct(act, g, jobs[2 * k + 1].y);
        jobs[k] = .{ .w = views[i].down, .x = g, .y = outs[i * out.len ..][0..out.len] };
    }
    var n2 = nc;
    if (sh_cpu) {
        const sh = shared.?;
        const sff = sh.gate.rows;
        applyAct(shared_act, s.g[0..sff], s.u[0..sff]);
        jobs[n2] = .{ .w = sh.down, .x = s.g[0..sff], .y = shared_out };
        n2 += 1;
    }
    if (n2 > 0) model.project(jobs[0..n2]);
    if (gpu.enabled and overlap) gpu.wait();
    @memset(out, 0);
    for (w, 0..) |wk, i| simd.axpy(out, wk, outs[i * out.len ..][0..out.len]);
}

/// A dense gated FFN (shared experts, dense layers).
pub const ProjNames = struct { gate: []const u8 = "gate_proj", up: []const u8 = "up_proj", down: []const u8 = "down_proj" };
/// DeepSeek's checkpoint names: w1 gate, w3 up, w2 down.
pub const w123: ProjNames = .{ .gate = "w1", .up = "w3", .down = "w2" };

pub const Mlp = struct {
    gate: Mat,
    up: Mat,
    down: Mat,

    pub fn init(m: *Model, prefix: []const u8) !Mlp {
        return initNamed(m, prefix, .{});
    }

    pub fn initNamed(m: *Model, prefix: []const u8, n: ProjNames) !Mlp {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        var b3: [256]u8 = undefined;
        return .{
            .gate = try m.mat(try std.fmt.bufPrint(&b1, "{s}.{s}.weight", .{ prefix, n.gate })),
            .up = try m.mat(try std.fmt.bufPrint(&b2, "{s}.{s}.weight", .{ prefix, n.up })),
            .down = try m.mat(try std.fmt.bufPrint(&b3, "{s}.{s}.weight", .{ prefix, n.down })),
        };
    }

    pub fn forward(self: Mlp, x: []const f32, out: []f32, act: Act, s: MoeScratch) void {
        if (gpu.resident(&.{ self.gate, self.up, self.down })) {
            var ch: gpu.Chain = .{};
            ch.ffn(self.gate, self.up, self.down, x, out, gpuAct(act));
            return ch.run();
        }
        const ff = self.gate.rows;
        model.project(&.{ .{ .w = self.gate, .x = x, .y = s.g[0..ff] }, .{ .w = self.up, .x = x, .y = s.u[0..ff] } });
        applyAct(act, s.g[0..ff], s.u[0..ff]);
        model.matvec(self.down, s.g[0..ff], out);
    }
};

/// A layer's experts from fused 3D tensors: `gate_up` [E, 2ff, hidden] (gate rows then up
/// rows, or alternating when `interleaved`) and `down` [E, hidden, ff].
pub fn fusedExpertLayer(m: *Model, n: usize, gate_up: []const u8, down: []const u8, interleaved: bool) !model.ExpertLayer {
    return .{
        .n = n,
        .gate_up = (try model.expertProj(m, n, &.{}, gate_up)) orelse {
            host.log(.err, "missing tensor {s}", .{gate_up});
            return error.MissingTensor;
        },
        .interleaved = interleaved,
        .down = (try model.expertProj(m, n, &.{}, down)) orelse {
            host.log(.err, "missing tensor {s}", .{down});
            return error.MissingTensor;
        },
    };
}

/// Sigmoid scores; the correction bias only steers the choice, groups first (top-2 sums);
/// weights are the chosen scores, optionally normalized, times the scaling factor.
pub const Router = struct {
    n_group: usize = 1,
    topk_group: usize = 1,
    top_k: usize,
    norm_topk: bool = true,
    scaling: f32 = 1,

    pub fn init(cfg: model.Config) Router {
        return .{
            .n_group = cfg.usize_("n_group", 1),
            .topk_group = cfg.usize_("topk_group", 1),
            .top_k = cfg.usize_("num_experts_per_tok", 8),
            .norm_topk = cfg.flag("norm_topk_prob", true),
            .scaling = @floatCast(cfg.float("routed_scaling_factor", 1)),
        };
    }

    /// `logits` become sigmoid scores; writes top_k expert ids and weights.
    pub fn route(self: Router, logits: []f32, bias: ?[]const f32, ids: []u32, w: []f32) void {
        const ne = logits.len;
        var choice: [1024]f32 = undefined;
        for (logits, 0..) |*v, e| {
            v.* = kernels.sigmoid(v.*);
            choice[e] = v.* + (if (bias) |bb| bb[e] else 0);
        }
        if (self.n_group > 1) {
            const gs = ne / self.n_group;
            var gscore: [64]f32 = undefined;
            for (0..self.n_group) |g| {
                var top2: [2]u32 = undefined;
                kernels.topk(choice[g * gs ..][0..gs], 2, &top2);
                gscore[g] = choice[g * gs + top2[0]] + choice[g * gs + top2[1]];
            }
            var keep: [64]u32 = undefined;
            kernels.topk(gscore[0..self.n_group], self.topk_group, keep[0..self.topk_group]);
            for (0..self.n_group) |g| {
                if (std.mem.indexOfScalar(u32, keep[0..self.topk_group], @intCast(g)) == null)
                    @memset(choice[g * gs ..][0..gs], -std.math.inf(f32));
            }
        }
        const k = self.top_k;
        kernels.topk(choice[0..ne], k, ids[0..k]);
        var sum: f32 = 0;
        for (0..k) |j| {
            w[j] = logits[ids[j]];
            sum += w[j];
        }
        const norm: f32 = if (self.norm_topk) sum + 1e-20 else 1;
        for (w[0..k]) |*v| v.* = v.* / norm * self.scaling;
    }
};

/// Register a layer's routed experts from per-expert tensors or merged GGUF tensors.
pub fn expertLayer(m: *Model, layer: usize, n: usize, comptime prefix: []const u8) !model.ExpertLayer {
    return expertLayerNamed(m, layer, n, prefix, .{});
}

pub fn expertLayerNamed(m: *Model, layer: usize, n: usize, comptime prefix: []const u8, pn: ProjNames) !model.ExpertLayer {
    const gpa = m.gpa;
    var names: [3][][]const u8 = undefined;
    const projs = [_][]const u8{ pn.gate, pn.up, pn.down };
    for (projs, 0..) |p, j| {
        names[j] = try gpa.alloc([]const u8, n);
        for (0..n) |e| names[j][e] = try std.fmt.allocPrint(gpa, prefix ++ ".experts.{d}.{s}.weight", .{ layer, e, p });
    }
    var mb: [3][64]u8 = undefined;
    const merged = [_][]const u8{
        try std.fmt.bufPrint(&mb[0], "blk.{d}.ffn_gate_exps.weight", .{layer}),
        try std.fmt.bufPrint(&mb[1], "blk.{d}.ffn_up_exps.weight", .{layer}),
        try std.fmt.bufPrint(&mb[2], "blk.{d}.ffn_down_exps.weight", .{layer}),
    };
    return .{
        .n = n,
        .gate = try model.expertProj(m, n, names[0], merged[0]),
        .up = try model.expertProj(m, n, names[1], merged[1]),
        .down = (try model.expertProj(m, n, names[2], merged[2])) orelse {
            host.log(.err, "missing tensor {s} (or {s})", .{ names[2][0], merged[2] });
            return error.MissingTensor;
        },
    };
}

/// One sublayer's hyper-connection weights: `fn` maps the normalized flat streams to
/// pre (n), post (n) and comb (n x n) logits; `scale` holds their three scales.
pub const Hc = struct {
    fn_: Mat,
    base: []f32,
    scale: []f32,

    /// `{prefix}{fn,base,scale}` (DeepSeek V4: `hc_attn_`; GLM-5.3: `attn_hc.`).
    pub fn init(m: *Model, prefix: []const u8) !Hc {
        var b: [192]u8 = undefined;
        return .{
            .fn_ = try m.mat(try std.fmt.bufPrint(&b, "{s}fn", .{prefix})),
            .base = try m.vec(try std.fmt.bufPrint(&b, "{s}base", .{prefix})),
            .scale = try m.vec(try std.fmt.bufPrint(&b, "{s}scale", .{prefix})),
        };
    }
};

/// Manifold-constrained hyper-connections: `n` residual streams, mixed around each sublayer
/// by a Sinkhorn-normalized comb matrix (DeepSeek V4, GLM-5.3), or without the comb, each
/// stream keeping its own residual (Hy4).
pub const Hyper = struct {
    n: usize,
    hidden: usize,
    sinkhorn: usize,
    eps: f32,
    norm_eps: f32,
    comb: bool = true,
    post_mag: f32 = 2,
    post_eps: f32 = 0,
    streams: []f32,
    resid: []f32,
    flat: []f32,

    pub fn init(gpa: std.mem.Allocator, n: usize, hidden: usize, sinkhorn: usize, eps: f32, norm_eps: f32) !Hyper {
        if (n > 8) return error.UnsupportedModel;
        return .{
            .n = n,
            .hidden = hidden,
            .sinkhorn = sinkhorn,
            .eps = eps,
            .norm_eps = norm_eps,
            .streams = try gpa.alloc(f32, n * hidden),
            .resid = try gpa.alloc(f32, n * hidden),
            .flat = try gpa.alloc(f32, n * hidden),
        };
    }

    /// Every stream starts as the embedding.
    pub fn fill(self: Hyper, x: []const f32) void {
        for (0..self.n) |s| @memcpy(self.streams[s * self.hidden ..][0..self.hidden], x);
    }

    /// Mixing weights for one sublayer: post weights `pw` (n) and the Sinkhorn-normalized
    /// comb (n x n, unused without comb); writes the pre-weighted collapse of the streams to `x`.
    pub fn pre(self: Hyper, h: Hc, pw: []f32, comb: []f32, x: []f32) void {
        var gate: [8]f32 = undefined;
        self.mixes(h, pw, comb, gate[0..self.n]);
        self.merge(gate[0..self.n], x);
    }

    pub fn mixes(self: Hyper, h: Hc, pw: []f32, comb: []f32, gate: []f32) void {
        const n = self.n;
        kernels.rmsnorm(self.flat, self.streams, null, self.norm_eps);
        var mix: [2 * 8 + 64]f32 = undefined;
        model.matvec(h.fn_, self.flat, mix[0..h.fn_.rows]);
        for (0..n) |s| {
            gate[s] = kernels.sigmoid(mix[s] * h.scale[0] + h.base[s]) + self.eps;
            pw[s] = self.post_mag * kernels.sigmoid(mix[n + s] * h.scale[1] + h.base[n + s]) + self.post_eps;
        }
        if (self.comb) self.sinkhornComb(h, mix[2 * n ..], comb);
    }

    pub fn merge(self: Hyper, gate: []const f32, x: []f32) void {
        @memset(x, 0);
        for (gate, 0..) |w, s| simd.axpy(x, w, self.streams[s * self.hidden ..][0..self.hidden]);
    }

    fn sinkhornComb(self: Hyper, h: Hc, logits: []const f32, comb: []f32) void {
        const n = self.n;
        const mix = logits;
        for (0..n) |r| {
            const row = comb[r * n ..][0..n];
            for (row, 0..) |*v, j| v.* = mix[r * n + j] * h.scale[2] + h.base[2 * n + r * n + j];
            kernels.softmax(row);
            for (row) |*v| v.* += self.eps;
        }
        self.normCols(comb);
        for (1..self.sinkhorn) |_| {
            for (0..n) |r| {
                var sum: f32 = 0;
                for (comb[r * n ..][0..n]) |v| sum += v;
                for (comb[r * n ..][0..n]) |*v| v.* /= sum + self.eps;
            }
            self.normCols(comb);
        }
    }

    /// The output head's collapse: x = sum_s (sigmoid(mix_s * scale + base_s) + eps) * stream_s.
    pub fn collapse(self: Hyper, h: Hc, x: []f32) void {
        const n = self.n;
        kernels.rmsnorm(self.flat, self.streams, null, self.norm_eps);
        var mix: [8]f32 = undefined;
        model.matvec(h.fn_, self.flat, mix[0..n]);
        @memset(x, 0);
        for (0..n) |s| simd.axpy(x, kernels.sigmoid(mix[s] * h.scale[0] + h.base[s]) + self.eps, self.streams[s * self.hidden ..][0..self.hidden]);
    }

    fn normCols(self: Hyper, comb: []f32) void {
        const n = self.n;
        for (0..n) |j| {
            var sum: f32 = 0;
            for (0..n) |r| sum += comb[r * n + j];
            for (0..n) |r| comb[r * n + j] /= sum + self.eps;
        }
    }

    /// streams[s] = post[s] * y + sum_r comb[r][s] * residual[r] (or + residual[s] without comb)
    pub fn post(self: Hyper, pw: []const f32, comb: []const f32, y: []const f32) void {
        const n = self.n;
        const hdim = self.hidden;
        if (!self.comb) {
            for (0..n) |s| simd.axpy(self.streams[s * hdim ..][0..hdim], pw[s], y);
            return;
        }
        @memcpy(self.resid, self.streams);
        for (0..n) |s| {
            const dst = self.streams[s * hdim ..][0..hdim];
            for (dst, y) |*d, v| d.* = pw[s] * v;
            for (0..n) |r| simd.axpy(dst, comb[r * n + s], self.resid[r * hdim ..][0..hdim]);
        }
    }
};

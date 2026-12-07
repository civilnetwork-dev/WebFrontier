//! The engine's C ABI: the exports of the Colibri and Maya WebAssembly builds (called by the
//! SDK's engine worker) and of the native library linked into webfrontier-server.
const std = @import("std");
const mem = @import("mem.zig");
const pool = @import("pool.zig");
const model = @import("model.zig");
const sampler = @import("sampler.zig");
const Engine = @import("engine.zig").Engine;
const gpu = @import("gpu.zig");
const host = @import("host.zig");

var engine: ?*Engine = null;
var err_buf: [256]u8 = undefined;
var err_len: usize = 0;

pub fn fail(e: anyerror) i32 {
    const s = @errorName(e);
    const detail = host.lastErr();
    const out = if (detail.len > 0)
        std.fmt.bufPrint(&err_buf, "{s}: {s}", .{ s, detail }) catch err_buf[0..]
    else
        std.fmt.bufPrint(&err_buf, "{s}", .{s}) catch err_buf[0..];
    err_len = out.len;
    return -1;
}

/// Scratch memory for the host (options JSON, sampler params); lives as long as the instance.
export fn wf_alloc(n: usize) ?[*]u8 {
    const b = mem.gpa.alignedAlloc(u8, .@"16", n) catch return null;
    return b.ptr;
}

/// Index the host's files and load the model. `opts` is JSON with any of
/// max_ctx, expert_cache_bytes, threads.
export fn wf_init(opts: [*]const u8, len: usize) i32 {
    host.clearErr();
    // A Value tree, not typed parsing: std.json parses float-formatted integers through f128
    // compares, which Zig 0.17-dev's compiler_rt links with the wrong signature on wasm64.
    const v = std.json.parseFromSliceLeaky(std.json.Value, mem.gpa, opts[0..len], .{}) catch |e| return fail(e);
    if (v != .object) return fail(error.InvalidOptions);
    const c = model.Config.init(v);
    var o: model.Options = .{};
    inline for (@typeInfo(model.Options).@"struct".field_names) |name|
        @field(o, name) = @intCast(@max(0, c.int(name, @intCast(@field(o, name)))));
    engine = Engine.init(mem.gpa, o) catch |e| return fail(e);
    return 0;
}

/// The last error's name.
export fn wf_error(out: [*]u8, cap: usize) usize {
    const k = @min(cap, err_len);
    @memcpy(out[0..k], err_buf[0..k]);
    return err_len;
}

/// JSON: model_type, vocab, max_ctx, threads, resident_bytes.
export fn wf_info(out: [*]u8, cap: usize) usize {
    const e = engine orelse return 0;
    const s = std.fmt.bufPrint(out[0..cap], "{{\"model_type\":\"{s}\",\"vocab\":{d},\"max_ctx\":{d},\"threads\":{d},\"resident_bytes\":{d}}}", .{ e.kind, e.vocab, e.m.opts.max_ctx, pool.threads(), e.m.stats.resident_bytes }) catch return 0;
    return s.len;
}

export fn wf_forward(token: u32, pos: u32) i32 {
    host.clearErr();
    const e = engine orelse return fail(error.NotLoaded);
    e.forward(token, pos) catch |x| return fail(x);
    return 0;
}

export fn wf_logits() [*]f32 {
    return engine.?.logits.ptr;
}

export fn wf_sample(p: *const sampler.Params) u32 {
    const e = engine.?;
    return e.sampler.sample(e.logits, p.*);
}

export fn wf_accept(token: u32) void {
    engine.?.sampler.accept(token);
}

export fn wf_seed(s: u64) void {
    engine.?.sampler.seed(s);
}

/// New sequence: clear recurrent state and the repetition window.
export fn wf_reset() void {
    const e = engine orelse return;
    e.family.reset();
    e.sampler.reset();
}

pub const Stats = extern struct {
    resident_bytes: u64,
    expert_hits: u64,
    expert_misses: u64,
    expert_bytes_read: u64,
    tokens: u64,
    heap_bytes: u64,
    gpu_bytes: u64,
};

export fn wf_stats(out: *Stats) void {
    const e = engine orelse return;
    const s = e.m.stats;
    out.* = .{ .resident_bytes = s.resident_bytes, .expert_hits = s.expert_hits, .expert_misses = s.expert_misses, .expert_bytes_read = s.expert_bytes_read, .tokens = s.tokens, .heap_bytes = mem.used(), .gpu_bytes = gpu.used };
}

/// Routing counts per (layer, expert), for usage profiles the host persists.
export fn wf_usage(out: *u64) [*]const u32 {
    const u = engine.?.m.experts.usage;
    out.* = u.len;
    return u.ptr;
}

//! Data-parallel loops over a fixed set of worker threads. Natively std.Thread; on WebAssembly
//! the host starts Web Workers on the same shared memory, each calling `wf_worker_main`.
//! The engine thread hands out chunks with an atomic counter and helps run them.
const std = @import("std");
const builtin = @import("builtin");
const mem = @import("mem.zig");

pub const max_threads = 64;
const Atomic = std.atomic.Value;

const Fn = *const fn (ctx: *const anyopaque, start: usize, end: usize) void;

var job_fn: Fn = undefined;
var job_ctx: *const anyopaque = undefined;
var job_n: usize = 0;
var job_chunk: usize = 1;
var next_chunk: Atomic(usize) = .init(0);
var pending: Atomic(u32) = .init(0);
var generation: Atomic(u32) = .init(0);
var helpers: u32 = 0;
var started: Atomic(u32) = .init(0);
var quit: Atomic(bool) = .init(false);

var native_io: if (mem.is_wasm) void else std.Io.Threaded = undefined;

fn wait(word: *const Atomic(u32), expected: u32) void {
    // Spin first: decode issues hundreds of short loops a token, a sleep each would cost more.
    var i: u32 = 0;
    while (i < 20000) : (i += 1) {
        if (word.load(.acquire) != expected) return;
        std.atomic.spinLoopHint();
    }
    if (mem.is_wasm) {
        while (word.load(.acquire) == expected) {
            _ = asm volatile (
                \\ local.get %[ptr]
                \\ local.get %[expected]
                \\ i64.const -1
                \\ memory.atomic.wait32 0
                \\ local.set %[ret]
                : [ret] "=r" (-> u32),
                : [ptr] "r" (&word.raw),
                  [expected] "r" (expected),
            );
        }
    } else {
        while (word.load(.acquire) == expected) native_io.io().futexWaitUncancelable(u32, &word.raw, expected);
    }
}

fn wake(word: *const Atomic(u32)) void {
    if (mem.is_wasm) {
        _ = asm volatile (
            \\ local.get %[ptr]
            \\ i32.const -1
            \\ memory.atomic.notify 0
            \\ local.set %[ret]
            : [ret] "=r" (-> u32),
            : [ptr] "r" (&word.raw),
        );
    } else {
        native_io.io().futexWake(u32, &word.raw, std.math.maxInt(u32));
    }
}

fn runChunks() void {
    while (true) {
        const c = next_chunk.fetchAdd(1, .acq_rel);
        const start = c * job_chunk;
        if (start >= job_n) return;
        job_fn(job_ctx, start, @min(job_n, start + job_chunk));
    }
}

/// Body of every helper thread: wait for a job, run its chunks, report, repeat.
pub fn workerLoop() void {
    // Read the generation before announcing ourselves: every job posted after the host sees
    // this helper counted bumps it past `seen`.
    var seen = generation.load(.acquire);
    _ = started.fetchAdd(1, .acq_rel);
    while (true) {
        wait(&generation, seen);
        seen = generation.load(.acquire);
        if (quit.load(.acquire)) return;
        runChunks();
        if (pending.fetchSub(1, .acq_rel) == 1) wake(&pending);
    }
}

/// Native: start `n - 1` helper threads (the caller is the n-th).
pub fn startNative(n: usize) !void {
    if (mem.is_wasm) @compileError("wasm helpers are started by the host");
    native_io = std.Io.Threaded.init(std.mem.Allocator.failing, .{});
    const k: u32 = @intCast(@min(n, max_threads) -| 1);
    for (0..k) |_| {
        const th = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, workerLoop, .{});
        th.detach();
    }
    helpers = k;
}

/// WebAssembly: the host has started `n` workers that called `wf_worker_main`.
pub fn setHelpers(n: u32) void {
    helpers = @min(n, max_threads - 1);
}

/// Helpers that have entered their loop.
pub fn startedCount() u32 {
    return started.load(.acquire);
}

pub fn threads() usize {
    return helpers + 1;
}

/// Run `f(ctx, start, end)` over [0, n) in chunks of about `grain` items.
pub fn parallelFor(n: usize, grain: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize) void) void {
    const C = @TypeOf(ctx);
    const Wrap = struct {
        fn call(p: *const anyopaque, s: usize, e: usize) void {
            f(@as(*const C, @ptrCast(@alignCast(p))).*, s, e);
        }
    };
    const total = helpers + 1;
    if (helpers == 0 or n <= grain) return f(ctx, 0, n);
    // About four chunks per thread balances uneven rows without much counter traffic.
    const chunk = @max(grain, (n + 4 * total - 1) / (4 * total));
    job_fn = Wrap.call;
    job_ctx = @ptrCast(&ctx);
    job_n = n;
    job_chunk = chunk;
    next_chunk.store(0, .release);
    pending.store(helpers, .release);
    _ = generation.fetchAdd(1, .acq_rel);
    wake(&generation);
    runChunks();
    while (true) {
        const p = pending.load(.acquire);
        if (p == 0) break;
        wait(&pending, p);
    }
}

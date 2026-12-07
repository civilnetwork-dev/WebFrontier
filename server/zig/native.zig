//! The native half of webfrontier-server, a C ABI static library linked into the Rust binary:
//! a data plane that serves weight bytes with parallel positional reads, and the engine core
//! (the same `wf_*` ABI as the WebAssembly builds) running models from a local folder.
const std = @import("std");
const core = @import("core");

comptime {
    _ = core.abi;
}

var threaded: std.Io.Threaded = undefined;
var io: std.Io = undefined;
var files: std.ArrayList(std.Io.File) = .empty;
var files_lock: std.Io.Mutex = .init;

/// Set up the I/O runtime; the server calls this once before anything else.
export fn wfd_init() void {
    threaded = .init(std.heap.smp_allocator, .{});
    io = threaded.io();
}

/// Open `path` for reading; a handle for `wfd_read`, or -1.
export fn wfd_open(path: [*]const u8, len: usize) i32 {
    const f = std.Io.Dir.cwd().openFile(io, path[0..len], .{}) catch return -1;
    files_lock.lockUncancelable(io);
    defer files_lock.unlock(io);
    files.append(std.heap.smp_allocator, f) catch return -1;
    return @intCast(files.items.len - 1);
}

pub const Req = extern struct { file: u32, pad: u32 = 0, offset: u64, len: u64, dst: u64 };

/// Pieces a request is split into so one large read keeps the drive's queue full.
const piece = 4 << 20;

fn readPiece(f: std.Io.File, offset: u64, dst: []u8, failed: *std.atomic.Value(bool)) void {
    const got = f.readPositionalAll(io, dst, offset) catch {
        failed.store(true, .release);
        return;
    };
    if (got != dst.len) failed.store(true, .release);
}

/// Read every request into memory at its `dst`, in parallel; 0 on success.
export fn wfd_read(reqs: [*]const Req, n: usize) i32 {
    var failed: std.atomic.Value(bool) = .init(false);
    var g: std.Io.Group = .init;
    for (reqs[0..n]) |r| {
        files_lock.lockUncancelable(io);
        const file = if (r.file < files.items.len) files.items[r.file] else null;
        files_lock.unlock(io);
        const f = file orelse {
            failed.store(true, .release);
            break;
        };
        const dst: [*]u8 = @ptrFromInt(r.dst);
        if (n == 1 and r.len <= piece) {
            readPiece(f, r.offset, dst[0..@intCast(r.len)], &failed);
            break;
        }
        var at: u64 = 0;
        while (at < r.len) : (at += piece) {
            const k: usize = @intCast(@min(piece, r.len - at));
            g.async(io, readPiece, .{ f, r.offset + at, dst[@intCast(at)..][0..k], &failed });
        }
    }
    g.await(io) catch return -1;
    return if (failed.load(.acquire)) -1 else 0;
}

var threads_started = false;

/// Serve the model in `dir` to the engine and start `threads` compute threads (once).
export fn wf_open_dir(dir: [*]const u8, len: usize, threads: u32) i32 {
    core.host_native.open(core.mem.gpa, io, dir[0..len]) catch |e| return core.abi.fail(e);
    if (!threads_started) {
        core.pool.startNative(threads) catch |e| return core.abi.fail(e);
        threads_started = true;
    }
    return 0;
}

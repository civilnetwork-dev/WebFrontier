//! Host functions for native builds that read a model directory with positional reads
//! (the test harness and the native CLI; the Rust server provides its own).
const std = @import("std");
const builtin = @import("builtin");
const host = @import("host.zig");

/// Handles per file. Windows serializes reads on one synchronous handle, so there each file
/// gets several: half for the engine's reads, half for read-ahead. POSIX pread runs in parallel
/// on one descriptor (and big models would run out of descriptors).
const lanes = if (builtin.os.tag == .windows) 8 else 1;
const half = @max(lanes / 2, 1);

const Entry = struct {
    name: []const u8,
    handles: [lanes]std.Io.File,
    size: u64,

    fn lane(self: Entry, i: usize, ahead_: bool) std.Io.File {
        const first: usize = if (ahead_ and lanes > 1) half else 0;
        return self.handles[first + i % half];
    }
};

var io: std.Io = undefined;
var entries: std.ArrayList(Entry) = .empty;
var t0: std.Io.Timestamp = undefined;
pub var bytes_read: u64 = 0;
pub var bytes_prefetched: u64 = 0;

/// Serve every regular file of `dir_path` (sorted by name).
pub fn open(gpa: std.mem.Allocator, io_: std.Io, dir_path: []const u8) !void {
    io = io_;
    t0 = std.Io.Timestamp.now(io, .awake);
    for (&ahead) |*g| g.await(io) catch {}; // read-ahead still uses the old files
    for (entries.items) |e| for (e.handles) |h| h.close(io);
    entries.clearRetainingCapacity();
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        var handles: [lanes]std.Io.File = undefined;
        for (&handles) |*h| h.* = try dir.openFile(io, e.name, .{});
        try entries.append(gpa, .{ .name = try gpa.dupe(u8, e.name), .handles = handles, .size = try handles[0].length(io) });
    }
    std.mem.sort(Entry, entries.items, {}, struct {
        fn lt(_: void, a: Entry, b: Entry) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lt);
}

export fn host_file_count() u32 {
    return @intCast(entries.items.len);
}

export fn host_file_name(i: u32, buf: [*]u8, cap: u32) u32 {
    const n = entries.items[i].name;
    const k = @min(n.len, cap);
    @memcpy(buf[0..k], n[0..k]);
    return @intCast(n.len);
}

export fn host_file_size(i: u32) u64 {
    return entries.items[i].size;
}

/// Pieces a request is split into, so a layer's expert reads keep the drive's queue full.
const piece = 4 << 20;

fn readPiece(f: std.Io.File, offset: u64, dst: []u8, failed: *std.atomic.Value(bool)) void {
    const got = f.readPositionalAll(io, dst, offset) catch return failed.store(true, .release);
    if (got != dst.len) failed.store(true, .release);
}

/// Every request in parallel: a layer's routed experts are many reads, each one waiting on the drive.
export fn host_read(reqs: [*]const host.ReadReq, n: u32) i32 {
    var failed: std.atomic.Value(bool) = .init(false);
    var g: std.Io.Group = .init;
    var p: usize = 0;
    for (reqs[0..n]) |r| {
        const e = entries.items[r.file];
        const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(r.dst)));
        if (n == 1 and r.len <= piece) {
            readPiece(e.lane(0, false), r.offset, dst[0..@intCast(r.len)], &failed);
            break;
        }
        var at: u64 = 0;
        while (at < r.len) : (at += piece) {
            const k: usize = @intCast(@min(piece, r.len - at));
            g.async(io, readPiece, .{ e.lane(p, false), r.offset + at, dst[@intCast(at)..][0..k], &failed });
            p += 1;
        }
    }
    g.await(io) catch return -1;
    if (failed.load(.acquire)) return -1;
    for (reqs[0..n]) |r| bytes_read += r.len;
    return 0;
}

/// Read-ahead batches in flight. Two alternate, so waiting out the older one (long done by then:
/// the engine has since read those bytes itself) never stalls the engine on the newer one.
var ahead: [2]std.Io.Group = .{ .init, .init };
var ahead_turn: usize = 0;

/// Read into a scratch buffer and drop it: the bytes land in the OS page cache, where the
/// engine's own read of them a moment later finds them.
fn warm(f: std.Io.File, offset: u64, len: u64) void {
    var buf: [256 << 10]u8 = undefined;
    var at: u64 = 0;
    while (at < len) {
        const k: usize = @intCast(@min(buf.len, len - at));
        const got = f.readPositionalAll(io, buf[0..k], offset + at) catch return;
        if (got != k) return;
        at += k;
    }
}

/// Start reading what the engine will likely ask for next; returns at once.
export fn host_prefetch(reqs: [*]const host.ReadReq, n: u32) void {
    ahead_turn ^= 1;
    const g = &ahead[ahead_turn];
    g.await(io) catch {};
    for (reqs[0..n], 0..) |r, i| {
        // No spare thread: skip the rest, the engine's own reads still work.
        g.concurrent(io, warm, .{ entries.items[r.file].lane(i, true), r.offset, r.len }) catch return;
        bytes_prefetched += r.len;
    }
}

export fn host_log(level: u32, msg: [*]const u8, len: usize) void {
    const tag = [_][]const u8{ "debug", "info", "warn", "error" };
    std.debug.print("[{s}] {s}\n", .{ tag[@min(level, 3)], msg[0..len] });
}

export fn host_now_ms() f64 {
    const d = t0.durationTo(std.Io.Timestamp.now(io, .awake));
    return @as(f64, @floatFromInt(d.nanoseconds)) / 1e6;
}

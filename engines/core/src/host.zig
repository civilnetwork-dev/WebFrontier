//! What the engine asks of its host. On WebAssembly these are imports from "env", served by the
//! SDK's host worker; natively the Rust server (or the test harness) exports them.
//! Calls block: in the browser the engine runs in a worker that waits on a shared mailbox
//! while the host does the asynchronous fetch / IndexedDB / file / WebGPU work.
const std = @import("std");

/// One byte range to copy into engine memory. Fields are 64-bit on every target so the
/// host reads the same layout from wasm32, wasm64 and native.
pub const ReadReq = extern struct {
    file: u32,
    flags: u32 = 0,
    offset: u64,
    len: u64,
    dst: u64,
};

/// ReadReq.flags: a routed expert or n-gram table row, read only when tokens ask for it. All else
/// is read by every session, so the host's cache of streamed ranges keeps it longest.
pub const on_demand: u32 = 1;

extern fn host_file_count() u32;
extern fn host_file_name(index: u32, buf: [*]u8, cap: u32) u32;
extern fn host_file_size(index: u32) u64;
extern fn host_read(reqs: [*]const ReadReq, n: u32) i32;
extern fn host_prefetch(reqs: [*]const ReadReq, n: u32) void;
extern fn host_log(level: u32, msg: [*]const u8, len: usize) void;
extern fn host_now_ms() f64;

pub const File = struct { index: u32, name: []const u8, size: u64 };

pub fn files(gpa: std.mem.Allocator) ![]File {
    const n = host_file_count();
    const out = try gpa.alloc(File, n);
    var buf: [1024]u8 = undefined;
    for (out, 0..) |*f, i| {
        const len = host_file_name(@intCast(i), &buf, buf.len);
        f.* = .{ .index = @intCast(i), .name = try gpa.dupe(u8, buf[0..@min(len, buf.len)]), .size = host_file_size(@intCast(i)) };
    }
    return out;
}

pub fn read(reqs: []const ReadReq) !void {
    if (reqs.len == 0) return;
    if (host_read(reqs.ptr, @intCast(reqs.len)) != 0) return error.HostRead;
}

pub fn readInto(file: u32, offset: u64, dst: []u8) !void {
    try read(&.{.{ .file = file, .offset = offset, .len = dst.len, .dst = @intFromPtr(dst.ptr) }});
}

pub fn prefetch(reqs: []const ReadReq) void {
    if (reqs.len != 0) host_prefetch(reqs.ptr, @intCast(reqs.len));
}

pub fn nowMs() f64 {
    return host_now_ms();
}

var last_err_buf: [256]u8 = undefined;
var last_err_len: usize = 0;

pub fn clearErr() void {
    last_err_len = 0;
}

pub fn lastErr() []const u8 {
    return last_err_buf[0..last_err_len];
}

pub fn log(comptime level: enum(u32) { debug, info, warn, err }, comptime fmt: []const u8, args: anytype) void {
    var buf: [512]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, fmt, args) catch buf[0..];
    if (level == .err) {
        last_err_len = @min(msg.len, last_err_buf.len);
        @memcpy(last_err_buf[0..last_err_len], msg[0..last_err_len]);
    }
    host_log(@backingInt(level), msg.ptr, msg.len);
}

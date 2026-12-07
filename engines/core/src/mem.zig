//! Engine memory. On WebAssembly a bump allocator over linear memory: the engine thread is
//! the only allocator, everything lives until the model is unloaded (the host then drops the
//! instance), and frees of the latest allocation roll back so scratch use stays flat.
//! Natively the process allocator.
const std = @import("std");
const builtin = @import("builtin");

pub const is_wasm = builtin.cpu.arch.isWasm();

pub const gpa: std.mem.Allocator = if (is_wasm) .{ .ptr = undefined, .vtable = &Bump.vtable } else std.heap.smp_allocator;

const Bump = struct {
    var top: usize = 0;
    var last: usize = 0;

    const vtable: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = std.mem.Allocator.noRemap, .free = free };

    fn ensure(end: usize) bool {
        const page = 65536;
        const have = @wasmMemorySize(0) * page;
        if (end <= have) return true;
        return @wasmMemoryGrow(0, (end - have + page - 1) / page) >= 0;
    }

    fn alloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
        if (top == 0) top = @wasmMemorySize(0) * 65536;
        const start = alignment.forward(top);
        if (!ensure(start + len)) return null;
        last = start;
        top = start + len;
        return @ptrFromInt(start);
    }

    fn resize(_: *anyopaque, mem: []u8, _: std.mem.Alignment, new_len: usize, _: usize) bool {
        const start = @intFromPtr(mem.ptr);
        if (new_len <= mem.len) {
            if (start == last) top = start + new_len;
            return true;
        }
        if (start != last or !ensure(start + new_len)) return false;
        top = start + new_len;
        return true;
    }

    fn free(_: *anyopaque, mem: []u8, _: std.mem.Alignment, _: usize) void {
        if (@intFromPtr(mem.ptr) == last) top = last;
    }
};

/// Bytes the engine holds, for the host's memory display.
pub fn used() usize {
    if (is_wasm) return Bump.top;
    return 0;
}

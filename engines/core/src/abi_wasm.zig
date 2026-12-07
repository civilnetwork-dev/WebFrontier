//! WebAssembly threads: helper Web Workers instantiate the engine module on the same shared
//! memory and enter `wf_worker_main` with a stack and TLS block the engine thread set aside.
const mem = @import("mem.zig");
const pool = @import("pool.zig");
const fail = @import("abi.zig").fail;

/// Per-helper stack tops and TLS blocks, set up by `wf_prepare_threads` before workers start.
var stacks: [pool.max_threads]usize = undefined;
var tls: [pool.max_threads]usize = undefined;
const worker_stack = 2 << 20;

/// Allocate stacks and TLS for `n` helpers. The host then starts `n` workers that call
/// `wf_worker_main(0..n)` and, once all are running, `wf_set_threads(n)`.
export fn wf_prepare_threads(n: u32) i32 {
    const k = @min(n, pool.max_threads - 1);
    for (0..k) |i| {
        const st = mem.gpa.alignedAlloc(u8, .@"16", worker_stack) catch |e| return fail(e);
        stacks[i] = @intFromPtr(st.ptr) + st.len;
        const t = mem.gpa.alignedAlloc(u8, .@"64", @max(tlsSize(), 1)) catch |e| return fail(e);
        tls[i] = @intFromPtr(t.ptr);
    }
    return @intCast(k);
}

/// Helpers running so far; the host calls `wf_set_threads(n)` once this reaches n.
export fn wf_threads_started() u32 {
    return pool.startedCount();
}

export fn wf_set_threads(n: u32) void {
    pool.setHelpers(n);
}

/// Helper entry: switch to this helper's stack and TLS, then serve pool jobs forever.
export fn wf_worker_main(id: u32) void {
    asm volatile (
        \\ local.get %[sp]
        \\ global.set __stack_pointer
        :
        : [sp] "r" (stacks[id]),
    );
    __wasm_init_tls(@ptrFromInt(tls[id]));
    @call(.never_inline, pool.workerLoop, .{});
}

extern fn __wasm_init_tls(block: [*]u8) void;

const ptr_type = if (@sizeOf(usize) == 8) "i64" else "i32";

fn tlsSize() usize {
    return asm volatile ("\t.globaltype __tls_size, " ++ ptr_type ++ ", immutable\n" ++
            \\ global.get __tls_size
            \\ local.set %[ret]
        : [ret] "=r" (-> usize),
    );
}

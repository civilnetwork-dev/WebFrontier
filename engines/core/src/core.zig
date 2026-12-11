//! WebFrontier engine core, shared by the Colibri and Maya ports (WebAssembly) and the
//! native helper (linked into the Rust server).
pub const quant = @import("quant.zig");
pub const simd = @import("simd.zig");
pub const mem = @import("mem.zig");
pub const host = @import("host.zig");
pub const pool = @import("pool.zig");
pub const index = @import("index.zig");
pub const model = @import("model.zig");
pub const kernels = @import("kernels.zig");
pub const engine = @import("engine.zig");
pub const pager = @import("pager.zig");
pub const sampler = @import("sampler.zig");
pub const npy_rng = @import("npy_rng.zig");
pub const abi = @import("abi.zig");
pub const abi_wasm = if (@import("builtin").cpu.arch.isWasm()) @import("abi_wasm.zig") else struct {};
pub const host_native = if (@import("builtin").cpu.arch.isWasm()) struct {} else @import("host_native.zig");

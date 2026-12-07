//! Maya for the web: the engine core with WebGPU offload. Dense weights go to VRAM within the
//! budget; routed experts are tiered by how often the router picks them (VRAM, then RAM, then
//! storage) and re-tiered as usage shifts. The host worker runs the GPU work (packages/sdk).
const core = @import("core");

pub const maya_gpu = true;

comptime {
    _ = core.abi;
    _ = core.abi_wasm;
}

//! Colibri for the web: the dense part resident in memory, routed experts streamed from the
//! host (URL ranges, IndexedDB or a local folder) through an LRU cache, all on CPU threads.
const core = @import("core");

comptime {
    _ = core.abi;
    _ = core.abi_wasm;
}

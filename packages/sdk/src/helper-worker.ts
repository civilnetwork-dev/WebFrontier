/// <reference lib="webworker" />
/** A compute helper: joins the engine's thread pool on the shared memory and never returns. */
import type { HelperIn } from "./protocol.ts";

const none = () => 0;

onmessage = async (e: MessageEvent<HelperIn>) => {
  const { module, memory, id } = e.data;
  const env = {
    memory,
    host_file_count: none,
    host_file_name: none,
    host_file_size: () => 0n,
    host_read: () => -1,
    host_prefetch: none,
    host_log: none,
    host_now_ms: () => performance.now(),
    host_gpu_alloc: none,
    host_gpu_load: none,
    host_gpu_free: none,
    host_gpu_run: () => -1,
    host_gpu_submit: () => -1,
    host_gpu_wait: () => -1,
  };
  const instance = await WebAssembly.instantiate(module, { env });
  (instance.exports as { wf_worker_main(id: number): void }).wf_worker_main(id);
};

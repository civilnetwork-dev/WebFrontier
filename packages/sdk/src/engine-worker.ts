/// <reference lib="webworker" />
/**
 * The engine worker: one WebAssembly engine instance. Host calls block here (Atomics.wait)
 * while the host worker does the asynchronous work; decoding runs in a tight loop that only
 * posts tokens out.
 */
import { Engine, engineImports, uptr, type HostImports } from "./abi.ts";
import { call, op } from "./mailbox.ts";
import { ABORT, type EngineIn, type EngineOut } from "./protocol.ts";

const post = (m: EngineOut) => postMessage(m);
let engine: Engine | undefined;
let control: Int32Array;
let maxCtx = 0;
let tokenStart = 0;

/**
 * Stop was asked for and this token is slow (a model streamed from far away can take minutes for
 * one): reads fail from here on, so the engine gives the token up instead of finishing it.
 */
const abandoned = () => Atomics.load(control, ABORT) === 1 && performance.now() - tokenStart > 2000;

/** Run one token; false when it was abandoned, after clearing the state it left half advanced. */
function forward(id: number, pos: number): boolean {
  tokenStart = performance.now();
  try {
    engine!.forward(id, pos);
    return true;
  } catch (err) {
    if (!abandoned()) throw err;
    engine!.reset();
    return false;
  }
}

function sleep(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

onmessage = async (e: MessageEvent<EngineIn>) => {
  const m = e.data;
  try {
    switch (m.type) {
      case "instantiate": {
        control = new Int32Array(m.control);
        const host: HostImports = {
          fileCount: () => m.files.length,
          fileName: (i) => m.files[i]!.name,
          fileSize: (i) => m.files[i]!.size,
          read: (reqs, n) => (abandoned() ? -1 : call(m.box, op.read, reqs, n)),
          // Returns as soon as the host has copied the requests; the fetches run on.
          prefetch: (reqs, n) => void call(m.box, op.prefetch, reqs, n),
          log: (level, message) => post({ type: "log", level, message }),
          now: () => performance.now(),
        };
        const imports = engineImports(m.memory, host);
        if (m.gpu) {
          Object.assign(imports.env!, {
            host_gpu_alloc: (src: number | bigint, len: number | bigint) =>
              call(m.box, op.gpuAlloc, uptr(src), uptr(len)),
            host_gpu_load: (desc: number | bigint) => call(m.box, op.gpuLoad, uptr(desc), 0),
            host_gpu_free: (id: number) => call(m.box, op.gpuFree, id >>> 0, 0),
            host_gpu_run: (jobs: number | bigint, n: number) =>
              call(m.box, op.gpuRun, uptr(jobs), n >>> 0),
            host_gpu_submit: (jobs: number | bigint, n: number) =>
              call(m.box, op.gpuSubmit, uptr(jobs), n >>> 0),
            host_gpu_wait: () => call(m.box, op.gpuWait, 0, 0),
          });
        }
        const instance = await WebAssembly.instantiate(m.module, imports);
        engine = new Engine(instance, m.memory, m.wasm64);
        post({ type: "prepared", helpers: engine.exports.wf_prepare_threads(m.helpers) });
        break;
      }
      case "init": {
        const x = engine!.exports;
        const deadline = performance.now() + 10_000;
        while (x.wf_threads_started() < m.helpers) {
          if (performance.now() > deadline) throw new Error("helper threads did not start");
          sleep(1);
        }
        x.wf_set_threads(m.helpers);
        engine!.init(m.settings);
        const info = engine!.info();
        maxCtx = info.max_ctx;
        post({ type: "loaded", info });
        break;
      }
      case "generate": {
        const en = engine!;
        Atomics.store(control, ABORT, 0);
        if (m.sampling.seed !== undefined) en.seed(m.sampling.seed);
        const t0 = performance.now();
        let pos = m.from;
        let reason: "stop" | "length" | "abort" | "context" = "length";
        for (; pos < m.tokens.length; pos++) {
          if (Atomics.load(control, ABORT)) break;
          if (!forward(m.tokens[pos]!, pos)) {
            pos = 0; // nothing stays cached
            break;
          }
          en.accept(m.tokens[pos]!);
        }
        const t1 = performance.now();
        const prefilled = pos - m.from;
        let produced = 0;
        if (pos === m.tokens.length) {
          for (;;) {
            if (Atomics.load(control, ABORT)) {
              reason = "abort";
              break;
            }
            const id = en.sample(m.sampling);
            en.accept(id);
            post({ type: "token", id });
            produced++;
            if (m.stop.includes(id)) {
              reason = "stop";
              break;
            }
            if (produced >= m.maxTokens) break;
            if (pos >= maxCtx) {
              reason = "context";
              break;
            }
            if (!forward(id, pos)) {
              reason = "abort";
              pos = 0;
              break;
            }
            pos++;
          }
        } else reason = "abort";
        const t2 = performance.now();
        post({
          type: "done",
          forwarded: pos,
          reason,
          prefillPerSecond: prefilled > 0 ? (prefilled * 1000) / (t1 - t0) : 0,
          tokensPerSecond: produced > 1 ? ((produced - 1) * 1000) / (t2 - t1) : 0,
          stats: en.stats(),
        });
        break;
      }
      case "reset":
        engine?.reset();
        break;
      case "usage":
        post({ type: "usage", usage: engine!.usage() });
        break;
    }
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

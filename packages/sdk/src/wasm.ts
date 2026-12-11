/**
 * The in-browser engines: compiles Colibri or Maya, creates the shared memory, and starts the
 * host worker (I/O, WebGPU), the engine worker and its compute helpers.
 */
import type { Backend, EngineInfo, GenerateRequest, GenerateResult } from "./backend.ts";
import { createMailbox } from "./mailbox.ts";
import {
  ABORT,
  type EngineIn,
  type EngineOut,
  type GpuInfo,
  type HelperIn,
  type HostIn,
  type HostOut,
} from "./protocol.ts";
import { hfToken } from "./sources.ts";
import type { EngineEvent, FileMeta, Settings, SourceDesc } from "./types.ts";

export interface WasmOptions {
  source: SourceDesc;
  settings: Settings;
  onEvent?: (e: EngineEvent) => void;
  /** Folder holding the engine .wasm files (default: the package's wasm/). */
  wasmBase?: URL | string;
}

export interface WasmBackend extends Backend {
  readonly files: FileMeta[];
  readonly origin: string;
  readonly gpu: GpuInfo | null;
  bytesStreamed(): number;
}

const page = 65536;

// Literal URLs, so bundlers (Vite, Rollup, webpack) emit the engines and workers with the app.
const engineUrls: Record<string, URL> = {
  "colibri-wasm32": new URL("../wasm/colibri-wasm32.wasm", import.meta.url),
  "maya-wasm32": new URL("../wasm/maya-wasm32.wasm", import.meta.url),
  "colibri-wasm64": new URL("../wasm/colibri-wasm64.wasm", import.meta.url),
  "maya-wasm64": new URL("../wasm/maya-wasm64.wasm", import.meta.url),
};

function createMemory(wasm64: boolean): WebAssembly.Memory {
  // Reserve as much address space as the browser grants; the engine grows into it.
  for (const gib of wasm64 ? [16, 8] : [4, 2, 1]) {
    const maximum = Math.min((gib * 2 ** 30) / page, wasm64 ? 2 ** 18 : 65536);
    try {
      const desc = { initial: 512, maximum, shared: true } as WebAssembly.MemoryDescriptor;
      if (wasm64) Object.assign(desc, { address: "i64", initial: 512n, maximum: BigInt(maximum) });
      return new WebAssembly.Memory(desc);
    } catch {
      /* try a smaller reservation */
    }
  }
  throw new Error("could not reserve WebAssembly memory");
}

function once<T>(w: Worker, pick: (m: T) => boolean): Promise<T> {
  return new Promise((resolve, reject) => {
    const on = (e: MessageEvent<T>) => {
      const m = e.data as T & { type?: string; message?: string };
      if (m.type === "error") {
        w.removeEventListener("message", on);
        reject(new Error(m.message));
      } else if (pick(m)) {
        w.removeEventListener("message", on);
        resolve(m);
      }
    };
    w.addEventListener("message", on);
    w.addEventListener("error", (e) => reject(new Error(e.message)), { once: true });
  });
}

export async function openWasm(o: WasmOptions): Promise<WasmBackend> {
  if (!globalThis.crossOriginIsolated)
    throw new Error(
      "WebFrontier needs a cross-origin isolated page (COOP: same-origin, COEP: require-corp or credentialless) for shared-memory threads.",
    );
  const { settings: s } = o;
  const emit = o.onEvent ?? (() => {});
  const engine = s.engine === "maya" ? "maya" : "colibri";
  const name = `${engine}-${s.wasm64 ? "wasm64" : "wasm32"}`;
  const wasmUrl = o.wasmBase
    ? new URL(`${name}.wasm`, new URL(o.wasmBase, location.href))
    : engineUrls[name]!;
  emit({ type: "phase", phase: "compiling" });
  const module = await WebAssembly.compileStreaming(fetch(wasmUrl));
  const memory = createMemory(s.wasm64);
  const box = createMailbox();
  const control = new SharedArrayBuffer(16);
  const workers: Worker[] = [];
  const spawn = (w: Worker) => {
    workers.push(w);
    return w;
  };

  try {
    emit({ type: "phase", phase: "fetching-index" });
    const host = spawn(
      new Worker(new URL("./host-worker.js", import.meta.url), { type: "module" }),
    );
    let streamed = 0;
    // A failed host read reaches the engine as -1; its reason only comes here.
    let hostError = "";
    const why = (err: unknown) => {
      const m = err instanceof Error ? err.message : String(err);
      const h = hostError;
      hostError = "";
      return new Error(h ? `${m} (${h})` : m);
    };
    host.addEventListener("message", (e: MessageEvent<HostOut>) => {
      if (e.data.type === "error") hostError = e.data.message;
      else if (e.data.type === "token")
        void hfToken().then((token) => host.postMessage({ type: "token", token } satisfies HostIn));
      else if (e.data.type === "read") {
        streamed = e.data.totalBytes;
        emit({
          type: "read",
          bytes: e.data.bytes,
          totalBytes: e.data.totalBytes,
          file: e.data.file,
        });
      }
    });
    host.postMessage({
      type: "open",
      source: o.source,
      memory,
      box,
      gpuBytes: engine === "maya" ? s.gpuBytes : 0,
    } satisfies HostIn);
    const ready = await once<HostOut>(host, (m) => m.type === "ready");
    if (ready.type !== "ready") throw new Error("host worker failed");

    const ew = spawn(
      new Worker(new URL("./engine-worker.js", import.meta.url), { type: "module" }),
    );
    ew.addEventListener("message", (e: MessageEvent<EngineOut>) => {
      if (e.data.type === "log")
        emit({
          type: "log",
          level: (["debug", "info", "warn", "error"] as const)[e.data.level] ?? "info",
          message: e.data.message,
        });
    });
    const post = (m: EngineIn) => ew.postMessage(m);
    const helpers = Math.max(0, s.threads - 1);
    post({
      type: "instantiate",
      module,
      memory,
      box,
      control,
      files: ready.files,
      helpers,
      gpu: engine === "maya",
      wasm64: s.wasm64,
    });
    const prepared = await once<EngineOut>(ew, (m) => m.type === "prepared");
    const n = prepared.type === "prepared" ? prepared.helpers : 0;
    for (let id = 0; id < n; id++)
      spawn(
        new Worker(new URL("./helper-worker.js", import.meta.url), { type: "module" }),
      ).postMessage({ module, memory, id } satisfies HelperIn);

    emit({ type: "phase", phase: "loading-weights" });
    post({
      type: "init",
      helpers: n,
      settings: {
        maxCtx: s.maxCtx,
        expertCacheBytes: s.expertCacheBytes,
        denseCacheBytes: s.denseCacheBytes,
        threads: n + 1,
        gpuBytes: engine === "maya" ? s.gpuBytes : 0,
      },
    });
    const loaded = await once<EngineOut>(ew, (m) => m.type === "loaded").catch((err: unknown) => {
      throw why(err);
    });
    if (loaded.type !== "loaded") throw new Error("engine failed to load");
    emit({ type: "phase", phase: "ready" });
    const flags = new Int32Array(control);

    return {
      info: loaded.info as EngineInfo,
      files: ready.files,
      origin: ready.origin,
      gpu: ready.gpu,
      bytesStreamed: () => streamed,
      generate(req: GenerateRequest, onToken) {
        return new Promise<GenerateResult>((resolve, reject) => {
          const on = (e: MessageEvent<EngineOut>) => {
            const m = e.data;
            if (m.type === "token") onToken(m.id);
            else if (m.type === "done") {
              ew.removeEventListener("message", on);
              resolve(m);
            } else if (m.type === "error") {
              ew.removeEventListener("message", on);
              reject(why(m.message));
            }
          };
          ew.addEventListener("message", on);
          post({ type: "generate", ...req });
        });
      },
      abort: () => Atomics.store(flags, ABORT, 1),
      async reset() {
        post({ type: "reset" });
      },
      async usage() {
        post({ type: "usage" });
        const m = await once<EngineOut>(ew, (x) => x.type === "usage");
        return m.type === "usage" ? m.usage : null;
      },
      close: () => workers.forEach((w) => w.terminate()),
    };
  } catch (e) {
    workers.forEach((w) => w.terminate());
    throw e;
  }
}

/**
 * The engines' WebAssembly ABI (engines/core/src/abi.zig) and the host imports they expect.
 * Pointers are numbers on wasm32 and bigints on wasm64; `p()` and `n()` convert.
 */
import type { SamplingParams } from "./types.ts";

export interface EngineExports {
  memory?: WebAssembly.Memory;
  wf_alloc(n: number | bigint): number | bigint;
  wf_init(opts: number | bigint, len: number | bigint): number;
  wf_error(out: number | bigint, cap: number | bigint): number | bigint;
  wf_info(out: number | bigint, cap: number | bigint): number | bigint;
  wf_forward(token: number, pos: number): number;
  wf_logits(): number | bigint;
  wf_sample(params: number | bigint): number;
  wf_accept(token: number): void;
  wf_seed(seed: bigint): void;
  wf_reset(): void;
  wf_stats(out: number | bigint): void;
  wf_usage(outLen: number | bigint): number | bigint;
  wf_prepare_threads(n: number): number;
  wf_threads_started(): number;
  wf_set_threads(n: number): void;
  wf_worker_main(id: number): void;
}

/** Synchronous host functions, as the engine calls them (blocking is the host's business). */
export interface HostImports {
  fileCount(): number;
  fileName(index: number): string;
  fileSize(index: number): number;
  /** Fill engine memory from `n` ReadReqs at `reqs`; 0 on success. */
  read(reqs: number, n: number): number;
  /** Start fetching `n` ReadReqs the engine will likely read soon (their `dst` is unused). */
  prefetch?(reqs: number, n: number): void;
  log(level: number, message: string): void;
  now(): number;
}

/** host.ReadReq: file u32, flags u32, offset u64, len u64, dst u64. */
const readReqSize = 32;

export interface ReadReq {
  file: number;
  /** host.on_demand: a routed expert or n-gram table row. */
  onDemand: boolean;
  offset: number;
  len: number;
  dst: number;
}

export function decodeReadReqs(memory: WebAssembly.Memory, at: number, n: number): ReadReq[] {
  if (at + n * readReqSize > memory.buffer.byteLength) refreshBuffer(memory);
  const v = new DataView(memory.buffer, at, n * readReqSize);
  return Array.from({ length: n }, (_, i) => {
    const o = i * readReqSize;
    return {
      file: v.getUint32(o, true),
      onDemand: (v.getUint32(o + 4, true) & 1) !== 0,
      offset: Number(v.getBigUint64(o + 8, true)),
      len: Number(v.getBigUint64(o + 16, true)),
      dst: Number(v.getBigUint64(o + 24, true)),
    };
  });
}

const text = new TextDecoder();

/**
 * Convert a WebAssembly pointer/usize (signed i32 on wasm32, i64 on wasm64) to an unsigned byte
 * offset. Without `>>> 0`, wasm32 addresses past 2 GiB arrive negative in JS and throw RangeError.
 */
export const uptr = (x: number | bigint): number =>
  typeof x === "bigint" ? Number(BigInt.asUintN(64, x)) : x >>> 0;

/** Refresh `memory.buffer` after the engine grew its memory (memory64's grow takes a bigint). */
export function refreshBuffer(memory: WebAssembly.Memory): void {
  try {
    memory.grow(0);
  } catch {
    (memory as unknown as { grow(delta: bigint): bigint }).grow(0n);
  }
}

/** The `env` imports of an engine module over `host` (pointer-sized args are bigints on wasm64). */
export function engineImports(memory: WebAssembly.Memory, host: HostImports): WebAssembly.Imports {
  const bytes = (ptr: number, len: number) => new Uint8Array(memory.buffer, ptr, len);
  const enc = new TextEncoder();
  return {
    env: {
      memory,
      host_file_count: () => host.fileCount(),
      host_file_name: (i: number, buf: number | bigint, cap: number | bigint) => {
        const name = enc.encode(host.fileName(i >>> 0));
        const k = Math.min(name.length, uptr(cap));
        bytes(uptr(buf), k).set(name.subarray(0, k));
        return name.length;
      },
      host_file_size: (i: number) => BigInt(host.fileSize(i >>> 0)),
      host_read: (reqs: number | bigint, n: number) => host.read(uptr(reqs), n >>> 0),
      host_prefetch: (reqs: number | bigint, n: number) => host.prefetch?.(uptr(reqs), n >>> 0),
      host_log: (level: number, msg: number | bigint, len: number | bigint) =>
        host.log(level, text.decode(bytes(uptr(msg), uptr(len)).slice())),
      host_now_ms: () => host.now(),
    },
  };
}

/** Typed calls into one engine instance. */
export class Engine {
  readonly #x: EngineExports;
  readonly #mem: WebAssembly.Memory;
  readonly #p: (x: number) => number | bigint;
  #scratch = 0;
  #scratchSize = 0;

  constructor(instance: WebAssembly.Instance, memory: WebAssembly.Memory, wasm64: boolean) {
    this.#x = instance.exports as unknown as EngineExports;
    this.#mem = memory;
    this.#p = wasm64 ? (x) => BigInt(x) : (x) => x;
  }

  get exports(): EngineExports {
    return this.#x;
  }

  /** Scratch bytes in engine memory, reused between calls. */
  #buf(size: number): number {
    if (size > this.#scratchSize) {
      this.#scratch = uptr(this.#x.wf_alloc(this.#p(size)));
      if (this.#scratch === 0) throw new Error("engine out of memory");
      this.#scratchSize = size;
    }
    return this.#scratch;
  }

  #lastError(): string {
    const at = this.#buf(256);
    const n = uptr(this.#x.wf_error(this.#p(at), this.#p(256)));
    return text.decode(new Uint8Array(this.#mem.buffer, at, Math.min(n, 256)).slice());
  }

  init(opts: {
    maxCtx: number;
    expertCacheBytes: number;
    denseCacheBytes?: number;
    threads: number;
    gpuBytes?: number;
  }): void {
    const json = new TextEncoder().encode(
      JSON.stringify({
        max_ctx: opts.maxCtx,
        expert_cache_bytes: opts.expertCacheBytes,
        dense_cache_bytes: opts.denseCacheBytes ?? 0,
        threads: opts.threads,
        gpu_bytes: opts.gpuBytes ?? 0,
      }),
    );
    const at = this.#buf(Math.max(json.length, 256));
    new Uint8Array(this.#mem.buffer, at, json.length).set(json);
    if (this.#x.wf_init(this.#p(at), this.#p(json.length)) !== 0)
      throw new Error(`engine init failed: ${this.#lastError()}`);
  }

  info(): {
    model_type: string;
    vocab: number;
    max_ctx: number;
    threads: number;
    resident_bytes: number;
  } {
    const at = this.#buf(1024);
    const n = uptr(this.#x.wf_info(this.#p(at), this.#p(1024)));
    return JSON.parse(text.decode(new Uint8Array(this.#mem.buffer, at, n).slice()));
  }

  forward(token: number, pos: number): void {
    if (this.#x.wf_forward(token, pos) !== 0)
      throw new Error(`forward failed: ${this.#lastError()}`);
  }

  logits(vocab: number): Float32Array {
    return new Float32Array(this.#mem.buffer, uptr(this.#x.wf_logits()), vocab);
  }

  sample(s: SamplingParams): number {
    const at = this.#buf(256);
    const v = new DataView(this.#mem.buffer, at, 24);
    v.setFloat32(0, s.temperature, true);
    v.setFloat32(4, s.topP, true);
    v.setFloat32(8, s.minP, true);
    v.setFloat32(12, s.repetitionPenalty, true);
    v.setUint32(16, s.topK, true);
    v.setUint32(20, s.penaltyWindow, true);
    return this.#x.wf_sample(this.#p(at));
  }

  accept(token: number): void {
    this.#x.wf_accept(token);
  }

  seed(seed: number): void {
    this.#x.wf_seed(BigInt(seed));
  }

  reset(): void {
    this.#x.wf_reset();
  }

  stats(): {
    residentBytes: number;
    expertHits: number;
    expertMisses: number;
    expertBytesRead: number;
    tokens: number;
    heapBytes: number;
    gpuBytes: number;
  } {
    const at = this.#buf(256);
    this.#x.wf_stats(this.#p(at));
    const v = new DataView(this.#mem.buffer, at, 56);
    const u = (i: number) => Number(v.getBigUint64(i * 8, true));
    return {
      residentBytes: u(0),
      expertHits: u(1),
      expertMisses: u(2),
      expertBytesRead: u(3),
      tokens: u(4),
      heapBytes: u(5),
      gpuBytes: u(6),
    };
  }

  /** Routing counts per (layer, expert): what Maya's tiers and saved usage profiles are built from. */
  usage(): Uint32Array {
    const at = this.#buf(256);
    const ptr = uptr(this.#x.wf_usage(this.#p(at)));
    const len = Number(new DataView(this.#mem.buffer, at, 8).getBigUint64(0, true));
    return new Uint32Array(this.#mem.buffer, ptr, len).slice();
  }
}

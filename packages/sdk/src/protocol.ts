/** Messages between a session (main thread) and its workers. */
import type { SamplingParams, Settings, SourceDesc, FileMeta } from "./types.ts";
import type { Engine } from "./abi.ts";

export type HostIn =
  | {
      type: "open";
      source: SourceDesc;
      memory: WebAssembly.Memory;
      box: SharedArrayBuffer;
      gpuBytes: number;
    }
  /** Answers every "token" asked for so far. */
  | { type: "token"; token: string | undefined };
export type HostOut =
  | { type: "ready"; files: FileMeta[]; origin: string; gpu: GpuInfo | null }
  | { type: "read"; bytes: number; totalBytes: number; file: string }
  | { type: "gpu"; bytes: number }
  /** Asks the page for the Hugging Face access token: only the page can refresh it. */
  | { type: "token" }
  | { type: "error"; message: string };

export interface GpuInfo {
  vendor: string;
  architecture: string;
  maxBufferSize: number;
}

export type EngineIn =
  | {
      type: "instantiate";
      module: WebAssembly.Module;
      memory: WebAssembly.Memory;
      box: SharedArrayBuffer;
      control: SharedArrayBuffer;
      files: FileMeta[];
      helpers: number;
      gpu: boolean;
      wasm64: boolean;
    }
  | {
      type: "init";
      helpers: number;
      settings: Pick<
        Settings,
        "maxCtx" | "expertCacheBytes" | "denseCacheBytes" | "threads" | "gpuBytes"
      >;
    }
  | {
      type: "generate";
      tokens: number[];
      from: number;
      maxTokens: number;
      stop: number[];
      sampling: SamplingParams;
    }
  | { type: "reset" }
  | { type: "usage" };

export type EngineOut =
  | { type: "prepared"; helpers: number }
  | {
      type: "loaded";
      info: {
        model_type: string;
        vocab: number;
        max_ctx: number;
        threads: number;
        resident_bytes: number;
      };
    }
  | { type: "token"; id: number }
  | {
      type: "done";
      forwarded: number;
      reason: "stop" | "length" | "abort" | "context";
      prefillPerSecond: number;
      tokensPerSecond: number;
      stats: ReturnType<Engine["stats"]>;
    }
  | { type: "usage"; usage: Uint32Array }
  | { type: "log"; level: number; message: string }
  | { type: "error"; message: string };

export type HelperIn = { module: WebAssembly.Module; memory: WebAssembly.Memory; id: number };

/** Index of the abort flag in the control buffer. */
export const ABORT = 0;

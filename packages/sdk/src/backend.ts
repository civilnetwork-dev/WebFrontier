/** What a session drives: the in-browser engine workers or the native helper. */
import type { EngineStats, SamplingParams } from "./types.ts";

export interface GenerateRequest {
  tokens: number[];
  /** Tokens already in the engine's cache (a prefix of `tokens`). */
  from: number;
  maxTokens: number;
  stop: number[];
  sampling: SamplingParams;
}

export interface GenerateResult {
  /** Tokens now in the engine's cache. */
  forwarded: number;
  reason: "stop" | "length" | "abort" | "context";
  prefillPerSecond: number;
  tokensPerSecond: number;
  stats: Omit<EngineStats, "tokensPerSecond" | "prefillPerSecond" | "bytesStreamed">;
}

export interface EngineInfo {
  model_type: string;
  vocab: number;
  max_ctx: number;
  threads: number;
  resident_bytes: number;
}

export interface Backend {
  readonly info: EngineInfo;
  generate(req: GenerateRequest, onToken: (id: number) => void): Promise<GenerateResult>;
  abort(): void;
  reset(): Promise<void>;
  /** Expert routing counts (layer-major), when the engine tracks them. */
  usage(): Promise<Uint32Array | null>;
  close(): void;
}

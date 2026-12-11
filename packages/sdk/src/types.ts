/** Shared types of the WebFrontier SDK. */

/** Which engine runs a model. */
export type EngineKind = "colibri" | "maya" | "native";

/** Where a model's files come from. Every variant is structured-cloneable (it crosses into workers). */
export type SourceDesc =
  /** Raw byte ranges over HTTP: a Hugging Face repo, any static host, or the WebFrontier server. */
  | { kind: "url"; base: string; files?: FileMeta[] }
  | { kind: "hf"; repo: string; revision?: string; include?: string }
  /** A model stored in this browser's IndexedDB. */
  | { kind: "idb"; id: string }
  /** A folder on disk the user picked (File System Access API). */
  | { kind: "dir"; handle: FileSystemDirectoryHandle }
  /** Files the user selected with a folder input (browsers without the File System Access API). */
  | { kind: "files"; files: File[] };

export interface FileMeta {
  /** Path relative to the model root, `/`-separated. */
  name: string;
  size: number;
  /** SHA-256 of the content, where the host publishes it: streamed ranges are cached under it. */
  sha256?: string;
}

export interface SamplingParams {
  temperature: number;
  topP: number;
  minP: number;
  topK: number;
  repetitionPenalty: number;
  /** Recent tokens the repetition penalty looks at. */
  penaltyWindow: number;
  seed?: number;
}

/** Engine settings, chosen by the router or set by hand. */
export interface Settings {
  engine: EngineKind;
  /** Compute threads (the engine thread plus helpers). */
  threads: number;
  /** Context window in tokens. */
  maxCtx: number;
  /** RAM for routed experts; 0 keeps every expert resident. */
  expertCacheBytes: number;
  /** RAM for the weights every token uses; what does not fit is read again for each token. 0 keeps all of them resident. */
  denseCacheBytes: number;
  /** VRAM the Maya engine may use for weights; 0 disables WebGPU offload. */
  gpuBytes: number;
  /** Use the memory64 build (resident weights past 4 GiB). */
  wasm64: boolean;
  sampling: SamplingParams;
}

export interface EngineStats {
  residentBytes: number;
  expertHits: number;
  expertMisses: number;
  expertBytesRead: number;
  tokens: number;
  heapBytes: number;
  /** Bytes the host has read from the source so far. */
  bytesStreamed: number;
  /** Decode speed over the last generation, tokens per second. */
  tokensPerSecond: number;
  /** Prompt processing speed over the last generation. */
  prefillPerSecond: number;
  gpuBytes: number;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
}

/** Everything the SDK reports while it works, so a UI can show it. */
export type EngineEvent =
  | { type: "log"; level: "debug" | "info" | "warn" | "error"; message: string }
  | {
      type: "phase";
      phase: "fetching-index" | "compiling" | "loading-weights" | "ready" | "generating" | "idle";
    }
  | { type: "read"; bytes: number; totalBytes: number; file: string }
  | { type: "stats"; stats: EngineStats };

export interface DownloadProgress {
  file: string;
  /** Where the bytes go: a folder path, "IndexedDB", or "Downloads folder". */
  destination: string;
  bytes: number;
  totalBytes: number;
  /** Smoothed transfer rate, excluding bytes already on disk. */
  rate: number;
  /** Seconds left, or null before a transfer rate is available. */
  etaSeconds: number | null;
  filesDone: number;
  filesTotal: number;
}

export const defaultSampling: SamplingParams = {
  temperature: 0.7,
  topP: 0.95,
  minP: 0,
  topK: 40,
  repetitionPenalty: 1,
  penaltyWindow: 64,
};

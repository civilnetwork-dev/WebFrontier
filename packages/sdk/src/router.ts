/**
 * The router: probes the device, profiles a model from its file headers, estimates decode
 * speed for Colibri (CPU, streamed experts), Maya (WebGPU, tiered experts) and the native
 * helper, picks the fastest that fits, and chooses that engine's settings. Speeds measured
 * on this device override the estimates (self-tuning, kept in IndexedDB).
 */
import { supportedFamilies } from "./catalog.ts";
import { ggufConfig, readGguf } from "./gguf.ts";
import type { Reader } from "./sources.ts";
import { defaultSampling, type EngineKind, type SamplingParams, type Settings } from "./types.ts";

export interface Hardware {
  cores: number;
  /** Device RAM in bytes (navigator.deviceMemory is capped, so this may be low; override it). */
  memoryBytes: number;
  crossOriginIsolated: boolean;
  memory64: boolean;
  gpu: null | {
    vendor: string;
    architecture: string;
    description: string;
    /** Integrated GPUs share system RAM. */
    integrated: boolean;
    maxBufferSize: number;
    maxStorageBufferBindingSize: number;
    shaderF16: boolean;
    /** VRAM budget estimate in bytes (WebGPU does not report VRAM). */
    vramBytes: number;
    /** Median submit-to-readback time of a tiny GPU copy, ms: what each Maya GPU call waits for. */
    syncMs: number;
  };
  storageQuota: number;
  /** Network downlink estimate, bytes/s. */
  downlink: number;
  native: NativeInfo | null;
}

export interface NativeInfo {
  url: string;
  version: string;
  cores: number;
  memoryBytes: number;
  /** Measured memory bandwidth of the helper's machine, bytes/s. */
  bandwidth: number;
  gpu?: string;
}

export interface ModelProfile {
  family: string;
  supported: boolean;
  format: "safetensors" | "gguf";
  totalBytes: number;
  /** Routed expert weights. */
  expertBytes: number;
  denseBytes: number;
  experts: number;
  topK: number;
  layers: number;
  /** Bytes of routed experts read per token when none are cached. */
  activeExpertBytes: number;
  /** KV cache bytes per token of context (f32 latents/keys/values). */
  kvBytesPerToken: number;
  maxContext: number;
  vocab: number;
  sampling: SamplingParams;
  eos: number[];
}

export interface Estimate {
  engine: EngineKind;
  feasible: boolean;
  tokensPerSecond: number;
  /** True when this speed was measured on this device. */
  measured: boolean;
  reasons: string[];
}

export interface Plan {
  engine: EngineKind;
  settings: Settings;
  estimates: Estimate[];
  profile: ModelProfile;
  hardware: Hardware;
}

const GiB = 1 << 30;

// ---------------------------------------------------------------- hardware

function memory64Supported(): boolean {
  // (module (memory i64 1))
  const bytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 5, 3, 1, 4, 1]);
  try {
    return WebAssembly.validate(bytes);
  } catch {
    return false;
  }
}

export async function detectNative(
  url = "http://127.0.0.1:7878",
  timeoutMs = 600,
): Promise<NativeInfo | null> {
  try {
    const res = await fetch(`${url}/v1/health`, { signal: AbortSignal.timeout(timeoutMs) });
    if (!res.ok) return null;
    const h = (await res.json()) as Omit<NativeInfo, "url">;
    return { ...h, url };
  } catch {
    return null;
  }
}

/** Smallest common VRAM (GiB) per GPU generation, for browsers that hide the GPU's name (Chrome). */
const archVram: Record<string, number> = {
  maxwell: 2,
  pascal: 4,
  turing: 4,
  ampere: 4,
  lovelace: 6,
  blackwell: 8,
  "rdna-1": 4,
  "rdna-2": 4,
  "rdna-3": 8,
  "rdna-4": 8,
};

/** Best-effort VRAM estimate when WebGPU hides it; GpuExecutor enforces real device OOM. */
export function estimateVramBytes(
  info: { vendor: string; architecture: string; description: string },
  integrated: boolean,
  memoryBytes: number,
  maxBufferSize: number,
): number {
  const d = info.description.toLowerCase();
  if (/5090|rtx 6000|a6000|l40|pro w7900/.test(d)) return 32 * GiB;
  if (/4090|3090|7900\s*xtx|rtx a5000|a5500|titan rtx/.test(d)) return 24 * GiB;
  if (/5080|4080|4070\s*ti\s*super|7900\s*xt|7900\s*gre|7800\s*xt|69[05]0|6800|a4000/.test(d))
    return 16 * GiB;
  if (/5070|4070|3080\s*ti|3080\s*12|3060(?!\s*ti)|7700\s*xt|67[05]0/.test(d)) return 12 * GiB;
  if (/3060\s*ti|4060|3070|2080|2070|2060\s*super|1080|1070|7600|66[05]0|5700|a2000/.test(d))
    return 8 * GiB;
  if (/2060|1660|1060|5600/.test(d)) return 6 * GiB;
  if (/1650|1050|3050|6500|5500|t[46]00|t1000|mx\d{3}/.test(d)) return 4 * GiB;
  // Shared memory: Windows lends an iGPU up to half of RAM; Apple allows about two thirds.
  if (integrated)
    return Math.max(
      memoryBytes * (/apple/i.test(info.vendor) ? 0.65 : 0.5),
      maxBufferSize >= 4 * GiB ? 16 * GiB : maxBufferSize * 2,
    );
  const byArch = archVram[info.architecture.toLowerCase()];
  if (byArch) return byArch * GiB;
  return maxBufferSize >= 4 * GiB ? 16 * GiB : Math.max(8 * GiB, maxBufferSize * 4);
}

/** Whether an adapter shares system RAM (browsers report no such flag). */
export function isIntegrated(info: {
  vendor: string;
  architecture: string;
  description: string;
}): boolean {
  return (
    // Intel's discrete Arc generations are the "hp" ones (gen-12hp, xe-2hpg).
    (/intel/i.test(info.vendor) && !/hp/i.test(info.architecture)) ||
    /apple|qualcomm|arm|imagination|samsung/i.test(info.vendor) ||
    // shortcut: AMD Vega (gcn-5) is taken as APU graphics; discrete Vega cards are rare. RDNA
    // iGPUs (680M/780M) read as discrete with a small budget until the browser names the GPU.
    (/amd|ati/i.test(info.vendor) && info.architecture === "gcn-5") ||
    /integrated|radeon\(tm\) graphics|radeon graphics|\b\d{3}m\b/i.test(info.description)
  );
}

/** Median submit-to-readback time of a 4-byte copy, ms (each Maya GPU call pays about this). */
async function gpuRoundTripMs(adapter: GPUAdapter): Promise<number> {
  const device = await adapter.requestDevice();
  try {
    const src = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_SRC });
    const dst = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const times: number[] = [];
    for (let i = 0; i < 7; i++) {
      const t = performance.now();
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(src, 0, dst, 0, 4);
      device.queue.submit([enc.finish()]);
      await dst.mapAsync(GPUMapMode.READ);
      dst.unmap();
      times.push(performance.now() - t);
    }
    return times.toSorted((a, b) => a - b)[3]!;
  } finally {
    device.destroy();
  }
}

export async function probeHardware(
  opts: { nativeUrl?: string; memoryBytes?: number; vramBytes?: number } = {},
): Promise<Hardware> {
  const nav = navigator as Navigator & {
    deviceMemory?: number;
    connection?: { downlink?: number };
  };
  const [native, adapter, est] = await Promise.all([
    detectNative(opts.nativeUrl),
    nav.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null),
    navigator.storage?.estimate().catch(() => undefined),
  ]);
  // deviceMemory is rounded down to a power of two and capped; a helper on this machine
  // reports the real amount.
  const local = native !== null && /^(localhost|127\.|\[::1\])/.test(new URL(native.url).hostname);
  const memoryBytes =
    opts.memoryBytes ?? (local ? native.memoryBytes : (nav.deviceMemory ?? 8) * GiB);
  let gpu: Hardware["gpu"] = null;
  if (adapter) {
    const info = adapter.info;
    const integrated = isIntegrated(info);
    gpu = {
      vendor: info.vendor,
      architecture: info.architecture,
      description: info.description,
      integrated,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      shaderF16: adapter.features.has("shader-f16"),
      vramBytes:
        opts.vramBytes ??
        estimateVramBytes(info, integrated, memoryBytes, adapter.limits.maxBufferSize),
      syncMs: await gpuRoundTripMs(adapter).catch(() => 4),
    };
  }
  return {
    cores: nav.hardwareConcurrency || 4,
    memoryBytes,
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
    memory64: memory64Supported(),
    gpu,
    storageQuota: est?.quota ?? 0,
    // Chrome caps this at 10 Mbit/s; planFor measures remote sources instead.
    downlink: (nav.connection?.downlink ?? 100) * 125_000,
    native,
  };
}

const downlinks = new Map<string, number>();

/** Bytes/s of parallel range reads from the biggest file, once per host; undefined for small repos. */
export async function measureDownlink(reader: Reader, host: string): Promise<number | undefined> {
  const known = downlinks.get(host);
  if (known) return known;
  const file = reader.files.reduce((b, f, i) => (f.size > reader.files[b]!.size ? i : b), 0);
  const size = reader.files[file]?.size ?? 0;
  if (size < 256 << 20) return undefined;
  // Expert-sized reads, far apart so they neither merge nor hit cached header ranges.
  const len = 4 << 20;
  const ranges = [0.3, 0.45, 0.6, 0.75].map((q) => ({
    file,
    offset: Math.floor((size * q) / 4096) * 4096,
    len,
  }));
  const t = performance.now();
  await reader.read(ranges, () => {});
  const bw = (ranges.length * len) / ((performance.now() - t) / 1000);
  downlinks.set(host, bw);
  return bw;
}

// ---------------------------------------------------------------- model profile

const textDecoder = new TextDecoder();

async function readJson<T>(reader: Reader, name: string): Promise<T | undefined> {
  const text = await readText(reader, name);
  return text === undefined ? undefined : (JSON.parse(text) as T);
}

/** Read one file whole (small files: configs, tokenizer, template). The repo root's copy wins. */
export async function readText(reader: Reader, name: string): Promise<string | undefined> {
  let i = reader.files.findIndex((f) => f.name === name);
  if (i < 0) i = reader.files.findIndex((f) => f.name.endsWith(`/${name}`));
  if (i < 0) return undefined;
  let out: Uint8Array | undefined;
  await reader.read([{ file: i, offset: 0, len: reader.files[i]!.size }], (_, b) => (out = b));
  return textDecoder.decode(out);
}

export { readJson };

/** Tables the engines read row by row (n-gram memories): neither resident nor streamed per token. */
const isRowTable = (name: string) =>
  /\.engram\.embed\.(weight|scale)$|ngram_embedding\.(shard_\d+\.)?weight$|engram_layer\.multi_head_embedding\.embedding\.weight$/.test(
    name,
  );

/** Vision towers and projectors of multimodal checkpoints: the engines run the text model only. */
const isVision = (name: string) =>
  /^(model\.)?(visual|vision_tower|vision_model|vit|multi_modal_projector|mm_projector|patch_merge_mlp|merger|perceive)\./.test(
    name,
  );

const isExpert = (name: string) =>
  /experts?\.|_exps\.|\.experts_|\.w13_|\.w2_weight/.test(name) &&
  !/shared|gate\.weight$|router|expert_output_norm|post_expert_norm/.test(name);

/** Tensor names, byte sizes and shapes of every safetensors file (headers only). */
async function safetensorsSizes(
  reader: Reader,
): Promise<Map<string, { size: number; shape: number[] }>> {
  const out = new Map<string, { size: number; shape: number[] }>();
  const shards = reader.files.flatMap((f, i) => (f.name.endsWith(".safetensors") ? [i] : []));
  const lens = new Map<number, number>();
  await reader.read(
    shards.map((file) => ({ file, offset: 0, len: 8 })),
    (k, b) =>
      lens.set(shards[k]!, Number(new DataView(b.buffer, b.byteOffset, 8).getBigUint64(0, true))),
  );
  await reader.read(
    shards.map((file) => ({ file, offset: 8, len: lens.get(file)! })),
    (_, b) => {
      for (const [name, t] of Object.entries(
        JSON.parse(textDecoder.decode(b)) as Record<
          string,
          { data_offsets?: [number, number]; shape?: number[] }
        >,
      )) {
        if (t.data_offsets)
          out.set(name, { size: t.data_offsets[1] - t.data_offsets[0], shape: t.shape ?? [] });
      }
    },
  );
  return out;
}

type Cfg = Record<string, unknown>;

export async function profileModel(reader: Reader): Promise<ModelProfile> {
  const gg = await readGguf(reader);
  const root = (await readJson<Cfg>(reader, "config.json")) ?? (gg ? ggufConfig(gg.meta) : {});
  const text = (root.text_config as Cfg | undefined) ?? root;
  const num = (...keys: string[]) => {
    for (const k of keys) {
      const v = text[k] ?? root[k];
      if (typeof v === "number") return v;
    }
    return 0;
  };
  const family = String(text.model_type ?? root.model_type ?? "unknown");
  const gen = (await readJson<Cfg>(reader, "generation_config.json")) ?? {};
  const totalBytes = reader.files.reduce(
    (s, f) => s + (/\.(safetensors|gguf)$/.test(f.name) ? f.size : 0),
    0,
  );
  let expertBytes = 0;
  let unread = 0;
  const experts = num("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts");
  if (gg) {
    for (const t of gg.tensors) if (isExpert(t.name)) expertBytes += t.size;
  } else {
    // By name, or by shape: fused expert tensors (Ergo's `up_proj`) stack the experts in dim 0.
    const fused = (name: string, shape: number[]) =>
      experts > 1 && shape.length === 3 && shape[0] === experts && !/shared|router|norm/.test(name);
    for (const [name, t] of await safetensorsSizes(reader)) {
      if (isExpert(name) || fused(name, t.shape)) expertBytes += t.size;
      else if (isRowTable(name) || isVision(name)) unread += t.size;
    }
  }
  const topK = num("num_experts_per_tok", "moe_topk", "top_k");
  const layers = num("num_hidden_layers", "n_layers");
  const kvHeads = num("num_key_value_heads") || num("num_attention_heads");
  const headDim = num("head_dim") || num("hidden_size") / Math.max(1, num("num_attention_heads"));
  const latent = num("kv_lora_rank")
    ? num("kv_lora_rank") + num("qk_rope_head_dim")
    : 2 * kvHeads * headDim;
  const eosRaw = gen.eos_token_id ?? root.eos_token_id ?? text.eos_token_id;
  return {
    family,
    supported: supportedFamilies.has(family),
    format: gg ? "gguf" : "safetensors",
    totalBytes,
    expertBytes,
    denseBytes: totalBytes - expertBytes - unread,
    experts,
    topK,
    layers,
    activeExpertBytes: experts > 0 ? (expertBytes * topK) / experts : 0,
    kvBytesPerToken: layers * latent * 4,
    maxContext: num("max_position_embeddings") || 32768,
    vocab: num("vocab_size"),
    sampling: {
      ...defaultSampling,
      ...(typeof gen.temperature === "number" && { temperature: gen.temperature }),
      ...(typeof gen.top_p === "number" && { topP: gen.top_p }),
      ...(typeof gen.top_k === "number" && { topK: gen.top_k }),
      ...(typeof gen.min_p === "number" && { minP: gen.min_p }),
      ...(typeof gen.repetition_penalty === "number" && {
        repetitionPenalty: gen.repetition_penalty,
      }),
    },
    eos: Array.isArray(eosRaw) ? (eosRaw as number[]) : typeof eosRaw === "number" ? [eosRaw] : [],
  };
}

// ---------------------------------------------------------------- estimates

/** Fraction of routed-expert reads a cache holding `frac` of all experts serves (usage is skewed). */
const hitRate = (frac: number) => (frac >= 1 ? 1 : Math.sqrt(Math.max(0, frac)));

export interface Preferences {
  /** Whether the caller can address this model in the connected helper's library. */
  nativeModel?: boolean;
  engine?: EngineKind;
  /** Where weights come from: affects streaming speed. */
  sourceKind?: "url" | "hf" | "idb" | "dir" | "files";
  maxCtx?: number;
  /** Explicit VRAM budget override for Maya (bytes). */
  gpuBytes?: number;
  /** Speeds measured before on this device, by engine. */
  measured?: Partial<Record<EngineKind, number>>;
}

/** Engine heap ceiling: the memory maximum less stack, tables and allocator slack. */
const wasm32Limit = 4 * GiB - 512 * 2 ** 20;
const wasm64Limit = 16 * GiB - 512 * 2 ** 20;

export function estimate(p: ModelProfile, hw: Hardware, prefs: Preferences = {}): Estimate[] {
  const srcBw = prefs.sourceKind === "url" || prefs.sourceKind === "hf" ? hw.downlink : 1.2e9;
  const ctx = Math.min(prefs.maxCtx ?? 8192, p.maxContext);
  const kv = p.kvBytesPerToken * ctx;
  const wasmLimit = hw.memory64 ? wasm64Limit : wasm32Limit;
  const ramBudget = Math.min(hw.memoryBytes * 0.7, wasmLimit);
  const threads = Math.max(1, Math.min(hw.cores - 1, 16));
  const cpuBw = Math.min(threads * 2.5e9, 25e9) * 0.6;
  const out: Estimate[] = [];

  {
    const reasons: string[] = [];
    let feasible = p.supported && hw.crossOriginIsolated;
    if (!p.supported) reasons.push(`family ${p.family} is not supported`);
    if (!hw.crossOriginIsolated)
      reasons.push("page is not cross-origin isolated (no shared memory threads)");
    const cache = Math.max(0, ramBudget - p.denseBytes - kv);
    if (p.denseBytes + kv > ramBudget) {
      feasible = false;
      reasons.push(
        `dense weights and KV cache (${fmt(p.denseBytes + kv)}) exceed the wasm/RAM budget (${fmt(ramBudget)})`,
      );
    }
    const h = hitRate(p.expertBytes ? cache / p.expertBytes : 1);
    const t =
      (p.denseBytes + p.activeExpertBytes) / cpuBw + (p.activeExpertBytes * (1 - h)) / srcBw;
    reasons.push(
      `${threads} threads, ${fmt(Math.min(cache, p.expertBytes))} expert cache (${Math.round(h * 100)}% hits), streaming at ${fmt(srcBw)}/s`,
    );
    out.push({
      engine: "colibri",
      feasible,
      tokensPerSecond: feasible ? 1 / t : 0,
      measured: false,
      reasons,
    });
  }

  {
    const reasons: string[] = [];
    const g = hw.gpu;
    let feasible = p.supported && hw.crossOriginIsolated && g !== null;
    if (!g) reasons.push("no WebGPU adapter");
    let tps = 0;
    if (g) {
      // Effective weight bytes/s of the quantized matvec kernels, not peak memory bandwidth: a
      // Ryzen 4800HS iGPU on D3D12 measured 4 (IQ1/IQ2) to 22 (bf16) GB/s. Measured runs override.
      const gpuBw = g.integrated ? 12e9 : 300e9;
      const vram = prefs.gpuBytes !== undefined ? prefs.gpuBytes : g.vramBytes * 0.85;
      const denseOnGpu = Math.min(p.denseBytes, vram);
      const expertVram = Math.min(Math.max(0, vram - denseOnGpu), p.expertBytes);
      // An integrated GPU's buffers come out of system RAM, so they shrink the heap's budget.
      const ram = g.integrated
        ? Math.min(wasmLimit, hw.memoryBytes * 0.7 - denseOnGpu - expertVram)
        : ramBudget;
      const cache = Math.max(0, ram - (p.denseBytes - denseOnGpu) - kv);
      if (p.denseBytes - denseOnGpu + kv > ram) {
        feasible = false;
        reasons.push("dense weights fit neither VRAM nor RAM");
      }
      const hv = hitRate(p.expertBytes ? expertVram / p.expertBytes : 1);
      const hr = Math.max(hv, hitRate(p.expertBytes ? (expertVram + cache) / p.expertBytes : 1));
      // GPU round trips per layer with FFNs chained on the GPU (gpu.zig Chain): about 4.
      const calls = p.layers * 4;
      const t =
        denseOnGpu / gpuBw +
        (p.denseBytes - denseOnGpu) / cpuBw +
        (p.activeExpertBytes * hv) / gpuBw +
        (p.activeExpertBytes * (hr - hv)) / cpuBw +
        (p.activeExpertBytes * (1 - hr)) / srcBw +
        (calls * g.syncMs) / 1000;
      tps = feasible ? 1 / t : 0;
      reasons.push(
        `${fmt(denseOnGpu)} dense + ${fmt(expertVram)} hot experts in VRAM (${Math.round(hv * 100)}% of expert reads), ${fmt(Math.min(cache, p.expertBytes - expertVram))} RAM tier, ${g.syncMs.toFixed(1)} ms per GPU sync`,
      );
    }
    out.push({ engine: "maya", feasible, tokensPerSecond: tps, measured: false, reasons });
  }

  {
    const n = hw.native;
    const reasons: string[] = [];
    let tps = 0;
    if (!n) reasons.push("native helper not running (start webfrontier-server)");
    else if (prefs.nativeModel === false)
      reasons.push("select a model from the helper's library to run it natively");
    else {
      const ram = n.memoryBytes * 0.8;
      const cache = Math.max(0, ram - p.denseBytes - kv);
      const h = hitRate(p.expertBytes ? cache / p.expertBytes : 1);
      const t =
        (p.denseBytes + p.activeExpertBytes) / n.bandwidth + (p.activeExpertBytes * (1 - h)) / 3e9;
      tps = p.supported && p.denseBytes + kv < ram ? 1 / t : 0;
      reasons.push(
        `${n.cores} cores, ${fmt(n.bandwidth)}/s memory, ${Math.round(h * 100)}% expert hits`,
      );
    }
    out.push({
      engine: "native",
      feasible: tps > 0,
      tokensPerSecond: tps,
      measured: false,
      reasons,
    });
  }

  for (const e of out) {
    const m = prefs.measured?.[e.engine];
    if (m && e.feasible) {
      e.tokensPerSecond = m;
      e.measured = true;
    }
  }
  return out;
}

/** Choose the engine (fastest feasible unless one is requested) and its settings. */
export function plan(p: ModelProfile, hw: Hardware, prefs: Preferences = {}): Plan {
  const estimates = estimate(p, hw, prefs);
  const best = estimates
    .filter((e) => e.feasible)
    .toSorted((a, b) => b.tokensPerSecond - a.tokensPerSecond)[0];
  const engine = prefs.engine ?? best?.engine ?? "colibri";
  const threads = Math.max(1, Math.min(hw.cores - 1, 16));
  const vram =
    engine === "maya" && hw.gpu
      ? Math.floor(
          Math.min(
            prefs.gpuBytes !== undefined ? prefs.gpuBytes : hw.gpu.vramBytes * 0.85,
            p.denseBytes + p.expertBytes,
          ),
        )
      : 0;
  const denseInRam = engine === "maya" ? Math.max(0, p.denseBytes - vram) : p.denseBytes;
  const expertsInRam = Math.max(0, p.expertBytes - Math.max(0, vram - p.denseBytes));
  const kvWanted = p.kvBytesPerToken * Math.min(prefs.maxCtx ?? 8192, p.maxContext);
  // memory64 once the heap would outgrow wasm32: dense weights, context or the expert cache.
  const wasm64 =
    engine !== "native" && hw.memory64 && denseInRam + kvWanted + expertsInRam > wasm32Limit;
  // An integrated GPU's buffers come out of the same RAM as the heap.
  const shared = engine === "maya" && hw.gpu?.integrated ? vram : 0;
  const ramBudget = Math.min(
    Math.max(0, hw.memoryBytes * 0.7 - shared),
    engine === "native" ? Infinity : wasm64 ? wasm64Limit : wasm32Limit,
  );
  // Context: what is left after weights, capped at the model's limit and a sane default.
  const freeForKv = Math.max(256 * 2 ** 20, ramBudget - denseInRam - 512 * 2 ** 20);
  const maxCtx = Math.max(
    512,
    Math.min(
      prefs.maxCtx ?? 8192,
      p.maxContext,
      Math.floor(freeForKv / 2 / Math.max(1, p.kvBytesPerToken)),
    ),
  );
  const expertCacheBytes =
    p.expertBytes === 0
      ? 0
      : Math.min(
          p.expertBytes,
          Math.max(
            256 * 2 ** 20,
            Math.floor(ramBudget - denseInRam - p.kvBytesPerToken * maxCtx - 256 * 2 ** 20),
          ),
        );
  return {
    engine,
    estimates,
    profile: p,
    hardware: hw,
    settings: {
      engine,
      threads,
      maxCtx,
      expertCacheBytes,
      gpuBytes: vram,
      wasm64,
      sampling: p.sampling,
    },
  };
}

export function fmt(bytes: number): string {
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (bytes >= 1000 && i < u.length - 1) {
    bytes /= 1000;
    i++;
  }
  return `${bytes.toFixed(bytes < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}

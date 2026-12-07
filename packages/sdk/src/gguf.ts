/**
 * GGUF checkpoints carry no config.json or tokenizer.json: their metadata holds both. This reads
 * the headers (metadata and tensor table) and turns them into what the router and the session
 * expect from a transformers checkpoint. The engine core does the same for its config.
 */
import type { Reader } from "./sources.ts";

export interface GgufTensor {
  name: string;
  file: number;
  size: number;
}

export interface Gguf {
  meta: Map<string, unknown>;
  tensors: GgufTensor[];
}

const decoder = new TextDecoder();
const cache = new WeakMap<Reader, Promise<Gguf | null>>();

/** The merged headers of a model's GGUF files (split files too), or null when it has none. */
export function readGguf(reader: Reader): Promise<Gguf | null> {
  let p = cache.get(reader);
  if (!p) {
    p = load(reader);
    cache.set(reader, p);
  }
  return p;
}

async function load(reader: Reader): Promise<Gguf | null> {
  const files = reader.files.flatMap((f, i) => (f.name.endsWith(".gguf") ? [i] : []));
  if (!files.length) return null;
  const out: Gguf = { meta: new Map(), tensors: [] };
  for (const file of files) {
    const size = reader.files[file]!.size;
    // The tokenizer makes headers several MB; read more until the header fits.
    for (let len = Math.min(size, 4 << 20); ; len = Math.min(size, len * 4)) {
      let bytes: Uint8Array = new Uint8Array();
      await reader.read([{ file, offset: 0, len }], (_, b) => (bytes = b));
      try {
        const h = parse(bytes, file, size);
        const arch = h.meta.get("general.architecture");
        if (arch === "clip" || arch === "dflash") break;
        for (const [k, v] of h.meta) if (!out.meta.has(k)) out.meta.set(k, v);
        out.tensors.push(...h.tensors);
        break;
      } catch (e) {
        if (!(e instanceof RangeError) || len === size) throw e;
      }
    }
  }
  return out;
}

/** Throws RangeError when `b` ends before the header does. */
export function parse(b: Uint8Array, file: number, fileSize: number): Gguf {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let p = 0;
  const step = <T>(n: number, x: T) => ((p += n), x);
  const u32 = () => step(4, v.getUint32(p, true));
  const u64 = () => step(8, Number(v.getBigUint64(p, true)));
  const str = () => {
    const n = u64();
    if (p + n > b.length) throw new RangeError("GGUF header continues");
    return step(n, decoder.decode(b.subarray(p, p + n)));
  };
  const value = (t: number): unknown => {
    switch (t) {
      case 0:
        return step(1, v.getUint8(p));
      case 1:
        return step(1, v.getInt8(p));
      case 2:
        return step(2, v.getUint16(p, true));
      case 3:
        return step(2, v.getInt16(p, true));
      case 4:
        return u32();
      case 5:
        return step(4, v.getInt32(p, true));
      case 6:
        return step(4, v.getFloat32(p, true));
      case 7:
        return step(1, v.getUint8(p) !== 0);
      case 8:
        return str();
      case 9: {
        const et = u32();
        return Array.from({ length: u64() }, () => value(et));
      }
      case 10:
        return u64();
      case 11:
        return step(8, Number(v.getBigInt64(p, true)));
      case 12:
        return step(8, v.getFloat64(p, true));
      default:
        throw new Error(`GGUF value type ${t}`);
    }
  };
  if (decoder.decode(b.subarray(0, 4)) !== "GGUF") throw new Error("not a GGUF file");
  p = 4;
  if (u32() < 2) throw new Error("GGUF version 1 is not supported");
  const nTensors = u64();
  const nKv = u64();
  const meta = new Map<string, unknown>();
  for (let i = 0; i < nKv; i++) {
    const k = str();
    meta.set(k, value(u32()));
  }
  const raw: { name: string; offset: number }[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const dims = u32();
    p += 8 * dims + 4; // shape, type
    raw.push({ name, offset: u64() });
  }
  if (p > b.length) throw new RangeError("GGUF header continues");
  const align = Number(meta.get("general.alignment") ?? 32);
  const start = Math.ceil(p / align) * align;
  // Tensors lie back to back (each padded to the alignment), so offsets give the sizes.
  const sorted = raw.toSorted((a, c) => a.offset - c.offset);
  const tensors = sorted.map((t, i) => ({
    name: t.name,
    file,
    size: (sorted[i + 1]?.offset ?? fileSize - start) - t.offset,
  }));
  return { meta, tensors };
}

/** config.json keys from the `{arch}.*` metadata (the subset the router reads). */
export function ggufConfig(meta: Map<string, unknown>): Record<string, unknown> {
  const arch = String(meta.get("general.architecture") ?? "unknown");
  const keys: [string, string][] = [
    ["block_count", "num_hidden_layers"],
    ["context_length", "max_position_embeddings"],
    ["embedding_length", "hidden_size"],
    ["expert_count", "num_experts"],
    ["expert_used_count", "num_experts_per_tok"],
    ["attention.head_count", "num_attention_heads"],
    ["attention.head_count_kv", "num_key_value_heads"],
    ["attention.key_length", "head_dim"],
    ["attention.kv_lora_rank", "kv_lora_rank"],
    ["rope.dimension_count", "qk_rope_head_dim"],
    ["vocab_size", "vocab_size"],
  ];
  const cfg: Record<string, unknown> = { model_type: arch };
  for (const [g, hf] of keys) {
    const v = meta.get(`${arch}.${g}`);
    if (typeof v === "number") cfg[hf] = v;
  }
  const tokens = meta.get("tokenizer.ggml.tokens");
  if (!cfg.vocab_size && Array.isArray(tokens)) cfg.vocab_size = tokens.length;
  const eos = meta.get("tokenizer.ggml.eos_token_id");
  if (typeof eos === "number") cfg.eos_token_id = eos;
  return cfg;
}

// llama.cpp's `tokenizer.ggml.pre` names and the split regexes of the tokenizers they stand for.
const preSplit: Record<string, string> = {
  qwen2:
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
  "llama-bpe":
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
};

/** A tokenizer.json equivalent for byte-level BPE vocabularies (`tokenizer.ggml.model` "gpt2"). */
export function ggufTokenizer(meta: Map<string, unknown>): Record<string, unknown> {
  const model = meta.get("tokenizer.ggml.model");
  if (model !== "gpt2")
    throw new Error(`GGUF tokenizer "${String(model)}" is not supported (only byte-level BPE)`);
  const tokens = meta.get("tokenizer.ggml.tokens") as string[];
  const types = (meta.get("tokenizer.ggml.token_type") as number[] | undefined) ?? [];
  // Control (3) and user-defined (4) tokens match as whole strings, like added tokens.
  const added = tokens.flatMap((content, id) =>
    types[id] === 3 || types[id] === 4
      ? [{ id, content, special: types[id] === 3, lstrip: false, rstrip: false }]
      : [],
  );
  const split = preSplit[String(meta.get("tokenizer.ggml.pre"))];
  return {
    model: {
      type: "BPE",
      vocab: Object.fromEntries(tokens.map((t, i) => [t, i])),
      merges: (meta.get("tokenizer.ggml.merges") as string[] | undefined) ?? [],
    },
    added_tokens: added,
    normalizer: null,
    pre_tokenizer: split
      ? {
          type: "Sequence",
          pretokenizers: [
            { type: "Split", pattern: { Regex: split }, behavior: "Isolated", invert: false },
            { type: "ByteLevel", add_prefix_space: false, use_regex: false },
          ],
        }
      : { type: "ByteLevel", add_prefix_space: false, use_regex: true },
    decoder: { type: "ByteLevel" },
  };
}

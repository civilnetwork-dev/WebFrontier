// A GGUF-only checkpoint (tools/oracle/out/models/qwen3_moe_gguf, written by
// webfrontier_oracle.gguf_fixture) profiles and tokenizes like its safetensors twin.
import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { Engine, decodeReadReqs, engineImports } from "../src/abi.ts";
import { ggufTokenizer, parse, readGguf } from "../src/gguf.ts";
import { profileModel } from "../src/router.ts";
import type { Reader } from "../src/sources.ts";
import { Tokenizer } from "../src/tokenizer.ts";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const models = join(root, "tools/oracle/out/models/");
const wasmPath = join(root, "packages/sdk/wasm/colibri-wasm32.wasm");

function dirReader(dir: string): Reader {
  const names = readdirSync(dir).toSorted();
  const data = names.map((n) => readFileSync(join(dir, n)));
  return {
    files: names.map((name) => ({ name, size: statSync(join(dir, name)).size })),
    origin: dir,
    async read(ranges, sink) {
      ranges.forEach((r, i) => sink(i, data[r.file]!.subarray(r.offset, r.offset + r.len)));
    },
  };
}

test("GGUF metadata profiles like config.json", async () => {
  const gguf = await profileModel(dirReader(join(models, "qwen3_moe_gguf")));
  const st = await profileModel(dirReader(join(models, "qwen3_moe")));
  assert.equal(gguf.format, "gguf");
  assert.equal(gguf.family, "qwen3moe");
  assert.ok(gguf.supported);
  for (const k of ["layers", "experts", "topK", "maxContext", "vocab", "kvBytesPerToken"] as const)
    assert.equal(gguf[k], st[k], k);
  // Same f32 tensors, so the same expert bytes (the safetensors side stores them per expert).
  assert.equal(gguf.expertBytes, st.expertBytes);
});

test("the GGUF tokenizer encodes like tokenizer.json", async () => {
  const gg = (await readGguf(dirReader(join(models, "qwen3_moe_gguf"))))!;
  const fromGguf = new Tokenizer(ggufTokenizer(gg.meta));
  const fromJson = new Tokenizer(
    JSON.parse(readFileSync(join(models, "qwen3_moe", "tokenizer.json"), "utf8")) as Record<
      string,
      unknown
    >,
  );
  for (const text of ["Hello, world!", "  two  spaces\nand a newline", "x = f(1) + 42;"])
    assert.deepEqual(fromGguf.encode(text), fromJson.encode(text), text);
  assert.equal(fromGguf.decode(fromGguf.encode("round trip")), "round trip");
});

test("a cut-off header asks for more bytes", () => {
  const bytes = readFileSync(join(models, "qwen3_moe_gguf", "qwen3_moe-F32.gguf"));
  // RangeError makes readGguf read a longer prefix and try again.
  for (const n of [8, 100, 2000])
    assert.throws(() => parse(bytes.subarray(0, n), 0, bytes.length), RangeError);
});

/** Build a tiny valid F32 GGUF buffer for testing real llama.cpp tensor names & metadata. */
function makeGguf(
  kv: [string, "str" | "u32" | "f32", string | number][],
  tensors: [string, number[]][],
): Uint8Array {
  const enc = new TextEncoder();
  const chunks: Uint8Array[] = [];
  const pushU32 = (x: number) => {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, x, true);
    chunks.push(new Uint8Array(b));
  };
  const pushU64 = (x: number) => {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigUint64(0, BigInt(x), true);
    chunks.push(new Uint8Array(b));
  };
  const pushF32 = (x: number) => {
    const b = new ArrayBuffer(4);
    new DataView(b).setFloat32(0, x, true);
    chunks.push(new Uint8Array(b));
  };
  const pushStr = (s: string) => {
    const b = enc.encode(s);
    pushU64(b.length);
    chunks.push(b);
  };
  chunks.push(enc.encode("GGUF"));
  pushU32(3);
  pushU64(tensors.length);
  pushU64(kv.length);
  for (const [k, ty, v] of kv) {
    pushStr(k);
    if (ty === "str") {
      pushU32(8);
      pushStr(v as string);
    } else if (ty === "u32") {
      pushU32(4);
      pushU32(v as number);
    } else {
      pushU32(6);
      pushF32(v as number);
    }
  }
  let off = 0;
  for (const [name, dims] of tensors) {
    pushStr(name);
    pushU32(dims.length);
    let n = 1;
    for (const d of dims) {
      pushU64(d);
      n *= d;
    }
    pushU32(0); // F32
    pushU64(off);
    off += Math.ceil((n * 4) / 32) * 32;
  }
  const hdrLen = chunks.reduce((s, c) => s + c.length, 0);
  const start = Math.ceil(hdrLen / 32) * 32;
  const out = new Uint8Array(start + off);
  let p = 0;
  for (const c of chunks) {
    out.set(c, p);
    p += c.length;
  }
  return out;
}

test("qwen35 DeltaNet GGUF with tied embeddings loads in wasm and missing tensors name themselves", async () => {
  const hidden = 16;
  const vocab = 32;
  const nk = 2;
  const nv = 4;
  const dk = 4;
  const dv = 4;
  const convDim = 2 * nk * dk + nv * dv;
  const kv: [string, "str" | "u32" | "f32", string | number][] = [
    ["general.architecture", "str", "qwen35"],
    ["qwen35.block_count", "u32", 1],
    ["qwen35.context_length", "u32", 64],
    ["qwen35.embedding_length", "u32", hidden],
    ["qwen35.feed_forward_length", "u32", 32],
    ["qwen35.attention.head_count", "u32", 2],
    ["qwen35.attention.head_count_kv", "u32", 2],
    ["qwen35.attention.key_length", "u32", 8],
    ["qwen35.attention.layer_norm_rms_epsilon", "f32", 1e-6],
    ["qwen35.rope.freq_base", "f32", 10000],
    ["qwen35.rope.dimension_count", "u32", 4],
    ["qwen35.full_attention_interval", "u32", 4],
    ["qwen35.ssm.conv_kernel", "u32", 4],
    ["qwen35.ssm.state_size", "u32", dk],
    ["qwen35.ssm.group_count", "u32", nk],
    ["qwen35.ssm.time_step_rank", "u32", nv],
    ["qwen35.ssm.inner_size", "u32", nv * dv],
  ];
  // Tied embeddings (no output.weight) + llama.cpp DeltaNet + post_attention_norm names.
  const tensors: [string, number[]][] = [
    ["token_embd.weight", [hidden, vocab]],
    ["output_norm.weight", [hidden]],
    ["blk.0.attn_norm.weight", [hidden]],
    ["blk.0.post_attention_norm.weight", [hidden]],
    ["blk.0.attn_qkv.weight", [hidden, convDim]],
    ["blk.0.attn_gate.weight", [hidden, nv * dv]],
    ["blk.0.ssm_alpha.weight", [hidden, nv]],
    ["blk.0.ssm_beta.weight", [hidden, nv]],
    ["blk.0.ssm_out.weight", [nv * dv, hidden]],
    ["blk.0.ssm_conv1d.weight", [4, convDim]],
    ["blk.0.ssm_a", [nv]],
    ["blk.0.ssm_dt.bias", [nv]],
    ["blk.0.ssm_norm.weight", [dv]],
    ["blk.0.ffn_gate.weight", [hidden, 32]],
    ["blk.0.ffn_up.weight", [hidden, 32]],
    ["blk.0.ffn_down.weight", [32, hidden]],
  ];
  const run = async (bytes: Uint8Array) => {
    const module = await WebAssembly.compile(readFileSync(wasmPath));
    const memory = new WebAssembly.Memory({ initial: 256, maximum: 2048, shared: true });
    const instance = await WebAssembly.instantiate(
      module,
      engineImports(memory, {
        fileCount: () => 1,
        fileName: () => "qwen35.gguf",
        fileSize: () => bytes.length,
        read(at, n) {
          for (const r of decodeReadReqs(memory, at, n))
            new Uint8Array(memory.buffer, r.dst, r.len).set(
              bytes.subarray(r.offset, r.offset + r.len),
            );
          return 0;
        },
        log: () => {},
        now: () => performance.now(),
      }),
    );
    const engine = new Engine(instance, memory, false);
    engine.init({ maxCtx: 16, expertCacheBytes: 0, threads: 1 });
    engine.forward(1, 0);
    return engine.logits(vocab);
  };
  const logits = await run(makeGguf(kv, tensors));
  assert.equal(logits.length, vocab);
  // Drop one required tensor and verify wf_error surfaces its exact name.
  const broken = makeGguf(
    kv,
    tensors.filter(([name]) => name !== "blk.0.ssm_norm.weight"),
  );
  await assert.rejects(
    () => run(broken),
    /MissingTensor: missing tensor model\.layers\.0\.linear_attn\.norm\.weight/,
  );
});

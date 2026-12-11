// The router only offers the native helper for models in the helper's own library: a model
// opened from Hugging Face, a URL or the browser's storage has to run in a browser engine.
import assert from "node:assert/strict";
import { test } from "node:test";
import { catalog, supportedFamilies } from "../src/catalog.ts";
import {
  estimate,
  plan,
  profileModel,
  type Estimate,
  type Hardware,
  type ModelProfile,
} from "../src/router.ts";
import type { Reader } from "../src/sources.ts";
import type { EngineKind } from "../src/types.ts";

const GiB = 2 ** 30;
const profile: ModelProfile = {
  family: "qwen3_moe",
  supported: true,
  format: "safetensors",
  totalBytes: 61 * GiB,
  expertBytes: 57 * GiB,
  denseBytes: 4 * GiB,
  experts: 128,
  topK: 8,
  layers: 48,
  activeExpertBytes: 3.6 * GiB,
  kvBytesPerToken: 96 * 1024,
  maxContext: 32768,
  vocab: 151936,
  sampling: {
    temperature: 0.7,
    topP: 0.8,
    topK: 20,
    minP: 0,
    repetitionPenalty: 1,
    penaltyWindow: 64,
  },
  eos: [151645],
};
const hardware: Hardware = {
  cores: 16,
  memoryBytes: 64 * GiB,
  crossOriginIsolated: true,
  memory64: false,
  gpu: null,
  storageQuota: 500 * GiB,
  downlink: 10e6,
  native: {
    url: "http://127.0.0.1:7878",
    version: "0.1.0",
    cores: 16,
    memoryBytes: 64 * GiB,
    bandwidth: 60e9,
  },
};

test("a running helper wins for models in its library", () => {
  assert.equal(plan(profile, hardware, { nativeModel: true }).engine, "native");
});

test("models from elsewhere never route to the helper", () => {
  const p = plan(profile, hardware, { sourceKind: "hf", nativeModel: false });
  assert.notEqual(p.engine, "native");
  const native = p.estimates.find((e) => e.engine === "native");
  assert.equal(native?.feasible, false);
});

test("catalog replaces Hy4-preview with Hy4 and Hy4-flash and covers Qwen 3.8/4 and MiniMax", () => {
  assert.equal(
    catalog.some((c) => /Hy4-preview/i.test(c.repo)),
    false,
  );
  assert.ok(catalog.some((c) => c.id === "hy4" && c.repo === "tencent/Hy4"));
  assert.ok(catalog.some((c) => c.id === "hy4-flash" && c.repo === "tencent/Hy4-flash"));
  for (const fam of [
    "hy_v4_vl",
    "hy_v4_flash",
    "qwen4_moe",
    "qwen4_exp",
    "qwen3_5",
    "qwen3_5_moe_text",
    "minimax",
    "minimax_m2",
    "minimax_m3_vl",
  ]) {
    assert.ok(supportedFamilies.has(fam), `missing family ${fam}`);
  }
});

const of = (estimates: Estimate[], engine: EngineKind) =>
  estimates.find((e) => e.engine === engine)!;

test("Maya holds large Hy4/GLM weights in VRAM on wasm32 and honors gpuBytes overrides", () => {
  const large: ModelProfile = {
    ...profile,
    family: "glm5_next",
    totalBytes: 320 * GiB,
    denseBytes: 14 * GiB,
    expertBytes: 306 * GiB,
    layers: 60,
    experts: 256,
    topK: 8,
    kvBytesPerToken: 150 * 1024,
  };
  const hwGpu: Hardware = {
    ...hardware,
    native: null,
    gpu: {
      vendor: "nvidia",
      architecture: "blackwell",
      description: "NVIDIA GeForce RTX 5090",
      integrated: false,
      maxBufferSize: 4 * GiB,
      maxStorageBufferBindingSize: 4 * GiB,
      shaderF16: true,
      vramBytes: 24 * GiB,
      syncMs: 0.5,
    },
  };
  const p = plan(large, hwGpu, { sourceKind: "dir" });
  assert.equal(p.engine, "maya");
  assert.equal(of(p.estimates, "maya").rereadBytes, 0);
  // Colibri's 4 GiB heap cannot hold them: it loads all the same, and reads the rest per token.
  assert.equal(of(p.estimates, "colibri").feasible, true);
  assert.ok(of(p.estimates, "colibri").rereadBytes > 10 * GiB);
  // So does Maya with less VRAM, until gpuBytes is raised.
  const lowVram: Hardware = { ...hwGpu, gpu: { ...hwGpu.gpu!, vramBytes: 8 * GiB } };
  assert.ok(of(estimate(large, lowVram), "maya").rereadBytes > 4 * GiB);
  assert.equal(of(estimate(large, lowVram, { gpuBytes: 16 * GiB }), "maya").rereadBytes, 0);
});

/** tencent/Hy4 on a 24 GB laptop. */
const hy4: ModelProfile = {
  ...profile,
  family: "hy_v4_vl",
  totalBytes: 1546e9,
  expertBytes: 1488e9,
  denseBytes: 50e9,
  experts: 256,
  topK: 8,
  layers: 78,
  activeExpertBytes: 46.5e9,
  kvBytesPerToken: 180e3,
  maxContext: 262144,
};
const laptop: Hardware = { ...hardware, memoryBytes: 24 * GiB, memory64: true, native: null };

test("a MoE loads even when the weights outside its experts exceed memory", () => {
  const { settings: s, estimates } = plan(hy4, laptop, { sourceKind: "idb" });
  const e = of(estimates, "colibri");
  assert.equal(e.feasible, true);
  assert.equal(s.maxCtx, 8192);
  assert.ok(s.expertCacheBytes >= hy4.activeExpertBytes / hy4.layers, "one layer's experts");
  assert.ok(
    s.denseCacheBytes + s.expertCacheBytes + s.maxCtx * hy4.kvBytesPerToken < 15.5 * GiB,
    "the heap stays inside memory64's limit",
  );
  assert.equal(s.denseCacheBytes + e.rereadBytes, hy4.denseBytes);
  assert.ok(e.tokensPerSecond < 1 / 60, "over a minute per token, and the estimate says so");
  assert.match(e.reasons[0]!, /outside the experts .* every token reads it again/);

  const longer = plan(hy4, laptop, { maxCtx: 32768 }).settings;
  assert.equal(longer.maxCtx, 32768, "a context the caller asks for is kept");
  assert.ok(longer.denseCacheBytes < s.denseCacheBytes);

  const tiny = of(estimate(hy4, { ...laptop, memoryBytes: GiB }), "colibri");
  assert.equal(tiny.feasible, false);
  assert.match(tiny.reasons[0]!, /needs at least .* of RAM/);
});

test("the router shortens its own context before weights leave memory", () => {
  const { settings: s, estimates } = plan({ ...hy4, denseBytes: 14e9 }, laptop);
  assert.equal(s.denseCacheBytes, 0);
  assert.equal(of(estimates, "colibri").rereadBytes, 0);
  assert.ok(s.maxCtx >= 2048 && s.maxCtx < 8192);
});

const jsonBytes = (v: unknown) => new TextEncoder().encode(JSON.stringify(v));

/** A model of empty files: `files` maps a safetensors file to its tensors' byte sizes. */
function indexOnly(config: object, files: Record<string, Record<string, number>>): Reader {
  const heads = Object.entries(files).map(([name, tensors]) => {
    let at = 0;
    const json = jsonBytes(
      Object.fromEntries(
        Object.entries(tensors).map(([t, n]) => [
          t,
          { dtype: "U8", shape: [n], data_offsets: [at, (at += n)] },
        ]),
      ),
    );
    const head = new Uint8Array(8 + json.length);
    new DataView(head.buffer).setBigUint64(0, BigInt(json.length), true);
    head.set(json, 8);
    return { name, head, size: head.length + at };
  });
  const cfg = jsonBytes(config);
  const all = [...heads, { name: "config.json", head: cfg, size: cfg.length }];
  return {
    files: all.map(({ name, size }) => ({ name, size })),
    origin: "test",
    async read(ranges, sink) {
      ranges.forEach((r, i) => sink(i, all[r.file]!.head.slice(r.offset, r.offset + r.len)));
    },
  };
}

test("only weights the engines read for a token count as outside the experts", async () => {
  const config = {
    text_config: {
      model_type: "hy_v4_vl",
      num_hidden_layers: 2,
      n_routed_experts: 4,
      num_experts_per_tok: 2,
    },
  };
  const read = {
    "model.layers.1.self_attn.o_proj.weight": 10,
    "model.layers.1.mlp.shared_experts.up_proj.weight": 20,
    "model.norm.weight": 1,
  };
  const p = await profileModel(
    indexOnly(config, {
      "model.safetensors": {
        ...read,
        "lm_head.weight": 100,
        "model.embed_tokens.weight": 1000,
        "model.layers.1.mlp.experts.gate_up_proj": 400,
        "model.layers.2.mlp.experts.gate_up_proj": 5000, // an MTP layer past the last one
        "model.layers.2.eh_proj.weight": 5000,
        "model.dfly_layers.0.self_attn.q_proj.weight": 5000,
        "vit.layers.7.attn.weight": 5000,
        "vision.blocks.0.attn.wo.weight": 5000,
        "aligner.w1.weight": 5000,
      },
      "mtp.safetensors": { "layers.0.mlp.up_proj.weight": 5000 },
    }),
  );
  assert.equal(p.denseBytes, 131);
  assert.equal(p.expertBytes, 400);
  assert.equal(p.activeExpertBytes, 200);

  // Without a head of its own the model multiplies by the embeddings for every token.
  const tied = await profileModel(
    indexOnly(config, { "model.safetensors": { ...read, "model.embed_tokens.weight": 1000 } }),
  );
  assert.equal(tied.denseBytes, 1031);
});

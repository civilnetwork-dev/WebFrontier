// The router only offers the native helper for models in the helper's own library: a model
// opened from Hugging Face, a URL or the browser's storage has to run in a browser engine.
import assert from "node:assert/strict";
import { test } from "node:test";
import { catalog, supportedFamilies } from "../src/catalog.ts";
import { estimate, plan, type Hardware, type ModelProfile } from "../src/router.ts";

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

test("Maya fits large Hy4/GLM dense weights in VRAM on wasm32 and honors gpuBytes overrides", () => {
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
  assert.equal(p.estimates.find((e) => e.engine === "colibri")?.feasible, false);
  assert.equal(p.estimates.find((e) => e.engine === "maya")?.feasible, true);
  // Smaller default VRAM fails, then raising gpuBytes makes Maya feasible.
  const lowVram: Hardware = { ...hwGpu, gpu: { ...hwGpu.gpu!, vramBytes: 8 * GiB } };
  assert.equal(estimate(large, lowVram).find((e) => e.engine === "maya")?.feasible, false);
  assert.equal(
    estimate(large, lowVram, { gpuBytes: 16 * GiB }).find((e) => e.engine === "maya")?.feasible,
    true,
  );
});

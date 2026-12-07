// The Colibri WebAssembly engine on shared memory with worker_threads helpers, decoding the
// oracle prompt and matching transformers' logits (tools/oracle/out/models/qwen3_moe).
import assert from "node:assert/strict";
import { openSync, readSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { Worker } from "node:worker_threads";
import { Engine, decodeReadReqs, engineImports, uptr, type HostImports } from "../src/abi.ts";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const wasmPath = join(root, "packages/sdk/wasm/colibri-wasm32.wasm");
const modelDir = join(root, "tools/oracle/out/models/qwen3_moe");

function fsHost(memory: WebAssembly.Memory, dir: string): HostImports {
  const names = readdirSync(dir).toSorted();
  const fds = names.map((n) => openSync(join(dir, n), "r"));
  return {
    fileCount: () => names.length,
    fileName: (i) => names[i]!,
    fileSize: (i) => statSync(join(dir, names[i]!)).size,
    read(at, n) {
      for (const r of decodeReadReqs(memory, at, n)) {
        const got = readSync(
          fds[r.file]!,
          new Uint8Array(memory.buffer, r.dst, r.len),
          0,
          r.len,
          r.offset,
        );
        if (got !== r.len) return -1;
      }
      return 0;
    },
    log: (_l, m) => console.info(m),
    now: () => performance.now(),
  };
}

test("colibri wasm matches transformers with 3 helper threads", async () => {
  const module = await WebAssembly.compile(readFileSync(wasmPath));
  const memory = new WebAssembly.Memory({ initial: 1024, maximum: 65536, shared: true });
  const instance = await WebAssembly.instantiate(
    module,
    engineImports(memory, fsHost(memory, modelDir)),
  );
  const engine = new Engine(instance, memory, false);

  const helpers = engine.exports.wf_prepare_threads(3);
  const workers = Array.from({ length: helpers }, (_, id) => {
    const src = `
      const { workerData } = require("node:worker_threads");
      const noop = () => 0;
      const env = { memory: workerData.memory, host_file_count: noop, host_file_name: noop, host_file_size: () => 0n,
        host_read: () => -1, host_prefetch: noop, host_log: noop, host_now_ms: () => performance.now() };
      WebAssembly.instantiate(workerData.module, { env }).then((i) => i.exports.wf_worker_main(workerData.id));`;
    return new Worker(src, { eval: true, workerData: { module, memory, id } });
  });
  while (engine.exports.wf_threads_started() < helpers) await new Promise((r) => setTimeout(r, 5));
  engine.exports.wf_set_threads(helpers);

  try {
    engine.init({ maxCtx: 64, expertCacheBytes: 0, threads: helpers + 1 });
    const expect = JSON.parse(readFileSync(join(modelDir, "expect.json"), "utf8")) as {
      tokens: number[];
      vocab: number;
    };
    const raw = readFileSync(join(modelDir, "logits.f32"));
    const ref = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    assert.equal(engine.info().threads, helpers + 1);
    let worst = 0;
    expect.tokens.forEach((tok, pos) => {
      engine.forward(tok, pos);
      const got = engine.logits(expect.vocab);
      const want = ref.subarray(pos * expect.vocab, (pos + 1) * expect.vocab);
      const scale = Math.max(1e-3, ...want.map(Math.abs));
      for (let i = 0; i < expect.vocab; i++)
        worst = Math.max(worst, Math.abs(want[i]! - got[i]!) / scale);
    });
    assert.ok(worst < 2e-3, `worst relative error ${worst}`);
    assert.equal(engine.stats().tokens, expect.tokens.length);
  } finally {
    await Promise.all(workers.map((w) => w.terminate()));
  }
});

test("uptr and engineImports convert >2 GiB signed wasm32 pointers to unsigned offsets", () => {
  assert.equal(uptr(-1457566208), 2837401088);
  assert.equal(uptr(-2147483648), 2147483648);
  assert.equal(uptr(5_000_000_000n), 5_000_000_000);
  let gotRead = -1;
  let gotPrefetch = -1;
  const mem = new WebAssembly.Memory({ initial: 1 });
  const env = engineImports(mem, {
    fileCount: () => 0,
    fileName: () => "",
    fileSize: () => 0,
    read: (reqs) => {
      gotRead = reqs;
      return 0;
    },
    prefetch: (reqs) => {
      gotPrefetch = reqs;
    },
    log: () => {},
    now: () => 0,
  }).env as Record<string, (...args: number[]) => number | void>;
  env.host_read!(-1457566208, 1);
  env.host_prefetch!(-1457566208, 1);
  assert.equal(gotRead, 2837401088);
  assert.equal(gotPrefetch, 2837401088);
});

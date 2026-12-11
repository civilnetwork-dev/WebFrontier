/**
 * The native helper (webfrontier-server): the same engine core compiled natively, driven over
 * HTTP. Tokenization and templates stay in the browser, so results match the wasm engines.
 */
import type { Backend, EngineInfo, GenerateRequest, GenerateResult } from "./backend.ts";
import type { FileMeta, Settings } from "./types.ts";

export interface NativeModel {
  id: string;
  files: FileMeta[];
  /** An oracle test model (tools/oracle): random weights, so it only ever writes noise. */
  testFixture: boolean;
}

export async function listNativeModels(url: string): Promise<NativeModel[]> {
  const res = await fetch(`${url}/v1/models`);
  if (!res.ok) throw new Error(`native helper: ${res.status}`);
  return ((await res.json()) as { models: NativeModel[] }).models;
}

export async function openNative(url: string, model: string, settings: Settings): Promise<Backend> {
  const res = await fetch(`${url}/v1/engine/load`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model,
      max_ctx: settings.maxCtx,
      expert_cache_bytes: settings.expertCacheBytes,
      dense_cache_bytes: settings.denseCacheBytes,
      threads: settings.threads,
    }),
  });
  if (!res.ok) throw new Error(`native load: ${await res.text()}`);
  const info = (await res.json()) as EngineInfo;
  let ctl: AbortController | undefined;
  return {
    info,
    async generate(req: GenerateRequest, onToken) {
      ctl = new AbortController();
      const r = await fetch(`${url}/v1/engine/generate`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(req),
        signal: ctl.signal,
      });
      if (!r.ok || !r.body) throw new Error(`native generate: ${r.status}`);
      let done: GenerateResult | undefined;
      let buf = "";
      for await (const chunk of r.body.pipeThrough(new TextDecoderStream())) {
        buf += chunk;
        let nl: number;
        while ((nl = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, nl).replace(/^data: /, "");
          buf = buf.slice(nl + 2);
          const m = JSON.parse(line) as { id?: number } & Partial<GenerateResult>;
          if (m.id !== undefined) onToken(m.id);
          else done = m as GenerateResult;
        }
      }
      if (!done) throw new Error("native generate: stream ended early");
      return done;
    },
    abort() {
      void fetch(`${url}/v1/engine/abort`, { method: "POST" });
      ctl?.abort();
    },
    async reset() {
      await fetch(`${url}/v1/engine/reset`, { method: "POST" });
    },
    async usage() {
      const r = await fetch(`${url}/v1/engine/usage`);
      return r.ok ? new Uint32Array(await r.arrayBuffer()) : null;
    },
    close() {
      void fetch(`${url}/v1/engine/unload`, { method: "POST" });
    },
  };
}

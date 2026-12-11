/// <reference lib="webworker" />
/**
 * The host worker: serves the engine's blocking reads from the model source (and, for Maya,
 * its WebGPU work), writing straight into the engine's shared memory.
 */
import { decodeReadReqs, refreshBuffer, type ReadReq } from "./abi.ts";
import { op, serve } from "./mailbox.ts";
import { openReader, setHfToken } from "./sources.ts";
import { GpuExecutor } from "./gpu.ts";
import type { HostIn, HostOut } from "./protocol.ts";

const post = (m: HostOut) => postMessage(m);
const key = (r: ReadReq) => `${r.file}:${r.offset}:${r.len}`;

/** Copy into engine memory. This worker's view of the buffer can lag the engine's growth. */
function write(memory: WebAssembly.Memory, r: ReadReq, bytes: Uint8Array): void {
  if (r.dst + bytes.length > memory.buffer.byteLength) refreshBuffer(memory); // refreshes `buffer`
  if (r.dst + bytes.length > memory.buffer.byteLength)
    throw new Error(
      `read of ${bytes.length} bytes at ${r.dst} is past engine memory (${memory.buffer.byteLength} bytes)`,
    );
  new Uint8Array(memory.buffer, r.dst, bytes.length).set(bytes);
}

const asking: ((token: string | undefined) => void)[] = [];
setHfToken(
  () =>
    new Promise((resolve) => {
      asking.push(resolve);
      post({ type: "token" });
    }),
);

onmessage = async (e: MessageEvent<HostIn>) => {
  if (e.data.type === "token") {
    for (const answer of asking.splice(0)) answer(e.data.token);
    return;
  }
  const { source, memory, box, gpuBytes } = e.data;
  try {
    const reader = await openReader(source);
    const gpu = gpuBytes > 0 ? await GpuExecutor.create(memory, gpuBytes) : null;
    post({ type: "ready", files: reader.files, origin: reader.origin, gpu: gpu?.info ?? null });
    let total = 0;
    let lastPost = 0;
    const put = (r: ReadReq, bytes: Uint8Array) => write(memory, r, bytes);
    const pull = (reqs: ReadReq[], sink: (i: number, bytes: Uint8Array) => void) =>
      reader.read(reqs, (i, bytes) => {
        total += bytes.length;
        sink(i, bytes);
      });
    // Read-ahead by range: the engine guesses the next layer's experts while this one computes, and
    // names the next blocks of weights it left here (pager.zig). A read of the same range takes the
    // bytes; what no read took is dropped `keep` requests of its kind later: two layers for experts,
    // well past the four blocks asked for ahead for the rest.
    const guesses = { gen: 0, keep: 1 };
    const blocks = { gen: 0, keep: 8 };
    const ahead = new Map<
      string,
      { kind: typeof guesses; gen: number; bytes: Promise<Uint8Array> }
    >();
    await serve(box, async (code, a, b) => {
      switch (code) {
        case op.prefetch: {
          const all = decodeReadReqs(memory, a, b);
          const kind = all[0]?.onDemand ? guesses : blocks;
          const gen = ++kind.gen;
          for (const [k, v] of ahead) if (v.gen < v.kind.gen - v.kind.keep) ahead.delete(k);
          const reqs = all.filter((r) => !ahead.has(key(r)));
          const done = reqs.map(() => Promise.withResolvers<Uint8Array>());
          reqs.forEach((r, i) => {
            done[i]!.promise.catch(() => {}); // a failed guess is read again on demand
            ahead.set(key(r), { kind, gen, bytes: done[i]!.promise });
          });
          // Not awaited: the engine goes back to computing at once.
          void pull(reqs, (i, bytes) => done[i]!.resolve(bytes)).catch((why: unknown) =>
            done.forEach((d) => d.reject(why)),
          );
          return 0;
        }
        case op.read: {
          const reqs = decodeReadReqs(memory, a, b);
          const hits = reqs.map((r) => ahead.get(key(r)));
          for (const r of reqs) ahead.delete(key(r));
          const miss = reqs.filter((_, i) => !hits[i]);
          try {
            await Promise.all([
              pull(miss, (i, bytes) => put(miss[i]!, bytes)),
              ...reqs.map(async (r, i) => {
                const bytes = await hits[i]?.bytes.catch(() => null);
                if (bytes) put(r, bytes);
                else if (hits[i]) await pull([r], (_, got) => put(r, got));
              }),
            ]);
          } catch (err) {
            // The engine only sees -1; this is the reason its error message gets.
            post({ type: "error", message: err instanceof Error ? err.message : String(err) });
            throw err;
          }
          const n = reqs.reduce((s, r) => s + r.len, 0);
          if (performance.now() - lastPost > 100) {
            lastPost = performance.now();
            post({
              type: "read",
              bytes: n,
              totalBytes: total,
              file: reader.files[reqs[0]?.file ?? 0]?.name ?? "",
            });
          }
          return 0;
        }
        case op.gpuLoad: {
          if (!gpu) return 0;
          try {
            return await gpu.loadFromReader(reader, a, (bytes, file) => {
              total += bytes;
              if (performance.now() - lastPost > 100) {
                lastPost = performance.now();
                post({
                  type: "read",
                  bytes,
                  totalBytes: total,
                  file: reader.files[file]?.name ?? "",
                });
              }
            });
          } catch (err) {
            post({ type: "error", message: err instanceof Error ? err.message : String(err) });
            throw err;
          }
        }
        default:
          if (!gpu) return -1;
          return gpu.handle(code, a, b);
      }
    });
  } catch (err) {
    post({ type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};

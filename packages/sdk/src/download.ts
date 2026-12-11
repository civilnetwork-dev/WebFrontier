/**
 * Downloading a model for offline use, always visibly and only when the user asked: into
 * IndexedDB, into a folder the user picked (File System Access), or, in browsers without
 * that API and once the user allowed multiple automatic downloads, through the browser's own
 * downloads. Downloads resume where they stopped.
 */
import { authHeaders, openReader, signedFetch } from "./sources.ts";
import {
  getModel,
  hasChunk,
  idbChunkSize,
  makeRoom,
  putChunk,
  putModel,
  saveHandle,
  type StoredModel,
} from "./storage.ts";
import type { DownloadProgress, FileMeta, SourceDesc } from "./types.ts";

export type Destination =
  | { kind: "idb" }
  | { kind: "dir"; handle: FileSystemDirectoryHandle }
  /** The browser's download manager; `consent` records that the user allowed multiple automatic downloads. */
  | { kind: "browser"; consent: true };

export interface DownloadOptions {
  from: Extract<SourceDesc, { kind: "hf" | "url" }>;
  to: Destination;
  /** Id of the stored model (default: derived from the source). */
  id?: string;
  label?: string;
  signal?: AbortSignal;
  /** Same-origin service worker for tracked browser-managed downloads. */
  downloadWorkerUrl?: string;
  onProgress?: (p: DownloadProgress) => void;
}

export function modelId(src: Extract<SourceDesc, { kind: "hf" | "url" }>): string {
  return src.kind === "hf"
    ? `hf:${src.repo}@${src.revision ?? "main"}${src.include ? `:${src.include}` : ""}`
    : `url:${src.base}`;
}

/** Pick a folder: to save a model into (`readwrite`), or to open one from disk (`read`). Needs a user gesture. */
export async function pickFolder(
  mode: "read" | "readwrite" = "readwrite",
): Promise<FileSystemDirectoryHandle> {
  if (typeof showDirectoryPicker !== "function")
    throw new Error("This browser cannot open folders; use IndexedDB or browser downloads.");
  return showDirectoryPicker({ id: "webfrontier-models", mode, startIn: "downloads" });
}

async function browserWorker(script: string): Promise<ServiceWorker> {
  const registration = await navigator.serviceWorker.register(script, {
    scope: "./model-transfer/",
  });
  const worker = registration.installing ?? registration.waiting ?? registration.active;
  if (!worker) throw new Error("Could not start the download worker");
  if (worker.state !== "activated")
    await new Promise<void>((resolve, reject) => {
      const check = () => {
        if (worker.state !== "activated" && worker.state !== "redundant") return;
        worker.removeEventListener("statechange", check);
        if (worker.state === "activated") resolve();
        else reject(new Error("Download worker could not activate"));
      };
      worker.addEventListener("statechange", check);
      check();
    });
  return worker;
}

async function saveWithBrowser(
  worker: ServiceWorker,
  file: FileMeta,
  url: string,
  signal: AbortSignal | undefined,
  progress: (n: number) => void,
): Promise<void> {
  const headers = await authHeaders(url);
  signal?.throwIfAborted();
  const channel = new MessageChannel();
  const abort = () => channel.port1.postMessage("abort");
  signal?.addEventListener("abort", abort, { once: true });
  try {
    await new Promise<void>((resolve, reject) => {
      channel.port1.addEventListener("message", ({ data }) => {
        if (data.path) {
          const a = document.createElement("a");
          a.href = data.path;
          a.download = file.name.replaceAll("/", "_");
          a.click();
        } else if (data.error) reject(new Error(data.error));
        else if (data.done) resolve();
        else progress(data.bytes);
      });
      // Unlike the onmessage setter, addEventListener does not start the port.
      channel.port1.start();
      worker.postMessage({ url, headers, size: file.size, name: file.name }, [channel.port2]);
    });
  } finally {
    signal?.removeEventListener("abort", abort);
    channel.port1.close();
  }
}

/** Stream `url` from byte `start`, handing each chunk to `write`. */
async function stream(
  url: string,
  start: number,
  size: number,
  signal: AbortSignal | undefined,
  write: (b: Uint8Array<ArrayBuffer>) => Promise<void>,
): Promise<void> {
  const res = await signedFetch(url, {
    headers: start > 0 ? { range: `bytes=${start}-` } : {},
    ...(signal ? { signal } : {}),
  });
  if (!res.ok || !res.body) throw new Error(`${url}: ${res.status}`);
  if (start > 0 && res.status !== 206) throw new Error(`${url}: cannot resume (no range support)`);
  let bytes = start;
  for await (const chunk of res.body) {
    bytes += chunk.length;
    if (bytes > size) throw new Error(`${url}: file larger than expected`);
    await write(chunk);
  }
  if (bytes !== size) throw new Error(`${url}: incomplete file (${bytes} of ${size} bytes)`);
}

/**
 * A smoothed transfer rate in bytes/s: feed it the running byte count, it returns an EMA over
 * samples at least 500 ms apart (0 until the first sample). Time left = bytes left / rate.
 */
export function rateMeter(): (bytes: number) => number {
  let rate = 0;
  let sampledBytes = 0;
  let sampledAt = performance.now();
  return (bytes) => {
    const now = performance.now();
    const elapsed = now - sampledAt;
    if (elapsed >= 500) {
      const sample = ((bytes - sampledBytes) * 1000) / elapsed;
      rate = rate ? rate * 0.65 + sample * 0.35 : sample;
      sampledBytes = bytes;
      sampledAt = now;
    }
    return rate;
  };
}

export async function download(
  o: DownloadOptions,
): Promise<StoredModel | { files: FileMeta[]; destination: "Downloads folder" }> {
  const reader = await openReader(o.from);
  const files = reader.files;
  const total = files.reduce((s, f) => s + f.size, 0);
  const id = o.id ?? modelId(o.from);
  let filesDone = 0;
  let bytes = 0;
  let transferred = 0;
  const meter = rateMeter();
  let reportedAt = -Infinity;
  const report = (file: string, destination: string, force = false) => {
    const now = performance.now();
    if (!force && now - reportedAt < 200) return;
    const rate = meter(transferred);
    reportedAt = now;
    o.onProgress?.({
      file,
      destination,
      bytes,
      totalBytes: total,
      rate,
      etaSeconds: bytes === total ? 0 : rate > 0 ? (total - bytes) / rate : null,
      filesDone,
      filesTotal: files.length,
    });
  };

  if (o.to.kind === "browser") {
    // The browser shows each file in its downloads UI; once done, load them with a folder input.
    const worker =
      o.downloadWorkerUrl && navigator.serviceWorker
        ? await browserWorker(o.downloadWorkerUrl)
        : null;
    for (const [i, f] of files.entries()) {
      o.signal?.throwIfAborted();
      const url = reader.fileUrl!(i);
      if (worker) {
        const start = bytes;
        await saveWithBrowser(worker, f, url, o.signal, (n) => {
          bytes = transferred = start + n;
          report(f.name, "Downloads folder");
        });
        bytes = transferred = start + f.size;
      } else {
        const a = document.createElement("a");
        a.href = url + (o.from.kind === "hf" ? "?download=true" : "");
        a.download = f.name.replaceAll("/", "_");
        a.rel = "noopener";
        a.click();
        await new Promise((r) => setTimeout(r, 400));
      }
      filesDone++;
      report(f.name, "Downloads folder", true);
    }
    return { files, destination: "Downloads folder" };
  }

  const rec: StoredModel = (await getModel(id)) ?? {
    id,
    label: o.label ?? (o.from.kind === "hf" ? o.from.repo : o.from.base),
    from: o.from,
    files,
    bytes: total,
    location: o.to.kind,
    complete: false,
    createdAt: Date.now(),
  };
  if (o.to.kind === "dir") {
    rec.handleId = id;
    await saveHandle(id, o.to.handle);
  }
  rec.location = o.to.kind;
  rec.complete = false;
  await putModel(rec);

  const to = o.to;
  if (to.kind === "idb") await makeRoom(id, total);
  const destination = to.kind === "idb" ? "IndexedDB" : to.handle.name;
  const controller = new AbortController();
  const signal = o.signal ? AbortSignal.any([o.signal, controller.signal]) : controller.signal;
  const save = async (fi: number, f: FileMeta) => {
    signal.throwIfAborted();
    const advance = (n: number) => {
      bytes += n;
      transferred += n;
      report(f.name, destination);
    };
    if (to.kind === "idb") {
      const nChunks = Math.ceil(f.size / idbChunkSize);
      let c = 0;
      while (c < nChunks && (await hasChunk(id, fi, c))) c++;
      let parts: Uint8Array<ArrayBuffer>[] = [];
      let have = 0;
      const flush = async () => {
        await putChunk(id, fi, c++, new Blob(parts));
        parts = [];
        have = 0;
      };
      bytes += Math.min(f.size, c * idbChunkSize);
      if (c < nChunks) {
        await stream(reader.fileUrl!(fi), c * idbChunkSize, f.size, signal, async (b) => {
          let at = 0;
          while (at < b.length) {
            const n = Math.min(b.length - at, idbChunkSize - have);
            parts.push(b.subarray(at, at + n));
            have += n;
            at += n;
            if (have === idbChunkSize) await flush();
          }
          advance(b.length);
        });
        if (have > 0) await flush();
      }
    } else {
      let dir = to.handle;
      const segs = f.name.split("/");
      for (const s of segs.slice(0, -1)) dir = await dir.getDirectoryHandle(s, { create: true });
      const fh = await dir.getFileHandle(segs.at(-1)!, { create: true });
      const have = (await fh.getFile()).size;
      if (have > f.size) throw new Error(`${f.name} is larger than the source file`);
      bytes += have;
      if (have < f.size) {
        const w = await fh.createWritable({ keepExistingData: true });
        await w.seek(have);
        try {
          await stream(reader.fileUrl!(fi), have, f.size, signal, async (b) => {
            await w.write(b);
            advance(b.length);
          });
        } finally {
          await w.close();
        }
      }
    }
    filesDone++;
    report(f.name, destination, true);
  };
  let next = 0;
  const workers = Array.from({ length: Math.min(3, files.length) }, async () => {
    while (next < files.length) {
      const i = next++;
      await save(i, files[i]!);
    }
  });
  try {
    await Promise.all(workers);
  } catch (err) {
    controller.abort();
    await Promise.allSettled(workers);
    throw err;
  }
  rec.complete = true;
  await putModel(rec);
  return rec;
}

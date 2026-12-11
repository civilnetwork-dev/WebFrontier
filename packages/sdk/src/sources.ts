/**
 * Model sources: byte ranges over HTTP (a Hugging Face repo, a static host or the WebFrontier
 * server), IndexedDB, a folder on disk (File System Access) or files from a folder input.
 * Every source lists its files with sizes and reads ranges; nothing touches localStorage.
 */
import { cacheRanges } from "./range-cache.ts";
import { chunkBlob, ensurePermission, getHandle, getModel, idbChunkSize } from "./storage.ts";
import type { FileMeta, SourceDesc } from "./types.ts";

export interface Range {
  file: number;
  offset: number;
  len: number;
  /** A routed expert or n-gram row, read only when tokens ask for it: the range cache drops these first. */
  onDemand?: boolean;
}

export interface Reader {
  /** Direct download URL, including the helper's files route when applicable. */
  fileUrl?(file: number): string;
  readonly files: FileMeta[];
  /** Read every range; `sink` gets each one's bytes as soon as they arrive. */
  read(ranges: Range[], sink: (index: number, bytes: Uint8Array) => void): Promise<void>;
  /** A short, human-readable description of where bytes come from. */
  readonly origin: string;
  /** The same files straight from the network, past the cache of streamed ranges. */
  readonly uncached?: Reader;
}

type TokenSource = () => Promise<string | undefined>;
let hfTokenSource: TokenSource | undefined;

/**
 * Read Hugging Face as a signed-in person: `source` is asked for an access token before each request
 * to huggingface.co, so it can refresh one that expires. Keep it cheap, and undefined when signed out.
 */
export function setHfToken(source: TokenSource | undefined): void {
  hfTokenSource = source;
}

/** The current access token. Without one, requests go out anonymously. */
export async function hfToken(): Promise<string | undefined> {
  return hfTokenSource?.().catch(() => undefined);
}

/** The sign-in header for `url`. Only huggingface.co gets it: its CDN links carry their own signature. */
export async function authHeaders(url: string): Promise<Record<string, string>> {
  const token = url.startsWith("https://huggingface.co/") ? await hfToken() : undefined;
  return token ? { authorization: `Bearer ${token}` } : {};
}

/** `fetch`, signed in to Hugging Face where that applies. */
export async function signedFetch(url: string, init: RequestInit = {}): Promise<Response> {
  const { authorization } = await authHeaders(url);
  if (authorization) {
    const headers = new Headers(init.headers);
    headers.set("authorization", authorization);
    const res = await fetch(url, { ...init, headers });
    // A revoked token is refused even for public files, which need none.
    if (res.status !== 401) return res;
  }
  return fetch(url, init);
}

/** Why a request failed: Hugging Face says it in a header, for gated models too. */
const refusal = (res: Response) =>
  `${res.status} ${res.headers.get("x-error-message") ?? res.statusText}`.trim();

/** Files a model needs: weights, configs, tokenizer and chat template. */
export function isModelFile(name: string): boolean {
  const base = name.split("/").pop() ?? name;
  return (
    /\.(safetensors|gguf)$/.test(base) ||
    /^(config|generation_config|tokenizer|tokenizer_config|special_tokens_map|model\.safetensors\.index|preprocessor_config)\.json$/.test(
      base,
    ) ||
    base === "chat_template.jinja"
  );
}

export async function openReader(src: SourceDesc): Promise<Reader> {
  switch (src.kind) {
    case "hf": {
      const rev = src.revision ?? "main";
      const files = await listHf(src.repo, rev, src.include);
      return cacheRanges(
        httpReader(
          `https://huggingface.co/${src.repo}/resolve/${rev}/`,
          files,
          false,
          `huggingface.co/${src.repo}`,
        ),
      );
    }
    case "url": {
      const base = src.base.endsWith("/") ? src.base : `${src.base}/`;
      if (src.files) return cacheRanges(httpReader(base, src.files, false, new URL(base).host));
      const res = await fetch(base, { headers: { accept: "application/json" } });
      if (!res.ok) throw new Error(`${base}: ${res.status}`);
      const listing = (await res.json()) as { files: FileMeta[]; batch?: boolean };
      return httpReader(
        listing.batch ? `${base}files/` : base,
        listing.files,
        listing.batch ?? false,
        new URL(base).host,
      );
    }
    case "idb":
      return idbReader(src.id);
    case "dir":
      return blobReader(await listDir(src.handle), `folder ${src.handle.name}`);
    case "files": {
      // webkitRelativePath is "<picked folder>/<path>"; drop the picked folder.
      const entries = src.files.map((f) => ({
        name: (f.webkitRelativePath || f.name).split("/").slice(1).join("/") || f.name,
        file: f,
      }));
      return blobReader(
        entries.filter((e) => isModelFile(e.name)),
        "selected files",
      );
    }
  }
}

/** Every model file of a Hugging Face repo with its size. `include` keeps the GGUF files whose name contains it. */
export async function listHf(
  repo: string,
  revision = "main",
  include?: string,
): Promise<FileMeta[]> {
  const out: FileMeta[] = [];
  let url: string | null =
    `https://huggingface.co/api/models/${repo}/tree/${revision}?recursive=true`;
  while (url) {
    const res: Response = await signedFetch(url);
    if (!res.ok) throw new Error(`huggingface.co/${repo}: ${refusal(res)}`);
    for (const e of (await res.json()) as {
      type: string;
      path: string;
      size: number;
      lfs?: { oid: string; size: number };
    }[]) {
      if (e.type === "file" && isModelFile(e.path))
        out.push({
          name: e.path,
          size: e.lfs?.size ?? e.size,
          ...(e.lfs && { sha256: e.lfs.oid }),
        });
    }
    url = /<([^>]+)>;\s*rel="next"/.exec(res.headers.get("link") ?? "")?.[1] ?? null;
  }
  const ggufs = out.filter((f) => f.name.endsWith(".gguf"));
  if (ggufs.length > 0 && !out.some((f) => f.name.endsWith(".safetensors"))) {
    // Skip auxiliary vision/draft GGUFs (mmproj, imatrix) when picking a weight file.
    const primary = ggufs.filter((f) => !/(^|\/)(mmproj|imatrix)/i.test(f.name));
    const candidates = primary.length > 0 ? primary : ggufs;
    // A GGUF repo holds many quantizations: keep one (the requested, else a 4-bit K-quant).
    const pick =
      include ??
      (candidates.find((f) => /Q4_K_M/i.test(f.name)) ?? candidates[0]!).name.replace(
        /-\d{5}-of-\d{5}\.gguf$|\.gguf$/,
        "",
      );
    return out.filter(
      (f) =>
        !f.name.endsWith(".gguf") ||
        (!/(^|\/)(mmproj|imatrix)/i.test(f.name) && f.name.includes(pick)),
    );
  }
  return out;
}

const maxSpan = 32 << 20;
const maxGap = 1 << 20;
const parallel = 8;

interface Span {
  file: number;
  start: number;
  end: number;
  parts: number[];
}

/** Merge nearby ranges of the same file into spans of at most `maxSpan` bytes. */
function coalesce(ranges: Range[]): Span[] {
  const order = ranges
    .map((_, i) => i)
    .toSorted((a, b) => ranges[a]!.file - ranges[b]!.file || ranges[a]!.offset - ranges[b]!.offset);
  const spans: Span[] = [];
  for (const i of order) {
    const r = ranges[i]!;
    if (!r.len) continue;
    const last = spans.at(-1);
    if (
      last &&
      last.file === r.file &&
      r.offset - last.end <= maxGap &&
      r.offset + r.len - last.start <= maxSpan
    ) {
      last.end = Math.max(last.end, r.offset + r.len);
      last.parts.push(i);
    } else spans.push({ file: r.file, start: r.offset, end: r.offset + r.len, parts: [i] });
  }
  return spans;
}

async function pool<T>(items: T[], n: number, f: (item: T) => Promise<void>): Promise<void> {
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(n, items.length) }, async () => {
      while (next < items.length) await f(items[next++]!);
    }),
  );
}

async function fetchRetry(url: string, init: RequestInit, tries = 4): Promise<Response> {
  for (let i = 0; ; i++) {
    try {
      const res = await signedFetch(url, init);
      // Only server trouble passes; a 4xx answers the same way again.
      if (res.ok || (res.status < 500 && res.status !== 429) || i === tries - 1) return res;
    } catch (e) {
      if (i === tries - 1) throw e;
    }
    await new Promise((r) => setTimeout(r, 250 * 2 ** i));
  }
}

function httpReader(base: string, files: FileMeta[], batch: boolean, origin: string): Reader {
  const urlOf = (f: number) => base + files[f]!.name.split("/").map(encodeURIComponent).join("/");
  // Hugging Face redirects every read to a signed CDN URL: going there directly saves a round
  // trip per layer of streamed experts. The signature expires, so a refusal goes back once. The
  // first read of a file asks where it is and the others wait for that answer: Hugging Face counts
  // each request against a limit, and a signed-in one costs a CORS preflight as well.
  const direct = new Map<number, Promise<string | undefined>>();
  const rangeFetch = async (file: number, init: RequestInit) => {
    const lead = direct.get(file);
    // No await without a lead: reads started together must see the one the first of them sets below.
    const cdn = lead && (await lead);
    if (cdn) {
      const res = await fetchRetry(cdn, init);
      if (res.ok) return res;
      if (direct.get(file) === lead) direct.delete(file);
    }
    const asked = fetchRetry(urlOf(file), init);
    if (!direct.has(file))
      direct.set(
        file,
        asked.then(
          (res) => {
            if (!res.ok) direct.delete(file);
            return res.ok && res.redirected ? res.url : undefined;
          },
          () => void direct.delete(file),
        ),
      );
    return asked;
  };
  return {
    files,
    origin,
    fileUrl: urlOf,
    async read(ranges, sink) {
      const spans = coalesce(ranges);
      if (!spans.length) return;
      if (batch) {
        // One request for every span: the server streams them back to back.
        const body = new BigUint64Array(spans.length * 3);
        spans.forEach((s, i) =>
          body.set([BigInt(s.file), BigInt(s.start), BigInt(s.end - s.start)], i * 3),
        );
        const res = await fetchRetry(`${base}../batch`, {
          method: "POST",
          body,
          headers: { "content-type": "application/octet-stream" },
        });
        if (!res.ok) throw new Error(`batch read: ${res.status}`);
        let i = 0;
        let at = 0;
        let pending: Uint8Array | undefined;
        if (!res.body) throw new Error("missing batch response body");
        for await (const chunk of res.body) {
          let offset = 0;
          while (offset < chunk.length) {
            const span = spans[i];
            if (!span) throw new Error("extra bytes in batch response");
            const size = span.end - span.start;
            const n = Math.min(size - at, chunk.length - offset);
            const part = chunk.subarray(offset, offset + n);
            if (at === 0 && n === size) deliver(span, part, ranges, sink);
            else {
              pending ??= new Uint8Array(size);
              pending.set(part, at);
              if (at + n === size) deliver(span, pending, ranges, sink);
            }
            offset += n;
            at += n;
            if (at === size) {
              i++;
              at = 0;
              pending = undefined;
            }
          }
        }
        if (i !== spans.length) throw new Error("short batch response");
        return;
      }
      // HTTP/2 multiplexes these over one connection; a layer's experts are often 16+ spans.
      await pool(spans, 16, async (s) => {
        const res = await rangeFetch(s.file, {
          headers: { range: `bytes=${s.start}-${s.end - 1}` },
        });
        if (!res.ok) throw new Error(`${urlOf(s.file)}: ${refusal(res)}`);
        if (
          res.status !== 206 &&
          !(res.status === 200 && s.start === 0 && s.end === files[s.file]!.size)
        )
          throw new Error(`${urlOf(s.file)}: range not honored (${res.status})`);
        deliver(s, new Uint8Array(await res.arrayBuffer()), ranges, sink);
      });
    },
  };
}

function deliver(
  s: Span,
  bytes: Uint8Array,
  ranges: Range[],
  sink: (i: number, b: Uint8Array) => void,
): void {
  if (bytes.length !== s.end - s.start)
    throw new Error(`short read: ${bytes.length} of ${s.end - s.start} bytes`);
  for (const i of s.parts) {
    const r = ranges[i]!;
    sink(i, bytes.subarray(r.offset - s.start, r.offset - s.start + r.len));
  }
}

async function listDir(
  dir: FileSystemDirectoryHandle,
  prefix = "",
): Promise<{ name: string; file: Blob }[]> {
  const out: { name: string; file: Blob }[] = [];
  for await (const [name, h] of dir.entries()) {
    const path = prefix + name;
    if (h.kind === "directory")
      out.push(...(await listDir(h as FileSystemDirectoryHandle, `${path}/`)));
    else if (isModelFile(path))
      out.push({ name: path, file: await (h as FileSystemFileHandle).getFile() });
  }
  return out.toSorted((a, b) => (a.name < b.name ? -1 : 1));
}

function blobReader(entries: { name: string; file: Blob }[], origin: string): Reader {
  return {
    files: entries.map((e) => ({ name: e.name, size: e.file.size })),
    origin,
    async read(ranges, sink) {
      await pool(
        ranges.map((r, i) => ({ r, i })),
        parallel,
        async ({ r, i }) =>
          sink(
            i,
            new Uint8Array(
              await entries[r.file]!.file.slice(r.offset, r.offset + r.len).arrayBuffer(),
            ),
          ),
      );
    },
  };
}

async function idbReader(id: string): Promise<Reader> {
  const rec = await getModel(id);
  if (!rec) throw new Error(`no stored model ${id}`);
  if (!rec.complete) throw new Error(`stored model ${id} is incomplete; resume its download first`);
  if (rec.location === "dir") {
    // Downloaded into a folder: the record only remembers the folder.
    const handle = await getHandle(rec.handleId ?? id);
    if (!handle) throw new Error(`the folder of stored model ${id} is gone; download it again`);
    if (!(await ensurePermission(handle, "read")))
      throw new Error(`no permission to read folder ${handle.name}`);
    return blobReader(await listDir(handle), `folder ${handle.name}`);
  }
  return {
    files: rec.files,
    origin: "IndexedDB",
    async read(ranges, sink) {
      await pool(
        ranges.map((r, i) => ({ r, i })),
        parallel,
        async ({ r, i }) => {
          const out = new Uint8Array(r.len);
          let at = 0;
          while (at < r.len) {
            const pos = r.offset + at;
            const c = Math.floor(pos / idbChunkSize);
            const blob = await chunkBlob(id, r.file, c);
            const from = pos - c * idbChunkSize;
            const n = Math.min(r.len - at, idbChunkSize - from);
            out.set(new Uint8Array(await blob.slice(from, from + n).arrayBuffer()), at);
            at += n;
          }
          sink(i, out);
        },
      );
    },
  };
}

/**
 * Persistent storage in IndexedDB: stored models (as 64 MiB Blob chunks), streamed ranges kept
 * between sessions (range-cache.ts), folder handles the user granted, per-device usage profiles
 * and settings. localStorage is never used: it holds a few MiB at most.
 */
import type { CachedRange, RangeStore } from "./range-cache.ts";
import type { FileMeta, SourceDesc } from "./types.ts";

export const idbChunkSize = 64 << 20;

export interface StoredModel {
  id: string;
  label: string;
  /** Where it was downloaded from (an HTTP source), for resuming. */
  from: SourceDesc;
  files: FileMeta[];
  bytes: number;
  /** Where the bytes live: this browser's IndexedDB or a folder on disk. */
  location: "idb" | "dir";
  /** For `dir`: the handle record holding the folder. */
  handleId?: string;
  complete: boolean;
  createdAt: number;
}

export interface UsageProfile {
  key: string;
  /** Routing counts per (layer, expert), summed over sessions. */
  usage: Uint32Array;
  /** Measured decode speed per engine. */
  tokensPerSecond: Partial<Record<"colibri" | "maya" | "native", number>>;
  updatedAt: number;
}

let dbp: Promise<IDBDatabase> | undefined;

function db(): Promise<IDBDatabase> {
  dbp ??= new Promise((resolve, reject) => {
    const r = indexedDB.open("webfrontier", 2);
    r.onupgradeneeded = (e) => {
      const d = r.result;
      if (e.oldVersion < 1) {
        d.createObjectStore("models", { keyPath: "id" });
        d.createObjectStore("chunks");
        d.createObjectStore("handles");
        d.createObjectStore("profiles", { keyPath: "key" });
        d.createObjectStore("settings");
      }
      // Version 2: streamed ranges (range-cache.ts), their data apart from size and last use.
      d.createObjectStore("ranges");
      d.createObjectStore("rangeMeta", { keyPath: "key" });
    };
    r.addEventListener("success", () => {
      // Another tab upgrading the database waits until every open connection closes.
      r.result.addEventListener("versionchange", () => {
        r.result.close();
        dbp = undefined;
      });
      resolve(r.result);
    });
    r.addEventListener("error", () => reject(r.error));
  });
  return dbp;
}

function done<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    r.addEventListener("success", () => resolve(r.result));
    r.addEventListener("error", () => reject(r.error));
  });
}

async function store(name: string, mode: IDBTransactionMode = "readonly"): Promise<IDBObjectStore> {
  return (await db()).transaction(name, mode).objectStore(name);
}

export async function getModel(id: string): Promise<StoredModel | undefined> {
  return done((await store("models")).get(id));
}

export async function listModels(): Promise<StoredModel[]> {
  return done((await store("models")).getAll());
}

export async function putModel(m: StoredModel): Promise<void> {
  await done((await store("models", "readwrite")).put(m));
}

/** Delete a stored model and its chunks (a folder on disk is left as it is). */
export async function deleteModel(id: string): Promise<void> {
  await done(
    (await store("chunks", "readwrite")).delete(IDBKeyRange.bound(`${id}/`, `${id}/\uffff`)),
  );
  await done((await store("models", "readwrite")).delete(id));
  blobs.clear();
}

const chunkKey = (id: string, file: number, chunk: number) =>
  `${id}/${file}/${String(chunk).padStart(6, "0")}`;
const blobs = new Map<string, Blob>();

export async function chunkBlob(id: string, file: number, chunk: number): Promise<Blob> {
  const k = chunkKey(id, file, chunk);
  let b = blobs.get(k);
  if (!b) {
    b = await done<Blob | undefined>((await store("chunks")).get(k));
    if (!b) throw new Error(`missing chunk ${k}`);
    if (blobs.size > 256) blobs.delete(blobs.keys().next().value!);
    blobs.set(k, b);
  }
  return b;
}

export async function putChunk(id: string, file: number, chunk: number, data: Blob): Promise<void> {
  await done((await store("chunks", "readwrite")).put(data, chunkKey(id, file, chunk)));
}

export async function hasChunk(id: string, file: number, chunk: number): Promise<boolean> {
  return (await done((await store("chunks")).count(chunkKey(id, file, chunk)))) > 0;
}

export async function saveHandle(id: string, handle: FileSystemDirectoryHandle): Promise<void> {
  await done((await store("handles", "readwrite")).put(handle, id));
}

export async function getHandle(id: string): Promise<FileSystemDirectoryHandle | undefined> {
  return done((await store("handles")).get(id));
}

/** Ask (again) for access to a remembered folder; needs a user gesture when not yet granted. */
export async function ensurePermission(
  handle: FileSystemDirectoryHandle,
  mode: "read" | "readwrite",
): Promise<boolean> {
  if ((await handle.queryPermission({ mode })) === "granted") return true;
  return (await handle.requestPermission({ mode })) === "granted";
}

export async function getProfile(key: string): Promise<UsageProfile | undefined> {
  return done((await store("profiles")).get(key));
}

export async function putProfile(p: UsageProfile): Promise<void> {
  await done((await store("profiles", "readwrite")).put(p));
}

/** Resolves once `t` has committed. */
function committed(t: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    t.addEventListener("complete", () => resolve());
    t.addEventListener("abort", () => reject(t.error));
    t.addEventListener("error", () => reject(t.error));
  });
}

/** Streamed ranges in IndexedDB, for range-cache.ts. */
export const rangeStore: RangeStore = {
  async list() {
    return done<CachedRange[]>((await store("rangeMeta")).getAll());
  },
  async get(key) {
    return done<Blob | undefined>((await store("ranges")).get(key));
  },
  async put(entries) {
    const t = (await db()).transaction(["ranges", "rangeMeta"], "readwrite");
    for (const { range, data } of entries) {
      t.objectStore("ranges").put(data, range.key);
      t.objectStore("rangeMeta").put(range);
    }
    await committed(t);
  },
  async touch(ranges) {
    const t = (await db()).transaction("rangeMeta", "readwrite");
    for (const r of ranges) t.objectStore("rangeMeta").put(r);
    await committed(t);
  },
  async delete(keys) {
    const t = (await db()).transaction(["ranges", "rangeMeta"], "readwrite");
    for (const k of keys) {
      t.objectStore("ranges").delete(k);
      t.objectStore("rangeMeta").delete(k);
    }
    await committed(t);
  },
  async budget(cached) {
    // Half of what this origin may still store; the browser's quota already follows free disk.
    const { quota = 0, usage = 0 } = await navigator.storage.estimate();
    return (quota - usage + cached) / 2;
  },
};

/** Forget every streamed range kept between sessions; they are fetched again when needed. */
export async function clearRangeCache(): Promise<void> {
  const t = (await db()).transaction(["ranges", "rangeMeta"], "readwrite");
  t.objectStore("ranges").clear();
  t.objectStore("rangeMeta").clear();
  await committed(t);
}

/** Drop the streamed ranges when the rest of stored model `id` would not fit beside them. */
export async function makeRoom(id: string, bytes: number): Promise<void> {
  const saved = await done(
    (await store("chunks")).count(IDBKeyRange.bound(`${id}/`, `${id}/\uffff`)),
  );
  const { quota = 0, usage = 0 } = await navigator.storage.estimate();
  if (quota - usage < bytes - saved * idbChunkSize) await clearRangeCache();
}

export interface StorageStatus {
  usage: number;
  quota: number;
  persisted: boolean;
  fileSystemAccess: boolean;
  /** Streamed ranges kept between sessions; part of `usage`. */
  rangeCacheBytes: number;
}

export async function storageStatus(): Promise<StorageStatus> {
  const est = await navigator.storage.estimate();
  return {
    usage: est.usage ?? 0,
    quota: est.quota ?? 0,
    persisted: await navigator.storage.persisted(),
    fileSystemAccess: typeof showDirectoryPicker === "function",
    rangeCacheBytes: (await rangeStore.list()).reduce((s, r) => s + r.len, 0),
  };
}

/** Ask the browser not to evict stored models under storage pressure. */
export function requestPersistence(): Promise<boolean> {
  return navigator.storage.persist();
}

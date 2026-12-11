/**
 * Streamed byte ranges kept between sessions, for files whose host publishes a content hash
 * (Hugging Face LFS): a range stored under its file's hash never goes stale. Past the budget the
 * least recently used ranges go first, and ranges every token may read again not at all. Any
 * failure here falls back to the network.
 */
import type { Reader } from "./sources.ts";
import { rangeStore } from "./storage.ts";

export interface CachedRange {
  /** `<sha256>:<offset>` */
  key: string;
  sha256: string;
  offset: number;
  len: number;
  /** Read by every session, unlike a routed expert or n-gram row: evicted last. */
  resident: boolean;
  /** When it was last read, ms since the epoch. */
  used: number;
}

/** Where the ranges live: IndexedDB (storage.ts), or memory in the tests. */
export interface RangeStore {
  list(): Promise<CachedRange[]>;
  get(key: string): Promise<Blob | undefined>;
  put(entries: { range: CachedRange; data: Blob }[]): Promise<void>;
  touch(ranges: CachedRange[]): Promise<void>;
  delete(keys: string[]): Promise<void>;
  /** Bytes the cache may hold, given what it holds now. */
  budget(cached: number): Promise<number>;
}

export interface FetchedRange {
  sha256: string;
  offset: number;
  bytes: Uint8Array;
  resident: boolean;
}

/** Smaller on-demand ranges (n-gram table rows, many per token) are not worth a record each. */
const minLen = 64 << 10;

/** Fetched bytes waiting to be stored; past this the disk is the slow side, so new ones are skipped. */
const maxPending = 256 << 20;

export class RangeCache {
  readonly #store: RangeStore;
  /** Per file hash, sorted by offset. */
  readonly #files = new Map<string, CachedRange[]>();
  readonly #byKey = new Map<string, CachedRange>();
  #bytes = 0;
  readonly #opened = Date.now();
  #pending = 0;
  #loaded: Promise<void> | undefined;
  #writes: Promise<void> = Promise.resolve();

  constructor(store: RangeStore) {
    this.#store = store;
  }

  /** Load the index, once. A browser that cannot (or is slow to) open the database streams on. */
  load(): Promise<void> {
    this.#loaded ??= Promise.race([
      this.#store.list().then((all) => all.forEach((r) => this.#add(r))),
      // Another tab still on an older version blocks the database until it closes.
      new Promise<void>((resolve) => setTimeout(resolve, 2000)),
    ]).catch(() => {});
    return this.#loaded;
  }

  /** A cached range holding [offset, offset + len), if any. */
  find(sha256: string, offset: number, len: number): CachedRange | undefined {
    const list = this.#files.get(sha256) ?? [];
    // Engines read the same slices again and again, so cached ranges hardly overlap: the few that
    // start last before `offset` are enough to check, and a miss only costs a fetch.
    for (let i = after(list, offset) - 1, n = 0; i >= 0 && n < 4; i--, n++) {
      const r = list[i]!;
      if (r.offset + r.len >= offset + len) return r;
    }
    return undefined;
  }

  /** Bytes [offset, offset + len) out of `r`; undefined, and `r` forgotten, if the store lost it. */
  async read(r: CachedRange, offset: number, len: number): Promise<Uint8Array | undefined> {
    try {
      const data = await this.#store.get(r.key);
      if (data?.size !== r.len) throw new Error(`lost ${r.key}`);
      const from = offset - r.offset;
      return new Uint8Array(await data.slice(from, from + len).arrayBuffer());
    } catch {
      this.#drop(r);
      this.#write(() => this.#store.delete([r.key]));
      return undefined;
    }
  }

  /** Note that `ranges` were just read, so eviction spares them. */
  touch(ranges: CachedRange[]): void {
    if (!ranges.length) return;
    const now = Date.now();
    for (const r of ranges) r.used = now;
    this.#write(() => this.#store.touch(ranges.filter((r) => this.#byKey.get(r.key) === r)));
  }

  /** Store fetched ranges, making room by evicting the least recently used. */
  put(entries: FetchedRange[]): void {
    const size = entries.reduce((s, e) => s + e.bytes.length, 0);
    // A single read may be larger (a whole embedding table): it still goes in alone.
    if (!size || (this.#pending && this.#pending + size > maxPending)) return;
    this.#pending += size;
    this.#write(async () => {
      try {
        const fresh = entries.filter((e) => !this.find(e.sha256, e.offset, e.bytes.length));
        const need = fresh.reduce((s, e) => s + e.bytes.length, 0);
        const budget = await this.#store.budget(this.#bytes);
        if (!need || need > budget) return;
        if (this.#bytes + need > budget) {
          // Down to 95% at once: evicting a little on every put would sort the index every time.
          let over = this.#bytes + need - budget * 0.95;
          const gone: CachedRange[] = [];
          // Resident ranges this session has read stay: past memory, every token reads them again in
          // the same order, and a cache that gives up the oldest of a cycle never hits.
          for (const r of [...this.#byKey.values()]
            .filter((c) => !c.resident || c.used < this.#opened)
            .toSorted((a, b) => Number(a.resident) - Number(b.resident) || a.used - b.used)) {
            if (over <= 0) break;
            over -= r.len;
            gone.push(r);
          }
          for (const r of gone) this.#drop(r);
          await this.#store.delete(gone.map((r) => r.key));
          if (this.#bytes + need > budget) return;
        }
        const used = Date.now();
        const records = fresh.map(({ sha256, offset, bytes, resident }) => ({
          range: { key: `${sha256}:${offset}`, sha256, offset, len: bytes.length, resident, used },
          data: new Blob([bytes as Uint8Array<ArrayBuffer>]),
        }));
        await this.#store.put(records);
        for (const { range } of records) this.#add(range);
      } finally {
        this.#pending -= size;
      }
    });
  }

  /** Resolves once every write so far has landed or failed. */
  settled(): Promise<void> {
    return this.#writes;
  }

  /** Writes run one at a time, each on the index the last one left; a failure only costs hits. */
  #write(f: () => Promise<void>): void {
    this.#writes = this.#writes.then(f).catch(() => {});
  }

  #add(r: CachedRange): void {
    const old = this.#byKey.get(r.key);
    if (old) this.#drop(old);
    let list = this.#files.get(r.sha256);
    if (!list) this.#files.set(r.sha256, (list = []));
    list.splice(after(list, r.offset), 0, r);
    this.#byKey.set(r.key, r);
    this.#bytes += r.len;
  }

  #drop(r: CachedRange): void {
    if (this.#byKey.get(r.key) !== r) return;
    this.#byKey.delete(r.key);
    const list = this.#files.get(r.sha256)!;
    list.splice(list.indexOf(r), 1);
    this.#bytes -= r.len;
  }
}

/** Index of the first range in `list` that starts after `offset`. */
function after(list: CachedRange[], offset: number): number {
  let lo = 0;
  let hi = list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid]!.offset > offset) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

let shared: RangeCache | undefined;

/** `reader` with the ranges of its hashed files kept between sessions; itself if it has none. */
export function cacheRanges(
  reader: Reader,
  cache: RangeCache = (shared ??= new RangeCache(rangeStore)),
): Reader {
  if (!reader.files.some((f) => f.sha256)) return reader;
  return {
    ...reader,
    uncached: reader,
    async read(ranges, sink) {
      await cache.load();
      const hash = (i: number) => {
        const r = ranges[i]!;
        return r.len >= (r.onDemand ? minLen : 1) ? reader.files[r.file]?.sha256 : undefined;
      };
      const hits: [number, CachedRange][] = [];
      const misses: number[] = [];
      ranges.forEach((r, i) => {
        const sha256 = hash(i);
        const hit = sha256 && cache.find(sha256, r.offset, r.len);
        if (hit) hits.push([i, hit]);
        else misses.push(i);
      });
      const fetch = async (wanted: number[]) => {
        if (!wanted.length) return;
        const got: FetchedRange[] = [];
        await reader.read(
          wanted.map((i) => ranges[i]!),
          (j, bytes) => {
            const i = wanted[j]!;
            const { offset, onDemand } = ranges[i]!;
            const sha256 = hash(i);
            if (sha256) got.push({ sha256, offset, bytes, resident: !onDemand });
            sink(i, bytes);
          },
        );
        cache.put(got);
      };
      const lost: number[] = [];
      await Promise.all([
        fetch(misses),
        ...hits.map(async ([i, hit]) => {
          const bytes = await cache.read(hit, ranges[i]!.offset, ranges[i]!.len);
          if (bytes) sink(i, bytes);
          else lost.push(i);
        }),
      ]);
      cache.touch(hits.flatMap(([i, hit]) => (lost.includes(i) ? [] : [hit])));
      await fetch(lost);
    },
  };
}

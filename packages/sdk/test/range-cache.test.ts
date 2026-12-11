// The cache of streamed ranges over an in-memory store: what reaches the network, what eviction
// spares, and that a failing store only costs fetches.
import assert from "node:assert/strict";
import { test } from "node:test";
import { RangeCache, cacheRanges, type CachedRange, type RangeStore } from "../src/range-cache.ts";
import type { Range, Reader } from "../src/sources.ts";

/** The smallest on-demand range worth a record. */
const unit = 64 << 10;

/** Bytes follow the hash, not the file's name or position. */
const content = (sha256: string | undefined, { offset, len }: Range) => {
  const seed = (sha256 ?? "-").charCodeAt(0) * 59;
  return Uint8Array.from({ length: len }, (_, k) => (seed + Math.floor((offset + k) / 251)) & 255);
};

/** A "network" of one file per hash, remembering what was asked of it, in units. */
function network(hashes: (string | undefined)[]) {
  const asked: string[] = [];
  const reader: Reader = {
    origin: "test",
    files: hashes.map((sha256, i) => ({
      name: `f${i}`,
      size: 99 * unit,
      ...(sha256 && { sha256 }),
    })),
    async read(ranges, sink) {
      for (const [i, r] of ranges.entries()) {
        asked.push(`${r.file}:${r.offset / unit}+${r.len / unit}`);
        sink(i, content(hashes[r.file], r));
      }
    },
  };
  return { reader, asked };
}

class MemoryStore implements RangeStore {
  data = new Map<string, Blob>();
  meta = new Map<string, CachedRange>();
  limit = Infinity;
  async list() {
    return structuredClone([...this.meta.values()]);
  }
  async get(key: string) {
    return this.data.get(key);
  }
  async put(entries: { range: CachedRange; data: Blob }[]) {
    for (const { range, data } of entries) {
      this.data.set(range.key, data);
      this.meta.set(range.key, { ...range });
    }
  }
  async touch(ranges: CachedRange[]) {
    for (const r of ranges) this.meta.set(r.key, { ...r });
  }
  async delete(keys: string[]) {
    for (const k of keys) {
      this.data.delete(k);
      this.meta.delete(k);
    }
  }
  async budget() {
    return this.limit;
  }
}

/** Read `ranges` in a new session over `store`, check every byte, and return what it fetched. */
async function session(store: RangeStore, hashes: (string | undefined)[], ranges: Range[]) {
  const { reader, asked } = network(hashes);
  const cache = new RangeCache(store);
  const got: Uint8Array[] = [];
  await cacheRanges(reader, cache).read(ranges, (i, bytes) => (got[i] = bytes));
  ranges.forEach((r, i) =>
    assert.equal(Buffer.compare(got[i]!, content(hashes[r.file], r)), 0, `range ${i}`),
  );
  await cache.settled();
  return asked;
}

const at = (file: number, start: number, n = 1, onDemand = false): Range => ({
  file,
  offset: start * unit,
  len: n * unit,
  ...(onDemand && { onDemand }),
});

/** One routed expert of file 0. */
const expert = (k: number) => at(0, 10 + k, 1, true);

const fail = async () => {
  throw new Error("no IndexedDB");
};

test("a later session reads cached ranges without the network", async () => {
  const store = new MemoryStore();
  const norm = { file: 0, offset: 20 * unit, len: 512 };
  const ranges = [at(0, 0, 2), at(1, 5), at(0, 9, 1, true), norm];
  assert.equal((await session(store, ["aa", "bb"], ranges)).length, 4);
  // The same files under other names and order, and a slice of a cached range.
  assert.deepEqual(await session(store, ["aa", "bb"], [norm]), []);
  assert.deepEqual(await session(store, ["bb", "aa"], [at(1, 9), at(0, 5), at(1, 1)]), []);
});

test("partly cached, unhashed and small on-demand ranges are fetched", async () => {
  const store = new MemoryStore();
  await session(store, ["aa"], [at(0, 0, 2)]);
  const small = { file: 0, offset: 0, len: 8, onDemand: true };
  assert.deepEqual(await session(store, ["aa", undefined], [at(0, 1, 2), small, at(1, 0)]), [
    "0:1+2",
    `0:0+${8 / unit}`,
    "1:0+1",
  ]);
  assert.equal(store.meta.size, 2);

  const { reader } = network([undefined]);
  assert.equal(cacheRanges(reader), reader, "nothing to cache: the reader itself");
  const hashed = network(["aa"]).reader;
  assert.equal(cacheRanges(hashed, new RangeCache(store)).uncached, hashed);
});

test("past its budget the cache drops the least recently used experts, then resident ranges", async (t) => {
  t.mock.timers.enable({ apis: ["Date"] });
  const store = new MemoryStore();
  const one = async (r: Range) => {
    t.mock.timers.tick(1);
    return session(store, ["aa"], [r]);
  };
  store.limit = 4.5 * unit;
  for (const r of [at(0, 0), expert(1), expert(2), expert(3)]) await one(r);
  assert.deepEqual(await one(expert(1)), [], "used again: now the most recent");
  await one(expert(4)); // 5 units: the oldest expert goes
  assert.deepEqual(
    [...store.meta.values()].map((r) => r.offset / unit).toSorted((a, b) => a - b),
    [0, 11, 13, 14],
  );
  assert.equal(store.data.size, store.meta.size);
  store.limit = unit;
  await one(expert(5));
  assert.deepEqual([...store.meta.keys()], [`aa:${15 * unit}`], "the budget shrank with the disk");
});

test("weights read again for every token hit as far as the budget goes", async () => {
  const store = new MemoryStore();
  store.limit = 3 * unit;
  const { reader, asked } = network(["aa"]);
  const cache = new RangeCache(store);
  const cached = cacheRanges(reader, cache);
  const token = async () => {
    asked.length = 0;
    for (const r of [at(0, 0), at(0, 1), expert(0), at(0, 2), at(0, 3), at(0, 4)]) {
      await cached.read([r], () => {});
      await cache.settled();
    }
    return asked.length;
  };
  assert.equal(await token(), 6);
  // Three of the five stay, rather than each evicting the one needed soonest; the expert made way.
  assert.equal(await token(), 3);
  assert.equal(await token(), 3);
});

test("a store that fails or loses data only costs a fetch", async () => {
  const store = new MemoryStore();
  await session(store, ["aa"], [at(0, 0), at(0, 1)]);
  store.data.delete(`aa:0`); // the browser dropped the data but not the record
  assert.deepEqual(await session(store, ["aa"], [at(0, 0), at(0, 1)]), ["0:0+1"]);
  assert.deepEqual(await session(store, ["aa"], [at(0, 0), at(0, 1)]), []);

  const broken = { list: fail, get: fail, put: fail, touch: fail, delete: fail, budget: fail };
  assert.deepEqual(await session(broken, ["aa"], [at(0, 0)]), ["0:0+1"]);
  const refusing = Object.assign(new MemoryStore(), { put: fail });
  assert.deepEqual(await session(refusing, ["aa"], [at(0, 0)]), ["0:0+1"]);
  const unreadable = Object.assign(new MemoryStore(), { get: fail });
  await session(unreadable, ["aa"], [at(0, 0)]);
  assert.deepEqual(await session(unreadable, ["aa"], [at(0, 0)]), ["0:0+1"]);
});

import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { openReader, setHfToken } from "../src/sources.ts";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
  setHfToken(undefined);
});

const repo = "org/model";
const resolve = `https://huggingface.co/${repo}/resolve/main/model.safetensors`;
const cdn = "https://cdn.example/model?signature=1";
const size = 64 << 20;

interface Call {
  url: string;
  authorization: string | null;
}

/** A Hugging Face that lists one file and redirects reads of it to a CDN. `revoked` tokens get a 401. */
function fakeHub(revoked?: string): Call[] {
  const calls: Call[] = [];
  globalThis.fetch = async (input, init) => {
    const url = String(input);
    const headers = new Headers(init?.headers);
    const authorization = headers.get("authorization");
    calls.push({ url, authorization });
    if (revoked && authorization === `Bearer ${revoked}`) return new Response("", { status: 401 });
    if (url.startsWith("https://huggingface.co/api/"))
      return Response.json([{ type: "file", path: "model.safetensors", size }]);
    const [start, end] = headers.get("range")!.match(/\d+/g)!.map(Number) as [number, number];
    const res = new Response(new Uint8Array(end - start + 1), { status: 206 });
    Object.defineProperty(res, "url", { value: cdn });
    Object.defineProperty(res, "redirected", { value: url === resolve });
    return res;
  };
  return calls;
}

// Far enough apart that each is a request of its own.
const ranges = [0, 8, 16, 24].map((mib) => ({ file: 0, offset: mib << 20, len: 16 }));

test("the token goes to huggingface.co, never to its CDN", async () => {
  const calls = fakeHub();
  setHfToken(async () => "secret");
  const reader = await openReader({ kind: "hf", repo });
  await reader.read(ranges, () => {});
  assert.deepEqual(
    calls.map((c) => [c.url === cdn ? "cdn" : "hub", c.authorization]),
    [
      ["hub", "Bearer secret"], // the listing
      ["hub", "Bearer secret"], // the first read learns the CDN link, the others wait for it
      ["cdn", null],
      ["cdn", null],
      ["cdn", null],
    ],
  );
});

test("other hosts never see the token", async () => {
  const calls = fakeHub();
  setHfToken(async () => "secret");
  const files = [{ name: "model.safetensors", size }];
  for (const base of ["https://huggingface.co.example/", "http://huggingface.co/", cdn])
    await (await openReader({ kind: "url", base, files })).read(ranges, () => {});
  assert.ok(calls.length >= 3);
  assert.ok(calls.every((c) => c.authorization === null));
});

test("a revoked token, or a failing token source, reads anonymously", async () => {
  const calls = fakeHub("revoked");
  for (const source of [async () => "revoked", () => Promise.reject(new Error("offline"))]) {
    calls.length = 0;
    setHfToken(source);
    let read = 0;
    const reader = await openReader({ kind: "hf", repo });
    await reader.read(ranges, () => read++);
    assert.equal(read, ranges.length);
    assert.equal(calls.at(-1)!.authorization, null);
  }
});

test("a refused read says why", async () => {
  fakeHub();
  const reader = await openReader({ kind: "hf", repo });
  globalThis.fetch = async () =>
    new Response("", { status: 403, headers: { "x-error-message": "Access is restricted." } });
  await assert.rejects(
    reader.read(ranges, () => {}),
    /403 Access is restricted\./,
  );
});

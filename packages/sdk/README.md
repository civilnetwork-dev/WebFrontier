# @webfrontier/sdk

Run frontier mixture-of-experts models locally in the browser. This package has no dependencies
and covers everything the WebFrontier UI does: sources, storage, downloads, the router, the
Colibri and Maya WebAssembly engines, the native helper, the tokenizer and chat templates.

The page must be cross-origin isolated (`Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp`), because the engines run on shared-memory threads.
Maya also needs WebGPU.

```ts
import { Session } from "@webfrontier/sdk";

const s = await Session.open({ source: { kind: "hf", repo: "Qwen/Qwen3-30B-A3B" } });
console.info(s.plan.engine, s.plan.estimates);
for await (const text of s.chat([{ role: "user", content: "Hi!" }], { maxTokens: 256 })) {
  output.append(text);
}
console.info(s.stats());
s.close();
```

## Sources

`source` is one of:

- `{ kind: "hf", repo, revision?, include? }`: a Hugging Face repository, read by HTTP range.
- `{ kind: "url", base, files? }`: any static host, or the WebFrontier server.
- `{ kind: "idb", id }`: a model kept in this browser's IndexedDB.
- `{ kind: "dir", handle }`: a folder the user picked (File System Access API).
- `{ kind: "files", files }`: files from a folder input, for browsers without that API.

`setHfToken(async () => token)` signs requests to huggingface.co in, for higher rate limits and gated
models. The SDK calls it before each of them, so it can refresh a token that expires; no other host
gets the token, and the SDK does not store it.

## Routing

`planFor(source)` profiles the model from its index and estimates tokens per second for Colibri,
Maya and the native helper on this machine. It returns the chosen engine and its settings
(threads, context, expert cache, VRAM budget, memory64). Pass `settings` to `Session.open` to
override any of them, for example `{ engine: "maya" }`.

## Keeping models

`download({ from, to })` copies a model into IndexedDB (`{ kind: "idb" }`), into a folder the user
picked (`{ kind: "dir", handle }` from `pickFolder()`), or to the browser's download manager
(`{ kind: "browser", consent: true }`, after the user allows multiple automatic downloads).
Interrupted downloads resume, and `onProgress` reports every file and byte.
`listModels`, `deleteModel`, `storageStatus` and `requestPersistence` manage what is stored.

Streaming keeps what it reads, too: ranges of files with a known SHA-256 (Hugging Face weights, or
`files` entries of a `url` source with `sha256`) stay in IndexedDB between sessions, up to half of
the free quota. The least recently used experts go first. `storageStatus().rangeCacheBytes` is
their size, `clearRangeCache()` drops them, and saving a model drops them when it needs the room.

## Native helper

`detectNative()` finds a running `webfrontier-server` and `listNativeModels(url)` lists its
models. The router weighs it like the browser engines. To run a model there, pass
`native: { url, model }` to `Session.open`.

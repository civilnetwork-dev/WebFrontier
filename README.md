# WebFrontier

Run frontier mixture-of-experts models locally, in a browser tab.

- **Colibri** (`engines/colibri`): a WebAssembly port of [Colibri](https://github.com/JustVugg/colibri).
  CPU SIMD on shared-memory threads. Weights outside the experts stay in memory as far as it goes; the rest and the routed experts stream
  in through an LRU cache.
- **Maya** (`engines/maya`): a WebAssembly and WebGPU port of [Project Maya](https://github.com/mw00/project-maya).
  The weights every token uses and the most-routed experts go to VRAM. The other experts are tiered into RAM and
  storage, and re-tiered as usage shifts.
- **Router** (`packages/sdk/src/router.ts`): estimates tokens per second for each engine on this
  machine and this model, picks the fastest, then picks its settings. Measured speeds replace the
  estimates.
- **Server** (`server/`): Rust (HTTP, hyper) and Zig (data plane and the native engine). It serves
  safetensors byte ranges and batched reads with low latency, hosts the UI, and runs the same engine
  core natively. The router treats it as a third engine.
- **SDK** (`packages/sdk`): a typed, zero-dependency TypeScript package with everything the UI does.
- **UI** (`packages/ui`): SolidJS 2, Vite, `vite-plugin-solid` and TanStack Solid Router, on its own
  design system modelled on a topographic survey map.

Weights come from a URL, a Hugging Face repository, this browser's IndexedDB (never
`localStorage`), a folder on disk (File System Access API), or the server. Downloads to disk start
only after the user picks a folder, or allows multiple automatic downloads, and every byte is shown
as it moves. Weights streamed from Hugging Face are kept in IndexedDB under their content hash, so
the next session reads them locally.

Supported families: Hy4 (`hy_v4`, `hy_v4_vl`), Hy4-flash (`hy_v4_flash`), Amazon Ergo (`ergo`),
Inkling 2 (`inkling2`, `inkling2_loop`), DeepSeek V4 (`deepseek_v4`), GLM-5.3 (`glm5_next`), GLM MoE
DSA (`glm_moe_dsa`), Qwen4 and Qwen3.8 Flash Next (`qwen4_moe`, `qwen4_exp`), Qwen3.5 to Qwen3.8
(`qwen3_5`, `qwen3_5_moe`), Qwen3 MoE (`qwen3_moe`), MiniMax M3 (`minimax_m3_vl`), MiniMax M2
(`minimax_m2`) and MiniMax Text-01 / M1 (`minimax`). Weight formats: bf16, f16, f32, FP8 (block and E8M0
scales), MXFP4, MXFP8, NVFP4, and the GGUF k-quants and i-quants.

## Layout

| Path                              | What                                                                                  |
| --------------------------------- | ------------------------------------------------------------------------------------- |
| `engines/core`                    | Zig engine core: formats, kernels, model families, expert cache, WebAssembly ABI      |
| `engines/colibri`, `engines/maya` | The two WebAssembly engine builds of the core                                         |
| `server/`                         | `webfrontier-server` (Rust) and its native library (`server/zig`)                     |
| `packages/sdk`                    | `@webfrontier/sdk`                                                                    |
| `packages/ui`                     | The web UI                                                                            |
| `tools/oracle`                    | Reference outputs from transformers and gguf-py, which the engine tests check against |
| `tools/c-quality.mjs`             | Formats and lints the upstream C, C++ and CUDA of Colibri and Maya                    |

## Requirements

Node 24+, pnpm 12, Zig 0.17.0-dev.1756+613c03321, Rust (edition 2024), and
[uv](https://docs.astral.sh/uv/) for the oracle and the C tooling. Browsers: a cross-origin
isolated page (the server and the Vite dev server send COOP/COEP); WebGPU for Maya.

## Use

```sh
pnpm install
pnpm build                 # wasm engines, SDK, UI
cargo run --release -p webfrontier-server -- --models path/to/models
```

Open http://127.0.0.1:7878. `--models` is a folder of model folders (safetensors or GGUF, with
`config.json` and `tokenizer.json`). `--ui` (default `packages/ui/dist`) and `--listen`
(default `127.0.0.1:7878`) are the other options. For UI work, run `pnpm dev` (Vite on
http://localhost:5173); the server stays optional.

### Hugging Face sign-in (optional)

Hugging Face limits anonymous requests more tightly and keeps gated models from them. Signing in on
the Models page puts an access token on every request to huggingface.co, in the browser engines and
in downloads. The token never goes to another host, and stays in encrypted cookies between visits.

1. Create an [OAuth app](https://huggingface.co/settings/applications/new) on Hugging Face.
2. Copy `packages/ui/.env.example` to `packages/ui/.env` and fill it in; it lists the scopes and
   redirect URLs the app needs.
3. Run `pnpm dev`. For the UI on http://127.0.0.1:7878, run `pnpm auth` beside the server instead.

## Check

| Command                       | Runs                                                                        |
| ----------------------------- | --------------------------------------------------------------------------- |
| `pnpm fmt` / `pnpm fmt:check` | oxfmt, `zig fmt`, rustfmt, clang-format on upstream C                       |
| `pnpm lint`                   | oxlint, Fallow, `cargo clippy -D warnings`, clang-tidy on upstream C        |
| `pnpm typecheck`              | TypeScript in every package                                                 |
| `pnpm test`                   | Zig engine tests against the oracle, SDK tests, Rust tests, C tooling tests |
| `pnpm check`                  | All of the above                                                            |

The engine tests compare logits with transformers and dequantisation with gguf-py, using the
fixtures in `tools/oracle/out`. Each module in `tools/oracle/webfrontier_oracle` regenerates
one kind, for example `uv run --project tools/oracle python -m webfrontier_oracle.tiny_models`.

### Upstream C, C++ and CUDA

`node tools/c-quality.mjs fmt | fmt-check | lint` checks out Colibri and Maya at the commits
pinned in the script into `third_party/`. clang-format and clang-tidy come from
`tools/c-quality/pyproject.toml`, pinned to the LLVM release Zig bundles. clang-tidy parses
against Zig's glibc and libc++ headers, so results do not depend on the host. Units that need an
SDK Zig does not ship (CUDA, Vulkan) are reported as skipped. Upstream's existing findings are in
`tools/c-quality/lint-baseline.json`, and lint fails only on new ones.

## License

Apache License 2.0. See `NOTICE` and `THIRD_PARTY_NOTICES.md` for the ported and bundled works.

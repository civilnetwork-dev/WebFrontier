# Product

<!-- impeccable:product-schema 1 -->

> Inferred from the build brief without an interview (the run was unattended). Every section below is an inference from that brief unless marked as stated by the user; confirm or correct it.

## Platform

web

## Stack

Stated by the user: SolidJS 2, Vite with `vite-plugin-solid`, TanStack Solid Router. The UI consumes `@webfrontier/sdk` (same monorepo) and has full feature parity with it.

## Users

Inferred: technically curious individuals and developers with a capable desktop or laptop who want to run large open-weight mixture-of-experts models (Hy4, Amazon Ergo, Inkling 2 Small, DeepSeek, Qwen, GLM) privately on their own machine, from a browser tab, without installing a runtime. They sit at their own desk, often with a long download or a long generation in progress, and they check how fast and how well the model runs.

## Product Purpose

WebFrontier runs frontier MoE models locally in the browser. It streams weights from a URL, Hugging Face, IndexedDB, or a folder on disk, picks the fastest engine for this machine and model, and shows exactly what it is doing with RAM, VRAM, disk, and network. Success: a person goes from "pick a model" to streaming tokens with no hidden step, and can always see where the bytes come from and go.

## Positioning

Two engines and a router: Colibri (CPU WebAssembly, SIMD and threads, expert cache in RAM) and Maya (WebAssembly with WebGPU offload and a VRAM expert tier), plus an optional native helper (a Rust and Zig server on localhost). A typed router estimates tokens per second for each and picks one, then picks its settings, and learns from measured speed.

## Operating Context

- A browser tab that must be cross-origin isolated (COOP/COEP) for shared-memory threads.
- Weights from: a raw URL, a Hugging Face repo, IndexedDB (never localStorage), a local folder through the File System Access API, or the native helper at `http://127.0.0.1:7878`.
- Downloads to disk only after the person explicitly allows multiple automatic downloads and chooses the save folder; every download is visible with progress and can resume.
- Long-running work: multi-gigabyte downloads, minute-long loads, streaming generation.

## Capabilities and Constraints

- Catalog of supported families and known models; any compatible Hugging Face repo or URL also works.
- Router plan: estimated tok/s per engine, chosen engine, threads, context, expert cache bytes, GPU bytes, sampling.
- Chat with streaming tokens, chat templates from the model, stop and reset, KV cache reuse across turns.
- Live stats: resident bytes, expert cache hits and misses, bytes streamed, GPU bytes, prefill and decode tok/s.
- Storage: models in IndexedDB and folders, quota, persistence request, delete, and the streamed parts kept between sessions.
- Native helper status: version, cores, memory, bandwidth, models it serves.
- Optional Hugging Face sign-in (better-auth, OAuth): its token goes on requests to huggingface.co, for higher rate limits and gated models. There are no WebFrontier accounts.
- Undecided: sharing, multi-user anything (none exists; do not imply it).

## Evidence on Hand

No benchmarks, testimonials, or customer claims exist. Numbers in the UI come only from the running engine, the router's estimate (labelled as an estimate), or the device probe. Never show invented speeds.

## Product Principles

1. Nothing hidden: every byte's source and destination, and every engine choice, is visible and explained.
2. Consent before disk: no file lands on the person's drive without an explicit, revocable choice.
3. Measured beats estimated: show estimates as estimates and replace them with measurements as soon as they exist.
4. The model's output is the work; the interface around it stays calm while numbers move.

## Accessibility & Inclusion

WCAG 2.2 AA. Live token streams and live counters must not flood screen readers (polite regions, throttled announcements). Respect `prefers-reduced-motion` and `prefers-color-scheme`. Full keyboard operation.

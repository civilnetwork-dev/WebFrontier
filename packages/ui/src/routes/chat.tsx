import {
  type NativeModel,
  type SamplingParams,
  catalog,
  defaultSampling,
  listNativeModels,
} from "@webfrontier/sdk";
import { Link, useNavigate } from "@tanstack/solid-router";
import { For, Match, Show, Switch, createEffect, createMemo, createSignal } from "solid-js";
import { type Phase, type Target, useApp } from "../app.tsx";
import { Reading, bytes, duration, engineName, percent, rate } from "../ui/bits.tsx";
import { IconReset, IconSend, IconStop } from "../ui/icons.tsx";
import { Terrain } from "../ui/terrain.tsx";

const phases: { id: Phase; label: string }[] = [
  { id: "compiling", label: "Compile the engine" },
  { id: "fetching-index", label: "Read the model index" },
  { id: "loading-weights", label: "Load the weights every token uses" },
  { id: "ready", label: "Ready" },
];

function Loading() {
  const app = useApp();
  const index = () => phases.findIndex((p) => p.id === app.phase());
  // Loading reads the weights every token uses, as far as memory goes; routed experts and the
  // rest stream later. The native helper reads from its own disk and reports nothing.
  const total = () => {
    const p = app.route();
    if (!p) return 0;
    const s = p.settings;
    if (s.engine === "native") return 0;
    return s.denseCacheBytes
      ? Math.min(p.profile.denseBytes, s.denseCacheBytes + s.gpuBytes)
      : p.profile.denseBytes;
  };
  const left = () => {
    const rest = total() - app.readBytes();
    return app.readRate() > 0 && rest > 0 ? rest / app.readRate() : null;
  };
  return (
    <div class="panel" style={{ "max-inline-size": "34rem" }}>
      <h2>Loading {app.loaded()?.label}</h2>
      <ol class="phases">
        <For each={phases}>
          {(p, i) => (
            <li data-state={i() < index() ? "done" : i() === index() ? "now" : "next"}>
              <svg width="10" height="10" aria-hidden="true">
                <circle
                  cx="5"
                  cy="5"
                  r="4"
                  fill={i() <= index() ? "currentColor" : "none"}
                  stroke="currentColor"
                  stroke-width="1.2"
                />
              </svg>
              {p.label}
            </li>
          )}
        </For>
      </ol>
      <Show when={total() > 0} fallback={<progress aria-label="Weights read" />}>
        <progress
          aria-label="Weights read"
          value={Math.min(app.readBytes(), total())}
          max={total()}
        />
      </Show>
      <p class="small">
        <span class="stream num">{bytes(app.readBytes())}</span>
        <Show when={total() > 0}>
          {" "}
          <span class="muted">of</span> <span class="num">{bytes(total())}</span>
        </Show>{" "}
        <span class="muted">
          read from {app.loaded()?.source.kind === "idb" ? "this browser" : "the source"}
        </span>
        <Show when={left() !== null}>
          {" "}
          <span class="muted">·</span> <span class="num">{duration(left()!)}</span>{" "}
          <span class="muted">left at {bytes(app.readRate())}/s</span>
        </Show>
      </p>
    </div>
  );
}

/** The idle sheet: what can run here, one click from a plan. */
function StartSheet() {
  const app = useApp();
  const navigate = useNavigate();
  const [natives, setNatives] = createSignal<NativeModel[]>([]);
  createEffect(
    () => app.native()?.url,
    (url) => {
      // Test fixtures have random weights: they belong on the Models page, not here.
      if (url)
        listNativeModels(url).then(
          (list) => setNatives(list.filter((m) => !m.testFixture)),
          () => setNatives([]),
        );
    },
  );
  const plan = (t: Target) => {
    void app.choose(t);
    void navigate({ to: "/models" });
  };
  const nativeTarget = (m: NativeModel): Target => {
    const source = {
      kind: "url" as const,
      base: `${app.nativeUrl()}/v1/models/${encodeURIComponent(m.id)}/`,
    };
    return {
      label: m.id,
      source,
      native: { url: app.nativeUrl(), model: m.id },
      downloadable: source,
    };
  };
  return (
    <div class="start">
      <div>
        <h2>Open a model to begin</h2>
        <p
          class="muted"
          style={{ "margin-block-start": "var(--space-2)", "max-inline-size": "60ch" }}
        >
          The router reads the model's index, estimates Colibri on the CPU, Maya on WebGPU and the
          native helper on this machine, and picks the fastest.
        </p>
      </div>
      <Show when={app.stored().some((m) => m.complete) || natives().length}>
        <section class="section" aria-labelledby="near-title">
          <h3 id="near-title">On this machine</h3>
          <ul class="catalog catalog-list">
            <For each={app.stored().filter((m) => m.complete)}>
              {(m) => (
                <li class="catalog-row">
                  <div>
                    <strong>{m.label}</strong>
                    <div class="facts">
                      <span class="mem num">{bytes(m.bytes)}</span>
                      <span class="muted">
                        {m.location === "idb" ? "Stored in this browser" : "Stored in a folder"}
                      </span>
                    </div>
                  </div>
                  <button
                    class="btn small"
                    type="button"
                    onClick={() => plan({ label: m.label, source: { kind: "idb", id: m.id } })}
                  >
                    Plan
                  </button>
                </li>
              )}
            </For>
            <For each={natives().slice(0, 3)}>
              {(m) => (
                <li class="catalog-row">
                  <div>
                    <strong>{m.id}</strong>
                    <div class="facts">
                      <span class="mem num">{bytes(m.files.reduce((t, f) => t + f.size, 0))}</span>
                      <span class="muted">Served by the native helper</span>
                    </div>
                  </div>
                  <button class="btn small" type="button" onClick={() => plan(nativeTarget(m))}>
                    Plan
                  </button>
                </li>
              )}
            </For>
          </ul>
          <Show when={natives().length > 3}>
            <Link to="/models" class="small">
              {natives().length - 3} more on the native helper
            </Link>
          </Show>
        </section>
      </Show>
      <section class="section" aria-labelledby="frontier-title">
        <h3 id="frontier-title">Frontier models</h3>
        <ul class="catalog catalog-list">
          <For each={catalog}>
            {(c) => (
              <li class="catalog-row">
                <div>
                  <strong>{c.label}</strong> <span class="small muted">{c.repo}</span>
                  <div class="facts num">
                    <span>{c.family}</span>
                    <span>{c.format}</span>
                  </div>
                </div>
                <button
                  class="btn small"
                  type="button"
                  onClick={() => {
                    const source = { kind: "hf" as const, repo: c.repo };
                    plan({ label: c.label, source, downloadable: source });
                  }}
                >
                  Plan
                </button>
              </li>
            )}
          </For>
        </ul>
      </section>
      <Link to="/models" class="btn">
        Other sources: URL, folder, Hugging Face repo
      </Link>
    </div>
  );
}

function Transcript() {
  const app = useApp();
  let list!: HTMLDivElement;
  const lastText = () => app.chat.turns.at(-1)?.text.length ?? 0;
  createEffect(
    lastText,
    () => {
      if (list.scrollHeight - list.scrollTop - list.clientHeight < 160)
        list.scrollTop = list.scrollHeight;
    },
    { defer: true },
  );
  const modelName = () => app.loaded()?.label ?? "Model";

  return (
    <div class="transcript" ref={list} aria-live="off">
      <Switch>
        <Match when={app.phase() === "idle"}>
          <StartSheet />
        </Match>
        <Match when={app.phase() === "failed"}>
          <div class="note error" role="alert">
            <strong>The model did not load.</strong> {app.loadError()}
            <div style={{ "margin-block-start": "var(--space-3)" }}>
              <button class="btn small" type="button" onClick={() => void app.load()}>
                Try again
              </button>
            </div>
          </div>
        </Match>
        <Match when={app.phase() !== "ready"}>
          <Loading />
        </Match>
        <Match when={app.chat.turns.length === 0}>
          <div class="empty">
            <strong>{modelName()} is ready</strong>
            <p>
              Everything runs on this machine. Ask anything; the readings and the terrain on the
              right update as it answers.
            </p>
          </div>
        </Match>
      </Switch>
      <For each={app.chat.turns}>
        {(t, i) => (
          <article class={["turn", t.role, { stopped: !!t.stopped }]}>
            <div class="who">{t.role === "user" ? "You" : modelName()}</div>
            <div>
              <div class="body">
                {t.text}
                <Show when={app.generating() && i() === app.chat.turns.length - 1}>
                  <span class="caret" aria-hidden="true" />
                </Show>
              </div>
              <Show when={t.role === "assistant" && (t.tokens !== undefined || t.stopped)}>
                <p class="meta">
                  <Show when={t.stopped}>
                    <span class="struck">{t.reason === "abort" ? "Stopped" : t.reason}</span>{" "}
                  </Show>
                  <Show when={t.tokens !== undefined}>
                    <span class="stream num">
                      {t.tokens} tokens at {rate(t.tokensPerSecond ?? 0)} tok/s
                    </span>
                    <span class="muted num"> · prompt {rate(t.prefillPerSecond ?? 0)} tok/s</span>
                  </Show>
                </p>
              </Show>
            </div>
          </article>
        )}
      </For>
    </div>
  );
}

function Composer() {
  const app = useApp();
  const [text, setText] = createSignal("");
  const ready = () => app.phase() === "ready" && !!app.session();
  const submit = (e: SubmitEvent) => {
    e.preventDefault();
    const t = text();
    if (!t.trim() || app.generating()) return;
    setText("");
    void app.send(t);
  };
  return (
    <div class="composer">
      <form onSubmit={submit}>
        <textarea
          aria-label="Message"
          placeholder={
            ready()
              ? "Message the model. Enter sends, Shift+Enter adds a line."
              : "Load a model to start"
          }
          disabled={!ready()}
          value={text()}
          onInput={(e) => setText(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <Show
          when={app.generating()}
          fallback={
            <button
              class="btn primary"
              type="submit"
              disabled={!ready() || !text().trim()}
              aria-label="Send"
            >
              <IconSend />
            </button>
          }
        >
          <button class="btn" type="button" onClick={() => app.stop()} aria-label="Stop generating">
            <IconStop />
          </button>
        </Show>
      </form>
      <div class="composer-foot">
        <span>
          <Show
            when={app.generating()}
            fallback={<>Runs locally, nothing leaves this machine except weight requests.</>}
          >
            <span class="stream num">
              {app.liveTokens()} tokens · {rate(app.liveRate())} tok/s
            </span>
          </Show>
        </span>
        <Show when={app.chat.turns.length && !app.generating()}>
          <button class="btn quiet small" type="button" onClick={() => void app.resetChat()}>
            <IconReset /> New conversation
          </button>
        </Show>
      </div>
    </div>
  );
}

function Sampling() {
  const app = useApp();
  const base = (): SamplingParams =>
    app.gen().sampling ?? app.session()?.settings.sampling ?? defaultSampling;
  const set = (k: keyof SamplingParams, v: number) =>
    app.setGen({ ...app.gen(), sampling: { ...base(), [k]: v } });
  const slider = (
    k: "temperature" | "topP" | "minP" | "repetitionPenalty",
    label: string,
    min: number,
    max: number,
    step: number,
  ) => (
    <label class="field">
      <span>
        {label} <span class="num muted">{base()[k].toFixed(2)}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={base()[k]}
        onInput={(e) => set(k, e.currentTarget.valueAsNumber)}
      />
    </label>
  );
  return (
    <details>
      <summary>Generation settings</summary>
      <div
        style={{ display: "grid", gap: "var(--space-3)", "margin-block-start": "var(--space-3)" }}
      >
        <label class="field">
          <span>System prompt</span>
          <textarea
            rows="3"
            value={app.gen().system}
            onChange={(e) => app.setGen({ ...app.gen(), system: e.currentTarget.value })}
          />
        </label>
        {slider("temperature", "Temperature", 0, 2, 0.05)}
        {slider("topP", "Top p", 0, 1, 0.01)}
        {slider("minP", "Min p", 0, 0.5, 0.01)}
        {slider("repetitionPenalty", "Repetition penalty", 1, 2, 0.01)}
        <div class="settings-grid" style={{ "grid-template-columns": "1fr 1fr" }}>
          <label class="field">
            <span>Top k</span>
            <input
              type="number"
              min="0"
              max="1000"
              value={base().topK}
              onChange={(e) => set("topK", e.currentTarget.valueAsNumber || 0)}
            />
          </label>
          <label class="field">
            <span>Max tokens</span>
            <input
              type="number"
              min="1"
              max="65536"
              value={app.gen().maxTokens}
              onChange={(e) =>
                app.setGen({ ...app.gen(), maxTokens: e.currentTarget.valueAsNumber || 1 })
              }
            />
          </label>
          <label class="field">
            <span>Seed</span>
            <input
              type="number"
              placeholder="random"
              value={base().seed ?? ""}
              onChange={(e) => {
                const { seed: _, ...rest } = base();
                const v = e.currentTarget.valueAsNumber;
                app.setGen({
                  ...app.gen(),
                  sampling: Number.isFinite(v) ? { ...rest, seed: v } : rest,
                });
              }}
            />
          </label>
        </div>
        <button
          class="btn small"
          type="button"
          onClick={() => app.setGen({ ...app.gen(), sampling: null })}
        >
          Use the model's defaults
        </button>
      </div>
    </details>
  );
}

function Collar() {
  const app = useApp();
  const s = () => app.session();
  const st = () => app.stats();
  const chosen = () => app.plan()?.estimates.find((e) => e.engine === s()?.settings.engine);
  const hits = () =>
    st() ? percent(st()!.expertHits, st()!.expertHits + st()!.expertMisses) : "–";
  return (
    <aside class="collar" aria-label="Model readings">
      <Show
        when={s()}
        fallback={
          <>
            <div class="sheet-title">
              <h2>This machine</h2>
              <p class="small muted">
                What the router plans with. A loaded model's readings replace these.
              </p>
            </div>
            <Show when={app.hardware()} fallback={<progress aria-label="Probing this device" />}>
              {(hw) => (
                <dl class="readings">
                  <Reading label="Threads">{hw().cores}</Reading>
                  <Reading label="Memory" job="mem">
                    {bytes(hw().memoryBytes)}
                  </Reading>
                  <Reading label="WebGPU" job={hw().gpu ? "ready" : "route"}>
                    <span style={{ "font-size": "var(--step-0)" }}>
                      {hw().gpu ? "Available" : "None"}
                    </span>
                  </Reading>
                  <Reading label="VRAM (est.)" job="mem">
                    {bytes(hw().gpu?.vramBytes ?? 0)}
                  </Reading>
                  <Reading
                    label="Threads shared"
                    job={hw().crossOriginIsolated ? "ready" : "route"}
                  >
                    <span style={{ "font-size": "var(--step-0)" }}>
                      {hw().crossOriginIsolated ? "Yes" : "Blocked"}
                    </span>
                  </Reading>
                  <Reading label="Native helper" job={app.native() ? "ready" : undefined}>
                    <span style={{ "font-size": "var(--step-0)" }}>
                      {app.native() ? "Online" : "Off"}
                    </span>
                  </Reading>
                </dl>
              )}
            </Show>
            <Terrain usage={null} experts={0} tokens={0} />
          </>
        }
      >
        {(sess) => (
          <>
            <div class="sheet-title">
              <h2>{app.loaded()?.label}</h2>
              <div class="plan-line">
                <span class="tag route">Router chose {engineName[sess().settings.engine]}</span>
                <Show when={chosen()}>
                  {(e) => (
                    <span class="muted num">
                      {e().measured ? "measured" : "estimated"} {rate(e().tokensPerSecond)} tok/s
                    </span>
                  )}
                </Show>
              </div>
            </div>
            <dl class="readings">
              <Reading label="Decode" job="stream">
                {rate(app.generating() ? app.liveRate() : (st()?.tokensPerSecond ?? 0))}{" "}
                <small>tok/s</small>
              </Reading>
              <Reading label="Prompt" job="stream">
                {rate(st()?.prefillPerSecond ?? 0)} <small>tok/s</small>
              </Reading>
              <Reading label="Resident RAM" job="mem">
                {bytes(st()?.residentBytes ?? sess().backend.info.resident_bytes)}
              </Reading>
              <Reading label="VRAM" job="mem">
                {bytes(st()?.gpuBytes ?? 0)}
              </Reading>
              <Reading label="Expert cache hits" job="mem">
                {hits()}
              </Reading>
              <Reading label="Experts read" job="mem">
                {bytes(st()?.expertBytesRead ?? 0)}
              </Reading>
              <Reading label="Streamed" job="stream">
                {bytes(Math.max(st()?.bytesStreamed ?? 0, app.readBytes()))}
              </Reading>
              <Reading label="Context">
                {app.contextUsed().toLocaleString()}{" "}
                <small>/ {sess().settings.maxCtx.toLocaleString()}</small>
              </Reading>
            </dl>
            <Terrain
              usage={app.usage()}
              experts={app.plan()?.profile.experts ?? 0}
              tokens={st()?.tokens ?? 0}
            />
            <Sampling />
            <div style={{ display: "flex", gap: "var(--space-2)", "flex-wrap": "wrap" }}>
              <Link to="/models" class="btn small">
                Change model
              </Link>
              <button
                class="btn small danger"
                type="button"
                onClick={() => app.unload()}
                disabled={app.generating()}
              >
                Unload
              </button>
            </div>
          </>
        )}
      </Show>
    </aside>
  );
}

export function ChatPage() {
  const app = useApp();
  const announce = createMemo(() => {
    const last = app.chat.turns.at(-1);
    if (app.generating() || !last || last.role !== "assistant" || last.tokens === undefined)
      return "";
    return `Reply finished: ${last.tokens} tokens at ${rate(last.tokensPerSecond ?? 0)} tokens per second.`;
  });
  return (
    <div class="chat">
      <div class="transcript-col">
        <h1 class="visually-hidden" tabindex="-1">
          Chat
        </h1>
        <Transcript />
        <Composer />
        <p class="visually-hidden" role="status">
          {announce()}
        </p>
      </div>
      <Collar />
    </div>
  );
}

import {
  type CatalogEntry,
  type EngineKind,
  type NativeModel,
  catalog,
  listNativeModels,
  pickFolder,
} from "@webfrontier/sdk";
import { useNavigate } from "@tanstack/solid-router";
import { For, Match, Show, Switch, createSignal } from "solid-js";
import { message, useApp } from "../app.tsx";
import { bytes, engineName, engineWhat, rate } from "../ui/bits.tsx";
import { IconFolder } from "../ui/icons.tsx";
import { DownloadDialog } from "./download-dialog.tsx";

const GiB = 2 ** 30;

type SourceTab = "hf" | "url" | "folder" | "stored" | "native";

/** Shown only where the server offers sign-in. */
function HuggingFaceAccount() {
  const app = useApp();
  const [error, setError] = createSignal<string | null>(null);
  const run = (action: () => Promise<void>) => {
    setError(null);
    action().catch((e: unknown) => setError(message(e)));
  };
  const interrupts = () => app.session() || app.downloads.rows.some((r) => r.status === "running");
  return (
    <Show when={app.account() !== undefined}>
      <div class="note">
        <Show
          when={app.account()}
          fallback={
            <>
              Sign in for higher rate limits and the gated models you have access to.{" "}
              <Show when={interrupts()}>
                This leaves the page: the loaded model closes and running downloads stop.{" "}
              </Show>
              <button class="btn small" type="button" onClick={() => run(app.signIn)}>
                Sign in to Hugging Face
              </button>
            </>
          }
        >
          {(a) => (
            <>
              Reading Hugging Face as <strong>{a().name}</strong>.{" "}
              <button class="btn small" type="button" onClick={() => run(app.signOut)}>
                Sign out
              </button>
            </>
          )}
        </Show>
      </div>
      <Show when={error()}>
        <p class="note error" role="alert">
          {error()}
        </p>
      </Show>
    </Show>
  );
}

function OpenSource() {
  const app = useApp();
  const [tab, setTab] = createSignal<SourceTab>("hf");
  const [natives, setNatives] = createSignal<NativeModel[] | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  let filesInput!: HTMLInputElement;

  const pickTab = (t: SourceTab) => {
    setTab(t);
    setError(null);
    if (t === "native" && !natives()) {
      listNativeModels(app.nativeUrl())
        .then(setNatives)
        .catch((e: unknown) =>
          setError(`The native helper at ${app.nativeUrl()} did not answer: ${message(e)}`),
        );
    }
  };

  const fromForm = (e: SubmitEvent) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget as HTMLFormElement);
    if (tab() === "hf") {
      const repo = String(f.get("repo")).trim();
      const revision = String(f.get("revision") || "main").trim();
      const include = String(f.get("include") ?? "").trim();
      const source = { kind: "hf" as const, repo, revision, ...(include && { include }) };
      void app.choose({ label: repo, source, downloadable: source });
    } else {
      const base = String(f.get("base")).trim();
      const source = { kind: "url" as const, base };
      void app.choose({
        label: new URL(base).pathname.split("/").filter(Boolean).at(-1) ?? base,
        source,
        downloadable: source,
      });
    }
  };

  const openFolder = async () => {
    setError(null);
    if (!app.storage()?.fileSystemAccess) return filesInput.click();
    try {
      const handle = await pickFolder("read");
      void app.choose({ label: handle.name, source: { kind: "dir", handle } });
    } catch (e) {
      if ((e as DOMException).name !== "AbortError") setError(message(e));
    }
  };

  const tabs: { id: SourceTab; label: string }[] = [
    { id: "hf", label: "Hugging Face" },
    { id: "url", label: "URL" },
    { id: "folder", label: "Folder" },
    { id: "stored", label: "Stored" },
    { id: "native", label: "Native helper" },
  ];

  return (
    <section class="panel" aria-labelledby="open-title">
      <h2 id="open-title">Open a model</h2>
      <div class="segmented" role="radiogroup" aria-label="Source">
        <For each={tabs}>
          {(t) => (
            <label>
              <input
                type="radio"
                name="source-tab"
                value={t.id}
                checked={tab() === t.id}
                onChange={() => pickTab(t.id)}
              />
              {t.label}
            </label>
          )}
        </For>
      </div>
      <Switch>
        <Match when={tab() === "hf"}>
          <form class="settings-grid" onSubmit={fromForm}>
            <label class="field" style={{ "grid-column": "1 / -1" }}>
              <span>Repository</span>
              <input
                name="repo"
                required
                placeholder="Qwen/Qwen3-30B-A3B"
                pattern="[\w.\-]+/[\w.\-]+"
                autocomplete="off"
                spellcheck={false}
              />
            </label>
            <label class="field">
              <span>Revision</span>
              <input name="revision" placeholder="main" autocomplete="off" />
            </label>
            <label class="field">
              <span>GGUF file filter</span>
              <input name="include" placeholder="Q4_K_M" autocomplete="off" />
              <span class="hint">Only for GGUF repositories.</span>
            </label>
            <div>
              <button class="btn primary" type="submit">
                Plan this model
              </button>
            </div>
          </form>
          <HuggingFaceAccount />
        </Match>
        <Match when={tab() === "url"}>
          <form class="settings-grid" onSubmit={fromForm}>
            <label class="field" style={{ "grid-column": "1 / -1" }}>
              <span>Base URL</span>
              <input
                name="base"
                type="url"
                required
                placeholder="https://example.com/models/my-moe/"
                autocomplete="off"
                spellcheck={false}
              />
              <span class="hint">
                A folder served over HTTP with range requests, or a WebFrontier server's model URL.
              </span>
            </label>
            <div>
              <button class="btn primary" type="submit">
                Plan this model
              </button>
            </div>
          </form>
        </Match>
        <Match when={tab() === "folder"}>
          <div>
            <p class="small muted" style={{ "margin-block-end": "var(--space-3)" }}>
              Open a model folder from this computer. Files are read in place; nothing is copied.
            </p>
            <button class="btn" type="button" onClick={() => void openFolder()}>
              <IconFolder /> Choose a folder
            </button>
            <input
              ref={filesInput}
              type="file"
              hidden
              {...({ webkitdirectory: true } as Record<string, unknown>)}
              onChange={(e) => {
                const files = [...(e.currentTarget.files ?? [])];
                if (files.length)
                  void app.choose({
                    label: files[0]!.webkitRelativePath.split("/")[0] || "Folder",
                    source: { kind: "files", files },
                  });
              }}
            />
          </div>
        </Match>
        <Match when={tab() === "stored"}>
          <Show
            when={app.stored().some((m) => m.complete)}
            fallback={
              <p class="small muted">
                Nothing stored yet. Download a model for offline use and it appears here.
              </p>
            }
          >
            <ul class="catalog catalog-list">
              <For each={app.stored().filter((m) => m.complete)}>
                {(m) => (
                  <li class="catalog-row">
                    <div>
                      <strong>{m.label}</strong>
                      <div class="facts">
                        <span class="mem num">{bytes(m.bytes)}</span>
                        <span class="muted">
                          {m.location === "idb" ? "In this browser" : "In a folder on disk"}
                        </span>
                      </div>
                    </div>
                    <button
                      class="btn small"
                      type="button"
                      onClick={() =>
                        void app.choose({ label: m.label, source: { kind: "idb", id: m.id } })
                      }
                    >
                      Plan
                    </button>
                  </li>
                )}
              </For>
            </ul>
          </Show>
        </Match>
        <Match when={tab() === "native"}>
          <Show
            when={natives()}
            fallback={<p class="small muted">Asking {app.nativeUrl()} for its models…</p>}
          >
            {(list) => (
              <Show
                when={list().length}
                fallback={
                  <p class="small muted">
                    The native helper serves no models. Start it with --models pointing at a folder
                    of model folders.
                  </p>
                }
              >
                <ul class="catalog catalog-list">
                  <For each={list()}>
                    {(m) => (
                      <li class="catalog-row">
                        <div>
                          <strong>{m.id}</strong>
                          <div class="facts">
                            <span class="mem num">
                              {bytes(m.files.reduce((s, f) => s + f.size, 0))}
                            </span>
                            <span class="muted">
                              {m.testFixture
                                ? "Test model with random weights: it writes noise, not text"
                                : `${m.files.length} files`}
                            </span>
                          </div>
                        </div>
                        <button
                          class="btn small"
                          type="button"
                          onClick={() => {
                            const source = {
                              kind: "url" as const,
                              base: `${app.nativeUrl()}/v1/models/${encodeURIComponent(m.id)}/`,
                            };
                            void app.choose({
                              label: m.id,
                              source,
                              native: { url: app.nativeUrl(), model: m.id },
                              downloadable: source,
                            });
                          }}
                        >
                          Plan
                        </button>
                      </li>
                    )}
                  </For>
                </ul>
              </Show>
            )}
          </Show>
        </Match>
      </Switch>
      <Show when={error()}>
        <p class="note error" role="alert">
          {error()}
        </p>
      </Show>
    </section>
  );
}

function Catalog() {
  const app = useApp();
  const pick = (c: CatalogEntry) => {
    const source = { kind: "hf" as const, repo: c.repo };
    void app.choose({ label: c.label, source, downloadable: source });
  };
  return (
    <section class="section" aria-labelledby="catalog-title">
      <header>
        <h2 id="catalog-title">Catalog</h2>
        <span class="small muted">Any repository of a supported family also works.</span>
      </header>
      <ul class="catalog catalog-list">
        <For each={catalog}>
          {(c) => (
            <li
              class="catalog-row"
              aria-current={app.target()?.label === c.label ? "true" : undefined}
            >
              <div>
                <strong>{c.label}</strong> <span class="small muted">{c.repo}</span>
                <div class="facts num">
                  <span>{c.family}</span>
                  <Show when={c.params}>
                    <span>
                      {c.params} B total
                      <Show when={c.activeParams}> · {c.activeParams} B active</Show>
                    </span>
                  </Show>
                  <span>{c.format}</span>
                </div>
                <p>{c.notes}</p>
              </div>
              <button class="btn small" type="button" onClick={() => pick(c)}>
                Plan
              </button>
            </li>
          )}
        </For>
      </ul>
    </section>
  );
}

function PlanPanel() {
  const app = useApp();
  const navigate = useNavigate();
  const [dialogOpen, setDialogOpen] = createSignal(false);
  const p = () => app.route()!;
  const settings = () => p().settings;
  const estimates = () => p().estimates;
  const best = () => Math.max(1, ...estimates().map((e) => e.tokensPerSecond));
  const chosen = () => estimates().find((e) => e.engine === settings().engine);
  const set = (patch: Partial<ReturnType<typeof settings>>) =>
    app.setOverrides((o) => ({ ...o, ...patch }));

  const forceEngine = (engine: EngineKind | "auto") => {
    const t = app.target();
    if (!t) return;
    app.setOverrides(engine === "auto" ? {} : { engine });
    void app.choose(t, engine === "auto" ? undefined : engine);
  };

  return (
    <section class="panel" aria-labelledby="plan-title" style={{ gap: "var(--space-4)" }}>
      <header class="section">
        <h2 id="plan-title">Plan for {app.target()?.label}</h2>
        <p class="small muted">
          The router estimates each engine's speed on this machine, picks the fastest, then its
          settings. Speeds measured here replace the estimates.
        </p>
      </header>
      <Switch>
        <Match when={app.planError()}>
          <p class="note error" role="alert">
            <strong>Could not read this model.</strong> {app.planError()}
          </p>
        </Match>
        <Match when={!app.plan()}>
          <p class="small muted">Reading the model's config and index…</p>
          <progress aria-label="Planning" />
        </Match>
        <Match when={app.plan()}>
          <Show when={!p().profile.supported}>
            <p class="note error">
              The engines do not run the {p().profile.family} architecture yet.
            </p>
          </Show>
          <dl class="readings">
            <div>
              <dt>Family</dt>
              <dd style={{ "font-size": "var(--step-0)" }}>{p().profile.family}</dd>
            </div>
            <div class="mem">
              <dt>Weights</dt>
              <dd>{bytes(p().profile.totalBytes)}</dd>
            </div>
            <div class="mem">
              <dt>Experts read per token</dt>
              <dd>{bytes(p().profile.activeExpertBytes)}</dd>
            </div>
            <div>
              <dt>Experts</dt>
              <dd class="num">
                {p().profile.topK} <small>of {p().profile.experts}</small>
              </dd>
            </div>
            <div>
              <dt>Layers</dt>
              <dd class="num">{p().profile.layers}</dd>
            </div>
            <div class="mem">
              <dt>KV per token</dt>
              <dd>{bytes(p().profile.kvBytesPerToken)}</dd>
            </div>
          </dl>

          <div class="section">
            <header>
              <h3>Route</h3>
              <div class="segmented" role="radiogroup" aria-label="Engine">
                <For each={["auto", "colibri", "maya", "native"] as const}>
                  {(e) => (
                    <label>
                      <input
                        type="radio"
                        name="engine"
                        checked={(app.overrides().engine ?? "auto") === e}
                        disabled={e === "native" && !app.target()?.native}
                        onChange={() => forceEngine(e)}
                      />
                      {e === "auto" ? "Auto" : engineName[e]}
                    </label>
                  )}
                </For>
              </div>
            </header>
            <ol class="routes">
              <For each={estimates()}>
                {(e) => (
                  <li
                    data-chosen={e.engine === p().engine ? "" : undefined}
                    data-infeasible={e.feasible ? undefined : ""}
                  >
                    <svg width="14" height="14" aria-hidden="true">
                      <circle
                        cx="7"
                        cy="7"
                        r="5"
                        fill={e.engine === p().engine ? "var(--survey)" : "none"}
                        stroke={e.engine === p().engine ? "var(--survey)" : "currentColor"}
                        stroke-width="1.5"
                      />
                    </svg>
                    <div>
                      <strong>{engineName[e.engine]}</strong>
                      <div class="small muted">
                        {e.engine === p().engine
                          ? "Chosen"
                          : e.feasible
                            ? "Alternative"
                            : "Not possible here"}
                      </div>
                    </div>
                    <div class="bar" title={engineWhat[e.engine]}>
                      <span style={{ "inline-size": `${(e.tokensPerSecond / best()) * 100}%` }} />
                    </div>
                    <div class="speed">
                      {e.feasible ? rate(e.tokensPerSecond) : "–"}{" "}
                      <span class="small muted">
                        {e.measured ? "tok/s measured" : "tok/s est."}
                      </span>
                    </div>
                    <Show when={e.reasons.length}>
                      <div class="why small">{e.reasons.join(" ")}</div>
                    </Show>
                  </li>
                )}
              </For>
            </ol>
          </div>

          <div class="section">
            <h3>Settings for {engineName[settings().engine]}</h3>
            <div class="settings-grid">
              <label class="field">
                <span>Threads</span>
                <input
                  type="number"
                  min="1"
                  max={app.hardware()?.cores ?? 64}
                  value={settings().threads}
                  onChange={(e) => set({ threads: e.currentTarget.valueAsNumber || 1 })}
                />
              </label>
              <label class="field">
                <span>Context (tokens)</span>
                <input
                  type="number"
                  min="256"
                  step="256"
                  max={p().profile.maxContext}
                  value={settings().maxCtx}
                  onChange={(e) => set({ maxCtx: e.currentTarget.valueAsNumber || 2048 })}
                />
              </label>
              <label class="field">
                <span>Expert cache (GiB of RAM)</span>
                <input
                  type="number"
                  min="0"
                  step="0.25"
                  value={+(settings().expertCacheBytes / GiB).toFixed(2)}
                  onChange={(e) =>
                    set({
                      expertCacheBytes: Math.round((e.currentTarget.valueAsNumber || 0) * GiB),
                    })
                  }
                />
                <span class="hint">0 keeps every expert resident.</span>
              </label>
              <label class="field">
                <span>Other weights (GiB of RAM)</span>
                <input
                  type="number"
                  min="0"
                  step="0.25"
                  value={+(settings().denseCacheBytes / GiB).toFixed(2)}
                  onChange={(e) =>
                    set({
                      denseCacheBytes: Math.round((e.currentTarget.valueAsNumber || 0) * GiB),
                    })
                  }
                />
                <span class="hint">
                  Attention, shared experts and the output head. What does not fit is read again for
                  every token; 0 keeps all of it resident.
                </span>
              </label>
              <label class="field">
                <span>VRAM (GiB, Maya)</span>
                <input
                  type="number"
                  min="0"
                  step="0.25"
                  disabled={settings().engine !== "maya"}
                  value={+(settings().gpuBytes / GiB).toFixed(2)}
                  onChange={(e) =>
                    set({ gpuBytes: Math.round((e.currentTarget.valueAsNumber || 0) * GiB) })
                  }
                />
              </label>
              <label class="check" style={{ "align-self": "end" }}>
                <input
                  type="checkbox"
                  checked={settings().wasm64}
                  disabled={!app.hardware()?.memory64 || settings().engine === "native"}
                  onChange={(e) => set({ wasm64: e.currentTarget.checked })}
                />
                <span>Memory64 build (over 4 GiB resident)</span>
              </label>
            </div>
          </div>

          <div style={{ display: "flex", gap: "var(--space-2)", "flex-wrap": "wrap" }}>
            <button
              class="btn primary"
              type="button"
              disabled={
                !p().profile.supported ||
                !chosen()?.feasible ||
                app.phase() === "compiling" ||
                app.phase() === "loading-weights"
              }
              onClick={() => {
                void app.load();
                void navigate({ to: "/" });
              }}
            >
              Load with {engineName[settings().engine]}
            </button>
            <Show when={app.target()?.downloadable}>
              <button class="btn" type="button" onClick={() => setDialogOpen(true)}>
                Keep offline…
              </button>
            </Show>
            <Show when={chosen()?.feasible === false}>
              <p class="small muted" style={{ "align-self": "center" }}>
                {engineName[settings().engine]} can't run this model here: {chosen()?.reasons[0]}.
              </p>
            </Show>
          </div>
          <Show when={dialogOpen()}>
            <DownloadDialog
              label={app.target()!.label}
              from={app.target()!.downloadable!}
              totalBytes={p().profile.totalBytes}
              onClose={(started) => {
                setDialogOpen(false);
                if (started) void navigate({ to: "/downloads" });
              }}
            />
          </Show>
        </Match>
      </Switch>
    </section>
  );
}

export function ModelsPage() {
  const app = useApp();
  return (
    <div class="page">
      <header class="page-head">
        <div>
          <h1 tabindex="-1">Models</h1>
          <p>
            Open a model from anywhere it lives. The router reads its index, estimates each engine's
            speed on this machine and plans how to run it.
          </p>
        </div>
      </header>
      <div class="grid-2">
        <OpenSource />
        <Show
          when={app.target()}
          fallback={
            <div class="empty">
              <strong>No model chosen</strong>
              <p>Open a source or pick one from the catalog to see the router's plan.</p>
            </div>
          }
        >
          <PlanPanel />
        </Show>
      </div>
      <Catalog />
    </div>
  );
}

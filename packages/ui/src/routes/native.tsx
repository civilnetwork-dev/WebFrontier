import { useNavigate } from "@tanstack/solid-router";
import { Show, createSignal } from "solid-js";
import { message, useApp } from "../app.tsx";
import { bytes } from "../ui/bits.tsx";

export function NativePage() {
  const app = useApp();
  const navigate = useNavigate();
  const [busy, setBusy] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);

  const connect = async (e: SubmitEvent) => {
    e.preventDefault();
    const url = String(new FormData(e.currentTarget as HTMLFormElement).get("url")).trim();
    setBusy(true);
    setError(null);
    try {
      await app.connectNative(url);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div class="page">
      <header class="page-head">
        <div>
          <h1 tabindex="-1">Native helper</h1>
          <p>
            An optional server on this computer: it serves model files to the browser engines with
            low latency, and runs the same engine core natively when that is faster. The router
            weighs it like any other engine.
          </p>
        </div>
      </header>

      <div class="grid-2">
        <section class="panel" aria-labelledby="conn-title">
          <h2 id="conn-title">Connection</h2>
          <form
            style={{ display: "grid", gap: "var(--space-3)" }}
            onSubmit={(e) => void connect(e)}
          >
            <label class="field">
              <span>Address</span>
              <input name="url" type="url" required value={app.nativeUrl()} spellcheck={false} />
            </label>
            <div>
              <button
                class="btn primary"
                type="submit"
                disabled={busy()}
                aria-busy={busy() ? "true" : "false"}
              >
                {busy() ? "Checking…" : "Check connection"}
              </button>
            </div>
          </form>
          <Show when={error()}>
            <p class="note error" role="alert">
              {error()}
            </p>
          </Show>
          <Show
            when={app.native()}
            fallback={
              <div class="note">
                <strong>Not found at {app.nativeUrl()}.</strong> Start it from the repository root:
                <pre style={{ margin: "var(--space-2) 0 0", "white-space": "pre-wrap" }}>
                  <code>cargo run --release -p webfrontier-server -- --models ./models</code>
                </pre>
              </div>
            }
          >
            {(n) => (
              <>
                <p class="small">
                  <span class="tag ready">Online</span>{" "}
                  <span class="muted">version {n().version}</span>
                </p>
                <dl class="readings">
                  <div>
                    <dt>Threads</dt>
                    <dd class="num">{n().cores}</dd>
                  </div>
                  <div class="mem">
                    <dt>Memory</dt>
                    <dd>{bytes(n().memoryBytes)}</dd>
                  </div>
                  <div class="mem">
                    <dt>Memory bandwidth</dt>
                    <dd>
                      {bytes(n().bandwidth)}
                      <small>/s</small>
                    </dd>
                  </div>
                  <Show when={n().gpu}>
                    <div>
                      <dt>GPU</dt>
                      <dd style={{ "font-size": "var(--step-0)" }}>{n().gpu}</dd>
                    </div>
                  </Show>
                </dl>
                <div>
                  <button
                    class="btn"
                    type="button"
                    onClick={() => void navigate({ to: "/models" })}
                  >
                    Open one of its models
                  </button>
                </div>
              </>
            )}
          </Show>
        </section>

        <section class="panel" aria-labelledby="this-title">
          <h2 id="this-title">This browser</h2>
          <Show when={app.hardware()} fallback={<p class="small muted">Probing this device…</p>}>
            {(hw) => (
              <dl class="readings">
                <div>
                  <dt>Threads</dt>
                  <dd class="num">{hw().cores}</dd>
                </div>
                <div class="mem">
                  <dt>Memory (reported)</dt>
                  <dd>{bytes(hw().memoryBytes)}</dd>
                </div>
                <div class={hw().crossOriginIsolated ? "ready" : "route"}>
                  <dt>Shared-memory threads</dt>
                  <dd style={{ "font-size": "var(--step-0)" }}>
                    {hw().crossOriginIsolated ? "Available" : "Blocked"}
                  </dd>
                </div>
                <div>
                  <dt>Memory64</dt>
                  <dd style={{ "font-size": "var(--step-0)" }}>
                    {hw().memory64 ? "Supported" : "No"}
                  </dd>
                </div>
                <div class="mem">
                  <dt>GPU</dt>
                  <dd style={{ "font-size": "var(--step-0)" }}>
                    {hw().gpu ? hw().gpu!.description || hw().gpu!.vendor || "WebGPU" : "No WebGPU"}
                  </dd>
                </div>
                <Show when={hw().gpu}>
                  {(gpu) => (
                    <div class="mem">
                      <dt>VRAM budget (est.)</dt>
                      <dd>{bytes(gpu().vramBytes)}</dd>
                    </div>
                  )}
                </Show>
                <div class="stream">
                  <dt>Network (est.)</dt>
                  <dd>
                    {bytes(hw().downlink)}
                    <small>/s</small>
                  </dd>
                </div>
              </dl>
            )}
          </Show>
        </section>
      </div>
    </div>
  );
}

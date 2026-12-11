import { clearRangeCache, type StoredModel } from "@webfrontier/sdk";
import { useNavigate } from "@tanstack/solid-router";
import { For, Show, createSignal } from "solid-js";
import { message, useApp } from "../app.tsx";
import { bytes, percent } from "../ui/bits.tsx";

export function StoragePage() {
  const app = useApp();
  const navigate = useNavigate();
  const [doomed, setDoomed] = createSignal<StoredModel | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  let confirm!: HTMLDialogElement;

  const askDelete = (m: StoredModel) => {
    setDoomed(m);
    confirm.showModal();
  };

  const resume = (m: StoredModel) => {
    if (m.from.kind !== "hf" && m.from.kind !== "url") return;
    void app.choose({ label: m.label, source: m.from, downloadable: m.from });
    void navigate({ to: "/models" });
  };

  return (
    <div class="page">
      <header class="page-head">
        <div>
          <h1 tabindex="-1">Storage</h1>
          <p>
            Models kept on this machine: in this browser's IndexedDB or in folders you chose.
            Nothing uses localStorage.
          </p>
        </div>
        <button class="btn" type="button" onClick={() => void app.refreshStorage()}>
          Refresh
        </button>
      </header>

      <Show when={app.storage()}>
        {(s) => (
          <section class="section" aria-labelledby="quota-title">
            <h2 id="quota-title">This browser</h2>
            <progress
              class="mem"
              aria-label="Storage used"
              max={s().quota || 1}
              value={s().usage}
            />
            <dl class="readings">
              <div class="mem">
                <dt>Used</dt>
                <dd>{bytes(s().usage)}</dd>
              </div>
              <div>
                <dt>Quota</dt>
                <dd>{bytes(s().quota)}</dd>
              </div>
              <div>
                <dt>Share used</dt>
                <dd class="num">{percent(s().usage, s().quota)}</dd>
              </div>
              <div class="mem">
                <dt>Streamed parts</dt>
                <dd>{bytes(s().rangeCacheBytes)}</dd>
              </div>
              <div class={s().persisted ? "ready" : "route"}>
                <dt>Eviction</dt>
                <dd style={{ "font-size": "var(--step-0)" }}>
                  {s().persisted ? "Protected" : "Possible"}
                </dd>
              </div>
              <div>
                <dt>Folder access</dt>
                <dd style={{ "font-size": "var(--step-0)" }}>
                  {s().fileSystemAccess ? "Available" : "Not in this browser"}
                </dd>
              </div>
            </dl>
            <Show when={s().rangeCacheBytes > 0}>
              <div class="note">
                Parts of models streamed from Hugging Face stay here, so opening them again
                downloads less.{" "}
                <button
                  class="btn small"
                  type="button"
                  onClick={() =>
                    clearRangeCache()
                      .then(app.refreshStorage)
                      .catch((e: unknown) => setError(message(e)))
                  }
                >
                  Clear streamed parts
                </button>
              </div>
            </Show>
            <Show when={!s().persisted}>
              <div class="note">
                The browser may clear stored models when the disk runs low.{" "}
                <button class="btn small" type="button" onClick={() => void app.persist()}>
                  Ask to keep them
                </button>
              </div>
            </Show>
          </section>
        )}
      </Show>

      <section class="section" aria-labelledby="stored-title">
        <h2 id="stored-title">Stored models</h2>
        <Show
          when={app.stored().length}
          fallback={
            <div class="empty">
              <strong>No stored models</strong>
              <p>Models you keep offline appear here, ready to open without the network.</p>
            </div>
          }
        >
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Where</th>
                  <th scope="col" class="end">
                    Size
                  </th>
                  <th scope="col">State</th>
                  <th scope="col">Saved</th>
                  <th scope="col">
                    <span class="visually-hidden">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                <For each={app.stored()}>
                  {(m) => (
                    <tr>
                      <td>
                        <strong>{m.label}</strong>
                        <div class="small muted">{m.files.length} files</div>
                      </td>
                      <td>{m.location === "idb" ? "This browser" : "Folder on disk"}</td>
                      <td class="end num mem">{bytes(m.bytes)}</td>
                      <td>
                        <Show when={m.complete} fallback={<span class="tag stream">Partial</span>}>
                          <span class="tag ready">Complete</span>
                        </Show>
                      </td>
                      <td class="num">{new Date(m.createdAt).toLocaleDateString()}</td>
                      <td class="actions">
                        <Show
                          when={m.complete}
                          fallback={
                            <button class="btn small" type="button" onClick={() => resume(m)}>
                              Resume
                            </button>
                          }
                        >
                          <button
                            class="btn small"
                            type="button"
                            onClick={() => {
                              void app.choose({
                                label: m.label,
                                source: { kind: "idb", id: m.id },
                              });
                              void navigate({ to: "/models" });
                            }}
                          >
                            Open
                          </button>
                        </Show>
                        <button class="btn small danger" type="button" onClick={() => askDelete(m)}>
                          Delete
                        </button>
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </Show>
        <Show when={error()}>
          <p class="note error" role="alert">
            {error()}
          </p>
        </Show>
      </section>

      <dialog
        ref={confirm}
        aria-labelledby="del-title"
        onClose={() => {
          const m = doomed();
          if (confirm.returnValue === "delete" && m)
            app.remove(m.id).catch((e: unknown) => setError(message(e)));
          confirm.returnValue = "";
        }}
      >
        <form method="dialog">
          <h1 id="del-title">Delete {doomed()?.label}?</h1>
          <p class="small">
            <Show
              when={doomed()?.location === "dir"}
              fallback={
                <>
                  This removes {bytes(doomed()?.bytes ?? 0)} from this browser's storage. It cannot
                  be undone.
                </>
              }
            >
              WebFrontier forgets this model. The files stay in their folder; delete them there to
              free the disk.
            </Show>
          </p>
          <div class="dialog-actions">
            <button class="btn danger-solid" value="delete">
              Delete
            </button>
            <button class="btn" value="cancel" autofocus>
              Keep
            </button>
          </div>
        </form>
      </dialog>
    </div>
  );
}

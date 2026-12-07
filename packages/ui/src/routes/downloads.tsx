import { Link } from "@tanstack/solid-router";
import { For, Match, Show, Switch } from "solid-js";
import { useApp } from "../app.tsx";
import { bytes, duration, percent } from "../ui/bits.tsx";

export function DownloadsPage() {
  const app = useApp();
  return (
    <div class="page">
      <header class="page-head">
        <div>
          <h1 tabindex="-1">Downloads</h1>
          <p>
            Every byte that goes to your disk or this browser's storage, as it happens. Downloads
            start only after you choose where they go, and resume where they stopped.
          </p>
        </div>
        <Link to="/models" class="btn">
          Find a model
        </Link>
      </header>
      <Show
        when={app.downloads.rows.length}
        fallback={
          <div class="empty">
            <strong>Nothing downloading</strong>
            <p>
              Plan a model, then choose Keep offline to save it into a folder, this browser, or your
              Downloads folder.
            </p>
          </div>
        }
      >
        <div class="table-wrap">
          <table>
            <caption class="visually-hidden">Downloads, newest first</caption>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Destination</th>
                <th scope="col" style={{ "inline-size": "28%" }}>
                  Progress
                </th>
                <th scope="col" class="end">
                  Speed
                </th>
                <th scope="col" class="end">
                  Remaining
                </th>
                <th scope="col">
                  <span class="visually-hidden">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              <For each={app.downloads.rows}>
                {(r) => (
                  <tr>
                    <td>
                      <span class={{ struck: r.status === "stopped" }}>
                        <strong>{r.label}</strong>
                      </span>
                      <div class="small muted num">
                        <Show when={r.filesTotal}>
                          File {Math.min(r.filesDone + 1, r.filesTotal)} of {r.filesTotal}
                        </Show>
                      </div>
                    </td>
                    <td>{r.destination}</td>
                    <td>
                      <progress
                        aria-label={`${r.label} download`}
                        max={r.totalBytes || 1}
                        value={r.status === "done" ? r.totalBytes || 1 : r.bytes}
                      />
                      <div class="small num" style={{ "margin-block-start": "var(--space-1)" }}>
                        <span class="stream">{bytes(r.bytes)}</span>{" "}
                        <span class="muted">
                          of {bytes(r.totalBytes)} · {percent(r.bytes, r.totalBytes)}
                        </span>
                      </div>
                    </td>
                    <td class="end num">
                      <Show when={r.status === "running"} fallback="–">
                        <span class="stream">{bytes(r.rate)}/s</span>
                      </Show>
                    </td>
                    <td class="end num">
                      <Switch>
                        <Match when={r.status === "running"}>
                          {r.etaSeconds === null
                            ? "Estimating…"
                            : r.etaSeconds === 0
                              ? "Finishing…"
                              : duration(r.etaSeconds)}
                        </Match>
                        <Match when={r.status === "handed-off"}>See browser downloads</Match>
                        <Match when={r.status === "done"}>
                          <span class="tag ready">Done</span>
                        </Match>
                        <Match when={r.status === "stopped"}>
                          <span class="struck">Stopped</span>
                        </Match>
                        <Match when={r.status === "failed"}>
                          <span class="route" title={r.error}>
                            Failed
                          </span>
                        </Match>
                      </Switch>
                    </td>
                    <td class="actions">
                      <Show when={r.status === "running"}>
                        <button
                          class="btn small danger"
                          type="button"
                          onClick={() => app.stopDownload(r.id)}
                        >
                          Stop
                        </button>
                      </Show>
                      <Show when={r.status === "done" && r.destination !== "Downloads folder"}>
                        <Link to="/storage" class="btn small quiet">
                          In storage
                        </Link>
                      </Show>
                    </td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
        <For each={app.downloads.rows.filter((r) => r.status === "failed")}>
          {(r) => (
            <p class="note error">
              <strong>{r.label}:</strong> {r.error}
            </p>
          )}
        </For>
      </Show>
    </div>
  );
}

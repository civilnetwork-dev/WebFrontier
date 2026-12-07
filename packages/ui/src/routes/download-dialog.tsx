/**
 * Consent before anything lands on disk: the person picks where a model goes, sees how much,
 * and explicitly allows the writes or the multiple automatic downloads.
 */
import { type Destination, type SourceDesc, pickFolder } from "@webfrontier/sdk";
import { Show, createSignal, onSettled } from "solid-js";
import { message, useApp } from "../app.tsx";
import { bytes } from "../ui/bits.tsx";

interface Props {
  label: string;
  from: Extract<SourceDesc, { kind: "hf" | "url" }>;
  totalBytes: number;
  onClose: (started: boolean) => void;
}

export function DownloadDialog(props: Props) {
  const app = useApp();
  let dialog!: HTMLDialogElement;
  const canFolder = () => app.storage()?.fileSystemAccess ?? false;
  const [where, setWhere] = createSignal<"dir" | "idb" | "browser">("idb");
  const [consent, setConsent] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  let started = false;

  onSettled(() => {
    if (canFolder()) setWhere("dir");
    dialog.showModal();
  });

  const free = () => {
    const s = app.storage();
    return s ? Math.max(0, s.quota - s.usage) : 0;
  };
  const needsConsent = () => where() !== "idb";

  const submit = async (e: SubmitEvent) => {
    e.preventDefault();
    if (needsConsent() && !consent()) return;
    setError(null);
    let to: Destination;
    try {
      if (where() === "dir") to = { kind: "dir", handle: await pickFolder("readwrite") };
      else if (where() === "browser") to = { kind: "browser", consent: true };
      else to = { kind: "idb" };
    } catch (err) {
      if ((err as DOMException).name !== "AbortError") setError(message(err));
      return;
    }
    app.startDownload(props.from, to, props.label, props.totalBytes);
    started = true;
    dialog.close();
  };

  return (
    <dialog ref={dialog} aria-labelledby="dl-title" onClose={() => props.onClose(started)}>
      <form onSubmit={(e) => void submit(e)}>
        <div>
          <h1 id="dl-title">Keep {props.label} offline</h1>
          <p class="small muted" style={{ "margin-block-start": "var(--space-2)" }}>
            <span class="mem num">{bytes(props.totalBytes)}</span> of weights. You can stop at any
            time and resume later from where it stopped.
          </p>
        </div>
        <fieldset
          style={{ border: 0, padding: 0, margin: 0, display: "grid", gap: "var(--space-3)" }}
        >
          <legend
            class="small"
            style={{ "font-weight": 600, "margin-block-end": "var(--space-2)" }}
          >
            Where should it go?
          </legend>
          <label class="check">
            <input
              type="radio"
              name="where"
              checked={where() === "dir"}
              disabled={!canFolder()}
              onChange={() => setWhere("dir")}
            />
            <span>
              <strong>A folder on this computer</strong>
              <br />
              <span class="muted">
                {canFolder()
                  ? "You choose the folder next. Your browser asks you to allow WebFrontier to edit it."
                  : "This browser cannot write to folders."}
              </span>
            </span>
          </label>
          <label class="check">
            <input
              type="radio"
              name="where"
              checked={where() === "idb"}
              onChange={() => setWhere("idb")}
            />
            <span>
              <strong>This browser's storage (IndexedDB)</strong>
              <br />
              <span class="muted num">{bytes(free())} available to this site.</span>
              <Show when={props.totalBytes > free()}>
                <span class="route"> Not enough room for this model.</span>
              </Show>
            </span>
          </label>
          <label class="check">
            <input
              type="radio"
              name="where"
              checked={where() === "browser"}
              onChange={() => setWhere("browser")}
            />
            <span>
              <strong>The browser's Downloads folder</strong>
              <br />
              <span class="muted">
                One download per file. The browser asks once to allow multiple downloads.
              </span>
            </span>
          </label>
        </fieldset>
        <Show when={needsConsent()}>
          <label class="check note">
            <input
              type="checkbox"
              required
              checked={consent()}
              onChange={(e) => setConsent(e.currentTarget.checked)}
            />
            <span>
              {where() === "dir"
                ? `I allow WebFrontier to write ${bytes(props.totalBytes)} into the folder I choose.`
                : `I allow WebFrontier to start several automatic downloads, ${bytes(props.totalBytes)} in total.`}
            </span>
          </label>
        </Show>
        <Show when={error()}>
          <p class="note error" role="alert">
            {error()}
          </p>
        </Show>
        <div class="dialog-actions">
          <button class="btn" type="button" autofocus onClick={() => dialog.close()}>
            Cancel
          </button>
          <button
            class="btn primary"
            type="submit"
            disabled={
              (needsConsent() && !consent()) || (where() === "idb" && props.totalBytes > free())
            }
          >
            {where() === "dir" ? "Choose folder and download" : "Start download"}
          </button>
        </div>
      </form>
    </dialog>
  );
}

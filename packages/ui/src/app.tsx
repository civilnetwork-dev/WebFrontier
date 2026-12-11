/**
 * The app's state and actions, on top of @webfrontier/sdk: what is loaded, the router's plan,
 * the conversation, downloads and storage. Class instances (the session, abort controllers)
 * live in signals or plain maps, never in stores, so the SDK always receives raw objects.
 */
import {
  type DownloadProgress,
  type EngineStats,
  type Hardware,
  type NativeInfo,
  type Plan,
  type SamplingParams,
  type Settings,
  type SourceDesc,
  type StorageStatus,
  type StoredModel,
  Session,
  deleteModel,
  download,
  listModels,
  plan as makePlan,
  planFor,
  probeHardware,
  rateMeter,
  requestPersistence,
  storageStatus,
  type Destination,
} from "@webfrontier/sdk";
import {
  type ParentComponent,
  createContext,
  createMemo,
  createSignal,
  createStore,
  onSettled,
  useContext,
} from "solid-js";
import { createAccount } from "./account.ts";

const defaultNativeUrl = "http://127.0.0.1:7878";

/** Something the person chose to run. */
export interface Target {
  label: string;
  source: SourceDesc;
  /** Set when the source is a model the native helper serves. */
  native?: { url: string; model: string };
  /** Where the files can be downloaded from, for "keep offline". */
  downloadable?: Extract<SourceDesc, { kind: "hf" | "url" }>;
}

export type Phase =
  | "idle"
  | "planning"
  | "compiling"
  | "fetching-index"
  | "loading-weights"
  | "ready"
  | "failed";

interface Turn {
  role: "user" | "assistant";
  text: string;
  /** Generation was stopped before it finished. */
  stopped?: boolean;
  tokens?: number;
  tokensPerSecond?: number;
  prefillPerSecond?: number;
  reason?: string;
}

interface DownloadRow {
  id: string;
  label: string;
  destination: string;
  bytes: number;
  totalBytes: number;
  rate: number;
  etaSeconds: number | null;
  filesDone: number;
  filesTotal: number;
  file: string;
  status: "running" | "done" | "stopped" | "failed" | "handed-off";
  error?: string;
  startedAt: number;
}

interface GenerationOptions {
  maxTokens: number;
  sampling: SamplingParams | null;
  system: string;
}

function createApp() {
  const account = createAccount();
  const [hardware, setHardware] = createSignal<Hardware | null>(null);
  const [nativeUrl, setNativeUrl] = createSignal(defaultNativeUrl);
  const [native, setNative] = createSignal<NativeInfo | null>(null);

  const [target, setTarget] = createSignal<Target | null>(null);
  const [plan, setPlan] = createSignal<Plan | null>(null);
  const [planError, setPlanError] = createSignal<string | null>(null);
  const [overrides, setOverrides] = createSignal<Partial<Settings>>({});

  /** The plan as it will load: memory split anew around a context or VRAM budget set by hand. */
  const route = createMemo(() => {
    const p = plan();
    const ov = overrides();
    if (!p) return null;
    const t = target();
    const split =
      ov.maxCtx === undefined && ov.gpuBytes === undefined
        ? p
        : makePlan(p.profile, p.hardware, {
            engine: ov.engine ?? p.engine,
            ...(t && { sourceKind: t.source.kind, nativeModel: Boolean(t.native) }),
            ...(ov.maxCtx !== undefined && { maxCtx: ov.maxCtx }),
            ...(ov.gpuBytes !== undefined && { gpuBytes: ov.gpuBytes }),
          });
    return { ...split, settings: { ...split.settings, ...ov } };
  });

  const [session, setSession] = createSignal<Session | null>(null);
  const [loaded, setLoaded] = createSignal<Target | null>(null);
  const [phase, setPhase] = createSignal<Phase>("idle");
  const [readBytes, setReadBytes] = createSignal(0);
  /** Bytes/s while loading, for the time left. */
  const [readRate, setReadRate] = createSignal(0);
  const [loadError, setLoadError] = createSignal<string | null>(null);

  const [chat, setChat] = createStore<{ turns: Turn[] }>({ turns: [] });
  const [generating, setGenerating] = createSignal(false);
  const [liveTokens, setLiveTokens] = createSignal(0);
  const [liveRate, setLiveRate] = createSignal(0);
  const [stats, setStats] = createSignal<EngineStats | null>(null);
  const [usage, setUsage] = createSignal<Uint32Array | null>(null);
  const [contextUsed, setContextUsed] = createSignal(0);
  const [gen, setGen] = createSignal<GenerationOptions>({
    maxTokens: 1024,
    sampling: null,
    system: "",
  });

  const [dl, setDl] = createStore<{ rows: DownloadRow[] }>({ rows: [] });
  const controllers = new Map<string, AbortController>();
  const [stored, setStored] = createSignal<StoredModel[]>([]);
  const [storage, setStorage] = createSignal<StorageStatus | null>(null);

  async function probe() {
    const hw = await probeHardware({ nativeUrl: nativeUrl() });
    setHardware(hw);
    setNative(hw.native);
    return hw;
  }

  async function refreshStorage() {
    const [models, status] = await Promise.all([listModels(), storageStatus()]);
    setStored(models);
    setStorage(status);
  }

  /** Choose a model and ask the router how to run it. */
  let pendingPlan = 0;
  async function choose(t: Target, engine?: Settings["engine"]) {
    const sequence = ++pendingPlan;
    setTarget(t);
    setPlan(null);
    setPlanError(null);
    if (!engine) setOverrides({});
    try {
      const hw = hardware() ?? (await probe());
      const next = await planFor(t.source, {
        hardware: hw,
        native: t.native,
        ...(engine && { engine }),
      });
      if (sequence === pendingPlan) setPlan(next);
    } catch (e) {
      if (sequence === pendingPlan) setPlanError(message(e));
    }
  }

  async function load() {
    const t = target();
    const p = plan();
    if (!t || !p) return;
    session()?.close();
    setSession(null);
    setLoaded(t);
    setLoadError(null);
    setReadBytes(0);
    setReadRate(0);
    const meter = rateMeter();
    setStats(null);
    setUsage(null);
    setContextUsed(0);
    setChat((s) => {
      s.turns = [];
    });
    setPhase("compiling");
    try {
      const s = await Session.open({
        source: t.source,
        plan: p,
        settings: overrides(),
        ...(t.native && { native: t.native }),
        onEvent: (e) => {
          if (e.type === "phase" && e.phase !== "generating" && e.phase !== "idle")
            setPhase(e.phase);
          else if (e.type === "read") {
            setReadBytes(e.totalBytes);
            setReadRate(meter(e.totalBytes));
          }
        },
      });
      setSession(s);
      setPhase("ready");
    } catch (e) {
      setPhase("failed");
      setLoadError(message(e));
    }
  }

  function unload() {
    session()?.close();
    setSession(null);
    setLoaded(null);
    setPhase("idle");
  }

  async function send(text: string) {
    const s = session();
    if (!s || generating() || !text.trim()) return;
    const g = gen();
    // Built before the push below: store writes become visible only after the next flush.
    const history = [
      ...(g.system.trim() ? [{ role: "system" as const, content: g.system }] : []),
      ...chat.turns.map((t) => ({ role: t.role, content: t.text })),
      { role: "user" as const, content: text },
    ];
    setChat((c) => {
      c.turns.push({ role: "user", text }, { role: "assistant", text: "" });
    });
    setGenerating(true);
    setLiveTokens(0);
    setLiveRate(0);
    let first = 0;
    let pieces = 0;
    try {
      const it = s.chat(history, {
        maxTokens: g.maxTokens,
        ...(g.sampling && { sampling: g.sampling }),
      });
      for (;;) {
        const r = await it.next();
        if (r.done) {
          const res = r.value;
          setChat((c) => {
            const last = c.turns.at(-1)!;
            last.text = res.text;
            last.tokens = res.completionTokens;
            last.tokensPerSecond = res.tokensPerSecond;
            last.prefillPerSecond = res.prefillPerSecond;
            last.reason = res.reason;
            last.stopped = res.reason === "abort";
          });
          break;
        }
        pieces++;
        if (!first) first = performance.now();
        const now = performance.now();
        setLiveTokens(pieces);
        if (now > first) setLiveRate(((pieces - 1) * 1000) / (now - first));
        setChat((c) => {
          c.turns.at(-1)!.text += r.value;
        });
      }
    } catch (e) {
      setChat((c) => {
        const last = c.turns.at(-1)!;
        last.stopped = true;
        last.reason = message(e);
      });
    } finally {
      setGenerating(false);
      setStats(s.stats());
      setContextUsed(s.contextUsed);
      setUsage(await s.backend.usage().catch(() => null));
    }
  }

  function stop() {
    session()?.abort();
  }

  async function resetChat() {
    setChat((c) => {
      c.turns = [];
    });
    setContextUsed(0);
    await session()?.reset();
  }

  /** Download a model for offline use; the person chose the destination and consented. */
  function startDownload(
    from: Extract<SourceDesc, { kind: "hf" | "url" }>,
    to: Destination,
    label: string,
    totalBytes: number,
  ) {
    const id = `${label}@${Date.now()}`;
    const controller = new AbortController();
    controllers.set(id, controller);
    const destination =
      to.kind === "idb"
        ? "This browser (IndexedDB)"
        : to.kind === "dir"
          ? `Folder “${to.handle.name}”`
          : "Downloads folder";
    setDl((d) => {
      d.rows.unshift({
        id,
        label,
        destination,
        bytes: 0,
        totalBytes,
        rate: 0,
        etaSeconds: null,
        filesDone: 0,
        filesTotal: 0,
        file: "",
        status: "running",
        startedAt: Date.now(),
      });
    });
    const update = (fn: (r: DownloadRow) => void) =>
      setDl((d) => {
        const r = d.rows.find((x) => x.id === id);
        if (r) fn(r);
      });
    download({
      from,
      to,
      label,
      signal: controller.signal,
      downloadWorkerUrl: "/download-worker.js",
      onProgress: (p: DownloadProgress) =>
        update((r) => {
          r.bytes = p.bytes;
          r.totalBytes = p.totalBytes;
          r.rate = p.rate;
          r.etaSeconds = p.etaSeconds;
          r.filesDone = p.filesDone;
          r.filesTotal = p.filesTotal;
          r.file = p.file;
          r.destination = p.destination;
        }),
    })
      .then(() =>
        update(
          (r) =>
            void (r.status =
              to.kind === "browser" && !navigator.serviceWorker ? "handed-off" : "done"),
        ),
      )
      .catch((e: unknown) =>
        update((r) => {
          r.status = controller.signal.aborted ? "stopped" : "failed";
          if (!controller.signal.aborted) r.error = message(e);
        }),
      )
      .finally(() => {
        controllers.delete(id);
        void refreshStorage();
      });
    return id;
  }

  function stopDownload(id: string) {
    controllers.get(id)?.abort();
  }

  async function remove(id: string) {
    await deleteModel(id);
    await refreshStorage();
  }

  async function persist() {
    await requestPersistence();
    await refreshStorage();
  }

  async function connectNative(url: string) {
    setNativeUrl(url.replace(/\/+$/, ""));
    await probe();
  }

  onSettled(() => {
    void probe().catch(() => {});
    void refreshStorage().catch(() => {});
  });

  return {
    ...account,
    hardware,
    nativeUrl,
    native,
    target,
    plan,
    route,
    planError,
    overrides,
    session,
    loaded,
    phase,
    readBytes,
    readRate,
    loadError,
    chat,
    generating,
    liveTokens,
    liveRate,
    stats,
    usage,
    contextUsed,
    gen,
    downloads: dl,
    stored,
    storage,
    setOverrides,
    setGen,
    choose,
    load,
    unload,
    send,
    stop,
    resetChat,
    startDownload,
    stopDownload,
    remove,
    persist,
    refreshStorage,
    connectNative,
  };
}

type App = ReturnType<typeof createApp>;

const AppContext = createContext<App>();

export const AppProvider: ParentComponent = (props) => (
  <AppContext value={createApp()}>{props.children}</AppContext>
);

export const useApp = () => useContext(AppContext);

export function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

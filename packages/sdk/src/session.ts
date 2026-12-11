/**
 * A loaded model: tokenizer, chat template and an engine (Colibri, Maya or the native helper)
 * chosen by the router. Keeps the KV cache across turns when the new prompt extends the old.
 */
import type { Backend, GenerateResult } from "./backend.ts";
import { ggufTokenizer, readGguf } from "./gguf.ts";
import { openNative } from "./native.ts";
import {
  measureDownlink,
  plan as makePlan,
  probeHardware,
  profileModel,
  readJson,
  readText,
  type Hardware,
  type ModelProfile,
  type Plan,
} from "./router.ts";
import { openReader } from "./sources.ts";
import { getProfile, putProfile } from "./storage.ts";
import { ChatTemplate } from "./template.ts";
import { Tokenizer } from "./tokenizer.ts";
import type {
  ChatMessage,
  EngineEvent,
  EngineStats,
  SamplingParams,
  Settings,
  SourceDesc,
} from "./types.ts";
import { openWasm, type WasmBackend } from "./wasm.ts";

export interface OpenOptions {
  source: SourceDesc;
  /** Overrides on top of the router's plan (set `engine` to force one). */
  settings?: Partial<Settings>;
  /** A plan made earlier with `planFor` (skips probing again). */
  plan?: Plan;
  hardware?: Hardware;
  /** Native helper URL and the model id it serves (for engine "native"). */
  native?: { url: string; model: string };
  wasmBase?: URL | string;
  onEvent?: (e: EngineEvent) => void;
}

export interface GenerateOptions {
  maxTokens?: number;
  sampling?: Partial<SamplingParams>;
  /** Extra stop token ids (the model's EOS tokens always stop). */
  stop?: number[];
  /** Extra chat template variables (e.g. enable_thinking, reasoning_effort). */
  templateVars?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface TurnResult extends GenerateResult {
  text: string;
  promptTokens: number;
  completionTokens: number;
}

/** Profile a model and plan how to run it, without loading it. */
export async function planFor(
  source: SourceDesc,
  opts: {
    hardware?: Hardware;
    engine?: Settings["engine"];
    maxCtx?: number;
    native?: OpenOptions["native"];
  } = {},
): Promise<Plan> {
  const reader = await openReader(source);
  const profile = await profileModel(reader);
  let hardware =
    opts.hardware ?? (await probeHardware(opts.native ? { nativeUrl: opts.native.url } : {}));
  if (source.kind === "hf" || source.kind === "url") {
    const host = source.kind === "hf" ? "huggingface.co" : reader.origin;
    const downlink = await measureDownlink(reader, host).catch(() => undefined);
    if (downlink) hardware = { ...hardware, downlink };
  }
  const saved = await getProfile(profileKey(profile, hardware)).catch(() => undefined);
  return makePlan(profile, hardware, {
    sourceKind: source.kind,
    nativeModel: Boolean(opts.native?.model && opts.native.url === hardware.native?.url),
    ...(opts.engine && { engine: opts.engine }),
    ...(opts.maxCtx && { maxCtx: opts.maxCtx }),
    ...(saved && { measured: saved.tokensPerSecond }),
  });
}

const profileKey = (p: ModelProfile, hw: Hardware) =>
  `${p.family}|${p.totalBytes}|${hw.cores}|${hw.gpu?.description ?? "cpu"}`;

/** A special token from tokenizer_config.json: a string or an AddedToken object. */
const tokenText = (v: unknown) =>
  typeof v === "string"
    ? v
    : v && typeof v === "object" && "content" in v
      ? String(v.content)
      : null;

export class Session {
  readonly tokenizer: Tokenizer;
  readonly template: ChatTemplate | null;
  readonly plan: Plan;
  readonly settings: Settings;
  readonly backend: Backend;
  readonly #special: Record<string, string | null>;
  #cached: number[] = [];
  #last: EngineStats;
  #busy = false;

  private constructor(
    tokenizer: Tokenizer,
    template: ChatTemplate | null,
    special: Record<string, string | null>,
    plan: Plan,
    settings: Settings,
    backend: Backend,
  ) {
    this.tokenizer = tokenizer;
    this.template = template;
    this.#special = special;
    this.plan = plan;
    this.settings = settings;
    this.backend = backend;
    this.#last = {
      residentBytes: backend.info.resident_bytes,
      expertHits: 0,
      expertMisses: 0,
      expertBytesRead: 0,
      tokens: 0,
      heapBytes: 0,
      bytesStreamed: 0,
      tokensPerSecond: 0,
      prefillPerSecond: 0,
      gpuBytes: 0,
    };
  }

  static async open(o: OpenOptions): Promise<Session> {
    const reader = await openReader(o.source);
    const plan =
      o.plan ??
      (await planFor(o.source, {
        ...(o.hardware && { hardware: o.hardware }),
        ...(o.native && { native: o.native }),
        ...(o.settings?.engine && { engine: o.settings.engine }),
      }));
    const { gpuBytes, maxCtx } = o.settings ?? {};
    // A plan for the helper is no use without a model in its library: let the router pick again.
    const engine =
      o.settings?.engine ?? (plan.engine === "native" && !o.native ? undefined : plan.engine);
    // Memory is split anew around an engine, context or VRAM budget the caller sets.
    const effectivePlan =
      engine !== plan.engine || gpuBytes !== undefined || maxCtx !== undefined
        ? makePlan(plan.profile, plan.hardware, {
            sourceKind: o.source.kind,
            nativeModel: Boolean(o.native),
            ...(engine && { engine }),
            ...(gpuBytes !== undefined && { gpuBytes }),
            ...(maxCtx !== undefined && { maxCtx }),
          })
        : plan;
    const settings: Settings = {
      ...effectivePlan.settings,
      ...o.settings,
      sampling: { ...effectivePlan.settings.sampling, ...o.settings?.sampling },
    };
    // The router falls back to Colibri when nothing fits.
    const est = effectivePlan.estimates.find((e) => e.engine === settings.engine);
    if (settings.engine !== "native" && est && !est.feasible)
      throw new Error(
        `This model can't run in the browser here: ${est.reasons[0]}. Run it with the native helper instead.`,
      );
    const tokJson = await readText(reader, "tokenizer.json");
    // A GGUF checkpoint keeps its tokenizer and chat template in the file's metadata.
    const gg = tokJson ? null : await readGguf(reader);
    if (!tokJson && !gg) throw new Error("model has no tokenizer.json");
    const tokenizer = new Tokenizer(
      tokJson ? (JSON.parse(tokJson) as Record<string, unknown>) : ggufTokenizer(gg!.meta),
    );
    const tcfg = (await readJson<Record<string, unknown>>(reader, "tokenizer_config.json")) ?? {};
    let tpl =
      (await readText(reader, "chat_template.jinja")) ??
      (tcfg.chat_template as string | { name: string; template: string }[] | undefined) ??
      (gg?.meta.get("tokenizer.chat_template") as string | undefined);
    if (Array.isArray(tpl)) tpl = tpl.find((t) => t.name === "default")?.template;
    const ggufToken = (key: string) => {
      const id = gg?.meta.get(`tokenizer.ggml.${key}_token_id`);
      return typeof id === "number" ? (tokenizer.tokens[id] ?? null) : null;
    };
    const special = {
      bos_token: tokenText(tcfg.bos_token) ?? ggufToken("bos"),
      eos_token: tokenText(tcfg.eos_token) ?? ggufToken("eos"),
    };
    let backend: Backend;
    if (settings.engine === "native") {
      if (!o.native)
        throw new Error(
          "Choose a model from the native helper’s library to use the native engine.",
        );
      backend = await openNative(o.native.url, o.native.model, settings);
    } else {
      backend = await openWasm({
        source: o.source,
        settings,
        ...(o.onEvent && { onEvent: o.onEvent }),
        ...(o.wasmBase && { wasmBase: o.wasmBase }),
      });
    }
    return new Session(
      tokenizer,
      typeof tpl === "string" ? new ChatTemplate(tpl) : null,
      special,
      effectivePlan,
      settings,
      backend,
    );
  }

  /** Render a conversation with the model's chat template (ChatML when it has none). */
  render(messages: ChatMessage[], vars: Record<string, unknown> = {}): string {
    if (!this.template)
      return (
        messages.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join("") +
        "<|im_start|>assistant\n"
      );
    return this.template.render({
      messages,
      add_generation_prompt: true,
      ...this.#special,
      ...vars,
    });
  }

  /** Stream the assistant's reply to a conversation, chunk by chunk of text. */
  chat(messages: ChatMessage[], opts: GenerateOptions = {}): AsyncGenerator<string, TurnResult> {
    return this.complete(this.render(messages, opts.templateVars), opts);
  }

  /** Stream a continuation of raw text (or token ids). */
  async *complete(
    prompt: string | number[],
    opts: GenerateOptions = {},
  ): AsyncGenerator<string, TurnResult> {
    if (this.#busy) throw new Error("session is busy");
    this.#busy = true;
    try {
      const tokens = typeof prompt === "string" ? this.tokenizer.encode(prompt) : prompt;
      if (tokens.length >= this.settings.maxCtx)
        throw new Error(
          `prompt of ${tokens.length} tokens exceeds the ${this.settings.maxCtx}-token context`,
        );
      // Append-only reuse: every family (recurrent ones too) stays exact.
      let from = this.#cached.length;
      if (from > tokens.length || this.#cached.some((t, i) => tokens[i] !== t)) {
        await this.backend.reset();
        from = 0;
      }
      const queue: string[] = [];
      let wake: (() => void) | undefined;
      const generated: number[] = [];
      const stream = this.tokenizer.streamer({ skipSpecial: true });
      const onAbort = () => this.backend.abort();
      opts.signal?.addEventListener("abort", onAbort);
      const run = this.backend.generate(
        {
          tokens,
          from,
          maxTokens: opts.maxTokens ?? 1024,
          stop: [...this.plan.profile.eos, ...(opts.stop ?? [])],
          sampling: { ...this.settings.sampling, ...opts.sampling },
        },
        (id) => {
          generated.push(id);
          const t = stream(id);
          if (t) {
            queue.push(t);
            wake?.();
          }
        },
      );
      // Mark the end before waking the reader, or it goes back to sleep and never sees it.
      let finished = false;
      void run
        .catch(() => {})
        .finally(() => {
          finished = true;
          wake?.();
        });
      // oxlint-disable-next-line no-unmodified-loop-condition -- run's finally sets it while this loop awaits
      while (!finished || queue.length) {
        if (queue.length) yield queue.shift()!;
        else await new Promise<void>((r) => (wake = r));
      }
      opts.signal?.removeEventListener("abort", onAbort);
      // A failed token leaves recurrent state half advanced: start over rather than build on it.
      const res = await run.catch(async (err: unknown) => {
        await this.reset().catch(() => {});
        throw err;
      });
      this.#cached = [...tokens, ...generated].slice(0, res.forwarded);
      this.#last = {
        ...res.stats,
        bytesStreamed: (this.backend as Partial<WasmBackend>).bytesStreamed?.() ?? 0,
        tokensPerSecond: res.tokensPerSecond,
        prefillPerSecond: res.prefillPerSecond,
      };
      await this.#remember(res.tokensPerSecond);
      return {
        ...res,
        text: this.tokenizer.decode(generated, { skipSpecial: true }),
        promptTokens: tokens.length,
        completionTokens: generated.length,
      };
    } finally {
      this.#busy = false;
    }
  }

  /** Measured speed feeds the router next time (self-tuning). */
  async #remember(tps: number): Promise<void> {
    if (tps <= 0) return;
    const key = profileKey(this.plan.profile, this.plan.hardware);
    const prev = await getProfile(key).catch(() => undefined);
    const old = prev?.tokensPerSecond[this.settings.engine];
    await putProfile({
      key,
      usage: prev?.usage ?? new Uint32Array(),
      tokensPerSecond: {
        ...prev?.tokensPerSecond,
        [this.settings.engine]: old ? old * 0.7 + tps * 0.3 : tps,
      },
      updatedAt: Date.now(),
    }).catch(() => {});
  }

  abort(): void {
    this.backend.abort();
  }

  /** Forget the conversation (clears the KV cache and recurrent state). */
  async reset(): Promise<void> {
    this.#cached = [];
    await this.backend.reset();
  }

  stats(): EngineStats {
    return this.#last;
  }

  get contextUsed(): number {
    return this.#cached.length;
  }

  close(): void {
    this.backend.close();
  }
}

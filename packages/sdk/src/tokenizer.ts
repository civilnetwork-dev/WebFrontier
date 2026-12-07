/**
 * Hugging Face `tokenizer.json` BPE tokenizers: byte-level (GPT-2 style: Qwen, DeepSeek, GLM,
 * Hy, Inkling, Ergo) and SentencePiece-style (Metaspace with byte fallback). Encodes added and
 * special tokens, normalizers, pre-tokenizers and decoders as tokenizers does.
 */

type Json = Record<string, unknown>;

interface AddedToken {
  id: number;
  content: string;
  special: boolean;
  lstrip?: boolean;
  rstrip?: boolean;
  single_word?: boolean;
}

/** GPT-2's reversible byte to printable-character map. */
const byteToChar: string[] = (() => {
  const keep: number[] = [];
  for (let b = 33; b <= 126; b++) keep.push(b);
  for (let b = 161; b <= 172; b++) keep.push(b);
  for (let b = 174; b <= 255; b++) keep.push(b);
  const out: string[] = [];
  let extra = 0;
  for (let b = 0; b < 256; b++) out[b] = String.fromCodePoint(keep.includes(b) ? b : 256 + extra++);
  return out;
})();
const charToByte = new Map(byteToChar.map((c, b) => [c, b]));

const gpt2Pattern =
  "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

/** Oniguruma/Rust regex syntax to JavaScript: inline `(?i:...)` and possessive quantifiers. */
export function toJsRegex(src: string): RegExp {
  // Possessive `?+ *+ ++` become greedy (an unescaped quantifier followed by `+`).
  let out = src.replace(/(?<!\\)([?*+])\+/g, "$1");
  out = out.replace(/\(\?i:((?:[^()\\]|\\.)*)\)/g, (_, body: string) => {
    let inClass = false;
    let r = "";
    for (let i = 0; i < body.length; i++) {
      const c = body[i]!;
      if (c === "\\") {
        r += c + body[++i]!;
        continue;
      }
      if (c === "[") inClass = true;
      if (c === "]") inClass = false;
      r += !inClass && /[a-z]/i.test(c) ? `[${c.toLowerCase()}${c.toUpperCase()}]` : c;
    }
    return `(?:${r})`;
  });
  return new RegExp(out, "gu");
}

type Piece = string;

function splitWith(re: RegExp, text: string, behavior: string, invert: boolean): Piece[] {
  // Segments of text, each a delimiter (a pattern match, or with `invert` a non-match) or not.
  const segs: { s: string; d: boolean }[] = [];
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (!m[0]) continue;
    if (m.index > last) segs.push({ s: text.slice(last, m.index), d: invert });
    segs.push({ s: m[0], d: !invert });
    last = m.index + m[0].length;
  }
  if (last < text.length) segs.push({ s: text.slice(last), d: invert });
  const out: Piece[] = [];
  let carry = "";
  let prevDelim = false;
  for (const { s, d } of segs) {
    if (!d) {
      out.push(carry + s);
      carry = "";
      prevDelim = false;
      continue;
    }
    switch (behavior) {
      case "Removed":
        break;
      case "MergedWithPrevious":
        if (out.length && !prevDelim) out[out.length - 1] += s;
        else out.push(s);
        break;
      case "MergedWithNext":
        carry += s;
        break;
      case "Contiguous":
        if (prevDelim && out.length) out[out.length - 1] += s;
        else out.push(s);
        break;
      default:
        out.push(s);
    }
    prevDelim = true;
  }
  if (carry) out.push(carry);
  return out;
}

function patternOf(p: Json): RegExp {
  const pat = p.pattern as { String?: string; Regex?: string };
  return pat.Regex !== undefined
    ? toJsRegex(pat.Regex)
    : new RegExp(pat.String!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gu");
}

export class Tokenizer {
  readonly vocab = new Map<string, number>();
  readonly tokens: string[] = [];
  readonly added: AddedToken[];
  readonly specialIds = new Set<number>();
  readonly #ranks = new Map<string, number>();
  readonly #model: Json;
  readonly #norm: Json | null;
  readonly #pre: Json | null;
  readonly #dec: Json | null;
  readonly #addedRe: RegExp | null;
  readonly #addedByText = new Map<string, AddedToken>();
  readonly #cache = new Map<string, number[]>();
  readonly #byteLevel: boolean;

  constructor(json: Json) {
    this.#model = json.model as Json;
    if (this.#model.type !== "BPE")
      throw new Error(`unsupported tokenizer model ${String(this.#model.type)}`);
    for (const [t, id] of Object.entries(this.#model.vocab as Record<string, number>)) {
      this.vocab.set(t, id);
      this.tokens[id] = t;
    }
    (this.#model.merges as (string | [string, string])[]).forEach((m, i) => {
      const [a, b] = typeof m === "string" ? m.split(" ") : m;
      this.#ranks.set(`${a}\u0000${b}`, i);
    });
    this.added = (json.added_tokens as AddedToken[] | undefined) ?? [];
    for (const t of this.added) {
      this.vocab.set(t.content, t.id);
      this.tokens[t.id] = t.content;
      this.#addedByText.set(t.content, t);
      if (t.special) this.specialIds.add(t.id);
    }
    const sorted = this.added.toSorted((a, b) => b.content.length - a.content.length);
    this.#addedRe = sorted.length
      ? new RegExp(
          sorted.map((t) => t.content.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"),
          "gu",
        )
      : null;
    this.#norm = (json.normalizer as Json | null) ?? null;
    this.#pre = (json.pre_tokenizer as Json | null) ?? null;
    this.#dec = (json.decoder as Json | null) ?? null;
    this.#byteLevel =
      JSON.stringify(this.#pre ?? {}).includes('"ByteLevel"') ||
      JSON.stringify(this.#dec ?? {}).includes('"ByteLevel"');
  }

  static async fromUrl(url: string): Promise<Tokenizer> {
    return new Tokenizer((await (await fetch(url)).json()) as Json);
  }

  get size(): number {
    return this.tokens.length;
  }

  idOf(token: string): number | undefined {
    return this.vocab.get(token);
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    let last = 0;
    const plain = (s: string) => {
      if (s) for (const id of this.#encodeOrdinary(s)) ids.push(id);
    };
    if (this.#addedRe) {
      for (const m of text.matchAll(this.#addedRe)) {
        const t = this.#addedByText.get(m[0])!;
        let before = text.slice(last, m.index);
        if (t.lstrip) before = before.trimEnd();
        plain(before);
        ids.push(t.id);
        last = m.index + m[0].length;
        if (t.rstrip) while (last < text.length && /\s/.test(text[last]!)) last++;
      }
    }
    plain(text.slice(last));
    return ids;
  }

  #normalize(s: string, n: Json | null = this.#norm): string {
    if (!n) return s;
    switch (n.type) {
      case "Sequence":
        return (n.normalizers as Json[]).reduce((acc, x) => this.#normalize(acc, x), s);
      case "NFC":
      case "NFD":
      case "NFKC":
      case "NFKD":
        return s.normalize(n.type);
      case "Lowercase":
        return s.toLowerCase();
      case "Prepend":
        return (n.prepend as string) + s;
      case "Replace":
        return s.replace(patternOf(n), n.content as string);
      case "Strip":
        return n.strip_left !== false && n.strip_right !== false
          ? s.trim()
          : n.strip_left !== false
            ? s.trimStart()
            : s.trimEnd();
      default:
        return s;
    }
  }

  #preTokenize(pieces: Piece[], p: Json | null = this.#pre): Piece[] {
    if (!p) return pieces;
    switch (p.type) {
      case "Sequence":
        return (p.pretokenizers as Json[]).reduce((acc, x) => this.#preTokenize(acc, x), pieces);
      case "Split":
        return pieces.flatMap((s) =>
          splitWith(patternOf(p), s, p.behavior as string, (p.invert as boolean) ?? false),
        );
      case "ByteLevel": {
        const re = toJsRegex(gpt2Pattern);
        const split =
          p.use_regex === false
            ? pieces
            : pieces.flatMap((s) =>
                splitWith(
                  re,
                  (p.add_prefix_space && !s.startsWith(" ") ? " " : "") + s,
                  "Isolated",
                  false,
                ),
              );
        return split.map((s) =>
          Array.from(new TextEncoder().encode(s), (b) => byteToChar[b]!).join(""),
        );
      }
      case "Metaspace": {
        const rep = (p.replacement as string) ?? "▁";
        const scheme =
          (p.prepend_scheme as string) ?? (p.add_prefix_space === false ? "never" : "always");
        return pieces.flatMap((s, i) => {
          let t = s.replaceAll(" ", rep);
          if ((scheme === "always" || (scheme === "first" && i === 0)) && !t.startsWith(rep))
            t = rep + t;
          return p.split === false
            ? [t]
            : splitWith(new RegExp(`(?=${rep})`, "gu"), t, "Isolated", false).filter(Boolean);
        });
      }
      case "Digits":
        return pieces.flatMap((s) =>
          splitWith(p.individual_digits ? /\p{N}/gu : /\p{N}+/gu, s, "Isolated", false),
        );
      case "Whitespace":
        return pieces.flatMap((s) => s.match(/\w+|[^\w\s]+/gu) ?? []);
      case "WhitespaceSplit":
        return pieces.flatMap((s) => s.split(/\s+/u).filter(Boolean));
      case "Punctuation":
        return pieces.flatMap((s) => splitWith(/\p{P}/gu, s, "Isolated", false));
      default:
        return pieces;
    }
  }

  #encodeOrdinary(text: string): number[] {
    const out: number[] = [];
    for (const word of this.#preTokenize([this.#normalize(text)])) {
      let ids = this.#cache.get(word);
      if (!ids) {
        ids = this.#bpe(word);
        if (this.#cache.size > 50_000) this.#cache.clear();
        this.#cache.set(word, ids);
      }
      out.push(...ids);
    }
    return out;
  }

  #bpe(word: string): number[] {
    const whole = this.vocab.get(word);
    if (whole !== undefined && (this.#model.ignore_merges || [...word].length === 1))
      return [whole];
    let sym = [...word];
    for (;;) {
      let best = Infinity;
      let at = -1;
      for (let i = 0; i < sym.length - 1; i++) {
        const r = this.#ranks.get(`${sym[i]}\u0000${sym[i + 1]}`);
        if (r !== undefined && r < best) {
          best = r;
          at = i;
        }
      }
      if (at < 0) break;
      const merged = sym[at]! + sym[at + 1]!;
      const next: string[] = [];
      for (let i = 0; i < sym.length; i++) {
        if (i < sym.length - 1 && sym[i] === sym[at] && sym[i + 1] === sym[at + 1]) {
          next.push(merged);
          i++;
        } else next.push(sym[i]!);
      }
      sym = next;
    }
    const ids: number[] = [];
    for (const s of sym) {
      const id = this.vocab.get(s);
      if (id !== undefined) ids.push(id);
      else if (this.#model.byte_fallback) {
        for (const b of new TextEncoder().encode(s)) {
          const bid = this.vocab.get(`<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`);
          if (bid !== undefined) ids.push(bid);
        }
      } else if (this.#model.unk_token !== undefined && this.#model.unk_token !== null) {
        const unk = this.vocab.get(this.#model.unk_token as string);
        if (unk !== undefined) ids.push(unk);
      }
    }
    return ids;
  }

  decode(ids: number[], opts: { skipSpecial?: boolean } = {}): string {
    const toks = ids
      .filter((id) => !(opts.skipSpecial && this.specialIds.has(id)))
      .map((id) => this.tokens[id] ?? "");
    return this.#decodeTokens(toks, ids);
  }

  #decodeTokens(toks: string[], ids: number[]): string {
    // Added tokens are literal text; everything else goes through the decoder chain.
    const out: string[] = [];
    let run: string[] = [];
    const flush = () => {
      if (run.length) out.push(this.#applyDecoder(run).join(""));
      run = [];
    };
    toks.forEach((t, i) => {
      if (this.#addedByText.has(t) && this.specialIds.has(ids[i]!)) {
        flush();
        out.push(t);
      } else run.push(t);
    });
    flush();
    return out.join("");
  }

  #applyDecoder(toks: string[], d: Json | null = this.#dec): string[] {
    if (!d) return this.#byteLevel ? [bytesToText(toks.join(""))] : toks;
    switch (d.type) {
      case "Sequence":
        return (d.decoders as Json[]).reduce((acc, x) => this.#applyDecoder(acc, x), toks);
      case "ByteLevel":
        return [bytesToText(toks.join(""))];
      case "Metaspace": {
        const rep = (d.replacement as string) ?? "▁";
        return toks.map((t, i) => {
          const s = t.replaceAll(rep, " ");
          return i === 0 && d.prepend_scheme !== "never" && s.startsWith(" ") ? s.slice(1) : s;
        });
      }
      case "Replace":
        return toks.map((t) => t.replace(patternOf(d), d.content as string));
      case "ByteFallback": {
        const out: string[] = [];
        let bytes: number[] = [];
        const flush = () => {
          if (bytes.length) out.push(new TextDecoder().decode(new Uint8Array(bytes)));
          bytes = [];
        };
        for (const t of toks) {
          const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(t);
          if (m) bytes.push(parseInt(m[1]!, 16));
          else {
            flush();
            out.push(t);
          }
        }
        flush();
        return out;
      }
      case "Fuse":
        return [toks.join("")];
      case "Strip": {
        const n = (d.start as number) ?? 0;
        return toks.map((t) => t.slice(n, t.length - ((d.stop as number) ?? 0)));
      }
      default:
        return toks;
    }
  }

  /** Incremental decoding for streaming: returns the text each new token completes. */
  streamer(opts: { skipSpecial?: boolean } = {}): (id: number) => string {
    const ids: number[] = [];
    let prefix = 0;
    let read = 0;
    return (id) => {
      ids.push(id);
      const before = this.decode(ids.slice(prefix, read), opts);
      const all = this.decode(ids.slice(prefix), opts);
      if (all.length <= before.length || all.endsWith("�")) return "";
      prefix = read;
      read = ids.length;
      return all.slice(before.length);
    };
  }
}

function bytesToText(s: string): string {
  const bytes = new Uint8Array([...s].map((c) => charToByte.get(c) ?? 63));
  return new TextDecoder().decode(bytes);
}

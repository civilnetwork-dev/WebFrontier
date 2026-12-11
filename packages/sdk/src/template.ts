/**
 * Chat templates: the Jinja subset Hugging Face chat templates use, with transformers'
 * environment (trim_blocks, lstrip_blocks, loop controls, `raise_exception`, `strftime_now`,
 * Python-style `tojson`). Values follow Python semantics where templates notice the difference.
 */

type Value = unknown;
type Scope = Map<string, Value>;

class Undefined {
  toString(): string {
    return "";
  }
}
const undef = new Undefined();

class Namespace {
  readonly attrs: Record<string, Value>;
  constructor(attrs: Record<string, Value>) {
    this.attrs = attrs;
  }
}

class Macro {
  readonly params: { name: string; def?: Expr }[];
  readonly body: Node[];
  readonly closure: Scope[];
  constructor(params: { name: string; def?: Expr }[], body: Node[], closure: Scope[]) {
    this.params = params;
    this.body = body;
    this.closure = closure;
  }
}

class LoopSignal {
  readonly kind: "break" | "continue";
  constructor(kind: "break" | "continue") {
    this.kind = kind;
  }
}

export class TemplateError extends Error {}

// ---------------------------------------------------------------- lexing

type Tok = { t: "text"; v: string } | { t: "expr"; v: string } | { t: "stmt"; v: string };

/** Split a template into text and tags; tag ends inside string literals do not count. */
function lex(src: string): Tok[] {
  const out: Tok[] = [];
  let pos = 0;
  let stripNext = false;
  let trimNewline = false;
  const closer: Record<string, string> = { "{{": "}}", "{%": "%}", "{#": "#}" };
  while (pos <= src.length) {
    const open = src.slice(pos).search(/\{[{%#]/);
    const start = open < 0 ? src.length : pos + open;
    let text = src.slice(pos, start);
    if (stripNext) text = text.replace(/^\s+/, "");
    else if (trimNewline) text = text.replace(/^\r?\n/, "");
    if (open < 0) {
      if (text) out.push({ t: "text", v: text });
      break;
    }
    const kind = src.slice(start, start + 2);
    const isExpr = kind === "{{";
    let at = start + 2;
    const lead = src[at] === "-" || src[at] === "+" ? src[at++] : "";
    // Find the closer outside quotes.
    let quote = "";
    let end = -1;
    for (let k = at; k < src.length; k++) {
      const c = src[k]!;
      if (quote) {
        if (c === "\\") k++;
        else if (c === quote) quote = "";
      } else if ((c === '"' || c === "'") && kind !== "{#") quote = c;
      else if (src.startsWith(closer[kind]!, k)) {
        end = k;
        break;
      }
    }
    if (end < 0) throw new TemplateError(`unclosed ${kind}`);
    let body = src.slice(at, end);
    let trail = "";
    if (body.endsWith("-") || body.endsWith("+")) {
      trail = body.at(-1)!;
      body = body.slice(0, -1);
    }
    if (lead === "-") text = text.replace(/\s+$/, "");
    else if (!isExpr && lead !== "+") text = text.replace(/(^|\n)[ \t]+$/, "$1"); // lstrip_blocks
    if (text) out.push({ t: "text", v: text });
    if (kind === "{{") out.push({ t: "expr", v: body });
    else if (kind === "{%") out.push({ t: "stmt", v: body.trim() });
    stripNext = trail === "-";
    trimNewline = !isExpr && trail !== "+"; // trim_blocks
    pos = end + 2;
  }
  return out;
}

// ---------------------------------------------------------------- expressions

type Expr =
  | { k: "lit"; v: Value }
  | { k: "name"; n: string }
  | { k: "list"; items: Expr[] }
  | { k: "dict"; items: [Expr, Expr][] }
  | { k: "attr"; o: Expr; n: string }
  | { k: "index"; o: Expr; i: Expr }
  | { k: "slice"; o: Expr; a?: Expr; b?: Expr; c?: Expr }
  | { k: "call"; f: Expr; args: Expr[]; kw: [string, Expr][] }
  | { k: "filter"; o: Expr; n: string; args: Expr[]; kw: [string, Expr][] }
  | { k: "test"; o: Expr; n: string; args: Expr[]; neg: boolean }
  | { k: "un"; op: string; o: Expr }
  | { k: "bin"; op: string; a: Expr; b: Expr }
  | { k: "cond"; c: Expr; a: Expr; b?: Expr };

const tokenRe =
  /\s*(?:(\d+(?:\.\d+)?)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|([A-Za-z_][A-Za-z0-9_]*)|(\/\/|\*\*|==|!=|<=|>=|[-+*/%~<>()[\]{}.,:|=!]))/y;

function tokenize(src: string): string[] {
  const out: string[] = [];
  tokenRe.lastIndex = 0;
  while (tokenRe.lastIndex < src.length) {
    if (/^\s*$/.test(src.slice(tokenRe.lastIndex))) break;
    const m = tokenRe.exec(src);
    if (!m)
      throw new TemplateError(
        `cannot parse ${JSON.stringify(src.slice(tokenRe.lastIndex, tokenRe.lastIndex + 20))}`,
      );
    out.push(m[0].trim());
  }
  return out;
}

function unquote(s: string): string {
  return s.slice(1, -1).replace(/\\(u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)/gs, (_, e: string) => {
    if (e[0] === "u" || e[0] === "x") return String.fromCharCode(parseInt(e.slice(1), 16));
    return ({ n: "\n", t: "\t", r: "\r", "0": "\0" } as Record<string, string>)[e] ?? e;
  });
}

class Parser {
  i = 0;
  readonly t: string[];
  constructor(t: string[]) {
    this.t = t;
  }

  peek(o = 0): string | undefined {
    return this.t[this.i + o];
  }
  next(): string {
    const v = this.t[this.i++];
    if (v === undefined) throw new TemplateError("unexpected end of expression");
    return v;
  }
  eat(v: string): boolean {
    if (this.t[this.i] === v) {
      this.i++;
      return true;
    }
    return false;
  }
  want(v: string): void {
    if (!this.eat(v)) throw new TemplateError(`expected ${v}, got ${this.peek() ?? "end"}`);
  }
  done(): boolean {
    return this.i >= this.t.length;
  }

  expr(): Expr {
    const a = this.or();
    if (this.peek() === "if") {
      this.i++;
      const c = this.or();
      if (this.eat("else")) return { k: "cond", c, a, b: this.expr() };
      return { k: "cond", c, a };
    }
    return a;
  }
  or(): Expr {
    let a = this.and();
    while (this.eat("or")) a = { k: "bin", op: "or", a, b: this.and() };
    return a;
  }
  and(): Expr {
    let a = this.not();
    while (this.eat("and")) a = { k: "bin", op: "and", a, b: this.not() };
    return a;
  }
  not(): Expr {
    if (this.peek() === "not" && this.peek(1) !== "in") {
      this.i++;
      return { k: "un", op: "not", o: this.not() };
    }
    return this.compare();
  }
  compare(): Expr {
    let a = this.concat();
    for (;;) {
      const p = this.peek();
      if (
        p === "==" ||
        p === "!=" ||
        p === "<" ||
        p === ">" ||
        p === "<=" ||
        p === ">=" ||
        p === "in"
      ) {
        this.i++;
        a = { k: "bin", op: p, a, b: this.concat() };
      } else if (p === "not" && this.peek(1) === "in") {
        this.i += 2;
        a = { k: "un", op: "not", o: { k: "bin", op: "in", a, b: this.concat() } };
      } else return a;
    }
  }
  concat(): Expr {
    let a = this.sum();
    while (this.eat("~")) a = { k: "bin", op: "~", a, b: this.sum() };
    return a;
  }
  sum(): Expr {
    let a = this.product();
    for (let p = this.peek(); p === "+" || p === "-"; p = this.peek()) {
      this.i++;
      a = { k: "bin", op: p, a, b: this.product() };
    }
    return a;
  }
  product(): Expr {
    let a = this.unary();
    for (let p = this.peek(); p === "*" || p === "/" || p === "//" || p === "%"; p = this.peek()) {
      this.i++;
      a = { k: "bin", op: p, a, b: this.unary() };
    }
    return a;
  }
  unary(): Expr {
    if (this.eat("-")) return { k: "un", op: "-", o: this.unary() };
    if (this.eat("+")) return this.unary();
    return this.postfix(this.primary());
  }
  args(): { args: Expr[]; kw: [string, Expr][] } {
    const args: Expr[] = [];
    const kw: [string, Expr][] = [];
    while (!this.eat(")")) {
      if (this.eat("**")) kw.push(["**", this.expr()]);
      else if (/^[A-Za-z_]/.test(this.peek() ?? "") && this.peek(1) === "=") {
        const n = this.next();
        this.i++;
        kw.push([n, this.expr()]);
      } else args.push(this.expr());
      if (!this.eat(",")) {
        this.want(")");
        break;
      }
    }
    return { args, kw };
  }
  postfix(o: Expr): Expr {
    for (;;) {
      if (this.eat(".")) {
        const n = this.next();
        o = /^\d+$/.test(n)
          ? { k: "index", o, i: { k: "lit", v: Number(n) } }
          : { k: "attr", o, n };
      } else if (this.eat("[")) {
        let a: Expr | undefined;
        if (this.peek() !== ":") a = this.expr();
        if (this.eat(":")) {
          const s: Expr & { k: "slice" } = { k: "slice", o };
          if (a) s.a = a;
          if (this.peek() !== "]" && this.peek() !== ":") s.b = this.expr();
          if (this.eat(":") && this.peek() !== "]") s.c = this.expr();
          this.want("]");
          o = s;
        } else {
          this.want("]");
          o = { k: "index", o, i: a! };
        }
      } else if (this.eat("(")) o = { k: "call", f: o, ...this.args() };
      else if (this.eat("|")) {
        const n = this.next();
        o = this.eat("(")
          ? { k: "filter", o, n, ...this.args() }
          : { k: "filter", o, n, args: [], kw: [] };
      } else if (this.peek() === "is") {
        this.i++;
        const neg = this.eat("not");
        const n = this.next();
        let args: Expr[] = [];
        if (this.eat("(")) args = this.args().args;
        else if (
          !this.done() &&
          !["and", "or", "else", "if", ")", "]", ",", "}", ":"].includes(this.peek()!)
        )
          args = [this.primary()];
        o = { k: "test", o, n, args, neg };
      } else return o;
    }
  }
  primary(): Expr {
    const v = this.next();
    if (/^\d|^\.\d/.test(v)) return { k: "lit", v: Number(v) };
    if (v[0] === '"' || v[0] === "'") {
      let s = unquote(v);
      while (this.peek()?.[0] === '"' || this.peek()?.[0] === "'") s += unquote(this.next());
      return { k: "lit", v: s };
    }
    if (v === "true" || v === "True") return { k: "lit", v: true };
    if (v === "false" || v === "False") return { k: "lit", v: false };
    if (v === "none" || v === "None") return { k: "lit", v: null };
    if (v === "(") {
      if (this.eat(")")) return { k: "list", items: [] };
      const e = this.expr();
      if (this.eat(",")) {
        const items = [e];
        while (!this.eat(")")) {
          items.push(this.expr());
          if (!this.eat(",")) {
            this.want(")");
            break;
          }
        }
        return { k: "list", items };
      }
      this.want(")");
      return e;
    }
    if (v === "[") {
      const items: Expr[] = [];
      while (!this.eat("]")) {
        items.push(this.expr());
        if (!this.eat(",")) {
          this.want("]");
          break;
        }
      }
      return { k: "list", items };
    }
    if (v === "{") {
      const items: [Expr, Expr][] = [];
      while (!this.eat("}")) {
        const key = this.expr();
        this.want(":");
        items.push([key, this.expr()]);
        if (!this.eat(",")) {
          this.want("}");
          break;
        }
      }
      return { k: "dict", items };
    }
    if (/^[A-Za-z_]/.test(v)) return { k: "name", n: v };
    throw new TemplateError(`unexpected ${v}`);
  }
}

function parseExpr(src: string): Expr {
  try {
    const p = new Parser(tokenize(src));
    const e = p.expr();
    if (!p.done()) throw new TemplateError(`unexpected ${p.peek()}`);
    return e;
  } catch (e) {
    throw new TemplateError(`${(e as Error).message} in {{ ${src.trim().slice(0, 120)} }}`);
  }
}

// ---------------------------------------------------------------- statements

type Node =
  | { k: "text"; v: string }
  | { k: "out"; e: Expr }
  | { k: "if"; branches: { c: Expr | null; body: Node[] }[] }
  | { k: "for"; targets: string[]; iter: Expr; cond?: Expr; body: Node[]; else: Node[] }
  | { k: "set"; target: string[]; e: Expr }
  | { k: "setblock"; target: string; body: Node[] }
  | { k: "macro"; name: string; params: { name: string; def?: Expr }[]; body: Node[] }
  | { k: "break" }
  | { k: "continue" };

function parse(toks: Tok[]): Node[] {
  let i = 0;
  const block = (ends: string[]): { body: Node[]; end: string } => {
    const body: Node[] = [];
    while (i < toks.length) {
      const t = toks[i++]!;
      if (t.t === "text") body.push({ k: "text", v: t.v });
      else if (t.t === "expr") body.push({ k: "out", e: parseExpr(t.v) });
      else {
        const word = t.v.split(/\s+/, 1)[0]!;
        const rest = t.v.slice(word.length).trim();
        if (ends.includes(word)) {
          i--;
          return { body, end: word };
        }
        switch (word) {
          case "if": {
            const branches: { c: Expr | null; body: Node[] }[] = [];
            let cond: Expr | null = parseExpr(rest);
            for (;;) {
              const b = block(["elif", "else", "endif"]);
              branches.push({ c: cond, body: b.body });
              const end = toks[i++] as Tok & { t: "stmt" };
              if (b.end === "endif") break;
              cond = b.end === "elif" ? parseExpr(end.v.slice(4)) : null;
            }
            body.push({ k: "if", branches });
            break;
          }
          case "for": {
            // `targets in iterable [if cond]`: the iterable has no top-level conditional.
            const p = new Parser(tokenize(rest));
            const targets: string[] = [];
            while (p.peek() !== "in") {
              const tok = p.next();
              if (tok !== "," && tok !== "(" && tok !== ")") targets.push(tok);
            }
            p.want("in");
            const iter = p.or();
            const cond = p.eat("if") ? p.expr() : undefined;
            const b = block(["else", "endfor"]);
            i++;
            let other: Node[] = [];
            if (b.end === "else") {
              other = block(["endfor"]).body;
              i++;
            }
            const node: Node & { k: "for" } = {
              k: "for",
              targets,
              iter,
              body: b.body,
              else: other,
            };
            if (cond) node.cond = cond;
            body.push(node);
            break;
          }
          case "set": {
            const setTag = /^([^=]+?)\s*=(?!=)\s*([\s\S]+)$/.exec(rest);
            if (setTag)
              body.push({
                k: "set",
                target: setTag[1]!.split(",").map((s) => s.trim()),
                e: parseExpr(setTag[2]!),
              });
            else {
              const b = block(["endset"]);
              i++;
              body.push({ k: "setblock", target: rest, body: b.body });
            }
            break;
          }
          case "macro": {
            const m = /^(\w+)\s*\(([\s\S]*)\)$/.exec(rest);
            if (!m) throw new TemplateError(`bad macro: ${rest}`);
            const params = m[2]!.trim()
              ? m[2]!.split(",").map((p) => {
                  const [n, d] = p.split("=").map((s) => s.trim());
                  return d !== undefined ? { name: n!, def: parseExpr(d) } : { name: n! };
                })
              : [];
            const b = block(["endmacro"]);
            i++;
            body.push({ k: "macro", name: m[1]!, params, body: b.body });
            break;
          }
          case "break":
          case "continue":
            body.push({ k: word });
            break;
          case "generation":
          case "endgeneration":
          case "raw":
          case "endraw":
            break;
          default:
            throw new TemplateError(`unsupported tag {% ${word} %}`);
        }
      }
    }
    return { body, end: "" };
  };
  return block([]).body;
}

// ---------------------------------------------------------------- evaluation

const isObj = (v: Value): v is Record<string, Value> =>
  typeof v === "object" &&
  v !== null &&
  !Array.isArray(v) &&
  !(v instanceof Undefined) &&
  !(v instanceof Namespace);

function truthy(v: Value): boolean {
  if (v instanceof Undefined || v === null || v === false || v === 0 || v === "") return false;
  if (Array.isArray(v)) return v.length > 0;
  if (isObj(v)) return Object.keys(v).length > 0;
  return true;
}

/** Python's json.dumps(ensure_ascii=False): its separators and indentation. */
export function pyJson(v: Value, indent?: number, separators = [", ", ": "], depth = 0): string {
  if (v instanceof Undefined || v === undefined) return "null";
  if (v instanceof Namespace) return pyJson(v.attrs, indent, separators, depth);
  if (Array.isArray(v) || isObj(v)) {
    const inner = (x: Value) => pyJson(x, indent, separators, depth + 1);
    const entries = Array.isArray(v)
      ? v.map(inner)
      : Object.entries(v).map(([k, x]) => JSON.stringify(k) + separators[1] + inner(x));
    const [open, close] = Array.isArray(v) ? ["[", "]"] : ["{", "}"];
    if (entries.length === 0) return open + close;
    if (indent === undefined) return open + entries.join(separators[0]) + close;
    const pad = " ".repeat(indent * (depth + 1));
    return `${open}\n${pad}${entries.join(`,\n${pad}`)}\n${" ".repeat(indent * depth)}${close}`;
  }
  if (typeof v === "number" && !Number.isFinite(v))
    return v > 0 ? "Infinity" : v < 0 ? "-Infinity" : "NaN";
  return JSON.stringify(v);
}

function pyStr(v: Value): string {
  if (v instanceof Undefined || v === undefined) return "";
  if (v === null) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  if (typeof v === "string") return v;
  if (typeof v === "number") return String(v);
  return pyRepr(v);
}

function pyRepr(v: Value): string {
  if (typeof v === "string")
    return `'${v.replace(/\\/g, "\\\\").replace(/'/g, "\\'").replace(/\n/g, "\\n")}'`;
  if (Array.isArray(v)) return `[${v.map(pyRepr).join(", ")}]`;
  if (isObj(v))
    return `{${Object.entries(v)
      .map(([k, x]) => `${pyRepr(k)}: ${pyRepr(x)}`)
      .join(", ")}}`;
  return pyStr(v);
}

function eq(a: Value, b: Value): boolean {
  if (Array.isArray(a) && Array.isArray(b))
    return a.length === b.length && a.every((x, i) => eq(x, b[i]));
  if (a instanceof Undefined && b instanceof Undefined) return true;
  return a === b;
}

function listOf(v: Value): Value[] {
  if (Array.isArray(v)) return v;
  if (typeof v === "string") return [...v];
  if (isObj(v)) return Object.keys(v);
  if (v instanceof Undefined || v === null) return [];
  throw new TemplateError(`${pyStr(v)} is not iterable`);
}

/** A regex character class for Python's strip(chars): the given characters, or whitespace. */
const chars = (c: Value) => (typeof c === "string" ? `[${c.replace(/[\]\\^-]/g, "\\$&")}]` : "\\s");

function strMethod(s: string, n: string): ((...a: Value[]) => Value) | undefined {
  const m: Record<string, (...a: Value[]) => Value> = {
    strip: (c) => s.replace(new RegExp(`^${chars(c)}+|${chars(c)}+$`, "g"), ""),
    lstrip: (c) => s.replace(new RegExp(`^${chars(c)}+`), ""),
    rstrip: (c) => s.replace(new RegExp(`${chars(c)}+$`), ""),
    startswith: (p) =>
      Array.isArray(p) ? p.some((x) => s.startsWith(x as string)) : s.startsWith(p as string),
    endswith: (p) =>
      Array.isArray(p) ? p.some((x) => s.endsWith(x as string)) : s.endsWith(p as string),
    split: (sep, max) => {
      const parts =
        sep === undefined || sep === null
          ? s.trim().split(/\s+/).filter(Boolean)
          : s.split(sep as string);
      if (typeof max === "number" && max >= 0 && parts.length > max + 1)
        return [...parts.slice(0, max), parts.slice(max).join(sep as string)];
      return parts;
    },
    rsplit: (sep, max) => {
      const parts = s.split(sep as string);
      if (typeof max === "number" && max >= 0 && parts.length > max + 1)
        return [
          parts.slice(0, parts.length - max).join(sep as string),
          ...parts.slice(parts.length - max),
        ];
      return parts;
    },
    replace: (a, b, count) => {
      if (typeof count !== "number") return s.split(a as string).join(b as string);
      let out = s;
      for (let k = 0; k < count; k++) out = out.replace(a as string, b as string);
      return out;
    },
    upper: () => s.toUpperCase(),
    lower: () => s.toLowerCase(),
    title: () => s.replace(/\w\S*/g, (w) => w[0]!.toUpperCase() + w.slice(1).toLowerCase()),
    capitalize: () => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase(),
    find: (x) => s.indexOf(x as string),
    count: (x) => s.split(x as string).length - 1,
    join: (xs) => listOf(xs).map(pyStr).join(s),
    splitlines: () => s.split(/\r?\n/),
    isdigit: () => /^\d+$/.test(s),
    format: (...a) => {
      let k = 0;
      return s.replace(/\{\}/g, () => pyStr(a[k++]));
    },
  };
  return m[n];
}

const tests: Record<string, (v: Value, ...a: Value[]) => boolean> = {
  defined: (v) => !(v instanceof Undefined),
  undefined: (v) => v instanceof Undefined,
  none: (v) => v === null,
  string: (v) => typeof v === "string",
  number: (v) => typeof v === "number",
  integer: (v) => Number.isInteger(v),
  float: (v) => typeof v === "number" && !Number.isInteger(v),
  boolean: (v) => typeof v === "boolean",
  true: (v) => v === true,
  false: (v) => v === false,
  mapping: (v) => isObj(v) || v instanceof Namespace,
  iterable: (v) => Array.isArray(v) || typeof v === "string" || isObj(v),
  sequence: (v) => Array.isArray(v) || typeof v === "string",
  callable: (v) => typeof v === "function" || v instanceof Macro,
  odd: (v) => (v as number) % 2 === 1,
  even: (v) => (v as number) % 2 === 0,
  divisibleby: (v, n) => (v as number) % (n as number) === 0,
  eq: (v, x) => eq(v, x),
  equalto: (v, x) => eq(v, x),
  "==": (v, x) => eq(v, x),
  ne: (v, x) => !eq(v, x),
  in: (v, x) => contains(x, v),
  lower: (v) => typeof v === "string" && v === v.toLowerCase(),
  upper: (v) => typeof v === "string" && v === v.toUpperCase(),
};

function contains(hay: Value, needle: Value): boolean {
  if (typeof hay === "string") return hay.includes(needle as string);
  if (Array.isArray(hay)) return hay.some((x) => eq(x, needle));
  if (isObj(hay)) return Object.hasOwn(hay, needle as string);
  return false;
}

function attrOf(o: Value, n: string): Value {
  if (o instanceof Namespace) return Object.hasOwn(o.attrs, n) ? o.attrs[n] : undef;
  if (typeof o === "string") return strMethod(o, n) ?? undef;
  if (Array.isArray(o)) {
    if (n === "append") return (x: Value) => void o.push(x);
    if (n === "pop") return (i?: Value) => (typeof i === "number" ? o.splice(i, 1)[0] : o.pop());
    if (n === "index") return (x: Value) => o.findIndex((y) => eq(x, y));
    if (n === "count") return (x: Value) => o.filter((y) => eq(x, y)).length;
    return undef;
  }
  if (isObj(o)) {
    if (Object.hasOwn(o, n)) return o[n];
    if (n === "items") return () => Object.entries(o);
    if (n === "keys") return () => Object.keys(o);
    if (n === "values") return () => Object.values(o);
    if (n === "get")
      return (k: Value, d: Value = null) => (Object.hasOwn(o, k as string) ? o[k as string] : d);
    return undef;
  }
  return undef;
}

function index(o: Value, i: Value): Value {
  if (Array.isArray(o) || typeof o === "string") {
    const n = i as number;
    const v = o[n < 0 ? o.length + n : n];
    return v === undefined ? undef : v;
  }
  if (isObj(o) || o instanceof Namespace) return attrOf(o, String(i));
  return undef;
}

class Ctx {
  out: string[] = [];
  scopes: Scope[];
  constructor(scopes: Scope[]) {
    this.scopes = scopes;
  }
  get(n: string): Value {
    for (let s = this.scopes.length - 1; s >= 0; s--)
      if (this.scopes[s]!.has(n)) return this.scopes[s]!.get(n);
    return undef;
  }
  set(n: string, v: Value): void {
    this.scopes[this.scopes.length - 1]!.set(n, v);
  }
}

function callValue(ctx: Ctx, f: Value, args: Value[], kw: Record<string, Value>): Value {
  if (typeof f === "function") return Object.keys(kw).length ? f(...args, kw) : f(...args);
  if (f instanceof Macro) {
    const scope: Scope = new Map();
    const inner = new Ctx([...f.closure, scope]);
    f.params.forEach((p, i) =>
      scope.set(
        p.name,
        i < args.length
          ? args[i]
          : Object.hasOwn(kw, p.name)
            ? kw[p.name]
            : p.def
              ? evaluate(inner, p.def)
              : undef,
      ),
    );
    run(inner, f.body);
    return inner.out.join("");
  }
  throw new TemplateError(`${pyStr(f)} is not callable`);
}

/** Jinja's order: numbers by value, strings without case unless `case_sensitive`. */
function sorted(xs: Value[], key: (x: Value) => Value, kw: Record<string, Value>): Value[] {
  const rank = (k: Value) =>
    typeof k === "number" ? k : kw.case_sensitive === true ? pyStr(k) : pyStr(k).toLowerCase();
  const sign = kw.reverse === true ? -1 : 1;
  return xs
    .map((x) => ({ x, k: rank(key(x)) }))
    .toSorted((a, b) => (a.k < b.k ? -sign : b.k < a.k ? sign : 0))
    .map((e) => e.x);
}

function applyFilter(n: string, v: Value, args: Value[], kw: Record<string, Value>): Value {
  switch (n) {
    case "trim":
      return pyStr(v).trim();
    case "tojson":
      return pyJson(
        v,
        (kw.indent ?? args[0]) as number | undefined,
        (kw.separators ?? undefined) as string[] | undefined,
      );
    case "length":
    case "count":
      return isObj(v) ? Object.keys(v).length : listOf(v).length;
    case "string":
      return pyStr(v);
    case "join": {
      const attr = (kw.attribute ?? args[1]) as string | undefined;
      return listOf(v)
        .map((x) => pyStr(attr ? attrOf(x, attr) : x))
        .join((args[0] as string) ?? "");
    }
    case "default":
    case "d": {
      // Only a missing argument means "": `default(none)` is None, which templates test for.
      const [fallback = "", orFalsy = kw.boolean] = args;
      return v instanceof Undefined || (orFalsy === true && !truthy(v)) ? fallback : v;
    }
    case "lower":
      return pyStr(v).toLowerCase();
    case "upper":
      return pyStr(v).toUpperCase();
    case "title":
      return strMethod(pyStr(v), "title")!();
    case "capitalize":
      return strMethod(pyStr(v), "capitalize")!();
    case "replace":
      return pyStr(v)
        .split(args[0] as string)
        .join(args[1] as string);
    case "first":
      return listOf(v)[0] ?? undef;
    case "last":
      return listOf(v).at(-1) ?? undef;
    case "list":
      return [...listOf(v)];
    case "reverse":
      return typeof v === "string" ? [...v].toReversed().join("") : listOf(v).toReversed();
    case "sort":
      return sorted(
        listOf(v),
        (x) => (kw.attribute === undefined ? x : attrOf(x, kw.attribute as string)),
        { reverse: args[0], ...kw },
      );
    case "dictsort":
      return sorted(
        isObj(v) ? Object.entries(v) : [],
        (e) => (e as Value[])[kw.by === "value" ? 1 : 0],
        kw,
      );
    case "unique":
      return listOf(v).filter((x, i, a) => a.findIndex((y) => eq(x, y)) === i);
    case "items":
      return isObj(v) ? Object.entries(v) : [];
    case "int":
      return Math.trunc(Number(v)) || 0;
    case "float":
      return Number(v) || 0;
    case "abs":
      return Math.abs(v as number);
    case "round":
      return Number((v as number).toFixed((args[0] as number) ?? 0));
    case "safe":
    case "e":
    case "escape":
      return v;
    case "indent": {
      const w = typeof args[0] === "number" ? " ".repeat(args[0]) : ((args[0] as string) ?? "    ");
      const lines = pyStr(v).split("\n");
      return lines
        .map((l, i) => (i === 0 && !(args[1] ?? kw.first) ? l : l ? w + l : l))
        .join("\n");
    }
    case "map": {
      if (kw.attribute !== undefined)
        return listOf(v).map((x) => attrOf(x, kw.attribute as string));
      return listOf(v).map((x) => applyFilter(args[0] as string, x, args.slice(1), {}));
    }
    case "select":
    case "reject": {
      const t = tests[args[0] as string] ?? truthy;
      return listOf(v).filter(
        (x) => (args[0] ? t(x, ...args.slice(1)) : truthy(x)) === (n === "select"),
      );
    }
    case "selectattr":
    case "rejectattr": {
      const t = args[1] ? tests[args[1] as string]! : (x: Value) => truthy(x);
      return listOf(v).filter(
        (x) => t(attrOf(x, args[0] as string), ...args.slice(2)) === (n === "selectattr"),
      );
    }
    case "wordcount":
      return pyStr(v).split(/\s+/).filter(Boolean).length;
    default:
      throw new TemplateError(`unknown filter ${n}`);
  }
}

function arith(op: string, a: Value, b: Value): Value {
  switch (op) {
    case "+":
      if (Array.isArray(a) && Array.isArray(b)) return [...a, ...b];
      if (typeof a === "string" || typeof b === "string") return pyStr(a) + pyStr(b);
      return (a as number) + (b as number);
    case "-":
      return (a as number) - (b as number);
    case "*":
      if (typeof a === "string") return a.repeat(b as number);
      return (a as number) * (b as number);
    case "/":
      return (a as number) / (b as number);
    case "//":
      return Math.floor((a as number) / (b as number));
    case "%":
      if (typeof a === "string") {
        const vals = Array.isArray(b) ? b : [b];
        let k = 0;
        return a.replace(/%[sd]/g, () => pyStr(vals[k++]));
      }
      return (((a as number) % (b as number)) + (b as number)) % (b as number);
    case "~":
      return pyStr(a) + pyStr(b);
    case "==":
      return eq(a, b);
    case "!=":
      return !eq(a, b);
    case "<":
      return (a as number) < (b as number);
    case ">":
      return (a as number) > (b as number);
    case "<=":
      return (a as number) <= (b as number);
    case ">=":
      return (a as number) >= (b as number);
    case "in":
      return contains(b, a);
  }
  throw new TemplateError(`unknown operator ${op}`);
}

function evaluate(ctx: Ctx, e: Expr): Value {
  switch (e.k) {
    case "lit":
      return e.v;
    case "name":
      return ctx.get(e.n);
    case "list":
      return e.items.map((x) => evaluate(ctx, x));
    case "dict":
      return Object.fromEntries(
        e.items.map(([k, v]) => [pyStr(evaluate(ctx, k)), evaluate(ctx, v)]),
      );
    case "attr":
      return attrOf(evaluate(ctx, e.o), e.n);
    case "index":
      return index(evaluate(ctx, e.o), evaluate(ctx, e.i));
    case "slice": {
      const o = evaluate(ctx, e.o);
      const arr = typeof o === "string" ? [...o] : listOf(o);
      const step = e.c ? (evaluate(ctx, e.c) as number) : 1;
      const len = arr.length;
      const norm = (x: number | undefined, d: number) =>
        x === undefined ? d : x < 0 ? Math.max(len + x, step < 0 ? -1 : 0) : Math.min(x, len);
      const a = norm(e.a ? (evaluate(ctx, e.a) as number) : undefined, step > 0 ? 0 : len - 1);
      const b = norm(e.b ? (evaluate(ctx, e.b) as number) : undefined, step > 0 ? len : -1);
      const out: Value[] = [];
      for (let i = a; step > 0 ? i < b : i > b; i += step) out.push(arr[i]);
      return typeof o === "string" ? out.join("") : out;
    }
    case "call": {
      const kw: Record<string, Value> = {};
      for (const [k, v] of e.kw) {
        const x = evaluate(ctx, v);
        if (k === "**") Object.assign(kw, x);
        else kw[k] = x;
      }
      return callValue(
        ctx,
        evaluate(ctx, e.f),
        e.args.map((a) => evaluate(ctx, a)),
        kw,
      );
    }
    case "filter":
      return applyFilter(
        e.n,
        evaluate(ctx, e.o),
        e.args.map((a) => evaluate(ctx, a)),
        Object.fromEntries(e.kw.map(([k, v]) => [k, evaluate(ctx, v)])),
      );
    case "test": {
      const t = tests[e.n];
      if (!t) throw new TemplateError(`unknown test ${e.n}`);
      return t(evaluate(ctx, e.o), ...e.args.map((a) => evaluate(ctx, a))) !== e.neg;
    }
    case "un": {
      const v = evaluate(ctx, e.o);
      return e.op === "not" ? !truthy(v) : -(v as number);
    }
    case "bin": {
      if (e.op === "and") {
        const a = evaluate(ctx, e.a);
        return truthy(a) ? evaluate(ctx, e.b) : a;
      }
      if (e.op === "or") {
        const a = evaluate(ctx, e.a);
        return truthy(a) ? a : evaluate(ctx, e.b);
      }
      return arith(e.op, evaluate(ctx, e.a), evaluate(ctx, e.b));
    }
    case "cond":
      return truthy(evaluate(ctx, e.c)) ? evaluate(ctx, e.a) : e.b ? evaluate(ctx, e.b) : undef;
  }
}

function assign(ctx: Ctx, targets: string[], v: Value): void {
  if (targets.length > 1) {
    const vs = listOf(v);
    targets.forEach((t, i) => assign(ctx, [t], vs[i]));
    return;
  }
  const t = targets[0]!;
  const dot = t.indexOf(".");
  if (dot > 0) {
    const ns = ctx.get(t.slice(0, dot));
    if (!(ns instanceof Namespace)) throw new TemplateError(`cannot set ${t}`);
    ns.attrs[t.slice(dot + 1)] = v;
  } else ctx.set(t, v);
}

function run(ctx: Ctx, nodes: Node[]): void {
  for (const n of nodes) {
    switch (n.k) {
      case "text":
        ctx.out.push(n.v);
        break;
      case "out":
        ctx.out.push(pyStr(evaluate(ctx, n.e)));
        break;
      case "if":
        for (const b of n.branches) {
          if (b.c === null || truthy(evaluate(ctx, b.c))) {
            run(ctx, b.body);
            break;
          }
        }
        break;
      case "for": {
        const src = evaluate(ctx, n.iter);
        let list = isObj(src) ? Object.keys(src) : listOf(src);
        if (n.cond) {
          list = list.filter((x) => {
            ctx.scopes.push(new Map());
            assign(ctx, n.targets, x);
            const keep = truthy(evaluate(ctx, n.cond!));
            ctx.scopes.pop();
            return keep;
          });
        }
        if (list.length === 0) {
          run(ctx, n.else);
          break;
        }
        const scope: Scope = new Map();
        ctx.scopes.push(scope);
        try {
          for (const [i, x] of list.entries()) {
            scope.set("loop", {
              index: i + 1,
              index0: i,
              revindex: list.length - i,
              revindex0: list.length - i - 1,
              first: i === 0,
              last: i === list.length - 1,
              length: list.length,
              previtem: i > 0 ? list[i - 1] : undef,
              nextitem: i < list.length - 1 ? list[i + 1] : undef,
            });
            assign(ctx, n.targets, x);
            try {
              run(ctx, n.body);
            } catch (s) {
              if (!(s instanceof LoopSignal)) throw s;
              if (s.kind === "break") break;
            }
          }
        } finally {
          ctx.scopes.pop();
        }
        break;
      }
      case "set":
        assign(ctx, n.target, evaluate(ctx, n.e));
        break;
      case "setblock": {
        const inner = new Ctx(ctx.scopes);
        run(inner, n.body);
        ctx.set(n.target, inner.out.join(""));
        break;
      }
      case "macro":
        ctx.set(n.name, new Macro(n.params, n.body, [...ctx.scopes]));
        break;
      case "break":
      case "continue":
        throw new LoopSignal(n.k);
    }
  }
}

/** A compiled chat template. */
export class ChatTemplate {
  readonly #nodes: Node[];

  constructor(source: string) {
    // As Jinja reads a template: any newline is "\n", and one at the very end is dropped.
    this.#nodes = parse(lex(source.replace(/\r\n?/g, "\n").replace(/\n$/, "")));
  }

  render(vars: Record<string, unknown>): string {
    const globals: Scope = new Map<string, Value>([
      [
        "raise_exception",
        (msg: Value) => {
          throw new TemplateError(pyStr(msg));
        },
      ],
      ["namespace", (kw: Record<string, Value> = {}) => new Namespace({ ...kw })],
      [
        "range",
        (a: number, b?: number, s = 1) => {
          const [lo, hi] = b === undefined ? [0, a] : [a, b];
          const out: number[] = [];
          for (let i = lo; s > 0 ? i < hi : i > hi; i += s) out.push(i);
          return out;
        },
      ],
      ["dict", (...a: Value[]) => Object.assign({}, ...a.filter(isObj))],
      ["strftime_now", (fmt: string) => strftime(new Date(), fmt)],
      ["true", true],
      ["false", false],
    ]);
    const ctx = new Ctx([globals, new Map(Object.entries(vars))]);
    run(ctx, this.#nodes);
    return ctx.out.join("");
  }
}

const pad2 = (n: number) => String(n).padStart(2, "0");

function strftime(d: Date, fmt: string): string {
  const months = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
  ];
  const days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  return fmt.replace(/%([dmYyBbAaHMSjp%])/g, (_, c: string) => {
    switch (c) {
      case "d":
        return pad2(d.getDate());
      case "m":
        return pad2(d.getMonth() + 1);
      case "Y":
        return String(d.getFullYear());
      case "y":
        return pad2(d.getFullYear() % 100);
      case "B":
        return months[d.getMonth()]!;
      case "b":
        return months[d.getMonth()]!.slice(0, 3);
      case "A":
        return days[d.getDay()]!;
      case "a":
        return days[d.getDay()]!.slice(0, 3);
      case "H":
        return pad2(d.getHours());
      case "M":
        return pad2(d.getMinutes());
      case "S":
        return pad2(d.getSeconds());
      case "p":
        return d.getHours() < 12 ? "AM" : "PM";
      default:
        return "%";
    }
  });
}

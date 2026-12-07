// Formats and lints the upstream C, C++ and CUDA of Colibri and Project Maya, the code the Zig
// engines in engines/ port. Upstream is checked out in third_party/ (gitignored) at the commits
// pinned below; clang-format and clang-tidy come from tools/c-quality/pyproject.toml, pinned to
// the LLVM release Zig bundles so they agree with Zig's builtin headers.
//
//   node tools/c-quality.mjs fmt                     format upstream in place
//   node tools/c-quality.mjs fmt-check               fail if any file needs formatting
//   node tools/c-quality.mjs lint [--update-baseline]
//
// clang-tidy parses against Zig's bundled glibc and libc++ headers for x86_64-linux-gnu, so the
// lint is the same on every host. Upstream has findings of its own; lint fails only when a file
// gains findings of a check beyond tools/c-quality/lint-baseline.json, which is pinned to the
// commits below. Bumping a commit means reviewing the new findings, then --update-baseline.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { availableParallelism, tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";

const root = resolve(import.meta.dirname, "..");
const tools = join(root, "tools/c-quality");
const baselinePath = join(tools, "lint-baseline.json");

const upstream = [
  {
    name: "colibri",
    url: "https://github.com/JustVugg/colibri",
    commit: "2a89b1db88c2dac71d365c11385522da45e2e3b3",
    style: `file:${join(tools, "colibri.clang-format")}`,
    units: /^c\/(?:[^/]+|tools\/.+)\.c$/,
    flags: ["-x", "c", "-std=gnu17", "-D_GNU_SOURCE", "-D_FILE_OFFSET_BITS=64", "-Ic"],
  },
  {
    name: "maya",
    url: "https://github.com/mw00/project-maya",
    commit: "cacbe736262f938ef11fa459d006001da81006f8",
    style: `file:${join(tools, "maya.clang-format")}`,
    units: /^src\/.+\.cpp$/,
    flags: [
      "-x",
      "c++",
      "-std=c++20",
      '-DMAYA_VERSION="0"',
      "-Iinclude",
      "-Isrc",
      "-Isrc/hy4",
      "-Isrc/mm3",
      "-Ithird_party/ggml",
    ],
  },
];
const sources = /\.(?:c|h|cc|cpp|hpp|cu|cuh|metal)$/;
const vendored = /^(?:third_party|ref)\//; // Maya's copies of ggml, llama.cpp and friends

function sh(cmd, args, cwd = root) {
  const r = spawnSync(cmd, args, { cwd, encoding: "utf8", maxBuffer: 1 << 28 });
  if (r.error) throw r.error;
  return r;
}

function run(cmd, args, cwd) {
  return new Promise((done, fail) => {
    const p = spawn(cmd, args, { cwd });
    let out = "";
    p.stdout.on("data", (d) => (out += d));
    p.stderr.on("data", (d) => (out += d));
    p.on("error", fail);
    p.on("close", (code) => done({ code, out }));
  });
}

async function pool(items, fn) {
  const results = [];
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const i = next++;
      results[i] = await fn(items[i]);
    }
  };
  await Promise.all(Array.from({ length: availableParallelism() }, worker));
  return results;
}

function checkout(u) {
  const dir = join(root, "third_party", u.name);
  if (!existsSync(dir)) {
    console.info(`cloning ${u.url} at ${u.commit.slice(0, 12)}`);
    if (sh("git", ["clone", "--filter=blob:none", "--no-checkout", u.url, dir]).status)
      throw new Error(`clone of ${u.url} failed`);
    if (sh("git", ["checkout", "--detach", u.commit], dir).status)
      throw new Error(`checkout of ${u.commit} failed`);
  }
  const head = sh("git", ["rev-parse", "HEAD"], dir).stdout.trim();
  if (head !== u.commit) throw new Error(`third_party/${u.name} is at ${head}, pinned ${u.commit}`);
  const files = sh("git", ["ls-files"], dir)
    .stdout.split("\n")
    .filter((f) => sources.test(f) && !vendored.test(f));
  return { dir, files };
}

function tool(name) {
  if (sh("uv", ["sync", "--frozen", "--quiet", "--project", tools]).status)
    throw new Error("uv sync of tools/c-quality failed");
  return join(tools, ".venv", process.platform === "win32" ? "Scripts" : "bin", name);
}

function batches(files, size = 100) {
  return Array.from({ length: Math.ceil(files.length / size) }, (_, i) =>
    files.slice(i * size, (i + 1) * size),
  );
}

async function format(check) {
  const clangFormat = tool("clang-format");
  let failed = false;
  for (const u of upstream) {
    const { dir, files } = checkout(u);
    const style = `--style=${u.style}`;
    const unformatted = async (list) => {
      const outs = await pool(batches(list), (b) =>
        run(clangFormat, ["--dry-run", "--Werror", style, ...b], dir),
      );
      return [
        ...new Set(
          outs.flatMap((o) => [...o.out.matchAll(/^(.+?):\d+:\d+: error:/gm)].map((m) => m[1])),
        ),
      ];
    };
    let bad = await unformatted(files);
    // A first pass can shift alignment that a second pass then settles.
    for (let pass = 0; bad.length && pass < (check ? 0 : 3); pass++) {
      await pool(batches(bad), (b) => run(clangFormat, ["-i", style, ...b], dir));
      bad = await unformatted(bad);
    }
    if (bad.length) {
      failed = true;
      console.info(
        `${u.name}: ${bad.length} of ${files.length} files ${check ? "need formatting (node tools/c-quality.mjs fmt)" : "still change after 3 passes"}`,
      );
      for (const f of bad.slice(0, 20)) console.info(`  third_party/${u.name}/${f}`);
    } else console.info(`${u.name}: ${files.length} files formatted`);
  }
  return failed;
}

// The include paths and libc/libc++ defines Zig's own clang would use for this target.
function zigSystemFlags(lang) {
  const probe = join(tmpdir(), `webfrontier-probe.${lang === "c" ? "c" : "cpp"}`);
  writeFileSync(probe, "");
  const r = sh("zig", [
    lang === "c" ? "cc" : "c++",
    "-###",
    "-target",
    "x86_64-linux-gnu",
    "-c",
    probe,
  ]);
  const tokens = [...r.stderr.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((m) =>
    m[1].replaceAll("\\\\", "\\"),
  );
  const flags = ["--target=x86_64-linux-gnu", "-march=x86-64-v3", "-nostdinc"];
  for (let i = 0; i < tokens.length; i++)
    if (tokens[i] === "-isystem" || tokens[i] === "-D") flags.push(tokens[i], tokens[++i]);
  if (!flags.includes("-isystem"))
    throw new Error(`could not read Zig's include paths from:\n${r.stderr}`);
  return flags;
}

// `file:line:col: warning: message [check]` -> one finding, path relative to the repo root.
export function parseFindings(out, cwd) {
  const found = [];
  for (const m of out.matchAll(/^(.+?):(\d+):\d+: (?:warning|error): (.*?) \[([\w.,-]+)\]\r?$/gm)) {
    const file = relative(root, resolve(cwd, m[1])).replaceAll("\\", "/");
    for (const check of m[4].split(","))
      found.push({ file, line: Number(m[2]), check, message: m[3] });
  }
  return found;
}

export function count(findings) {
  const counts = {};
  for (const f of findings) (counts[f.file] ??= {})[f.check] = (counts[f.file][f.check] ?? 0) + 1;
  return counts;
}

// File/check pairs with more findings than the baseline allows.
export function regressions(counts, baseline) {
  return Object.entries(counts).flatMap(([file, checks]) =>
    Object.entries(checks)
      .filter(([check, n]) => n > (baseline[file]?.[check] ?? 0))
      .map(([check, n]) => ({ file, check, n, allowed: baseline[file]?.[check] ?? 0 })),
  );
}

async function lint(update) {
  const clangTidy = tool("clang-tidy");
  const config = join(tools, ".clang-tidy");
  const units = upstream.flatMap((u) => {
    const { dir, files } = checkout(u);
    const args = [...u.flags, ...zigSystemFlags(u.flags[1])];
    return files
      .filter((f) => u.units.test(f))
      .map((f) => ({ u, dir, f, args, size: statSync(join(dir, f)).size }));
  });
  // One pool, largest first, so the slowest units do not start last and leave workers idle.
  units.sort((a, b) => b.size - a.size);
  const outs = await pool(units, ({ dir, f, args }) =>
    run(clangTidy, ["--quiet", `--config-file=${config}`, f, "--", ...args], dir),
  );
  const findings = new Map();
  const skipped = Object.fromEntries(upstream.map((u) => [u.name, {}]));
  units.forEach(({ u, dir }, i) => {
    // Units that need an SDK Zig does not ship (CUDA, Vulkan, a fetched ggml) cannot be parsed
    // here; any other compile error stays a finding, so a broken format pass cannot hide.
    const missing = outs[i].out.match(/error: '(.+?)' file not found/)?.[1];
    if (missing) skipped[u.name][missing] = (skipped[u.name][missing] ?? 0) + 1;
    // A header's findings come back once per unit that includes it.
    else
      for (const f of parseFindings(outs[i].out, dir))
        findings.set(`${f.file}:${f.line}:${f.check}`, f);
  });
  for (const u of upstream) {
    const total = units.filter((x) => x.u === u).length;
    const nSkipped = Object.values(skipped[u.name]).reduce((a, b) => a + b, 0);
    const why = Object.entries(skipped[u.name])
      .map(([h, n]) => `${h} ${n}`)
      .join(", ");
    console.info(
      `${u.name}: linted ${total - nSkipped} of ${total} units${nSkipped ? `, skipped for missing headers: ${why}` : ""}`,
    );
  }
  const counts = count([...findings.values()]);
  if (update) {
    const sorted = Object.fromEntries(
      Object.keys(counts)
        .toSorted()
        .map((f) => [f, Object.fromEntries(Object.entries(counts[f]).toSorted())]),
    );
    writeFileSync(baselinePath, `${JSON.stringify(sorted, null, 2)}\n`);
    return (console.info(`baseline: ${findings.size} findings recorded`), false);
  }
  const baseline = existsSync(baselinePath) ? JSON.parse(readFileSync(baselinePath, "utf8")) : {};
  const worse = regressions(counts, baseline);
  for (const { file, check, n, allowed } of worse) {
    console.info(`${file}: ${check} ${n} (baseline ${allowed})`);
    for (const f of findings.values())
      if (f.file === file && f.check === check) console.info(`  ${f.line}: ${f.message}`);
  }
  console.info(`${findings.size} findings, ${worse.length} file/check pairs above baseline`);
  return worse.length > 0;
}

if (import.meta.main) {
  const [cmd, flag] = process.argv.slice(2);
  const commands = {
    fmt: () => format(false),
    "fmt-check": () => format(true),
    lint: () => lint(flag === "--update-baseline"),
  };
  if (!commands[cmd]) {
    console.error("usage: node tools/c-quality.mjs fmt | fmt-check | lint [--update-baseline]");
    process.exit(2);
  }
  process.exitCode = (await commands[cmd]()) ? 1 : 0;
}

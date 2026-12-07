// Unit tests for Maya WebGPU shader generation (every dtype, with and without subgroups)
// and multi-chunk row sharding for oversized matrices past maxBufferSize.
import assert from "node:assert/strict";
import { test } from "node:test";
import { actShader, buildShader, planChunks } from "../src/gpu.ts";

const GiB = 2 ** 30;
const allDtypes = [
  0, 1, 2, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 0x100, 0x101, 0x102,
  0x103, 0x104, 0x105,
];

const wgslReserved = new Set([
  "NULL",
  "Self",
  "abstract",
  "active",
  "alignas",
  "alignof",
  "as",
  "asm",
  "async",
  "attribute",
  "auto",
  "await",
  "cast",
  "catch",
  "class",
  "coherent",
  "common",
  "compile",
  "const_cast",
  "crate",
  "debugger",
  "decltype",
  "delete",
  "do",
  "enum",
  "explicit",
  "export",
  "extends",
  "extern",
  "external",
  "filter",
  "final",
  "finally",
  "friend",
  "from",
  "get",
  "goto",
  "groupshared",
  "highp",
  "impl",
  "implements",
  "import",
  "inline",
  "interface",
  "layout",
  "lowp",
  "macro",
  "match",
  "mediump",
  "meta",
  "mod",
  "module",
  "move",
  "mut",
  "mutable",
  "namespace",
  "new",
  "nil",
  "null",
  "of",
  "operator",
  "package",
  "partition",
  "pass",
  "patch",
  "precise",
  "precision",
  "priv",
  "protected",
  "pub",
  "public",
  "readonly",
  "ref",
  "register",
  "require",
  "resource",
  "restrict",
  "self",
  "set",
  "shared",
  "sizeof",
  "smooth",
  "snorm",
  "static",
  "std",
  "super",
  "target",
  "template",
  "this",
  "throw",
  "trait",
  "try",
  "type",
  "typedef",
  "typeid",
  "typename",
  "typeof",
  "union",
  "unless",
  "unorm",
  "unsafe",
  "use",
  "using",
  "varying",
  "virtual",
  "volatile",
  "wgsl",
  "where",
  "with",
  "writeonly",
  "yield",
]);

test("buildShader produces valid entry points for every supported dtype", () => {
  for (const subgroups of [false, true]) {
    for (const dt of allDtypes) {
      const src = buildShader(dt, subgroups);
      assert.equal(src.startsWith("enable subgroups;\n"), subgroups);
      assert.match(src, /fn matvec\(/);
      assert.match(src, /fn matvecT\(/);
      // Every format has a vectorized kernel.
      assert.match(src, /fn matvecWide\(/);
      if (subgroups) assert.match(src, /subgroupAdd\(/);
      else assert.match(src, /part4\[lid\.y\]\[lid\.x\]/);
      // Branchless bitshift E4M3/E8M0 replace exp2() and avoid dynamic indexing of const arrays.
      assert.doesNotMatch(src, /exp2\(/);
      assert.doesNotMatch(src, /\bconst\s+\w+\s*=\s*array</);
      for (const word of src.match(/\b[A-Za-z_]\w*\b/g) ?? []) {
        assert.ok(!wgslReserved.has(word), `dtype ${dt} uses WGSL reserved word '${word}'`);
      }
    }
  }
});

test("actShader covers every common.Act kind without WGSL reserved words", () => {
  assert.match(actShader, /fn act\(/);
  // Kinds 0-3 by case, 4 (swiglu_oai) as the default: engine gpuAct in families/common.zig.
  for (const k of [0, 1, 2, 3]) assert.match(actShader, new RegExp(`case ${k}u:`));
  assert.match(actShader, /default:/);
  for (const word of actShader.match(/\b[A-Za-z_]\w*\b/g) ?? []) {
    assert.ok(!wgslReserved.has(word), `actShader uses WGSL reserved word '${word}'`);
  }
});

test("planChunks keeps normal matrices in one buffer and shards oversized matrices on scale boundaries", () => {
  const single = planChunks(4096, 8192, 4096 * 8192, 0, 0, 1, 2 * GiB);
  assert.ok(single && single.length === 1 && single[0]!.rowCount === 0);

  // 2.93 GiB bf16 lm_head ([256000, 6144]) on a 1 GiB maxBufferSize GPU -> 3 row chunks.
  const rows = 256000;
  const rowBytes = 6144 * 2;
  const sharded = planChunks(rows, rowBytes, rows * rowBytes, 0, 0, 1, 1 * GiB);
  assert.ok(sharded && sharded.length === 3);
  assert.equal(
    sharded.reduce((s, c) => s + c.rowCount, 0),
    rows,
  );
  for (const c of sharded) assert.ok(c.bufSize <= 1 * GiB);

  // Split-scale 128x128 block FP8 matrix split past maxBufferSize aligns chunks to 128 rows.
  const sRows = 65536;
  const sRowBytes = 8192;
  const sScaleRowBytes = (8192 / 128) * 4;
  const sScaleNbytes = (sRows / 128) * sScaleRowBytes;
  const split = planChunks(
    sRows,
    sRowBytes,
    sRows * sRowBytes,
    sScaleNbytes,
    sScaleRowBytes,
    128,
    256 << 20,
  );
  assert.ok(split && split.length >= 2);
  for (const c of split) {
    assert.equal(c.rowStart % 128, 0);
    assert.ok(c.bufSize <= 256 << 20);
    assert.ok(c.sLen > 0 && c.scaleBase >= c.wLen && c.scaleBase % 64 === 0);
  }
  assert.equal(
    split.reduce((s, c) => s + c.rowCount, 0),
    sRows,
  );
});

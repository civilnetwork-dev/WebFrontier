import assert from "node:assert/strict";
import { join } from "node:path";
import { test } from "node:test";
import { count, parseFindings, regressions } from "./c-quality.mjs";

const maya = join(import.meta.dirname, "../third_party/maya");

test("parses clang-tidy findings relative to the repo root", () => {
  const out = [
    "src/a.cpp:12:5: warning: integer division in a float context [bugprone-integer-division]",
    "1 warning generated.",
    `${join(maya, "include/b.hpp")}:3:1: error: use of undeclared identifier 'x' [clang-diagnostic-error]\r`,
    "src/a.cpp:20:1: warning: two checks at once [bugprone-macro-parentheses,clang-analyzer-core.NullDereference]",
  ].join("\n");
  assert.deepEqual(parseFindings(out, maya), [
    {
      file: "third_party/maya/src/a.cpp",
      line: 12,
      check: "bugprone-integer-division",
      message: "integer division in a float context",
    },
    {
      file: "third_party/maya/include/b.hpp",
      line: 3,
      check: "clang-diagnostic-error",
      message: "use of undeclared identifier 'x'",
    },
    {
      file: "third_party/maya/src/a.cpp",
      line: 20,
      check: "bugprone-macro-parentheses",
      message: "two checks at once",
    },
    {
      file: "third_party/maya/src/a.cpp",
      line: 20,
      check: "clang-analyzer-core.NullDereference",
      message: "two checks at once",
    },
  ]);
});

test("fails only file/check pairs that grew past the baseline", () => {
  const counts = count([
    { file: "a.c", check: "x" },
    { file: "a.c", check: "x" },
    { file: "a.c", check: "y" },
    { file: "b.c", check: "x" },
  ]);
  assert.deepEqual(counts, { "a.c": { x: 2, y: 1 }, "b.c": { x: 1 } });
  assert.deepEqual(regressions(counts, { "a.c": { x: 2 }, "b.c": { x: 5 } }), [
    { file: "a.c", check: "y", n: 1, allowed: 0 },
  ]);
});

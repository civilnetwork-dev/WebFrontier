// Our tokenizer against Hugging Face `tokenizers` on real model tokenizers
// (tools/oracle/out/tokenizers, written by webfrontier_oracle.tokenizer_fixtures).
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { Tokenizer } from "../src/tokenizer.ts";

const dir = fileURLToPath(new URL("../../../tools/oracle/out/tokenizers/", import.meta.url));

for (const name of existsSync(dir) ? readdirSync(dir) : []) {
  test(`tokenizer ${name} matches tokenizers`, () => {
    const tok = new Tokenizer(JSON.parse(readFileSync(join(dir, name, "tokenizer.json"), "utf8")));
    const cases = JSON.parse(readFileSync(join(dir, name, "cases.json"), "utf8")) as {
      text: string;
      ids: number[];
      decoded: string;
    }[];
    for (const c of cases) {
      assert.deepEqual(tok.encode(c.text), c.ids, `encode ${JSON.stringify(c.text)}`);
      assert.equal(tok.decode(c.ids), c.decoded, `decode ${JSON.stringify(c.text)}`);
      const stream = tok.streamer();
      assert.equal(c.ids.map(stream).join(""), c.decoded, `stream ${JSON.stringify(c.text)}`);
    }
  });
}

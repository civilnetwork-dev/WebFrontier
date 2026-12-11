// Our Jinja subset against transformers' rendering of real chat templates
// (tools/oracle/out/templates, written by webfrontier_oracle.template_fixtures).
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { ChatTemplate, pyJson } from "../src/template.ts";

const dir = fileURLToPath(new URL("../../../tools/oracle/out/templates/", import.meta.url));

for (const file of existsSync(dir) ? readdirSync(dir) : []) {
  test(`chat template ${file} matches transformers`, () => {
    const fx = JSON.parse(readFileSync(join(dir, file), "utf8")) as {
      template: string;
      special: Record<string, string | null>;
      cases: {
        messages: unknown[];
        vars: Record<string, unknown>;
        add_generation_prompt: boolean;
        output: string | { error: string };
      }[];
    };
    const tpl = new ChatTemplate(fx.template);
    for (const c of fx.cases) {
      const render = () =>
        tpl.render({
          messages: c.messages,
          add_generation_prompt: c.add_generation_prompt,
          ...fx.special,
          ...c.vars,
        });
      if (typeof c.output === "string") assert.equal(render(), c.output);
      else assert.throws(render);
    }
  });
}

test("default() keeps an explicit none, as Qwen4's enable_thinking check needs", () => {
  const tpl = new ChatTemplate(
    "{%- set t = enable_thinking | default(none) -%}\r\n" +
      "{%- if t is not none and t is not boolean %}{{ raise_exception('bad ' ~ t) }}{% endif -%}\r\n" +
      "{{ 'unset' if t is none else t }}|{{ missing | default }}|{{ '' | default('x', boolean=true) }}\r\n",
  );
  assert.equal(tpl.render({}), "unset||x");
  assert.equal(tpl.render({ enable_thinking: false }), "False||x");
  assert.throws(() => tpl.render({ enable_thinking: "yes" }), /bad yes/);
});

test("sort() orders by attribute and numerically", () => {
  const tpl = new ChatTemplate(
    "{{ xs | sort(attribute='n') | map(attribute='v') | join(',') }} {{ ['b', 'A'] | sort(reverse=true) | join }}",
  );
  const xs = [
    { n: 10, v: "ten" },
    { n: 9, v: "nine" },
  ];
  assert.equal(tpl.render({ xs }), "nine,ten bA");
});

test("python-style tojson", () => {
  assert.equal(pyJson({ a: 1, b: [1, "x"], c: {} }), '{"a": 1, "b": [1, "x"], "c": {}}');
  assert.equal(pyJson({ a: [1] }, 2), '{\n  "a": [\n    1\n  ]\n}');
});

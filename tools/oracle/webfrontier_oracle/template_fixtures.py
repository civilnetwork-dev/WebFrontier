"""Real chat templates rendered by transformers' Jinja environment, for
packages/sdk/test/template.test.ts. Writes out/templates/<name>.json.
"""

import itertools
import json
import pathlib

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from transformers.utils.chat_template_utils import render_jinja_template

from .tokenizer_fixtures import REPOS

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "templates"

CONVERSATIONS = [
    [{"role": "user", "content": "Hi there!"}],
    [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user", "content": "And times 3?\nShow work."},
    ],
    # Tool results that come back in the other order.
    [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}},
                {"id": "b", "type": "function", "function": {"name": "weather", "arguments": {"city": "Rome"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "name": "weather", "content": "sunny"},
        {"role": "tool", "tool_call_id": "a", "name": "weather", "content": "rain"},
    ],
]

# The switches a caller can pass; a template that refuses one must be refused by ours too.
VARS = [{}, {"enable_thinking": True}, {"enable_thinking": False}, {"enable_thinking": None}, {"reasoning_effort": "low"}]

# Qwen4 ships its template beside a converted tokenizer, not at the repo root.
FOLDERS = {"qwen4": ("Qwen/Qwen4-35B-A3B", "tokenizer-compat/")}


def template_of(repo: str, folder: str = "") -> tuple[str, dict]:
    cfg = json.loads(pathlib.Path(hf_hub_download(repo, folder + "tokenizer_config.json")).read_text(encoding="utf-8"))
    tpl = cfg.get("chat_template")
    if not tpl:
        try:
            # Bytes, not text mode: a template's own newlines are part of what is tested.
            tpl = pathlib.Path(hf_hub_download(repo, folder + "chat_template.jinja")).read_bytes().decode("utf-8")
        except EntryNotFoundError:
            tpl = None
    if isinstance(tpl, list):
        tpl = next(t["template"] for t in tpl if t["name"] == "default")
    tok = lambda k: cfg.get(k)["content"] if isinstance(cfg.get(k), dict) else cfg.get(k)
    return tpl, {"bos_token": tok("bos_token"), "eos_token": tok("eos_token")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, where in {**{k: (repo,) for k, repo in REPOS.items()}, **FOLDERS}.items():
        tpl, special = template_of(*where)
        if not tpl:
            print(name, "no template")
            continue
        cases = []
        for conv, vars, gen in itertools.product(CONVERSATIONS, VARS, (True, False)):
            try:
                out = render_jinja_template([conv], chat_template=tpl, add_generation_prompt=gen, **special, **vars)[0][0]
            except Exception as e:  # templates may refuse some shapes (e.g. no system role)
                out = {"error": str(e)}
            cases.append({"messages": conv, "vars": vars, "add_generation_prompt": gen, "output": out})
        (OUT / f"{name}.json").write_text(json.dumps({"template": tpl, "special": special, "cases": cases}, ensure_ascii=False), encoding="utf-8")
        print(name, len(cases))


if __name__ == "__main__":
    main()

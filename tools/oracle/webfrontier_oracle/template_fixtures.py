"""Real chat templates rendered by transformers' Jinja environment, for
packages/sdk/test/template.test.ts. Writes out/templates/<name>.json.
"""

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
]


def template_of(repo: str) -> tuple[str, dict]:
    cfg = json.loads(pathlib.Path(hf_hub_download(repo, "tokenizer_config.json")).read_text(encoding="utf-8"))
    tpl = cfg.get("chat_template")
    if not tpl:
        try:
            tpl = pathlib.Path(hf_hub_download(repo, "chat_template.jinja")).read_text(encoding="utf-8")
        except EntryNotFoundError:
            tpl = None
    if isinstance(tpl, list):
        tpl = next(t["template"] for t in tpl if t["name"] == "default")
    tok = lambda k: cfg.get(k)["content"] if isinstance(cfg.get(k), dict) else cfg.get(k)
    return tpl, {"bos_token": tok("bos_token"), "eos_token": tok("eos_token")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, repo in REPOS.items():
        tpl, special = template_of(repo)
        if not tpl:
            print(name, "no template")
            continue
        cases = []
        for conv in CONVERSATIONS:
            for gen in (True, False):
                try:
                    out = render_jinja_template([conv], chat_template=tpl, add_generation_prompt=gen, **special)[0][0]
                except Exception as e:  # templates may refuse some shapes (e.g. no system role)
                    out = {"error": str(e)}
                cases.append({"messages": conv, "add_generation_prompt": gen, "output": out})
        (OUT / f"{name}.json").write_text(json.dumps({"template": tpl, "special": special, "cases": cases}, ensure_ascii=False), encoding="utf-8")
        print(name, len(cases))


if __name__ == "__main__":
    main()

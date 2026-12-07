"""Real tokenizers and Hugging Face `tokenizers`' encodings of test strings, for
packages/sdk/test/tokenizer.test.ts. Writes out/tokenizers/<name>/{tokenizer.json,cases.json}.
"""

import json
import pathlib
import shutil

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "tokenizers"

REPOS = {
    "qwen3_5": "Qwen/Qwen3.5-35B-A3B",
    "deepseek_v4": "deepseek-ai/DeepSeek-V4-Flash",
    "glm5": "zai-org/GLM-5.3-Flash",
    "inkling2": "thinkingmachines/Inkling-2-Small",
    "hy4": "tencent/Hy4",
    "hy4_flash": "tencent/Hy4-flash",
    "ergo": "Amazon-FMR/Ergo",
}

TEXTS = [
    "Hello, world! How's it going?",
    "  leading spaces and\ttabs\nnew lines\n\n\nmany",
    "def f(x):\n    return x ** 2  # squared",
    "Ünïcödé façade naïve café — “quotes” and ‘apostrophes’ 1234567 3.14159",
    "日本語のテキストと中文混合 한국어 텍스트",
    "Emoji 🤖👍🏽 family 👨‍👩‍👧 flags 🇫🇷",
    "I'M SHOUTING and I'll, we've, they'd",
    "numbers 1 22 333 4444 55555 666666",
]


def main() -> None:
    for name, repo in REPOS.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(repo, "tokenizer.json")
        shutil.copy(path, d / "tokenizer.json")
        tok = Tokenizer.from_file(path)
        specials = [t.content for t in tok.get_added_tokens_decoder().values() if t.special][:3]
        texts = TEXTS + [f"{specials[0]}user text{specials[-1]} after"] if specials else TEXTS
        cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts]
        for c in cases:
            c["decoded"] = tok.decode(c["ids"], skip_special_tokens=False)
        (d / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
        print(name, len(cases))


if __name__ == "__main__":
    main()

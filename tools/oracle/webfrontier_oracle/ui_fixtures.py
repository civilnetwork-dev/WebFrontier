"""Give every oracle model a byte-level tokenizer.json so the UI and the browser end-to-end test
can open it like a real model. The models are random-weight toys: the tokenizer maps ASCII bytes
0..vocab-1 to ids, nothing more."""

import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "models"


def bytes_to_unicode() -> dict[int, str]:
    # GPT-2's byte-level alphabet (what the ByteLevel pre-tokenizer and decoder use).
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main() -> None:
    table = bytes_to_unicode()
    # GGUF fixtures carry their tokenizer in the file's metadata.
    for model in sorted(p for p in OUT.iterdir() if (p / "expect.json").exists() and not any(p.glob("*.gguf"))):
        vocab = json.loads((model / "expect.json").read_text())["vocab"]
        tok = {
            "version": "1.0",
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False, "vocab": {table[b]: b for b in range(min(vocab, 256))}, "merges": []},
        }
        (model / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False))
        print(model.name, vocab)


if __name__ == "__main__":
    main()

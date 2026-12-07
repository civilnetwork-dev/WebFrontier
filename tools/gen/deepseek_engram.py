"""Generate the 1017 release's compressed token lookup from its original tokenizer.json."""
import argparse
import struct
from pathlib import Path
from tokenizers import Regex, Tokenizer, normalizers

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tokenizer", type=Path)
args = parser.parse_args()
tok = Tokenizer.from_file(str(args.tokenizer))
norm = normalizers.Sequence([
    normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex("^ $"), "\ue000"),
    normalizers.Strip(), normalizers.Replace("\ue000", " "),
])
ids = {}
data = bytearray()
for token in range(tok.get_vocab_size()):
    value = tok.decode([token], skip_special_tokens=False)
    key = tok.id_to_token(token) if "\ufffd" in value else (norm.normalize_str(value) or value)
    data.extend(struct.pack("<I", ids.setdefault(key, len(ids))))
assert len(ids) == 99092 and len(data) == 129280 * 4, "Wrong tokenizer for DeepSeek V4.1 Flash 1017"
destination = Path(__file__).resolve().parents[2] / "engines/core/src/families/deepseek_1017_tokens.bin"
destination.write_bytes(data)

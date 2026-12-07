"""Convert the tiny qwen3_moe oracle model to a GGUF-only checkpoint (llama.cpp tensor names,
merged experts, `qwen3moe.*` keys, tokenizer in the metadata, no config.json or tokenizer.json),
so the engines' GGUF path is checked against the same transformers logits.

Run after tiny_models and ui_fixtures: uv run python -m webfrontier_oracle.gguf_fixture
"""

import json
import pathlib
import shutil

import gguf
import numpy as np
from safetensors.numpy import load_file

MODELS = pathlib.Path(__file__).resolve().parents[1] / "out" / "models"
SRC = MODELS / "qwen3_moe"
OUT = MODELS / "qwen3_moe_gguf"

LAYER = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate": "ffn_gate_inp",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def main() -> None:
    cfg = json.loads((SRC / "config.json").read_text())
    w = load_file(SRC / "model.safetensors")
    tok = json.loads((SRC / "tokenizer.json").read_text(encoding="utf-8"))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    for name in ("expect.json", "logits.f32"):
        shutil.copy(SRC / name, OUT / name)

    g = gguf.GGUFWriter(OUT / "qwen3_moe-F32.gguf", "qwen3moe")
    g.add_block_count(cfg["num_hidden_layers"])
    g.add_context_length(cfg["max_position_embeddings"])
    g.add_embedding_length(cfg["hidden_size"])
    g.add_feed_forward_length(cfg["intermediate_size"])
    g.add_expert_feed_forward_length(cfg["moe_intermediate_size"])
    g.add_expert_count(cfg["num_local_experts"])
    g.add_expert_used_count(cfg["num_experts_per_tok"])
    g.add_head_count(cfg["num_attention_heads"])
    g.add_head_count_kv(cfg["num_key_value_heads"])
    g.add_key_length(cfg["head_dim"])
    g.add_value_length(cfg["head_dim"])
    g.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    g.add_rope_freq_base(cfg["rope_parameters"]["rope_theta"])
    vocab = sorted(tok["model"]["vocab"].items(), key=lambda kv: kv[1])
    g.add_tokenizer_model("gpt2")
    g.add_tokenizer_pre("qwen2")
    g.add_token_list([t for t, _ in vocab])
    g.add_token_types([gguf.TokenType.NORMAL] * len(vocab))

    g.add_tensor("token_embd.weight", w.pop("model.embed_tokens.weight"))
    g.add_tensor("output_norm.weight", w.pop("model.norm.weight"))
    g.add_tensor("output.weight", w.pop("lm_head.weight"))
    n_expert = cfg["num_local_experts"]
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for proj, short in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            names = [f"{p}mlp.experts.{e}.{proj}.weight" for e in range(n_expert)]
            if names[0] in w:
                g.add_tensor(f"blk.{i}.ffn_{short}_exps.weight", np.stack([w.pop(n) for n in names]))
        for hf, short in LAYER.items():
            if f"{p}{hf}.weight" in w:
                g.add_tensor(f"blk.{i}.{short}.weight", w.pop(f"{p}{hf}.weight"))
    assert not w, f"unconverted tensors: {sorted(w)}"
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print(OUT)


if __name__ == "__main__":
    main()

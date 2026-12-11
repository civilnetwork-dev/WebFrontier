"""Tiny random checkpoints of every supported family, with reference logits from
Hugging Face transformers (the families' reference implementations).

For each family this writes out/models/<family>/: config.json, model.safetensors (f32),
and expect.json + logits.f32 (logits of every prompt position, row-major [T, vocab]).
The engines decode the prompt token by token and must match these logits.

Run: uv run python -m webfrontier_oracle.tiny_models [family ...]
"""

import json
import pathlib
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "models"
PROMPT = [3, 17, 42, 9, 77, 5, 101, 64, 12, 33, 90, 7, 55, 21, 2, 88]

COMMON = dict(vocab_size=128, hidden_size=64, num_attention_heads=4, max_position_embeddings=256, tie_word_embeddings=False)

FAMILIES: dict[str, dict] = {
    "qwen3_moe": dict(
        COMMON,
        num_hidden_layers=3,
        intermediate_size=96,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        mlp_only_layers=[1],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ),
    "qwen3_5_moe_text": dict(
        COMMON,
        num_hidden_layers=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    ),
    "deepseek_v4": dict(
        COMMON,
        num_hidden_layers=4,
        num_key_value_heads=1,
        head_dim=32,
        q_lora_rank=32,
        partial_rotary_factor=0.25,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention", "compressed_sparse_attention"],
        compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 4},
        mlp_layer_types=["hash_moe", "moe", "moe", "moe"],
        hc_mult=2,
        hc_sinkhorn_iters=4,
        sliding_window=4,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=2,
        swiglu_limit=0.5,
        rope_parameters={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64, "beta_fast": 32, "beta_slow": 1},
    ),
    "glm_moe_dsa": dict(
        COMMON,
        num_hidden_layers=4,
        num_key_value_heads=4,
        intermediate_size=96,
        moe_intermediate_size=32,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=4,
        topk_group=2,
        n_shared_experts=1,
        routed_scaling_factor=2.5,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        indexer_types=["full", "shared", "full", "shared"],
        index_n_heads=4,
        index_head_dim=16,
        index_topk=5,
        rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 64, "mscale": 1.0, "mscale_all_dim": 1.0},
    ),
    "hy_v4": dict(
        COMMON,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=4,
        intermediate_size=96,
        moe_intermediate_size=32,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        n_shared_experts=1,
        routed_scaling_factor=2.827,
        swiglu_limit=0.5,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        indexer_types=["full", "shared", "full", "shared"],
        index_n_heads=4,
        index_head_dim=16,
        index_topk=5,
        hc_mult=2,
        rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 64, "mscale": 1.0, "mscale_all_dim": 1.0},
    ),
    "ergo": dict(
        COMMON,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        num_hidden_layers=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=96,
        num_dense_blocks=1,
        moe_intermediate_size=24,
        shared_intermediate_size=48,
        num_experts=8,
        num_experts_per_tok=2,
        sliding_window=4,
        global_attention_every_n_layers=2,
        global_attention_scale=2.0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ),
    "minimax_m2": dict(
        COMMON,
        num_hidden_layers=3,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        intermediate_size=32,
        num_local_experts=8,
        num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ),
    # MiniMax-Text-01 / M1. No `rotary_dim`: transformers rotates whole heads where the release
    # code rotates `rotary_dim`, so the fixture keeps them equal (the engine follows the release).
    "minimax": dict(
        COMMON,
        num_hidden_layers=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=32,
        num_local_experts=8,
        num_experts_per_tok=2,
        block_size=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "linear_attention"],
        full_attn_alpha_factor=1.3,
        full_attn_beta_factor=0.8,
        linear_attn_alpha_factor=1.2,
        linear_attn_beta_factor=0.9,
        mlp_alpha_factor=1.1,
        mlp_beta_factor=0.7,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ),
    # Multimodal checkpoints: the engines run the text model; the vision tower is tiny filler.
    "qwen3_5": dict(
        text_config=dict(
            COMMON,
            num_hidden_layers=4,
            intermediate_size=96,
            num_key_value_heads=2,
            head_dim=16,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64),
    ),
    # Needs transformers with Hy4-flash (PR #50903, not merged): sliding + compressed-indexer
    # layers, latent experts, Engram memories on layers 1 and 3 (one-based).
    "hy_v4_flash": dict(
        text_config=dict(
            COMMON,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=4,
            intermediate_size=96,
            moe_intermediate_size=32,
            moe_hidden_size=32,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_rope_head_dim=8,
            qk_nope_head_dim=16,
            v_head_dim=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            swiglu_limit=0.5,
            rms_norm_eps=1e-5,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            layer_types=["indexed_attention", "indexed_attention", "sliding_attention", "sliding_attention"],
            sliding_window=4,
            swa_num_attention_heads=8,
            index_topk=8,
            index_kpool=2,
            index_n_heads=2,
            index_head_dim=16,
            hc_mult=2,
            engram_layer_ids=[1, 3],
            engram_n_head_per_ngram=2,
            engram_n_embed_per_ngram=16,
            engram_layer_head_vocab_sizes={"1": [[11, 13], [17, 19]], "3": [[23, 29], [31, 37]]},
            engram_pad_id=0,
            engram_fp8_embedding=False,
            engram_lookup_table_size=128,
            rope_parameters={
                "indexed_attention": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
                "sliding_attention": {"rope_type": "default", "rope_theta": 500.0, "mrope_section": [2, 1, 1]},
            },
        ),
        vision_config=dict(num_hidden_layers=1, hidden_size=32, attention_heads=2, intermediate_size=64, out_hidden_size=64, max_image_size=64),
    ),
    # Qwen4 and Qwen3.8-Flash-Next (qwen4_exp shares the text model): hyper-connections, QSA, n-gram PLE.
    "qwen4_moe": dict(
        text_config=dict(
            COMMON,
            eos_token_id=3,
            num_hidden_layers=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention", "indexed_attention", "linear_attention", "indexed_attention"],
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_experts=8,
            num_experts_per_tok=2,
            hc_count=2,
            hc_lowrank=8,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=4,
            indexer_compress_ratio=2,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=1000,
            make_ngram_vocab_size_divisible_by=8,
            ple_embed_dim=16,
            ple_layer_ids=[1, 3],
            ple_conv_kernel_size=2,
            output_gate_type="sigmoid",
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64),
    ),
    "hy_v4_vl": dict(
        text_config=dict(
            COMMON,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=4,
            intermediate_size=96,
            moe_intermediate_size=32,
            q_lora_rank=32,
            kv_lora_rank=32,
            head_dim=8,
            qk_rope_head_dim=8,
            qk_nope_head_dim=16,
            v_head_dim=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            n_shared_experts=1,
            routed_scaling_factor=2.827,
            swiglu_limit=0.5,
            rms_norm_eps=1e-5,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            indexer_types=["full", "shared", "full", "shared"],
            index_n_heads=4,
            index_head_dim=16,
            index_topk=5,
            hc_mult=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        ),
        vision_config=dict(num_hidden_layers=1, hidden_size=32, attention_heads=2, intermediate_size=64, out_hidden_size=64, max_image_size=64),
    ),
    "minimax_m3_vl": dict(
        text_config=dict(
            COMMON,
            num_hidden_layers=4,
            num_key_value_heads=2,
            head_dim=16,
            rotary_dim=8,
            partial_rotary_factor=0.5,
            intermediate_size=32,
            dense_intermediate_size=96,
            shared_intermediate_size=48,
            num_local_experts=8,
            num_experts_per_tok=2,
            routed_scaling_factor=2.0,
            swiglu_limit=0.5,
            layer_types=["full_attention", "indexed_attention", "indexed_attention", "indexed_attention"],
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            index_n_heads=2,
            index_head_dim=16,
            index_block_size=2,
            index_topk_blocks=3,
            index_local_blocks=1,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        ),
        vision_config=dict(num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2, image_size=28),
    ),
    "glm5_next": dict(
        text_config=dict(
            COMMON,
            pad_token_id=0,
            num_hidden_layers=4,
            num_key_value_heads=4,
            intermediate_size=96,
            moe_intermediate_size=32,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_rope_head_dim=0,
            qk_nope_head_dim=16,
            v_head_dim=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            swiglu_limit=0.5,
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            layer_types=["linear_attention", "indexed_attention", "indexed_attention", "linear_attention"],
            indexer_types=["full", "full", "shared", "full"],
            index_n_heads=4,
            index_head_dim=16,
            index_topk=4,
            index_kpool=2,
            linear_head_dim=16,
            linear_num_heads=4,
            linear_conv_kernel_dim=4,
            hc_mult=2,
            hc_sinkhorn_iters=4,
        ),
        vision_config=dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64, projection_intermediate_size=64, image_size=28),
        image_token_id=120,
        video_token_id=121,
        image_start_token_id=122,
        image_end_token_id=123,
        video_start_token_id=124,
        video_end_token_id=125,
    ),
    "inkling2": dict(
        text_config=dict(
            COMMON,
            unpadded_vocab_size=128,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=4,
            d_rel=8,
            rel_extent=8,
            log_scaling_n_floor=4,
            layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
            moe_intermediate_size=24,
            n_routed_experts=8,
            num_experts_per_tok=2,
            route_scale=2.0,
            qk_l2_clip_threshold=2.0,
            rel_l2_clip_threshold=1.0,
            n_layers_per_attn_res_block=2,
            mlp_gate_softcap=1.0,
            mlp_up_softcap=1.0,
            final_logit_softcapping=3.0,
        ),
        vision_config=dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, posemb_grid_size=4, projection_hidden_dim=64, text_hidden_size=64),
        image_token_id=120,
    ),
    "inkling2_loop": dict(
        text_config=dict(
            COMMON,
            unpadded_vocab_size=128,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=6,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=4,
            d_rel=8,
            rel_extent=8,
            log_scaling_n_floor=4,
            layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
            moe_intermediate_size=24,
            n_routed_experts=8,
            num_experts_per_tok=2,
            route_scale=2.0,
            qk_l2_clip_threshold=2.0,
            rel_l2_clip_threshold=1.0,
            n_layers_per_attn_res_block=2,
            mlp_gate_softcap=1.0,
            mlp_up_softcap=1.0,
            final_logit_softcapping=3.0,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=3,
            loop_gate_rank=8,
        ),
        vision_config=dict(model_type="inkling2_vision", hidden_size=32, num_hidden_layers=1, num_attention_heads=2, posemb_grid_size=4, projection_hidden_dim=64, text_hidden_size=64),
        image_token_id=120,
    ),
}

IMAGE_TEXT = {"glm5_next", "inkling2", "inkling2_loop", "qwen3_5", "qwen4_moe", "hy_v4_vl", "hy_v4_flash", "minimax_m3_vl"}


def randomize(model: torch.nn.Module, seed: int) -> None:
    """Weights with enough spread that routing and attention are far from uniform."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, b in model.named_buffers():
            if name.endswith("tid2eid"):
                b.copy_(torch.randint(0, model.config.get_text_config().num_local_experts, b.shape, generator=g))
            elif name.endswith("e_score_correction_bias"):
                b.copy_(0.05 * torch.randn(b.shape, generator=g))
        for name, p in model.named_parameters():
            if p.dim() == 1 and ("norm" in name or name.endswith("weight") and p.numel() <= 1024 and "bias" not in name and "norm" in name):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.08 * torch.randn(p.shape, generator=g))


def build(family: str, overrides: dict, seed: int = 1234) -> None:
    out = OUT / family
    out.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.for_model(family, **overrides)
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    auto = AutoModelForImageTextToText if family in IMAGE_TEXT else AutoModelForCausalLM
    model = auto.from_config(cfg, dtype=torch.float32).eval()
    randomize(model, seed)
    model.save_pretrained(out, safe_serialization=True)
    reference(out, family, model)


def reference(out: pathlib.Path, family: str, model: torch.nn.Module) -> None:
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0].float().numpy()
    (out / "logits.f32").write_bytes(np.ascontiguousarray(logits, dtype=np.float32).tobytes())
    (out / "expect.json").write_text(json.dumps({"family": family, "tokens": PROMPT, "vocab": int(logits.shape[1])}, indent=2))
    print(f"{family}: {sum(p.numel() for p in model.parameters())} params, logits {tuple(logits.shape)}")


def reread(out: pathlib.Path, family: str) -> None:
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="eager").eval()
    reference(out, family, model)


def release_deepseek_v4() -> None:
    """The deepseek_v4 fixture as DeepSeek-V4-Flash ships: other tensor names than transformers saves,
    and `compress_ratios`, `num_hash_layers` and `rope_scaling` in the config. transformers reads it
    back for the reference logits."""
    src, out = OUT / "deepseek_v4", OUT / "deepseek_v4_release"
    out.mkdir(parents=True, exist_ok=True)
    renames = {"model.embed_tokens.": "embed.", "model.hc_head.hc_": "hc_head_", "model.": "", ".attn.norm.": ".attn.kv_norm."}
    tensors = {}
    for name, t in load_file(src / "model.safetensors").items():
        for old, new in renames.items():
            name = name.replace(old, new)
        tensors[name] = t
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text())
    ratios = {"sliding_attention": 0, "compressed_sparse_attention": 4, "heavily_compressed_attention": 128}
    cfg["compress_ratios"] = [ratios[t] for t in cfg.pop("layer_types")]
    rates = cfg.pop("compress_rates")
    cfg["compress_rate_csa"], cfg["compress_rate_hca"] = rates["compressed_sparse_attention"], rates["heavily_compressed_attention"]
    cfg["num_hash_layers"] = cfg.pop("mlp_layer_types").count("hash_moe")
    yarn = cfg.pop("rope_parameters")["compress"]
    cfg["rope_scaling"] = {"type": "yarn", **{k: yarn[k] for k in ("factor", "original_max_position_embeddings", "beta_fast", "beta_slow")}}
    del cfg["partial_rotary_factor"]  # qk_rope_head_dim says it
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    reread(out, "deepseek_v4")


def release_ergo() -> None:
    """The ergo fixture with the config keys Ergo ships, which transformers converts on load."""
    src, out = OUT / "ergo", OUT / "ergo_release"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "model.safetensors", out)
    cfg = json.loads((src / "config.json").read_text())
    cfg["rope_theta"] = cfg.pop("rope_parameters")["sliding_attention"]["rope_theta"]
    cfg["local_attention_window"] = cfg.pop("sliding_window")
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    reread(out, "ergo")


def main() -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    # By default, skip families this transformers build does not have (Hy4-flash before its PR lands).
    names = sys.argv[1:] or [name for name in FAMILIES if FAMILIES[name].get("model_type", name) in CONFIG_MAPPING]
    for name in names:
        build(name, FAMILIES[name])
        if name == "deepseek_v4":
            release_deepseek_v4()
        elif name == "ergo":
            release_ergo()


if __name__ == "__main__":
    main()

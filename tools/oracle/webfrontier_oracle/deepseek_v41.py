"""DeepSeek V4.1 (model_type deepseek_v41) has no transformers implementation: the reference is
the release's own inference/model.py and engram.py, pinned below. They run on CPU here with the
tilelang kernels (kernel.py) replaced by exact torch versions. The activation fake-quantization
those kernels apply (FP8/FP4 rounding of activations and caches) is left out, as in the engines.

Writes out/models/deepseek_v41/ like tiny_models.py: a tiny checkpoint whose eight layers cover
every attention role of the release (window only; ratio-2 and ratio-1 compression; KV, index and
candidate sources; layers reusing them) plus an engram layer, and the reference logits of the
prompt decoded token by token. Also checks the engine's engram constants (compressed token map,
hash multipliers, bucket primes) against engram.py with the release's tokenizer and config.

Run: uv run python -m webfrontier_oracle.deepseek_v41
"""

import importlib.util
import json
import pathlib
import re
import sys
import types

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from transformers import PreTrainedTokenizerFast

from .tiny_models import PROMPT

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "tools" / "oracle" / "out" / "models" / "deepseek_v41"
FAMILIES = ROOT / "engines" / "core" / "src" / "families"

# inference/config.json keys (ModelArgs). Engram tables are tiny: the hash multipliers depend only
# on the layer id and the compressed vocabulary, so layer 1 hashes exactly as in the release.
ARGS = dict(
    max_batch_size=1,
    max_seq_len=64,
    dtype="bf16",
    expert_dtype=None,
    vocab_size=128,
    dim=64,
    moe_inter_dim=32,
    n_layers=8,
    n_mtp_layers=0,
    n_heads=4,
    n_routed_experts=8,
    n_shared_experts=1,
    n_activated_experts=2,
    score_func="sqrtsoftplus",
    route_scale=1.5,
    swiglu_limit=0.5,
    q_lora_rank=32,
    head_dim=32,
    rope_head_dim=8,
    norm_eps=1e-20,
    o_groups=2,
    o_lora_rank=16,
    window_size=4,
    compress_ratios=(0, 2, 2, 1, 1, 1, 1, 0),
    kv_source_layers=(1, 3),
    index_source_layers=(1, 3, 5),
    compress_rope_theta=40000.0,
    original_seq_len=32,
    rope_theta=10000.0,
    rope_factor=4,
    beta_fast=32,
    beta_slow=1,
    index_n_heads=2,
    index_head_dim=16,
    index_topk=3,
    candidate_source_layer=3,
    candidate_topk_blocks=2,
    candidate_block_size=2,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    engram_layer_ids=(1,),
    engram_max_ngram_size=4,
    engram_vocab_size=50,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_pad_id=2,
    engram_compressed_vocab_size=99092,
)

RELEASE_ENGRAM = dict(
    engram_layer_ids=(1, 14),
    engram_max_ngram_size=4,
    engram_vocab_size=16000000,
    engram_n_heads=8,
    engram_head_dim=256,
    engram_num_embeddings=(384006168, 384016682),
)


def kernel_module() -> types.ModuleType:
    """kernel.py's entry points, exact and on CPU (no activation fake-quantization)."""
    k = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=None, inplace=False):
        if not inplace:
            raise NotImplementedError("only quantized weights quantize their GEMM inputs")
        return x

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=None):
        if not inplace:
            raise NotImplementedError
        return x

    def quantized_gemm(*_args, **_kwargs):
        raise NotImplementedError("the tiny checkpoint has no quantized weights")

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        # Softmax over the gathered positions plus a per-head sink logit with no value.
        b, m, h, _ = q.shape
        o = torch.zeros_like(q)
        for bi in range(b):
            for mi in range(m):
                idx = topk_idxs[bi, mi]
                keys = kv[bi, idx[idx >= 0].long()].float()
                if keys.numel() == 0:
                    continue
                s = (q[bi, mi].float() @ keys.T) * softmax_scale
                mx = s.amax(-1).clamp_min(-1e30)
                p = torch.exp(s - mx[:, None])
                denom = p.sum(-1) + torch.exp(attn_sink.float() - mx)
                o[bi, mi] = ((p @ keys) / denom[:, None]).to(q.dtype)
        return o

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        hc, x = hc_mult, mixes.float()
        pre = torch.sigmoid(x[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
        post = 2 * torch.sigmoid(x[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
        comb = (x[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
        comb = comb.softmax(-1) + eps
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + eps)
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    k.act_quant, k.fp4_act_quant, k.sparse_attn, k.hc_split_sinkhorn = act_quant, fp4_act_quant, sparse_attn, hc_split_sinkhorn
    k.fp4_gemm = k.fp8_gemm = quantized_gemm
    return k


def load_reference():
    """inference/engram.py and model.py, with stand-ins for the kernels and the vision tower."""
    images = types.ModuleType("image_processor")
    images.IMAGE, images.IMAGE_END, images.IMAGE_NEW_LINE, images.IMAGE_START = range(4)
    vision = types.ModuleType("vision")
    vision.ViT = vision.Aligner = None
    sys.modules.update(kernel=kernel_module(), image_processor=images, vision=vision)
    mods = {}
    for name in ("engram", "model"):
        path = hf_hub_download(REPO, f"inference/{name}.py", revision=REVISION)
        spec = importlib.util.spec_from_file_location(name if name == "engram" else "deepseek_v41_model", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["engram"], mods["model"]


def check_engram(engram, tokenizer) -> None:
    lookup, size = engram.build_compressed_token_map(tokenizer)
    ours = np.fromfile(FAMILIES / "deepseek_1017_tokens.bin", dtype="<u4")
    assert size == 99092 and ours.tolist() == lookup, "compressed token map differs from engram.py"
    zig = (FAMILIES / "deepseek_v41.zig").read_text(encoding="utf-8")
    table = re.search(r"const multipliers = \[multiplier_layers\.len\]\[4\]u64\{(.*?)\};", zig, re.S).group(1)
    rows = [[int(v) for v in re.findall(r"\d+", row)] for row in table.split(".{")[1:]]
    layers = tuple(int(v) for v in re.search(r"const multiplier_layers = \[_\]usize\{(.*?)\}", zig).group(1).split(","))
    assert layers == RELEASE_ENGRAM["engram_layer_ids"]
    assert rows == engram.compute_hash_multipliers(layers, 4, size).tolist(), "hash multipliers differ from engram.py"
    layout = engram.EngramLayout.from_args(types.SimpleNamespace(**RELEASE_ENGRAM))
    sums = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)
    assert sums == RELEASE_ENGRAM["engram_num_embeddings"], "bucket primes do not tile the release's tables"
    print("engram: compressed token map, multipliers and bucket primes match engram.py")


def randomize(net: torch.nn.Module, g: torch.Generator) -> None:
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith(("norm.weight", "q_weight", "k_weight")):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            elif name.endswith("ffn.gate.bias"):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
            elif re.search(r"hc_(attn|ffn)_scale$", name):
                p.copy_(0.5 + 0.1 * torch.randn(p.shape, generator=g))
            elif re.search(r"hc_(attn|ffn)_base$", name) or name.endswith("attn_sink"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif p.dtype == torch.float8_e8m0fnu:
                # Engram table scales: powers of two around 1/16.
                exps = torch.randint(120, 126, p.shape, generator=g, dtype=torch.uint8)
                p.data = exps.view(torch.float8_e8m0fnu)
            elif p.dtype == torch.float8_e4m3fn:
                p.data = (2 * torch.randn(p.shape, generator=g)).to(torch.float8_e4m3fn)
            else:
                p.copy_(0.08 * torch.randn(p.shape, generator=g))


def hf_config(tables: tuple[int, ...]) -> dict:
    """The release's config.json layout (text_config keys) for the tiny ModelArgs."""
    a = ARGS
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": a["vocab_size"],
            "hidden_size": a["dim"],
            "moe_intermediate_size": a["moe_inter_dim"],
            "num_hidden_layers": a["n_layers"],
            "num_attention_heads": a["n_heads"],
            "num_key_value_heads": 1,
            "head_dim": a["head_dim"],
            "qk_rope_head_dim": a["rope_head_dim"],
            "q_lora_rank": a["q_lora_rank"],
            "o_lora_rank": a["o_lora_rank"],
            "o_groups": a["o_groups"],
            "hidden_act": "silu",
            "swiglu_limit": a["swiglu_limit"],
            "rms_norm_eps": a["norm_eps"],
            "tie_word_embeddings": False,
            "max_position_embeddings": a["max_seq_len"],
            "rope_theta": a["rope_theta"],
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": a["rope_factor"],
                "beta_fast": a["beta_fast"],
                "beta_slow": a["beta_slow"],
                "original_max_position_embeddings": a["original_seq_len"],
            },
            "n_routed_experts": a["n_routed_experts"],
            "n_shared_experts": a["n_shared_experts"],
            "num_experts_per_tok": a["n_activated_experts"],
            "scoring_func": a["score_func"],
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": a["route_scale"],
            "sliding_window": a["window_size"],
            "compress_ratios": list(a["compress_ratios"]),
            "compress_rope_theta": a["compress_rope_theta"],
            "kv_source_layer_ids": list(a["kv_source_layers"]),
            "index_source_layer_ids": list(a["index_source_layers"]),
            "index_n_heads": a["index_n_heads"],
            "index_head_dim": a["index_head_dim"],
            "index_topk": a["index_topk"],
            "candidate_source_layer_id": a["candidate_source_layer"],
            "candidate_topk_blocks": a["candidate_topk_blocks"],
            "candidate_block_size": a["candidate_block_size"],
            "hc_mult": a["hc_mult"],
            "hc_sinkhorn_iters": a["hc_sinkhorn_iters"],
            "hc_eps": a["hc_eps"],
            "engram_layer_ids": list(a["engram_layer_ids"]),
            "engram_num_embeddings": list(tables),
            "engram_max_ngram_size": a["engram_max_ngram_size"],
            "engram_vocab_size": a["engram_vocab_size"],
            "engram_n_heads": a["engram_n_heads"],
            "engram_head_dim": a["engram_head_dim"],
            "engram_pad_token_id": a["engram_pad_id"],
            "engram_compressed_vocab_size": a["engram_compressed_vocab_size"],
        },
    }


def main() -> None:
    engram, model = load_reference()
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    check_engram(engram, tokenizer)

    layout = engram.EngramLayout.from_args(types.SimpleNamespace(**ARGS, engram_num_embeddings=()))
    tables = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)
    args = model.ModelArgs(**ARGS, engram_num_embeddings=tables)
    torch.manual_seed(1234)
    net = model.Transformer(args, tokenizer)
    randomize(net, torch.Generator().manual_seed(1234))
    # Everything in f32 except the engram tables, which stay FP8 as in the release.
    fp8 = {n: p.data for n, p in net.named_parameters() if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu)}
    net.float()
    for n, p in net.named_parameters():
        if n in fp8:
            p.data = fp8[n]
    # The dequantized engram rows are cast to bf16, exactly (E4M3 times a power of two fits);
    # widen them back so the f32 wkv projection takes them.
    lookup = model.ParallelEngramEmbedding.forward
    model.ParallelEngramEmbedding.forward = lambda self, indices: lookup(self, indices).float()

    logits = []
    for pos, tok in enumerate(PROMPT):
        _, out, _ = net(torch.tensor([[tok]]), start_pos=pos)
        logits.append(out[0].float().numpy())
    logits = np.stack(logits)

    OUT.mkdir(parents=True, exist_ok=True)
    state = {n: t.contiguous() for n, t in net.state_dict().items()}
    save_file(state, OUT / "model.safetensors")
    (OUT / "config.json").write_text(json.dumps(hf_config(tables), indent=2))
    (OUT / "logits.f32").write_bytes(np.ascontiguousarray(logits, dtype=np.float32).tobytes())
    (OUT / "expect.json").write_text(json.dumps({"family": "deepseek_v41", "tokens": PROMPT, "vocab": int(logits.shape[1])}, indent=2))
    print(f"deepseek_v41: {sum(t.numel() for t in state.values())} params, logits {logits.shape}")


if __name__ == "__main__":
    main()

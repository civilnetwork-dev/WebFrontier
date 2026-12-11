"""Split-scale checkpoint formats and transformers' own dequantization of them, for
engines/core/tests/quant_test.zig.

Writes out/quant/split_<fmt>.values, .scales and .f32 for a 256x256 matrix:
mx4 (MXFP4 experts), nv4 (NVFP4 with an amax / denominator factor of 1.5), mx8 (MXFP8),
f8b (FP8 with f32 128x128 `weight_scale_inv`), f8be (FP8 with E8M0 128x128 scales) and
f8be32 (FP8 with E8M0 32x32 scales: the DeepSeek V4.1 release, which has no transformers
implementation; its inference/kernel.py fp8_gemm scales each 32x32 weight block).
Also out/quant/packed/model.safetensors: the nv4 matrix as compressed-tensors names it.
"""

import pathlib

import torch
from safetensors.torch import save_file
from transformers.conversion_mapping import Inkling2LoopDequantizeExperts
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "quant"
R = C = 256


def fp8(g: torch.Generator, shape) -> torch.Tensor:
    # Moderate finite E4M3 values (no NaN bytes).
    return (torch.randn(*shape, generator=g) * 4).to(torch.float8_e4m3fn)


def e8m0(g: torch.Generator, shape) -> torch.Tensor:
    return torch.randint(120, 134, shape, generator=g, dtype=torch.uint8)


def save(name: str, values: torch.Tensor, scales: torch.Tensor, ref: torch.Tensor) -> None:
    (OUT / f"split_{name}.values").write_bytes(values.contiguous().view(torch.uint8).numpy().tobytes())
    (OUT / f"split_{name}.scales").write_bytes(scales.contiguous().view(torch.uint8).numpy().tobytes())
    (OUT / f"split_{name}.f32").write_bytes(ref.float().contiguous().numpy().tobytes())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(11)
    deq = Inkling2LoopDequantizeExperts()

    codes = torch.randint(0, 256, (1, R, C // 2), generator=g, dtype=torch.uint8)
    sc = e8m0(g, (1, R, C // 32))
    ref = convert_moe_packed_tensors(codes.view(1, R, C // 32, 16), sc, dtype=torch.float32).transpose(1, 2)
    save("mx4", codes, sc, ref)

    sc = (torch.rand(1, R, C // 16, generator=g) * 2 + 0.25).to(torch.float8_e4m3fn)
    amax, den = torch.tensor([3.0]), torch.tensor([2.0])
    pats = ["w", "s", "a", "d"]
    ref = deq.convert({"w": codes, "s": sc, "a": amax, "d": den}, pats, ["out"])["out"]
    save("nv4", codes, sc, ref)
    # compressed-tensors divides by the global scale: 1 / 1.5.
    (OUT / "packed").mkdir(exist_ok=True)
    packed = {"w.weight_packed": codes[0], "w.weight_scale": sc[0], "w.weight_global_scale": den / amax}
    save_file({k: v.contiguous() for k, v in packed.items()}, OUT / "packed" / "model.safetensors")

    vals = fp8(g, (1, R, C))
    sc = e8m0(g, (1, R, C // 32))
    ref = deq.convert({"w": vals, "s": sc}, ["w", "s", "a", "d"], ["out"])["out"]
    save("mx8", vals, sc, ref)

    vals = fp8(g, (R, C))
    sinv = torch.rand(R // 128, C // 128, generator=g) + 0.5
    ref = vals.float() * sinv.repeat_interleave(128, 0).repeat_interleave(128, 1)
    save("f8b", vals, sinv, ref)

    sc = e8m0(g, (R // 128, C // 128))
    ref = vals.float() * torch.exp2(sc.float() - 127).repeat_interleave(128, 0).repeat_interleave(128, 1)
    save("f8be", vals, sc, ref)

    sc = e8m0(g, (R // 32, C // 32))
    ref = vals.float() * torch.exp2(sc.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    save("f8be32", vals, sc, ref)


if __name__ == "__main__":
    main()

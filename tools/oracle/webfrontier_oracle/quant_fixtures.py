"""Random GGUF blocks and gguf-py's decoding of them, for engines/core/tests/quant_test.zig.

Writes out/quant/<type>.blocks (raw blocks) and <type>.f32 (decoded weights).
Scale fields are rewritten to finite, moderate values so every decoded weight is finite.
"""

import pathlib

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import quants
from gguf.constants import GGML_QUANT_SIZES

OUT = pathlib.Path(__file__).resolve().parents[1] / "out" / "quant"
N_BLOCKS = 64

# Byte offsets of the f16 scale fields in each block, set to a sane f16 value.
F16_FIELDS = {
    T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0],
    T.Q2_K: [80, 82], T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208],
    T.IQ2_XXS: [0], T.IQ2_XS: [0], T.IQ2_S: [0], T.IQ3_XXS: [0], T.IQ3_S: [0], T.IQ1_S: [0],
    T.IQ4_NL: [0], T.IQ4_XS: [0], T.TQ1_0: [52], T.TQ2_0: [64],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for qt, fields in list(F16_FIELDS.items()) + [(T.IQ1_M, []), (T.MXFP4, []), (T.NVFP4, []), (T.BF16, []), (T.F16, [])]:
        bs, ts = GGML_QUANT_SIZES[qt]
        if qt in (T.BF16, T.F16):
            vals = rng.standard_normal(256 * 4).astype(np.float32)
            raw = (vals.astype(np.float16) if qt == T.F16 else quants.quantize(vals, qt)).view(np.uint8)
        else:
            raw = rng.integers(0, 256, size=(N_BLOCKS, ts), dtype=np.uint8)
            for off in fields:
                d = rng.uniform(0.001, 0.05, size=N_BLOCKS).astype(np.float16).view(np.uint8).reshape(N_BLOCKS, 2)
                raw[:, off : off + 2] = d
            if qt == T.IQ1_M:  # its f16 scale is spread over the top nibbles of the scales
                d = rng.uniform(0.001, 0.05, size=N_BLOCKS).astype(np.float16).view(np.uint16)
                sc = raw[:, 48:56].copy().view(np.uint16).reshape(N_BLOCKS, 4) & 0x0FFF
                for i in range(4):
                    sc[:, i] |= ((d >> (4 * i)) & 0xF).astype(np.uint16) << 12
                raw[:, 48:56] = sc.view(np.uint8).reshape(N_BLOCKS, 8)
            if qt == T.MXFP4:
                raw[:, 0] = rng.integers(110, 130, size=N_BLOCKS)
            if qt == T.NVFP4:
                raw[:, 0:4] = rng.integers(1, 0x7E, size=(N_BLOCKS, 4))
        deq = quants.dequantize(raw.reshape(-1), qt).astype(np.float32)
        assert np.isfinite(deq).all(), qt.name
        name = qt.name.lower()
        (OUT / f"{name}.blocks").write_bytes(raw.tobytes())
        (OUT / f"{name}.f32").write_bytes(deq.tobytes())
        print(f"{name}: {deq.size} weights")


if __name__ == "__main__":
    main()

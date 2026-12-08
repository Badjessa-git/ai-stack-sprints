"""Quantization: store weights in 8 or 4 bits instead of 32.

A float32 weight takes 4 bytes. GPT-2 small is 124M of them, about
500 MB. Quantizing stores each weight as a small integer plus, for each
group of weights, one float scale:

    w  ~  q * scale,     q an integer in [-127, 127] (int8) or [-7, 7] (int4)

Symmetric quantization: scale = max(|w| in the group) / qmax, then
q = round(w / scale). The worst error is half a step, scale / 2. So the
whole game is choosing groups whose max is small: one outlier makes the
whole group's steps coarse.

- **per-tensor**: one scale for the whole matrix. One outlier ruins it.
- **per-channel**: one scale per output column. That's the int8 standard.
- **per-group**: one scale per 32 (or 64, 128) consecutive weights. With
  4 bits you need groups this small to keep quality. That's how llama.cpp's
  Q4 formats and GPTQ/AWQ checkpoints work.

Two int4 values fit in one byte, so int4 storage packs them.

Order of work (tests/test_quant.py):
    1. quantize_int8 / dequantize_int8      TestInt8
    2. pack_int4 / unpack_int4              TestPack
    3. quantize_int4 / dequantize_int4      TestInt4
    4. QuantizedParams                      TestQuantizedParams
"""

import numpy as np
from typing import Any, Dict, Optional, Tuple


def quantize_int8(
    w: np.ndarray,  # float32, e.g. (C, 3C) GPT-2 weight (in, out)
    axis: Optional[
        int
    ] = 0,  # axis to reduce over: 0 = one scale per output column; None = one scale for the whole matrix
) -> Tuple[
    np.ndarray, np.ndarray
]:  # q: int8, same shape as w;  scale: float32, w's shape with `axis` -> 1
    """Symmetric int8, one scale per slice along `axis`. Return (q, scale).

    GPT-2's weights are (in, out) (Sprint 4's Conv1D layout), so axis=0
    reduces over the inputs and gives one scale per output column. scale
    has w's shape with that axis kept as size 1 (keepdims), so q * scale
    broadcasts back.

    - scale = max(|w|) over `axis` / 127, as float32
    - a slice that is all zeros gets scale 1.0 (avoid dividing by 0)
    - q = round(w / scale), clipped to [-127, 127], as int8"""
    qmax = 127.0
    abs_max = np.max(np.abs(w), axis=axis, keepdims=True)
    scale = np.where(abs_max == 0, 1.0, abs_max / qmax).astype(np.float32)
    q_w = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q_w, scale


def dequantize_int8(
    q: np.ndarray,  # int8, e.g. (in, out)
    scale: np.ndarray,  # float32, e.g. (1, out)
) -> np.ndarray:  # float32, same shape as q
    return q.astype(np.float32) * scale


def pack_int4(
    q: np.ndarray,  # ints in [-8, 7], shape (..., n), n even
) -> np.ndarray:  # uint8, shape (..., n // 2)
    """Pack int values in [-8, 7] two per byte along the last axis (which
    must have even length, else ValueError). Shift each value by +8 to get
    0..15. The EVEN index goes in the low 4 bits, the odd one in the high 4.
    Returns uint8 with the last axis halved."""
    if q.shape[-1] % 2:
        raise ValueError("last axis must have even length")
    u = (q.astype(np.int16) + 8).astype(np.uint8)  # -8..7 → 0..15
    low, high = u[..., 0::2], u[..., 1::2]  # even indexes, odd indexes
    return (low | (high << 4)).astype(np.uint8)  # two per byte


def unpack_int4(
    packed: np.ndarray,  # uint8, shape (..., n // 2)
) -> np.ndarray:  # int8, shape (..., n)
    """The inverse of pack_int4: uint8 (..., n/2) -> int8 (..., n)."""
    low = packed & 0x0F  # bottom 4 bits
    high = packed >> 4  # top 4 bits
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.int8)
    out[..., 0::2] = low.astype(np.int8) - 8  # back into the even slots
    out[..., 1::2] = high.astype(np.int8) - 8  # and the odd slots
    return out


def quantize_int4(
    w: np.ndarray,  # float32 (in, out), in divisible by group_size
    group_size: int = 32,  # rows sharing one scale
) -> Tuple[
    np.ndarray, np.ndarray
]:  # packed: uint8 (out, in // 2);  scale: float32 (in // group_size, 1, out)
    """Symmetric int4 in groups along axis 0 (the input axis of a GPT-2
    (in, out) weight): every `group_size` consecutive rows of each column
    share a scale. Return (packed, scale).

    - w.shape[0] must be divisible by group_size (else ValueError)
    - view w as (n_groups, group_size, out); scale = max(|w|) per group
      / 7, shape (n_groups, 1, out), float32; all-zero groups get 1.0
    - q = round(w / scale) clipped to [-7, 7], back to (in, out)
    - pack along axis 0: pack_int4 packs the LAST axis, so pack q.T and
      store that: packed is (out, in / 2) uint8"""
    n_in, n_out = w.shape  # (64, 6)
    if n_in % group_size:
        raise ValueError(f"{n_in} rows don't split into groups of {group_size}")

    groups = w.reshape(n_in // group_size, group_size, n_out)  # (2, 32, 6)
    abs_max = np.max(
        np.abs(groups), axis=1, keepdims=True
    )  # (2, 1, 6): down each column, per group
    scale = np.where(abs_max == 0, 1.0, abs_max / 7.0).astype(np.float32)
    q = np.clip(np.round(groups / scale), -7, 7).astype(np.int8)  # (2, 32, 6)

    q = q.reshape(n_in, n_out)  # (64, 6)
    return pack_int4(q.T), scale


def dequantize_int4(
    packed: np.ndarray,  # uint8 (out, in // 2)
    scale: np.ndarray,  # float32 (n_groups, 1, out)
    group_size: int = 32,
) -> np.ndarray:  # float32 (in, out)
    """The inverse: (out, in/2) uint8 + (n_groups, 1, out) scales ->
    (in, out) float32."""
    q = unpack_int4(packed).T  # (6, 32) → (6, 64) → (64, 6)
    n_in, n_out = q.shape
    groups = q.reshape(n_in // group_size, group_size, n_out)  # (2, 32, 6)
    w = groups.astype(np.float32) * scale  # (2, 1, 6) broadcasts over the 32 rows
    return w.reshape(n_in, n_out)  # (64, 6)


class QuantizedParams(dict):
    """A params dict that stores some weights quantized and dequantizes
    them when they're read, so Sprint 4's GPT2 (which only ever does
    p[name]) runs on it unchanged:

        qp = QuantizedParams.from_params(model.p, bits=8)
        GPT2(cfg, qp).forward(ids)

    At rest, the quantized weights take 1/4 (int8) or about 1/8 (int4) of
    the memory. The price: every read dequantizes a whole matrix, so
    NumPy runs SLOWER, not faster. Real speedups need kernels that compute
    on the integers directly (llama.cpp, bitsandbytes). The benchmark
    measures both sides honestly."""

    QUANTIZE = (
        ".attn.c_attn.weight",
        ".attn.c_proj.weight",
        ".mlp.c_fc.weight",
        ".mlp.c_proj.weight",
    )

    def __init__(self, bits: int = 8, group_size: int = 32) -> None:  # bits: 8 or 4
        super().__init__()
        self.bits, self.group_size = bits, group_size
        self.packed = {}  # name -> (q, scale)

    @classmethod
    def from_params(
        cls,
        params: Dict[str, np.ndarray],  # Sprint 4's float32 weights by name
        bits: int = 8,
        group_size: int = 32,
    ) -> "QuantizedParams":
        """Quantize every block matrix (names ending in QUANTIZE); keep
        embeddings, layer norms and biases in float32 (they're small, or
        sensitive: wte is also the output head). Store the quantized ones
        in self.packed and the rest as normal dict entries."""
        quant = cls(bits, group_size)
        for name, weights in params.items():
            if name.endswith(cls.QUANTIZE):
                if bits == 8:
                    q, scale = quantize_int8(weights)
                elif bits == 4:
                    q, scale = quantize_int4(weights, group_size)
                else:
                    raise ValueError("Invalid bits size set")

                quant.packed[name] = (q, scale)  # Store quantized weights in packed
            else:
                quant[name] = weights

        return quant

    def __getitem__(self, name: str) -> np.ndarray:  # float32, dequantized if needed
        """Dequantize on read if the name is in self.packed; else the
        normal dict lookup."""
        if name in self.packed:
            q, scale = self.packed[name]
            return (
                dequantize_int8(q, scale)
                if self.bits == 8
                else dequantize_int4(q, scale, self.group_size)
            )

        return super().__getitem__(name)

    def __contains__(self, name: object) -> bool:
        return name in self.packed or dict.__contains__(self, name)

    def nbytes(self) -> int:
        """Bytes at rest: the float entries plus every q and scale."""
        floats = sum(v.nbytes for v in self.values())
        quantized = sum(q.nbytes + s.nbytes for q, s in self.packed.values())
        return floats + quantized

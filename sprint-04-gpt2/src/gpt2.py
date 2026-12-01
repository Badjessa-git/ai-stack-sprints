"""GPT-2, forward pass only, in plain NumPy.

This is your Sprint 3 transformer, with three changes:

- **No autograd.** Serving a model never calls backward(), so every
  function here takes arrays and returns arrays. No Tensor, no graph.
  It's simpler and much faster than the training engine.
- **GPT-2's exact shapes and names.** Weights come from OpenAI's trained
  checkpoint, so the code has to match how they were stored: one fused
  (C, 3C) matrix for q, k and v; Conv1D layout (multiply as x @ W, no
  transpose); and the output head reuses the token embedding (tied).
- **Real scale.** 124M parameters, 12 layers, 12 heads, 768 wide, a
  1,024-token context. Same block, repeated 12 times.

Shapes below: T = sequence length, C = n_embd, H = n_head, D = C // H,
V = vocab_size (50257). The comment after each argument is its shape.
All arrays are np.ndarray of float32 unless a comment says otherwise.
Everything works on ONE sequence, x of shape (T, C). Batching comes in
Sprint 7.

Order of work (tests/test_gpt2.py):
    1. layer_norm, gelu, softmax          TestOps
    2. attention                          TestAttention
    3. mlp, block                         TestBlock
    4. map_hf_names                       TestLoading
    5. GPT2.forward                       TestModel
Then tests/test_real_gpt2.py, once data/gpt2/ is downloaded.
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .safetensors import load as load_safetensors


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_ctx: int = 1024
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    eps: float = 1e-5

    @classmethod
    def from_json(cls, path: str) -> "GPT2Config":
        c = json.load(open(path))
        return cls(
            vocab_size=c["vocab_size"],
            n_ctx=c.get("n_positions", c.get("n_ctx", 1024)),
            n_embd=c["n_embd"],
            n_head=c["n_head"],
            n_layer=c["n_layer"],
            eps=c.get("layer_norm_epsilon", 1e-5),
        )


# ---- the ops --------------------------------------------------------------


def layer_norm(
    x: np.ndarray,  # (T, C)   any (..., C) works: each row on its own
    w: np.ndarray,  # (C,)     scale, e.g. p["h.0.ln_1.weight"]
    b: np.ndarray,  # (C,)     shift, e.g. p["h.0.ln_1.bias"]
    eps: float = 1e-5,
) -> np.ndarray:  # (T, C)
    """Normalize each row of x to mean 0, variance 1 over the last axis, then
    scale by w and shift by b. Variance is the plain mean of squared
    deviations (np.var's default), and eps goes inside the square root."""
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    std = (var + eps) ** 0.5
    out = (x - mean) / std
    return out * w + b


def gelu(
    x: np.ndarray,  # any shape, e.g. (T, 4C); applied to each number on its own
) -> np.ndarray:  # same shape as x
    """GPT-2's GELU is the tanh approximation:
        0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))
    Compute the constant with math, not np (see attention's note on
    float64 scalars): float32 in, float32 out."""
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(
    x: np.ndarray,  # any shape, e.g. scores (H, T, T)
    axis: int = -1,  # the axis that sums to 1 afterwards
) -> np.ndarray:  # same shape as x
    """Stable softmax: subtract the max along `axis` before exp."""
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    s = e.sum(axis=axis, keepdims=True)
    return e / s


def attention(
    x: np.ndarray,  # (T, C)    the layer-normed input, one row per token
    w_qkv: np.ndarray,  # (C, 3C)   q, k, v weights side by side: c_attn.weight
    b_qkv: np.ndarray,  # (3C,)     c_attn.bias
    w_out: np.ndarray,  # (C, C)    c_proj.weight
    b_out: np.ndarray,  # (C,)      c_proj.bias
    n_head: int,  # H (12)
) -> np.ndarray:  # (T, C)
    """Causal multi-head self-attention. x: (T, C) -> (T, C).

    1. qkv = x @ w_qkv + b_qkv                 (T, 3C)
    2. q, k, v = split qkv into three (T, C)   (q first, then k, then v;
       take C from qkv's width // 3, not from x, so a test can pass a
       narrower w_qkv to check one head on its own)
    3. split heads: (T, C) -> (T, H, D) -> (H, T, D)
    4. scores = q @ kᵀ / sqrt(D)               (H, T, T)
       Use math.sqrt(D), not np.sqrt(D). np.sqrt returns a NumPy float64
       scalar, and NumPy 2 lets that promote float32 arrays to float64.
       Everything downstream then runs in float64 and every weight
       matrix gets converted on every call: about 10x slower, with
       identical output. (TestModel.test_stays_float32 checks.)
    5. causal mask: position t may not see t' > t (set those to -inf,
       or a big negative number, before softmax)
    6. out = softmax(scores) @ v               (H, T, D)
    7. merge heads: (H, T, D) -> (T, H, D) -> (T, C)
    8. return out @ w_out + b_out

    Sprint 3 did this with one module per head. Here all heads are one
    reshape: same math, one matrix multiply instead of H."""
    qkv = x @ w_qkv + b_qkv
    T = x.shape[0]
    C = qkv.shape[-1] // 3  # from qkv's width, as the docstring says
    D = C // n_head
    q = qkv[:, :C]
    k = qkv[:, C : 2 * C]
    v = qkv[:, 2 * C :]

    q = q.reshape(T, n_head, D).transpose(1, 0, 2)  # (T, C) → (T, H, D) → (H, T, D)
    k = k.reshape(T, n_head, D).transpose(1, 0, 2)
    v = v.reshape(T, n_head, D).transpose(1, 0, 2)

    scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)
    mask = np.triu(np.full((T, T), -1e9, dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores, axis=-1)
    out = weights @ v  # (H, T, T) @ (H, T, D) -> (H, T, D)
    out = out.transpose(1, 0, 2).reshape(T, C)  # (H, T, D) -> (T, H, D) -> (T, C)
    return out @ w_out + b_out  # (T, C) @ (C, C) -> (T, C)


def mlp(
    x: np.ndarray,  # (T, C)
    w_fc: np.ndarray,  # (C, 4C)   mlp.c_fc.weight
    b_fc: np.ndarray,  # (4C,)     mlp.c_fc.bias
    w_proj: np.ndarray,  # (4C, C)   mlp.c_proj.weight
    b_proj: np.ndarray,  # (C,)      mlp.c_proj.bias
) -> np.ndarray:  # (T, C)
    """Feed-forward: (T, C) -> (T, 4C) -> gelu -> (T, C)."""
    return gelu(x @ w_fc + b_fc) @ w_proj + b_proj


def block(
    x: np.ndarray,  # (T, C)    the residual stream
    p: Dict[str, np.ndarray],  # all weights by name: "h.{i}.ln_1.weight" -> (C,), ...
    i: int,  # which block, 0 .. n_layer-1
    n_head: int,  # H (12)
    eps: float = 1e-5,
) -> np.ndarray:  # (T, C)
    """Transformer block i, pre-norm, two residual adds (Sprint 3 Step 4):
        x = x + attention(layer_norm(x, ln_1))
        x = x + mlp(layer_norm(x, ln_2))
    p is the params dict: block i's weights are p[f"h.{i}.ln_1.weight"],
    p[f"h.{i}.attn.c_attn.weight"], ... (see expected_shapes)."""
    h = f"h.{i}."  # prefix for block i, e.g. "h.0." ... "h.11."

    # Attention half: norm -> attention -> add back to x (residual).
    a = layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], eps)
    a = attention(
        a,
        p[h + "attn.c_attn.weight"],
        p[h + "attn.c_attn.bias"],  # w_qkv, b_qkv
        p[h + "attn.c_proj.weight"],
        p[h + "attn.c_proj.bias"],  # w_out, b_out
        n_head,
    )
    x = x + a

    # MLP half: norm -> mlp -> add back to x (residual).
    m = layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], eps)
    m = mlp(
        m,
        p[h + "mlp.c_fc.weight"],
        p[h + "mlp.c_fc.bias"],  # w_fc, b_fc
        p[h + "mlp.c_proj.weight"],
        p[h + "mlp.c_proj.bias"],  # w_proj, b_proj
    )
    x = x + m
    return x


# ---- weights --------------------------------------------------------------


def expected_shapes(
    cfg: GPT2Config,
) -> Dict[str, Tuple[int, ...]]:  # name -> shape, e.g. "wte.weight" -> (V, C)
    """Every parameter GPT-2 needs, by name, with its shape."""
    C, V = cfg.n_embd, cfg.vocab_size
    shapes = {
        "wte.weight": (V, C),
        "wpe.weight": (cfg.n_ctx, C),
        "ln_f.weight": (C,),
        "ln_f.bias": (C,),
    }
    for i in range(cfg.n_layer):
        h = f"h.{i}."
        shapes.update(
            {
                h + "ln_1.weight": (C,),
                h + "ln_1.bias": (C,),
                h + "attn.c_attn.weight": (C, 3 * C),
                h + "attn.c_attn.bias": (3 * C,),
                h + "attn.c_proj.weight": (C, C),
                h + "attn.c_proj.bias": (C,),
                h + "ln_2.weight": (C,),
                h + "ln_2.bias": (C,),
                h + "mlp.c_fc.weight": (C, 4 * C),
                h + "mlp.c_fc.bias": (4 * C,),
                h + "mlp.c_proj.weight": (4 * C, C),
                h + "mlp.c_proj.bias": (C,),
            }
        )
    return shapes


def map_hf_names(
    tensors: Dict[str, np.ndarray],  # raw safetensors names: "h.0.attn.c_attn.weight" (C, 3C), ...
    cfg: GPT2Config,
) -> Dict[str, np.ndarray]:  # our names -> float32 arrays, shapes as expected_shapes(cfg)
    """Turn the raw tensors from Hugging Face's model.safetensors into the
    params dict this file uses. Return {name: float32 array}.

    What the checkpoint actually contains (print the names and look):
    - names may carry a "transformer." prefix (some exports) or not: strip it
    - per-layer "h.{i}.attn.bias" and "h.{i}.attn.masked_bias" are NOT
      weights: they're the stored causal mask. Drop them.
    - "lm_head.weight", if present, is the same matrix as wte.weight (tied
      embeddings): drop it too; forward() reuses wte.

    Then check against expected_shapes(cfg): a missing name raises KeyError
    naming it; a wrong shape raises ValueError naming the tensor and both
    shapes; an extra, unknown name raises ValueError too. Loading a
    checkpoint silently wrong is the worst possible failure, so be strict."""

    # --- Step 1: clean up the names, drop what isn't a weight ---------------
    params = {}
    for name, arr in tensors.items():
        # Some exports call it "transformer.h.0.ln_1.weight"; we want "h.0.ln_1.weight".
        if name.startswith("transformer."):
            name = name[len("transformer.") :]

        # The stored causal mask (and its fill value) are buffers, not weights.
        # attention() builds its own mask, so throw these away.
        if name.endswith((".attn.bias", ".attn.masked_bias")):
            continue

        # The output head is the same matrix as wte (tied); forward() reuses wte.
        if name == "lm_head.weight":
            continue

        params[name] = arr

    # --- Step 2: be strict. Every expected tensor, right shape, nothing extra --
    expected = expected_shapes(cfg)  # {name: shape} for GPT-2

    for name, shape in expected.items():
        if name not in params:  # missing -> KeyError naming it
            raise KeyError(f"checkpoint is missing {name}")
        if tuple(params[name].shape) != tuple(shape):  # wrong shape -> ValueError
            raise ValueError(
                f"{name}: checkpoint has shape {params[name].shape}, expected {shape}"
            )

    unknown = set(params) - set(expected)  # names we don't know what to do with
    if unknown:
        raise ValueError(f"unknown tensors in checkpoint: {sorted(unknown)}")

    # --- Step 3: hand back float32 arrays -------------------------------------
    return {name: np.asarray(arr, dtype=np.float32) for name, arr in params.items()}


def random_params(
    cfg: GPT2Config,
    seed: int = 0,
    scale: float = 0.02,
) -> Dict[str, np.ndarray]:  # same names and shapes as expected_shapes(cfg)
    """Small random weights with the right names and shapes (for tests)."""
    rng = np.random.default_rng(seed)
    p = {}
    for name, shape in expected_shapes(cfg).items():
        if name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight")):
            p[name] = np.ones(shape, np.float32)
        elif name.endswith(".bias") and "ln" in name:
            p[name] = np.zeros(shape, np.float32)
        else:
            p[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    return p


# ---- the model ------------------------------------------------------------


class GPT2:
    def __init__(
        self,
        cfg: GPT2Config,
        params: Dict[str, np.ndarray],  # from map_hf_names; stored as self.p
    ) -> None:
        self.cfg = cfg
        self.p = params

    @classmethod
    def from_dir(cls, path: str) -> "GPT2":  # path: folder with config.json + model.safetensors
        """Load data/gpt2/ (config.json + model.safetensors)."""
        cfg = GPT2Config.from_json(os.path.join(path, "config.json"))
        tensors = load_safetensors(os.path.join(path, "model.safetensors"))
        return cls(cfg, map_hf_names(tensors, cfg))

    def forward(
        self,
        ids: Sequence[int],  # (T,)  token ids, T <= n_ctx
    ) -> np.ndarray:  # (T, V)  logits: one score per vocab token, per position
        """ids: list/array of T token ids (T <= n_ctx) -> logits (T, V).

        x = wte[ids] + wpe[0..T-1]; every block in order; final layer_norm
        (ln_f); logits = x @ wteᵀ (the tied head: the same matrix that turned
        ids into vectors turns vectors back into a score per token)."""
        ids = np.asarray(ids)  # list -> array, so it can index wte
        T = len(ids)  # number of tokens
        assert (
            T <= self.cfg.n_ctx
        ), f"{T} tokens is longer than the context ({self.cfg.n_ctx})"
        p = self.p  # the params dict from map_hf_names

        # 1. Embeddings: what each token is + where it is.
        #    wte[ids] picks one row per token -> (T, C)
        #    wpe[:T]  picks the rows for positions 0..T-1 -> (T, C)
        x = p["wte.weight"][ids] + p["wpe.weight"][:T]

        # 2. The 12 transformer blocks, in order. Each one is (T, C) -> (T, C).
        for i in range(self.cfg.n_layer):
            x = block(x, p, i, self.cfg.n_head, self.cfg.eps)

        # 3. Final layer norm.
        x = layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], self.cfg.eps)

        # 4. Tied head: the token embedding, used backwards.
        #    (T, C) @ (C, V) -> (T, V): one score per vocab token, per position.
        return x @ p["wte.weight"].T

    def generate_greedy(
        self,
        ids: Sequence[int],  # the prompt's token ids
        n_new: int,  # how many tokens to add
    ) -> List[int]:  # prompt + n_new new ids
        """Scaffold: the slow way, a full forward pass per new token.
        Sprint 5 replaces this with a KV cache."""
        ids = list(ids)
        for _ in range(n_new):
            window = ids[-self.cfg.n_ctx :]
            ids.append(int(np.argmax(self.forward(window)[-1])))
        return ids

"""A KV cache for your Sprint 4 GPT-2.

Without a cache, generating token number t reruns the model over all t
tokens so far, so a 500-token reply costs about 500²/2 token-passes. But
a token's key and value never change once computed: position 3's key is the
same whether the sequence is 4 tokens long or 400. So keep them. Each new
token then costs one token-pass: compute its own q, k, v, append k and v
to the cache, and attend over everything cached.

The cache is two arrays per layer, preallocated to the longest sequence
you'll allow:

    k[layer] : (H, max_len, D)       v[layer] : (H, max_len, D)
    (so self.k is (n_layer, H, max_len, D), all layers in one array)
    length   : how many positions are filled (the same for every layer)

Order of work (tests/test_kv_cache.py):
    1. KVCache.update            TestKVCache
    2. attention_cached          TestAttentionCached
    3. forward_cached            TestForwardCached
"""

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .deps import sprint

g4 = sprint("sprint-04-gpt2").gpt2  # your Sprint 4 model: layer_norm, mlp, softmax, ...


class KVCache:
    def __init__(
        self,
        n_layer: int,  # 12 for GPT-2 small
        n_head: int,  # H (12)
        head_dim: int,  # D = C // H (64)
        max_len: int,  # most positions it can hold (n_ctx, 1024)
        dtype: type = np.float32,
    ) -> None:
        self.k = np.zeros((n_layer, n_head, max_len, head_dim), dtype)
        self.v = np.zeros((n_layer, n_head, max_len, head_dim), dtype)
        self.max_len = max_len
        self.length = 0

    @classmethod
    def for_model(cls, model: "g4.GPT2", max_len: Optional[int] = None) -> "KVCache":
        c = model.cfg
        return cls(c.n_layer, c.n_head, c.n_embd // c.n_head, max_len or c.n_ctx)

    def update(
        self,
        layer: int,  # which layer's slot, 0 .. n_layer-1
        k_new: np.ndarray,  # (H, T_new, D)  keys for the new tokens
        v_new: np.ndarray,  # (H, T_new, D)  values for the new tokens
    ) -> Tuple[np.ndarray, np.ndarray]:  # k_all, v_all: each (H, length + T_new, D)
        """Write k_new, v_new (H, T_new, D) into this layer at positions
        [length, length + T_new), and return (k_all, v_all), the filled part
        [0, length + T_new) of this layer.

        Don't change self.length here: every layer writes the same
        positions, so forward_cached calls advance() once, after the last
        layer. Raise ValueError if the new tokens don't fit in max_len."""
        T_new = k_new.shape[1]  # axis 1 is the token axis
        start = self.length  # first empty slot
        end = start + T_new  # one past the last slot we'll fill

        if end > self.max_len:
            raise ValueError(f"cache full: {start} + {T_new} > max_len {self.max_len}")

        # self.k is (n_layer, H, max_len, D). Read the index as:
        #   [this layer, all heads, slots start..end, all of D]
        # The left side is (H, T_new, D), same shape as k_new, so numpy copies it in.
        # No concatenate: the array was made full-size once, in __init__.
        self.k[layer, :, start:end, :] = k_new
        self.v[layer, :, start:end, :] = v_new

        # Everything filled so far for this layer: slots 0..end -> (H, end, D).
        # The zeros after `end` are never used.
        return self.k[layer, :, :end, :], self.v[layer, :, :end, :]

    def advance(self, n: int) -> None:  # n = T_new, once per forward_cached
        self.length += n

    def reset(self) -> None:
        self.length = 0


def attention_cached(
    x: np.ndarray,  # (T_new, C)  layer-normed NEW tokens only
    w_qkv: np.ndarray,  # (C, 3C)
    b_qkv: np.ndarray,  # (3C,)
    w_out: np.ndarray,  # (C, C)
    b_out: np.ndarray,  # (C,)
    n_head: int,  # H (12)
    cache: KVCache,  # cache.length = how many earlier tokens are stored
    layer: int,  # which layer's slot in the cache
) -> np.ndarray:  # (T_new, C)
    """Sprint 4's attention, for x = the NEW tokens only, (T_new, C), which
    sit at absolute positions [start, start + T_new), start = cache.length.

    Same steps as Sprint 4, except:
    - k and v for the new tokens go through cache.update(layer, k, v),
      which hands back ALL keys and values so far, (H, start + T_new, D)
    - scores are (H, T_new, start + T_new): new queries x every key
    - the causal mask is offset: new token i (absolute position start + i)
      may see keys 0 .. start + i. With start = 0 this is Sprint 4's mask.
    Keep it float32 (math.sqrt, not np.sqrt: see Sprint 4's attention).
    """
    T_new = x.shape[0]
    C = w_qkv.shape[1] // 3
    D = C // n_head
    start = cache.length  # tokens already cached

    # Same as Sprint 4, on the new rows only:
    qkv = x @ w_qkv + b_qkv  # (T_new, 3C)
    q, k, v = qkv[:, :C], qkv[:, C : 2 * C], qkv[:, 2 * C :]  # each (T_new, C)
    q = q.reshape(T_new, n_head, D).transpose(1, 0, 2)  # (H, T_new, D)
    k = k.reshape(T_new, n_head, D).transpose(1, 0, 2)
    v = v.reshape(T_new, n_head, D).transpose(1, 0, 2)

    # Store the new k, v and get back ALL of them:
    k_all, v_all = cache.update(layer, k, v)  # each (H, start + T_new, D)
    T_all = start + T_new

    # (H, T_new, D) @ (H, D, T_all) -> (H, T_new, T_all): new queries x every key
    scores = q @ k_all.transpose(0, 2, 1) / math.sqrt(D)

    # Offset mask: new row i sits at absolute position start + i,
    # so it may see columns 0 .. start + i. Block everything after that.
    # start = 0 gives Sprint 4's mask; T_new = 1 blocks nothing.
    mask = np.triu(np.ones((T_new, T_all), dtype=bool), k=start + 1)
    scores = np.where(mask, -np.inf, scores)

    out = g4.softmax(scores, axis=-1) @ v_all  # (H, T_new, T_all) @ (H, T_all, D) -> (H, T_new, D)
    out = out.transpose(1, 0, 2).reshape(T_new, C)  # (H, T_new, D) -> (T_new, H, D) -> (T_new, C)
    return out @ w_out + b_out  # (T_new, C)


def forward_cached(
    model: "g4.GPT2",  # Sprint 4 model: model.p (weights dict), model.cfg
    ids: Sequence[int],  # (T_new,)  only the token ids NOT yet in the cache
    cache: KVCache,
) -> np.ndarray:  # (T_new, V)  logits for the new positions
    """Sprint 4's GPT2.forward for the NEW ids only, using and filling the
    cache. Returns logits (T_new, V) for the new positions.

    - positions are [cache.length, cache.length + T_new): use those rows
      of wpe, not 0..T_new
    - each block: Sprint 4's block, but with attention_cached in place of
      attention (use g4.layer_norm and g4.mlp for the rest)
    - after the last block: cache.advance(T_new), then ln_f and the tied head

    Prefill (the whole prompt at once) and decode (one token at a time) are
    the same call with different T_new."""
    p, cfg = model.p, model.cfg  # Sprint 4's GPT2 stores its weights as self.p
    ids = np.asarray(ids)
    T_new = len(ids)
    start = cache.length

    # Positions continue where the cache stopped (not 0..T_new):
    x = p["wte.weight"][ids] + p["wpe.weight"][start : start + T_new]  # (T_new, C)

    # Sprint 4's block, with attention_cached in place of attention:
    for i in range(cfg.n_layer):
        h = f"h.{i}."
        a = g4.layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], cfg.eps)
        x = x + attention_cached(
            a,
            p[h + "attn.c_attn.weight"],
            p[h + "attn.c_attn.bias"],
            p[h + "attn.c_proj.weight"],
            p[h + "attn.c_proj.bias"],
            cfg.n_head,
            cache,
            i,  # this layer's slot in the cache
        )
        m = g4.layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], cfg.eps)
        x = x + g4.mlp(
            m,
            p[h + "mlp.c_fc.weight"],
            p[h + "mlp.c_fc.bias"],
            p[h + "mlp.c_proj.weight"],
            p[h + "mlp.c_proj.bias"],
        )

    cache.advance(T_new)  # once, after ALL layers wrote their slots
    x = g4.layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], cfg.eps)
    return x @ p["wte.weight"].T  # (T_new, V)

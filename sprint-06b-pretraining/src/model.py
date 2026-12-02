"""GPT-2 in PyTorch, trained from random weights.

The same model as your Sprint 4 NumPy GPT-2, one block at a time, with
two differences:

- **Batches.** Everything has a batch axis B in front: x is (B, T, C),
  not (T, C).
- **nn.Linear stores its weight as (out, in)**, and computes
  x @ W.T + b. Sprint 4's GPT-2 weights are (in, out) and compute
  x @ W + b. You don't have to think about it here: just call the layer,
  self.c_attn(x). It matters only in export.py.

Every module name matches GPT-2's checkpoint names (h.0.attn.c_attn, ...),
so export.py is mostly a transpose.

The __init__ methods (the layers, the weight init) are scaffold. You write
the four forward methods, in this order (tests/test_model.py):

    MLP.forward, CausalSelfAttention.forward, Block.forward, GPT.forward
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257  # GPT-2's tokenizer
    n_ctx: int = 1024  # longest sequence (wpe has one row per position)
    n_embd: int = 768  # C
    n_head: int = 12  # H; head size D = C // H = 64
    n_layer: int = 12


# GPT-2 small: 124M parameters. "tiny" is for tests and smoke runs.
CONFIGS = {
    "124M": GPTConfig(),
    "tiny": GPTConfig(vocab_size=50257, n_ctx=128, n_embd=64, n_head=4, n_layer=2),
}


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)  # C -> 4C
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)  # 4C -> C

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, C) -> (B, T, C)
        """c_fc, then GELU (the tanh version, like Sprint 4), then c_proj.
        F.gelu(h, approximate="tanh")."""

        h = self.c_fc(x)
        h = F.gelu(h, approximate="tanh")
        return self.c_proj(h)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # C -> q, k, v side by side
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)  # C -> C

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, C) -> (B, T, C)
        """Sprint 4's attention, with a batch axis:

        1. qkv = c_attn(x)                         (B, T, 3C)
        2. split into q, k, v                      3 x (B, T, C)    qkv.split(C, dim=2)
        3. heads: view (B, T, H, D), transpose to  (B, H, T, D)
        4. scores = q @ k^T / sqrt(D)              (B, H, T, T)     k.transpose(-2, -1)
        5. causal mask: positions after t get -inf, then softmax over the last axis
        6. y = weights @ v                         (B, H, T, D)
        7. back to (B, T, C): transpose(1, 2), then .contiguous().view(B, T, C)
        8. c_proj(y)

        Once the tests pass, steps 4-6 can become one call that runs much
        faster on the GPU: F.scaled_dot_product_attention(q, k, v, is_causal=True).
        The tests pass either way."""

        qkv = self.c_attn(x)
        B, T, C = x.shape
        D = C // self.n_head
        q, k, v = qkv.split(C, dim=2)

        q = q.view(B, T, self.n_head, D).transpose(1, 2)
        k = k.view(B, T, self.n_head, D).transpose(1, 2)
        v = v.view(B, T, self.n_head, D).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(D)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        scores = scores.masked_fill(mask, -torch.inf)
        weights = scores.softmax(-1)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, C) -> (B, T, C)
        """Pre-norm residual block, exactly Sprint 4's block():
        x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embeddings (V, C)
        self.wpe = nn.Embedding(cfg.n_ctx, cfg.n_embd)  # position embeddings (n_ctx, C)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # No lm_head: the output layer IS wte (tied weights, like GPT-2).
        self.apply(self._init_weights)
        # GPT-2's trick: the layers that write into the residual stream
        # start smaller, so the sum over 2 * n_layer of them stays ~unit size.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,  # (B, T) int64 token ids, T <= n_ctx
        targets: Optional[
            torch.Tensor
        ] = None,  # (B, T) the next token at each position
    ) -> Tuple[
        torch.Tensor, Optional[torch.Tensor]
    ]:  # logits (B, T, V), loss (scalar) or None
        """1. x = wte(idx) + wpe(positions 0..T-1)    (B, T, C)
              positions: torch.arange(T, device=idx.device)
        2. every block in self.h
        3. ln_f, then logits = x @ self.wte.weight.T   (B, T, V)   (tied: no lm_head)
        4. loss: None without targets; otherwise the mean cross-entropy
           over all B*T positions:
             F.cross_entropy(logits.view(-1, V).float(), targets.view(-1))
           (.float(): under bfloat16 autocast the logits are bf16, and the
           loss should be computed in float32.)"""

        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))

        for block in self.h:
            x = block(x)

        logits = self.ln_f(x) @ self.wte.weight.T
        if targets is None:
            return logits, None
        _, _, V = logits.shape
        loss = F.cross_entropy(logits.view(-1, V).float(), targets.view(-1))
        return logits, loss

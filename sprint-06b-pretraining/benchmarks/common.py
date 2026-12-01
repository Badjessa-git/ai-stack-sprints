"""Shared by the scripts: device, autocast, generation. (Scaffold.)"""

import contextlib
import os
import sys
from typing import ContextManager, List

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data", "fineweb-edu")
RUNS = os.path.join(ROOT, "runs")


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"  # the Mac's GPU
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def autocast(dev: str, dtype: str) -> ContextManager:
    """bfloat16 matmuls on the GPU, float32 weights and optimizer state."""
    if dtype == "bf16" and dev in ("mps", "cuda"):
        return torch.autocast(dev, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, ids: List[int], n: int, temperature: float = 0.8, top_k: int = 50,
             seed: int = 0) -> List[int]:
    """Plain sampling without a KV cache: fine for a few dozen tokens."""
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.tensor([ids], device=dev)
    for _ in range(n):
        logits = model(x[:, -model.cfg.n_ctx :])[0][0, -1].float().cpu()
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            v, _ = logits.topk(top_k)
            logits[logits < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(logits, -1), 1, generator=g))
        x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
    return x[0].tolist()

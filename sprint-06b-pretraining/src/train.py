"""One optimizer step, and the learning-rate schedule.

You write lr_at and train_step (tests/test_train.py). make_optimizer is
scaffold. benchmarks/pretrain.py calls all three in its loop.
"""

import contextlib
import math
from dataclasses import dataclass
from typing import ContextManager, List, Tuple

import torch

from .model import GPT


@dataclass
class TrainConfig:
    max_lr: float = 6e-4  # GPT-3 paper's value for a 125M model
    min_lr_frac: float = 0.1  # the schedule ends at max_lr * min_lr_frac
    warmup_steps: int = 250
    total_steps: int = 4768  # 2.5B tokens / 524,288 tokens per step
    weight_decay: float = 0.1
    grad_clip: float = 1.0


def lr_at(step: int, tc: TrainConfig) -> float:  # step counts from 0
    """Linear warmup, then cosine decay down to min_lr, then flat.

    min_lr = tc.max_lr * tc.min_lr_frac
    step < warmup_steps:   max_lr * (step + 1) / warmup_steps
    step >= total_steps:   min_lr
    otherwise:             progress = (step - warmup) / (total - warmup)   in [0, 1)
                           min_lr + 0.5 * (1 + cos(pi * progress)) * (max_lr - min_lr)
    """
    min_lr = tc.max_lr * tc.min_lr_frac
    if step < tc.warmup_steps:
        return tc.max_lr * (step + 1) / tc.warmup_steps
    elif step >= tc.total_steps:
        return min_lr
    else:
        progress = (step - tc.warmup_steps) / (tc.total_steps - tc.warmup_steps)
        return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.max_lr - min_lr)


def make_optimizer(model: GPT, tc: TrainConfig) -> torch.optim.AdamW:
    """AdamW with weight decay on the matrices only (2-D: Linear weights
    and the embeddings), not on biases or LayerNorm. Betas 0.95 as in GPT-3."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=tc.max_lr, betas=(0.9, 0.95), eps=1e-8)


def train_step(
    model: GPT,
    opt: torch.optim.Optimizer,
    micro_batches: List[
        Tuple[torch.Tensor, torch.Tensor]
    ],  # [(x, y), ...], each (B, T)
    lr: float,  # lr_at(step, tc)
    grad_clip: float,  # tc.grad_clip
    autocast: ContextManager = contextlib.nullcontext(),  # bfloat16 on the GPU
) -> Tuple[
    float, float
]:  # (loss averaged over the micro-batches, grad norm before clipping)
    """One optimizer step over several micro-batches (gradient accumulation).

    A real step is 524,288 tokens, far too many for the GPU at once, so it
    arrives as many small (x, y) batches. Gradients ADD UP across
    .backward() calls, so:

    1. set lr on every param group: for g in opt.param_groups: g["lr"] = lr
    2. opt.zero_grad(set_to_none=True)
    3. for each (x, y):
           with autocast: _, loss = model(x, y)
           (loss / len(micro_batches)).backward()     <- divide, so the sum is a mean
           keep loss.item() for the return value
    4. norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    5. opt.step()
    6. return (mean of the micro-batch losses, float(norm))"""
    for g in opt.param_groups:
        g["lr"] = lr

    losses = []
    opt.zero_grad()
    for x, y in micro_batches:
        with autocast:
            _, loss = model(x, y)
        (loss / len(micro_batches)).backward()
        losses.append(loss.item())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return sum(losses) / len(losses), float(norm)

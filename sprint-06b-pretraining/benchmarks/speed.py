#!/usr/bin/env python3
"""How fast does YOUR model train on this machine? (Scaffold.)

    python3 benchmarks/speed.py                 # 124M, batch 8 x 1024, bf16 and fp32

Runs a few optimizer steps on random tokens (no data needed) and prints
tokens/sec plus how long 1B / 2.5B tokens would take. Run it once your
tests pass, and again after any change to attention: the
F.scaled_dot_product_attention version should be clearly faster.
"""

import argparse
import time

import torch

from common import autocast, device, sync
from src.model import CONFIGS, GPT
from src.train import TrainConfig, make_optimizer, train_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="124M", choices=sorted(CONFIGS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()

    dev = device()
    cfg = CONFIGS[args.model]
    torch.manual_seed(0)
    model = GPT(cfg).to(dev)
    opt = make_optimizer(model, TrainConfig())
    T = min(args.ctx, cfg.n_ctx)
    x = torch.randint(0, cfg.vocab_size, (args.batch, T), device=dev)
    print(f"{args.model}: {model.n_params() / 1e6:.1f}M params on {dev}, batch {args.batch} x {T}")
    for dtype in ("bf16", "fp32"):
        ctx = autocast(dev, dtype)
        for i in range(args.steps + 2):
            if i == 2:  # the first steps warm up the GPU
                sync(dev)
                t = time.time()
            train_step(model, opt, [(x, x)], 1e-4, 1.0, ctx)
        sync(dev)
        s = (time.time() - t) / args.steps
        tps = args.batch * T / s
        print(f"  {dtype}: {s:.2f} s/step  {tps:,.0f} tokens/s   "
              f"1B tokens: {1e9 / tps / 86400:.1f} days   2.5B: {2.5e9 / tps / 86400:.1f} days")


if __name__ == "__main__":
    main()

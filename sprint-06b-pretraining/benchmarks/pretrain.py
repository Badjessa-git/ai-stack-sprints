#!/usr/bin/env python3
"""The long run. (Scaffold: it calls your model, lr_at, train_step, export.)

    python3 benchmarks/pretrain.py --run fineweb-124m            # start, or resume
    python3 benchmarks/pretrain.py --run smoke --model tiny --tokens 2e6 --batch-tokens 16384

Stop it any time with Ctrl-C (it saves first). Run the same command to
resume from runs/<run>/ckpt.pt: same step, same optimizer state, same
upcoming batches. It also saves every --ckpt-minutes, so a crash or a
reboot loses at most that much.

Every --eval-every steps it measures the loss on held-out FineWeb-Edu text
and prints a short sample. At the end it exports runs/<run>/export/, a
folder your Sprint 4 code loads like OpenAI's GPT-2.

runs/<run>/train.log has one line per step:
    step 120/4768 | loss 4.8121 | lr 2.88e-04 | grad 0.62 | 4,350 tok/s | 1.1% | eta 6d 12h
"""

import argparse
import json
import math
import os
import signal
import time

import numpy as np
import torch

from common import DATA, RUNS, autocast, device, generate
from src.data import TokenShards
from src.export import export_dir
from src.model import CONFIGS, GPT
from src.train import TrainConfig, lr_at, make_optimizer, train_step

PROMPTS = ["The capital of France is", "Photosynthesis is the process", "Once upon a time"]


def eta(seconds: float) -> str:
    d, rem = divmod(int(seconds), 86400)
    return f"{d}d {rem // 3600}h" if d else f"{rem // 3600}h {rem % 3600 // 60}m"


@torch.no_grad()
def val_loss(model, val, B, T, dev, ctx, n=20) -> float:
    model.eval()
    rng = np.random.default_rng(0)  # the same 20 windows every time
    losses = []
    for _ in range(n):
        x, y = val.batch(B, T, rng, dev)
        with ctx:
            losses.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(losses))


def save(path, model, opt, step, args):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "args": vars(args)}, path + ".tmp")
    os.replace(path + ".tmp", path)  # never a half-written checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="124M", choices=sorted(CONFIGS))
    ap.add_argument("--tokens", type=float, default=2.5e9, help="total training tokens")
    ap.add_argument("--batch-tokens", type=int, default=2**19, help="tokens per optimizer step (524,288)")
    ap.add_argument("--micro", type=int, default=8, help="sequences per forward pass")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    args = ap.parse_args()

    dev = device()
    cfg = CONFIGS[args.model]
    T = min(args.ctx, cfg.n_ctx)
    n_micro = max(1, args.batch_tokens // (args.micro * T))
    step_tokens = n_micro * args.micro * T
    total_steps = math.ceil(args.tokens / step_tokens)
    tc = TrainConfig(max_lr=args.lr, warmup_steps=max(1, int(total_steps * args.warmup_frac)),
                     total_steps=total_steps)

    run_dir = os.path.join(RUNS, args.run)
    os.makedirs(run_dir, exist_ok=True)
    ckpt = os.path.join(run_dir, "ckpt.pt")
    log = open(os.path.join(run_dir, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    train, val = TokenShards(DATA, "train"), TokenShards(DATA, "val")
    torch.manual_seed(0)
    model = GPT(cfg).to(dev)
    opt = make_optimizer(model, tc)
    step = 0
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=dev)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        say(f"resumed {args.run} at step {step}")
    else:
        json.dump({**vars(args), "total_steps": total_steps, "n_micro": n_micro,
                   "warmup_steps": tc.warmup_steps, "train_tokens_available": train.n_tokens,
                   "started": time.strftime("%Y-%m-%dT%H:%M:%S")},
                  open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    say(f"{args.model} ({model.n_params() / 1e6:.1f}M params) on {dev}: {total_steps} steps x "
        f"{step_tokens:,} tokens ({n_micro} x {args.micro} x {T}), {train.n_tokens / 1e9:.2f}B tokens on disk")
    if args.tokens > train.n_tokens:
        say(f"note: {args.tokens / 1e9:.2f}B tokens requested, {train.n_tokens / 1e9:.2f}B on disk: "
            "some text will be seen more than once")

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    ctx = autocast(dev, args.dtype)
    model.train()
    last_save, t_run, steps_run = time.time(), time.time(), 0
    while step < total_steps and not stop["now"]:
        t = time.time()
        batches = train.micro_batches(step, n_micro, args.micro, T, dev)
        loss, norm = train_step(model, opt, batches, lr_at(step, tc), tc.grad_clip, ctx)
        step += 1
        steps_run += 1
        tps = step_tokens / (time.time() - t)
        left = (time.time() - t_run) / steps_run * (total_steps - step)
        say(f"step {step}/{total_steps} | loss {loss:.4f} | lr {lr_at(step - 1, tc):.2e} | "
            f"grad {norm:.2f} | {tps:,.0f} tok/s | {100 * step / total_steps:.1f}% | eta {eta(left)}")
        if not math.isfinite(loss):
            say("loss is not finite: stopping without saving (resume from the last checkpoint)")
            return
        if step % args.eval_every == 0 or step == total_steps:
            say(f"eval step {step} | val_loss {val_loss(model, val, args.micro, T, dev, ctx):.4f}")
            import tiktoken

            enc = tiktoken.get_encoding("gpt2")
            for p in PROMPTS[:2]:
                out = generate(model, enc.encode(p), 24, seed=step)
                say("  > " + enc.decode(out).replace("\n", " "))
        if time.time() - last_save > args.ckpt_minutes * 60:
            save(ckpt, model, opt, step, args)
            last_save = time.time()
            say(f"saved step {step}")

    save(ckpt, model, opt, step, args)
    say(f"saved step {step}")
    if step >= total_steps:
        path = export_dir(model.cpu().float(), os.path.join(run_dir, "export"))
        say(f"done: exported to {path}")


if __name__ == "__main__":
    main()

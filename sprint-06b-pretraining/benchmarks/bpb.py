#!/usr/bin/env python3
"""Your model vs OpenAI's GPT-2, scored by YOUR Sprint 4 NumPy code. (Scaffold.)

    python3 benchmarks/bpb.py --run fineweb-124m     # after export (or export_now.py)

Bits per byte on the held-out end of Sprint 3's WikiText-103 file: the
exact method of Sprint 4's benchmarks/bits_per_byte.py, so the numbers sit
in one table with GPT-2 small (~1.12) and your Sprint 3 runs (1.253).
Both models are loaded with Sprint 4's GPT2.from_dir: PyTorch isn't used.
Neither model trained on WikiText, so it's a fair fight.
"""

import argparse
import os
import time

import numpy as np

from common import ROOT, RUNS
from src.deps import gpt2_dir, sprint

CORPUS = os.path.join(os.path.dirname(ROOT), "sprint-03-transformer", "data", "wiki103-100m.txt")


def bpb(model, tok, ids):
    nll, nbytes = 0.0, 0
    n = min(1024, model.cfg.n_ctx)  # windows of 1,024 tokens (fewer for a tiny smoke model)
    for start in range(0, len(ids) - 1, n):
        w = ids[start : start + n]
        if len(w) < 2:
            break
        lg = model.forward(w).astype(np.float64)
        lg -= lg.max(axis=1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
        nll += -lp[np.arange(len(w) - 1), w[1:]].sum()
        nbytes += len(tok.decode(w[1:]).encode())
    return nll / np.log(2) / nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokens", type=int, default=32768)
    args = ap.parse_args()
    s4 = sprint("sprint-04-gpt2")
    tok = s4.gpt2_tokenizer.GPT2Tokenizer.from_files(
        os.path.join(gpt2_dir(), "vocab.json"), os.path.join(gpt2_dir(), "merges.txt"))
    text = open(CORPUS).read()
    ids = tok.encode(text[int(len(text) * 0.99):][: args.tokens * 6])[: args.tokens]
    for name, path in [("OpenAI GPT-2 small", gpt2_dir()),
                       (f"yours ({args.run})", os.path.join(RUNS, args.run, "export"))]:
        t = time.time()
        score = bpb(s4.gpt2.GPT2.from_dir(path), tok, ids)
        print(f"{name:28s} {score:.3f} bits/byte   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()

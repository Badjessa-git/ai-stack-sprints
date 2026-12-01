#!/usr/bin/env python3
"""Export the latest checkpoint of a run, even mid-training. (Scaffold.)

    python3 benchmarks/export_now.py --run fineweb-124m

Writes runs/<run>/export/ from runs/<run>/ckpt.pt, so you can try the
model in the playground or score it with bpb.py while it keeps training.
"""

import argparse
import os

import torch

from common import RUNS
from src.export import export_dir
from src.model import CONFIGS, GPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    state = torch.load(os.path.join(RUNS, args.run, "ckpt.pt"), map_location="cpu")
    model = GPT(CONFIGS[state["args"]["model"]])
    model.load_state_dict(state["model"])
    path = export_dir(model, os.path.join(RUNS, args.run, "export"))
    print(f"step {state['step']} exported to {path}")


if __name__ == "__main__":
    main()

"""Token shards on disk -> (x, y) batches. (Scaffold: nothing to write.)

data/prepare.py writes FineWeb-Edu as flat files of uint16 token ids:

    data/fineweb-edu/train_000.bin  train_001.bin ...  val.bin

Each document starts with <|endoftext|> (50256), so the model learns
where one text ends and the next begins.

A batch is B random windows of T + 1 tokens: x is the first T, y the
same window shifted by one (the next token at each position). Windows are
drawn with a generator seeded by the step number, so a resumed run sees
exactly the batches it would have seen.
"""

import glob
import os
from typing import List, Tuple

import numpy as np
import torch


class TokenShards:
    def __init__(self, folder: str, split: str = "train") -> None:
        pattern = "train_*.bin" if split == "train" else "val.bin"
        paths = sorted(glob.glob(os.path.join(folder, pattern)))
        if not paths:
            raise FileNotFoundError(f"no {pattern} in {folder}: run `make data` first")
        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.n_tokens = int(self.sizes.sum())

    def batch(
        self, B: int, T: int, rng: np.random.Generator, device: str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor]:  # x, y: (B, T) int64
        # pick shards in proportion to their size, then a window inside each
        which = rng.choice(len(self.shards), size=B, p=self.sizes / self.n_tokens)
        rows = []
        for s in which:
            start = int(rng.integers(0, self.sizes[s] - T - 1))
            rows.append(np.asarray(self.shards[s][start : start + T + 1], dtype=np.int64))
        buf = torch.from_numpy(np.stack(rows))
        return buf[:, :-1].to(device), buf[:, 1:].to(device)

    def micro_batches(
        self, step: int, n: int, B: int, T: int, device: str, seed: int = 1337
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        rng = np.random.default_rng([seed, step])  # same step -> same batches
        return [self.batch(B, T, rng, device) for _ in range(n)]

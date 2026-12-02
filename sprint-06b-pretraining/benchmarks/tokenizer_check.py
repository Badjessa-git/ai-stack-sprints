#!/usr/bin/env python3
"""Does tiktoken tokenize exactly like YOUR Sprint 4 GPT-2 tokenizer? (Scaffold.)

    python3 benchmarks/tokenizer_check.py              # first 300 val documents
    python3 benchmarks/tokenizer_check.py --docs 2000  # all of val.bin

make data used tiktoken (Rust, fast) to turn FineWeb-Edu into token ids.
This takes the held-out documents from val.bin, decodes them back to
text, and encodes each one with both tokenizers. If every id matches, the
training data is exactly what your Sprint 4 tokenizer would have made,
just ~100x faster.
"""

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.deps import gpt2_dir, sprint  # noqa: E402

EOT = 50256  # prepare.py puts this before every document


def documents(val_path: str, n: int):
    """The first n documents of val.bin, as lists of tiktoken ids."""
    ids = np.fromfile(val_path, dtype=np.uint16)
    starts = np.flatnonzero(ids == EOT)
    docs = []
    for a, b in zip(starts, list(starts[1:]) + [len(ids)]):
        docs.append(ids[a + 1 : b].tolist())
        if len(docs) == n:
            break
    return docs


def first_difference(a, b) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=int, default=300)
    args = p.parse_args()

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    d = gpt2_dir()
    mine = sprint("sprint-04-gpt2").gpt2_tokenizer.GPT2Tokenizer.from_files(
        os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt")
    )

    docs = documents(os.path.join(ROOT, "data", "fineweb-edu", "val.bin"), args.docs)
    texts = [enc.decode(doc) for doc in docs]

    t = time.time()
    theirs = [enc.encode_ordinary(s) for s in texts]
    t_tiktoken = time.time() - t

    t = time.time()
    ours = [mine.encode(s) for s in texts]
    t_mine = time.time() - t

    n_tokens = sum(len(x) for x in theirs)
    bad = [i for i, (a, b) in enumerate(zip(theirs, ours)) if a != b]
    print(f"{len(docs)} documents, {n_tokens:,} tokens, {sum(len(s) for s in texts):,} characters")
    print(f"tiktoken:          {t_tiktoken:6.2f}s  ({n_tokens / t_tiktoken:,.0f} tok/s)")
    print(f"your Sprint 4:     {t_mine:6.2f}s  ({n_tokens / t_mine:,.0f} tok/s)  "
          f"{t_mine / t_tiktoken:,.0f}x slower")
    print(f"documents that differ: {len(bad)}")

    for i in bad[:3]:
        a, b = theirs[i], ours[i]
        j = first_difference(a, b)
        print(f"\n  doc {i}, first difference at token {j}:")
        print(f"    tiktoken: {a[j:j + 6]}  {[enc.decode([x]) for x in a[j:j + 6]]}")
        print(f"    yours:    {b[j:j + 6]}  {[enc.decode([x]) for x in b[j:j + 6]]}")

    if not bad:
        print("identical: every token id matches")


if __name__ == "__main__":
    main()

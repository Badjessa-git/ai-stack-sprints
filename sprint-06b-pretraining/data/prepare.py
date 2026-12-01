#!/usr/bin/env python3
"""Download FineWeb-Edu and turn it into token files. (Scaffold.)

    python3 data/prepare.py --shards 4      # ~2.9B tokens, ~8.6 GB download

FineWeb-Edu's 10B-token sample is 14 Parquet files of ~2.15 GB, about
0.73B GPT-2 tokens each. Each file is downloaded, tokenized with all CPU
cores, written as data/fineweb-edu/train_NNN.bin (uint16 token ids), and
then deleted (pass --keep-raw to keep it). The first 2,000 documents of
the first file become val.bin instead, so validation text is never trained on.

Tokenizing uses tiktoken, OpenAI's fast (Rust) GPT-2 tokenizer: the same
vocabulary and merges as your Sprint 4 GPT2Tokenizer, the same ids,
about 100x faster. Pure Python would take most of a day for 2.9B tokens.

Re-running skips shards whose .bin already exists.
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fineweb-edu")
REPO_ID = "HuggingFaceFW/fineweb-edu"
VAL_DOCS = 2000

_enc = None


def _tokenize(texts):
    global _enc
    if _enc is None:
        import tiktoken

        _enc = tiktoken.get_encoding("gpt2")
    eot = _enc.eot_token  # 50256: <|endoftext|> starts every document
    out = []
    for ids in _enc.encode_ordinary_batch(texts):
        out.append(eot)
        out.extend(ids)
    return np.array(out, dtype=np.uint16)


def write_tokens(texts, path, pool):
    chunks = [texts[i : i + 256] for i in range(0, len(texts), 256)]
    n = 0
    with open(path + ".tmp", "wb") as f:
        for arr in pool.imap(_tokenize, chunks):
            arr.tofile(f)
            n += len(arr)
    os.replace(path + ".tmp", path)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4, help="how many of the 14 files (each ~0.73B tokens)")
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    os.makedirs(OUT, exist_ok=True)
    total = 0
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for i in range(args.shards):
            path = os.path.join(OUT, f"train_{i:03d}.bin")
            if os.path.exists(path):
                n = os.path.getsize(path) // 2
                print(f"shard {i}: already done ({n / 1e6:,.0f}M tokens)")
                total += n
                continue
            t = time.time()
            name = f"sample/10BT/{i:03d}_00000.parquet"
            print(f"shard {i}: downloading {name} ...", flush=True)
            raw = hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=os.path.join(OUT, "raw"))
            texts = pq.read_table(raw, columns=["text"]).column("text").to_pylist()
            if i == 0:
                n_val = write_tokens(texts[:VAL_DOCS], os.path.join(OUT, "val.bin"), pool)
                print(f"  val.bin: {n_val / 1e6:.1f}M tokens from {VAL_DOCS} documents")
                texts = texts[VAL_DOCS:]
            print(f"  tokenizing {len(texts):,} documents ...", flush=True)
            n = write_tokens(texts, path, pool)
            total += n
            print(f"  train_{i:03d}.bin: {n / 1e6:,.0f}M tokens in {time.time() - t:.0f}s", flush=True)
            del texts
            if not args.keep_raw:
                os.remove(raw)
    print(f"\n{total / 1e9:.2f}B training tokens in {OUT}")


if __name__ == "__main__":
    main()

"""Type a line, see which play the fine-tuned classifier thinks it's from.

Loads a classifier saved by `finetune.py --save` (the weights JSON plus the
.meta.json written next to it) and prints a probability per play, so you
see how sure it is, not just its top guess.

Usage (from sprint-04-finetuning/):
    python3 benchmarks/finetune.py --steps 2500 --batch-size 8 --balanced \\
        --lr 0.001 --eval-every 250 --save runs/classifier-d256.json \\
        --load ../sprint-03-transformer/runs/legacy/weights-numpy-d256-n2-bpe.json \\
        --merges ../sprint-03-transformer/runs/legacy/bpe-merges.json
    python3 benchmarks/classify.py runs/classifier-d256.json
    python3 benchmarks/classify.py runs/classifier-d256.json --text "Out, damned spot!"
    python3 benchmarks/classify.py runs/classifier-d256.json --samples 10

--samples N runs N random quotes from the TEST split and shows the true
play next to the guess. Each run of finetune.py was tuned on val, so test
is the honest check, but look at it sparingly.
"""

import argparse
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finetune as ft  # noqa: E402  (also puts Sprint 3 on the path)


def build(path):
    meta = json.load(open(os.path.splitext(path)[0] + ".meta.json"))
    if "run" in meta:  # saved by finetune_v3.py: a V3 base model
        import finetune_v3

        clf, encode, _ = finetune_v3.build(meta["run"], len(meta["labels"]))
        tok = type("Tok", (), {"encode": staticmethod(encode)})
        return _fill(clf, path, meta), tok, sorted(meta["labels"], key=meta["labels"].get), meta
    tok, vocab_size = ft._load_bpe_tokenizer(meta["merges"])
    model = ft.Transformer(
        vocab_size, d_model=meta["d_model"], n_head=meta["n_head"],
        n_layer=meta["n_layer"], block_size=meta["block_size"],
    )
    clf = ft._load_classifier_module().Classifier(model, len(meta["labels"]))
    names = sorted(meta["labels"], key=meta["labels"].get)
    return _fill(clf, path, meta), tok, names, meta


def _fill(clf, path, meta):
    """Load the fine-tuned weights and the scaler into a built classifier."""
    saved = json.load(open(path))
    params = clf.parameters()  # same order _save_weights wrote: head, then transformer
    assert len(saved) == len(params), f"{path} has {len(saved)} tensors, classifier has {len(params)}"
    for p, w in zip(params, saved):
        p.data = np.asarray(w, dtype=p.data.dtype)
    dt = params[0].data.dtype
    clf.feat_mean = np.asarray(meta["feat_mean"], dtype=dt)
    clf.feat_std = np.asarray(meta["feat_std"], dtype=dt)
    return clf


def probabilities(clf, tok, text, block_size):
    idx = tok.encode(text)[:block_size]
    if not idx:
        return None
    z = clf.logits(idx, training=False).data
    p = np.exp(z - z.max())
    return p / p.sum()


def show(names, p, true=None):
    order = np.argsort(-p)
    bars = "  ".join(f"{names[i]} {p[i]:.0%}" for i in order)
    verdict = ""
    if true is not None:
        verdict = "  ✓" if names[order[0]] == true else f"  ✗ (was {true})"
    print(f"  → {names[order[0]]:<10} {bars}{verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("classifier", help="weights JSON saved by finetune.py --save")
    ap.add_argument("--text", default=None, help="one line to classify; omit to type lines")
    ap.add_argument("--samples", type=int, default=0, help="classify N random test quotes")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    clf, tok, names, meta = build(args.classifier)
    print(f"{args.classifier}  (val acc {meta['val_acc']:.3f}; plays: {', '.join(names)})", file=sys.stderr)
    bs = meta["block_size"]

    if args.samples:
        rows = ft._load_quotes("test")
        rng = random.Random(args.seed)
        right = 0
        for row in rng.sample(rows, args.samples):
            print(f"\n{row['text']}")
            p = probabilities(clf, tok, row["text"], bs)
            show(names, p, true=row["play"])
            right += names[int(np.argmax(p))] == row["play"]
        print(f"\n{right}/{args.samples} right")
        return
    if args.text is not None:
        show(names, probabilities(clf, tok, args.text, bs))
        return
    while True:
        try:
            text = input("\nline> ")
        except EOFError:
            print()
            break
        if not text.strip():
            break
        show(names, probabilities(clf, tok, text, bs))


if __name__ == "__main__":
    main()

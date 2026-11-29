"""Track 1 on a V3 base model: fine-tune a run from sprint-03-transformer/runs/v3/.

finetune.py loads the legacy base model (runs/legacy/weights-numpy-d256-n2-bpe.json,
trained before the V3 fixes). This script does the same fine-tuning on a model
trained with train_v3.py, which saves a run folder instead of loose files:

    runs/v3/<name>/config.json   architecture, tokenizer, dtype
    runs/v3/<name>/weights.npz   the weights
    runs/v3/<name>/merges.json   the tokenizer (regex BPE for bpe-regex runs)

Two differences from finetune.py, and nothing else:
1. Engine. V3 models are built on src/numpy_v2 (scaled init, batch axis,
   float32), not src/numpy. Tensors from the two engines can't be mixed, so
   before src/classifier.py loads, `src.numpy.*` is pointed at `src.numpy_v2.*`.
   classifier.py is unchanged: it only uses Tensor.mean, indexing, .log,
   softmax and Linear, which both engines have.
2. Tokenizer. bpe-regex runs use sprint-01-bpe-tokenizer/part3's
   RegexBPETokenizer; plain bpe runs use the Part 1 tokenizer as before.

The training loop, the batched step, the balanced sampling, the scaler and the
report are finetune.py's, so the logs line up with the legacy runs.

Usage (from sprint-04-finetuning/):
    python3 benchmarks/finetune_v3.py \\
        --run ../sprint-03-transformer/runs/v3/d256-n2-nodrop-rx4k-shakespeare \\
        --steps 2500 --batch-size 8 --balanced --lr 0.001 --eval-every 250 \\
        --save runs/classifier-v3-d256-shakespeare.json

Then benchmarks/classify.py works on the saved file as usual (it reads the
"run" field in the .meta.json and rebuilds the V3 model).
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import finetune as ft  # noqa: E402  (also puts Sprint 3 on the path)

import numpy as np  # noqa: E402


def use_v2_engine(dtype="float32"):
    """Make `from src.numpy.X import ...` return the numpy_v2 modules.

    Must run before src/classifier.py is loaded (ft._load_classifier_module
    executes it fresh each call, so calling this first is enough even after
    finetune.py has imported the legacy engine).
    """
    from src.numpy_v2 import engine, nn, transformer

    engine.set_dtype(getattr(np, dtype))
    import src.numpy_v2 as v2

    sys.modules["src.numpy"] = v2
    sys.modules["src.numpy.engine"] = engine
    sys.modules["src.numpy.nn"] = nn
    sys.modules["src.numpy.transformer"] = transformer
    return transformer.Transformer


def load_tokenizer(run_dir, cfg):
    """Returns encode(text) -> list of ids, for the run's tokenizer."""
    merges = os.path.join(run_dir, "merges.json")
    if cfg["tokenizer"] == "bpe-regex":
        sys.path.insert(0, os.path.join(os.path.dirname(ft.SPRINT3), "sprint-01-bpe-tokenizer", "part3"))
        from regex_tokenizer import RegexBPETokenizer

        return RegexBPETokenizer.load(merges).encode
    if cfg["tokenizer"] == "bpe":
        return ft._load_bpe_tokenizer(merges)[0].encode
    raise SystemExit(f"tokenizer {cfg['tokenizer']!r} not supported (char models have no merges)")


def build(run_dir, n_plays, head_scale=0.01, seed=1):
    """V3 Transformer with the run's weights, wrapped in your Classifier."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    Transformer = use_v2_engine(cfg.get("dtype", "float32"))
    sys.path.insert(0, os.path.join(ft.SPRINT3, "benchmarks"))
    from train_v3 import load_weights_into

    random.seed(seed)
    model = Transformer(
        cfg["vocab_size"], d_model=cfg["d_model"], n_head=cfg["n_head"],
        n_layer=cfg["n_layer"], block_size=cfg["block_size"], dropout=0.0,
    )
    load_weights_into(model, os.path.join(run_dir, "weights.npz"))
    clf = ft._load_classifier_module().Classifier(model, n_plays, head_scale=head_scale)
    return clf, load_tokenizer(run_dir, cfg), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a sprint-03-transformer/runs/v3/<name> folder")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--train-all", action="store_true", help="train the transformer too (default: head only)")
    ap.add_argument("--head-scale", type=float, default=0.01)
    ap.add_argument("--no-standardize", action="store_true")
    ap.add_argument("--save", default=None, help="path for the fine-tuned weights (JSON)")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run)
    labels = json.load(open(os.path.join(ft.ROOT, "data", "labels.json")))
    n_plays = len(labels)
    names = sorted(labels, key=labels.get)
    clf, encode, cfg = build(run_dir, n_plays, args.head_scale, args.seed)
    bs = cfg["block_size"]
    print(f"loaded {run_dir}\n  d{cfg['d_model']}-n{cfg['n_layer']}, {cfg['tokenizer']} vocab "
          f"{cfg['vocab_size']}, corpus {cfg['corpus']}, engine numpy_v2 ({cfg.get('dtype', 'float32')})")

    def encode_rows(rows):
        return [(encode(r["text"])[:bs], r["label"]) for r in rows]

    train_rows = encode_rows(ft._load_quotes("train"))
    val_rows = encode_rows(ft._load_quotes("val"))
    print(f"train {len(train_rows)} quotes, val {len(val_rows)} quotes, {n_plays} plays")

    if not args.no_standardize:
        t = time.time()
        clf.fit_scaler(train_rows)
        clf.feat_mean = clf.feat_mean.astype(np.float32)
        clf.feat_std = clf.feat_std.astype(np.float32)
        print(f"standardized pooled features with train-set stats (mean |mean| "
              f"{np.abs(clf.feat_mean).mean():.3f}, mean spread {clf.feat_std.mean():.3f}), "
              f"{time.time() - t:.0f}s")

    train_counts = np.bincount([l for _, l in train_rows], minlength=n_plays)
    prior = train_counts / train_counts.sum()
    prior_loss = float(-(prior * np.log(prior)).sum())
    val_labels = np.array([l for _, l in val_rows])
    baseline = float(np.mean(val_labels == np.argmax(train_counts)))
    stderr = (baseline * (1 - baseline) / len(val_rows)) ** 0.5
    print(f"to beat: val acc {baseline:.3f} (always '{names[np.argmax(train_counts)]}'), "
          f"real signal > {baseline + 2 * stderr:.3f} sustained; loss {prior_loss:.3f} (label frequencies only)")

    def evaluate(rows):
        losses, preds = [], []
        for idx, label in rows:
            z = clf.logits(idx, training=False).data.astype(np.float64)
            z = z - z.max()
            losses.append(float(np.log(np.exp(z).sum()) - z[label]))
            preds.append(int(np.argmax(z)))
        preds = np.array(preds)
        return float(np.mean(losses)), float(np.mean(preds == val_labels)), preds

    params = clf.parameters(not args.train_all)
    adam = [[np.zeros_like(p.data), np.zeros_like(p.data)] for p in params]
    by_play = [[r for r in train_rows if r[1] == c] for c in range(n_plays)]
    rng = random.Random(args.seed)
    print(f"batch size {args.batch_size}, "
          f"{'balanced sampling' if args.balanced else 'sampling at the data frequencies'}, "
          f"training {len(params)} tensors ({'head + transformer' if args.train_all else 'head only'})")

    def sample():
        if args.balanced:
            return rng.choice(by_play[rng.randrange(n_plays)])
        return rng.choice(train_rows)

    t0 = time.time()
    recent = []
    for step in range(1, args.steps + 1):
        batch = [sample() for _ in range(args.batch_size)]
        recent.append(ft.train_step_batch(clf, batch, params, adam, args.lr, step))
        if step % args.eval_every == 0 or step == args.steps:
            val_loss, acc, preds = evaluate(val_rows)
            print(f"step {step:5d}  train loss {np.mean(recent):.3f} (avg of {len(recent)})  "
                  f"val loss {val_loss:.3f}  val acc {acc:.3f}  ({time.time() - t0:.0f}s)")
            recent = []

    print(f"\nfinal: val acc {acc:.3f} vs baseline {baseline:.3f}, val loss {val_loss:.3f} vs {prior_loss:.3f}")
    confusion = np.zeros((n_plays, n_plays), dtype=int)
    for t, p in zip(val_labels, preds):
        confusion[t, p] += 1
    width = max(len(n) for n in names)
    corner = "true \\ pred"
    print(f"{corner:>{width + 2}}  " + "  ".join(f"{n[:9]:>9}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>{width + 2}}  " + "  ".join(f"{c:>9}" for c in confusion[i]))
    print(f"{'total':>{width + 2}}  " + "  ".join(f"{c:>9}" for c in confusion.sum(0)))
    recall = confusion.diagonal() / confusion.sum(1)
    print("recall per play: " + "  ".join(f"{n} {r:.2f}" for n, r in zip(names, recall))
          + f"   balanced accuracy {recall.mean():.3f} (chance 0.25)")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        ft._save_weights(clf, args.save)
        side = os.path.splitext(args.save)[0] + ".meta.json"
        with open(side, "w") as f:
            json.dump({
                "run": run_dir,
                "d_model": cfg["d_model"], "n_head": cfg["n_head"],
                "n_layer": cfg["n_layer"], "block_size": bs,
                "labels": labels,
                "feat_mean": clf.feat_mean.tolist(), "feat_std": clf.feat_std.tolist(),
                "val_acc": acc, "args": vars(args),
            }, f)
        print(f"saved weights to {args.save} and settings to {side}")
    print(f"\n{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()

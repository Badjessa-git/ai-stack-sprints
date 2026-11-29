"""Fine-tune the Sprint 3 transformer for play classification (Track 1).

Usage (from sprint-04-finetuning/):
    make finetune
    python3 benchmarks/finetune.py --steps 500 --lr 0.001
    python3 benchmarks/finetune.py --steps 2000 --lr 0.001 --save classifier-d256.json

What this does:
- Loads the pretrained d256/n2 BPE transformer (Sprint 3's best
  combined-corpus model) and wraps it in the Classifier from
  src/classifier.py (the classification head you build in the
  exercises).
- Trains it on (quote, label) pairs from data/play_quotes_train.jsonl:
  each step samples one random quote, computes the classification
  loss, and updates the WHOLE model (head + transformer) with Adam.
- Reports training loss and validation accuracy as it goes. Accuracy
  is the number that matters here, not loss — it is the fraction of
  held-out quotes the model attributes to the right play. Chance is
  0.25 (4 plays).

The training loop is the standard one from Sprint 3, with one change:
the loss is over play labels, not next tokens. The per-step logic
lives in train_step() below — that is one of your exercises. The rest
(loading, evaluation, saving) is scaffolded.

The pretrained weights live in sprint-03-transformer/ and are loaded
with --load. The default is the d256/n2 BPE model (Sprint 3's best).
The quotes are encoded with the same BPE tokenizer (from the merges
file), so the token ids match what the model was trained on.
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPRINT3 = os.path.join(os.path.dirname(ROOT), "sprint-03-transformer")
sys.path.insert(0, SPRINT3)

from src.numpy.transformer import Transformer  # noqa: E402


def _load_classifier_module():
    """Load src/classifier.py by file path (see tests/test_classifier.py
    for why: this folder's src/ and Sprint 3's src/ would collide as
    packages, so the classifier is loaded by path, not by import)."""
    path = os.path.join(ROOT, "src", "classifier.py")
    spec = importlib.util.spec_from_file_location("classifier", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_bpe_tokenizer(merges_path):
    """Rebuild the Sprint 1 BPE tokenizer from a saved merges file."""
    bpe_src = os.path.join(os.path.dirname(SPRINT3), "sprint-01-bpe-tokenizer", "src")
    sys.path.insert(0, bpe_src)
    from tokenizer import BPETokenizer

    saved = json.load(open(merges_path))
    tok = BPETokenizer()
    tok.merges = {(l, r): nid for l, r, nid in saved["merges"]}
    tok._BPETokenizer__byte_lookup_table = {
        nid: (l, r) for l, r, nid in saved["merges"]
    }
    return tok, saved["vocab_size"]


def _load_quotes(split):
    """Load one split of the play-quotes dataset."""
    path = os.path.join(ROOT, "data", f"play_quotes_{split}.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f]


def _save_weights(classifier, path):
    """Save the classifier's parameters as JSON (transformer + head).

    The format matches train.py's _save_weights: a flat list of
    tensors, in parameters() order. To resume or to evaluate later,
    load these back onto a Classifier built the same way.
    """
    data = [
        p.data.tolist() if hasattr(p.data, "tolist") else p.data
        for p in classifier.parameters()
    ]
    with open(path, "w") as f:
        json.dump(data, f)


def train_step(clf, idx, label, adam_state, lr, t):
    """One fine-tuning step: loss -> zero grads -> backward -> Adam update.

    clf: the Classifier. idx: token ids of one quote. label: the true
    play index. adam_state: list of [m, v] pairs, one per parameter
    (zeros to start, mutated in place). lr: learning rate. t: 1-based
    step count (for Adam's bias correction).

    Returns the loss value (a plain float) for logging.

    This is one of your exercises. The pattern is the same as
    benchmarks/train.py in Sprint 3, with two differences:
    - The loss comes from clf.loss(idx, label) (classification loss
      over plays), not model.loss(idx) (next-token loss).
    - The parameters come from clf.parameters() (transformer + head),
      not model.parameters(). If you use the model's parameters, the
      head never learns.
    """
    # TODO (exercise): implement the step.
    #   1. loss = clf.loss(idx, label)
    #   2. Zero the gradients (clf.zero_grad(), inherited from Module).
    #   3. loss.backward()
    #   4. Adam update over clf.parameters() with adam_state, lr, t
    #      (beta1=0.9, beta2=0.999, eps=1e-8 — same as train.py).
    #   5. Return float(loss.data).

    loss = clf.loss(idx, label)
    clf.zero_grad()
    loss.backward()

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for state, p in zip(adam_state, clf.parameters(True)):
        m, v = state
        g = p.grad
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g**2)
        state[0], state[1] = m, v
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        p.data -= lr * m_hat / (v_hat**0.5 + eps)

    return float(loss.data)


def train_step_batch(clf, batch, params, adam_state, lr, t):
    """train_step for several quotes at once (--batch-size > 1).

    Same as train_step, except the loss is the AVERAGE over the batch,
    so one update follows many quotes instead of one. A single quote's
    gradient is mostly noise about that quote. The average keeps what
    the quotes share, which is the signal about each play.

    batch: list of (idx, label). params: the list being trained
    (head only when frozen), with adam_state built from the same list.
    Each quote still gets its own forward pass: they have different
    lengths, and the engine runs one sequence at a time. Adding the
    losses before backward() adds their gradients, which is all a batch is.
    """
    loss = clf.loss(*batch[0])
    for idx, label in batch[1:]:
        loss = loss + clf.loss(idx, label)
    loss = loss / len(batch)
    clf.zero_grad()
    loss.backward()

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for state, p in zip(adam_state, params):
        g = p.grad
        state[0] = beta1 * state[0] + (1 - beta1) * g
        state[1] = beta2 * state[1] + (1 - beta2) * (g**2)
        m_hat = state[0] / (1 - beta1**t)
        v_hat = state[1] / (1 - beta2**t)
        p.data -= lr * m_hat / (v_hat**0.5 + eps)

    return float(loss.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--load",
        default=os.path.join(SPRINT3, "weights-numpy-d256-n2-bpe.json"),
        help="pretrained transformer weights (Sprint 3). The "
        "architecture flags must match the run that saved them.",
    )
    parser.add_argument(
        "--merges",
        default=os.path.join(SPRINT3, "bpe-merges.json"),
        help="BPE merges file (Sprint 3). Must match the tokenizer "
        "the pretrained model was trained with.",
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-head", type=int, default=2)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=100,
        help="evaluate validation accuracy every N steps",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="path to save the fine-tuned weights (JSON)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="quotes per update. 1 uses your train_step unchanged; more "
        "uses train_step_batch (the average loss over the batch). Raschka ch. 6 uses 8.",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="sample each play equally often during training (pick a play, "
        "then a quote from it), so the rarest play (midsummer) isn't ignored. "
        "Val is untouched.",
    )
    parser.add_argument(
        "--train-all",
        action="store_true",
        help="with --batch-size > 1: train the transformer too. Default "
        "trains only the head (frozen transformer), like your train_step.",
    )
    parser.add_argument(
        "--head-scale",
        type=float,
        default=0.01,
        help="multiplies the head's starting weights (bias starts at 0). "
        "1.0 is the old uniform(-1, 1) init.",
    )
    parser.add_argument(
        "--no-standardize",
        action="store_true",
        help="skip standardizing the pooled features before the head "
        "(the old behavior). Standardizing assumes a frozen transformer.",
    )
    args = parser.parse_args()

    classifier_mod = _load_classifier_module()
    Classifier = classifier_mod.Classifier

    # Load the quotes and encode them with the BPE tokenizer. Quotes
    # are truncated to block_size tokens (the model never sees more
    # than that at once). Encoding is done once, up front — the quotes
    # are short, so this is fast.
    tok, vocab_size = _load_bpe_tokenizer(args.merges)
    labels = json.load(open(os.path.join(ROOT, "data", "labels.json")))
    n_plays = len(labels)

    def encode_rows(rows):
        encoded = []
        for row in rows:
            idx = tok.encode(row["text"])[: args.block_size]
            encoded.append((idx, row["label"]))
        return encoded

    train_rows = encode_rows(_load_quotes("train"))
    val_rows = encode_rows(_load_quotes("val"))
    print(
        f"train {len(train_rows)} quotes, val {len(val_rows)} quotes, "
        f"{n_plays} plays, vocab {vocab_size}"
    )

    # Build the pretrained transformer and load its Sprint 3 weights,
    # then wrap it in the Classifier. The classifier's head starts
    # random; the transformer starts from the pretrained weights.
    random.seed(args.seed)
    model = Transformer(
        vocab_size,
        d_model=args.d_model,
        n_head=args.n_head,
        n_layer=args.n_layer,
        block_size=args.block_size,
    )
    weights = json.load(open(args.load))
    assert len(weights) == len(model.parameters()), (
        f"weights file has {len(weights)} tensors, model has "
        f"{len(model.parameters())} — architecture flags must match "
        "the run that saved them"
    )
    for p, w in zip(model.parameters(), weights):
        arr = np.array(w)
        assert np.shape(arr) == np.shape(p.data), (
            f"weight shape {np.shape(arr)} != model shape " f"{np.shape(p.data)}"
        )
        p.data = arr
    print(f"loaded pretrained weights from {args.load}")

    clf = Classifier(model, n_plays, head_scale=args.head_scale)
    if not args.no_standardize:
        t = time.time()
        clf.fit_scaler(train_rows)
        print(
            f"standardized pooled features with train-set stats "
            f"(mean |mean| {np.abs(clf.feat_mean).mean():.3f}, mean spread "
            f"{clf.feat_std.mean():.3f}), {time.time() - t:.0f}s"
        )
        if args.train_all:
            print("  note: --train-all moves the features, so these stats go stale as it trains")
    params = clf.parameters()
    adam_state = [[np.zeros_like(p.data), np.zeros_like(p.data)] for p in params]
    print(f"classifier parameters: {len(params)} tensors")

    # The lines to beat. The plays are imbalanced, so chance is not 0.25:
    # always answering the most common play scores `baseline`, and a model
    # that ignores the text and predicts the label frequencies has loss
    # `prior_loss` (the entropy of those frequencies). The standard error
    # says how far val accuracy wanders by luck alone.
    names = sorted(labels, key=labels.get)
    train_counts = np.bincount([l for _, l in train_rows], minlength=n_plays)
    prior = train_counts / train_counts.sum()
    prior_loss = float(-(prior * np.log(prior)).sum())
    val_labels = np.array([l for _, l in val_rows])
    baseline = float(np.mean(val_labels == np.argmax(train_counts)))
    stderr = (baseline * (1 - baseline) / len(val_rows)) ** 0.5
    print(
        f"to beat: val acc {baseline:.3f} (always '{names[np.argmax(train_counts)]}'), "
        f"real signal > {baseline + 2 * stderr:.3f} sustained; "
        f"loss {prior_loss:.3f} (label frequencies only)"
    )

    def evaluate(rows):
        """Val loss, accuracy and predictions in one pass (no gradients)."""
        losses, preds = [], []
        for idx, label in rows:
            z = clf.logits(idx, training=False).data
            z = z - z.max()
            losses.append(float(np.log(np.exp(z).sum()) - z[label]))
            preds.append(int(np.argmax(z)))
        preds = np.array(preds)
        return float(np.mean(losses)), float(np.mean(preds == val_labels)), preds

    # What trains. train_step (batch size 1) picks its own list with
    # clf.parameters(True) and uses the adam_state above. The batched
    # step gets its list here, with a matching adam_state.
    batch_params = clf.parameters(not args.train_all)
    batch_adam = [[np.zeros_like(p.data), np.zeros_like(p.data)] for p in batch_params]
    by_play = [[r for r in train_rows if r[1] == c] for c in range(n_plays)]
    print(
        f"batch size {args.batch_size}, "
        f"{'balanced sampling (each play 1/' + str(n_plays) + ')' if args.balanced else 'sampling at the data frequencies'}, "
        f"training {len(batch_params) if args.batch_size > 1 else len(clf.parameters(True))} tensors"
    )

    rng = random.Random(args.seed)

    def sample():
        if args.balanced:
            return rng.choice(by_play[rng.randrange(n_plays)])
        return rng.choice(train_rows)

    t0 = time.time()
    recent = []  # train losses since the last eval, averaged for the log
    for step in range(1, args.steps + 1):
        if args.batch_size == 1:
            idx, label = sample()
            recent.append(train_step(clf, idx, label, adam_state, args.lr, step))
        else:
            batch = [sample() for _ in range(args.batch_size)]
            recent.append(train_step_batch(clf, batch, batch_params, batch_adam, args.lr, step))
        if step % args.eval_every == 0 or step == args.steps:
            val_loss, acc, preds = evaluate(val_rows)
            print(
                f"step {step:5d}  train loss {np.mean(recent):.3f} (avg of {len(recent)})  "
                f"val loss {val_loss:.3f}  val acc {acc:.3f}  ({time.time() - t0:.0f}s)"
            )
            recent = []

    # Did it use the text? A model stuck on the baseline predicts one play
    # almost every time. Rows: true play. Columns: predicted play.
    print(f"\nfinal: val acc {acc:.3f} vs baseline {baseline:.3f}, "
          f"val loss {val_loss:.3f} vs {prior_loss:.3f}")
    confusion = np.zeros((n_plays, n_plays), dtype=int)
    for t, p in zip(val_labels, preds):
        confusion[t, p] += 1
    width = max(len(n) for n in names)
    corner = "true \\ pred"
    print(f"{corner:>{width + 2}}  " +"  ".join(f"{n[:9]:>9}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>{width + 2}}  " + "  ".join(f"{c:>9}" for c in confusion[i]))
    print(f"{'total':>{width + 2}}  " + "  ".join(f"{c:>9}" for c in confusion.sum(0)))
    # Balanced accuracy: the average of each play's recall (the diagonal
    # over the row). Every play counts equally, so ignoring midsummer
    # costs a quarter of the score. Its chance level is 0.25.
    recall = confusion.diagonal() / confusion.sum(1)
    print("recall per play: " + "  ".join(f"{n} {r:.2f}" for n, r in zip(names, recall))
          + f"   balanced accuracy {recall.mean():.3f} (chance 0.25)")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        _save_weights(clf, args.save)
        print(f"saved {len(params)} weights to {args.save}")
        # What benchmarks/classify.py needs to rebuild this exact
        # classifier: the scaler stats (without them the head sees
        # unscaled features and answers differently) and the
        # architecture and files it was trained from.
        side = os.path.splitext(args.save)[0] + ".meta.json"
        with open(side, "w") as f:
            json.dump({
                "pretrained": os.path.abspath(args.load),
                "merges": os.path.abspath(args.merges),
                "d_model": args.d_model, "n_head": args.n_head,
                "n_layer": args.n_layer, "block_size": args.block_size,
                "labels": labels,
                "feat_mean": clf.feat_mean.tolist(), "feat_std": clf.feat_std.tolist(),
                "val_acc": acc, "args": vars(args),
            }, f)
        print(f"saved scaler and settings to {side}")

    print(f"\n{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()

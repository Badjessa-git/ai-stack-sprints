"""A text classifier built on the pretrained Sprint 3 transformer.

This is the core of Sprint 4, Track 1. The idea is small, and it is
the whole point of fine-tuning:

    Pre-training (Sprint 3) taught the transformer to predict the next
    token. That is a hard, open-ended job, and the model is not good at
    it — it writes word-shaped chunks, not sentences. But in learning
    to predict, it built up useful internal features: it knows
    Shakespearean vocabulary, it can tell a philosophical passage from
    a violent one, it recognizes the rhythm of verse. Those features
    live in the weights.

    Fine-tuning reuses those features for a narrower job: read a quote
    and say which of four plays it comes from. That is a much easier
    decision than generating text — one label out of four, instead of
    one token out of 512, over and over. A model that cannot write can
    still be good at recognizing.

How it works:
- The transformer is loaded with its Sprint 3 weights (d256/n2 BPE).
  It is NOT re-initialized. That is the "pre-trained" part.
- A new classification head is added on top: one Linear layer,
  d_model -> n_plays. It maps one pooled hidden vector (the average
  over the quote's tokens, see below) to one logit per play. The head
  starts random — it is the only part that has never seen data.
- The quote is run through the transformer exactly as in Sprint 3
  (embeddings, blocks, final LayerNorm). The LM head is NOT used —
  instead, the hidden states of all positions (after ln_f) are
  averaged into one vector (mean pooling), and that vector goes
  through the classification head.
- The loss is cross-entropy over the play labels: softmax the logits,
  take the negative log probability of the true play. Same math as the
  next-token loss in Sprint 3, but over 4 classes instead of a 512-token
  vocabulary.
- Training updates the WHOLE model (head + transformer) with a small
  learning rate (Adam, lr 0.001). The model is small, so there is no
  need to freeze anything — freezing is for big models, where you want
  to keep the pretrained features intact and avoid catastrophic
  forgetting (see the README).

The exercises in this file (all marked TODO):
1. __init__: create the classification head.
2. logits: forward pass — transformer, mean over positions, head.
3. loss: cross-entropy over the play labels.
4. predict: argmax of the logits (inference, no gradients).
5. accuracy: fraction of examples predicted correctly.
6. parameters: the transformer's parameters plus the head's.
"""

import os
import sys

# The transformer lives in Sprint 3. Add its root to the path so that
# `src.numpy` resolves to sprint-03-transformer/src, not to this
# folder's src/ (which holds only this file). This import must happen
# before anything imports this folder's `src` as a package.
_SPRINT3_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "sprint-03-transformer",
)
if _SPRINT3_ROOT not in sys.path:
    sys.path.insert(0, _SPRINT3_ROOT)

from src.numpy.engine import Tensor  # noqa: E402
from src.numpy.nn import Linear, Module  # noqa: E402
from src.numpy.transformer import Transformer, softmax  # noqa: E402

import numpy as np  # noqa: E402
from typing import List, Sequence, Tuple  # noqa: E402


class Classifier(Module):
    """Play classifier on top of a pretrained Transformer.

    model: a Transformer instance whose weights are already loaded
        (from Sprint 3, e.g. weights-numpy-d256-n2-bpe.json). The
        classifier does not build or initialize the transformer — the
        caller does that, so the same pretrained weights can be reused.
    n_plays: number of classes (4 for this sprint).
    """

    def __init__(
        self,
        model: Transformer,  # the pretrained Sprint 3 model
        n_plays: int,  # number of classes (4)
        head_scale: float = 0.01,
    ) -> None:
        """head_scale: multiplies the head's starting weights; the bias
        starts at 0. Linear's own init is uniform(-1, 1), which makes the
        starting logits large (around ±9 at d_model 256): the head starts
        confidently wrong and spends its first steps unlearning random
        opinions. At 0.01 every play starts near 1/n_plays ("no
        opinion"), which is what PyTorch's default Linear init gives
        GPT-2's head in Raschka ch. 6. Pass 1.0 for the old init.
        """
        self.model = model
        self.n_plays = n_plays
        self.head = Linear(n_in=model.d_model, n_out=n_plays)
        self.head.weight.data = self.head.weight.data * head_scale
        self.head.bias.data = np.zeros_like(self.head.bias.data)
        # Feature standardization, set by fit_scaler(). Until then it is
        # the identity (mean 0, std 1), so the tests and an unfitted
        # classifier behave exactly as before.
        self.feat_mean = np.zeros((1, model.d_model))
        self.feat_std = np.ones((1, model.d_model))

    def features(
        self,
        idx: List[int],  # (T,) token ids of one quote
        training: bool = True,
    ) -> Tensor:  # (1, d_model) pooled hidden state
        """The pooled hidden state of one quote: a (1, d_model) Tensor,
        before standardization. Transformer -> ln_f -> mean over positions.
        """
        idx = np.asarray(idx, dtype=np.int64)
        T = idx.shape[-1]
        x = self.model.tok_emb(idx) + self.model.pos_emb(list(range(T)))
        for block in self.model.blocks:
            x = block(x, training=training)
        x = self.model.ln_f(x)
        return Tensor.mean(x, axis=0, keepdims=True)

    def fit_scaler(
        self,
        rows: Sequence[Tuple[List[int], int]],  # (token ids, label) training quotes
    ) -> None:  # sets self.feat_mean, self.feat_std: (1, d_model) arrays
        """Standardize the head's input: store the mean and spread of the
        pooled features over the TRAINING quotes (never val or test).

        rows: list of (idx, label). Call once, after loading the
        pretrained weights and before training.

        Why: every quote's pooled vector shares a large common part, and
        quotes differ from each other only by small amounts (a spread of
        ~0.1 per dimension on the Sprint 3 d256 model). The head has to
        read those small differences. The shared part, times random head
        weights, gives each play a fixed offset that is the same for
        every quote (with seed 1 midsummer's is low, so it was never
        predicted). Subtracting the mean removes the shared part;
        dividing by the spread puts the differences on a unit scale.
        sklearn's StandardScaler before a linear probe does the same.

        Only valid with a FROZEN transformer: if the transformer trains,
        its features move and these numbers go stale.
        """
        X = np.concatenate([self.features(idx, training=False).data for idx, _ in rows])
        self.feat_mean = X.mean(axis=0, keepdims=True)
        self.feat_std = X.std(axis=0, keepdims=True) + 1e-6

    def logits(
        self,
        idx: List[int],  # (T,) token ids
        training: bool = True,
    ) -> Tensor:  # (n_plays,)
        """Run the quote through the transformer and the head.

        idx: list of token ids (the BPE-encoded quote).
        Returns a Tensor of shape (n_plays,) — one logit per play.

        The forward pass is the transformer's, minus the head:
        token + positional embeddings, then each block, then the final
        LayerNorm. Then MEAN-POOL: average the (T, d_model) hidden
        states over the T positions into one (1, d_model) row, and feed
        that row through the head.

        Why the mean and not the last position: in a big model the last
        position has absorbed the whole quote through causal attention,
        so its vector alone is enough (GPT-2 in Raschka ch. 6). This
        model has 2 layers and 256 dims, and most quotes end in ".",
        "?" or ",", so the last position's vector mostly says "what
        comes after punctuation" and looks the same for every play.
        Measured on frozen Sprint 3 features (logistic regression, val):
        last token 0.340, mean of tokens 0.415, always-hamlet 0.321.
        The play signal is spread across the words; averaging keeps
        every word's vote.

        Between pooling and the head, the features are standardized
        with the training-set statistics from fit_scaler() (the identity
        if it was never called).

        training is passed through to the blocks (dropout on/off).
        """
        # Mean pooling (your exercise 2) now lives in features(), so
        # fit_scaler() can reuse it. It keeps the (1, d_model) shape: the
        # engine's matmul is 2-D only.
        x = self.features(idx, training=training)
        # feat_mean / feat_std are plain arrays, not Tensors: they are
        # constants, so the gradient passes straight through to the head
        # (and to the transformer, if it trains).
        x = (x - self.feat_mean) / self.feat_std
        logits = self.head(x)
        return logits[-1]

    def loss(
        self,
        idx: List[int],  # (T,) token ids
        label: int,  # 0 .. n_plays-1
    ) -> Tensor:  # scalar
        """Cross-entropy over the play labels. Returns a scalar Tensor.

        idx: list of token ids (the BPE-encoded quote).
        label: int, the true play index (0..n_plays-1).

        Softmax the logits so they sum to 1 (a probability per play),
        then take the negative log of the probability assigned to the
        true play. If the model gave the right play 90%, the loss is
        small (-log 0.9 = 0.11). If it gave it 1%, the loss is large
        (-log 0.01 = 4.6). Same math as the next-token loss — the only
        difference is what the classes are (plays, not tokens).
        """
        logits = self.logits(idx)
        probs = softmax(logits)
        return -probs[label].log()

    def predict(self, idx: List[int]) -> int:  # best play index
        """The model's single best guess: the play index with the
        highest logit. Returns a plain int. No gradients — this is
        inference, not training, so run it with training=False.
        """

        logits = self.logits(idx, training=False)
        return int(np.argmax(logits.data))

    def accuracy(
        self,
        examples: Sequence[Tuple[List[int], int]],  # (token ids, label) pairs
    ) -> float:  # 0.0 .. 1.0
        """Fraction of examples predicted correctly. Returns a float.

        examples: a list of (idx, label) pairs — idx is a list of
        token ids, label is the true play index. Runs predict() on
        each one and counts the matches. 0.25 is chance (4 plays);
        1.0 is perfect. This is the number that matters for the
        Sprint 4 comparison, not the loss.
        """
        if not examples:
            return 0.0

        correct = 0
        for example in examples:
            if self.predict(example[0]) == example[1]:
                correct += 1
        return correct / len(examples)

    def parameters(self, freeze_transformer: bool = False) -> List[Tensor]:  # head first, then transformer
        """All trainable parameters: the transformer's plus the head's.

        The training loop (benchmarks/finetune.py) calls this to get
        the full list for zero_grad, backward, and the Adam update.
        The head's parameters must be included, or the head never
        learns — the most common bug in this file.
        """
        return (
            self.head.parameters()
            if freeze_transformer
            else self.head.parameters() + self.model.parameters()
        )

# Sprint 04 side quest guide: fine-tuning, built from first principles

Sprint 3's transformer can't write a sentence. In this side quest we give it a job it can do: read a 1–3 line quote and say which of four Shakespeare plays it comes from. We add one small layer on top of the pretrained model, train it on 3,747 labelled quotes, and then compare it with OpenAI's GPT-2 doing the same job. The gap between the two tells us what pretraining on far more text buys.

Every number in this guide comes from running the code (NumPy from the repo's `.venv`, the Sprint 3 d256/n2 BPE model in `sprint-03-transformer/runs/legacy/`, an Apple M4 Pro, 2026-12-08). The code under "The fix" passes all 15 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-a-head-on-top-of-the-pretrained-model) · [Step 2](#step-2-the-loss) · [Step 3](#step-3-predict-accuracy-and-what-trains) · [Step 4](#step-4-training-on-real-quotes) · [Step 5](#step-5-track-2-gpt-2) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **pretrained model** | A model already trained on a big general job (here: predict the next token). Its weights are our starting point. | Sprint 3's d256/n2 model |
| **hidden state** | The vector the transformer holds for one token after its last layer. One row per token. | a quote of 44 tokens → (44, 256) |
| **features** | Numbers that describe an input in a way that's useful for a task. For us: the hidden states. | |
| **pooling** | Turning one vector per token into one vector per quote. **Mean pooling** averages them. | (44, 256) → (1, 256) |
| **classification head** | A new `Linear` layer that maps the pooled vector to one score per class. | `Linear(256, 4)` |
| **logits** | The raw scores the head gives, one per play. Any real numbers. | `[0.4, -0.7, -0.8, -0.6]` |
| **softmax** | Turns logits into probabilities that sum to 1. | `[2, 0, 0, 0]` → `[0.71, 0.10, 0.10, 0.10]` |
| **cross-entropy** | The loss: `-log(probability given to the true class)`. 0 is perfect. | p = 0.71 → 0.34 |
| **accuracy** | Fraction of quotes whose top-scoring play is the true play. | 180 / 467 = 0.385 |
| **majority baseline** | Always answer the most common class. The number to beat. | always "hamlet": 0.321 on val |
| **balanced accuracy** | The average of each play's accuracy, so every play counts the same. Chance is 0.25. | |
| **train / val / test** | Quotes we learn from / check against while tuning / check once at the end. | 3,747 / 467 / 471 |
| **fine-tuning** | Training a pretrained model a little more, on a small labelled set, for a new job. | |
| **frozen** | Not updated by training. A **frozen transformer** means only the head learns (also called a **linear probe**). | 1,028 trained numbers |
| **full fine-tuning** | Every weight trains: head and transformer. | 1,860,100 trained numbers |
| **standardize** | Subtract each feature's mean and divide by its spread, both measured on the training set. | |
| **Adam** | The optimizer from Sprint 3: a gradient step scaled per weight by running averages of the gradient. | lr 0.001 |
| **`(out, in)` weight layout** | The engine's `Linear` stores its weight as `(n_out, n_in)` and computes `x @ W.T + b`. | head weight (4, 256) |
| **keepdims** | Keep a reduced axis as size 1, so a mean over rows stays a row. | (3, 4) → (1, 4), not (4,) |

---

## The big picture

Sprint 3 trained a transformer to predict the next token. On the 467 validation quotes, its top guess for the next token is right **9.2%** of the time (20,877 tokens, 4.06 nats per token). To write a quote it has to make about 44 such choices in a row, each out of 512, each one steering the next. That's why the text comes out as word-shaped chunks.

Classification asks for **one** choice out of **four**, once per quote. To make it, the model only has to *recognise* a style, not produce one. And in learning to predict text, the model built internal features (which words go together, what kind of passage this is) that may help. Fine-tuning tests that: keep the features, replace the output layer.

```
quote "The very cause of Hamlet's lunacy."
   │  BPE (Sprint 1)                                          ids, (T,)
   ▼
tok_emb + pos_emb ──► block 1 ──► block 2 ──► ln_f            (T, 256)   ← pretrained, Sprint 3
   │                                            │
   │                                   lm_head (512, 256): NOT USED
   ▼
mean over the T rows                                          (1, 256)   ← Step 1
standardize with train-set mean and spread                    (1, 256)   ← Step 4
head: Linear(256 → 4)   weight (4, 256), bias (4,)            (4,) logits ← Step 1, new
   ▼
softmax → -log p[true play]                                   loss        ← Step 2
argmax                                                        prediction  ← Step 3
```

The stakes, in real numbers (val accuracy, 467 quotes):

| What predicts | Val accuracy |
|---|---|
| always "hamlet" | 0.321 |
| head on a **random-init** transformer of the same shape (frozen) | 0.283 |
| head on the **pretrained** Sprint 3 transformer (frozen) | **0.385** |
| head on token counts, no transformer at all | 0.467 |
| GPT-2 124M, fully fine-tuned (Track 2) | **0.649** |

Pretraining adds real signal (0.283 → 0.385). But a 2-layer model trained on 8M characters is weaker than plain word counts, and GPT-2 is far ahead. That ordering is the story of the sprint.

| Step | Functions | Tests |
|---|---|---|
| 1 | `Classifier.__init__`, `features`, `logits` | `TestHeadShape` |
| 2 | `Classifier.loss` | `TestLoss` |
| 3 | `predict`, `accuracy`, `parameters` | `TestPredict`, `TestAccuracy`, `TestParameters` |
| 4 | `fit_scaler`, `train_step` (in `benchmarks/finetune.py`) | none: real training runs |
| 5 | Track 2, `benchmarks/finetune_gpt2.py` | `TestGPT2Script` (reads the source) |

The tests use a tiny random transformer (vocab 4, d_model 8, 1 layer), so they run in a fraction of a second. The pretrained model only enters in Step 4.

---

## Step 1: a head on top of the pretrained model
### `Classifier.__init__` / `features` / `logits`

> **The big idea:** run the quote through the pretrained transformer, average its token vectors into one, and map that vector to four scores with one new `Linear` layer.

**Before you start:** [hidden state, pooling, classification head, `(out, in)` layout, keepdims](#glossary).

#### The problem

The transformer gives us one 256-number vector per token: a (T, 256) matrix. We need four numbers for the whole quote. Two things must happen: collapse T rows into one row, then map 256 numbers to 4.

The second part is a plain `Linear(256, 4)`: 1,024 weights plus 4 biases, the only part of the model that has never seen data. Sprint 3's `lm_head` (512 × 256) maps to next-token scores; we leave it alone.

For the first part, there are two natural choices. Attention is causal, so the **last** row is the only one that has seen every token. Or we can **average** all rows. On a 3-token example:

```
hidden (T=3, d=4)        last row             mean over rows (keepdims)
[[ 1.  2.  0. -1.]                            
 [ 3.  0.  0.  1.]       [[2. 1. 3. 0.]]      [[2. 1. 1. 0.]]     shape (1, 4)
 [ 2.  1.  3.  0.]]
```

#### The obvious attempt

Two attempts look reasonable and both go wrong, in different ways.

**Take the last row.** The tests can't tell: with `features` returning `ln_f(x)[-1:]`, all 11 classifier tests pass. The real model shows it. We trained the same head both ways on frozen, standardized features (Adam, lr 0.001, balanced batches of 8, 2,500 steps; Step 4 explains those choices):

```
pooling      val accuracy
last row     0.300     (below always-"hamlet", 0.321)
mean         0.385
```

With only 2 layers, the last position mostly holds "what comes after this token", and 76% of training quotes end in `.`, `,` or `?`. That looks the same for every play. The mean gives every word a vote.

**Average without `keepdims`.** `x.mean(axis=0)` gives shape `(256,)`, not `(1, 256)`. The forward pass works, but the engine's matmul is 2-D only, and its backward does `self.data.T @ out.grad`, which for 1-D arrays is a dot product of the wrong sizes. `test_loss_decreases` and `test_accuracy_on_separable_set` fail with:

```
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, ... (size 2 is different from 8)
```

#### The fix

```python
# inside class Classifier
def __init__(self, model, n_plays, head_scale=0.01):
    self.model = model
    self.n_plays = n_plays
    self.head = Linear(n_in=model.d_model, n_out=n_plays)
    self.head.weight.data = self.head.weight.data * head_scale
    self.head.bias.data = np.zeros_like(self.head.bias.data)
    # Set by fit_scaler() in Step 4. Until then: subtract 0, divide by 1.
    self.feat_mean = np.zeros((1, model.d_model))
    self.feat_std = np.ones((1, model.d_model))

def features(self, idx, training=True):
    idx = np.asarray(idx, dtype=np.int64)
    T = idx.shape[-1]
    x = self.model.tok_emb(idx) + self.model.pos_emb(list(range(T)))
    for block in self.model.blocks:
        x = block(x, training=training)
    x = self.model.ln_f(x)
    return x.mean(axis=0, keepdims=True)

def logits(self, idx, training=True):
    x = self.features(idx, training=training)
    x = (x - self.feat_mean) / self.feat_std
    return self.head(x)[-1]
```

1. **`features` is Sprint 3's forward pass minus `lm_head`.** Same embeddings, blocks and final LayerNorm, with the pretrained weights, never re-initialised. That's the "pretrained" part.
2. **`mean(axis=0, keepdims=True)`** averages the T rows into one `(1, 256)` row and keeps it 2-D for the matmul (without it: the `ValueError` above).
3. **`self.head(x)[-1]`** computes `(1, 256) @ (256, 4) + (4,)` = `(1, 4)`, then takes the one row: shape `(4,)`, still a `Tensor`, so gradients flow back through it. `TestHeadShape` checks both.
4. **`head_scale=0.01`.** The engine's `Linear` starts every weight in uniform(-1, 1). Once features are standardized (Step 4), each quote's largest logit averages 12.7, and the starting val loss is **8.67**: the head is sure of random answers (top probability 0.91 on average) and spends its first steps undoing them. Scaled by 0.01, the starting loss is **1.388**, close to `-log(0.25)` = 1.386, "no opinion yet".
5. **The `feat_mean` / `feat_std` line does nothing yet** (subtract zeros, divide by ones). Step 4 explains why we need it.

> **Remember:** the classifier is the pretrained transformer's forward pass, a mean over tokens that keeps a `(1, d)` row, and one small new `Linear`. Start that `Linear` near zero so it begins with no opinion.

#### Trace it

A quote of 44 tokens goes through the d256 model. Fill in the shapes.

| After | Shape |
|---|---|
| `tok_emb(idx) + pos_emb(...)` | (44, 256) |
| `ln_f(x)` | ? |
| `x.mean(axis=0, keepdims=True)` | ? |
| `x.mean(axis=0)` | ? |
| `self.head(x)` | ? |
| `self.head(x)[-1]` | ? |

<details><summary>Answers</summary>

(44, 256) · (1, 256) · (256,) · (1, 4) · (4,)
</details>

#### Questions

1. How many new numbers does the head add for 4 plays on the d256 model? How does that compare with the whole transformer?
   <details><summary>Answer</summary>4 × 256 weights + 4 biases = 1,028. The transformer (including the unused `lm_head`) has 1,859,072 more. The head is 0.06% of the model.</details>
2. Why isn't the last position good enough for this model when it works for GPT-2 (Step 5)?
   <details><summary>Answer</summary>The last position can only carry the whole quote if the layers have mixed the earlier words into it. With 2 layers and 256 dims, it mostly encodes its own token's neighbourhood (punctuation, usually). GPT-2 has 12 layers and 768 dims to do that mixing.</details>
3. The tests use a model with vocab 4 and d_model 8. With `head_scale=0.01`, what loss do you expect before any training, and why?
   <details><summary>Answer</summary>About `-log(1/4)` = 1.386: tiny logits make softmax nearly uniform. The real run gives 1.3867 on `[1, 2, 3]`.</details>

#### Further reading

- [Raschka, *LLMs from scratch*, chapter 6 code](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch06): chapter 6 "Finetuning for Classification": pretrained GPT-2 plus a new classification head, the same shape of job; the bonus experiments compare the last vs the first token. ~1 hour.
- [Yosinski et al., "How transferable are features in deep neural networks?" (arXiv 1411.1792)](https://arxiv.org/abs/1411.1792): the abstract explains why early-layer features are general and later ones specific to the original task. ~3 min.

---

## Step 2: the loss
### `Classifier.loss`

> **The big idea:** softmax the four logits and charge the model `-log` of the probability it gave the true play.

**Before you start:** [softmax, cross-entropy](#glossary), and Sprint 3's next-token loss.

#### The problem

Training needs one number that says how wrong the model was, and it must be a `Tensor` built from the logits, so `backward()` can trace it to every weight. Accuracy can't serve: a small change in a weight usually changes no prediction, so it has no useful gradient.

Cross-entropy is the same formula as Sprint 3's next-token loss, with 4 plays instead of 512 tokens:

```
logits          probs (softmax)               loss if the true play is 0
[2, 0, 0, 0]    [0.711 0.096 0.096 0.096]     -log 0.711 = 0.341
[0, 0, 0, 0]    [0.25  0.25  0.25  0.25 ]     -log 0.25  = 1.386   ← no opinion
[5, 0, 0, 0]    [0.980 0.007 0.007 0.007]     -log 0.980 = 0.020
[0, 0, 0, 3]    [0.043 0.043 0.043 0.870]     -log 0.043 = 3.139   ← confidently wrong
```

The data gives a second line to watch: predicting only the label frequencies (32% hamlet, 21% macbeth, 19% midsummer, 28% romeo) without reading the quote gives a loss of **1.364**. A val loss stuck there means the model learned the frequencies, not the text.

#### The obvious attempt

Compute it in plain NumPy on `.data`, where it's easy to read:

```python
# not-solution
def loss(self, idx, label):
    z = self.logits(idx).data                 # a plain array: the graph ends here
    p = np.exp(z - z.max()); p /= p.sum()
    return Tensor(-np.log(p[label]))          # a new Tensor with no parents
```

The number is right, but the new `Tensor` has no link to the head or the transformer. `backward()` gives every weight a zero gradient, Adam moves nothing, and:

```
test_loss_decreases: AssertionError: 0.6837004245964446 not less than 0.6837004245964446
```

Dropping the minus sign is the other classic: `test_loss_positive` fails with `-1.3867 not greater than or equal to 0.0`, and training then pushes the true play's probability *down*, so the separable set ends at accuracy 0.0.

#### The fix

```python
# inside class Classifier
def loss(self, idx, label):
    probs = softmax(self.logits(idx))
    return -probs[label].log()
```

1. **`softmax` is Sprint 3's**, built from `Tensor` ops (`exp`, `sum`, `/`), so the graph runs from the loss back to every weight. It subtracts the max first, so `exp` never overflows.
2. **`probs[label]`** picks one entry. The engine's indexing records which entry, so its backward puts the gradient only there.
3. **`-...log()`** makes the loss 0 when p = 1 and large when p is small. The minus sign makes it ≥ 0 and makes "lower is better" mean "more probability on the truth".
4. **`self.logits(idx)` uses `training=True`** by default, so dropout (if the model has any) is on while training. The legacy d256 model has dropout 0.0.

<details><summary>Going deeper: the gradient is "predicted minus true"</summary>

For softmax followed by cross-entropy, the gradient of the loss with respect to logit `j` is `p[j] - (1 if j == label else 0)`. For logits `[2, 0, 0, 0]` and label 0 that's `[-0.289, 0.096, 0.096, 0.096]`: push the true logit up, the others down, each in proportion to its error. The engine reaches the same numbers by chaining `exp`, `sum`, divide, index and `log`.
</details>

> **Remember:** the loss is `-log softmax(logits)[label]`, built from `Tensor` ops so `backward()` reaches every weight. 1.386 is "no opinion" with 4 classes; 1.364 is "learned only the label frequencies".

#### Trace it

| logits | true play | p[true] | loss |
|---|---|---|---|
| `[2, 0, 0, 0]` | 0 | 0.711 | 0.341 |
| `[2, 0, 0, 0]` | 1 | ? | ? |
| `[0, 0, 0, 0]` | 3 | ? | ? |

<details><summary>Answers</summary>

- label 1: p = 0.096, loss = 2.341.
- label 3: p = 0.25, loss = 1.386.
</details>

#### Questions

1. Why does adding the same number to all four logits not change the loss?
   <details><summary>Answer</summary>Softmax divides `exp(z_i + c)` by the sum of `exp(z_j + c)`; the `exp(c)` cancels. That's also why subtracting the max inside `softmax` is safe.</details>
2. A run's val loss settles at 1.36 and its val accuracy at 0.32. What did it learn?
   <details><summary>Answer</summary>The label frequencies only: 1.364 is the loss of predicting them for every quote, and 0.321 is always-"hamlet". It isn't reading the text.</details>

#### Further reading

- [CS231n: Linear classification, the Softmax classifier](https://cs231n.github.io/linear-classify/): a linear layer plus softmax and cross-entropy, worked through with real numbers. ~20 min.
- [Wikipedia: Cross-entropy](https://en.wikipedia.org/wiki/Cross-entropy): the definition, and the "Cross-entropy loss function and logistic regression" section. ~10 min.

---

## Step 3: predict, accuracy, and what trains
### `Classifier.predict` / `accuracy` / `parameters`

> **The big idea:** the prediction is the play with the highest logit, accuracy counts how often that's right, and `parameters()` decides which weights the optimizer is allowed to move.

**Before you start:** [accuracy, majority baseline, frozen, full fine-tuning](#glossary).

#### The problem

Loss is for training; accuracy is for judging. But accuracy needs care with these plays, because the classes are imbalanced:

| Split | Rows | hamlet | macbeth | midsummer | romeo |
|---|---|---|---|---|---|
| train | 3,747 | 1,200 | 786 | 706 | 1,055 |
| val | 467 | 150 | 98 | 88 | 131 |

So "beat 0.25" is the wrong bar. Always answering "hamlet" scores 150 / 467 = **0.321**. And with 467 quotes, accuracy wanders by about ±0.022 (one standard error) from luck alone, so a run needs to stay above about **0.364** to show real signal.

`parameters()` matters just as much. The optimizer updates exactly the list it's given. Leave the head out and the head never learns.

#### The obvious attempt

Return the transformer's parameters, since "the model" is the transformer:

```python
# not-solution
def parameters(self, freeze_transformer=False):
    return self.model.parameters()
```

`test_includes_head` fails with `28 != 30`: the toy model has 28 tensors, and the head's weight and bias are missing. Surprisingly, the training tests still pass: the head keeps its tiny starting weights, but the transformer's weights still train, so the loss still falls. On the real model, with a frozen transformer, this list would train nothing at all.

The other small trap: `correct / len(examples)` on an empty list raises `ZeroDivisionError` (`test_accuracy_empty`).

#### The fix

```python
# inside class Classifier
def predict(self, idx):
    logits = self.logits(idx, training=False)
    return int(np.argmax(logits.data))

def accuracy(self, examples):
    if not examples:
        return 0.0
    correct = 0
    for idx, label in examples:
        if self.predict(idx) == label:
            correct += 1
    return correct / len(examples)

def parameters(self, freeze_transformer=False):
    if freeze_transformer:
        return self.head.parameters()
    return self.head.parameters() + self.model.parameters()
```

1. **`training=False` in `predict`** turns dropout off, so the same quote always gets the same answer.
2. **`int(np.argmax(logits.data))`** works on the plain array (no gradient needed) and returns a Python `int`, which `test_predict_returns_label` checks. Softmax isn't needed: it never changes which logit is largest.
3. **The empty guard** returns 0.0 instead of crashing.
4. **`parameters()` puts the head first**, then the transformer. The order matters for saving: `finetune.py` writes weights in this order and `classify.py` reads them back the same way.
5. **`freeze_transformer=True`** returns only the head's 2 tensors (1,028 numbers) instead of 52 tensors (1,860,100 numbers). This one flag is the whole difference between a frozen run and full fine-tuning; Step 4 uses it.

> **Remember:** predict = argmax of the logits with dropout off; accuracy = matches / count, 0.0 when empty, judged against 0.321, not 0.25. Whatever `parameters()` returns is what trains: head only (frozen) or head + transformer (full).

#### Trace it

Four val quotes, true plays `[0, 3, 2, 0]`. Fill in the prediction and the running count.

| logits | predict | correct so far |
|---|---|---|
| `[0.9, 0.1, -0.2, 0.3]` | 0 | 1 |
| `[0.2, 0.1, 0.0, -0.1]` | ? | ? |
| `[-1.0, 0.5, 0.4, 0.0]` | ? | ? |
| `[0.0, 0.0, 0.0, 0.0]` | ? | ? |

<details><summary>Answers</summary>

0 (wrong, 1) · 1 (wrong, 1) · 0: `np.argmax` takes the first of tied maxima, right by luck (2). Accuracy 2 / 4 = 0.5.
</details>

#### Questions

1. Why is balanced accuracy (each play's recall, averaged) useful here, and what is its chance level?
   <details><summary>Answer</summary>Always-"hamlet" scores 0.321 plain accuracy but 0.25 balanced (recall 1.0 for hamlet, 0 for the rest). Balanced accuracy can't be raised by favouring the big class. Chance is 0.25.</details>
2. `test_accuracy_on_separable_set` expects 1.0 after training. What does it score before training?
   <details><summary>Answer</summary>Also 1.0 (seed 1): the two inputs are so different that even the untrained toy model ranks them correctly. The loss shows the training: about 0.68 → 0.0025 per quote. See the maintainer notes.</details>

#### Further reading

- [scikit-learn: `balanced_accuracy_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html): the definition, and why it's used for imbalanced data. ~5 min.
- [Karpathy, "A Recipe for Training Neural Networks"](http://karpathy.github.io/2019/04/25/recipe/): "init well" (start the output layer at the right probabilities) and "input-independent baseline". ~25 min.

---

## Step 4: training on real quotes
### `fit_scaler` / `train_step`

> **The big idea:** with a small, frozen pretrained model, the head can only use the features if we first remove what every quote has in common, then train the head on balanced batches.

**Before you start:** [frozen, full fine-tuning, standardize, Adam](#glossary). Step 3's `parameters(freeze_transformer=...)`.

#### The problem

Every quote's pooled vector is mostly the same. On the training set, a feature's average size is **0.033**, but quotes differ from each other by only **0.021** per feature (the spread). The head has to read those small differences. A random head times the large shared part gives each play a fixed offset that's the same for every quote, so before training the model answers "hamlet" for **466 of 467** val quotes, whatever they say.

#### The obvious attempt

Train the head the plain way: one quote per step, no feature scaling, frozen transformer, 500 steps (`finetune.py --steps 500 --no-standardize`; an excerpt of the log):

```
step   100  train loss 1.383  val loss 1.389  val acc 0.244
step   300  train loss 1.381  val loss 1.366  val acc 0.319
step   500  train loss 1.338  val loss 1.361  val acc 0.321

true \ pred     hamlet    macbeth  midsummer      romeo
     hamlet        150          0          0          0
    macbeth         98          0          0          0
  midsummer         88          0          0          0
      romeo        131          0          0          0
```

Val loss 1.361 against 1.364, accuracy exactly always-"hamlet": the head learned the label frequencies and nothing else.

Training the whole model instead (`--train-all`, balanced batches of 8, no scaler) does no better. After 500 steps it's at val **0.304**, below the baseline, answering "macbeth" for 300 of 467 quotes. With the scaler added it ends at 0.306, and its val loss jumps to 1.731 at step 400, because the scaler's numbers go stale as the transformer moves (fix note 3). Every batch of 8 now moves 1.86 million weights, and over 500 steps that cost more than it gained.

#### The fix

```python
# inside class Classifier
def fit_scaler(self, rows):
    X = np.concatenate([self.features(idx, training=False).data for idx, _ in rows])
    self.feat_mean = X.mean(axis=0, keepdims=True)
    self.feat_std = X.std(axis=0, keepdims=True) + 1e-6
```

```python
def train_step(clf, idx, label, adam_state, lr, t):
    loss = clf.loss(idx, label)
    clf.zero_grad()
    loss.backward()
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for state, p in zip(adam_state, clf.parameters(freeze_transformer=True)):
        g = p.grad
        state[0] = beta1 * state[0] + (1 - beta1) * g
        state[1] = beta2 * state[1] + (1 - beta2) * g**2
        m_hat = state[0] / (1 - beta1**t)
        v_hat = state[1] / (1 - beta2**t)
        p.data -= lr * m_hat / (v_hat**0.5 + eps)
    return float(loss.data)
```

1. **`fit_scaler` uses the training quotes only**, with `training=False`. `X` is (3,747, 256); `mean` and `std` over axis 0 with `keepdims` give (1, 256) rows that broadcast in `logits`. After it, each feature has mean 0 and spread 1, so the shared part is gone and the differences are on a scale the head can use. It takes 10 s (one forward pass per quote). Never fit it on val or test: that leaks their statistics into training.
2. **The `+ 1e-6`** guards a feature with zero spread from a divide by zero.
3. **The scaler assumes a frozen transformer.** If the transformer trains, its features move and `feat_mean` / `feat_std` describe a model that no longer exists. That's why `train_step` trains `clf.parameters(freeze_transformer=True)`: the head's 2 tensors.
4. **The Adam update is Sprint 3's**, unchanged: running averages `m` and `v`, bias-corrected with the 1-based step `t`. `zip` pairs each parameter with its own `[m, v]`.
5. **`clf.zero_grad()`** is a habit from PyTorch, where gradients add up across `backward()` calls. In this engine, `backward()` already resets the gradient of every tensor in the graph (we checked: two `backward()` calls without zeroing give identical head gradients), so here it's belt and braces.

With the scaler, the same 500 one-quote steps reach val **0.351** (balanced accuracy 0.333) and predict every play. `finetune.py` adds two more things on top of this step: **batches of 8** (the average loss over 8 quotes, so one quote's noise counts less) and **balanced sampling** (pick a play first, then a quote from it, so midsummer isn't drowned out). On frozen features, 2,500 steps of that:

| Head training (frozen d256, 2,500 steps of 8) | Val accuracy | Predictions per play (h / mac / mid / rom) |
|---|---|---|
| no scaler, balanced | 0.323 | 46 / 92 / 132 / 197 |
| scaler, sampled at the data frequencies | 0.364 | 217 / 48 / 36 / 166 |
| scaler, balanced | **0.385** | 136 / 77 / 112 / 142 |

The last row matches the owner's saved run (`runs/classifier-d256.meta.json`: val 0.385). That saved model scores **0.346** on test.

<details><summary>Going deeper: frozen vs full, in cost and in risk</summary>

- **Cost here.** One frozen step is 0.013 s, one full step 0.020 s. Freezing saves less than you'd expect, because this engine's `backward()` still walks the whole graph; it just doesn't apply the transformer's gradients. A frozen head could go further: compute every quote's features once and train the head on the cached (3,747, 256) array. The table above was computed that way, in seconds.
- **Risk.** Full fine-tuning can overwrite what pretraining built (catastrophic forgetting), which is why the learning rate is small. Kumar et al. (below) show that full fine-tuning can even do worse than a linear probe on data unlike the training set.
- **Data.** With the frozen head, val accuracy is 0.329 with 500 training quotes, 0.332 with 1,000, 0.350 with 2,000 and 0.404 with all 3,747 (mean of 3 seeds each). It hasn't levelled off: this model needs all the data it can get.
</details>

> **Remember:** standardize the pooled features with training-set statistics, so the head sees the differences between quotes rather than what they share. Train only the head (the scaler goes stale if the transformer moves), on batches, sampling each play equally.

#### Trace it

One feature over three training quotes: `[0.05, 0.03, 0.01]`.

| Quantity | Value |
|---|---|
| `feat_mean` | 0.03 |
| `feat_std` (population, `np.std`) | ? |
| standardized values | ? |

<details><summary>Answers</summary>

std = sqrt(((0.02)² + 0 + (0.02)²) / 3) = 0.01633. Standardized: `[1.225, 0, -1.225]`. The shared 0.03 is gone; only the differences remain, now on a unit scale.
</details>

#### Questions

1. Why fit the scaler on train and not on train + val?
   <details><summary>Answer</summary>Val is our stand-in for unseen quotes. If its statistics shape the model, val accuracy overstates how the model does on quotes it has never seen.</details>
2. A run uses `--train-all` and the scaler. What goes wrong over time?
   <details><summary>Answer</summary>The transformer's features drift as it trains, but `feat_mean` and `feat_std` were measured before training. The head then sees features shifted and scaled by stale numbers. `finetune.py` prints a warning for exactly this.</details>
3. Balanced sampling *lowers* the hamlet predictions from 217 to 136. Why does plain accuracy still go up?
   <details><summary>Answer</summary>Sampling at the data frequencies teaches the head that hamlet and romeo are likely, so it rarely says macbeth or midsummer (48 and 36 predictions for 98 and 88 real quotes). Balanced sampling makes it use the text to separate all four plays, which wins more val quotes overall: 180 vs 170.</details>

#### Further reading

- [scikit-learn: `StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html): the same standardization, and the warning to fit it on training data only. ~5 min.
- [Kumar et al., "Fine-Tuning can Distort Pretrained Features" (arXiv 2202.10054)](https://arxiv.org/abs/2202.10054): the abstract compares full fine-tuning with a linear probe (a frozen model plus a trained head). ~3 min.
- [Howard and Ruder, ULMFiT (arXiv 1801.06146)](https://arxiv.org/abs/1801.06146): fine-tuning a pretrained language model for text classification, with gradual unfreezing. Abstract ~3 min.

---

## Step 5: Track 2, GPT-2

> **The big idea:** the same recipe on a model pretrained on about 40 GB of text lifts test accuracy from 0.346 to 0.595.

Track 2 fine-tunes OpenAI's GPT-2 (124M parameters) with Hugging Face. `AutoModelForSequenceClassification` adds a head called `score`: a `Linear(768 → 4)` with no bias. Unlike our head, it reads the **last** non-padding token (that's why the script sets `pad_token_id`), and it trains every weight: 3 epochs, lr 5e-5, batches of 8. `TestGPT2Script` only checks that the script mentions the right pieces; it doesn't run it.

The owner's fine-tuned model is saved in `gpt2-play-classifier/`. We evaluated it (inference only, 3 s per split):

| Model | Pretraining | Trained | Val acc | Test acc | Test balanced |
|---|---|---|---|---|---|
| always "hamlet" | | | 0.321 | 0.318 | 0.25 |
| Sprint 3 d256/n2 (Track 1) | 8M characters | head only | 0.385 | 0.346 | 0.350 |
| Sprint 3 V3 d512/n4, Shakespeare | Complete Works | head only | 0.458 | 0.425 | 0.421 |
| GPT-2 124M (Track 2) | ~40 GB of web text | everything | **0.649** | **0.595** | 0.593 |

GPT-2's test confusion matrix (rows: true play):

```
               hamlet  macbeth  midsummer  romeo
hamlet             88       22         10     30
macbeth            25       55          3     16
midsummer          11        7         54     17
romeo              16       21         13     83
```

**What it tells you.** Over the 0.318 test baseline, Track 1 gains 0.03 and GPT-2 gains 0.28. Three things differ at once: pretraining data (8M characters vs about 40 GB), size (2 layers × 256 vs 12 × 768), and what trains (head vs everything). The bigger V3 model, still frozen, lands between them. GPT-2 also uses about half as many tokens per quote (24 vs 45 on test, ours cut at 64), because its 50,257-token vocabulary has whole words where ours has pieces. And most of its errors (130 of 191) are between the three tragedies, hamlet, macbeth and romeo; only 61 involve midsummer, the one comedy.

<details><summary>Going further: Track 2 without PyTorch</summary>

The scaffold says GPT-2 needs PyTorch because "your NumPy engine cannot load" its weights. That was true when it was written. Sprint 04 (GPT-2 in your code) now loads GPT-2's weights into your own NumPy forward pass, so you can take its last hidden states as features and train a head like Step 4's. Full fine-tuning on your own engine also needs a backward pass through GPT-2: that's what the optional Sprint 3.5 (tensor autograd, not started yet) would provide.
</details>

> **Remember:** same task, same data: 0.346 test for our frozen 2-layer model, 0.595 for fully fine-tuned GPT-2. Most of the gap is what pretraining at scale puts into the features.

#### Questions

1. GPT-2 pools with the last token and our model needs the mean. Is that a contradiction?
   <details><summary>Answer</summary>No. The last token works when enough layers have mixed the whole quote into it. GPT-2 has 12 layers; ours has 2 (Step 1).</details>
2. Can we say how much of GPT-2's lead comes from its pretraining data alone?
   <details><summary>Answer</summary>Not from these runs: data, size, tokenizer and full vs frozen training all change together. A fair test would freeze GPT-2 and train only a head, then compare with Track 1.</details>

---

## Running the benchmarks

`benchmarks/finetune.py` loads the pretrained model, fits the scaler, trains, and prints a log, a confusion matrix and per-play recall. Pass the weights and merges explicitly (see the maintainer notes for why `make finetune` fails as shipped):

```bash
python3 benchmarks/finetune.py --steps 500 --batch-size 8 --balanced --eval-every 100 \
    --load ../sprint-03-transformer/runs/legacy/weights-numpy-d256-n2-bpe.json \
    --merges ../sprint-03-transformer/runs/legacy/bpe-merges.json
```

Our run (Apple M4 Pro, 2026-12-08, measured while another single-threaded job was running):

```
to beat: val acc 0.321 (always 'hamlet'), real signal > 0.364 sustained; loss 1.364 (label frequencies only)
batch size 8, balanced sampling (each play 1/4), training 2 tensors
step   100  train loss 1.388 (avg of 100)  val loss 1.368  val acc 0.332  (11s)
step   200  train loss 1.358 (avg of 100)  val loss 1.358  val acc 0.323  (22s)
step   300  train loss 1.308 (avg of 100)  val loss 1.363  val acc 0.368  (33s)
step   400  train loss 1.318 (avg of 100)  val loss 1.351  val acc 0.366  (45s)
step   500  train loss 1.297 (avg of 100)  val loss 1.374  val acc 0.347  (56s)

final: val acc 0.347 vs baseline 0.321, val loss 1.374 vs 1.364
true \ pred     hamlet    macbeth  midsummer      romeo
     hamlet         49         39         28         34
    macbeth         25         42         15         16
  midsummer         16         19         27         26
      romeo         30         32         25         44
      total        120        132         95        120
recall per play: hamlet 0.33  macbeth 0.43  midsummer 0.31  romeo 0.34   balanced accuracy 0.349 (chance 0.25)
```

- **train loss (avg of N):** the mean training loss since the last report. Noisy; one batch of 8 per step.
- **val loss / val acc:** on all 467 val quotes, dropout off. Compare against the printed "to beat" line: 0.321 accuracy, 1.364 loss.
- **true \ pred:** rows are the real play, columns the guess. A healthy run has its largest number on the diagonal of every row.
- **balanced accuracy:** the mean of the diagonal over the row sums. Chance 0.25.
- **Fixed vs machine-dependent:** accuracies and losses are the same on any machine for the same seed; the seconds depend on the machine.

**What this tells you:** 500 steps of 8 sit right at the edge of the noise (0.347, just under the 0.364 "real signal" line, though every play is now predicted); the owner's 2,500-step run of the same command reaches 0.385. The time is mostly forward and backward passes, 8 per step, plus 10 s for the scaler.

`benchmarks/classify.py` reads a saved classifier and shows a probability per play:

```
$ python3 benchmarks/classify.py runs/classifier-d256.json --text "Out, damned spot! out, I say!"
  → romeo      romeo 52%  midsummer 25%  macbeth 12%  hamlet 11%
$ python3 benchmarks/classify.py runs/classifier-d256.json --text "Lord, what fools these mortals be!"
  → macbeth    macbeth 49%  midsummer 34%  romeo 11%  hamlet 6%
```

Both are wrong (Macbeth and Midsummer). The first is even in the training set: a frozen 2-layer model plus 1,028 head weights can't memorise 3,747 quotes, and its features don't carry enough about these words.

The owner's V3 runs (`runs/logs/`, 2,500 steps of 8, balanced, head only) show what a better base model adds:

| Base model (Sprint 3 V3) | Val acc | Run time |
|---|---|---|
| d256/n2, Shakespeare | 0.403 | 198 s |
| d256/n2, WikiText-103 (100M) | 0.426 | 205 s |
| d512/n4, WikiText-103 (full) | 0.445 | 1,379 s |
| d512/n4, Shakespeare | **0.458** | 1,196 s |

**What this tells you:** with the same head recipe, the d512/n4 base models score 0.02 to 0.055 higher than the d256/n2 ones on the same corpus. The differences between corpora are about one standard error (0.022), so treat those as ties.

Track 2 runs with `make finetune-gpt2` (3 epochs of full GPT-2 training on the CPU; the script's docstring says tens of minutes). We didn't rerun it; Step 5's numbers come from evaluating the owner's saved model.

#### Questions

1. A run prints val acc 0.36 at step 100 and 0.33 at step 200. Is it getting worse?
   <details><summary>Answer</summary>Not necessarily. One standard error on 467 quotes is about 0.022, so a 0.03 swing is within noise. Look at the trend over several evaluations and at the confusion matrix.</details>
2. Why does `classify.py` need the `.meta.json` file next to the weights?
   <details><summary>Answer</summary>It holds `feat_mean` and `feat_std`. Without them the head sees unscaled features and answers differently (before training, unscaled features made it say "hamlet" for 466 of 467 quotes).</details>

---

## Reference tables

"Without it" comes from running each failure.

### `__init__` / `features` / `logits`

| Step | Purpose | Without it |
|---|---|---|
| `Linear(d_model, n_plays)` | the new head, weight (4, 256) | no way to get 4 scores |
| `* head_scale` (0.01), bias 0 | start with no opinion | start val loss 8.67 instead of 1.388 |
| transformer up to `ln_f`, skip `lm_head` | reuse pretrained features | |
| `mean(axis=0, keepdims=True)` | one `(1, d)` row per quote | last row: val 0.300 vs 0.385; no keepdims: matmul `ValueError` |
| `(x - feat_mean) / feat_std` | standardize (Step 4) | head stuck at always-"hamlet" (0.321) |
| `head(x)[-1]` | `(1, 4)` → `(4,)` | 5 tests fail; `probs[1]` on a (1, 4): `IndexError: index 1 is out of bounds` |

### `loss`

| Step | Purpose | Without it |
|---|---|---|
| `softmax` from `Tensor` ops | probabilities, in the graph | NumPy on `.data`: zero gradients, loss 0.6837 → 0.6837 |
| `-probs[label].log()` | ≥ 0, lower = more on the truth | no minus: loss -1.387, separable accuracy 0.0 |

### `predict` / `accuracy` / `parameters`

| Step | Purpose | Without it |
|---|---|---|
| `training=False` | no dropout at inference | with dropout > 0, answers vary between calls (the d256 model has none) |
| `int(np.argmax(...))` | a plain int label | |
| empty guard | 0.0 for no examples | `ZeroDivisionError` |
| head in `parameters()` | the head can learn | `28 != 30`; a frozen run trains nothing |
| `freeze_transformer` flag | frozen (2 tensors) vs full (52) | |

### `fit_scaler` / `train_step`

| Step | Purpose | Without it |
|---|---|---|
| mean / std over train features | remove the shared part, unit scale | 500 steps: val 0.321, all "hamlet" |
| fit on train only | no leak from val / test | val overstates real accuracy |
| `parameters(freeze_transformer=True)` | keep the scaler valid | features drift away from the stored stats |
| Adam with bias correction | Sprint 3's optimizer | |
| batches of 8, balanced (in `finetune.py`) | less noise, all plays heard | data-frequency sampling: 0.364 vs 0.385 |

---

## Notes on the scaffold (for the maintainer)

- **The code is finished.** `src/classifier.py` and `train_step` in `benchmarks/finetune.py` are implemented (no `NotImplementedError` stubs); all 15 tests pass in 0.19 s, and none trains for long. `finetune_gpt2.py` is filled in and has been run (`gpt2-play-classifier/` is saved), but its test accuracy isn't recorded anywhere. We measured it: val 0.649, test 0.595.
- **The skill's verifier can't import this sprint.** `verify_guide.py --module src.classifier` puts this folder first on `sys.path`, so `src` resolves to `sprint-04-finetuning/src`, and `classifier.py`'s `from src.numpy.engine import Tensor` fails with `ModuleNotFoundError: No module named 'src.numpy'`. The tests avoid this by loading `classifier.py` by file path. We verified the guide with a scratch copy of the verifier that installs the guide's methods on the tests' own `Classifier` (after deleting the owner's methods): all 15 tests pass.
- **`test_head_weight_shape` passes for the wrong reason.** It reads `clf.parameters()[-2]` as the head's weight, but `parameters()` puts the head first. With the toy model (vocab 4, d_model 8), `[-2]` is the transformer's `lm_head.weight`, which is also (4, 8). A head-last ordering also passes. Use `clf.head.weight` or a vocab ≠ n_plays.
- **`test_accuracy_on_separable_set` is 1.0 before training** (seed 1): the untrained toy model already separates `[0,0,0,0]` from `[1,1,1,1]`. With the head left out of `parameters()`, both training tests still pass because the transformer learns instead.
- **The tests can't tell last-token from mean pooling** (all 11 classifier tests pass with `ln_f(x)[-1:]`), and never call `fit_scaler` or `parameters(freeze_transformer=True)`. Step 1 and Step 4 show the difference on the real model.
- **README vs code on frozen vs full.** The README and `classifier.py`'s docstring say training updates the whole model; `train_step` trains only the head (`clf.parameters(True)`), and the batched path is head-only unless `--train-all`. Its `adam_state` is built from all 52 parameters but `zip` only uses the first 2 (the head comes first, so the shapes line up).
- **`make finetune` fails as shipped.** The default `--load` / `--merges` point at `sprint-03-transformer/weights-numpy-d256-n2-bpe.json` and `bpe-merges.json`, which now live in `runs/legacy/`: `FileNotFoundError: ... sprint-03-transformer/bpe-merges.json`.
- **README numbers that drifted.** The pooling table (last 0.340, mean 0.415, bag of tokens 0.482) came from a different probe; the `finetune.py` recipe on cached features gives 0.300 / 0.385 / 0.467. `classifier.py`'s `__init__` docstring says the unscaled init gives logits "around ±9 at d_model 256"; on the real pretrained features it's at most 1.84 unscaled; after standardizing, each quote's largest logit averages 12.7. `fit_scaler`'s docstring says the spread is "~0.1 per dimension"; on the legacy d256 model it's 0.021. The README's file layout says `finetune_gpt2.py` has "four TODO steps"; they're done.
- **25% of training quotes are truncated.** 921 of 3,747 encode to more than 64 tokens with the 512-token BPE and are cut at `block_size` 64.
- **POST.md is out of date** with the code: it describes last-position pooling (`x[-1:]`) and full fine-tuning.
- **The root README's note stands:** Track 2's "only way to get a pretrained model" premise is outdated now that Sprint 04 loads GPT-2 in NumPy (Step 5's "Going further").

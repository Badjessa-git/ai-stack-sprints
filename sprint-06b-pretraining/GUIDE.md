# Sprint 6.5 guide: pretraining GPT-2 from scratch, built from first principles

Sprint 4 ran OpenAI's trained GPT-2. In this sprint we train our own: the same 124,439,808-parameter shape, started from random numbers and taught only by 2.5 billion tokens of FineWeb-Edu. PyTorch does the backward pass on the Mac's GPU; once training ends, we export the weights in GPT-2's file format and our own Sprint 4 NumPy code runs them. This is how every language model starts: next-token prediction on a lot of text, with a training loop that has to stay stable for a week.

Every number here comes from a run: the tests and small experiments on CPU (PyTorch 2.15.0, NumPy 2.5.5, the repo's `.venv`), and the real training run's log `runs/fineweb-124m/train.log`, read while that run was at step 4,710 of 4,769 (2026-12-08). The code under "The fix" passes all 29 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-the-mlp-in-pytorch) · [Step 2](#step-2-attention-with-a-batch-axis) · [Step 3](#step-3-blocks-and-the-whole-model) · [Step 4](#step-4-the-learning-rate-schedule) · [Step 5](#step-5-one-optimizer-step-over-many-micro-batches) · [Step 6](#step-6-export-to-sprint-4s-format) · [Step 7](#step-7-the-real-run) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **tensor** | PyTorch's array. Like a NumPy array, but it can live on the GPU and remembers how it was computed, so it can be differentiated. Your Sprint 3 `Tensor`, built in. | `torch.randn(2, 5, 32)` |
| **`.grad`, `.backward()`** | `loss.backward()` computes d(loss)/d(param) for every parameter and **adds** it into `param.grad`. | |
| **`nn.Linear(n_in, n_out)`** | A layer you call like a function. It stores its weight as `(out, in)` and computes `x @ W.T + b`. | `nn.Linear(32, 128).weight.shape` → `(128, 32)` |
| **B, T, C, H, D, V** | Batch rows, positions (tokens) per row, embedding width, heads, head size `C / H`, vocabulary size. | tests: C 32, H 4, D 8, V 64. Real: C 768, H 12, D 64, V 50,257 |
| **view / contiguous** | `.view` reshapes without copying, so it needs the numbers to sit in memory in row order. `.transpose` breaks that order; `.contiguous()` copies into the new order. `.reshape` does whichever is needed. | |
| **residual stream** | The running `x` that every block adds its output to: `x = x + f(x)`. | |
| **pre-norm** | Each block normalizes its *input* with LayerNorm and leaves the residual sum un-normalized. GPT-2 and Sprint 4 do this. | `x + attn(ln_1(x))` |
| **tied embeddings** | The output layer reuses the token embedding matrix `wte`: logits = `x @ wte.T`. | saves 38.6M parameters |
| **cross-entropy loss** | The mean of `-ln p(true next token)` over every position, in nats. A uniform guess over V tokens scores `ln V`. | ln 50,257 = 10.82 |
| **val_loss** | The same loss on held-out text the model never trains on. | |
| **optimizer step** | One update of the weights. Here one step sees 524,288 tokens. | 4,769 steps = 2.5B tokens |
| **micro-batch** | A slice of a step small enough to fit through the GPU at once. | 8 rows × 1,024 tokens |
| **gradient accumulation** | Run several micro-batches' `.backward()` before one optimizer step, so their gradients add up. | 64 micro-batches per step |
| **learning rate (lr)** | How far one step moves the weights. | peak 6e-4 |
| **warmup / cosine decay** | Raise the lr from near 0 to its peak over the first steps / then lower it along half a cosine wave to a floor. | 238 warmup steps |
| **AdamW** | The optimizer. It scales each parameter's step by a running estimate of its gradient's size, and shrinks weights slightly every step (weight decay). | |
| **gradient norm, clipping** | The length of all gradients joined into one vector. Clipping scales them all down if that length is over a limit. | limit 1.0 |
| **bf16 / autocast** | bfloat16: a 2-byte float. `torch.autocast` runs matmuls in it on the GPU and keeps the weights in float32. | |
| **state_dict** | A model's `{name: tensor}` dictionary. Our module names already match GPT-2's. | `"h.0.attn.c_attn.weight"` |
| **safetensors** | The file format GPT-2's weights come in: a JSON header of names and shapes, then raw bytes. | `model.safetensors` |

---

## The big picture

Training a model means: show it text, measure how badly it predicts each next token (the loss), compute which way every weight should move (the gradient), move them a little (the step), and repeat. Our run does that 4,769 times on 524,288 tokens each. On this M4 Pro that's about 4,400 tokens per second, so **one week** of the Mac's GPU, and the loop has to stay stable the whole time.

```
FineWeb-Edu text --tiktoken--> token files --> (x, y) batches, (8, 1024) each
                                                  |
                                                  v
          Steps 1-3: GPT.forward(x, y) ------------> logits (8, 1024, 50257), loss
                                                  |
          Step 5: train_step: 64 x backward(),    |  Step 4: lr_at(step)
                  clip, AdamW step  <-------------+  sets how far it moves
                                                  |
          4,769 steps, ~6.6 days                  v
          Step 6: gpt2_tensors --> export/ --> Sprint 4 NumPy GPT-2, KV cache, server
```

The model is Sprint 4's GPT-2 with one new axis: every tensor has a batch axis B in front, `(B, T, C)` instead of `(T, C)`. The training loop (data loading, checkpoints, logging) is scaffold; we write the four `forward` methods, the schedule, the step and the export.

| Step | Functions | File | Tests |
|---|---|---|---|
| 1 | `MLP.forward` | `src/model.py` | `TestMLP` |
| 2 | `CausalSelfAttention.forward` | `src/model.py` | `TestAttention` |
| 3 | `Block.forward`, `GPT.forward` | `src/model.py` | `TestBlock`, `TestGPT` |
| 4 | `lr_at` | `src/train.py` | `TestLR` |
| 5 | `train_step` | `src/train.py` | `TestTrainStep` |
| 6 | `gpt2_tensors` | `src/export.py` | `TestNamesAndShapes`, `TestSprint4RunsIt` |
| 7 | (nothing new: the run) | | `make smoke`, `make train` |

---

## Step 1: the MLP in PyTorch
### `MLP.forward`

> **The big idea:** call the layers; they already know their weight is stored `(out, in)`.

**Before you start:** tensor, `nn.Linear` and B, T, C (see the [glossary](#glossary)).

#### The problem

Sprint 4's MLP was `gelu(x @ W_fc + b_fc) @ W_proj + b_proj` with `x` of shape `(T, C)`. Now `x` is `(B, T, C)`, and the weights live inside two `nn.Linear` layers. In the test model (C = 32):

```
x (2, 5, 32) --c_fc--> (2, 5, 128) --gelu--> (2, 5, 128) --c_proj--> (2, 5, 32)
             weight (128, 32)                             weight (32, 128)
```

#### The obvious attempt

Write it the Sprint 4 way, reading the weight directly:

```python
# not-solution
x @ m.c_fc.weight + m.c_fc.bias
```

```
RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (10x32 and 128x32)
```

`nn.Linear(32, 128)` stores its weight as `(128, 32)`, out by in, and computes `x @ W.T + b`. The `10x32` is PyTorch flattening B × T = 10 rows for the matmul.

#### The fix

```python
# inside class MLP
def forward(self, x):
    h = self.c_fc(x)
    h = F.gelu(h, approximate="tanh")
    return self.c_proj(h)
```

1. **`self.c_fc(x)`** does `x @ W.T + b` on the last axis and leaves every axis before it alone, so `(2, 5, 32)` becomes `(2, 5, 128)` with no reshaping. Batching is free here: the MLP treats each position separately.
2. **`approximate="tanh"`.** GPT-2 was trained with the tanh formula for GELU, and Sprint 4 uses it. PyTorch's default is the exact (erf) GELU. The two differ by at most 0.00047 (at h = 2.69), yet `test_matches_by_hand` fails with the default: `Greatest relative difference: 0.0108 ... (up to 1e-05 allowed)`. Step 6 must reproduce Sprint 4's logits to 2e-4, so the formula has to be the same one.
3. **GELU is a smooth ReLU:** `gelu(-3) = -0.0036`, `gelu(-1) = -0.159`, `gelu(1) = 0.841`, `gelu(3) = 2.996`. Large inputs pass, negatives are nearly zeroed.
4. **The weight transpose only matters in Step 6**, when we hand these weights to Sprint 4, which expects `(in, out)`.

> **Remember:** call `nn.Linear` layers instead of touching their weights: they compute `x @ W.T + b` over the last axis, whatever comes before it. Use the tanh GELU, because Sprint 4 does.

#### Trace it

| tensor | test model (B 2, T 5, C 32) | real run (B 8, T 1,024, C 768) |
|---|---|---|
| `x` | (2, 5, 32) | ? |
| `c_fc.weight` | (128, 32) | ? |
| `h` after GELU | ? | ? |
| output | ? | ? |

<details><summary>Answers</summary>

Test: `h` (2, 5, 128), output (2, 5, 32). Real: `x` (8, 1024, 768), `c_fc.weight` (3072, 768), `h` (8, 1024, 3072), output (8, 1024, 768).
</details>

#### Questions

1. Why does the MLP need no change at all to handle a batch axis?
   <details><summary>Answer</summary>It works on each position's C numbers independently. `nn.Linear` and GELU act on the last axis and treat every axis before it as "more rows".</details>
2. The exact and tanh GELU differ by under 0.0005. Why not accept that?
   <details><summary>Answer</summary>The difference passes through 12 blocks and the output layer. The acceptance test compares our logits to Sprint 4's at 2e-4, and the model is trained with one formula: running it with another is running a slightly different model.</details>

#### Further reading

- [PyTorch: `nn.Linear`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html): the formula `y = xAᵀ + b` and the `(out_features, in_features)` weight shape. ~3 min.
- [Gaussian Error Linear Units (arXiv 1606.08415)](https://arxiv.org/abs/1606.08415): the GELU paper's abstract. ~2 min.

---

## Step 2: attention with a batch axis
### `CausalSelfAttention.forward`

> **The big idea:** cut C into H heads with `view(B, T, H, D)`, then move the head axis next to the batch axis, so every head becomes an independent `(T, D)` matrix.

**Before you start:** view / contiguous (see the [glossary](#glossary)), and Sprint 4's attention.

#### The problem

Sprint 4 split heads with a reshape and a transpose on `(T, C)`. With a batch axis there are two leading axes to keep apart, and the order of `view` and `transpose` decides which numbers end up in which head. Each position's row of C numbers holds head 0's D numbers, then head 1's, and so on. With T = 3, C = 4, H = 2, D = 2:

```
x (one row per position)       head 0 should be: each position's first 2 numbers
pos 0: [ 0  1 |  2  3 ]          [[0, 1],
pos 1: [ 4  5 |  6  7 ]           [4, 5],
pos 2: [ 8  9 | 10 11 ]           [8, 9]]
        head0   head1
```

#### The obvious attempt

We want `(B, H, T, D)` at the end, so reshape straight to it:

```python
# not-solution
q, k, v = [t.reshape(B, H, T, D) for t in (q, k, v)]
...
y = (weights @ v).reshape(B, T, C)
```

On the example, "head 0" comes out as `[[0, 1], [2, 3], [4, 5]]`: position 0's two heads and half of position 1. The shapes are right and three of the four tests pass, including the causality test. Only the hand-computed check catches it: `test_first_position_attends_only_to_itself` fails with `Greatest relative difference: 496.19`.

`reshape` re-reads the numbers in memory order. To cut the *last* axis into heads, the new axes must come right where the old one was: `(B, T, H, D)`. Then `transpose(1, 2)` swaps T and H.

#### The fix

```python
# inside class CausalSelfAttention
def forward(self, x):
    B, T, C = x.shape
    H = self.n_head
    D = C // H
    q, k, v = self.c_attn(x).split(C, dim=2)
    q = q.view(B, T, H, D).transpose(1, 2)
    k = k.view(B, T, H, D).transpose(1, 2)
    v = v.view(B, T, H, D).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
    scores = scores.masked_fill(mask, -torch.inf)
    y = scores.softmax(-1) @ v
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return self.c_proj(y)
```

```
x                         (2, 7, 32)
c_attn(x).split(32)       3 x (2, 7, 32)
view(B, T, H, D)          (2, 7, 4, 8)      cut the last axis into heads
transpose(1, 2)           (2, 4, 7, 8)      one (T, D) matrix per (batch row, head)
q @ k^T / sqrt(8)         (2, 4, 7, 7)      every position vs every position
masked, softmax, @ v      (2, 4, 7, 8)
transpose, view           (2, 7, 32)        heads side by side again
```

1. **`view(B, T, H, D).transpose(1, 2)`** cuts heads out of the last axis, then puts H beside B. `@` multiplies the last two axes and treats `(B, H)` as a stack of 8 separate problems, so batch rows and heads never mix.
2. **`/ math.sqrt(D)`** keeps the scores near unit size. For random unit-size `q` and `k` with D = 64, raw scores have standard deviation 8.06; divided by 8 it's 1.01. Unscaled, softmax gives the top key 81% of the weight on average instead of 11%, and the gradients through it vanish. (The tests don't catch a missing scale: see the [maintainer notes](#notes-on-the-scaffold-for-the-maintainer).)
3. **The mask** is True above the diagonal: position t must not see t+1, t+2, … Filling with `-inf` makes those softmax weights exactly 0. In the test model, head 0's row for position 2 is `[0.135, 0.4, 0.465, 0, 0, 0, 0]`. Without the mask, `test_causal` fails: changing position 5 changes earlier outputs.
4. **`.contiguous()` before the last `view`.** After `transpose`, the numbers are no longer in row order, and `.view` refuses: `RuntimeError: view size is not compatible with input tensor's size and stride ... Use .reshape(...) instead.` `.contiguous()` copies them into the new order.

<details><summary>Going deeper</summary>

- **The fused version.** The four lines from `scores` to `@ v` are one call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`. On the test model it matches the hand-written version to 1.2e-7. On the GPU it never builds the `(B, H, T, T)` score tensor in memory, which matters at T = 1,024. Write it by hand first, then swap it in and re-run `make speed`.
- **Why `split` then `view` works without a copy:** each chunk of `split` keeps the last axis in row order (stride 1), and `view` only cuts that axis into `(H, D)`.
</details>

> **Remember:** heads come from cutting the last axis, so `view(B, T, H, D)` then `transpose(1, 2)`, and the reverse on the way out with `.contiguous()`. Scale by `sqrt(D)`, mask the future with `-inf`.

#### Trace it

Shapes for the real run: B 8, T 1,024, C 768, H 12.

| after | shape |
|---|---|
| `self.c_attn(x)` | ? |
| `q.view(B, T, H, D)` | ? |
| `.transpose(1, 2)` | ? |
| `scores` | ? |
| `y` before `c_proj` | ? |

<details><summary>Answers</summary>

(8, 1024, 2304) → (8, 1024, 12, 64) → (8, 12, 1024, 64) → (8, 12, 1024, 1024) → (8, 1024, 768). The scores hold 8 × 12 × 1,024 × 1,024 = 100,663,296 numbers per layer: the reason fused attention exists.
</details>

#### Questions

1. Why does `test_first_position_attends_only_to_itself` catch the head scramble when `test_causal` doesn't?
   <details><summary>Answer</summary>The scramble moves numbers between positions, but in an order where position 5 still only lands after positions 0–4, so causality survives. The hand check compares position 0's output to the exact value `c_proj(v_0)`, and any mixing changes it.</details>
2. Position 0's output is exactly `c_proj(v_0)`. Why?
   <details><summary>Answer</summary>The mask hides every other position, so its softmax row is `[1, 0, 0, ...]` and the weighted sum of values is just `v_0`.</details>
3. What does `masked_fill` with `-inf` do that multiplying the weights by 0 after softmax wouldn't?
   <details><summary>Answer</summary>After softmax the row must sum to 1. Zeroing afterwards leaves rows that sum to less than 1. With `-inf` before softmax, `exp(-inf) = 0` and the remaining weights are renormalized among the visible positions.</details>

#### Further reading

- [PyTorch: `Tensor.view`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html): when a view is possible, and why `reshape` or `contiguous()` is needed otherwise. ~4 min.
- [PyTorch: `scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html): its reference implementation is our code, with `is_causal` and the `1/sqrt(E)` scale. ~6 min.
- [Attention Is All You Need (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762): section 3.2 explains the `sqrt(d_k)` scaling. ~10 min for 3.2.

---

## Step 3: blocks and the whole model
### `Block.forward` / `GPT.forward`

> **The big idea:** a block adds to the residual stream instead of replacing it, and the model turns the last stream into a score for every vocabulary token, then a loss.

**Before you start:** residual stream, pre-norm, tied embeddings and cross-entropy (see the [glossary](#glossary)).

#### The problem

We have the two halves of a block. Twelve of them, plus embeddings and an output layer, make GPT-2. At the end we need one number to train on: how surprised the model is by the real next token, averaged over all B × T positions.

#### The obvious attempt

**For the block**, the transformer paper's original order: add, then normalize.

```python
# not-solution
x = self.ln_1(x + self.attn(x))
x = self.ln_2(x + self.mlp(x))
```

`test_residuals` zeroes the attention and MLP outputs, so a correct block must return `x` unchanged. This one returns `ln_2(ln_1(x))`: `Greatest relative difference: 56.69`. The stream itself gets normalized, so it's not a clean sum any more.

**For the loss**, hand the logits to `F.cross_entropy` as they are:

```
RuntimeError: Expected target size [4, 64], got [4, 16]
```

`cross_entropy` reads a 3-D input as `(N, classes, ...)`: it took the 16 positions as classes and the 64 vocabulary scores as positions.

#### The fix

```python
# inside class Block
def forward(self, x):
    x = x + self.attn(self.ln_1(x))
    x = x + self.mlp(self.ln_2(x))
    return x
```

```python
# inside class GPT
def forward(self, idx, targets=None):
    B, T = idx.shape
    pos = torch.arange(T, device=idx.device)
    x = self.wte(idx) + self.wpe(pos)
    for block in self.h:
        x = block(x)
    logits = self.ln_f(x) @ self.wte.weight.T
    if targets is None:
        return logits, None
    V = logits.shape[-1]
    loss = F.cross_entropy(logits.reshape(-1, V).float(), targets.reshape(-1))
    return logits, loss
```

```
idx (B, T) ids -> wte(idx) (B, T, C) + wpe(0..T-1) (T, C) -> x (B, T, C)
x -> 12 x [ x + attn(ln_1(x)) ; x + mlp(ln_2(x)) ] -> ln_f -> @ wte.T -> (B, T, V)
logits (B*T, V), targets (B*T,) -> cross_entropy -> one number
```

1. **Pre-norm residuals.** Each block reads a normalized copy and *adds* its output to `x`. At the start of training the blocks output almost nothing, so the stream carries the embeddings straight through and the gradient has a direct path back to every layer.
2. **`wte(idx) + wpe(pos)`.** `wpe(pos)` is `(T, C)` and broadcasts over the B rows. Without it, attention can't tell positions apart: it averages values without knowing their order.
3. **`@ self.wte.weight.T`** is the tied output layer: the score for token v is the dot product with v's own embedding. It saves a `(50257, 768)` matrix, 38.6M parameters, which is why the model has 124,439,808 parameters and not 163,037,184.
4. **Flatten, then cross-entropy.** `reshape(-1, V)` stacks B × T positions as rows. `.float()` keeps the loss in float32 when autocast made the logits bf16. We use `reshape`, not the docstring's `view`, because the data loader's targets can be a non-contiguous slice (see the maintainer notes).
5. **The loss at random init is `ln V`.** Small random weights predict roughly uniformly. In the test model (V = 64) the loss is 4.193 against ln 64 = 4.159. In the real run, step 1 logged 10.9989 against ln 50,257 = 10.82. A first loss far from `ln V` means the init or the loss is wrong.

<details><summary>Going deeper</summary>

- **Where the 124,439,808 parameters are:** `wte` 38,597,376 · `wpe` 786,432 · each block 7,087,872 (attention 2,362,368, MLP 4,722,432, two LayerNorms 3,072) × 12 = 85,054,464 · `ln_f` 1,536.
- **The scaffold's init** starts `c_proj` weights smaller (std 0.02 / sqrt(24)), because 24 of them add into the residual stream.
</details>

> **Remember:** a block is `x + f(norm(x))`, twice. Embeddings plus positions in, `ln_f` and `@ wte.T` out, cross-entropy on flattened `(B·T, V)` logits. A fresh model's loss is about `ln V`.

#### Trace it

For the real model (V 50,257, C 768, B 8, T 1,024):

| quantity | value |
|---|---|
| `logits.shape` | ? |
| `logits.reshape(-1, V).shape` | ? |
| loss at random init, about | ? |
| parameters if the output layer were a separate matrix | ? |

<details><summary>Answers</summary>

(8, 1024, 50257) · (8192, 50257) · ln 50,257 = 10.82 · 124,439,808 + 38,597,376 = 163,037,184.
</details>

#### Questions

1. With both sublayers zeroed, a pre-norm block is the identity. What is a post-norm block?
   <details><summary>Answer</summary>`ln_2(ln_1(x))`: the input normalized twice. Every post-norm block rescales the stream, so it can't pass `x` through untouched.</details>
2. Why is a starting loss near `ln V` a useful check before a week-long run?
   <details><summary>Answer</summary>It's the loss of a uniform guess. A much higher value means confident wrong predictions (weights too large, a bad init); a much lower one means the model sees the answer (targets not shifted, or a broken mask).</details>

#### Further reading

- [On Layer Normalization in the Transformer Architecture (arXiv 2002.04745)](https://arxiv.org/abs/2002.04745): why pre-norm trains more stably than post-norm. Abstract, ~3 min.
- [Using the Output Embedding to Improve Language Models (arXiv 1608.05859)](https://arxiv.org/abs/1608.05859): tied input and output embeddings. Abstract, ~2 min.

---

## Step 4: the learning rate schedule
### `lr_at`

> **The big idea:** start with tiny steps while the gradients are wild, take full steps once they settle, then shrink the steps so training settles into a minimum.

**Before you start:** learning rate, warmup / cosine decay and AdamW (see the [glossary](#glossary)).

#### The problem

The real run logged its gradient norm. At step 1 it was **14.39**; by step 10 it was 2.50, and after step 1,000 it stays around 0.3. The first steps are the most violent and the least informative. And AdamW moves every weight by about the learning rate on its first step whatever the gradient's size: on a CPU test model, one step at lr 6e-4 moved the median weight by 0.000600, about 3% of the init's 0.02. A full-size step in a random direction, for every weight at once.

#### The obvious attempt

**No warmup.** On a toy task (a 4-layer, 64-wide model learning arithmetic sequences, 200 steps on CPU), at lr 3e-2:

| | loss at step 10 | step 50 | step 200 |
|---|---|---|---|
| constant lr | 3.392 | 0.369 | 0.030 |
| 20 warmup steps, then cosine | 2.026 | 0.000 | 0.000 |

At lr 3e-3 the constant run did fine. Warmup is what lets a high peak learning rate survive the start.

**An off-by-one in the warmup.** `max_lr * step / warmup_steps` looks right, but at step 0 it gives 0.0: the first step does nothing. `test_warmup_is_linear` fails: `0.0 != 0.0001`.

**Forgetting the end.** Without the `step >= total_steps` case, cosine keeps going: on the test schedule (total 110) lr is 1e-4 at step 110, 5.5e-4 at 160, and back to the peak 1e-3 at 210. `test_after_the_end_stays_at_min` fails.

#### The fix

```python
def lr_at(step, tc):
    min_lr = tc.max_lr * tc.min_lr_frac
    if step < tc.warmup_steps:
        return tc.max_lr * (step + 1) / tc.warmup_steps
    if step >= tc.total_steps:
        return min_lr
    progress = (step - tc.warmup_steps) / (tc.total_steps - tc.warmup_steps)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.max_lr - min_lr)
```

The real run's schedule (max 6e-4, 238 warmup steps, 4,769 total):

```
lr
6.0e-4 |      .------..__
       |     /           ''--..
3.3e-4 |    /                  ''-..            <- step 2,503: halfway
       |   /                        ''--..
6.0e-5 |  /                               ''---==== min_lr, flat after the end
       +--+------------------------------------+---- step
          238                                4,769
```

1. **`(step + 1) / warmup_steps`.** Steps count from 0, so step 0 gets `max_lr / warmup` (2.52e-6 in the real run, exactly what step 1 logged) and step 237 reaches the peak.
2. **`progress`** runs from 0 at the end of warmup toward 1 at `total_steps`. Then `0.5 * (1 + cos(π · progress))` falls smoothly from 1 to 0: slowly at first, fastest in the middle, slowly at the end.
3. **`min_lr = max_lr * min_lr_frac`.** The floor is 10% of the peak, not 0. Decaying to `max_lr` × 0 fails `test_cosine` (`0.0005 != 0.00055` at the halfway point).
4. **`step >= total_steps`** clamps the end. A resumed or extended run can call `lr_at` past the end; it must stay at the floor, not climb back up.

> **Remember:** warmup ramps linearly from `max_lr / warmup` to `max_lr`, cosine falls to 10% of it, and everything after the end stays at the floor.

#### Trace it

`TrainConfig(max_lr=1e-3, min_lr_frac=0.1, warmup_steps=10, total_steps=110)`:

| step | phase | lr |
|---|---|---|
| 0 | warmup | 1e-4 |
| 9 | ? | ? |
| 35 | ? | ? |
| 85 | ? | ? |
| 500 | ? | ? |

<details><summary>Answers</summary>

9: warmup, 1e-3 (the peak). 35: cosine, progress 0.25, 0.000868. 85: cosine, progress 0.75, 0.000232. 500: past the end, 1e-4.
</details>

#### Questions

1. The log prints `lr 5.63e-04` at step 1,000. Which `lr_at` call is that?
   <details><summary>Answer</summary>`lr_at(999, tc)` = 5.633e-4. The log counts finished steps from 1; `lr_at` counts from 0.</details>
2. Why does decaying the learning rate help at the end, when the gradients are already small?
   <details><summary>Answer</summary>Each step uses a different random batch, so the gradient is noisy. A large step keeps bouncing the weights around the minimum by that noise; a smaller one averages it out and settles lower. The real run's val_loss fell from 3.4148 at step 3,000 to 3.3099 at step 4,700, while lr fell from 2.4e-4 to 6e-5.</details>

#### Further reading

- [PyTorch: `CosineAnnealingLR`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html): the same cosine formula, with its source (SGDR). ~4 min.
- [Adam (arXiv 1412.6980)](https://arxiv.org/abs/1412.6980): why each parameter's step is scaled by its own gradient history. Abstract, ~3 min.
- [Decoupled Weight Decay Regularization (arXiv 1711.05101)](https://arxiv.org/abs/1711.05101): the "W" in AdamW. Abstract, ~3 min.

---

## Step 5: one optimizer step over many micro-batches
### `train_step`

> **The big idea:** gradients add up across `.backward()` calls, so divide each micro-batch's loss by their count and the sum becomes the mean over the whole step.

**Before you start:** `.grad`, micro-batch, gradient accumulation and gradient norm (see the [glossary](#glossary)).

#### The problem

One step of the real run is 524,288 tokens. Its logits alone would be 524,288 × 50,257 float32 numbers: **105 GB**, before any activations or gradients. A micro-batch of 8 × 1,024 tokens has 1.6 GB of logits. So the step arrives as 64 micro-batches, and we want the same update one giant batch would give.

PyTorch helps: `.backward()` **adds** into `.grad`. On the test model, `wte.weight.grad` has norm 0.856 after one backward and 1.713 after a second on the same batch.

#### The obvious attempt

Call `.backward()` on each micro-batch's loss as it is. `test_accumulation_equals_one_big_batch` splits a 4-row batch into two halves:

```
whole batch:           loss 4.1372 = mean over 4 rows        grad norm 1.5500
two halves, each / 2:  4.1749 / 2 + 4.0996 / 2               grad norm 1.5500   same
two halves, as is:     4.1749 + 4.0996                       grad norm 3.1000   twice
```

```
AssertionError: 1.5499796867370605 != 3.099959135055542 within 4 places
```

Each loss is a *mean* over its own rows. Adding two means doubles the gradient; with 64 micro-batches it would be 64 times too big.

#### The fix

```python
def train_step(model, opt, micro_batches, lr, grad_clip, autocast=contextlib.nullcontext()):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    n = len(micro_batches)
    losses = []
    for x, y in micro_batches:
        with autocast:
            _, loss = model(x, y)
        (loss / n).backward()
        losses.append(loss.item())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return sum(losses) / n, float(norm)
```

```
zero_grad --> [fwd, (loss/64).backward()] x 64 --> grads = mean over 524,288 tokens
          --> clip_grad_norm_ (returns the norm BEFORE clipping) --> opt.step()
```

1. **`group["lr"] = lr`** for every parameter group. The scaffold's AdamW has two groups (matrices with weight decay, biases and LayerNorms without), and both must get the schedule's value.
2. **`opt.zero_grad`** clears the previous step's gradients. Without it, every step adds to the last: on the test model the reported grad norm at step 150 was 1.25 instead of 0.01, because it's the sum of all past gradients. No test catches this (see the maintainer notes), so it's the line to double-check.
3. **`(loss / n).backward()`** makes the accumulated gradient the mean over all micro-batches. `loss.item()` keeps the undivided loss for logging, so the returned loss is the plain mean.
4. **`clip_grad_norm_` between backward and step.** It joins every gradient into one vector, and if its length is over `grad_clip` it scales them all down together. It returns the length from *before* clipping: that's what we log. Clipping after `opt.step()` does nothing to this step: `test_clips_gradients` sees the weights move 1.55 instead of under 2e-6.
5. **`with autocast:` around the forward only.** On the GPU, matmuls run in bf16; the weights, gradients and optimizer state stay float32. `.backward()` stays outside.

<details><summary>Going deeper</summary>

- **Why the test uses SGD.** With plain SGD the update *is* `lr × gradient`, so equal updates prove equal gradients. Adam divides each gradient by its own running size, which would hide a constant factor like the missing `/ n`. In the real run, AdamW would partly hide it too, but the clip limit wouldn't: a 64× gradient is always over 1.0, so every step would be clipped.
- **`set_to_none=True`** frees the `.grad` tensors instead of filling them with zeros; the next `.backward()` creates them fresh.
</details>

> **Remember:** zero the gradients, divide each micro-batch loss by the count before `.backward()`, clip between backward and step, and return the norm from before clipping.

#### Trace it

A step has 3 micro-batches with losses 4.2, 3.9 and 4.5.

| quantity | value |
|---|---|
| what each `.backward()` is called on | ? |
| the returned loss | ? |
| the gradient if we forgot `/ n` | ? |
| tokens per real step (64 × 8 × 1,024) | ? |

<details><summary>Answers</summary>

`loss / 3` each: 1.4, 1.3, 1.5. Returned loss: (4.2 + 3.9 + 4.5) / 3 = 4.2. Without `/ n`: 3 × the right gradient. 524,288.
</details>

#### Questions

1. The real run's grad norm was 14.39 at step 1 with `grad_clip = 1.0`. How big was the update compared with an unclipped one?
   <details><summary>Answer</summary>All gradients were scaled by 1.0 / 14.39, so to 7% of their size before AdamW used them. (AdamW then rescales per parameter, so clipping mostly protects its running averages from one huge gradient.)</details>
2. Why log the norm from *before* clipping?
   <details><summary>Answer</summary>After clipping it would read 1.0 whenever clipping happened, hiding exactly the spikes we want to see. A rising pre-clip norm is the first sign a run is going unstable.</details>

#### Further reading

- [PyTorch: Zeroing out gradients](https://docs.pytorch.org/tutorials/recipes/recipes/zeroing_out_gradients.html): gradients accumulate across `.backward()` calls, and where to zero them. ~5 min.
- [PyTorch: `clip_grad_norm_`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html): the norm over all gradients as one vector, and the return value. ~3 min.
- [Let's reproduce GPT-2 (124M) (Andrej Karpathy, video)](https://www.youtube.com/watch?v=l8pRSuU81PU): this whole sprint in PyTorch on a GPU, including gradient accumulation and the schedule. Several hours; watch the training-loop parts.

---

## Step 6: export to Sprint 4's format
### `gpt2_tensors`

> **The big idea:** our module names are already GPT-2's names, so export is: to float32 NumPy, and transpose the four Linear weights per block from `(out, in)` to `(in, out)`.

**Before you start:** state_dict and safetensors (see the [glossary](#glossary)), and Step 1's weight layout.

#### The problem

Training ends with a PyTorch model. We want to run it with Sprint 4's NumPy code, the Sprint 5 KV cache, the server and quantization, which all load a folder like `sprint-04-gpt2/data/gpt2/`. Sprint 4 stores `c_attn.weight` as `(C, 3C)` and computes `x @ W`. PyTorch has `(3C, C)`.

#### The obvious attempt

**Export the state_dict as is.** The shape test lists `h.0.attn.c_attn.weight` as `(32, 96)` wanted, and Sprint 4 refuses to load it: `ValueError: h.0.attn.c_attn.weight: checkpoint has shape (96, 32), expected (32, 96)`.

**Fix only what the shape check complains about.** Transposing just the non-square weights passes the shape tests. But `attn.c_proj.weight` is `(C, C)`, so leaving it untransposed raises no error, and Sprint 4 computes with the wrong matrix: logits off by up to **0.83** when they're only about 1.0 in size. `test_same_logits` fails.

**`reshape` instead of `.T`.** Same shape, scrambled numbers: logits off by 1.21. As in every sprint, `reshape` re-reads memory in order; `.T` actually swaps rows and columns.

#### The fix

```python
def gpt2_tensors(model):
    out = {}
    for name, tensor in model.state_dict().items():
        a = tensor.detach().float().cpu().numpy()
        if name.endswith(LINEAR_WEIGHTS):
            a = np.ascontiguousarray(a.T)
        out[name] = a
    return out
```

```
state_dict name             torch shape     ->  exported (GPT-2) shape
h.0.attn.c_attn.weight      (2304, 768)     .T  (768, 2304)
h.0.attn.c_proj.weight      (768, 768)      .T  (768, 768)    square: no error if missed
h.0.mlp.c_fc.weight         (3072, 768)     .T  (768, 3072)
h.0.mlp.c_proj.weight       (768, 3072)     .T  (3072, 768)
h.0.attn.c_attn.bias        (2304,)             (2304,)
wte.weight                  (50257, 768)        (50257, 768)  rows are tokens either way
```

1. **`model.state_dict()`** gives every parameter under GPT-2's names (`wte.weight`, `h.0.ln_1.bias`, …), because the scaffold named its modules that way: 28 tensors in the 2-layer test model, exactly Sprint 4's `expected_shapes`.
2. **`.detach().float().cpu().numpy()`**: off the autograd graph, to float32 (if it was trained in another dtype), off the GPU, into NumPy.
3. **`name.endswith(LINEAR_WEIGHTS)`** picks the four `nn.Linear` weights per block. Embeddings are `nn.Embedding`, which already stores one row per token, like GPT-2. Biases and LayerNorms are 1-D.
4. **`np.ascontiguousarray(a.T)`** swaps to `(in, out)` and copies into row order. `.T` alone is a view whose bytes are still in the old order. Sprint 4's writer happens to copy into row order itself, so the tests pass either way, but any writer that dumps raw memory would save the untransposed bytes.

`export_dir` (scaffold) writes `config.json`, uses Sprint 4's own `safetensors.save`, and copies GPT-2's `vocab.json` and `merges.txt`. On the test model, Sprint 4's `GPT2.forward` matches our PyTorch logits to 3.0e-7 (the test allows 2e-4).

<details><summary>Going deeper</summary>

- **On CPU, the untransposed arrays share memory with the model.** `.float()` and `.cpu()` return the same tensor when nothing changes, and `.numpy()` is a view, so `out["wte.weight"]` *is* the model's embedding. Exporting a model that keeps training would change the exported dict. `export_now.py` loads a checkpoint into a fresh model, so it's safe. (On the GPU, `.cpu()` makes a copy.)
</details>

> **Remember:** names already match; transpose exactly the four Linear weights per block, including the square one; copy them to row order; everything else goes as is.

#### Trace it

For C = 768, which entries get `.T`, and what's the exported shape?

| name | `.T`? | exported shape |
|---|---|---|
| `h.3.mlp.c_proj.weight` | ? | ? |
| `h.3.mlp.c_proj.bias` | ? | ? |
| `wpe.weight` | ? | ? |
| `h.11.attn.c_proj.weight` | ? | ? |

<details><summary>Answers</summary>

Yes, (3072, 768) · no, (768,) · no, (1024, 768) · yes, (768, 768): same shape before and after, which is why it's the one to watch.
</details>

#### Questions

1. Why is `TestSprint4RunsIt` the acceptance test for the whole sprint, not just for export?
   <details><summary>Answer</summary>It compares our PyTorch forward pass with Sprint 4's independent NumPy one. A missing `ln_f`, missing position embeddings, the wrong GELU or a wrong transpose all make them disagree. Missing `wpe` and missing `ln_f` both pass every test in `test_model.py` and fail this one.</details>
2. If you exported with `bf16` weights (2 bytes) to halve the file, what else would have to know?
   <details><summary>Answer</summary>The file header records each tensor's dtype, so the loader must read BF16 and convert. Sprint 4's `save` already has a `bf16=` option that truncates float32 to bfloat16.</details>

#### Further reading

- [Hugging Face: Safetensors](https://huggingface.co/docs/safetensors/index): the format, and why it replaced pickle for weights. ~5 min.

---

## Step 7: the real run

> **The big idea:** with the pieces tested, the run is mostly waiting, and reading the log tells you whether it's healthy.

`make smoke` (2 minutes, tiny model) proves data, checkpoint, eval and export work. `make train` starts the real run (`caffeinate` keeps the Mac awake; Ctrl-C saves, re-running resumes). Its settings, from `runs/fineweb-124m/config.json`: 124M parameters, context 1,024, 524,288 tokens per step (64 × 8 × 1,024), 4,769 steps, peak lr 6e-4 with 238 warmup steps, bf16 autocast, eval every 100 steps.

From `runs/fineweb-124m/train.log` (started 2026-12-01 20:38, finished 2026-12-08):

| step | train loss | val_loss | lr | grad norm | sample after "The capital of France is" |
|---|---|---|---|---|---|
| 1 | 10.9989 | | 2.52e-6 | 14.39 | |
| 100 | 6.5299 | 6.6114 | 2.52e-4 | 0.86 | "to be used to the water or many of social." |
| 300 | 5.4054 | 5.4771 | 6.00e-4 | 0.58 | "the first day the day of its first day." |
| 1,000 | 3.8612 | 3.9289 | 5.63e-4 | 0.39 | "located in the city of Saint-Jaz." |
| 2,000 | 3.5214 | 3.5610 | 4.23e-4 | 0.30 | "the Bau-Nehém." |
| 3,000 | 3.3844 | 3.4148 | 2.39e-4 | 0.28 | "located in the southeast of France, on the coast of the Mediterranean Sea" |
| 4,000 | 3.2977 | 3.3359 | 9.76e-5 | 0.26 | |
| 4,700 | | 3.3099 | | | "located in the region of Antwerp." |
| 4,769 (end) | 3.2528 | 3.3090 | 6.00e-5 | 0.26 | "the largest and most popular tourist destination with over 5,000 residents." |

**What it tells you:**
- **The loss falls in two phases.** From 11.0 to 3.9 in the first 1,000 steps (word frequencies, then grammar), then only 0.6 more over the next 3,700.
- **val_loss tracks train loss** (within 0.08 at every step in the table): no overfitting. The model sees each token about once.
- **The grad norm settles.** After step 300 the largest logged value is 0.94 (step 546), and it drifts down to 0.26. No spikes, no restarts: the log has one start line and no "resumed".
- **The samples** go from word salad to fluent, on-topic, and wrong. At 124M parameters and 2.5B tokens, the model learns how text about France reads, not facts about France.

> **Remember:** loss starts at about `ln V`, falls fast and then slowly; val_loss should track it; the grad norm should settle well under the clip limit. That's a healthy run.

#### Questions

1. When would you stop the run early?
   <details><summary>Answer</summary>If val_loss climbs while train loss falls (memorizing, not learning), if the grad norm keeps spiking far above its usual value, or if the loss becomes `nan` (the loop stops itself on a non-finite loss and you resume from the last checkpoint).</details>
2. The nanoGPT speedrun aims for a validation loss of 3.28 on FineWeb. Is 3.31 on FineWeb-Edu better or worse?
   <details><summary>Answer</summary>You can't tell: the two datasets have different text, so the same model scores differently on each. That's why `make bpb` compares models on the same held-out text, in bits per byte.</details>

#### Further reading

- [llm.c: Reproducing GPT-2 (124M) in 90 minutes for $20](https://github.com/karpathy/llm.c/discussions/481): the same model on 10B FineWeb tokens on 8 A100s, with its loss curves. ~10 min.

---

## Running the benchmarks

The real training run was using the GPU while this guide was written, so nothing below was re-run: the numbers are quoted from the README and the logs.

### `make speed`

Trains a few steps of the 124M model on random tokens, batch 8 × 1,024, in bf16 and fp32, and prints tokens/sec and the days per 2.5B tokens. The README records, on the M4 Pro GPU:

```
bf16  ~4,370 tokens/s   2.5B tokens: ~6.6 days
fp32  ~4,170 tokens/s
```

- **Tokens/sec** depends on the machine (and on whether attention is the fused version). Compare bf16 to fp32 within one run, not across machines.
- **The real run agrees:** its log's tok/s column averages 4,375 over 4,710 steps, and those steps took 6 days 13 hours.

**What this tells you:** bf16 gives only about 5% here, so on this Mac the run is a week either way.

### `make smoke`

The tiny model (3.3M parameters, context 128) for 123 steps of 32,768 tokens. From `runs/smoke/train.log` (2026-12-01):

```
step 1/123 | loss 10.8390 | lr 5.00e-04 | grad 0.91 | 28,849 tok/s | 0.8% | eta 0h 2m
step 123/123 | loss 7.1171 | lr 3.00e-04 | grad 0.22 | 50,834 tok/s | 100.0% | eta 0h 0m
eval step 123 | val_loss 7.1543
saved step 123
done: exported to .../runs/smoke/export
```

Columns: mean micro-batch loss, `lr_at(step - 1)`, grad norm before clipping, tokens/sec for that step, progress, time left. The samples are still noise at this size; the point is that every stage ran.

**What this tells you:** the plumbing works end to end before you commit a week.

### `make bpb`

Runs the exported model and OpenAI's GPT-2 through Sprint 4's NumPy code on the same text, in bits per byte. Measured 2026-12-09 on the finished model (the FineWeb-Edu row uses the same `bpb()` on the first 32,768 ids of `val.bin`):

| Eval text | Yours (fineweb-124m) | OpenAI GPT-2 small |
|---|---|---|
| FineWeb-Edu held-out (`val.bin`) | 0.995 | 0.991 |
| WikiText-103 (`make bpb`) | 1.250 | 1.103 |

**What this tells you:** same architecture, same size, about 40× less data, and the two models tie on the kind of text yours trained on. On Wikipedia yours is 13% worse: OpenAI's WebText is broader than FineWeb-Edu's educational pages. The gap is the data, not the code. (Your best Sprint 3 model scored 1.253 on WikiText; it was tuned on that text, this model never saw it.)

#### Questions

1. The smoke run's first step logged 28,849 tok/s and its last 50,834. Why is the first step slow, and what does `speed.py` do about it?
   <details><summary>Answer</summary>The first steps pay one-time GPU costs (setting up kernels and memory). The log's tok/s is measured per step, so only step 1 shows it: step 2 already logged 49,440. `speed.py` runs 2 untimed steps before it starts the clock for the same reason.</details>
2. Why compare models in bits per byte rather than by the val_loss in the log?
   <details><summary>Answer</summary>val_loss is in nats per token on FineWeb-Edu; another model may use another tokenizer or be evaluated on other text. Bits per byte on one fixed text doesn't depend on the tokenizer, so any two models compare directly.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `MLP.forward`

| Step | Purpose | Without it |
|---|---|---|
| `self.c_fc(x)` | `x @ W.T + b` over the last axis | `x @ weight`: `mat1 and mat2 shapes cannot be multiplied (10x32 and 128x32)` |
| `approximate="tanh"` | Sprint 4's GELU | `test_matches_by_hand`: relative difference 0.0108 |

### `CausalSelfAttention.forward`

| Step | Purpose | Without it |
|---|---|---|
| `view(B, T, H, D).transpose(1, 2)` | heads cut from the last axis | `reshape(B, H, T, D)`: heads mix positions, relative difference 496 |
| `/ math.sqrt(D)` | unit-size scores | top weight 81% vs 11% on random D = 64 (no test fails) |
| mask with `-inf` | no looking ahead | `test_causal` fails |
| `.contiguous()` | row order before `view` | `RuntimeError: view size is not compatible ...` |

### `Block.forward` / `GPT.forward`

| Step | Purpose | Without it |
|---|---|---|
| `x + f(ln(x))` | pre-norm residual | post-norm: `test_residuals` relative difference 56.7 |
| `+ self.wpe(pos)`, `ln_f` | positions, final normalization | only the Sprint 4 acceptance test fails |
| `reshape(-1, V)`, `reshape(-1)` | `(N, V)` and `(N,)` for cross-entropy | `Expected target size [4, 64], got [4, 16]` |

### `lr_at`

| Step | Purpose | Without it |
|---|---|---|
| `(step + 1) / warmup` | step 0 already moves | `lr_at(0) = 0.0` |
| `min_lr` floor | end at 10% of peak | halfway lr 5e-4 instead of 5.5e-4 |
| `step >= total_steps` clamp | stay at the floor | back to the peak 1e-3 at step 210 |

### `train_step`

| Step | Purpose | Without it |
|---|---|---|
| `zero_grad` | start each step from zero | grad norm 1.25 instead of 0.01 after 150 steps (no test fails) |
| `loss / n` | mean over micro-batches | grad norm 3.10 instead of 1.55 for 2 halves |
| clip before `opt.step()` | limit this step | weights move 1.55 instead of < 2e-6 |

### `gpt2_tensors`

| Step | Purpose | Without it |
|---|---|---|
| `.T` on the 4 Linear weights | `(out, in)` → `(in, out)` | Sprint 4: `checkpoint has shape (96, 32), expected (32, 96)` |
| including the square `attn.c_proj` | correct math | logits off by 0.83, no shape error |
| `.T`, not `reshape` | real transpose | logits off by 1.21 |

---

## Notes on the scaffold (for the maintainer)

- **No test catches a missing `opt.zero_grad`.** All five `TestTrainStep` tests pass without it; `test_overfits_one_batch` still reaches loss 0.037 (limit 0.5) while the reported grad norm grows to 1.25 (0.01 with zeroing). A test running two steps and comparing the second step's norm with a fresh model's would catch it.
- **No test catches a missing `/ math.sqrt(D)`.** All four `TestAttention` tests pass without the scale (the position-0 test can't see it, since softmax of one score is 1). It would show up in `TestSprint4RunsIt`.
- **`test_positions_matter` passes on float noise.** With `wpe` removed, logits at positions 1 and 3 of `[5, 5, 5, 5]` differ by 1.2e-7, and `torch.allclose` (atol 1e-8) calls that different. With `wpe` they differ by 0.33. Missing `wpe` and missing `ln_f` pass every test in `test_model.py`; only `test_export.py` catches them. An explicit `atol=1e-4` in the positions test would fix the first.
- **`targets.view(-1)` (the `GPT.forward` docstring) crashes on CPU-only machines.** `TokenShards.batch` returns `y = buf[:, 1:]`, a non-contiguous slice; `.to("mps")` copies it, but `.to("cpu")` doesn't, and `targets.view(-1)` raises `RuntimeError: view size is not compatible ...`. The guide uses `reshape`. Either the docstring or `data.py` (`.contiguous()`) should change.
- **`gpt2_tensors`' docstring overstates `np.ascontiguousarray`.** Without it all 6 export tests pass, because Sprint 4's `safetensors.save` does `np.array(..., order="C")`. It's good insurance, not a requirement.
- **On CPU, `gpt2_tensors` returns arrays that share memory with the model** for every non-transposed tensor (`np.shares_memory` is True for `wte.weight`).
- **`TrainConfig.total_steps` defaults to 4,768**, but 2.5B / 524,288 = 4,768.4 and `pretrain.py` uses `ceil`: the real run has 4,769. Likewise `warmup_steps` defaults to 250, but the run computes 238 (5%). Only the docs differ; the run is consistent.
- **`src/model.py` has the unfused attention**, yet the old guide quoted "~4,400 with the fused attention", close to the README's ~4,370 and the run's 4,375 average. Re-run `make speed` with each version after the run.

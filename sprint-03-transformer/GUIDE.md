# Sprint 03 guide: a transformer, built from first principles

A transformer reads the tokens so far and guesses the next one. In this sprint we build one on top of the Sprint 2 `Value` engine, one number at a time: softmax, attention, layer norm, a full block, a loss, a training loop and a sampler. Then we follow the same model as it moves to NumPy, gets five training fixes (v2) and a better tokenizer (v3), and ends at 1.253 bits per byte on the full WikiText-103.

Every number in this guide comes from running the code on the owner's Mac (Python 3.12 and NumPy from the repo's `.venv`) on 2026-12-08, or from the run logs under `runs/`. A long pretraining job from another sprint was running at the same time, so the timings here are labelled. The code under "The fix" passes all 88 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 0](#step-0-an-engine-that-can-finish-a-backward-pass) · [Step 1](#step-1-softmax-and-gelu) · [Step 2](#step-2-one-attention-head) · [Step 3](#step-3-many-heads-layer-norm-and-the-feed-forward-network) · [Step 4](#step-4-the-block-two-residual-adds) · [Step 5](#step-5-the-model-embeddings-loss-and-sampling) · [Step 6](#step-6-training-it) · [Step 7](#step-7-v2-five-fixes-to-the-training-setup) · [Step 8](#step-8-v3-the-tokenizer-grid) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **token** | One unit of text the model reads. Here, in the core sprint, one character. | `"F"` → id 15 |
| **vocab** | The set of possible tokens. | 58 characters in `data/corpus.txt` |
| **logits** | The model's raw scores, one per vocab entry, before softmax. | 58 numbers per position |
| **softmax** | Turns a list of scores into positive weights that sum to 1. | `[1, 2, 3]` → `[0.09, 0.245, 0.665]` |
| **graph** | Every `Value` the forward pass made, linked to the `Value`s it was made from. | the test model's loss: 13,398 nodes |
| **backward pass** | Walk the graph from the loss back to the weights, filling in each `.grad`. | |
| **topological order** | An order where every node comes after all the nodes it was made from. | `x`, then `x*2`, then `x*2 + 1` |
| **query / key / value (Q, K, V)** | Three small vectors each position makes from its own vector: what it looks for, what it offers, what it passes on. | head size 2: `q = [0.5, -0.5]` |
| **head** | One attention unit with its own Q, K, V weights. | 2 heads of size 8 at d_model 16 |
| **causal mask** | Position `t` may only look at positions `0..t`, never ahead. | |
| **d_model** | The width of every token's vector inside the model. | 16 (default), 512 (v3) |
| **residual add** | `x + sublayer(x)`: the sublayer adds a change to its input instead of replacing it. | |
| **layer norm** | Rescale one vector to mean 0 and variance 1, then apply learned scale and shift. | `[1,2,3,4]` → `[-1.34, -0.45, 0.45, 1.34]` |
| **cross-entropy (loss)** | `-ln p(the true next token)`, averaged over positions. Lower is better. | random guess over 58: ln 58 = 4.06 |
| **nats / bits** | Units of loss: natural log gives nats, log base 2 gives bits. bits = nats / ln 2. | 4.06 nats = 5.86 bits |
| **bits per byte (bpb)** | Total loss in bits divided by the number of bytes of text it covered. It doesn't depend on the tokenizer. | best v3 model: 1.439 |
| **SGD step** | `p.data -= lr * p.grad` for every weight. | lr 0.05 |
| **learning rate (lr)** | How far one step moves the weights. | 0.05 (scalar), 1e-3 (v2 with Adam) |
| **held-out (validation) set** | Text the model never trains on, used only to measure it. | last 1% of the tokens in v2/v3 |
| **epoch** | One pass over the training text. | |

---

## The big picture

A language model is a function from "the text so far" to "a probability for each possible next token". Everything in this sprint is either a piece of that function or the loop that tunes it.

```
 ids     [15, 40, 49, 50]                       "Firs"
  |  token embedding + position embedding        4 vectors of d_model
  v
 +------------------- Block (x n_layer) -------------------+
 |  x = x + MultiHeadAttention(LayerNorm(x))   <- mixes positions
 |  x = x + FeedForward(LayerNorm(x))          <- thinks per position
 +---------------------------------------------------------+
  |  LayerNorm, then lm_head
  v
 logits   4 rows x 58                         row t scores token t+1
  |  softmax, -ln p(true next), mean
  v
 loss     4.1906 for the test model, at random init
```

The stakes, in numbers. The default model has **5,354 weights** (d_model 16, 1 block, 8-token context). On the scalar engine one training step takes ~0.9 s here. The NumPy engine (AI-written, so we read it rather than build it) runs the same model about 1,300× faster, which is what made WikiText-103 possible. There, fixing the training setup (v2) took the 26M-weight model from 2.756 to 1.742 bpb and from 80 hours to 10. A bigger tokenizer (v3) then took the best model to 1.439, and 1.253 on the full dataset.

| Step | What we write | Tests |
|---|---|---|
| 0 | `Value.exp`, `Value.log`, `Value.backward` | `TestExpLog`, and `test_training_loss_decreases` must finish |
| 1 | `softmax`, `gelu` | `TestSoftmax`, `TestGelu` |
| 2 | `CausalSelfAttention` | `TestAttention` |
| 3 | `MultiHeadAttention`, `LayerNorm`, `FeedForward` | `TestMultiHead`, `TestLayerNorm`, `TestFeedForward` |
| 4 | `Block` | `TestBlock` |
| 5 | `Embedding`, `Transformer` (`__call__`, `loss`, `generate`) | `TestEmbedding`, `TestTransformer` |
| 6 | (nothing new: train it) | `make train` |
| 7 | (read: the v2 fixes in `src/numpy_v2/`) | `tests/test_numpy_v2.py` |
| 8 | (read: the v3 grid results) | `runs/v3/`, `reports/` |

Steps 0–5 are in `tests/test_transformer.py`. The NumPy rewrite (`src/numpy/`) is checked against the scalar engine by `tests/test_numpy_transformer.py` (`TestCrossEngine`): same seed, same weights, same loss and gradients.

---

## Step 0: an engine that can finish a backward pass
### `Value.exp` / `Value.log` / `Value.backward`

> **The big idea:** a transformer's graph reuses nodes everywhere, so the backward pass must visit each node once, not once per path.

**Before you start:** [graph, backward pass, topological order](#glossary). This is Sprint 2's engine, frozen in `src/scalar/engine.py`.

#### The problem

Two things are missing. Cross-entropy needs `exp` and `log`, and the engine only has `tanh` and `relu`. The bigger problem is that the README measured a backward pass on the default model that **did not finish in 4 minutes**, while the forward pass took under a second.

Why only now? In an MLP, each weight feeds one neuron. In attention, every key is compared with every later query, so one node's output is used again and again. The test model's loss graph has 13,398 nodes and 21,377 edges.

```
          x                    the same node x
        /   \                  feeds two nodes...
     x*2     x*3
        \   /                  ...which meet again.
        sum                    2 paths from sum down to x
```

Stack 20 of those diamonds and there are 2^20 = 1,048,576 paths from the top down to `x`.

#### The obvious attempt

Walk the graph with a stack and no memory of where we've been:

```python
# not-solution: no visited set
stack, visits = [loss], 0
while stack:
    node = stack.pop()
    visits += 1
    stack.extend(node._prev)
```

This visits a node once per *path* to it. On the 20-diamond chain it visits `x` 1,048,576 times (6,291,451 visits in all, for a graph of 101 nodes). On the test model (4 tokens, d_model 8) we counted the paths instead of walking them: **29,946,597,985,313,295 visits**. Our loop does 2 million visits in 0.20 s, so that's about 95 years. For the default model it's 7.6 × 10^20.

#### The fix

```python
# inside class Value
def exp(self):
    y = math.exp(self.data)
    out = Value(y, (self,), "exp")

    def _backward():
        self.grad += y * out.grad        # d/dx e^x = e^x
    out._backward = _backward
    return out

def log(self):
    out = Value(math.log(self.data), (self,), "log")

    def _backward():
        self.grad += out.grad / self.data   # d/dx ln x = 1/x
    out._backward = _backward
    return out

def backward(self):
    topo, visited = [], set()
    stack = [(self, False)]
    while stack:
        node, children_done = stack.pop()
        if children_done:
            topo.append(node)            # all its inputs are already in topo
        elif node not in visited:
            visited.add(node)
            node.grad = 0.0
            stack.append((node, True))   # come back after the children
            stack.extend((child, False) for child in node._prev)
    self.grad = 1.0
    for node in reversed(topo):          # loss first, weights last
        node._backward()
```

1. **`visited`** is the whole fix. Each node goes into `topo` once, so the work is the size of the graph (13,398 nodes), not the number of paths. One step on the test model now takes milliseconds.
2. **`(node, True)` is pushed before the children.** It's popped only after every child above it is finished, so a node always lands in `topo` after its inputs. Reversed, that's the order the chain rule needs: a node's `.grad` is complete before it passes it on.
3. **A stack, not recursion.** The default model's graph is 365 nodes deep; bigger graphs pass Python's recursion limit of 1,000.
4. **`+=` in `_backward`.** A node used twice gets gradient from both uses. With `=` instead, `x.exp() + x` gives `x.grad = 2.718` when the answer is `e + 1 = 3.718`. The tests don't catch this (see the maintainer notes).
5. **`exp` reuses `y`.** e^x is its own derivative, so the forward result is the local gradient.

<details><summary>Going deeper</summary>

- `node.grad = 0.0` during the sort zeroes every gradient in the graph before the sweep, weights included. That makes `model.zero_grad()` redundant *for this engine*: the acceptance test's loss curve is identical with and without it. In NumPy v2 and in PyTorch, gradients do accumulate across backward calls, so keep the habit.
</details>

> **Remember:** `exp` and `log` follow the `tanh` pattern: a forward value and a `+=` local derivative. The backward pass sorts the graph once, with a visited set, then runs each node's `_backward` from the loss down.

#### Trace it

A chain of `n` diamonds (`top = top*2 + top*3`). How many times does the naive walk visit `x`, and what is `x.grad`?

| n | visits of `x` (naive) | `x.grad` |
|---|---|---|
| 1 | 2 | 5 |
| 2 | ? | ? |
| 3 | ? | ? |
| 10 | ? | ? |

<details><summary>Answers</summary>

- n = 2: 4 visits, grad 25.
- n = 3: 8 visits, grad 125.
- n = 10: 1,024 visits, grad 9,765,625 (5^10).

The visits double and the gradient multiplies by 5 per diamond. With the visited set, `x` is visited once whatever `n` is.
</details>

#### Questions

1. The forward pass on the default model takes under a second, but the naive backward would take longer than the age of the universe. Why doesn't the forward pass have the same problem?
   <details><summary>Answer</summary>The forward pass computes each node once, when it's created, and stores the result in `.data`. Later uses read the stored number. The naive backward has no stored "already done", so it re-walks every path.</details>
2. `test_exp_grad` and `test_log_grad` pass with `self.grad = ...` instead of `+=`. Why?
   <details><summary>Answer</summary>In those tests `x` is used exactly once, so there's only one contribution to add. The bug shows only when a node feeds two places, like `x.exp() + x`.</details>
3. Why does every `_backward` run only after all of its node's users have run?
   <details><summary>Answer</summary>Because `topo` lists each node after its inputs, and we walk it reversed. A node's users were made from it, so they come later in `topo` and earlier in the reversed walk.</details>

#### Further reading

- [Topological sorting (Wikipedia)](https://en.wikipedia.org/wiki/Topological_sorting): the "Depth-first search" section shows the same visit-once-then-append-on-finish algorithm. ~10 min.
- [Python `math` module](https://docs.python.org/3/library/math.html): `exp` and `log`, and the note at the bottom on when they raise `OverflowError` and `ValueError`. ~5 min.

---

## Step 1: softmax and GELU
### `softmax` / `gelu`

> **The big idea:** softmax turns any scores into weights that sum to 1, as long as we keep `exp` from overflowing. GELU is a smooth ReLU.

**Before you start:** [softmax, logits](#glossary). Step 0's `exp`.

#### The problem

Attention needs weights for "how much to listen to each earlier token", and the loss needs probabilities over 58 characters. Both come from scores that can be any real number. Softmax makes them positive (`exp`) and makes them sum to 1 (divide by the total).

The feed-forward network needs a nonlinearity. Without one, two linear layers in a row are just one linear layer.

#### The obvious attempt

Exponentiate and divide:

```python
# not-solution: no max subtraction
def softmax(xs):
    exps = [v.exp() for v in xs]
    total = sum(exps)
    return [e / total for e in exps]
```

On `[1, 2, 3]` it's right: `[0.090031, 0.244728, 0.665241]`. On `test_no_overflow_on_large_inputs`, `[1000, 1001]`:

```
OverflowError: math range error
```

`math.exp(1000)` is larger than the largest float (about 1.8 × 10^308).

For the activation, the obvious choice is ReLU. `TestGelu.test_known_values` fails at once: ReLU(-1) = 0.0, the test wants -0.158808.

#### The fix

```python
def softmax(xs):
    m = max(v.data for v in xs)              # a plain float, not part of the graph
    exps = [(v - m).exp() for v in xs]
    total = sum(exps, Value(0.0))
    return [e / total for e in exps]


def gelu(x):
    return 0.5 * x * (1 + (math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)).tanh())
```

1. **Subtract the max first.** Every shifted score is ≤ 0, so every `exp` is between 0 and 1. The weights don't change, because the same factor `e^-m` cancels between the top and the bottom. `[1000, 1001]` becomes `[-1, 0]` → `[0.268941, 0.731059]`.
2. **`m` is a plain float.** Using the `Value` itself works too (the owner's version does), but it adds graph nodes for no gain: shifting all scores by the same amount has zero effect on the output, so its gradient is zero anyway.
3. **`sum(exps, Value(0.0))`.** Python's `sum` starts at `0`; starting with a `Value` keeps every step a `Value + Value`.
4. **The division shares the total.** Every output depends on every input through `total`. Raise one score and the others' weights go down. The engine gets this for free from `/`.
5. **GELU is written with ops we already have** (`*`, `+`, `**`, `tanh`), so it needs no new backward rule. Plain numbers on the left (`0.5 * x`, `1 + ...`) work through `__rmul__` and `__radd__`.

How GELU differs from ReLU, from a run:

```
x        -3       -1      -0.5     0      0.5     1       3
gelu   -0.0036  -0.1588  -0.1543  0.0    0.3457  0.8412  2.9964
grad   -0.0116  -0.0830   0.1326  0.5    0.8674  1.0830  1.0116
relu    0.0      0.0      0.0     0.0    0.5     1.0     3.0
grad    0        0        0       0      1.0     1.0     1.0
```

For large `|x|` they agree. Near zero, GELU still passes a gradient for negative inputs, where ReLU passes exactly 0.

> **Remember:** subtract the max before `exp`; it changes nothing but the overflow. GELU is ReLU with a smooth knee, built from ops the engine already has.

#### Trace it

| scores | shifted | exps | total | softmax |
|---|---|---|---|---|
| `[1, 2, 3]` | `[-2, -1, 0]` | `[0.1353, 0.3679, 1.0]` | 1.5032 | `[0.09, 0.2447, 0.6652]` |
| `[2, 2, 0]` | ? | ? | ? | ? |

<details><summary>Answers</summary>

Shifted `[0, 0, -2]`, exps `[1.0, 1.0, 0.1353]`, total 2.1353, softmax `[0.4683, 0.4683, 0.0634]`. Equal scores get equal weights.
</details>

#### Questions

1. Why does adding 1000 to every score not change the softmax?
   <details><summary>Answer</summary>Each exp gets multiplied by e^1000, top and bottom, and it cancels. That's also why subtracting the max is safe.</details>
2. What's `gelu(0)`, and what's its slope there?
   <details><summary>Answer</summary>0, with slope 0.5 (from the run above). ReLU's slope jumps from 0 to 1 at 0.</details>

#### Further reading

- [Softmax function (Wikipedia)](https://en.wikipedia.org/wiki/Softmax_function): the "Numerical algorithms" section on subtracting the maximum. ~10 min.
- [Gaussian Error Linear Units (arXiv 1606.08415)](https://arxiv.org/abs/1606.08415): the GELU paper; the abstract and the tanh approximation. ~5 min.

---

## Step 2: one attention head
### `CausalSelfAttention`

> **The big idea:** each position scores every earlier position by "does what I'm looking for match what you offer?", turns the scores into weights, and takes a weighted average of what they say.

**Before you start:** [query / key / value, causal mask](#glossary). Step 1's `softmax`.

#### The problem

To guess the character after `"Firs"`, the model must use the earlier characters. But which ones matter changes with the text. A fixed rule ("average the last 3") can't adapt. Attention lets each position compute its own weights over the past, from the data.

Each position makes three vectors from its own vector with three linear layers:

- **query** `q = Wq·x`: what am I looking for?
- **key** `k = Wk·x`: what do I offer?
- **value** `v = Wv·x`: what do I pass on if chosen?

The README's two-token example, with fixed weights (the same case as `test_fixed_weights_expected_output`):

```
            q              k                v
token 0   [0.5, -0.5]    [0.25, 0.75]     [0.1, 0.3]
token 1   [0.25, -0.25]  [0.125, 0.375]   [0.05, 0.15]

scores = q_t . k_s / sqrt(2)        s=0       s=1
              t=0                 -0.1768    (masked)
              t=1                 -0.0884    -0.0442

weights (softmax of each row)     t=0: [1.0]
                                  t=1: [0.4890, 0.5110]

out_0 = 1.0 * v_0                          = [0.1, 0.3]
out_1 = 0.4890 * v_0 + 0.5110 * v_1        = [0.074448, 0.223343]
```

#### The obvious attempt

Two things are easy to leave out.

**No mask.** Let every position look at every position. On the fixed example, token 0's output becomes `[0.073896, 0.221688]` instead of `[0.1, 0.3]`: it peeked at token 1. `test_causal_mask` changes the last token to `[9, 9, 9, 9]` and checks that token 0's output stays put. Without the mask it jumps from `[-0.234291, -0.601209]` to `[13.700696, 15.792816]`. When generating there *is* no next token yet, so a model trained to peek learns to rely on something it won't have.

**No `1/sqrt(head_dim)`.** On the fixed example, token 1 gives `[0.074219, 0.222657]`, and the test (tolerance 1e-5) fails. The real damage is at larger head sizes. With random unit-size `q` and keys, the spread of the scores grows like √d:

```
head size   score std (no scale)   top weight   score std (scaled)   top weight
    16             2.54               0.368            0.63             0.208
    64             7.80               1.000            0.98             0.516
   256            14.51               0.975            0.91             0.277
```

At size 64 without the scale, softmax puts all its weight on one token, its gradient is almost zero, and the head stops learning.

#### The fix

```python
def _dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Value(0.0))


def _vec_add(a, b):
    return [x + y for x, y in zip(a, b)]
```

```python
# inside class CausalSelfAttention
def __call__(self, x):
    qs = [self.Wq(row) for row in x]
    ks = [self.Wk(row) for row in x]
    vs = [self.Wv(row) for row in x]
    scale = 1 / math.sqrt(self.head_dim)
    out = []
    for t in range(len(x)):
        scores = [_dot(qs[t], ks[s]) * scale for s in range(t + 1)]   # only 0..t
        weights = softmax(scores)
        out.append([sum((weights[s] * vs[s][d] for s in range(t + 1)), Value(0.0))
                    for d in range(self.head_dim)])
    return out
```

1. **Project every row once.** `Wq`, `Wk`, `Wv` are `Layer(d_model, head_dim, nonlin=False)` from Sprint 2: plain weighted sums. Each key and value is reused by every later position, which is exactly the node sharing Step 0 had to handle.
2. **`range(t + 1)` is the causal mask.** We never compute scores for positions after `t`. The NumPy version computes the full T×T grid and adds -1e9 above the diagonal instead; `exp(-1e9)` is 0, so the result is the same.
3. **`* scale`** keeps the scores' spread near 1 whatever the head size, so softmax stays soft and passes gradient.
4. **The output is a weighted average of values,** one number per head dimension `d`. Because the weights sum to 1, the output stays on the same scale as the values.

<details><summary>Going deeper</summary>

The owner's version calls `Wk(x[j])` and `Wv(x[j])` inside the loop over `t`, so a row's key and value are rebuilt once for every later position: 36 projections each for 8 tokens instead of 8. The outputs are the same; the graph and the forward time are bigger.
</details>

> **Remember:** score = query · key / √head_dim, only for positions 0..t; softmax the scores; average the values with those weights. The mask stops peeking, the scale stops saturation.

#### Trace it

Same weights. Token 1 is now `[0, 0, 2, 0]`, so its `q = [1.0, -1.0]`, `k = [0.5, 1.5]`, `v = [0.2, 0.6]`. Token 0 is unchanged.

| | value |
|---|---|
| score t=1, s=0 | ? |
| score t=1, s=1 | ? |
| weights | ? |
| out_1 | ? |

<details><summary>Answers</summary>

- s=0: (1.0×0.25 + (-1.0)×0.75) / √2 = -0.5 / 1.4142 = -0.3536.
- s=1: (1.0×0.5 + (-1.0)×1.5) / √2 = -1.0 / 1.4142 = -0.7071.
- softmax([-0.3536, -0.7071]) = [0.5875, 0.4125].
- out_1 = 0.5875×[0.1, 0.3] + 0.4125×[0.2, 0.6] = [0.1413, 0.4238].
</details>

#### Questions

1. Token 0's output is always exactly its own value vector. Why?
   <details><summary>Answer</summary>It can see only itself, and softmax of a single score is 1.0, whatever the score.</details>
2. Why do the queries and keys need *different* weights? What if `Wq = Wk`?
   <details><summary>Answer</summary>Then score(t, s) = score(s, t), and a token's score with itself, q·q, can never be negative. Separate weights let "what I look for" differ from "what I offer": a vowel can look for the consonant before it.</details>
3. With the scale, how big is the score spread at head size 64 in the table above? Without?
   <details><summary>Answer</summary>0.98 with the scale, 7.80 without (√64 = 8 times bigger).</details>

#### Further reading

- [Attention in transformers, step-by-step (3Blue1Brown)](https://www.3blue1brown.com/lessons/attention): queries, keys, values and the mask, drawn out. ~25 min.
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/): the "Self-Attention in Detail" section walks the same six steps with pictures, including the √d division. ~20 min.
- [Attention Is All You Need (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762): section 3.2.1 is the scaled dot-product formula and the one-paragraph reason for the scale. ~10 min for that section.

---

## Step 3: many heads, layer norm and the feed-forward network
### `MultiHeadAttention` / `LayerNorm` / `FeedForward`

> **The big idea:** several small heads look for different things at once, layer norm keeps each vector at a steady size, and the feed-forward network processes each position on its own.

**Before you start:** Step 2's head; [layer norm](#glossary).

#### The problem

One head makes one set of weights per position. But a character may need two kinds of context at once: the previous letter, and whether we're inside a word. Instead of one head of size 16, we use 2 heads of size 8: the same cost, two separate weightings.

Vectors also drift in size as they pass through layers. Layer norm resets each one to mean 0, variance 1. And attention only *moves* information between positions; the feed-forward network is where each position transforms what it gathered.

Where the 5,354 weights live in the default model: token embedding 928, position embedding 128, attention 1,088, **feed-forward 2,128**, layer norms 96, output head 986.

#### The obvious attempt

For layer norm, the textbook "sample variance" divides by `n - 1`. On `[1, 2, 3, 4]` that gives `[-1.161892, -0.387297, 0.387297, 1.161892]`; the test wants `[-1.341641, ...]`. Layer norm uses the population variance (divide by `n`): we describe these exact numbers, not estimate a larger population.

Leaving out the `eps` breaks a constant vector: `[2, 2, 2, 2]` has variance 0, and the division raises `ZeroDivisionError: float division by zero`. With `eps = 1e-5` it gives `[0, 0, 0, 0]`.

For the feed-forward, skipping GELU gives `[0.16, 0.16, 0.16, 0.16]` on `test_fixed_weights` instead of `0.086372`: two linear layers collapse into one.

#### The fix

```python
# inside class MultiHeadAttention
def __call__(self, x):
    head_outs = [head(x) for head in self.heads]                 # n_head lists of T rows
    return [self.Wout([v for h in head_outs for v in h[t]])      # concat, then mix
            for t in range(len(x))]
```

1. **Each head sees the full `x`** but projects it to `head_dim = d_model // n_head`. Gluing the heads side by side gives back `d_model` numbers per position.
2. **`Wout` mixes the heads.** Without it, head 0's output could only ever land in dimensions 0–7. `test_equals_concat_of_heads_with_identity_wout` sets `Wout` to the identity to check the concat order.

```python
# inside class LayerNorm
def __call__(self, x):
    n = len(x)
    mean = sum(x, Value(0.0)) / n
    var = sum(((v - mean) ** 2 for v in x), Value(0.0)) / n
    inv_std = (var + self.eps) ** -0.5
    return [g * ((v - mean) * inv_std) + b for v, g, b in zip(x, self.gamma, self.beta)]
```

3. **Mean and variance are `Value`s,** so the gradient flows back through them to every element. That couples the components: changing one input changes every output.
4. **`gamma` starts at 1 and `beta` at 0.** The model can learn to undo the normalization where it hurts. Layer norm ignores scale: `[100, 200, 300, 400]` gives the same output as `[1, 2, 3, 4]`.

```python
# inside class FeedForward
def __call__(self, x):
    return self.fc2([gelu(h) for h in self.fc1(x)])
```

5. **Expand to 4 × d_model, GELU, squeeze back.** The wide middle gives room to compute; GELU makes it more than one linear map. It runs on one position's vector, never mixing positions.

> **Remember:** heads split `d_model`, run in parallel and get mixed by `Wout`. Layer norm: subtract the mean, divide by `sqrt(var + eps)` with `n` in the variance, then `gamma * x + beta`. Feed-forward: Linear → GELU → Linear, one position at a time.

#### Trace it

| input | mean | variance | `sqrt(var + 1e-5)` | output (gamma 1, beta 0) |
|---|---|---|---|---|
| `[1, 2, 3, 4]` | 2.5 | 1.25 | 1.11804 | `[-1.3416, -0.4472, 0.4472, 1.3416]` |
| `[0, 0, 0, 8]` | ? | ? | ? | ? |

<details><summary>Answers</summary>

Mean 2.0, variance (4+4+4+36)/4 = 12.0, sqrt = 3.46410, output `[-0.5774, -0.5774, -0.5774, 1.7321]`.
</details>

#### Questions

1. With `d_model = 16` and 2 heads, what shape does each head return for 8 tokens, and what goes into `Wout`?
   <details><summary>Answer</summary>Each head returns 8 rows of 8 numbers. For each position, `Wout` gets the two rows glued together: 16 numbers.</details>
2. Why does layer norm need `eps` even though real vectors are rarely exactly constant?
   <details><summary>Answer</summary>Nearly constant vectors have a tiny variance, and dividing by its square root makes huge outputs and huge gradients. `eps` puts a floor under the divisor.</details>

#### Further reading

- [Layer Normalization (arXiv 1607.06450)](https://arxiv.org/abs/1607.06450): the abstract explains normalizing across one example's features rather than across a batch. ~5 min.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the "Multi-headed attention" section shows the concat and output projection as matrices. ~10 min.

---

## Step 4: the block: two residual adds
### `Block`

> **The big idea:** each sublayer adds a change to its input instead of replacing it, so the input (and its gradient) always has a clear path through.

**Before you start:** [residual add](#glossary); Step 3's three pieces.

#### The problem

We have attention, layer norm and a feed-forward network. How do we wire them? Chaining them, `mlp(ln2(attn(ln1(x))))`, makes every block rebuild the whole vector from scratch. At random init, each sublayer is mostly noise, so the signal (which character is this?) is scrambled before training even starts, and the gradient to the embeddings has to pass back through every sublayer.

#### The obvious attempt

Chain them without residuals. `test_zero_weights_is_identity` sets every weight in the block to 0. Then each layer norm outputs zeros (gamma is 0), so attention and the MLP output zeros too:

```
input              [[0.5, -0.5, 1.0, 0.0], [1.0, 0.0, -1.0, 0.5]]
chained, no adds   [[0.0,  0.0, 0.0, 0.0], [0.0, 0.0,  0.0, 0.0]]
with residuals     [[0.5, -0.5, 1.0, 0.0], [1.0, 0.0, -1.0, 0.5]]
```

Gradients tell the same story. The gradient of the summed output with respect to token 0's input is `[1, 1, 1, 1]` with residuals and `[0, 0, 0, 0]` without.

The "post-norm" layout from the original 2017 paper, `ln(x + sublayer(x))`, also fails this test: the final norm, with gamma 0, zeroes the output.

#### The fix

```python
# inside class Block
def __call__(self, x):
    attn_out = self.attn([self.ln1(row) for row in x])
    x = [_vec_add(row, a) for row, a in zip(x, attn_out)]          # residual 1
    return [_vec_add(row, self.mlp(self.ln2(row))) for row in x]   # residual 2
```

1. **`x + attn(ln1(x))`.** Attention reads a normalized copy, and its output is added to the original `x`. The sublayer only has to learn a correction.
2. **The gradient of `+` is 1 to both sides.** Whatever the loss says about the block's output goes straight to its input, unchanged, plus whatever flows through the sublayer. With many blocks stacked, that straight path is why the bottom layers still learn.
3. **Pre-norm: normalize the sublayer's *input*, not the sum.** The main path `x` is never normalized inside a block, so it carries the signal through unchanged. The model applies one last `ln_f` before the output head.
4. **Attention mixes positions, then the MLP processes each one.** `self.mlp` sees one row at a time.

> **Remember:** `x = x + attn(ln1(x))`, then `x = x + mlp(ln2(x))`. The adds keep a straight path for the signal and the gradient; the norms go on the sublayer inputs.

#### Trace it

All weights zero, input row `[0.5, -0.5, 1.0, 0.0]`. Fill in each stage for that row.

| stage | value |
|---|---|
| `ln1(row)` | ? |
| `attn(...)` row | ? |
| after residual 1 | ? |
| `mlp(ln2(...))` | ? |
| block output | ? |

<details><summary>Answers</summary>

`[0,0,0,0]` (gamma 0, beta 0) → `[0,0,0,0]` (all attention weights 0) → `[0.5, -0.5, 1.0, 0.0]` → `[0,0,0,0]` → `[0.5, -0.5, 1.0, 0.0]`.
</details>

#### Questions

1. If a block's sublayers output nothing useful at first, what does the block do?
   <details><summary>Answer</summary>About nothing: it passes its input through. That makes extra blocks safe to add; they start near the identity and learn from there.</details>
2. Why does the zero-weights test catch a *backwards* residual, like `attn_out + attn_out`?
   <details><summary>Answer</summary>Any version that drops `x` from the sum outputs zeros when the sublayers output zeros, and the test expects `x`.</details>

#### Further reading

- [Deep Residual Learning (arXiv 1512.03385)](https://arxiv.org/abs/1512.03385): where residual connections come from; the abstract explains learning a change relative to the input. ~5 min.
- [On Layer Normalization in the Transformer Architecture (arXiv 2002.04745)](https://arxiv.org/abs/2002.04745): the abstract compares post-norm and pre-norm, and why pre-norm trains without warm-up. ~5 min.

---

## Step 5: the model: embeddings, loss and sampling
### `Embedding` / `Transformer` (`__call__`, `loss`, `generate`)

> **The big idea:** look up a vector per token and per position, run the blocks, score every possible next token, and train on how surprised the model was by the real one.

**Before you start:** [logits, cross-entropy](#glossary); Steps 1–4.

#### The problem

The blocks work on vectors, but the input is token ids and the output must be "which token comes next". We need three more pieces: a way in (embeddings), a way out (a linear layer to 58 logits), and a score for training (cross-entropy).

There's also a hidden problem. Attention is a weighted average, and averages don't care about order. Without help, the model can't tell `"tsa "` from `"ats "`.

#### The obvious attempt

**No position embedding.** On the test model, the last position's logits for `"tsa "` and `"ats "` differ by at most **1.6e-15** (rounding). With position embeddings, by up to **4.96**.

**Off-by-one loss.** Scoring logits at `t` against token `t` (itself) instead of token `t + 1` gives 6.0847 on `test_loss_value` instead of 4.190602. Worse, it trains: after 20 steps that "copy" loss is 0.95, while the real next-token loss went from 4.19 to 4.21. The model learned to repeat its input.

#### The fix

```python
# inside class Embedding
def __call__(self, idx):
    return self.weight[idx]
```

```python
# inside class Transformer
def __call__(self, idx):
    x = [_vec_add(self.tok_emb(tok), self.pos_emb(t)) for t, tok in enumerate(idx)]
    for block in self.blocks:
        x = block(x)
    return [self.lm_head(self.ln_f(row)) for row in x]

def loss(self, idx):
    logits = self(idx)
    losses = [-softmax(logits[t])[idx[t + 1]].log() for t in range(len(idx) - 1)]
    return sum(losses, Value(0.0)) / len(losses)

def generate(self, idx, n_new, temperature=1.0, greedy=False):
    idx = list(idx)
    for _ in range(n_new):
        last = self(idx[-self.block_size:])[-1]          # logits for the next token
        if greedy:
            nxt = max(range(len(last)), key=lambda i: last[i].data)
        else:
            probs = [p.data for p in softmax([v / temperature for v in last])]
            nxt = random.choices(range(len(probs)), weights=probs)[0]
        idx.append(nxt)
    return idx
```

1. **The embedding returns the stored row itself** (`test_returns_the_actual_row` checks with `is`), so the gradient lands on exactly the rows that were used. A token used twice gets both gradients added, thanks to Step 0's `+=`.
2. **Token + position.** Adding a learned vector per position makes `"t"` at position 0 and `"t"` at position 1 different inputs, so attention can tell order.
3. **The loss uses `T - 1` predictions.** Logits at `t` score token `t + 1`; the last position has no answer to check. A random model should score about ln 58 = **4.06**. The test model scores 4.19, a little worse because its random guesses aren't uniform.
4. **`-log p(true token)`** is small when the model was confident and right, and huge when it was confident and wrong. Its gradient on each logit is `p - 1` for the true token and `p` for the others: push the answer up, the rest down.
5. **`generate` crops to `block_size`.** There are only `block_size` position embeddings. Greedy picks the top logit; sampling draws from the softmax. `random.choices` can't fall off the end when the probabilities sum to a hair under 1 (the owner's running-sum loop can; see the maintainer notes).

The greedy test's output, decoded: `"Firs"` + `"qh?rqh'?"`. That's a random model: right length, valid ids, nonsense.

> **Remember:** embeddings (token + position) in, blocks, final norm, 58 logits out. Loss = mean of `-ln p(next token)` over `T - 1` positions; a random model scores about ln(vocab). Generation runs the whole model once per new token.

#### Trace it

Context `"Firs"` (ids 15, 40, 49, 50).

| | value |
|---|---|
| number of loss terms | ? |
| the (logit row → target) pairs | ? |
| loss if the model gave each target probability 1/58 | ? |
| loss if it gave each target 0.5 | ? |

<details><summary>Answers</summary>

3 terms; row 0 → `i` (40), row 1 → `r` (49), row 2 → `s` (50); ln 58 = 4.0604; ln 2 = 0.6931.
</details>

#### Questions

1. Why is ln(vocab) the loss to expect from an untrained model?
   <details><summary>Answer</summary>A model that knows nothing should spread its probability evenly, 1/58 each, and -ln(1/58) = ln 58. A loss well above that means the model is confidently wrong, which is a bug sign (Step 7).</details>
2. Generating 100 characters at block size 8 runs the model how many times, and over how many tokens each?
   <details><summary>Answer</summary>100 times, each over up to 8 tokens. Each run recomputes keys and values for the whole context; caching them is Sprint 6's KV cache.</details>

#### Further reading

- [Cross-entropy (Wikipedia)](https://en.wikipedia.org/wiki/Cross-entropy): the "Estimation" section uses a language model on held-out text as its example. ~10 min.
- [Attention? Attention! (Lilian Weng)](https://lilianweng.github.io/posts/2018-06-24-attention/): the Transformer section covers positional encoding and masked self-attention in a decoder. ~20 min.

---

## Step 6: training it

> **The big idea:** predict, zero, backward, update, repeat on new text, and judge progress by the trend, not by one step.

The loop (`benchmarks/train.py`, and the acceptance test):

```python
# not-solution: the training loop, as in test_training_loss_decreases
for step in range(steps):
    loss = model.loss(batch)        # 1. predict: builds the graph
    model.zero_grad()               # 2. clear old gradients
    loss.backward()                 # 3. fill every p.grad
    for p in model.parameters():    # 4. SGD update
        p.data -= lr * p.grad
```

`test_training_loss_decreases`: the test model on one fixed 4-token batch, lr 0.05, from a real run:

| step | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| loss | 4.1906 | 2.7797 | 2.0410 | 1.6012 | 1.3095 | 1.1064 |

That's memorizing 3 next characters, not learning English: the same batch every step.

With a **different random batch each step** (as `make train` does), the loss is noisy. `bench_engines.py` runs 10 such steps on the default model and goes from 6.5076 to 7.4910: up, because the 10th batch happened to be harder. The README's 100-step run at lr 0.05 falls from about 6.5 toward 4, and its greedy sample reads like Shakespeare through a blender.

What this tells us:

- **Check step 0 first.** The default model starts at 6.52, above ln 58 = 4.06: the random weights are confidently wrong. Step 7 shows how much that matters at scale.
- **Loss in bits.** 4.06 nats is 5.86 bits per character, and because the corpus is plain ASCII (1 byte per character) that's 5.86 bits per byte for a uniform guess. The memorized batch above ends at 1.11 nats = 1.60 bits per byte.
- **Speed is the wall.** ~0.9 s per step here (measured while another job was running), 2.1 s on the README's VM: about 9 or 4 tokens per second. At those speeds one epoch of 100M characters of WikiText-103 would take 4 to 10 months.

> **Remember:** four lines per step, a new batch each time, and read the trend over tens of steps. Compare the start against ln(vocab), and convert to bits per byte to compare with anything else.

#### Questions

1. Why does the acceptance test use one fixed batch?
   <details><summary>Answer</summary>So the before and after losses are measured on the same text. With random batches, a single step's loss can go up even when the model improves (6.51 → 7.49 in `bench_engines.py`).</details>
2. In this engine, the loss curve is identical with and without `zero_grad()`. Why, and should you drop it?
   <details><summary>Answer</summary>Our `backward()` sets every gradient in the graph to 0 before the sweep, and every weight is in the graph. Keep the call: NumPy v2 and PyTorch accumulate, and there skipping it trains on the sum of all past gradients.</details>

---

## Step 7: v2: five fixes to the training setup

> **The big idea:** with a fast engine, the model was no longer the problem; the init, the batching, the schedule, the metric and the float precision around it were.

**Before you start:** [held-out set, bits per byte, epoch](#glossary). This code is AI-written (`src/numpy_v2/`, `benchmarks/train_v2.py`); we read it to see what each fix buys. The blocks below are excerpts, marked so the verifier skips them, and `tests/test_numpy_v2.py` passes against them.

#### The problem

The NumPy engine (v1) trained models up to 26M weights on 100M characters of WikiText-103. The results made no sense: the biggest model was the worst (2.756 bpb against 2.193 for the smallest), and it took **79.7 hours** for one epoch. The step-0 losses gave it away. A 512-token vocab should start near ln 512 = 6.24. The logs (`runs/legacy/`) show 27.3, 38.0 and 59.0 at d256, d512 and d1024: the wider the model, the more confidently wrong.

#### The obvious attempt

v1's `Linear` drew every weight from U(-1, 1), like the scalar engine. A weighted sum of `n` inputs then has a spread that grows like √(n/3):

```
n_in      output std, U(-1,1)    output std, U(-1,1)/sqrt(n_in)
  256          8.27                     0.52
 1024         18.42                     0.58
```

On a d256 model, attention scores at init had a std of **85.4** and the top weight averaged **0.996**: every head was a hard one-hot pick, with almost no gradient. Same check with v1 vs v2 on the test's random 32 tokens (`test_initial_loss_near_uniform_at_every_width`):

```
d_model     v1 step-0 loss     v2 step-0 loss     ln(512)
   64           15.49              6.38             6.24
  256           29.56              6.35
  512           34.55              6.40
```

#### The fix

**1. Init scaled by 1/√n_in** (`src/numpy_v2/nn.py`):

```python
# not-solution: excerpt from src/numpy_v2/nn.py (Linear.__init__)
scale = 1.0 / np.sqrt(n_in)
W[j, i] = random.uniform(-1, 1) * scale
```

Every size now starts at ln(vocab), and attention scores at init have std 0.33.

**2. Real batches.** v1 trained on one 64-token window per step; d1024 needed 758,091 steps. v2 stacks 16 windows into a `(16, 64)` array, one matmul per layer instead of 16, and the same epoch takes 46,906 steps. The loss is the mean over all rows: `test_batched_loss_equals_mean_of_rows` checks it equals the average of the 16 single-row losses to 10 decimals.

**3. A learning-rate schedule** (`train_v2.py`): warm up from 0 over 500 steps, then follow a cosine down to 10% of the peak. Plus gradient clipping at norm 1.0.

```python
# not-solution: excerpt from benchmarks/train_v2.py
def _lr_at(step, args):
    if args.warmup and step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    span = max(1, args.steps - args.warmup)
    progress = min(1.0, (step - args.warmup) / span)
    floor = args.lr * args.min_lr_frac
    return floor + 0.5 * (args.lr - floor) * (1 + math.cos(math.pi * progress))
```

Warm-up protects the first steps, when Adam's estimates are still noise. The cosine ends with small steps that settle into a minimum instead of bouncing around it.

**4. A held-out set, scored in bits per byte.** The last 1% of tokens is never trained on. Without it, a 3-epoch Shakespeare model's "best" sample was a line copied word for word from Henry VIII ("And wear a golden sorrow."). The score:

```python
# not-solution: excerpt from benchmarks/train_v2.py (_evaluate)
bits_per_byte = total_nll / math.log(2) / total_bytes
```

Loss per token changes meaning when the tokenizer changes: a 512-token vocab covers about 2 bytes per token, a 4096 vocab about 3.5. Dividing the total bits by the bytes of text makes every tokenizer comparable.

**5. float32 and log-softmax.** float32 halves the memory and roughly doubles BLAS speed. But `log(softmax(x))` breaks in float32: when the model is confident, an unlikely target's probability rounds to 0, and `log(0) = -inf`. `test_loss_finite_for_confident_model` scales the output head by 200:

```
log(softmax), per position:   [inf, inf, -0., inf, inf]       mean inf
log-softmax, per position:    [225.54, 279.63, -0., 383.62, 303.30]   mean 238.42
```

```python
# not-solution: excerpt from src/numpy_v2/transformer.py (token_nll)
z = logits - logits.data.max(axis=-1, keepdims=True)
logp = z - z.exp().sum(axis=-1, keepdims=True).log()
```

Log-softmax is `z - log(sum(exp(z)))` after the max shift: it never takes the log of a tiny number.

Results, same model and data, from `POST-notes-v1-v4.md` and the run logs:

| Model | v1 bpb, time | v2 bpb, time |
|---|---|---|
| d256-n2, no dropout | 2.193, 7.8 h | 1.778, 1.5 h |
| d512-n4, dropout 0.1 | 2.748, 41.1 h | 1.621, 6.2 h |
| d1024-n2, dropout 0.1 | 2.756, 79.7 h | 1.742, 10.2 h |

Every v2 model beats every v1 model. With a sane init, the grid could finally answer questions: depth beat width (d256-n4, 3.4M weights, 1.711; d1024-n2, 26.3M, 1.742), dropout hurt at one epoch (d512-n2 1.677 without, 1.705 with), and lr between 5e-4 and 3e-3 barely mattered.

> **Remember:** check step 0 against ln(vocab); scale init by 1/√n_in; batch; warm up and decay the lr; score held-out text in bits per byte; use log-softmax in float32.

#### Trace it

`_lr_at` with lr 1e-3, warmup 500, 27,399 steps, floor 10%.

| step | 0 | 249 | 499 | 13,949 | 27,398 |
|---|---|---|---|---|---|
| lr | 0.000002 | ? | ? | ? | ? |

<details><summary>Answers</summary>

249: 0.000500; 499: 0.001000; 13,949 (halfway through the cosine): 0.000550; 27,398: 0.000100.
</details>

#### Questions

1. Why was the widest model the *worst* in v1?
   <details><summary>Answer</summary>Its init was the most wrong (step-0 loss 59 against 6.24), so it spent the epoch undoing that. With 1/√n_in scaling, all widths start at ln(vocab).</details>
2. The 4k-vocab model's val loss is 3.548 nats/token; the 512-vocab model's is 2.285. Which is better?
   <details><summary>Answer</summary>The 4k model: 1.439 bpb against 1.592. Each 4k token covers about 3.56 bytes, against 2.07 (loss ÷ ln 2 ÷ bpb, from the logs), so it has more to predict per token. Compare in bits per byte.</details>

#### Further reading

- [A Recipe for Training Neural Networks (Karpathy)](https://karpathy.github.io/2019/04/25/recipe/): "verify loss @ init" is exactly the step-0 check, with many more like it. ~25 min.

---

## Step 8: v3: the tokenizer grid

> **The big idea:** with the training fixed, the biggest remaining win was a bigger, better tokenizer, and only bits per byte could show it.

v3 (`benchmarks/train_v3.py`) is v2 plus Sprint 1 Part 3's regex BPE. Everything else is the same: lr 1e-3, batch 16, context 64, cosine, one epoch on 100M characters, no dropout. Results from `reports/2026-11-22-v3-grid.md` and `runs/v3/*/train.log`:

| Run | Weights | Tokenizer | Steps | val bpb |
|---|---|---|---|---|
| d512-n4 rx4k | 16.8M | regex BPE, 4096 | 27,399 | **1.439** |
| d256-n2 rx4k | 3.7M | regex BPE, 4096 | 27,399 | 1.571 |
| d512-n4 rx512 | 13.2M | regex BPE, 512 | 46,849 | 1.592 |
| d512-n4 bpe512 | 13.2M | Part 1 BPE, 512 | 46,906 | 1.593 |
| d512-n4 bpe512, seed 2 | 13.2M | Part 1 BPE, 512 | 46,906 | 1.598 |
| d256-n2 rx512 | 1.9M | regex BPE, 512 | 46,849 | 1.744 |

Then the best model on more text (`POST-notes-v1-v4.md`, `runs/v3/d512-n4-nodrop-rx4k-*`):

| Run | Tokens | Steps | Time | val bpb |
|---|---|---|---|---|
| 1 epoch, 100M chars | 28M | 27,399 | 3.9 h | 1.439 |
| 2 epochs, same text | 28M × 2 | 54,798 | 5.6 h | 1.372 |
| full WikiText-103, 1 epoch | 153M | 149,207 | 15.1 h | **1.253** |

What it tells us:

- **Vocab size was the biggest single win.** At d256, 512 → 4096 tokens gained 0.17 bpb, more than 4× the weights bought at a fixed vocab (0.15). A 4k token covers about 3.5 bytes (3.54 in the `train_v3.py` docstring), so the same 64-token context sees ~227 characters instead of ~128.
- **The regex split alone did nothing at 512** (1.592 vs 1.593).
- **Measure noise first.** Two seeds of one config differ by 0.005, so anything smaller is not a result.
- **New text beats a second pass:** 1.253 on 5.4× the text against 1.372 for two epochs, and the full run was still improving at the end.
- **Bits per byte is the only column that compares across rows.** The rx4k and rx512 losses per token (3.548 and 2.285) point the wrong way.

The samples improved too, but kept one failure. d512-n4 rx4k: "Albert Einstein was a delegate to the United States Senate , and was elected a member of the Kentucky Assembly ." A few sentences later: "governorigerkerkerkerker...". Loops survived both the second epoch and the full dataset.

> **Remember:** at a fixed training setup, the tokenizer moved bpb more than model size. Compare runs in bits per byte, and only beyond the seed-to-seed noise.

#### Questions

1. Why can't the per-token loss rank rx512 against rx4k?
   <details><summary>Answer</summary>A 4k token carries more text, so it's harder to predict and the per-token loss is higher (3.548 vs 2.285) even though the model is better per byte (1.439 vs 1.592).</details>
2. rx512 scored 1.592 and bpe512 1.593. Did the regex split help?
   <details><summary>Answer</summary>We can't tell: the gap (0.001) is smaller than the seed-to-seed noise (0.005).</details>

#### Further reading

- [WikiText (arXiv 1609.07843)](https://arxiv.org/abs/1609.07843): the paper that introduced the WikiText datasets; the abstract and the dataset section. ~10 min.

---

## Running the benchmarks

Both are quick. The full training (`make train`, `run_grid_*.sh`) is slow and wasn't run for this guide; its numbers above come from the logs.

Measured on the owner's Mac, 2026-12-08, **while another sprint's pretraining job was running** (load average ~3).

### `make benchmark` (one step of the default model)

```
params: 5354
forward:  0.82s  (loss 6.5217)
backward: 0.04s
one step: 0.86s  ->  9.3 tokens/sec
```

- **params** and **loss** are fixed (seed 1).
- **forward / backward / tokens/sec** depend on the machine. The README's VM: 2.0 s / 0.08 s / 3.8 tokens/sec.
- Forward is ~20× backward. Forward builds 99,158 `Value` objects in Python; backward just calls one closure per node.
- The timer covers one step after a warm-up step.

**What this tells you:** with Step 0 fixed, the cost is building the graph, one Python object per number.

### `python3 benchmarks/bench_engines.py` (scalar vs NumPy)

```
config: d16, 1 layer, block 8, vocab 58, 10 steps, lr 0.05
engine     s/step   loss 0   loss N  tokens/s
scalar      1.231   6.5076   7.4910       6.5
numpy       0.001   6.5076   7.4910    8648.7

speedup (numpy vs scalar): 1331x
```

- **loss 0 / loss N** are the first and last step's batch loss. They must match between engines: same math, same seed. They're fixed.
- **s/step, tokens/s, speedup** depend on the machine and its load.

**What this tells you:** the NumPy engine is the same model, about 1,300× faster at this size, and the gap grows with size.

#### Questions

1. Why is the speedup bigger for bigger models?
   <details><summary>Answer</summary>The scalar engine pays Python overhead per number, so its cost grows with the number of multiplies. NumPy pays Python overhead per array operation, and the work inside each one runs in compiled code. Bigger arrays mean more work per Python call.</details>
2. The loss rose from 6.51 to 7.49 over 10 steps. Is training broken?
   <details><summary>Answer</summary>No: each step uses a different random batch, and both engines agree on the numbers. Ten steps at this size is too short to see the trend.</details>

---

## Reference tables

### `Value.exp` / `log` / `backward`

| Line | Purpose | Without it |
|---|---|---|
| `visited` set | visit each node once | 3 × 10^16 visits on the test model |
| `(node, True)` before children | node lands in `topo` after its inputs | gradients used before they're complete |
| `self.grad += ...` | add every use's share | `x.exp() + x` gives grad 2.718, not 3.718 |

### `softmax` / `gelu`

| Line | Purpose | Without it |
|---|---|---|
| `- max` | keep `exp` ≤ 1 | `OverflowError` on `[1000, 1001]` |
| tanh-GELU formula | smooth nonlinearity | ReLU: `gelu(-1)` = 0, test wants -0.158808 |

### `CausalSelfAttention`

| Line | Purpose | Without it |
|---|---|---|
| `range(t + 1)` | causal mask | token 0 output `[0.0739, 0.2217]`, not `[0.1, 0.3]` |
| `* 1/sqrt(head_dim)` | keep scores' spread ~1 | head size 64: top weight 1.000, no gradient |

### `MultiHeadAttention` / `LayerNorm` / `FeedForward`

| Line | Purpose | Without it |
|---|---|---|
| `Wout` | mix the heads | each head stuck in its own dimensions |
| `/ n` variance | layer norm's definition | `n - 1`: `-1.1619`, test wants `-1.3416` |
| `+ eps` | floor under the divisor | `ZeroDivisionError` on `[2, 2, 2, 2]` |
| `gelu` between layers | nonlinearity | `0.16`, test wants `0.086372` |

### `Block`

| Line | Purpose | Without it |
|---|---|---|
| `x + attn(ln1(x))`, `x + mlp(ln2(x))` | straight path for signal and gradient | zero-weights block outputs zeros; input grad 0 |

### `Transformer`

| Line | Purpose | Without it |
|---|---|---|
| `pos_emb` | order | `"tsa "` and `"ats "` give the same logits (diff 1.6e-15) |
| target `idx[t + 1]` | predict the next token | loss 6.08; model learns to copy |
| `idx[-block_size:]` | stay within the position table | `IndexError` past 8 tokens |

---

## Notes on the scaffold (for the maintainer)

**Bugs in `src/` that the tests miss**

- **`Value.exp` and `Value.log` overwrite `self.grad` instead of adding to it** (`src/scalar/engine.py`). `x = Value(1.0); (x.exp() + x).backward()` gives `x.grad = 2.718281828459045`; the right answer is 3.718281828459045. `x = Value(2.0); (x.log() * 3 + x.log()).backward()` gives 0.5 instead of 2.0. The model doesn't hit it today because every `exp` and `log` input is a fresh node used once (`v - max` in softmax, `probs[i]` in the loss), and the tests only use `x` once. A test with `x.exp() + x` would catch it.
- **`LayerNorm` ignores `eps`** (`src/scalar/transformer.py`): it hard-codes `1e-5` instead of `self.eps`. `LayerNorm(4, eps=1.0)` on `[1, 2, 3, 4]` gives `[-1.341635, -0.447212, 0.447212, 1.341635]`; with eps 1.0 it should be `[-1.0, -0.333333, 0.333333, 1.0]`. No test passes a non-default eps.
- **The scalar sampler can fall off the end of the distribution** (`Transformer.generate`, non-greedy). On the test model with context `data[1:5]`, the probabilities sum to 0.9999999999999999; when `random.random()` returns that value, no branch sets `nxt` and it raises `UnboundLocalError: cannot access local variable 'nxt' where it is not associated with a value`. On a later token it would silently repeat the previous one instead. v2 fixed this in `src/numpy_v2/transformer.py`; the scalar version and its tests (greedy only) still have it. Very rare in practice (about 1 in 10^16 per draw here).

**README mismatches**

- **The README doesn't contain the v3 results.** It says v3 "is in progress"; the 1.439 (v3 grid) and 1.253 (full WikiText-103) numbers are in `POST-notes-v1-v4.md`, `reports/2026-11-22-v3-grid.md` and `runs/v3/*/train.log`. The guide quotes those.
- **"Skipping zero_grad trains on the sum of every gradient"** is not true of this engine: `backward()` zeroes every graph node's grad during the sort. The acceptance test's 5-step loss curve is identical with and without `zero_grad()` (4.1906 → 1.1064 both ways). It is true of the NumPy engines.
- **Version names differ:** the README calls the NumPy runs v1/v2/v3; `POST-notes-v1-v4.md` calls them V2/V3/V4 (V1 = scalar). The guide follows the README.
- **Timings:** the README's 2.0 s forward / 0.08 s backward / 3.8 tokens/sec are the VM's. Here: 0.82 s / 0.04 s / 9.3 tokens/sec, with another job running. `bench_engines.py` gives 1,331× at its small config; the "~4,000×" in the README and docstring came from an unnamed bigger config.
- **The README's "`make test`: 27 tests"** is `test_transformer.py` alone. `discover` runs 88 (all five files) in ~2.8 s.

**Test notes**

- `test_training_loss_decreases` has a wide margin (4.19 → 1.11) because it trains on one fixed batch; it checks that backward finishes and points the right way, not that the model learns.
- The scalar suite has no gradient check on the whole `Transformer`; `TestCrossEngine` compares gradients against the NumPy engine instead, so a bug shared by both engines would pass.
- `test_causal_mask` uses a random-init head (seed 0), and the no-mask variant moves token 0's output from `[-0.23, -0.60]` to `[13.70, 15.79]`: a strong test.
- The verifier can't install the NumPy v2 classes from the guide alongside the scalar ones (both modules define `Transformer`, `LayerNorm`, `softmax`, ...), so Step 7's code is shown as `# not-solution` excerpts, identical to `src/numpy_v2/` and `train_v2.py`. The stock verifier also swaps the guide's scalar `softmax` into `tests/test_numpy_transformer.py` (which imported the NumPy `softmax` under the same name), giving 3 false errors in `TestSoftmax`. With the swap limited to objects that are the scalar originals, all 88 tests pass; without `test_numpy_transformer`, the stock verifier passes 62 of 62.

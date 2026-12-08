# Sprint 08 guide: a modern architecture, built from first principles

GPT-2 is from 2019. Llama, Mistral, Qwen and SmolLM are the same transformer with four parts swapped: RMSNorm, SwiGLU, RoPE and grouped-query attention. In this sprint we make those four swaps on top of the Sprint 4 GPT-2, load Hugging Face's SmolLM-135M into them, and get " Paris." back from "The capital of France is". Once you have done this, you can read the model code of almost every open model.

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`, SmolLM-135M from `make download`). The code under "The fix" passes all 26 tests in `make test` and the 4 in `make test-real`. A training run was using the machine while this guide was written, so the speed numbers are quoted from the README, with their source.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-rmsnorm-silu-and-swiglu) · [Step 2](#step-2-rope-positions-as-rotations) · [Step 3](#step-3-grouped-query-attention) · [Step 4](#step-4-renaming-hugging-faces-weights) · [Step 5](#step-5-the-whole-model) · [Step 6](#step-6-the-tokenizerjson-loader) · [Step 7](#step-7-the-real-smollm-tests) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **residual stream** | The `(T, dim)` array `x` that flows through the blocks. Each block adds its output to it: `x = x + f(x)`. | SmolLM: `(T, 576)` |
| **normalization** | Rescaling each token's vector to a standard size before a block reads it, so no block sees huge or tiny inputs. | |
| **RMS** | Root mean square: `sqrt(mean(x²))`. A vector's typical size. | `[3, 4]`: `sqrt(12.5) = 3.536` |
| **eps** | A tiny number added so we never divide by zero. | `1e-5` |
| **activation** | The non-linear function inside the MLP. | GELU (GPT-2), SiLU (Llama) |
| **sigmoid** | `1 / (1 + e^-x)`: squashes any number into 0..1. | `sigmoid(0) = 0.5` |
| **gate** | A second projection whose values decide how much of each hidden unit gets through. | |
| **head, D** | Attention runs in parallel "heads". Each sees `D` numbers per token (`head_dim`). | SmolLM: 9 heads, D = 64 |
| **q, k, v** | Query, key, value: three projections of each token. Scores are `q · k`; the output mixes the `v`s. | |
| **H, KVH** | Number of query heads / key-value heads. | SmolLM: H = 9, KVH = 3 |
| **MHA / GQA** | Multi-head attention: every query head has its own k, v (KVH = H). Grouped-query: groups of query heads share one k, v head (KVH < H). | |
| **KV cache** | Sprint 5's store of every past token's k and v, so decode only computes the new token. | |
| **RoPE** | Rotary position embedding: rotate q and k by an angle that grows with position. | |
| **frequency, theta** | How fast a pair of dimensions turns per position. `theta` (10000) sets the slowest. | pair 0: 1 radian per position |
| **(out, in) layout** | PyTorch stores a linear layer's weight as `(out, in)`, so `y = x @ W.T`. GPT-2's Conv1D was `(in, out)`, `y = x @ W`. | `wk`: (192, 576) |
| **tied embeddings** | The output head reuses the token embedding matrix: `logits = x @ embed.T`. | SmolLM is tied |
| **checkpoint** | A file of trained weights, keyed by name. | `model.safetensors`, 272 tensors |
| **pre-tokenizer** | The step that cuts text into chunks before BPE. BPE never merges across chunks. | `"in 1994."` → `in`, ` `, `1`, `9`, `9`, `4`, `.` |
| **logits, NLL** | Raw scores per vocabulary token / average `-ln p(true next token)` in nats. Lower is better. | SmolLM on the test paragraph: 1.504 |
| **bits per byte** | Total NLL in bits divided by the bytes of text. Fair across different tokenizers. | |
| **axis, keepdims, broadcasting** | Which dimension a reduction runs over / keep it as size 1 / NumPy stretching size-1 axes so shapes line up. | `(5, 16)` mean over `axis=-1, keepdims=True` → `(5, 1)` |
| **`np.repeat` vs `np.tile`** | `repeat` copies each item in place: `a a b b`. `tile` copies the whole sequence: `a b a b`. | |

---

## The big picture

GPT-2 small and SmolLM-135M are about the same size (124M vs 135M weights). The skeleton is the one from Sprint 4. Four parts change:

| | GPT-2 (Sprint 4) | SmolLM / Llama (this sprint) | What it buys |
|---|---|---|---|
| Norm | LayerNorm: subtract mean, divide by std, `*w + b` | **RMSNorm**: divide by RMS, `*w` | less work, same quality |
| Positions | add a learned `wpe[pos]` once, at the bottom | **RoPE**: rotate q and k in every layer | attention sees *relative* position |
| MLP | `gelu(x @ W1) @ W2` | **SwiGLU**: `(silu(x @ gate.T) * (x @ up.T)) @ down.T` | better quality per weight |
| k, v heads | 12 per layer | **GQA**: 9 query heads share 3 | KV cache 3× smaller |

```
SmolLM-135M, one forward pass over T tokens

ids (T,) ──> embed[ids] (T, 576)          no position table
             │
             ├─ 30 × ┌────────────────────────────────────────────────┐
             │       │ x = x + attention(rms_norm(x))                 │
             │       │       q (9, T, 64)   k, v (3, T, 64)           │
             │       │       RoPE on q, k   repeat k, v to 9 heads    │
             │       │ x = x + swiglu(rms_norm(x))      576→1536→576  │
             │       └────────────────────────────────────────────────┘
             │
             └─ rms_norm ──> @ embed.T ──> logits (T, 49152)   tied head
```

The KV cache is where GQA pays: per token it stores `2 (k and v) × 30 layers × 3 heads × 64 × 4 bytes` = **46,080 bytes**. With 9 k/v heads it would be 138,240. GPT-2's is 73,728.

| Step | Functions | Tests |
|---|---|---|
| 1 | `rms_norm`, `silu`, `swiglu` | `TestOps` |
| 2 | `rope_tables`, `apply_rope` | `TestRope` |
| 3 | `repeat_kv`, `attention` | `TestAttention` |
| 4 | `map_hf_names` | `TestLoading` |
| 5 | `Llama.forward` | `TestModel` |
| 6 | `HFTokenizer.from_tokenizer_json`, `pre_tokenize` | `TestHFTokenizer` |
| 7 | (nothing new: real SmolLM) | `tests/test_real_smollm.py` |
| then | measure | `make compare` |

---

## Step 1: RMSNorm, SiLU and SwiGLU
### `rms_norm` / `silu` / `swiglu`

> **The big idea:** RMSNorm is LayerNorm without the mean and the bias; SwiGLU is an MLP with a second projection that gates the first.

**Before you start:** axis, keepdims, broadcasting and the (out, in) layout (see the [glossary](#glossary)).

#### The problem

Each block reads the residual stream, and its size drifts as blocks add to it. In SmolLM, the smallest RMS any norm sees on the test paragraph is 0.12; other tokens are much larger. Every block wants its input at a standard size, so it is normalized first. GPT-2's LayerNorm does two things: it subtracts the mean (re-centering) and divides by the standard deviation (re-scaling). The RMSNorm paper found the re-centering can be dropped: divide by the RMS and multiply by a learned weight `w`. One reduction instead of two, and no bias.

```
x            [3.0, 4.0]
mean(x²)     (9 + 16) / 2 = 12.5
RMS          sqrt(12.5) = 3.536
x / RMS      [0.849, 1.131]        RMS of the result: 1.0
× w          per-dimension scale, learned
```

A test makes the difference visible: `[1, 1, 1]` stays `[1, 1, 1]`. LayerNorm would give zeros, because it subtracts the mean first.

#### The obvious attempt

Write the formula from memory, with eps and `w` in the wrong places:

```python
# not-solution
def rms_norm(x, w, eps=1e-5):
    return x / np.sqrt((x**2).mean(-1, keepdims=True) * w) + eps
```

All four `TestOps` tests **pass**, because they only use `w = np.ones(...)`, and multiplying by 1 inside or outside the square root is the same. On the real SmolLM, the paragraph's NLL is `nan` and generation prints `<|endoftext|>` six times. The real weights are not all positive: 258 of the 576 values in `layers.0.attn_norm` are negative, and `np.sqrt` of a negative number is `nan`. One `nan` spreads through every later matmul.

Taken apart:

| variant | tests | real NLL | real output for "The capital of France is" |
|---|---|---|---|
| correct | pass | 1.5044 | ` Paris. It is the largest` |
| `w` inside the sqrt | pass | nan | `<|endoftext|>` × 6 |
| eps outside the sqrt: `x / (sqrt(ms) + eps) * w` | pass | 1.5044 | ` Paris. It is the largest` |
| no `w` at all | pass | 62.86 | `roximately BotsijuanailantroCHANTABILITYilantro` |

#### The fix

```python
def rms_norm(x, w, eps=1e-5):
    ms = (x**2).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def silu(x):
    return x * sigmoid(x)


def swiglu(x, w_gate, w_up, w_down):
    return (silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T
```

1. **`mean(axis=-1, keepdims=True)`** gives one mean square per token: `(T, dim)` → `(T, 1)`, which broadcasts back across the token's `dim` numbers. On `(5, 16)` random inputs scaled by 7, the result has RMS 1.0 to within 1e-4.
2. **eps inside the sqrt.** This is how the checkpoint was trained (Hugging Face computes `rsqrt(variance + eps)`). On this model, eps outside changes the NLL only in the 6th decimal, because real RMS values (≥ 0.12) dwarf 1e-5. It matters for tiny vectors: `[0.001, -0.001]` becomes `[0.30, -0.30]` with eps inside and `[0.99, -0.99]` with eps outside. With `eps=0`, an all-zero row gives `nan`.
3. **`* w` last, outside the sqrt.** `w` is a per-dimension volume knob applied after normalizing. Inside the sqrt, negative weights give `nan`.
4. **`silu(x) = x · sigmoid(x)`.** Like GELU: near 0 for very negative inputs, near `x` for large ones, smooth in between. `silu([0, 1, -1]) = [0, 0.7311, -0.2689]`. `sigmoid` is already defined in `llama.py`.
5. **SwiGLU** has three matrices instead of two. `x @ w_up.T` computes values, `silu(x @ w_gate.T)` decides per hidden unit how much of each value passes, and `w_down` projects back. The weights are `(out, in)`, hence `.T` everywhere: `w_gate` is (1536, 576), so `x @ w_gate.T` is `(T, 1536)`.

Why 1536 hidden units and not GPT-2's 4 × 576 = 2304? Three matrices of `576 × 1536` hold 2,654,208 weights, exactly as many as two of `576 × 2304`. The gate is paid for by a narrower MLP.

```
x (T, 576) ──@ w_gate.T──> (T, 1536) ──silu──┐
           └─@ w_up.T────> (T, 1536) ────────×──> (T, 1536) ──@ w_down.T──> (T, 576)
```

> **Remember:** `x / sqrt(mean(x²) + eps) * w`, with eps inside the root and `w` outside it. The tests use `w = 1`, so only the real model catches a misplaced `w`. SwiGLU is `silu(gate) * up`, then down, with `.T` on every weight.

#### Trace it

`eps=0`, write 4 decimals.

| `x` | `w` | `rms_norm(x, w)` |
|---|---|---|
| `[3, 4]` | `[1, 1]` | `[0.8485, 1.1314]` |
| `[1, -1, 1, -1]` | `[1, 1, 1, 1]` | ? |
| `[2, 0, 0, 0]` | `[1, 1, 1, 1]` | ? |
| `[3, 4]` | `[0.5, 2]` | ? |

<details><summary>Answers</summary>

`[1, -1, 1, -1]`: mean square 1, unchanged. `[2, 0, 0, 0]`: mean square 1, unchanged. `[3, 4]` with `w = [0.5, 2]`: `[0.8485 × 0.5, 1.1314 × 2] = [0.4243, 2.2627]`.
</details>

#### Questions

1. `rms_norm` with `w` inside the square root passes every test. What one-line change to `test_rms_norm` would catch it?
   <details><summary>Answer</summary>Use a non-trivial weight, for example `w = np.array([2.0, -0.5])`, and compare with `x / np.sqrt(12.5) * w`. A negative weight gives `nan` inside the root; a positive non-1 weight gives a different value (with `w = [2, 0.5]`: `[0.60, 1.60]` instead of `[1.70, 0.57]`).</details>
2. SmolLM's `layers.0.attn_norm` has negative weights. What does a negative `w[j]` do to dimension `j`?
   <details><summary>Answer</summary>It flips its sign after normalizing. That's allowed: the next matmul can use either sign. Only putting `w` under the square root makes it a problem.</details>

#### Further reading

- [Root Mean Square Layer Normalization (arXiv 1910.07467)](https://arxiv.org/abs/1910.07467): the abstract argues re-centering is dispensable. ~3 min.
- [GLU Variants Improve Transformer (arXiv 2002.05202)](https://arxiv.org/abs/2002.05202): the gated MLP family that SwiGLU comes from, tested in transformer feed-forward layers. ~3 min for the abstract, ~15 for the 4-page paper.

---

## Step 2: RoPE, positions as rotations
### `rope_tables` / `apply_rope`

> **The big idea:** rotate each pair of q and k dimensions by an angle proportional to the position, so `q · k` depends only on how far apart two tokens are.

**Before you start:** the 2-D rotation (a point `(a, b)` turned by angle θ becomes `(a cos θ − b sin θ, b cos θ + a sin θ)`), and broadcasting.

#### The problem

GPT-2 adds a learned vector `wpe[pos]` to each token once. That table has 1,024 rows, so GPT-2 has no notion of position 1,025, and the model has to learn from data that "3 tokens back" means the same thing at position 10 and at position 900.

RoPE puts position into the attention score itself. Split q (and k) into pairs of numbers, treat each pair as a point in 2-D, and turn it by `position × frequency`. Here is the pair (dim 0, dim 2) of a `D = 4` head with `x = [1, 0, 0, 0]`, frequency 1 radian per position:

```
position 0:  ( 1.000, 0.000)        b
position 1:  ( 0.540, 0.841)        ^   pos 2 .  . pos 1
position 2:  (-0.416, 0.909)        |  .           .
position 3:  (-0.990, 0.141)   pos 3 .             . pos 0 (1, 0)
                                    +----------------> a
```

Rotation keeps lengths, and the dot product of two rotated vectors depends only on the *difference* of their angles. So the score between a query at position m and a key at position n depends only on `m − n`. With a random q and k (`D = 8`): `q@5 · k@2 = -3.7240`, `q@15 · k@12 = -3.7240`, `q@5 · k@4 = -2.5148`.

Each pair turns at its own speed: `inv_freq[i] = 1 / theta^(2i / D)`. For SmolLM (D = 64) pair 0 turns once every 6.3 positions; pair 31 takes 47,117 positions. Fast pairs tell neighbours apart, slow pairs carry long distances.

**Which dimensions form a pair?** The RoPE paper pairs neighbours (0, 1), (2, 3), ... Hugging Face's Llama pairs dimension `i` with `i + D/2`: (0, 32), (1, 33), ... The trained q and k weights were permuted to match, so we must use the "rotate half" layout.

#### The obvious attempt

Three real bugs, in order of appearance.

**`D/2` as a slice index:**

```python
# not-solution
def rotate_half(x):
    D = x.shape[-1]
    return np.concatenate([-x[..., D/2:], x[..., :D/2]], axis=-1)
```

```
TypeError: slice indices must be integers or None or have an __index__ method
```

In Python 3, `/` always returns a float: `8 / 2` is `4.0`. Slices need `//`.

**Concatenating on the wrong axis.** Without `axis=-1`, `np.concatenate` joins along axis 0, the heads. Each half is `(H, T, D/2)`, so the result is `(2H, T, D/2)`:

```
ValueError: operands could not be broadcast together with shapes (2,1,4) (1,8)
```

**`+ sin` instead of `* sin`:**

```python
# not-solution
out = x * cos[positions] + rotate_half(x) + sin[positions]
```

This one runs. Four `TestRope` tests fail. At position 0, where nothing should change, `x = [1, 0, 0, 0, 0, 0, 0, 0]` becomes `[1, 0, 0, 0, 1, 0, 0, 0]`: `rotate_half(x)` is added unscaled. On the real model the NLL goes from 1.504 to 3.222, and the reply becomes ` the capital of the country of`.

#### The fix

```python
def rope_tables(head_dim, max_pos, theta=10000.0):
    inv_freq = 1 / theta ** (np.arange(0, head_dim, 2) / head_dim)  # (D/2,)
    angles = np.outer(np.arange(max_pos), inv_freq)                 # (max_pos, D/2)
    angles = np.concatenate([angles, angles], axis=-1)              # (max_pos, D)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(x, cos, sin, positions):
    return x * cos[positions] + rotate_half(x) * sin[positions]
```

1. **`inv_freq`** is `[1, 0.1, 0.01, 0.001]` for `D = 8`. `np.outer` makes the `(max_pos, D/2)` table of angles `position × inv_freq`.
2. **`concatenate([angles, angles])`** repeats the angles so dimension `i` and `i + D/2` share one. `test_tables` checks `cos[:, :4] == cos[:, 4:]`.
3. **`rotate_half`** turns `[1, 2, 3, 4, 5, 6, 7, 8]` into `[-5, -6, -7, -8, 1, 2, 3, 4]`. Write the formula out for one pair `(a, b) = (x[i], x[i + D/2])`: the first half gives `a cos − b sin`, the second `b cos + a sin`. That is exactly the 2-D rotation. Both `//` and `axis=-1` are required, as shown above.
4. **`cos[positions]`** picks one row per token: `(T, D)`. It broadcasts against `x` of shape `(H, T, D)` from the right, so every head gets the same angles.
5. **Positions are absolute.** We pass the real position of each row (later, `start + 0, 1, ...` when a cache holds `start` tokens). The relative-position property comes out of the dot product, not from passing offsets.

With the paper's neighbour pairing instead, only `test_pairs_i_with_i_plus_half` fails, and on the real model the NLL doubles to 3.070 (it still answers ` Paris.`). With no RoPE at all: 3.558.

<details><summary>Going deeper</summary>

- **Why 10,000?** It only sets the slowest frequency. Long-context tricks (NTK, YaRN) change the frequencies of a trained model so far positions look like ones it has seen.
- **Why does Hugging Face use rotate-half?** It needs only slices and one concatenate, no interleaved indexing. Meta's original Llama code used the neighbour pairing on complex numbers; the conversion script permutes the rows of `wq` and `wk` so both give the same scores.
</details>

> **Remember:** angles = position × `1/theta^(2i/D)`, duplicated across the two halves. `out = x·cos + rotate_half(x)·sin`, with `//` for the half and `axis=-1` for the concatenate. Dimension `i` pairs with `i + D/2`.

#### Trace it

`D = 4`, so `inv_freq = [1, 0.01]`. At position 1: `cos = [0.5403, 0.99995, 0.5403, 0.99995]`, `sin = [0.8415, 0.0100, 0.8415, 0.0100]`. Rotate `x = [1, 2, 3, 4]`.

| | dim 0 | dim 1 | dim 2 | dim 3 |
|---|---|---|---|---|
| `rotate_half(x)` | ? | ? | ? | ? |
| `out` | ? | ? | ? | ? |

<details><summary>Answers</summary>

`rotate_half(x) = [-3, -4, 1, 2]`. `out = [1(0.5403) − 3(0.8415), 2(0.99995) − 4(0.0100), 3(0.5403) + 1(0.8415), 4(0.99995) + 2(0.0100)] = [-1.9841, 1.9599, 2.4624, 4.0198]`.
</details>

#### Questions

1. `test_rope_has_no_absolute_position` feeds `[5, 5, 5]` and expects three identical output rows. Why does RoPE give that, and GPT-2 not?
   <details><summary>Answer</summary>Token `t` attends to keys 0..t, all made from the same embedding, so all values are equal and the output is that value whatever the weights. Rotation changes the scores but not the values. GPT-2 adds a different `wpe` row to each copy before anything else, so the rows differ.</details>
2. Why rotate q and k but not v?
   <details><summary>Answer</summary>Position only needs to affect *which* tokens are attended to: the scores `q · k`. The values are what gets mixed, and rotating them would scramble the content by position.</details>
3. `test_rotation_keeps_length` fails with `+ sin`. Why does a real rotation keep the length?
   <details><summary>Answer</summary>Each pair becomes `(a cos − b sin, b cos + a sin)`, whose squared length is `(a² + b²)(cos² + sin²) = a² + b²`.</details>

#### Further reading

- [Rotary Embeddings: A Relative Revolution (EleutherAI)](https://blog.eleuther.ai/rotary-embeddings/): the derivation of why scores depend only on `m − n`, with GPT-NeoX code. ~15 min.
- [RoFormer (arXiv 2104.09864)](https://arxiv.org/abs/2104.09864): the original RoPE paper. ~3 min for the abstract.
- [Rotation matrix (Wikipedia)](https://en.wikipedia.org/wiki/Rotation_matrix): "In two dimensions", the 2×2 matrix behind `rotate_half`. ~5 min.

---

## Step 3: grouped-query attention
### `repeat_kv` / `attention`

> **The big idea:** several query heads share one key/value head, so the cache stores 3 heads instead of 9; we copy each k/v head up to the query count just before the scores.

**Before you start:** Sprint 5's KV cache (`update`, `advance`, the mask offset) and Step 2.

#### The problem

During decode, every step reads the whole KV cache. With 9 k/v heads, SmolLM would store 138,240 bytes per token; at its 2,048-token context that is 283 MB, more than half the weights. GQA keeps 9 query heads but only 3 k/v heads: 46,080 bytes per token, 94 MB at full context. `wk` shrinks from (576, 576) to (192, 576).

```
query heads   q0  q1  q2 | q3  q4  q5 | q6  q7  q8
                  │      |     │      |     │
k/v heads        kv0     |    kv1     |    kv2        query head h uses kv head h // 3
```

The scores still need one k per query head, so we expand `(KVH, T, D)` to `(H, T, D)` right before `q @ k.T`.

#### The obvious attempt

**`np.tile` to make copies.** It copies the whole stack: heads `kv0 kv1 kv0 kv1`. With `KVH = 2, n_rep = 3`, `np.repeat` gives head ids `[0, 0, 0, 3, 3, 3]` (first elements) and `np.tile` gives `[0, 3, 0, 3, 0, 3]`. `test_repeat_kv` and `test_gqa_equals_mha_with_shared_weights` fail; the attention output changes by up to 2.40 (outputs average 0.83 in size). No shape error: every query head just reads the wrong key.

**Positions that ignore the cache.** Writing `positions = np.arange(T)` works without a cache. With one, a new token at position 4 gets rotated as position 0, so its distances to cached keys are wrong. `test_cache_stores_kv_heads_only` fails (max difference 1.16), as does `test_cached_equals_full` (2.46).

#### The fix

```python
def repeat_kv(x, n_rep):
    if n_rep == 1:
        return x
    return np.repeat(x, n_rep, axis=0)


def attention(x, p, i, cfg, cos, sin, cache=None):
    T = x.shape[0]
    H, KVH, D = cfg.n_head, cfg.n_kv_head, cfg.head_dim
    q = (x @ p[f"layers.{i}.wq"].T).reshape(T, H, D).transpose(1, 0, 2)    # (H, T, D)
    k = (x @ p[f"layers.{i}.wk"].T).reshape(T, KVH, D).transpose(1, 0, 2)  # (KVH, T, D)
    v = (x @ p[f"layers.{i}.wv"].T).reshape(T, KVH, D).transpose(1, 0, 2)  # (KVH, T, D)

    start = cache.length if cache is not None else 0
    positions = np.arange(start, start + T)
    q = apply_rope(q, cos, sin, positions)
    k = apply_rope(k, cos, sin, positions)
    if cache is not None:
        k, v = cache.update(i, k, v)          # (KVH, start + T, D)

    k = repeat_kv(k, H // KVH)                # (H, start + T, D)
    v = repeat_kv(v, H // KVH)
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)
    mask = np.triu(np.ones((T, k.shape[1]), dtype=bool), k=start + 1)
    scores = np.where(mask, -np.inf, scores)
    out = softmax(scores) @ v                 # (H, T, D)
    out = out.transpose(1, 0, 2).reshape(T, H * D)
    return (out @ p[f"layers.{i}.wo"].T).astype(np.float32)
```

With the test config (`dim 16, H = 4, KVH = 2, D = 4`) and `T = 6`:

1. **`np.repeat(x, n_rep, axis=0)`** copies each head in place, so query head `h` meets kv head `h // n_rep`. That's the pairing the checkpoint was trained with. Returning `x` itself when `n_rep == 1` (plain MHA) skips a copy; the test checks `repeat_kv(x, 1) is x`.
2. **Different head counts for q and k.** `x @ wq.T` is `(6, 16)` → `(4, 6, 4)`; `x @ wk.T` is `(6, 8)` → `(2, 6, 4)`. The reshape-then-transpose is Sprint 4's split into heads.
3. **`positions = start + arange(T)`**, then RoPE on q and k **before** `cache.update`. The cache stores keys already rotated at their own positions, so old keys never need rotating again.
4. **The cache holds KVH heads.** `new_cache()` builds Sprint 5's cache with `n_kv_head`, shape `(2, 2, 32, 4)` here: (layers, KVH, max_len, D). That is where the memory saving lives. We repeat only the copy we compute with.
5. **The mask offset `k=start + 1`** is Sprint 5's: new row `t` may see keys up to `start + t`. With `k=1`, the cached test fails (max difference 2.73).

`test_gqa_equals_mha_with_shared_weights` shows what GQA is: 4 query heads sharing 2 k/v heads give the same output (to 1e-5) as ordinary attention with 4 k/v heads where each pair is a copy. GQA is weight sharing, trained in from the start.

<details><summary>Going deeper</summary>

- **MQA** is the extreme case, KVH = 1. GQA sits between MQA and MHA; the GQA paper shows it keeps quality close to MHA at close to MQA's speed.
- Real inference engines don't materialise the repeated copy; they index kv head `h // n_rep` inside the attention kernel. `repeat_kv` costs memory traffic only in our NumPy version.
</details>

> **Remember:** k and v have KVH heads, are rotated at their real positions, and are cached that way. Expand them to H heads with `np.repeat` on axis 0 (not `tile`) just before the scores.

#### Trace it

SmolLM: `dim 576, H = 9, KVH = 3, D = 64`. A cache holds 10 tokens and we pass `T = 1`.

| array | shape |
|---|---|
| `q` after transpose | ? |
| `k` after `cache.update` | ? |
| `k` after `repeat_kv` | ? |
| `scores` | ? |
| return value | ? |

<details><summary>Answers</summary>

`(9, 1, 64)`, `(3, 11, 64)`, `(9, 11, 64)`, `(9, 1, 11)`, `(1, 576)`. `positions = [10]`.
</details>

#### Questions

1. Which kv head does query head 7 of SmolLM use?
   <details><summary>Answer</summary>`7 // 3 = 2`.</details>
2. Why not store the repeated `(H, ...)` keys in the cache, to avoid repeating at every step?
   <details><summary>Answer</summary>Then the cache would be 3× bigger (138,240 bytes per token instead of 46,080), which is exactly what GQA was meant to save. Decode is limited by bytes read, so the repeat is the cheaper side.</details>
3. Why must RoPE be applied to k *before* `cache.update`, and not to the whole cached k afterwards?
   <details><summary>Answer</summary>The cached keys were already rotated at their own positions. Rotating them again would rotate them twice. Rotating before storing means each key is rotated exactly once, at its real position.</details>

#### Further reading

- [GQA (arXiv 2305.13245)](https://arxiv.org/abs/2305.13245): defines grouped-query attention as "an intermediate number of key-value heads". ~3 min.
- [`modeling_llama.py` (Hugging Face)](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py): search `rotate_half`, `repeat_kv` and `LlamaRMSNorm` to see the PyTorch versions of Steps 1–3. ~10 min.
- [NumPy `repeat`](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html): the `axis` argument, with `tile` under "See also". ~3 min.

---

## Step 4: renaming Hugging Face's weights
### `map_hf_names`

> **The big idea:** translate every checkpoint name to ours, drop the ones we don't need on purpose, and refuse anything missing, extra or the wrong shape.

**Before you start:** Sprint 4's loader, which did the same for GPT-2.

#### The problem

The checkpoint has 272 tensors with names like `model.layers.3.mlp.up_proj.weight`. Our code reads `p["layers.3.w_up"]`. Two kinds of names may also appear and must be dropped: `lm_head.weight` when the head is tied to the embedding, and `...rotary_emb.inv_freq` (a RoPE table some exports save; we build our own). SmolLM's file has neither; the test's synthetic checkpoint has both.

```
model.embed_tokens.weight                        -> embed           (49152, 576)
model.norm.weight                                -> norm            (576,)
model.layers.{i}.input_layernorm.weight          -> layers.{i}.attn_norm
model.layers.{i}.post_attention_layernorm.weight -> layers.{i}.mlp_norm
model.layers.{i}.self_attn.q_proj.weight         -> layers.{i}.wq   (576, 576)
model.layers.{i}.self_attn.k_proj.weight         -> layers.{i}.wk   (192, 576)  GQA
model.layers.{i}.mlp.gate_proj.weight            -> layers.{i}.w_gate (1536, 576)
lm_head.weight                                   -> lm_head, or dropped if tied
...rotary_emb.inv_freq                           -> dropped
```

`HF_NAMES` (given) holds the part after `model.` or `model.layers.{i}.`.

#### The obvious attempt

Rename what we recognise, ignore the rest:

```python
# not-solution
def map_hf_names(tensors, cfg):
    out = {}
    for name, arr in tensors.items():
        short = name.replace("model.", "")
        if short.startswith("layers."):
            _, i, rest = short.split(".", 2)
            if rest in HF_NAMES:
                out[f"layers.{i}.{HF_NAMES[rest]}"] = arr
        elif short in HF_NAMES:
            out[HF_NAMES[short]] = arr
        elif name == "lm_head.weight":
            out["lm_head"] = arr
    return out
```

Two of four `TestLoading` tests fail. `test_maps`: `Items in the first set but not the second: 'lm_head'` (a tied model keeps a head it shouldn't). `test_strict`: `KeyError not raised` for a missing `up_proj`. A missing weight would only show up later as a `KeyError` deep inside `forward`. An unknown tensor (the test adds a `q_norm`) would be silently ignored, and a model that needs it would run and produce nonsense.

#### The fix

```python
def map_hf_names(tensors, cfg):
    out = {}
    for name, arr in tensors.items():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name == "lm_head.weight":
            if cfg.tied:
                continue
            ours = "lm_head"
        elif name.startswith("model.layers."):
            _, _, i, rest = name.split(".", 3)
            if rest not in HF_NAMES:
                raise ValueError(f"unknown tensor {name}")
            ours = f"layers.{i}.{HF_NAMES[rest]}"
        elif name.startswith("model.") and name[len("model."):] in HF_NAMES:
            ours = HF_NAMES[name[len("model."):]]
        else:
            raise ValueError(f"unknown tensor {name}")
        out[ours] = np.asarray(arr, dtype=np.float32)

    expected = expected_shapes(cfg)
    for ours, shape in expected.items():
        if ours not in out:
            raise KeyError(f"missing {ours}")
        if out[ours].shape != shape:
            raise ValueError(f"{ours}: expected {shape}, got {out[ours].shape}")
    extra = set(out) - set(expected)
    if extra:
        raise ValueError(f"unexpected tensors {sorted(extra)}")
    return out
```

1. **Drops are explicit.** Only `inv_freq` and a tied `lm_head` are skipped, by exact rule. Everything else is either renamed or rejected.
2. **`name.split(".", 3)`** cuts at most 3 times: `"model.layers.3.mlp.up_proj.weight"` → `["model", "layers", "3", "mlp.up_proj.weight"]`, so the dotted rest stays whole for the `HF_NAMES` lookup.
3. **Three checks against `expected_shapes(cfg)`:** missing → `KeyError`, wrong shape → `ValueError`, extra → `ValueError`. The shape check catches a config mismatch: a `k_proj` of (16, 16) where GQA expects (8, 16) means the config's `n_kv_head` doesn't match the file.
4. **`np.asarray(..., dtype=np.float32)`** guarantees float32. SmolLM's file is already F32 (538 MB), but `test_through_a_file` saves the norm in bfloat16, which Sprint 4's loader widens.

> **Remember:** rename, drop only on purpose, then check the result against `expected_shapes`: missing is a `KeyError`, unknown or misshaped is a `ValueError`.

#### Trace it

What does each name become (TINY config, tied)?

| HF name | ours |
|---|---|
| `model.layers.1.post_attention_layernorm.weight` | ? |
| `model.layers.0.self_attn.o_proj.weight` | ? |
| `lm_head.weight` | ? |
| `model.layers.0.self_attn.q_norm.weight` | ? |

<details><summary>Answers</summary>

`layers.1.mlp_norm`; `layers.0.wo`; dropped (tied); `ValueError: unknown tensor model.layers.0.self_attn.q_norm.weight`.
</details>

#### Questions

1. SmolLM has 272 tensors. Check the count from the config.
   <details><summary>Answer</summary>9 per layer (2 norms, 4 attention, 3 MLP) × 30 = 270, plus `embed_tokens` and `norm` = 272. No `lm_head` because it's tied.</details>
2. Why is a silent extra tensor worse than a crash?
   <details><summary>Answer</summary>The model still runs, so nothing tells you that part of the architecture (an extra norm, a bias) is missing from your code. You get worse text and no error.</details>

---

## Step 5: the whole model
### `Llama.forward`

> **The big idea:** Sprint 4's forward loop with the new parts plugged in: no position table, two RMSNorms per block, and one `cache.advance` after the last layer.

**Before you start:** Steps 1–4, and Sprint 5's `forward_cached`.

#### The problem

We have every part. The loop must embed the ids, run 30 blocks, normalize, and project to the vocabulary. With a cache, `forward` receives only the new ids, and every layer must write its k and v at the same positions.

#### The obvious attempt

Advance the cache inside the layer loop, right after attention writes to it:

```python
# not-solution
for i in range(c.n_layer):
    x = x + attention(rms_norm(x, p[L + "attn_norm"], c.eps), p, i, c, self.cos, self.sin, cache)
    if cache is not None:
        cache.advance(len(ids))
    ...
```

With 2 layers, 5 ids leave `cache.length` at **10**. Layer 1 reads `cache.length` as its start, so it rotates its keys at positions 5..9 and writes them in the wrong slots. `test_cached_equals_full` fails, and `test_generate_runs` crashes: `ValueError: cache full: 7 + 1 > max_len 7`.

#### The fix

```python
# inside class Llama
def __init__(self, cfg, params):
    self.cfg, self.p = cfg, params
    self.cos, self.sin = rope_tables(cfg.head_dim, cfg.max_pos, cfg.rope_theta)

def forward(self, ids, cache=None):
    c, p = self.cfg, self.p
    x = p["embed"][np.asarray(ids)]                     # (T, dim)
    for i in range(c.n_layer):
        L = f"layers.{i}."
        h = rms_norm(x, p[L + "attn_norm"], c.eps)
        x = x + attention(h, p, i, c, self.cos, self.sin, cache)
        h = rms_norm(x, p[L + "mlp_norm"], c.eps)
        x = x + swiglu(h, p[L + "w_gate"], p[L + "w_up"], p[L + "w_down"])
    if cache is not None:
        cache.advance(len(ids))
    x = rms_norm(x, p["norm"], c.eps)
    head = p["embed"] if c.tied else p["lm_head"]
    return (x @ head.T).astype(np.float32)              # (T, vocab)
```

1. **`rope_tables` once, in `__init__`.** For SmolLM that's two (2048, 64) tables, reused by every layer and every call.
2. **No position vector.** `x` is just the embedding rows. Position enters only through RoPE inside attention.
3. **Pre-norm blocks.** Each sublayer reads `rms_norm(x)` but adds into the un-normalized `x`, as in GPT-2. Each block has its own two norm weights.
4. **`cache.advance` once, after all layers.** Every layer must see the same `cache.length` (the position of the first new token).
5. **The tied head.** `x @ embed.T`: the embedding matrix (49152, 576) doubles as the output projection, saving 28.3M weights.

`test_rope_has_no_absolute_position` checks the consequence of point 2: `forward([5, 5, 5])` gives three identical rows, while `forward([5, 6])[-1]` differs from `forward([6, 5])[-1]`, so order still matters.

> **Remember:** embed, 30 × (norm → attention → add, norm → SwiGLU → add), norm, tied head. Advance the cache once per call, after the last layer.

#### Trace it

`TINY` config (vocab 30, dim 16, 2 layers). Fill in after each call on a fresh cache.

| call | logits shape | `cache.length` after |
|---|---|---|
| `forward([3, 1, 4, 1, 5], c)` | ? | ? |
| `forward([9], c)` | ? | ? |
| `forward([2], c)` | ? | ? |

<details><summary>Answers</summary>

`(5, 30)`, 5; `(1, 30)`, 6; `(1, 30)`, 7. In the `[9]` call, `positions = [5]`.
</details>

#### Questions

1. SmolLM has 134,515,008 weights. How many are the embedding, and how many in one block?
   <details><summary>Answer</summary>Embedding: 49,152 × 576 = 28,311,552. One block: 2 × 576² (wq, wo) + 2 × 192 × 576 (wk, wv) + 3 × 576 × 1536 (MLP) + 2 × 576 (norms) = 3,540,096. Total: 28,311,552 + 30 × 3,540,096 + 576 (final norm) = 134,515,008.</details>
2. What would go wrong if `forward` forgot `cache.advance` entirely?
   <details><summary>Answer</summary>`cache.length` stays 0, so every call writes at position 0 and rotates as position 0. Only `test_cached_equals_full` catches it: after 5 ids the length is 0, not 5.</details>

---

## Step 6: the tokenizer.json loader
### `HFTokenizer.from_tokenizer_json` / `pre_tokenize`

> **The big idea:** the BPE is Sprint 4's; only the file format and the first split change, and SmolLM splits every digit on its own.

**Before you start:** Sprint 4's `GPT2Tokenizer` (ranks, `_encode_chunk`, `_pattern`).

#### The problem

SmolLM ships one `tokenizer.json` instead of GPT-2's `vocab.json` + `merges.txt`:

```
model.vocab    {"Ġt": ..., ...}               49,152 entries
model.merges   ["Ġ t", "Ġ a", "i n", ...]      48,900, in rank order
added_tokens   [{"id": 0, "content": "<|endoftext|>"}, {"id": 1, "content": "<|im_start|>"}, ...]   17
pre_tokenizer  Sequence[ Digits(individual_digits=True), ByteLevel(use_regex=True) ]
```

The pre-tokenizer reads: first cut out every digit on its own, then run GPT-2's regex on each remaining piece. GPT-2 and SmolLM see numbers very differently:

```
text                GPT-2 tokens                          SmolLM tokens
"in 1994."          in | " 1994" | .                      in | " " | 1 | 9 | 9 | 4 | .
" 12345 + 67890"    " 123" | 45 | " +" | " 6" | 78 | 90   " " 1 2 3 4 5 " +" " " 6 7 8 9 0
```

GPT-2 cuts `12345` as `123|45` and `67890` as `6|78|90`, so the same digit lands in different tokens depending on its neighbours. With one token per digit, column-by-column arithmetic is something the model can learn.

#### The obvious attempt

**Reuse GPT-2's split.** `self._pattern.findall("in 1994.")` gives `['in', ' 1994', '.']`. `test_digits_split_one_by_one` fails.

**Split first without a capture group.** `re.split(r"\d", "in 1994.")` gives `['in ', '', '', '', '.']`: the digits are gone. With a capture group, `re.split(r"(\d)", ...)` keeps them: `['in ', '1', '', '9', '', '9', '', '4', '.']`.

**GPT-2's regex first, then split digits.** It passes all the tests, but differs from the real tokenizer when whitespace sits before a number. On `"a  1"` (two spaces), Hugging Face's own `tokenizers` library pre-tokenizes to `a | "  " | 1` (`ĠĠ` is one token). GPT-2-first gives `a | " " | " " | 1`: one token too many. The file says Digits first, so we do Digits first.

**Merges as strings only.** `m.split(" ", 1)` on a list merge raises `AttributeError: 'list' object has no attribute 'split'`. Newer files store merges as `["a", "b"]`.

#### The fix

`hf_tokenizer.py` already defines `DIGIT = re.compile(r"\d")`.

```python
# inside class HFTokenizer
@classmethod
def from_tokenizer_json(cls, path):
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    vocab = dict(j["model"]["vocab"])
    merges = [
        tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m)
        for m in j["model"]["merges"]
    ]
    for t in j.get("added_tokens", []):
        vocab[t["content"]] = t["id"]
    tok = cls(vocab, merges)
    tok.eot_id = vocab.get("<|endoftext|>")
    return tok

def pre_tokenize(self, text):
    out = []
    for piece in re.split(r"(\d)", text):
        if not piece:
            continue
        if DIGIT.fullmatch(piece):
            out.append(piece)
        else:
            out.extend(self._pattern.findall(piece))
    return out
```

1. **Both merge formats.** `"a b"` splits at the first space (`split(" ", 1)`); a list is already the pair. Either way, Sprint 4's constructor gets tuples in rank order.
2. **Added tokens go into the vocab.** `<|endoftext|>` is id 0 in SmolLM. Without this, `eot_id` would be `None` and generation would never stop on end-of-text.
3. **`re.split(r"(\d)", text)`**: the parentheses make a capture group, so each digit is returned as its own piece. Between neighbouring digits it returns `""`. We skip those for clarity (`findall("")` would return `[]` anyway).
4. **Digits stay as they are; other pieces go through GPT-2's regex.** `"in "` becomes `in`, `" "`. Nothing is lost: `"".join(pre_tokenize(s)) == s` for every test string, emoji and accents included.

`encode` (given) runs `_encode_chunk` on each piece. On the real file, `encode("in 1994.")` is `[254, 216, 33, 41, 41, 36, 30]`, and on 7 test strings, including `"a  1"` and the 266-byte test paragraph, our ids equal those of Hugging Face's `tokenizers` library.

> **Remember:** read vocab, merges (strings or lists) and added tokens from one JSON file. Pre-tokenize by splitting out each digit with a capture group, then run GPT-2's regex on the rest, in that order.

#### Trace it

| text | `re.split(r"(\d)", text)` | `pre_tokenize(text)` |
|---|---|---|
| `"x2y"` | `['x', '2', 'y']` | `['x', '2', 'y']` |
| `"3.14"` | ? | ? |
| `"  42  "` | ? | ? |

<details><summary>Answers</summary>

`"3.14"`: `['', '3', '.', '1', '', '4', '']` → `['3', '.', '1', '4']`. `"  42  "`: `['  ', '4', '', '2', '  ']` → `['  ', '4', '2', '  ']`.
</details>

#### Questions

1. GPT-2 encodes `" 1994"` and `" 1995"` as single tokens (9162 and 8735). What does the model have to learn that SmolLM's model gets for free?
   <details><summary>Answer</summary>That 9162 and 8735 are neighbouring years that share three digits. As single ids they look unrelated; SmolLM sees `1 9 9 4` and `1 9 9 5`, which share their first three tokens.</details>
2. What's the cost of splitting digits?
   <details><summary>Answer</summary>More tokens for the same text: `" 12345 + 67890"` is 6 tokens for GPT-2 and 13 for SmolLM. More tokens means more decode steps and more KV cache.</details>

#### Further reading

- [Python `re.split`](https://docs.python.org/3/library/re.html#re.split): capture groups keep the separators, and empty strings at the edges. ~3 min.
- [Hugging Face tokenizers: pre-tokenizers](https://huggingface.co/docs/tokenizers/main/en/api/pre-tokenizers): `Digits(individual_digits)` and `Sequence`, the two parts of SmolLM's pre-tokenizer. ~5 min.

---

## Step 7: the real SmolLM tests

> **The big idea:** if every piece matches the checkpoint's conventions, a 2024 model runs on our NumPy code and knows that Paris is the capital of France.

`make test-real` (4 tests) loads SmolLM-135M and checks:

| test | measured |
|---|---|
| `test_tokenizer` | `"Hello world"` → `[19556, 905]`; `"in 1994."` → `[254, 216, 33, 41, 41, 36, 30]`; the paragraph round-trips |
| `test_parameter_count` | 134,515,008 |
| `test_perplexity` | 1.504 nats per token on the 66-token paragraph (limit 2.0) |
| `test_knows_paris` | `" Paris."` |

Most of the bugs in this guide show up here as a higher NLL on the same paragraph:

| change | NLL | "The capital of France is" → |
|---|---|---|
| correct | 1.504 | ` Paris. It is the largest` |
| RoPE with the paper's pairing | 3.070 | ` Paris.\nThe capital of` |
| `+ sin` in `apply_rope` | 3.222 | ` the capital of the country of` |
| no RoPE at all | 3.558 | ` Paris, the capital of France` |
| `rms_norm` without `w` | 62.86 | `roximately BotsijuanailantroCHANTABILITYilantro` |
| `w` inside the sqrt | nan | `<|endoftext|>` × 6 |

The model can still say "Paris" with broken positions, because the answer barely depends on word order. The NLL is the honest test.

> **Remember:** the real tests are the only ones that catch a misplaced RMSNorm weight or the wrong RoPE pairing on real weights. Compare NLL, not one generated answer.

#### Questions

1. Why is "the reply still says Paris" a weak check for the RoPE layout?
   <details><summary>Answer</summary>"France" and "capital" in the prompt point to Paris whatever their order. The NLL over 66 tokens averages over many predictions that do depend on order, and it doubles (1.504 → 3.070).</details>
2. With `w` inside the square root, why is the output exactly `<|endoftext|>` every time?
   <details><summary>Answer</summary>All logits are `nan`. `argmax` of an all-`nan` row returns index 0, and id 0 is `<|endoftext|>`.</details>

---

## Running the benchmarks

### `make compare`

GPT-2 small vs SmolLM-135M: bits per byte on two texts, decode speed, and KV cache bytes per token. It needs Sprint 4's GPT-2 download too, and takes 2–3 minutes. We did not run it for this guide, because a training run was using the machine. These are the README's numbers ("Yours (M4 Pro)", 2026-12-08, measured **while the Sprint 6.5 training run was using the GPU**):

| Model | Params | bpb WikiText-103 | bpb this repo's READMEs | tokens/sec | KV bytes/token |
|---|---|---|---|---|---|
| GPT-2 small (2019) | 124M | **1.138** | 1.799 | 179 | 73,728 |
| SmolLM-135M (2024) | 135M | 1.172 | **1.442** | 117 | 46,080 |

- **bpb (bits per byte):** quality, lower is better. Fair across the two tokenizers. Fixed for a given text, so the machine's load doesn't affect it. The README text changes as sprints are added, so compare the two models within one run.
- **tokens/sec:** 32 cached decode steps with a 64-token prompt. **Depends on the machine and its load**; these were measured while training ran. Compare the ratio: GPT-2 is 1.5× faster.
- **KV bytes/token:** computed from the config (`2 × layers × kv heads × D × 4`). Fixed.

What each tells you:

- **WikiText:** about even (GPT-2 is 3% better). GPT-2's training text (web pages linked from Reddit) is closer to Wikipedia than SmolLM's (educational web pages, synthetic textbooks, Python).
- **READMEs:** SmolLM uses 0.36 fewer bits per byte on technical prose neither model saw. The architecture matters less here than the training data.
- **Speed:** SmolLM has 30 narrow layers against GPT-2's 12 wide ones. More sequential steps, each too small to keep the CPU busy.
- **KV cache:** 37% smaller despite 2.5× the layers. That's GQA.

#### Questions

1. SmolLM has more layers than GPT-2 but a smaller KV cache. Show the arithmetic.
   <details><summary>Answer</summary>GPT-2: 2 × 12 layers × 768 (12 heads × 64) × 4 bytes = 73,728. SmolLM: 2 × 30 × 192 (3 kv heads × 64) × 4 = 46,080. 30 × 192 = 5,760 floats per k or v, against 12 × 768 = 9,216.</details>
2. Why is bits per byte fairer than nats per token when comparing these two models?
   <details><summary>Answer</summary>The tokenizers cut text differently (SmolLM splits digits, so it uses more tokens for numbers). Per-token loss would reward the tokenizer with longer tokens. Per byte, both are measured on the same text.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `rms_norm` / `silu` / `swiglu`

| Step | Purpose | Without it |
|---|---|---|
| `+ eps` inside the sqrt | no division by zero; matches training | eps=0: zero row → `nan`; eps outside: tiny vectors blown up (0.99 vs 0.30) |
| `* w` outside the sqrt | per-dimension scale | inside: real NLL `nan` (negative weights); missing: NLL 62.86 |

### `rope_tables` / `apply_rope`

| Step | Purpose | Without it |
|---|---|---|
| `concatenate([angles, angles])` | dims `i` and `i + D/2` share an angle | tables are (32, 4): `(1,1,8)` vs `(1,4)` broadcast `ValueError` |
| `// 2` in `rotate_half` | integer slice | `TypeError: slice indices must be integers` |
| `axis=-1` in `rotate_half` | join halves within each vector | `(2,1,4)` vs `(1,8)` broadcast `ValueError` |
| `* sin` | rotation | `+ sin`: 4 `TestRope` failures, real NLL 3.222 |
| rotate-half pairing | match the checkpoint | paper pairing: real NLL 3.070 |

### `repeat_kv` / `attention`

| Step | Purpose | Without it |
|---|---|---|
| `np.repeat(..., axis=0)` | query head `h` → kv head `h // n_rep` | `np.tile`: wrong pairing, output off by up to 2.40 |
| `return x` when `n_rep == 1` | no copy for MHA | `test_repeat_kv` (`is x`) fails |
| `positions = start + arange(T)` | real positions with a cache | cached ≠ full (max diff 1.16) |
| mask `k=start + 1` | causal with an offset | cached ≠ full (max diff 2.73) |

### `map_hf_names`

| Step | Purpose | Without it |
|---|---|---|
| drop `inv_freq`, tied `lm_head` | not weights we use | `test_maps`: extra `'lm_head'` |
| `KeyError` for missing | fail at load time | `test_strict`: `KeyError not raised` |
| `ValueError` for shape / unknown | config and architecture mismatches | silently wrong model |

### `Llama.forward`

| Step | Purpose | Without it |
|---|---|---|
| `cache.advance` once, after the loop | every layer writes the same slots | in the loop: length 10 after 5 ids, "cache full" |
| tied head `x @ embed.T` | reuse the embedding | `KeyError: 'lm_head'` on SmolLM |

### `HFTokenizer`

| Step | Purpose | Without it |
|---|---|---|
| merges as `"a b"` or `["a", "b"]` | both file versions | `AttributeError: 'list' object has no attribute 'split'` |
| added tokens into the vocab | `eot_id = 0` | `AssertionError: None != 0` |
| `re.split(r"(\d)")` | each digit its own chunk | `\d` without `()`: digits lost |
| digits first, then GPT-2's regex | the file's order | GPT-2 first: `"a  1"` gets one token too many |

---

## Notes on the scaffold (for the maintainer)

- **`TestOps` doesn't catch a misplaced RMSNorm weight or eps.** Both tests use `w = np.ones(...)`. `x / np.sqrt(ms * w + eps)`, `x / (np.sqrt(ms) + eps) * w`, and the combined `x / np.sqrt(ms * w) + eps` all pass the 26 tests. On the real model the `w`-inside versions give NLL `nan`. A test with `w = [2.0, -0.5]` would catch it.
- **Eps outside the square root is invisible on SmolLM** (NLL 1.5044351 vs 1.5044334), because the smallest input RMS on the test paragraph is 0.12. Only a tiny-input test would catch it, e.g. `[[1e-3, -1e-3]]` → 0.3015 (correct) vs 0.9901.
- **Only `test_pairs_i_with_i_plus_half` catches the paper's RoPE pairing** (1 of 26 failures), and `test_knows_paris` still passes with it (` Paris.\nThe capital of`). `test_perplexity` would catch it (3.070 > 2.0).
- **SmolLM's file has no `lm_head.weight` and no `inv_freq`** (272 tensors). Those branches of `map_hf_names` are only exercised by the synthetic `TestLoading` checkpoint.
- **`config.json` says `torch_dtype: bfloat16`, but `model.safetensors` stores F32** (538,090,408 bytes). That's why the README's download is ~540 MB, not ~270 MB.
- **Skipping empty pieces in `pre_tokenize` is optional**: `self._pattern.findall("")` returns `[]`, so the tests pass without it.
- **GPT-2-regex-first-then-digits passes all four `TestHFTokenizer` tests** but differs from the real tokenizer on `"a  1"` (and `"  42  "`). `test_real_smollm` doesn't use such a string. A `pre_tokenize("a  1") == ['a', '  ', '1']` check would pin the order.
- **The README's "Yours (M4 Pro)" tokens/sec (179 / 117) were measured during the Sprint 6.5 training run**, as the README itself says. Re-run `make compare` on an idle machine before quoting speeds in the post. The README's KV column (72 KB / 45 KB) is in KiB: 73,728 / 46,080 bytes.
- **`src/engine.py` (`SmolLMEngine`) has no tests**; only `make serve` exercises it.
- **The Makefile calls `python3`, not `.venv/bin/python`**, so `make test` uses whichever Python is first on `PATH`.

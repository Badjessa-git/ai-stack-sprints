# Sprint 05 guide: a KV cache and sampling, built from first principles

Sprint 4's GPT-2 makes each new token by rerunning the whole model over the whole text so far. In this sprint we stop redoing that work: we keep every token's keys and values in a **KV cache**, so each new token costs one token's worth of work. Then we replace "always take the top token" with **sampling**, controlled by the three knobs every LLM API exposes: temperature, top-k and top-p. The result is a streaming `generate` that is 25.6× faster than Sprint 4 at 400 tokens of context.

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`, GPT-2 small from Sprint 4's download), except the timings, which are quoted from the owner's recorded run (see [Running the benchmarks](#running-the-benchmarks)). The code under "The fix" passes all 30 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-a-preallocated-cache) · [Step 2](#step-2-attention-over-the-cache-with-an-offset-mask) · [Step 3](#step-3-one-forward-for-prefill-and-decode) · [Step 4](#step-4-three-knobs-that-reshape-the-distribution) · [Step 5](#step-5-picking-one-token) · [Step 6](#step-6-a-streaming-generate) · [Step 7](#step-7-the-real-gpt-2-tests) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **token id** | One integer per piece of text, from the tokenizer. | `" great"` → 1049 |
| **logits** | The model's raw scores, one per vocabulary token, before softmax. | shape `(T, 50257)` for GPT-2 |
| **softmax** | Turns scores into probabilities: `exp(x) / sum(exp(x))`. Bigger score, bigger share. | `[0, ln 3]` → `[0.25, 0.75]` |
| **query, key, value (q, k, v)** | Three vectors attention makes from each token. A token's query is compared with every key; the scores decide how much of each value it mixes in. | each `(D,)` = 64 numbers per head |
| **head, H, D** | Attention runs H = 12 times in parallel, each on D = 64 of the C = 768 numbers. | `(T, 768)` → `(12, T, 64)` |
| **causal mask** | Blocks each token from seeing later tokens, by setting those scores to `-inf` before softmax. | row 2 may see columns 0, 1, 2 |
| **KV cache** | Arrays holding every past token's keys and values, per layer, so they're never recomputed. | `(12, 12, 1024, 64)` each for K and V |
| **start / length** | How many positions the cache already holds. New tokens sit at absolute positions `start, start + 1, ...`. | after a 4-token prompt, `start = 4` |
| **prefill** | The first call: the whole prompt at once. Matrix-shaped work. | 4 tokens in, logits `(4, V)` out |
| **decode** | Every later call: one new token. Vector-shaped work. | 1 token in, logits `(1, V)` out |
| **FLOP** | One floating-point add or multiply. A `(m, n) @ (n, p)` matmul costs about `2·m·n·p`. | `(1, 768) @ (768, 768)`: 1.2 M |
| **memory-bound** | The CPU spends its time waiting for bytes from memory, not doing arithmetic. | decode reads all 498 MB of weights per token |
| **greedy** | Always pick the highest-scoring token. Deterministic, and prone to loops. | `np.argmax(logits)` |
| **temperature** | Divide the logits by T before softmax. T < 1 sharpens, T > 1 flattens. | T = 0.5 doubles every gap |
| **top-k** | Only the k most likely tokens may be picked. | k = 2 keeps 2 of 4 |
| **top-p (nucleus)** | Only the smallest set of top tokens whose probabilities add up to at least p. | p = 0.79 on `[0.5, 0.3, ...]` keeps 2 |
| **`-inf` in logits** | `exp(-inf) = 0`, so a token set to `-inf` gets probability 0 after softmax. | `softmax([0, -inf])` = `[1, 0]` |
| **slice assignment** | `a[2:5] = b` writes `b` into existing memory; no new array is made. | `k[0, :, 4:5, :] = k_new` |
| **generator** | A function with `yield`: it hands out one value, pauses, and resumes when asked for the next. | `next(it)` → one token |
| **rng, seed** | A random number generator (`np.random.default_rng(seed)`). The same seed gives the same draws. | seed 3 → same text every run |

---

## The big picture

Sprint 4's `generate_greedy` does this for every new token:

```
ids = [Albert, Einstein, was, a]          forward(4 tokens)  -> keep row 3 only -> " great"
ids = [Albert, Einstein, was, a, great]   forward(5 tokens)  -> keep row 4 only -> " scientist"
...                                       token 400: forward(400 tokens), keep 1 row
```

All the other rows were computed last time too, and **they come out the same**: running the real GPT-2 on the first 4 tokens and then on 5, the 4 shared rows of logits differ by **0.0**. Only attention mixes tokens, and the causal mask stops early tokens from seeing later ones, so adding a token can't change anything computed for earlier ones.

Counting FLOPs for GPT-2 small (the 4 block matmuls are 170 MFLOP per token, the output head 77 MFLOP):

| Context | No cache: forward over all tokens | Cache: one new token | Ratio |
|---|---|---|---|
| 16 | 3.96 GFLOP | 0.248 GFLOP | 16× |
| 400 | 104.7 GFLOP | 0.262 GFLOP | 400× |
| 1,024 | 291.7 GFLOP | 0.285 GFLOP | 1,024× |

The waste grows with the context. Measured on the owner's Mac at 400 tokens: 5.0 tokens/sec without the cache, 129.2 with it.

```
            Sprint 4                                  Sprint 5
  ids so far ──> forward(all T) ──> logits[-1]    prompt ──> forward_cached(all) ─┐  prefill
      ^                                 |                     fills the cache     |
      └──────── append token <── argmax ┘          ┌──> forward_cached([tok]) ────┤  decode
                                                   │     reads + appends cache    v
                                                   └── yield tok <── sample(temperature, top-k, top-p)
```

| Step | Functions | Tests |
|---|---|---|
| 1 | `KVCache.update` | `TestKVCache` |
| 2 | `attention_cached` | `TestAttentionCached` |
| 3 | `forward_cached` | `TestForwardCached` |
| 4 | `apply_temperature`, `top_k_filter`, `top_p_filter` | `TestFilters` |
| 5 | `sample` | `TestSample` |
| 6 | `generate` | `TestGenerate` |
| 7 | (nothing new: real GPT-2) | `tests/test_real_gpt2.py` |
| then | measure | `make speed`, `make chat` |

The rule for steps 1–3: **the cache must change nothing but speed.** Almost every test compares cached logits with Sprint 4's `forward` on the same tokens.

---

## Step 1: a preallocated cache
### `KVCache.update`

> **The big idea:** make the cache full-size once, then write each new token's keys and values into the next empty slots.

**Before you start:** query, key, value; head, H, D; slice assignment (see the [glossary](#glossary)).

#### The problem

To compute its output, a new token needs two things from every earlier token: its **key** (to score against) and its **value** (to mix in). It does not need their **queries**: an old token's query was only used to compute that old token's own output row, which is done. So we keep K and V, not Q. That's why it's a *KV* cache.

What we store, per layer and per head, is one 64-number key and one 64-number value per position. The scaffold makes all layers one array:

```
self.k : (n_layer, H, max_len, D) = (12, 12, 1024, 64)   float32, 37.7 MB
self.v : same                                              37.7 MB

self.k[0, 0]   (layer 0, head 0), after a 4-token prompt:
  slot:   0    1    2    3    4    5   ...  1023
        [k0] [k1] [k2] [k3] [ 0] [ 0]  ... [ 0]
         <---- length = 4 ---> ^ next write goes here
```

Per token, that's 2 × 12 layers × 768 numbers × 4 bytes = **73,728 bytes** (72 KB). A full 1,024-token context is 75.5 MB, on top of the 498 MB of weights. Memory is the price of the speed.

`update(layer, k_new, v_new)` gets the new tokens' keys and values, each `(H, T_new, D)`, and must return **all** keys and values so far for that layer, each `(H, length + T_new, D)`.

#### The obvious attempt

Grow the cache by gluing the new keys on:

```python
# not-solution
self.k = np.concatenate(self.k, k_new)
```

```
TypeError: only integer scalar arrays can be converted to a scalar index
```

`np.concatenate` takes a *list* of arrays as its first argument and the axis second: `np.concatenate([a, b], axis=1)`. Fixed that way, it works, but it builds a new array every call and copies everything already cached. At 400 tokens that's 400 × 73,728 = 29.5 MB copied to add one token's 72 KB.

A second trap: having `update` advance `length` itself. Every layer writes the *same* positions, so layer 1 would then write one slot past layer 0:

```
test_update_returns_everything_so_far:  AssertionError: 2 != 0 : update() must not advance
TestForwardCached.test_prefill:         Mismatched elements: 320 / 320 (100%)
```

#### The fix

```python
# inside class KVCache
def update(self, layer, k_new, v_new):
    T_new = k_new.shape[1]              # axis 1 is the token axis
    start = self.length                 # first empty slot
    end = start + T_new
    if end > self.max_len:
        raise ValueError(f"cache full: {start} + {T_new} > max_len {self.max_len}")
    self.k[layer, :, start:end, :] = k_new
    self.v[layer, :, start:end, :] = v_new
    return self.k[layer, :, :end, :], self.v[layer, :, :end, :]
```

1. **`k_new.shape[1]`** is the number of new tokens. Axis 0 is heads, axis 2 is D.
2. **The overflow check.** Without it, NumPy clips a slice that runs past the end, so writing 2 tokens at slot 2 of a 3-slot cache fails with `ValueError: could not broadcast input array from shape (1,2,2) into shape (1,1,2)`. That passes `test_overflow_raises` by luck, but says nothing about the cache being full.
3. **`self.k[layer, :, start:end, :] = k_new`.** Read the index as "this layer, all heads, slots start..end, all of D". The left side is `(H, T_new, D)`, the same shape as `k_new`, so NumPy copies into the existing memory. Only the new tokens' bytes move.
4. **The return value is a slice, `[:end]`**, so it's a view of the cache, not a copy: `(H, end, D)`. The zeros after `end` are never seen.
5. **No `self.length += ...` here.** `forward_cached` calls `advance(T_new)` once, after the last layer (Step 3).

> **Remember:** the cache is allocated once at full size; `update` writes the new keys and values into slots `[length, length + T_new)` and returns a view of everything filled. Only K and V are kept, because old queries are never needed again.

#### Trace it

A cache with `n_layer=2, n_head=3, head_dim=4, max_len=10`. Fill in the shapes.

| call | `length` before | `k_new` | returned `k_all` |
|---|---|---|---|
| `update(0, ...)` | 0 | `(3, 2, 4)` | `(3, 2, 4)` |
| `advance(2)`, then `update(0, ...)` | 2 | `(3, 1, 4)` | ? |
| then `update(1, ...)` | ? | `(3, 1, 4)` | ? |

<details><summary>Answers</summary>

- Second call: `(3, 3, 4)`: slots 0..2.
- Third call: `length` is still 2 (only `advance` changes it), and layer 1 has nothing in slots 0–1 yet, so it returns `(3, 3, 4)` with zeros in slots 0–1. In real use every layer is filled in the same pass, so this never happens.
</details>

#### Questions

1. Why not cache the queries too?
   <details><summary>Answer</summary>A query is only used to compute its own token's output row. Old tokens' rows are already computed and never change, so their queries are never read again. The new token needs only its own query.</details>
2. How big is the cache for GPT-2 small with a 1,024-token context, and how does that compare with the weights?
   <details><summary>Answer</summary>2 × 12 × 1,024 × 12 × 64 × 4 bytes = 75.5 MB, about 15% of the 498 MB of weights. For one request on a small model that's fine; for a large model serving many long requests, the cache can outgrow the weights.</details>

#### Further reading

- [Transformer Inference Arithmetic (kipply)](https://kipp.ly/transformer-inference-arithmetic/): the "kv cache" section counts the FLOPs saved and the bytes per token, the same arithmetic as above for bigger models. ~20 min.
- [KV Caching Explained (Hugging Face)](https://huggingface.co/blog/not-lain/kv-caching): pictures of what is reused and a PyTorch version. ~10 min.

---

## Step 2: attention over the cache, with an offset mask
### `attention_cached`

> **The big idea:** new queries attend over every cached key, and the causal mask has to be shifted by how many tokens are already cached.

**Before you start:** causal mask and start / length ([glossary](#glossary)), and Sprint 4's `attention`.

#### The problem

In Sprint 4, `x` held all T tokens, so scores were `(H, T, T)` and the mask was a square: row i may see columns 0..i. Now `x` holds only the **new** tokens, `(T_new, C)`, at absolute positions `start .. start + T_new - 1`. Their queries meet **all** keys, so scores are `(H, T_new, T_all)` with `T_all = start + T_new`. The mask is a rectangle, and row i is really position `start + i`. With 3 tokens cached and 3 new ones (1 = blocked):

```
                 key position:  0  1  2  3  4  5
new row 0  (position 3)        [0  0  0  0  1  1]
new row 1  (position 4)        [0  0  0  0  0  1]
new row 2  (position 5)        [0  0  0  0  0  0]
                                <- cached -> <-new->
```

The diagonal that separates "allowed" from "blocked" has moved `start` columns to the right.

#### The obvious attempt

Reuse Sprint 4's mask, `np.triu(np.ones((T_new, T_new), bool), k=1)`. It passes prefill (start = 0, so it's Sprint 4's square) and decode (T_new = 1: a `(1, 1)` mask of False broadcasts over everything). It fails only on a chunk after a prefix:

```
test_chunk_after_prefix_uses_offset_mask:
ValueError: operands could not be broadcast together with shapes (3,3) () (3,3,6)
```

So make it the right shape, `(T_new, T_all)`, but keep `k=1`:

```
                 key position:  0  1  2  3  4  5
new row 0  (position 3)        [0  1  1  1  1  1]     sees only position 0
```

This breaks decode too: with T_new = 1, the single row may see only key 0. On the tiny test model, greedy text collapses:

```
test_greedy_matches_sprint4:
[1, 2, 3, 23, 25, 25, 25, 25, 25, 25, 25, 25, 25] != [1, 2, 3, 23, 33, 39, 31, 23, 39, 31, 31, 23, 23]
```

#### The fix

```python
def attention_cached(x, w_qkv, b_qkv, w_out, b_out, n_head, cache, layer):
    T_new = x.shape[0]
    C = w_qkv.shape[1] // 3
    D = C // n_head
    start = cache.length                                 # tokens already cached

    qkv = x @ w_qkv + b_qkv                              # (T_new, 3C)
    q, k, v = qkv[:, :C], qkv[:, C:2 * C], qkv[:, 2 * C:]
    q = q.reshape(T_new, n_head, D).transpose(1, 0, 2)   # (H, T_new, D)
    k = k.reshape(T_new, n_head, D).transpose(1, 0, 2)
    v = v.reshape(T_new, n_head, D).transpose(1, 0, 2)

    k_all, v_all = cache.update(layer, k, v)             # each (H, start + T_new, D)
    T_all = start + T_new

    scores = q @ k_all.transpose(0, 2, 1) / math.sqrt(D) # (H, T_new, T_all)
    mask = np.triu(np.ones((T_new, T_all), dtype=bool), k=start + 1)
    scores = np.where(mask, -np.inf, scores)

    out = g4.softmax(scores, axis=-1) @ v_all            # (H, T_new, D)
    out = out.transpose(1, 0, 2).reshape(T_new, C)       # (T_new, C)
    return out @ w_out + b_out
```

1. **Everything up to `cache.update` is Sprint 4's code on fewer rows.** Each token's q, k and v depend only on its own row of `x`, so computing them for the new rows alone gives the same numbers.
2. **`cache.update` stores the new k, v and returns all of them.** From here on, k and v cover `T_all` positions while q covers only `T_new`.
3. **`k=start + 1` in `np.triu`.** `triu(..., k)` keeps the entries on or above the k-th diagonal (column − row ≥ k). Row i may see columns up to `start + i`, so blocked means column − row ≥ `start + 1`. With `start = 0` it's Sprint 4's mask; with `T_new = 1` it blocks nothing, since the newest token may see everything.
4. **`math.sqrt`, not `np.sqrt`,** keeps everything float32, as in Sprint 4 (`test_stays_float32`).

> **Remember:** queries are `T_new` rows, keys and values are `T_all` rows, and row i of the new tokens is absolute position `start + i`, so the mask's diagonal moves right by `start`.

#### Trace it

`start = 2`, `T_new = 2`. Fill in the mask (1 = blocked) and the shapes.

| | key 0 | key 1 | key 2 | key 3 |
|---|---|---|---|---|
| new row 0 (position ?) | ? | ? | ? | ? |
| new row 1 (position ?) | ? | ? | ? | ? |

`scores` shape with H = 3: ?

<details><summary>Answers</summary>

- Row 0 is position 2: `0 0 0 1`. Row 1 is position 3: `0 0 0 0`.
- `scores` is `(3, 2, 4)`.
</details>

#### Questions

1. `generate` only ever calls prefill (start = 0) and decode (T_new = 1). Which of the two wrong masks above would `generate` never notice?
   <details><summary>Answer</summary>Sprint 4's square mask: both of those cases happen to work, and only a chunk after a prefix crashes. The `k=1` rectangle breaks decode, so `generate` produces garbage. Chunked prefill is still worth getting right: servers feed long prompts in chunks.</details>
2. Why can't we use the cache to slide past the context the way Sprint 4's `ids[-n_ctx:]` does?
   <details><summary>Answer</summary>Each cached key was computed from an input that already had its absolute position (`wpe` row) added. Dropping the oldest token would change every other token's position, so every key would be wrong. Sliding means re-running prefill on the last window.</details>

#### Further reading

- [numpy.triu](https://numpy.org/doc/stable/reference/generated/numpy.triu.html): what the `k` argument does, with an example. ~3 min.
- [GPT in 60 Lines of NumPy (Jay Mody)](https://jaykmody.com/blog/gpt-from-scratch/): the causal mask section builds the square mask; the end names a KV cache as the next optimisation. ~15 min for those parts.

---

## Step 3: one forward for prefill and decode
### `forward_cached`

> **The big idea:** Sprint 4's forward on the new tokens only, with positions that continue where the cache stopped.

**Before you start:** prefill and decode ([glossary](#glossary)), and Sprint 4's `GPT2.forward`.

#### The problem

`forward_cached(model, ids, cache)` gets only the ids **not yet** in the cache and returns logits for them, `(T_new, V)`. Prefill and decode are the same call:

```
prompt "Albert Einstein was a" = [42590, 24572, 373, 257]
prefill  forward_cached([42590, 24572, 373, 257])  start 0, T_new 4  -> logits (4, 50257), length 0 -> 4
pick     " great" = 1049
decode   forward_cached([1049])                    start 4, T_new 1  -> logits (1, 50257), length 4 -> 5
```

Everything else in a block (layer norm, MLP, residual adds) treats each row on its own, so it works unchanged on fewer rows. Two things don't: the position embedding, and the bookkeeping of `length`.

#### The obvious attempt

Copy Sprint 4's embedding line, `wpe[:T]`, with `T = T_new`:

```python
# not-solution
x = p["wte.weight"][ids] + p["wpe.weight"][:T_new]
```

Prefill still passes (start = 0). But every decode step now tells the model "this token is at position 0". Nothing crashes; the output just goes wrong. On real GPT-2, greedy from "Albert Einstein was a":

```
right positions:  " great scientist, but he was also a great philosopher. He"
wpe[:T_new]:      " great,,,,,,,,,,,"
```

`test_token_by_token` catches it at `position 1` (40 of 40 logits wrong).

Forgetting `cache.advance(T_new)` is the other classic: every call writes into slot 0 again. `test_prefill` fails with `0 != 8` (the length never moves), and greedy decode ends in `25, 25, 25, ...`.

#### The fix

```python
def forward_cached(model, ids, cache):
    p, cfg = model.p, model.cfg
    ids = np.asarray(ids)
    T_new = len(ids)
    start = cache.length

    x = p["wte.weight"][ids] + p["wpe.weight"][start:start + T_new]   # (T_new, C)

    for i in range(cfg.n_layer):
        h = f"h.{i}."
        a = g4.layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], cfg.eps)
        x = x + attention_cached(a, p[h + "attn.c_attn.weight"], p[h + "attn.c_attn.bias"],
                                 p[h + "attn.c_proj.weight"], p[h + "attn.c_proj.bias"],
                                 cfg.n_head, cache, i)
        m = g4.layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], cfg.eps)
        x = x + g4.mlp(m, p[h + "mlp.c_fc.weight"], p[h + "mlp.c_fc.bias"],
                       p[h + "mlp.c_proj.weight"], p[h + "mlp.c_proj.bias"])

    cache.advance(T_new)                                # once, after ALL layers
    x = g4.layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], cfg.eps)
    return x @ p["wte.weight"].T                        # (T_new, V)
```

1. **`wpe[start:start + T_new]`.** The new tokens sit at absolute positions `start ..`, so they get those rows of the position table.
2. **Sprint 4's block, with `attention_cached` in place of `attention`,** and the layer index `i` so each layer writes its own slot.
3. **`cache.advance(T_new)` after the loop.** All 12 layers read `cache.length` as `start` during this call, so it must not change until they're all done.
4. **The head is applied to the new rows only:** `(T_new, C) @ (C, V)`. In decode that's one row instead of Sprint 4's T rows.

> **Remember:** feed only the new ids, give them positions `start .. start + T_new`, and advance the cache once at the end. Prefill and decode are the same function with different `T_new`.

#### Trace it

A fresh cache. Fill in `start`, the `wpe` rows used, the logits shape and `length` after each call.

| call | `start` | `wpe` rows | logits | `length` after |
|---|---|---|---|---|
| `forward_cached(ids[:5])` | 0 | 0..4 | `(5, V)` | 5 |
| `forward_cached(ids[5:7])` | ? | ? | ? | ? |
| `forward_cached(ids[7:])` (1 id) | ? | ? | ? | ? |

<details><summary>Answers</summary>

- `ids[5:7]`: start 5, rows 5..6, `(2, V)`, length 7.
- `ids[7:]`: start 7, row 7, `(1, V)`, length 8. Concatenated, the three outputs equal Sprint 4's `forward(ids)` (`test_mixed_chunks`).
</details>

#### Questions

1. With the `wpe[:T_new]` bug, why does prefill still match Sprint 4 exactly?
   <details><summary>Answer</summary>Prefill starts at 0, so `wpe[:T_new]` and `wpe[start:start + T_new]` are the same rows. The bug only shows from the first decode step on.</details>
2. Why does `update` not advance the cache, if `forward_cached` has to remember to?
   <details><summary>Answer</summary>`update` is called 12 times per forward, once per layer, and all 12 must write the same slots. Advancing inside it would move layer 1's writes one slot past layer 0's.</details>

#### Further reading

- [Transformer Inference Arithmetic (kipply)](https://kipp.ly/transformer-inference-arithmetic/): the opening of the "kv cache" section describes the prompt pass and the one-token steps, and why without the cache sampling is quadratic. ~10 min for that section.

---

## Step 4: three knobs that reshape the distribution
### `apply_temperature` / `top_k_filter` / `top_p_filter`

> **The big idea:** each knob edits the logits before softmax: temperature rescales them, top-k and top-p set the unwanted ones to `-inf`.

**Before you start:** softmax, `-inf` in logits, greedy ([glossary](#glossary)).

#### The problem

Greedy decoding loops. Real GPT-2 from "Albert Einstein was a": *"a great scientist, but he was also a great philosopher. He was a great philosopher, but he was also ..."*. Sampling at random in proportion to the probabilities breaks loops, but picking from all 50,257 tokens lets in the long tail of nonsense. We want dials between those extremes.

We'll use the tests' vector: four tokens with probabilities 0.5, 0.3, 0.15, 0.05, so

```
LOGITS = log([0.5, 0.3, 0.15, 0.05]) = [-0.6931, -1.2040, -1.8971, -2.9957]
```

#### `apply_temperature`

Divide every logit by T. The gaps between logits shrink (T > 1) or grow (T < 1), and softmax turns gaps into ratios:

```
T      logits / T                          softmax
0.25   [-2.77  -4.82  -7.59  -11.98]       [0.8789 0.1139 0.0071 0.0001]   nearly greedy
0.5    [-1.39  -2.41  -3.79   -5.99]       [0.6849 0.2466 0.0616 0.0068]
1      [-0.69  -1.20  -1.90   -3.00]       [0.5    0.3    0.15   0.05  ]   unchanged
2      [-0.35  -0.60  -0.95   -1.50]       [0.379  0.2936 0.2076 0.1198]
5      [-0.14  -0.24  -0.38   -0.60]       [0.3012 0.272  0.2368 0.1901]   nearly uniform
```

The order never changes; only how sure the model sounds. The obvious version, `logits / temperature`, fails the first test, which passes a list: `TypeError: unsupported operand type(s) for /: 'list' and 'float'`.

```python
def apply_temperature(logits, temperature):
    return np.asarray(logits, dtype=np.float64) / temperature
```

1. **`np.asarray(..., float64)`** accepts a list or a float32 row from the model, and does the rest of sampling in float64 so tiny probabilities don't round to 0.
2. **T = 0 is not handled here.** Dividing by 0 gives `inf`s; Step 5 treats T = 0 as greedy instead.

#### `top_k_filter`

Keep the k largest logits, set the rest to `-inf`. With k = 2, softmax renormalises the survivors: `[0.5, 0.3]` becomes `[0.625, 0.375, 0, 0]`.

The obvious version writes `-inf` into the array it was given. It works once, but the test file's shared `LOGITS` is now `[-0.6931, -1.204, -inf, -inf]`, so the *next* test, for top-p, fails with `1 != 2` although top-p is fine. A function that changes its input breaks tests that never call it.

```python
def top_k_filter(logits, k):
    logits = np.array(logits, dtype=np.float64)    # np.array copies
    if k >= len(logits):
        return logits
    drop = np.argpartition(logits, -k)[:-k]
    logits[drop] = -np.inf
    return logits
```

1. **`np.array` copies** (`np.asarray` would not, for a float64 input). The caller's array is untouched.
2. **`np.argpartition(logits, -k)`** returns indices arranged so the last k point at the k largest values, without a full sort. On `[0, 5, 1, 4]` with k = 2 it gives `[0, 2, 3, 1]`: the last two (3, 1) are the top two, and `[:-k]` = `[0, 2]` are dropped.
3. **The `k >= len` guard.** Without it, k = 10 on 4 logits raises `ValueError: kth(=-6) out of bounds (4)`.

#### `top_p_filter`

Sort from most to least likely, and keep tokens until their running total reaches p. On our vector the running totals are `0.5, 0.8, 0.95, 1.0`:

```
p      kept     after softmax
0.4    1        [1.     0.     0.     0.  ]
0.6    2        [0.625  0.375  0.     0.  ]   0.5 < 0.6, so the 0.3 token is needed
0.79   2        [0.625  0.375  0.     0.  ]
0.81   3        [0.5263 0.3158 0.1579 0.  ]
0.99   4        [0.5    0.3    0.15   0.05]
```

The obvious version keeps tokens where the running total is `<= p`. That drops the token that *crosses* p: p = 0.6 keeps 1 token instead of 2, and p = 0.4 keeps **none**. The test fails with `0 != 1`, and sampling from all `-inf` raises `ValueError: Probabilities contain NaN`. The right rule: **keep a token if the total before it is still below p.**

```python
def top_p_filter(logits, p):
    logits = np.array(logits, dtype=np.float64)
    order = np.argsort(logits)[::-1]            # indices, most likely first
    probs = softmax(logits)[order]              # probabilities in that order
    before = np.cumsum(probs) - probs           # total of the tokens ahead of each
    keep = before < p
    keep[0] = True                              # always keep the top token
    logits[order[~keep]] = -np.inf
    return logits
```

1. **`np.argsort(...)[::-1]`** sorts indices from lowest to highest logit, then reverses. `order[0]` is the most likely token.
2. **`before = cumsum - probs`** is the mass ahead of each token: `[0, 0.5, 0.8, 0.95]`. The token that pushes the total past p has `before < p`, so it stays.
3. **`keep[0] = True`** covers p = 0, where nothing has `before < 0`.
4. **`logits[order[~keep]]`** maps the sorted positions back to the original token ids. Without it, an unsorted input drops the wrong tokens (`test_top_p_unsorted`).

**Why top-p adapts.** On real GPT-2, after "The United States of" the top token " America" has probability 0.966: the p = 0.9 nucleus is **1** token. After "Albert Einstein was a" the top token has 0.04: the nucleus is **1,946** tokens. A fixed k can't be right for both.

> **Remember:** temperature rescales the gaps between logits; top-k keeps a fixed count; top-p keeps the smallest set reaching p, including the token that crosses it. Each returns a new array and never changes its input.

#### Trace it

`LOGITS` as above. Give the probabilities after softmax.

| operation | probabilities |
|---|---|
| `top_k_filter(LOGITS, 1)` | ? |
| `top_k_filter(LOGITS, 3)` | ? |
| temperature 2, then `top_p_filter(..., 0.79)` | ? |

<details><summary>Answers</summary>

- k = 1: `[1, 0, 0, 0]`.
- k = 3: `[0.5263, 0.3158, 0.1579, 0]` (0.5, 0.3, 0.15 divided by 0.95).
- At T = 2 the probabilities are `[0.379, 0.2936, 0.2076, 0.1198]`; the totals before each are 0, 0.379, 0.6726, 0.8802, so 3 tokens stay: `[0.4306, 0.3335, 0.2359, 0]`. Flattening widened the nucleus from 2 tokens to 3.
</details>

#### Questions

1. Does temperature ever change which token greedy would pick?
   <details><summary>Answer</summary>No, for T > 0. Dividing by a positive number keeps the order, so the argmax is the same. It only changes how often the others get picked.</details>
2. At exactly p = 0.8, how many tokens should top-p keep on `LOGITS`, and how many does our filter keep?
   <details><summary>Answer</summary>In exact arithmetic 0.5 + 0.3 reaches 0.8, so 2. Our filter keeps 3: the computed "before" values are `[0.0, 0.5, 0.7999999999999999, 0.95]`, and 0.7999999999999999 < 0.8 lets the third token in. That's why the test uses 0.79 and 0.81, never a value on the boundary.</details>

#### Further reading

- [How to generate text (Hugging Face)](https://huggingface.co/blog/how-to-generate): greedy, sampling, temperature, top-k and top-p, each with a chart of one distribution. ~20 min.
- [The Curious Case of Neural Text Degeneration (arXiv 1904.09751)](https://arxiv.org/abs/1904.09751): the abstract introduces nucleus sampling, "the dynamic nucleus of the probability distribution". ~3 min.
- [Softmax function (Wikipedia)](https://en.wikipedia.org/wiki/Softmax_function): the paragraph on temperature: higher is more uniform, lower is sharper. ~5 min.

---

## Step 5: picking one token
### `sample`

> **The big idea:** filter the logits, softmax them, and draw one id with those probabilities; temperature 0 means greedy.

**Before you start:** [Step 4](#step-4-three-knobs-that-reshape-the-distribution), rng and seed ([glossary](#glossary)).

#### The problem

`sample(logits, temperature, top_k, top_p, rng)` gets one row of logits, `(V,)`, and returns one token id. It must draw tokens in proportion to their probabilities: `test_matches_the_distribution` samples 20,000 times from `LOGITS` and wants the counts within 0.015 of `[0.5, 0.3, 0.15, 0.05]`. And the same rng seed must give the same picks.

#### The obvious attempt

Treat temperature 0 like any other temperature:

```
logits / 0      = [inf inf inf]          (from [1, 9, 3])
softmax         = [nan nan nan]          inf - inf is nan
rng.choice(...) -> ValueError: Probabilities contain NaN
```

For `LOGITS`, which are all negative, it's `[-inf -inf -inf -inf]` and the same NaNs. The limit of T → 0 is "all the probability on the top token", so we return the argmax directly.

#### The fix

```python
def sample(logits, temperature=1.0, top_k=None, top_p=None, rng=None):
    if temperature == 0:
        return int(np.argmax(logits))
    if rng is None:
        rng = np.random.default_rng()
    z = apply_temperature(logits, temperature)
    if top_k is not None:
        z = top_k_filter(z, top_k)
    if top_p is not None:
        z = top_p_filter(z, top_p)
    probs = softmax(z)
    return int(rng.choice(len(probs), p=probs))
```

1. **Temperature 0 returns early,** ignoring k and p: no filter can change the top token.
2. **Temperature first, then the filters.** Top-p measures the *sharpened or flattened* distribution, so it removes the tail that a high temperature made reachable. In Step 4's trace, T = 2 grew the 0.79 nucleus from 2 tokens to 3.
3. **`softmax(z)`** turns `-inf` into probability exactly 0, so filtered tokens can never be drawn (`test_never_samples_filtered`: 500 draws with p = 0.79 give only `{0, 1}`).
4. **`rng.choice(len(probs), p=probs)`** draws one index from `0..V-1`, each with its probability. `int(...)` turns NumPy's integer into a plain `int`, which `generate`'s callers and tests expect.
5. **The rng is passed in.** The caller decides the seed; `sample` never makes its own when given one, so a seeded run repeats exactly (`test_seeded`).

> **Remember:** T = 0 is argmax; otherwise temperature, then top-k, then top-p, then softmax and one weighted draw from the caller's rng.

#### Trace it

| call | possible results |
|---|---|
| `sample([1.0, 9.0, 3.0], temperature=0)` | ? |
| `sample(LOGITS, top_k=1, rng=...)` | ? |
| `sample(LOGITS, top_p=0.79, rng=...)` | ? |

<details><summary>Answers</summary>

- `1`, always (the 9.0).
- `0`, always: top-k 1 is greedy (`test_top_k_one_is_greedy`).
- `0` about 62.5% of the time and `1` about 37.5%; never 2 or 3.
</details>

#### Questions

1. Why is `top_k=1` with T = 1 the same as T = 0, but a different code path?
   <details><summary>Answer</summary>After top-k 1 only the top token has a finite logit, so softmax gives it probability 1 and `rng.choice` must pick it. T = 0 skips the draw entirely, so it doesn't consume a random number.</details>
2. What goes wrong if `sample` makes `np.random.default_rng()` itself every call, ignoring the `rng` argument?
   <details><summary>Answer</summary>Each call gets fresh OS entropy, so a seed passed to `generate` has no effect and `test_same_seed_same_text` fails.</details>

#### Further reading

- [numpy.random.Generator.choice](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html): the `p` argument, "the probabilities associated with each entry". ~3 min.

---

## Step 6: a streaming `generate`
### `generate`

> **The big idea:** prefill once, then loop decode-and-sample, handing out each token with `yield` the moment it exists.

**Before you start:** generator, prefill and decode ([glossary](#glossary)).

#### The problem

A chat server wants to show words as they're made, not after 200 tokens. A Python **generator** does exactly that: `generate(...)` returns at once without running anything; each `next(it)` runs the body up to the next `yield`, hands out that token, and pauses. On the tiny model:

```
it = generate(m, [1, 2], 3, temperature=0)   # type: generator, nothing computed yet
next(it)  -> 25                              # prefill + first sample
list(it)  -> [25, 25]                        # the rest
```

`generate` also has to stop correctly: after `max_new` tokens, right after a stop token (GPT-2's `<|endoftext|>`, id 50256), or when the cache is full.

#### The obvious attempt

Build a list and return it. It produces the right tokens, but nothing can be streamed:

```
test_is_a_generator: AssertionError: False is not true
```

Then the order inside the loop. Checking for the stop token **before** `yield` means the stop token is never emitted; `test_stop_ids` expects it as the last token and fails with `IndexError: list index out of range`. Leaving out the cache-full check feeds one token past the context: on the tiny model (`n_ctx = 24`, 20-token prompt) `wpe[24:25]` is empty, the forward returns zero rows, and the next `logits[-1]` raises `IndexError: index -1 is out of bounds for axis 0 with size 0`.

#### The fix

```python
def generate(model, ids, max_new, temperature=1.0, top_k=None, top_p=None,
             seed=None, stop_ids=(), cache=None):
    rng = np.random.default_rng(seed)               # ONE rng for the whole call
    if cache is None:
        cache = KVCache.for_model(model)

    logits = forward_cached(model, ids, cache)      # prefill: (len(ids), V)

    for n in range(max_new):
        tok = sample(logits[-1], temperature, top_k, top_p, rng)
        yield tok
        if n == max_new - 1 or tok in stop_ids or cache.length >= cache.max_len:
            return
        logits = forward_cached(model, [tok], cache)  # decode: (1, V)
```

1. **One rng, made once.** Each draw moves it forward, so the same seed gives the same text, and different seeds differ (`test_same_seed_same_text`: seed 3 gives `[4, 11, 31, 23, ...]`).
2. **Prefill, then sample from `logits[-1]`.** Only the last row predicts the next token; the others predict tokens we already have.
3. **`yield tok` before the stop checks,** so a stop token is still emitted, and the caller sees each token before the next forward pass starts.
4. **The stop check comes before the decode call,** so we never run a forward pass whose result we won't use, and never feed a token into a full cache. A 20-token prompt with `n_ctx = 24` gives 5 tokens: 4 decodes fill slots 20–23, and the 5th token is sampled but not fed back.
5. **Decode feeds only `[tok]`.** The cache supplies everything before it.

<details><summary>Going deeper: an rng made inside the loop</summary>

Making `rng = np.random.default_rng(seed)` inside the loop also passes every test. But it restarts the random stream each step, so every step draws the same number: three fresh `default_rng(3)` give `0.0856, 0.0856, 0.0856`. The text is reproducible but not random in the way we mean: each token is the one sitting at the 8.6% point of its distribution.
</details>

> **Remember:** one rng per call; prefill once; then sample, yield, check whether to stop, and only then decode the token just picked.

#### Trace it

Prompt of 3 tokens, `max_new = 4`, no stop ids, a large cache. Count the forward calls.

| event | forward calls so far | `cache.length` |
|---|---|---|
| after prefill | 1 | 3 |
| after the 1st `yield` resumes | ? | ? |
| after the 4th `yield` | ? | ? |

<details><summary>Answers</summary>

- After the 1st token: 2 calls, length 4 (that token was decoded).
- After the 4th token: 4 calls (1 prefill + 3 decodes), length 6. The 4th token is never fed in, because `n == max_new - 1` stops first.
</details>

#### Questions

1. A caller does `it = generate(...)` and never calls `next`. How much work was done?
   <details><summary>Answer</summary>None. A generator's body doesn't start until the first `next`, so not even the prefill has run.</details>
2. Why stop when the cache is full instead of dropping the oldest token, as Sprint 4's `ids[-n_ctx:]` does?
   <details><summary>Answer</summary>Every cached key has its absolute position baked in (Step 2, question 2). Dropping one would shift every other position. Going further means re-prefilling a window, which this sprint leaves out.</details>

#### Further reading

- [Functional Programming HOWTO: Generators (Python docs)](https://docs.python.org/3/howto/functional.html#generators): how `yield` suspends a function and how `next()` resumes it, with a small example. ~10 min.

---

## Step 7: the real GPT-2 tests

> **The big idea:** on the real 124M-parameter model, the cache changes nothing but speed.

`tests/test_real_gpt2.py` loads Sprint 4's download. Our own checks on "Albert Einstein was a" (4 tokens):

| check | result |
|---|---|
| prefill logits vs Sprint 4 `forward` | max difference **0.0** |
| token-by-token logits vs `forward` | max difference **0.000206** |
| cached greedy, 12 tokens | `" great scientist, but he was also a great philosopher. He"`, equal to `generate_greedy` |
| `test_stops_at_endoftext` (T = 1, p = 0.9, seed 0) | stops at 60 tokens or on id 50256 |

Prefill does the same matmuls as Sprint 4 on the same rows, so it matches bit for bit. Token by token, each matmul has one row instead of four, and the math library adds things up in a different order: differences of 2e-4 on logits between -132 and -28 are float32 rounding, far too small to change the argmax.

> **Remember:** prefill matches exactly; decode matches to float32 rounding; greedy text is identical token for token.

#### Questions

1. Why is `test_cached_greedy_is_sprint4_greedy` a stronger check than comparing logits with a tolerance?
   <details><summary>Answer</summary>It runs 12 decode steps, each feeding back the previous choice. One wrong position, mask or cache slot changes some argmax and the token lists differ. A tolerance check on one forward wouldn't exercise the feedback loop.</details>
2. Would a sampled run (T = 0.8) give the same text with and without the cache, for the same seed?
   <details><summary>Answer</summary>Almost always, but not guaranteed: a 2e-4 logit difference can move a draw that lands right on a boundary between two tokens. That's why the exact-match test uses greedy.</details>

---

## Running the benchmarks

```bash
make speed      # benchmarks/speed.py --new 64, at prompt lengths 16 and 400
make chat TEXT="Once upon a time" TEMP=0.8 TOP_P=0.9
```

We did **not** run `make speed` for this guide: a long training job was using the machine. These are the owner's recorded numbers (`SESSION_NOTES.md`, 2026-11-29/30, M-series Mac, NumPy float32, 64 new tokens):

```
prompt     no cache       KV cache        speedup
16         40.9 tok/s     209.4 tok/s      5.1x
400         5.0 tok/s     129.2 tok/s     25.6x
```

- **no cache:** Sprint 4's `generate_greedy`, a full forward over the whole sequence per token.
- **KV cache:** `generate` with temperature 0. Its time **includes the prefill** of the prompt.
- **Tokens/sec depend on the machine and its load; the ratios are what to compare.** The README's reference run (2 threads, 48 tokens) got 4.1× and 21.9×: the same shape.

**Why the speedup is smaller than the FLOP ratio.** Counting the whole benchmark (64 tokens, cached = 1 prefill + 63 decodes):

| prompt | FLOPs, no cache | FLOPs, cache | FLOP ratio | measured |
|---|---|---|---|---|
| 16 | 757 GFLOP | 19.6 GFLOP | 38.6× | 5.1× |
| 400 | 7,263 GFLOP | 121.3 GFLOP | 59.9× | 25.6× |

The no-cache path is matrix-shaped: every weight is used on hundreds of rows at once, and it ran at about 480–570 GFLOP/s. A decode step uses each weight once, so it's **memory-bound**: at 16 tokens it took 4.8 ms per token while reading 498 MB of weights, about 104 GB/s, but only about 64 GFLOP/s. We removed most of the arithmetic, but what remains is the slowest kind. At 400 tokens the no-cache waste is so large that the cache wins by 25.6× anyway.

**What this tells you:** the cache turns per-token cost from "the whole sequence" into "one row", so its win grows with the context; after that, decode speed is set by memory bandwidth ÷ model size.

`make chat` streams sampled text. Greedy loops; sampling breaks the exact loop but a 124M model still repeats itself (*"He's the only one who can ..."* three times in the owner's T = 0.8, p = 0.9 run).

#### Questions

1. Why is the 16-token speedup only 5.1×, when each cached token does 16× less arithmetic?
   <details><summary>Answer</summary>At 16 tokens Sprint 4's forward is cheap anyway, and it is efficient (many rows per weight read). The cached decode is bound by reading 498 MB per token, so it can't be more than a few times faster.</details>
2. Roughly how would tokens/sec change with int8 weights, if a kernel used them directly?
   <details><summary>Answer</summary>Decode reads every weight once per token, so a quarter of the bytes could approach 4× the tokens/sec, as long as the kernel computes on the int8 values instead of rebuilding float32 (Sprint 9).</details>

---

## Reference tables

"Without it" comes from running each failure.

### `KVCache.update`

| Step | Purpose | Without it |
|---|---|---|
| `end > max_len` check | clear "cache full" error | slice clips: `could not broadcast ... (1,2,2) into ... (1,1,2)` |
| `k[layer, :, start:end, :] = k_new` | write in place, one token's bytes | `np.concatenate(self.k, k_new)`: `TypeError`; fixed, it copies 29.5 MB per token at 400 |
| return `[:end]` views | all keys so far | |
| no `length` change | all layers write the same slots | `2 != 0 : update() must not advance`; prefill 100% wrong |

### `attention_cached`

| Step | Purpose | Without it |
|---|---|---|
| q, k, v for new rows only | the saving | |
| `cache.update` | store new, get all | |
| mask `(T_new, T_all)` | rectangle | Sprint 4's square: broadcast `ValueError` on chunks |
| `k=start + 1` | offset diagonal | `k=1`: decode sees only key 0, greedy `25, 25, 25` |

### `forward_cached`

| Step | Purpose | Without it |
|---|---|---|
| `wpe[start:start + T_new]` | real positions | `wpe[:T_new]`: `" great,,,,,,,,,,,"` on GPT-2 |
| `attention_cached(..., i)` | each layer its slot | |
| `advance(T_new)` after the loop | move once | `0 != 8`; greedy collapses |

### Filters and `sample`

| Step | Purpose | Without it |
|---|---|---|
| `np.asarray(..., float64)` (temperature) | accept lists | `TypeError: ... 'list' and 'float'` |
| `np.array` copy (top-k) | don't touch input | shared `LOGITS` changed; `test_top_p` fails `1 != 2` |
| `k >= len` guard | k larger than V | `kth(=-6) out of bounds (4)` |
| keep if `before < p` | include the crossing token | `<= p` rule: p = 0.4 keeps 0 tokens, `Probabilities contain NaN` |
| `keep[0] = True` | p = 0 keeps one | zero tokens kept |
| `temperature == 0` → argmax | greedy | `logits / 0` → `nan` |

### `generate`

| Step | Purpose | Without it |
|---|---|---|
| one rng before the loop | reproducible, random | in the loop: same 0.0856 draw every step |
| `yield` | streaming | list: `test_is_a_generator` fails |
| stop checks after `yield` | emit the stop token | `IndexError` in `test_stop_ids` |
| `cache.length >= max_len` | stop at the context | empty `wpe` slice, `IndexError` on `logits[-1]` |

---

## Notes on the scaffold (for the maintainer)

- **Bug in `src/kv_cache.py` the tests miss: `forward_cached` past `n_ctx` returns nothing and advances anyway.** `KVCache.for_model(model, max_len=...)` allows `max_len > n_ctx`. On the tiny model (`n_ctx = 24`) with `max_len=40`: after 24 tokens, `forward_cached(m, [1], c)` returns logits of shape `(0, 40)` and `c.length` becomes 25 (slot 24 is never written). `generate(m, list(range(20)), 50, temperature=0, cache=c)` then raises `IndexError: index -1 is out of bounds for axis 0 with size 0`. The cause is `wpe[start:start + T_new]` silently returning fewer rows; a check like `start + T_new <= cfg.n_ctx` would catch it. With the default cache (`max_len = n_ctx`) `generate`'s full-cache check prevents it.
- **The timings in this guide are quoted, not measured:** a training job was running. `SESSION_NOTES.md` (64 new tokens, the Makefile's `--new 64`) has 5.1× / 25.6×, 209.4 and 129.2 tok/s. The README's Results table says "48 new tokens" with 4.1× / 21.9×, 50.2 and 28.7 tok/s (reference solution, 2 threads); the Makefile has never used 48. `POST.md`'s working title says 22×.
- **An rng created inside `generate`'s loop passes all 30 tests.** Every step then draws the same number (0.0856 for seed 3). A test that checks two consecutive draws differ, or compares against a hand-seeded sequence of `sample` calls, would catch it.
- **The square Sprint 4 mask passes prefill and decode;** only `test_chunk_after_prefix_uses_offset_mask` and `test_mixed_chunks` catch it. That coverage is good; worth keeping if tests are trimmed.
- **`test_top_p`'s comment** says "in floating point 0.5 + 0.3 is 0.7999999...". In Python `0.5 + 0.3 == 0.8` is `True`; it's the cumulative sum of `softmax(log([...]))` that comes out as `0.7999999999999999`. The point (avoid exact boundaries) stands.
- **A top-k filter that mutates its input fails a different test** (`test_top_p`, `1 != 2`), because `LOGITS` is a module-level array shared by every test. Confusing when it happens; a `.copy()` in each test would localise the failure.
- **`benchmarks/speed.py`'s cached time includes the 400-token prefill,** and there is no warm-up run. The no-cache baseline also computes the 50,257-wide head for every row, which Sprint 4's `forward` does by design. Both are fair, but worth a sentence in the post.
- **The README says the cache is "72 MB for a full 1,024-token context";** it's 75.5 MB (72 MiB). `SESSION_NOTES.md` says "about 75 MB".
- `test_stops_when_context_is_full` allows `20 + len(out) <= 25`, i.e. it accepts the one token that is sampled but never fed back. Correct, but the `+ 1` is easy to misread as slack.

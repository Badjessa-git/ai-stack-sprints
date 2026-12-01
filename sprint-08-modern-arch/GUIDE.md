# Sprint 08 guide: what each function takes and returns

One input → output example per function, taken from the tests. The tests
use a tiny config (`TINY`): vocab 30, dim 16, 2 layers, **4 query heads
sharing 2 kv heads**, head size D = 4, hidden 24, max_pos 32.

## The big picture: GPT-2 with four parts swapped

The model is your Sprint 4 GPT-2. Same loop: embed, then N blocks of
(norm → attention → add, norm → MLP → add), then norm, then the head.
Four pieces are different:

| | GPT-2 (Sprint 4) | Llama / SmolLM (this sprint) |
|---|---|---|
| Norm | `layer_norm`: subtract mean, divide by std, `*w + b` | `rms_norm`: divide by root-mean-square, `*w`. No mean, no bias |
| Positions | add `wpe[pos]` to the embedding once | **RoPE**: rotate q and k inside every attention |
| MLP | `gelu(x @ W1) @ W2` | `swiglu`: `(silu(x @ gate.T) * (x @ up.T)) @ down.T` |
| Heads | 12 q, 12 k, 12 v | **GQA**: 9 q heads share 3 k/v heads |

**One layout flip:** Hugging Face Llama weights are `(out, in)`, so it's
`x @ W.T`. GPT-2's Conv1D was `(in, out)`, so it was `x @ W`.

Real shapes (SmolLM-135M): dim 576, 30 layers, H = 9, KVH = 3, D = 64,
hidden 1536, vocab 49,152.

---

## Step 1: the ops

### `rms_norm(x, w, eps)`

```python
x = [[3.0, 4.0]]                   # mean of squares = (9 + 16) / 2 = 12.5
rms_norm(x, np.ones(2), eps=0)     # -> x / sqrt(12.5) = [[0.849, 1.131]]

rms_norm([[1.0, 1.0, 1.0]], np.ones(3), eps=0)   # -> [[1.0, 1.0, 1.0]]
                                                 #    LayerNorm would give 0s (it subtracts the mean)
```

Formula: `x / sqrt(mean(x**2, axis=-1, keepdims=True) + eps) * w`.

### `silu(x)`

`x * sigmoid(x)`, applied to each number on its own.

```python
silu([0.0, 1.0, -1.0])   # -> [0.0, 0.7310586, -0.2689414]
```

### `swiglu(x, w_gate, w_up, w_down)`

```
x                 (T, dim)
x @ w_gate.T      (T, hidden)   how much of each hidden unit to let through
x @ w_up.T        (T, hidden)   the values
silu(gate) * up   (T, hidden)   element-wise
... @ w_down.T    (T, dim)
```

The test checks exactly `(silu(x @ g.T) * (x @ u.T)) @ d.T`.

---

## Step 2: RoPE (rotary position embedding)

**Idea:** instead of *adding* a position vector, *rotate* q and k by an angle
that grows with position. Then `q·k` depends only on **how far apart** two
tokens are, not where they sit.

### `rope_tables(head_dim, max_pos, theta)`: precompute `cos`, `sin`

```python
cos, sin = rope_tables(8, 32)
cos.shape            # -> (32, 8)   one row per position, float32
cos[0]               # -> all 1.0   (position 0: angle 0)
sin[0]               # -> all 0.0
cos[3, 0]            # -> cos(3.0)  (dimension 0 turns 1 radian per position)
cos[:, :4] == cos[:, 4:]            # the two halves are identical (see below)
```

Steps:
```python
inv_freq = 1 / theta ** (np.arange(0, D, 2) / D)    # (D/2,)  = [1, 0.1, 0.01, 0.001] for D=8
angles   = np.outer(np.arange(max_pos), inv_freq)   # (max_pos, D/2)  position × frequency
angles   = np.concatenate([angles, angles], -1)     # (max_pos, D)    the halves repeat
cos, sin = np.cos(angles), np.sin(angles)           # as float32
```

### `apply_rope(x, cos, sin, positions)`: rotate

```
x:          (H, T, D)
positions:  (T,) ints, e.g. [5, 6, 7]
cos[positions], sin[positions]:  (T, D), which broadcasts over H

rotate_half(x) = concat(-x[..., D/2:], x[..., :D/2])
out = x * cos[positions] + rotate_half(x) * sin[positions]
```

**Dimension i pairs with i + D/2** (the "rotate half" layout), not with i + 1.
The test, with D = 8 and x = a 1 in dimension 0, at position 2:

```python
x   = [1, 0, 0, 0,  0, 0, 0, 0]
out = [cos 2, 0, 0, 0,  sin 2, 0, 0, 0]     # dim 0 and dim 4 are one 2-D point, turned by 2 radians
```

Other checks:
- position 0 changes nothing
- rotating keeps each vector's length
- `q@5 · k@2 == q@15 · k@12`: only the gap (3) matters

---

## Step 3: GQA attention

### `repeat_kv(x, n_rep)`: share k/v heads

```python
x.shape                 # (2, 1, 3)    KVH = 2 kv heads
r = repeat_kv(x, 3)
r.shape                 # -> (6, 1, 3)
# r = [kv0, kv0, kv0, kv1, kv1, kv1]   np.repeat(x, n_rep, axis=0), NOT np.tile
repeat_kv(x, 1) is x    # -> True: nothing to do, return the same array
```

Query head h uses kv head `h // n_rep`. `np.tile` would give
`[kv0, kv1, kv0, kv1, ...]`, which is the wrong pairing.

### `attention(x, p, i, cfg, cos, sin, cache=None)`

**In:** `(T, dim)`. **Out:** `(T, dim)`. With TINY: H = 4, KVH = 2, D = 4.

```
q = x @ p["layers.i.wq"].T   (T, H*D)   -> reshape (T, H, D)   -> transpose (H, T, D)
k = x @ p["layers.i.wk"].T   (T, KVH*D) -> reshape (T, KVH, D) -> transpose (KVH, T, D)
v = x @ p["layers.i.wv"].T   same as k

start = cache.length if cache else 0
positions = np.arange(start, start + T)
q = apply_rope(q, cos, sin, positions)       RoPE on q and k only, never v
k = apply_rope(k, cos, sin, positions)

if cache: k, v = cache.update(i, k, v)       cache stores KVH heads: the memory saving
k = repeat_kv(k, H // KVH)                   (H, T_all, D)
v = repeat_kv(v, H // KVH)
scores = q @ k.transpose(0, 2, 1) / sqrt(D)  (H, T, T_all)
causal mask with Sprint 5's offset (k=start + 1), softmax, @ v   (H, T, D)
merge heads -> (T, H*D) -> @ p["layers.i.wo"].T -> (T, dim)
```

What the tests check:
- 4 q heads sharing 2 kv heads == 4 kv heads where each pair is a copy.
  Grouping is just weight sharing.
- Changing tokens 4–5 doesn't change outputs 0–3 (causal).
- `cache.k.shape[1] == n_kv_head`, and cached in two parts == all at once.

---

## Step 4: `map_hf_names(tensors, cfg)`

Same job as Sprint 4: rename Hugging Face's weights to this file's names,
and be strict.

```
model.embed_tokens.weight                 -> embed           (vocab, dim)
model.norm.weight                         -> norm            (dim,)
model.layers.{i}.input_layernorm.weight   -> layers.{i}.attn_norm
model.layers.{i}.post_attention_layernorm -> layers.{i}.mlp_norm
model.layers.{i}.self_attn.q_proj.weight  -> layers.{i}.wq   (dim, dim)
model.layers.{i}.self_attn.k_proj.weight  -> layers.{i}.wk   (KVH*D, dim)   smaller: GQA
...                                                          (full table: HF_NAMES)
lm_head.weight                            -> lm_head, or dropped if cfg.tied
...rotary_emb.inv_freq                    -> dropped (a cached table, not a weight)
```

Errors the tests expect:
- a missing weight raises `KeyError`
- `k_proj` shaped `(16, 16)` instead of `(8, 16)` raises `ValueError`
- an unknown name (`q_norm`) raises `ValueError`

Return float32 arrays. `expected_shapes(cfg)` (already written) gives every
name and shape.

---

## Step 5: `Llama.forward(ids, cache=None)`

**In:** T token ids (with a cache, only the new ones). **Out:** logits `(T, vocab)`.

```
x = p["embed"][ids]                          (T, dim)   no position table: RoPE handles it
for i in range(n_layer):
    x = x + attention(rms_norm(x, p[f"layers.{i}.attn_norm"]), p, i, cfg, cos, sin, cache)
    x = x + swiglu(rms_norm(x, p[f"layers.{i}.mlp_norm"]), w_gate, w_up, w_down)
if cache: cache.advance(T)                   after the last layer, like Sprint 5
x = rms_norm(x, p["norm"])
logits = x @ p["embed"].T                    (tied) or x @ p["lm_head"].T
```

`cos` and `sin` come from `rope_tables(cfg.head_dim, cfg.max_pos, cfg.rope_theta)`.
Compute them once in `__init__` if you can.

Tests:
- `forward([3, 1, 4, 1, 5, 9, 2, 6])` has shape `(8, 30)`, float32.
- `forward([5, 5, 5])` gives three identical rows: the same token with no
  absolute position. GPT-2's `wpe` would make them differ.
- `forward([5, 6])[-1] != forward([6, 5])[-1]`: order still matters.
- Cached (5 tokens, then 3 one at a time) == full, and `cache.length == 8`.

---

## `HFTokenizer`: src/hf_tokenizer.py

Loads Hugging Face's `tokenizer.json` (one file instead of GPT-2's two) on
top of your Sprint 4 tokenizer.

### `from_tokenizer_json(path)`

```json
{"model": {"vocab": {"a": 65, "Ġab": 300, ...},
           "merges": ["Ġ a", "a b"]   or   [["Ġ", "a"], ["a", "b"]]},
 "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": true}]}
```

- **Merges come in two formats:** `"a b"` strings or `["a", "b"]` lists. Accept both.
- **Add each added token to the vocab** (`content -> id`).
- `tok.eot_id` is the id of `"<|endoftext|>"`, which is 0 for SmolLM.

### `pre_tokenize(text)`: digits first, then GPT-2's split

```python
pre_tokenize("in 1994.")          # -> ["in", " ", "1", "9", "9", "4", "."]
pre_tokenize("x2y")               # -> ["x", "2", "y"]
pre_tokenize("no digits here")    # -> ["no", " digits", " here"]
"".join(pre_tokenize(s)) == s     # nothing lost
```

1. Cut the text at every digit: `"in 1994."` becomes `["in ", "1", "9", "9", "4", "."]`.
2. Run GPT-2's regex (`self._pattern.findall`) on each non-digit piece:
   `"in "` becomes `["in", " "]`. Digits stay as they are.

`re.split(r"(\d)", text)` keeps the digits (that's what the capture group does),
but it leaves `""` pieces between neighbouring digits. Drop those.

### `encode(text)` (already written)

Calls your `pre_tokenize`, then your Sprint 4 `_encode_chunk` on each piece.

---

## Try it

```bash
make test
make download            # SmolLM-135M (~270 MB)
make test-real
make compare             # GPT-2 vs SmolLM on the same prompts
make serve               # Sprint 6's server with SmolLM
```

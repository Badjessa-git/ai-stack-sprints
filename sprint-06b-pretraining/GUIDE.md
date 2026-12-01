# Sprint 6.5 guide: what each function takes and returns

One input → output example per function, taken from the tests. The
shapes use the tests' tiny model: **C = 32 (n_embd), H = 4 heads,
D = 8 (head size), V = 64 (vocab)**. The real run is C = 768, H = 12,
D = 64, V = 50,257.

## The big picture

```
FineWeb-Edu text ──tiktoken──► token files ──► (x, y) batches ──► your GPT.forward ──► loss
                                                                         │
                       your train_step: loss.backward(), clip, AdamW ◄───┘   (PyTorch's autograd)
                                                                         │
                     a week later ──► your gpt2_tensors ──► export/ ──► Sprint 4 NumPy GPT-2,
                                                                         KV cache, server, playground
```

**PyTorch in one paragraph** (if it's new): a `torch.Tensor` is a NumPy
array that can live on the GPU and remembers how it was computed. That's
your Sprint 3 `Tensor`, built in. After `loss.backward()`, every
parameter's `.grad` holds dloss/dparam. `nn.Linear(n_in, n_out)` is a
layer you call like a function: `layer(x)` computes `x @ layer.weight.T + layer.bias`.

| NumPy (Sprint 4) | PyTorch |
|---|---|
| `x @ W + b` with `W: (in, out)` | `self.c_fc(x)` (weight stored `(out, in)`) |
| `np.split(qkv, 3, axis=-1)` | `qkv.split(C, dim=2)` |
| `x.reshape(...)`, `x.transpose(1, 0, 2)` | `x.view(...)`, `x.transpose(1, 2)` (swaps TWO axes) |
| `np.triu(np.ones((T, T)), k=1)` | `torch.triu(torch.ones(T, T, dtype=torch.bool), 1)` |
| `softmax(a, axis=-1)` | `a.softmax(-1)` |

---

## Step 1: `MLP.forward(x)`: `(B, T, C)` → `(B, T, C)`

```python
x: (2, 5, 32)
h = self.c_fc(x)                         # (2, 5, 128)    C -> 4C
h = F.gelu(h, approximate="tanh")        # same shape: Sprint 4's tanh GELU
return self.c_proj(h)                    # (2, 5, 32)     4C -> C
```

The test computes the same thing by hand with the tanh formula and
`x @ weight.T + bias`, and checks it matches.

---

## Step 2: `CausalSelfAttention.forward(x)`: `(B, T, C)` → `(B, T, C)`

Sprint 4's attention, plus a batch axis. Follow the shapes (B = 2, T = 7):

```
qkv = self.c_attn(x)                        (2, 7, 96)       3C
q, k, v = qkv.split(C, dim=2)               3 x (2, 7, 32)
q = q.view(B, T, H, D)                      (2, 7, 4, 8)     cut C into H heads of D
q = q.transpose(1, 2)                       (2, 4, 7, 8)     heads next to batch    (same for k, v)
scores = q @ k.transpose(-2, -1) / sqrt(D)  (2, 4, 7, 7)     every position vs every position
mask: True above the diagonal               (7, 7)           torch.triu(ones(T, T, dtype=bool), 1)
scores = scores.masked_fill(mask, -inf)     position t can't see t+1, t+2, ...
w = scores.softmax(-1)                      (2, 4, 7, 7)     each row sums to 1
y = w @ v                                   (2, 4, 7, 8)
y = y.transpose(1, 2).contiguous().view(B, T, C)    (2, 7, 32)    heads back side by side
return self.c_proj(y)                       (2, 7, 32)
```

- `.contiguous()`: after `transpose`, the numbers are no longer laid out
  in memory in row order, and `.view` refuses to reshape them. `.contiguous()`
  makes a copy in the new order. (NumPy's `reshape` does this silently.)
- The tests check: the output shape; **causality** (changing position 5
  leaves outputs 0–4 unchanged); position 0's output is exactly
  `c_proj(v_0)` (it can only attend to itself); batch rows don't mix.
- **Speed, after the tests pass:** the four lines from `scores` to `w @ v`
  are one call, `F.scaled_dot_product_attention(q, k, v, is_causal=True)`,
  a fused GPU kernel. Same result, and `make speed` will show the
  difference. Write it by hand first, then swap it in.

---

## Step 3: `Block.forward` and `GPT.forward`

### `Block.forward(x)`: `(B, T, C)` → `(B, T, C)`

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

Test: with `attn.c_proj` and `mlp.c_proj` zeroed, the block returns `x`
unchanged (the residual path).

### `GPT.forward(idx, targets=None)` → `(logits, loss)`

```python
idx: (2, 10) int64 token ids
x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))   # (2, 10, 32)  (T, C) broadcasts over B
for block in self.h: x = block(x)
logits = self.ln_f(x) @ self.wte.weight.T                          # (2, 10, 64)  tied output layer
targets None  -> return logits, None
targets given -> loss = F.cross_entropy(logits.view(-1, V).float(), targets.view(-1))   # scalar
```

`F.cross_entropy` wants 2-D logits `(N, V)` and 1-D targets `(N,)`, so
flatten B×T into N = 20.

Tests:
- shapes; loss is None without targets
- at random init, **loss ≈ ln(V) = ln(64) = 4.16**, a uniform guess (for the real model it starts at ln(50257) = 10.8)
- the loss equals −mean log-softmax of the right tokens
- causal end to end; positions matter; the output layer is `wte`
- GPT-2 small has exactly **124,439,808** parameters

---

## Step 4: `lr_at(step, tc)` → float

```python
tc = TrainConfig(max_lr=1e-3, min_lr_frac=0.1, warmup_steps=10, total_steps=110)    # min_lr = 1e-4

lr_at(0, tc)       # -> 1e-4     warmup: 1e-3 * (0 + 1) / 10
lr_at(9, tc)       # -> 1e-3     end of warmup: the peak
lr_at(10, tc)      # -> 1e-3     cosine starts, progress = 0 / 100
lr_at(60, tc)      # -> 5.5e-4   progress 0.5: halfway between peak and min
lr_at(110, tc)     # -> 1e-4     the end, and every step after it
```

```
lr
1e-3 |    /‾‾‾‾‾‾--..__
     |   /              ‾‾--.._
     |  /                      ‾‾--..___
1e-4 | /                                 ‾‾‾‾‾‾‾‾‾‾
     +--+-------------------------------+---------- step
        warmup (10)                     total (110)
```

Why: at step 0 the weights are random and the gradients are huge and
noisy; a full-size step would wreck them (warmup). Later, smaller steps
settle into a better minimum (decay).

---

## Step 5: `train_step(model, opt, micro_batches, lr, grad_clip, autocast)` → `(loss, grad_norm)`

```python
micro_batches = [(x1, y1), (x2, y2)]      # each (B, T) int64
loss, norm = train_step(model, opt, micro_batches, lr=1e-3, grad_clip=1.0)
# -> (4.1589..., 0.8123...)   mean of the two losses, gradient norm BEFORE clipping
```

The steps are in the docstring. The one that matters:

**Gradient accumulation.** The real run's step is 524,288 tokens. That's
64 micro-batches of 8 × 1,024, because 524,288 tokens don't fit through
the GPU at once. `.backward()` **adds** into `.grad`, so after 64 calls
the gradients are a sum of 64 means. Divide each loss by 64 before
`.backward()` and the sum becomes the mean over the whole step, exactly
the gradient one giant batch would give.

```
whole batch (4 rows):      loss = mean over 4 rows           -> grad G
two halves, divided by 2:  loss_a / 2 + loss_b / 2           -> grad G    ✓ same
two halves, not divided:   loss_a + loss_b                   -> grad 2G   ✗ twice the step
```

`test_accumulation_equals_one_big_batch` checks exactly this (with SGD,
so the update is the gradient itself).

- `autocast` is a context manager: `with autocast:` around the forward
  only. On the GPU it runs the matrix multiplies in bfloat16 (faster,
  half the memory traffic). Don't put `.backward()` inside it.
- `clip_grad_norm_` scales all gradients down together if their combined
  norm is above `grad_clip`, and returns the norm from **before**
  clipping. Log it: spikes in grad norm are the first sign of trouble.

---

## Step 6: `gpt2_tensors(model)` → `{name: float32 array}`

```python
t = gpt2_tensors(tiny_model)
t["h.0.attn.c_attn.weight"].shape   # -> (32, 96)    torch has (96, 32): transposed
t["h.0.attn.c_attn.bias"].shape     # -> (96,)
t["wte.weight"].shape               # -> (64, 32)    embeddings: as is
t["ln_f.weight"].dtype              # -> float32
sorted(t) == sorted(expected_shapes(cfg))   # Sprint 4's list of names: exactly these, nothing else
```

- `model.state_dict()` gives `{name: tensor}` with GPT-2's names already.
- `tensor.detach().float().cpu().numpy()`: off the autograd graph, to
  float32, off the GPU, to NumPy.
- The 4 Linear weights per block (`LINEAR_WEIGHTS`) get `.T`, then
  `np.ascontiguousarray` (a transposed view would be written in the
  wrong byte order).

**The acceptance test:** your exported tensors in your Sprint 4
`GPT2(...).forward(ids)` give the same logits as your PyTorch model
(to 2e-4). If it fails and the shapes test passes, look for a missed transpose.

---

## Step 7: the run

```bash
make speed     # bf16 vs fp32 tokens/sec: ~4,400 on the M4 Pro with the fused attention
make data      # once
make smoke     # tiny model for ~2 min. Watch: loss falls from ~10.8, eval lines, "saved", "exported"
make train     # then leave it
```

Reading `runs/fineweb-124m/train.log`:

```
step 1/4769 | loss 10.9893 | lr 2.52e-06 | grad 14.87 | 4,331 tok/s | 0.0% | eta 7d 0h
step 300/4769 | loss 5.1204 | ...                         words, then grammar
eval step 300 | val_loss 5.1088                           held-out FineWeb-Edu: should track loss
  > The capital of France is the most important part of the city ...
```

What to expect, roughly: the loss falls fast for the first few hundred
steps (word frequencies, then common phrases), then slowly for days. For
scale, the nanoGPT speedrun's target for a GPT-2-small-level model on
plain FineWeb is a validation loss of 3.28; FineWeb-Edu is a different
text mix, so treat that as a ballpark, not a target. If `val_loss` climbs
while `loss` falls, or the grad norm keeps spiking far above its usual
value, stop and look.

`make export` + `make bpb` any time mid-run: your model vs OpenAI's
GPT-2, both run by your Sprint 4 NumPy code.

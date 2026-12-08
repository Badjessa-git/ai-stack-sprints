# Sprint 09 guide: quantization, built from first principles

GPT-2 small stores every weight in 4 bytes, so it takes 498 MB. In this sprint we store most of those weights as 1-byte or half-byte integers, run the unchanged Sprint 4 model on them, and measure what that costs in quality and speed. This is the idea that lets llama.cpp, Ollama and MLX run large models on laptops.

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`, GPT-2 small from Sprint 4's download). The code under "The fix" passes all 18 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-int8-one-scale-per-column) · [Step 2](#step-2-two-int4-values-in-one-byte) · [Step 3](#step-3-int4-in-groups-of-32) · [Step 4](#step-4-a-dict-that-dequantizes-on-read) · [Step 5](#step-5-the-real-gpt-2-tests) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **weight** | One learned number in the model. | GPT-2 small has 124,439,808 of them. |
| **float32** | A 32-bit floating-point number: 4 bytes. | `0.0157` |
| **int8 / int4** | A whole number stored in 8 bits / 4 bits. We use -127..127 and -7..7. | int8 `-64`, int4 `7` |
| **quantize / dequantize** | Turn floats into small integers plus a scale / turn them back. | `0.5 → 32` (scale 0.0157) `→ 0.5039` |
| **scale** | The one float a group of weights shares: `w ≈ q × scale`. | `2.0 / 127 = 0.0157` |
| **step** | The gap between two neighbouring dequantized values. It equals the scale. Rounding error is at most half a step. | scale 0.0157 → worst error 0.0079 |
| **per-tensor / per-channel / per-group** | Who shares a scale: the whole matrix / one column / 32 consecutive weights in a column. | (768, 2304) matrix: 1 / 2,304 / 55,296 scales |
| **output channel** | One column `j` of a weight `W` of shape `(in, out)`: every weight that feeds output `j`. | |
| **axis** | One dimension of an array. For a `(rows, cols)` matrix, axis 0 runs down the rows, axis 1 across the columns. | `np.max(a, axis=0)` = max of each column |
| **keepdims** | Keep a reduced axis as size 1 instead of dropping it. | (8, 5) → `(1, 5)`, not `(5,)` |
| **broadcasting** | NumPy stretching size-1 axes so two shapes line up, matching from the right. | `(8, 5) * (1, 5)` → (8, 5) |
| **reshape vs transpose** | `reshape` re-reads the same numbers in row order under a new shape. `.T` swaps rows and columns. | `[[0,1,2],[3,4,5]]`: `.T` → `[[0,3],[1,4],[2,5]]`; `.reshape(3,2)` → `[[0,1],[2,3],[4,5]]` |
| **view** | A new way of indexing the same memory, not a copy. | `q.T` is a view of `q` |
| **nibble** | Half a byte: 4 bits. The low nibble is bits 0–3, the high nibble bits 4–7. | byte `1000 1001`: high `1000`, low `1001` |
| **two's complement** | How CPUs store negative integers: a negative number starts with a run of 1s. | -3 in 8 bits: `1111 1101` |
| **offset binary** | Store `v + 8` instead of `v`, so -8..7 becomes 0..15 with no sign bits. | -3 → 5 → `0101` |
| **bitwise ops** | `&` (AND: 1 where both are 1), `\|` (OR: 1 where either is 1), `<<` / `>>` (shift bits left / right). | `0x89 & 0x0F = 9`, `0x89 >> 4 = 8` |
| **logits** | The model's raw output scores, one per vocabulary token, before softmax. | |
| **NLL, nats** | Negative log-likelihood: the average of `-ln p(true next token)`. Measured in nats (natural log). Lower is better. | p = 0.5 → 0.693 nats |
| **bits per byte** | Total NLL converted to bits (÷ ln 2), divided by the number of bytes of text. Lower is better, and it doesn't depend on the tokenizer. | GPT-2 float32: 1.192 |
| **memory-bound** | The CPU spends its time waiting for bytes from memory, not doing arithmetic. | decode reads every weight once per token |
| **Amdahl's law** | Speeding up one part only helps in proportion to that part's share of the total time. | 63% of the time, 4× faster → 1.9× overall |

---

## The big picture

GPT-2 small's 497.8 MB is mostly two things: the **48 block matrices** (4 per transformer block × 12 blocks, 339.7 MB) and the token embedding `wte` (50257, 768, 154.4 MB). We quantize the block matrices and leave everything else in float32.

```
GPT-2 small, float32                                           497.8 MB
[============ 48 block matrices 339.7 MB ============][== wte 154.4 ==][rest]
                     |
                     v  quantize
int8 (1 byte + scales)         [== 85 MB ==]             [== wte ==]  243 MB
int4 group 32 (5 bits/weight)  [= 53 MB =]               [== wte ==]  211 MB
```

Sprint 4 stores each block matrix as `(in, out)` and computes `y = x @ W`. **Column `j` holds every weight that feeds output `j`.** Keep that in mind: it decides which way we group weights.

The whole sprint is one formula and one question:

```
scale = max(|w| in the group) / qmax        qmax = 127 (int8) or 7 (int4)
q     = round(w / scale), clipped to [-qmax, qmax]
w'    = q × scale                           worst error: scale / 2
```

The scale is set by the **largest** weight in the group. So: **which weights share a scale?** Per-column for int8, per-group of 32 for int4.

| Step | Functions | Tests |
|---|---|---|
| 1 | `quantize_int8`, `dequantize_int8` | `TestInt8` |
| 2 | `pack_int4`, `unpack_int4` | `TestPack` |
| 3 | `quantize_int4`, `dequantize_int4` | `TestInt4` |
| 4 | `QuantizedParams` | `TestQuantizedParams` |
| 5 | (nothing new: real GPT-2) | `tests/test_real_gpt2.py` |
| then | measure | `make quality`, `make profile`, `make profile-int8` |

---

## Step 1: int8, one scale per column
### `quantize_int8` / `dequantize_int8`

> **The big idea:** one loud column ruins a shared scale, so every output column gets its own.

**Before you start:** axis, keepdims and broadcasting (see the [glossary](#glossary)).

#### The problem

int8 stores each weight in 1 byte instead of 4 (339.7 MB → 84.9 MB for the block matrices), but each weight snaps to one of 255 levels. Real weights aren't uniform: in `h.11.mlp.c_proj.weight` the largest weight is **9.21**, while the median column's largest is **0.96**. A shared scale gives every column steps sized for 9.21. On a 4×4 matrix with one loud column:

```
          col 0   col 1   col 2   col 3
row 0      0.02   -0.01    1.50    0.03
row 1     -0.03    0.02   -2.00    0.01
row 2      0.01    0.04    0.80   -0.02
row 3      0.04   -0.02   -1.20    0.02
                           ^ loud

per-tensor: ONE scale = 2.00 / 127 = 0.0157  for all four columns
            q, col 0:   1   -2    1    3      (4 levels used out of 255)

per-column: scales      0.0003  0.0003  0.0157  0.0002
            q, col 0:  63  -95   32  127      (fills the whole range)
```

Mean error on the three quiet columns: 0.0047 per-tensor, 0.000079 per-column, **59× smaller**.

#### The obvious attempt

Take the max of the whole matrix (`axis=None`). `test_per_channel_beats_per_tensor_with_an_outlier` builds the bad case: a (64, 8) matrix of weights around 0.02, column 3 made 100× louder.

```python
qt, st = quantize_int8(w, axis=None)    # one scale for everything
st                                      # [[0.0483]], shape (1, 1)
```

```
first 5 weights of column 0:   0.0025  -0.0141  -0.0109   0.0181  -0.0032
per-tensor, dequantized:       0.      0.       0.        0.       0.
per-column, dequantized:       0.0027  -0.0139  -0.0110   0.0179  -0.0033
```

A step is 0.0483 and every weight in column 0 is under half of that, so the column is erased. Per-column, the quiet columns' mean error drops from 0.0123 to 0.000087: **141× smaller** (the test asks for 10×). On real GPT-2 the gain is 4–12× per matrix.

#### The fix

```python
def quantize_int8(w, axis=0):
    abs_max = np.max(np.abs(w), axis=axis, keepdims=True)
    scale = np.where(abs_max == 0, 1.0, abs_max / 127).astype(np.float32)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8(q, scale):
    return q.astype(np.float32) * scale
```

On the test's `w = [[1.0, -4.0], [-0.5, 2.0]]`:

1. **`axis=0, keepdims=True`** gives one max per column, shape `(1, 2)`: `[[1.0, 4.0]]`. The size-1 axis lets `w / scale` broadcast down the rows. Without `keepdims`, `axis=1` gives shape `(rows,)`, which NumPy matches against the *columns*: `ValueError: operands could not be broadcast together with shapes (2,3) (2,)`.
2. **`abs_max / 127`** maps each column's largest weight to exactly ±127. We use ±127, not -128, so `+w` and `-w` always get `+q` and `-q`.
3. **The zero guard.** An all-zero column would have scale 0, and `0 / 0` is `nan`, whose int8 cast is undefined. With scale 1.0, every `q` is 0.
4. **`np.round`, then `np.clip`, then `.astype(np.int8)`.** Round to the nearest level (error ≤ half a step), keep it in range, store 1 byte. Here `w / scale = [[127, -127], [-63.5, 63.5]]` → `q = [[127, -127], [-64, 64]]`.
5. **`dequantize_int8`** multiplies `(in, out)` by `(1, out)`: every row gets the same per-column scales. Result: `[[1.0, -4.0], [-0.5039, 2.0157]]`. The two errors, 0.0039 and 0.0157, are exactly half of each column's step.

**Why per *output* column?** Because then a fast kernel can pull the scale out of the sum:

```
y[j] = Σᵢ x[i] · q[i, j] · scale[j]  =  scale[j] · Σᵢ x[i] · q[i, j]
```

So it can multiply by integers and apply the scale once per output: `(x @ q) * scale`. On a (64, 6) test matrix that matches `x @ dequantize_int8(q, scale)` to within 2.4e-6. With one scale per input *row*, the scale changes inside the sum and the trick fails.

<details><summary>Going deeper</summary>

- **Skipping `np.round`.** `(w / scale).astype(np.int8)` truncates toward zero: `-63.5 → -63` where the test expects `-64`, so the worst error becomes a whole step. On real GPT-2, per-column beats per-tensor by 4.1× (`h.0.attn.c_attn`), 7.5× (`h.11.mlp.c_proj`) and 12.5× (`h.0.mlp.c_proj`).
- **Rounding halves.** `np.round` sends exact halves to the nearest *even* number: `0.5 → 0`, `2.5 → 2`, `63.5 → 64`. Either neighbour is half a step away, so the bound still holds.
- **`.astype(np.float32)` on the scale** only matters for float64 input, which would otherwise give float64 scales (the test checks the dtype).
- **The clip is insurance.** `|w / scale|` can only exceed 127 by a float rounding hair, which still rounds to 127. But an escaped value would cast to garbage: `np.array([128.0, 200.0, 300.0]).astype(np.int8)` gives `[-128, -56, 44]` on this Mac.
</details>

> **Remember:** `scale = column max / 127`, `q = round(w / scale)`, error ≤ scale / 2. Scale per output column so one loud column can't erase the rest, and so the scale can be applied after the integer matmul.

#### Trace it

Quantize each column with `axis=0`. Write `scale` to 6 decimals.

| column | `scale` | `w / scale` | `q` | dequantized |
|---|---|---|---|---|
| `[0.5, -2.0, 1.0]` | 0.015748 | 31.75, -127, 63.5 | 32, -127, 64 | 0.5039, -2.0, 1.0079 |
| `[0.04, -0.1, 0.0254]` | ? | ? | ? | ? |
| `[0, 0, 0]` | ? | ? | ? | ? |

<details><summary>Answers</summary>

- `[0.04, -0.1, 0.0254]`: scale = 0.1 / 127 = 0.000787. `w / scale` = 50.8, -127, 32.26. `q` = 51, -127, 32. Dequantized: 0.04016, -0.1, 0.02520.
- `[0, 0, 0]`: the guard sets scale = 1.0. Everything is 0.
</details>

#### Questions

1. A column's largest weight is 0.5. What's its scale, and the largest error any weight in it can have?
   <details><summary>Answer</summary>scale = 0.5 / 127 = 0.003937; worst error = half a step = 0.001969. It depends only on the column's largest weight.</details>
2. `test_error_at_most_half_a_step` checks `err <= s / 2 + 1e-7`. The bound is exact in real arithmetic. Why the `1e-7`?
   <details><summary>Answer</summary>`w / scale` and `q * scale` are computed in float32, and each rounds. The result can land a hair past `s / 2`. In 200 random (64, 16) matrices we never saw it happen (the closest was 1e-7 *under*), but a test shouldn't depend on luck.</details>
3. In the outlier test, does the loud column 3 itself get better, worse or the same when we switch to per-column?
   <details><summary>Answer</summary>The same. The whole matrix's max lives in column 3, so its per-column scale equals the per-tensor scale. In the 4×4 example above, its errors are identical both ways (0.0039, 0, 0.0031, 0.0031).</details>

#### Further reading

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html): the "General broadcasting rules" section, matching shapes from the right, with a failing example. ~8 min.
- [LLM.int8() and bitsandbytes (Hugging Face)](https://huggingface.co/blog/hf-bitsandbytes-integration): absmax int8 worked on a small vector, and why outlier features break simple int8 in large models. ~15 min.
- [LLM.int8() paper abstract (arXiv 2208.07339)](https://arxiv.org/abs/2208.07339): "emergent outlier features", and keeping those dimensions in 16 bits. ~3 min.

---

## Step 2: two int4 values in one byte
### `pack_int4` / `unpack_int4`

> **The big idea:** add 8 so every value is a clean 4-bit pattern, then put two of them in one byte.

**Before you start:** two's complement, nibble and bitwise ops (see the [glossary](#glossary)).

#### The problem

Step 3 shrinks every weight to an integer from -7 to 7. Stored as int8, 3 is:

```
0000 0011        half the byte is wasted
```

Until two weights share a byte, "int4" is just int8 with worse accuracy: the block matrices would still take 84.9 MB. Packed, they take 42.5 MB plus scales. On a laptop, generating text is limited by how fast weights come out of memory, so bytes are what we're trying to save.

#### The obvious attempt

Shift the odd value into the top half (`<< 4`) and merge with OR (`|`):

```python
q = np.array([-3, 2], np.int8)
q[0::2] | (q[1::2] << 4)      # evens | (odds shifted up)  →  -3
```

```
-3        1111 1101
2 << 4    0010 0000
OR        1111 1101      the 2 vanished
```

A negative number starts with a run of 1s, and OR can only turn bits *on*. So a negative low value floods the high half. The other way round, `[2, -3]` gives `1101 0010`, which looks fine until we read it back: the high half is 13, and nothing in it says "negative". Both cases fail.

#### The fix

```
value      -8   -3    0    2    7
+ 8         0    5    8   10   15
bits     0000 0101 1000 1010 1111      always 4 bits, top 4 bits of the byte stay 0

pack [1, 0]:     even 1 → 9 = 1001 (low nibble)     odd 0 → 8 = 1000 (high nibble)
                 byte = 1000 1001 = 137 = 0x89
```

```python
def pack_int4(q):
    if q.shape[-1] % 2:
        raise ValueError("last axis must have even length")
    u = (q.astype(np.int16) + 8).astype(np.uint8)
    low, high = u[..., 0::2], u[..., 1::2]
    return (low | (high << 4)).astype(np.uint8)
```

```python
def unpack_int4(packed):
    low = packed & 0x0F
    high = packed >> 4
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.int8)
    out[..., 0::2] = low.astype(np.int8) - 8
    out[..., 1::2] = high.astype(np.int8) - 8
    return out
```

1. **`+ 8` into `uint8`.** This is the offset-binary fix: -8..7 becomes 0..15, so nothing spills into the other nibble. `uint8` is an unsigned byte, 0..255. Now `[-3, 2]` packs to 165 and unpacks back to `[-3, 2]`.
2. **`u[..., 0::2]`, `u[..., 1::2]`** are the even and odd positions along the last axis. `...` means "all the axes before", so the same line works on shape `(8,)` and `(2, 8)`. Even goes in the low nibble: nothing in the bits demands that, but `unpack_int4` must keep the same promise, and `test_layout` pins it (`[-8, 7] → 0xF0`).
3. **`& 0x0F` and `>> 4`** read the nibbles back: on 137 they give 9 and 8. `>> 4` only works because `packed` is *unsigned*. On a signed byte, `>>` copies the sign bit into the gap: `0xF0` read as int8 is -16, and `-16 >> 4` is -1, not 15.
4. **`.astype(np.int8)` before `- 8`.** Unsigned numbers can't go negative, they wrap: in uint8, `4 - 8` is **252**.
5. **The odd-length check.** With 3 values, the last has no partner. `test_odd_length_raises` wants a `ValueError`, not a silently dropped weight.

`test_roundtrip_every_value` packs all 16 values -8..7 as a (2, 8) array into `[[16, 50, 84, 118], [152, 186, 220, 254]]` and gets them back exactly.

<details><summary>Going deeper</summary>

- **Why `astype(np.int16)` first?** For our int8 input, `+ 8` can't overflow, so it's insurance: it turns any input into a roomy integer. A float array (`np.zeros(3)`) would otherwise make `|` fail with `TypeError: ufunc 'bitwise_or' not supported for the input types`.
- **`np.empty`** allocates without filling. That's fine because the next two lines write every slot.
</details>

> **Remember:** add 8 before packing and subtract 8 (in a signed type) after unpacking. Shift only unsigned bytes. The even-low / odd-high layout is a contract between the two functions.

#### Trace it

| pair | +8 | byte | decimal |
|---|---|---|---|
| `[1, 0]` | 9, 8 | `1000 1001` | 137 |
| `[3, -2]` | ? | ? | ? |
| `[-1, -5]` | ? | ? | ? |
| unpack `1010 0100` | → ? | | |

<details><summary>Answers</summary>

`[3, -2]` → 11, 6 → `0110 1011` = 107. `[-1, -5]` → 7, 3 → `0011 0111` = 55. `1010 0100` → low 4, high 10 → `[-4, 2]`.
</details>

#### Questions

1. Quantization only produces -7..7, but the round-trip test uses -8..7. What breaks with an offset of 7 instead of 8?
   <details><summary>Answer</summary>-8 + 7 = -1, which becomes 255 = `1111 1111` in uint8. It floods the high nibble, the same bug as the obvious attempt: `[-8, 7]` packs to 255 and the 7 is lost.</details>
2. What is `pack_int4(np.array([7, 7]))`? Why isn't it `0x77`?
   <details><summary>Answer</summary>255 (`0xFF`). Each 7 is stored as 7 + 8 = 15 = `1111`.</details>
3. llama.cpp's Q4_0 also stores `v + 8` in nibbles, but within a block of 32 it puts element *j* in the low nibble and *j + 16* in the high one. What does our `unpack_int4` produce from its bytes?
   <details><summary>Answer</summary>The right values in the wrong order: `x0, x16, x1, x17, …`. The packing layout is part of the file format.</details>

#### Further reading

- [Two's complement (Wikipedia)](https://en.wikipedia.org/wiki/Two%27s_complement): the 4-bit table in "Why it works". ~5 min.
- [Offset binary (Wikipedia)](https://en.wikipedia.org/wiki/Offset_binary): the general +8 trick, with a 4-bit table for K = 8. ~2 min.
- [Bitwise operation (Wikipedia)](https://en.wikipedia.org/wiki/Bitwise_operation): AND, OR, and logical vs arithmetic shifts. ~12 min.

---

## Step 3: int4 in groups of 32
### `quantize_int4` / `dequantize_int4`

> **The big idea:** with only 15 levels, one scale per column is too coarse, so every 32 consecutive weights in a column get their own scale.

**Before you start:** Steps 1 and 2, and reshape vs transpose (see the [glossary](#glossary)).

#### The problem

int4 has 15 levels. Per column, a step is the column's max / 7: 18× coarser than int8's. Every weight under half a step rounds to zero. On `h.0.attn.c_attn` (768, 2304):

| Scheme | Mean error | Weights rounded to 0 |
|---|---|---|
| int8 per column | 0.00137 | |
| int4 per column | 0.0249 | 24% |
| int4, groups of 128 | 0.0195 | 19% |
| int4, groups of 32 | 0.0150 | 15% |

#### The obvious attempt

Step 1 with 7 instead of 127, on one column of 8 weights with one loud weight:

```
w:                     0.02  -0.05   0.11   0.9   -0.03   0.04   0.07  -0.01
one scale 0.1286   q:  0      0      1      7      0      0      1      0
dequantized:           0      0      0.129  0.9    0      0      0.129  0
```

The 0.9 sets the step for everyone, so six of eight weights vanish. Mean error: 0.0284.

#### The fix

Split the column into groups and give each its own scale:

```
               group 0 (scale 0.1286)     | group 1 (scale 0.01)
w:             0.02 -0.05  0.11  0.9      | -0.03  0.04  0.07 -0.01
q:             0     0     1     7        | -3     4     7    -1
dequantized:   0     0     0.129 0.9      | -0.03  0.04  0.07 -0.01   (exact)
```

Mean error drops to 0.0111: the loud weight only hurts its own group. The cost is one float32 scale per group, 4 bytes per 32 weights = 1 extra bit, so 5 bits per weight (4.25 with groups of 128). One `reshape` makes the groups: runs of consecutive **rows** within one column.

```
w (in=8, out=2)            groups = w.reshape(2, 4, 2)      scale shape (2, 1, 2)
     c0  c1                  group 0       group 1          one per group per column
r0 [  0   1 ] -+            [[ 0  1]      [[ 8  9]
r1 [  2   3 ]  | group 0     [ 2  3]       [10 11]          [[s00 s01]]   group 0
r2 [  4   5 ]  |             [ 4  5]       [12 13]          [[s10 s11]]   group 1
r3 [  6   7 ] -+             [ 6  7]]      [14 15]]
r4 [  8   9 ] -+
r5 [ 10  11 ]  | group 1    g[0, :, 0] = [0, 2, 4, 6]       rows 0..3 of column 0
r6 [ 12  13 ]  |            g[1, :, 0] = [8, 10, 12, 14]    rows 4..7 of column 0
r7 [ 14  15 ] -+
```

No number moves: `reshape` only re-indexes them.

```python
def quantize_int4(w, group_size=32):
    n_in, n_out = w.shape
    if n_in % group_size:
        raise ValueError(f"{n_in} rows don't split into groups of {group_size}")
    groups = w.reshape(n_in // group_size, group_size, n_out)
    abs_max = np.max(np.abs(groups), axis=1, keepdims=True)
    scale = np.where(abs_max == 0, 1.0, abs_max / 7).astype(np.float32)
    q = np.clip(np.round(groups / scale), -7, 7).astype(np.int8)
    q = q.reshape(n_in, n_out)
    return pack_int4(q.T), scale
```

```python
def dequantize_int4(packed, scale, group_size=32):
    q = unpack_int4(packed).T
    n_in, n_out = q.shape
    groups = q.reshape(n_in // group_size, group_size, n_out)
    w = groups.astype(np.float32) * scale
    return w.reshape(n_in, n_out)
```

With the test's `w` of shape (64, 6) and groups of 32:

1. **`w.reshape(n_in // group_size, group_size, n_out)`** turns (64, 6) into **(2, 32, 6)**: group, row within group, column. The check before it makes sure the groups tile exactly: 40 rows raise `ValueError: 40 rows don't split into groups of 32`.
2. **`np.max(..., axis=1, keepdims=True)`** reduces over "row within group": shape **(2, 1, 6)**, 12 scales. Without `keepdims` the shape is (2, 6), and `groups / scale` fails: `operands could not be broadcast together with shapes (2,32,6) (2,6)`.
3. **`pack_int4(q.T)`.** `pack_int4` pairs values along the *last* axis, but we want pairs along the *input* axis. Transposing to (6, 64) gives **(6, 32)** bytes: one row per output column, groups contiguous, like llama.cpp's blocks. Without `.T`, it would pair neighbouring columns, giving (64, 3), and an odd column count like (64, 5) would raise `ValueError: last axis must have even length`.
4. **`unpack_int4(packed).T`** in dequantize turns (6, 64) back into (64, 6). This is where the most tempting bug lives. `.reshape(64, 6)` has the right shape and raises no error, but it scrambles:

```
q (in=4, out=2)                [[1, 2], [3, 4], [5, 6], [7, -7]]
unpack_int4(pack_int4(q.T))    [[1, 3, 5, 7], [2, 4, 6, -7]]      one row per column
  .T                           [[1, 2], [3, 4], [5, 6], [7, -7]]  correct
  .reshape(4, 2)               [[1, 3], [5, 7], [2, 4], [6, -7]]  scrambled
```

On the test's (64, 6) matrix, `reshape` here gives a mean error of **1.13** (weights average 0.80 in size). The correct `.T` gives **0.086**. Every shape check still passes.

<details><summary>Going deeper</summary>

- **Group sizes on random weights.** `test_smaller_groups_are_more_accurate` on a (256, 8) matrix: mean errors 0.066 (16), 0.078 (32), 0.097 (128).
- **Copies.** `q.T` is a view, but reshaping a transposed view can't be done by re-indexing, so `q.reshape(...)` in dequantize makes a copy. Correct, just not free.
- **Memory order of `packed`.** Because `pack_int4` reads through the `q.T` view, `packed` has shape (6, 32) but its bytes are laid out column by column in memory. NumPy doesn't care. Before handing the bytes to a kernel or a file, call `np.ascontiguousarray(packed)`.
</details>

> **Remember:** group = `group_size` consecutive rows of one column, made by one `reshape`, with scales of shape `(n_groups, 1, out)`. Transpose before packing and after unpacking. `.reshape` in place of `.T` is a silent scramble.

#### Trace it

Part A: shapes for `w` of shape (256, 8), `group_size=16`.

| after | shape |
|---|---|
| `w.reshape(...)` | ? |
| `scale` | ? |
| `q.T` | ? |
| `packed` | ? |

Part B: one column `[0.3, -0.7, 0.1, 0.6]`, `group_size=2`. Fill in the scales, `q`, and the two bytes.

<details><summary>Answers</summary>

Part A: (16, 16, 8) → (16, 1, 8) → (8, 256) → (8, 128) uint8.

Part B: group 0 `[0.3, -0.7]`: scale 0.1, `q = [3, -7]`. Group 1 `[0.1, 0.6]`: scale 0.0857, `q = [1, 7]`. Bytes: (3, -7) → 11, 1 → `0001 1011` = 27; (1, 7) → 9, 15 → `1111 1001` = 249.
</details>

#### Questions

1. Group 32 costs 5 bits per weight. Check the 211 MB: 84.9M block weights at 5 bits, plus the float32 rest. Then group 128.
   <details><summary>Answer</summary>The float32 rest is 497.8 − 339.7 = 158.1 MB. Group 32: 84.93M × 5 / 8 = 53.1 MB → 211.1 MB. Group 128: 84.93M × 4.25 / 8 = 45.1 MB → 203.2 MB.</details>
2. A nibble can hold -8. Why does int4 still use -7..7?
   <details><summary>Answer</summary>Symmetry, as in Step 1: -8 has no positive partner, so `+w` and `-w` would not always get `+q` and `-q`.</details>
3. You get `packed` of shape (6, 32) and `scale` of shape (4, 1, 6). What was `w.shape` and `group_size`?
   <details><summary>Answer</summary>32 bytes = 64 weights per column, so `w` was (64, 6). 4 groups over 64 rows means `group_size` = 16.</details>

#### Further reading

- [NumPy: Copies and views](https://numpy.org/doc/stable/user/basics.copies.html): why `.T` is free and why reshaping a transposed array needs a copy. ~5 min.
- [A Visual Guide to Quantization (Maarten Grootendorst)](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization): "Range Mapping and Clipping" for outliers, and "GGUF" for block-wise scales. ~20 min.
- [llama.cpp `ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h): search `block_q4_0`, our group-32 int4 with a 2-byte scale. ~5 min.

---

## Step 4: a dict that dequantizes on read
### `QuantizedParams`

> **The big idea:** store `(q, scale)` out of sight, and hand out a fresh float32 matrix every time the model asks for one.

**Before you start:** Sprint 4's `GPT2` reads its weights only as `p[name]`. In Python, `obj[key]` calls `obj.__getitem__(key)`, so a class decides what `[]` returns.

#### The problem

We want the block matrices **small at rest**, the model **unchanged** (`GPT2(cfg, qp).forward(ids)` just works), and the model **seeing float32**, because Sprint 4 computes `x @ p[name]`.

#### The obvious attempt

**Quantize, then dequantize straight away.** A normal dict holding `dequantize_int8(*quantize_int8(w))` runs, and shows the quality cost. But it holds float32 again: 417,280 bytes on the test model, exactly the original size.

**Store `(q, scale)` in a normal dict.** Then `p[name]` hands the model a tuple, and the first matmul fails:

```
ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 1 dimensions. ...
```

We want to store `(q, scale)` but hand out float32: a dict whose `[]` dequantizes.

#### The fix

The scaffold gives you `QUANTIZE`, `__init__` and `__contains__`. You write `from_params`, `__getitem__` and `nbytes`.

```python
class QuantizedParams(dict):
    QUANTIZE = (
        ".attn.c_attn.weight",
        ".attn.c_proj.weight",
        ".mlp.c_fc.weight",
        ".mlp.c_proj.weight",
    )

    def __init__(self, bits=8, group_size=32):
        super().__init__()
        self.bits, self.group_size = bits, group_size
        self.packed = {}

    @classmethod
    def from_params(cls, params, bits=8, group_size=32):
        qp = cls(bits, group_size)
        for name, w in params.items():
            if name.endswith(cls.QUANTIZE):
                if bits == 8:
                    qp.packed[name] = quantize_int8(w)
                else:
                    qp.packed[name] = quantize_int4(w, group_size)
            else:
                qp[name] = w
        return qp

    def __getitem__(self, name):
        if name in self.packed:
            q, scale = self.packed[name]
            if self.bits == 8:
                return dequantize_int8(q, scale)
            return dequantize_int4(q, scale, self.group_size)
        return super().__getitem__(name)

    def __contains__(self, name):
        return name in self.packed or dict.__contains__(self, name)

    def nbytes(self):
        floats = sum(v.nbytes for v in self.values())
        quantized = sum(q.nbytes + s.nbytes for q, s in self.packed.values())
        return floats + quantized
```

Where things live, and what `p[name]` does:

```
QuantizedParams  (is a dict)
+-------------------------------------------------------------+
| dict entries: name -> float32 array (as given)              |
|   wte.weight  wpe.weight  ln_1/ln_2/ln_f  biases            |
|-------------------------------------------------------------|
| self.packed: name -> (q, scale)     48 block matrices       |
|   int8: (int8 (in, out),    float32 (1, out))               |
|   int4: (uint8 (out, in/2), float32 (in/32, 1, out))        |
+-------------------------------------------------------------+

p["h.0.mlp.c_fc.weight"]
  -> __getitem__ -> in self.packed? yes -> (q, scale)
  -> dequantize -> NEW float32 (768, 3072) -> x @ W -> freed

p["wte.weight"]
  -> __getitem__ -> in self.packed? no -> normal dict lookup -> the same float32 array
```

1. **`name.endswith(cls.QUANTIZE)`** accepts a tuple: True if any suffix matches. That picks exactly the four block matrices per layer. `".weight"` alone would also catch layer norms and embeddings. `test_only_block_matrices_are_quantized` checks `len(qp.packed) == 4 * n_layer`.
2. **`__getitem__` dequantizes on every read.** It's a new array each time (`qp[name] is qp[name]` is False). Nothing is cached, so memory stays small. Everything else falls through to `super().__getitem__`, including the `KeyError` for a missing name.
3. **The trick stops at `[]`.** Built-in dict methods read the storage directly: `qp.get(block_name)` returns **None**, and `dict(qp)`, `qp.values()` and `len(qp)` (20, not 28) see only the float entries. Sprints 4 and 5 only use `p[name]`, so that's fine. The given `__contains__` makes `name in qp` see quantized names.
4. **`nbytes` measures bytes at rest:** `self.values()` (float entries only) plus every `q` and `scale`. The tempting `qp[k].nbytes` calls `__getitem__` and measures the dequantized float32: 417,280, the unquantized size. The right answers on the test model are int8 **126,976** (`rest + n + 4 * cols` = 24,064 + 98,304 + 4 × 1,152) and int4 **85,504** (`rest + n // 2 + 4 * (n // 32)` = 24,064 + 49,152 + 4 × 3,072).

#### Dequantize-on-access vs real integer kernels

Every `p[name]` rebuilds a full float32 matrix. One decode step reads all 48 block matrices, so it creates **339.7 MB of new float32 per token** (more, counting the `astype` copy), then the matmul reads it back. The float32 model just reads its 339.7 MB once. So in NumPy the quantized model moves *more* memory and is slower: 43 ms vs 6.5 ms per step for int8.

A **real integer kernel** (llama.cpp, bitsandbytes) never builds the float matrix. It converts a few bytes at a time in CPU registers, multiplies, and applies the scale to the output: the `(x @ q) * scale` identity from Step 1 (for int4, one partial sum per group). NumPy can't: `x @ q8` with int8 `q8` silently converts `q8` to float32 first. Right answer (within 2.1e-5), no work saved.

> **Remember:** `QuantizedParams` is small at rest because the block matrices live in `self.packed` as `(q, scale)`, and every `p[name]` builds float32 on the fly. That's correct and small, but slow in NumPy: the speed only comes from kernels that compute on the integers.

#### Trace it

On the test model (`n_layer=2`, `n_embd=64`), with `qp = QuantizedParams.from_params(p, bits=8)`:

| expression | result |
|---|---|
| `len(qp.packed)` | ? |
| `"wte.weight" in dict(qp)` | ? |
| `"h.0.mlp.c_fc.weight" in qp` | ? |
| `qp.get("h.0.mlp.c_fc.weight")` | ? |
| `qp["h.0.mlp.c_fc.weight"].dtype, .shape` | ? |

<details><summary>Answers</summary>

8 (4 × 2 layers). True. True (through `__contains__`). None (`get` bypasses `__getitem__`). float32, (64, 256).
</details>

#### Questions

1. Could we cache each dequantized matrix on first read to win the speed back? What happens to memory?
   <details><summary>Answer</summary>After one forward pass every block matrix would be cached in float32, so real memory ends up *above* the float32 model's 498 MB (all the floats plus the int8 copies). `nbytes` wouldn't notice, because it only counts `self.values()` and `self.packed`.</details>
2. How many bytes does `h.0.attn.c_attn.weight` (768, 2304) take at rest in int8, and in int4 with groups of 32?
   <details><summary>Answer</summary>int8: 1,769,472 bytes of `q` + 2,304 × 4 = 9,216 of scales = **1,778,688**. int4: 884,736 bytes of nibbles + 24 × 2,304 × 4 = 221,184 of scales = **1,105,920**. Scales are 20% of the int4 matrix, which is why llama.cpp stores them as 2-byte halves.</details>
3. If a model called `p.get(name)`, what would break, and what would you add?
   <details><summary>Answer</summary>`get` returns None for every block matrix, so the first matmul fails. Override `get` to call `self[name]` when `name in self`, and return the default otherwise.</details>

#### Further reading

- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): compute-bound, memory-bound ("Bandwidth") and overhead. Written for GPUs, but the reasoning carries over. ~25 min.
- [LLM.int8() and bitsandbytes (Hugging Face)](https://huggingface.co/blog/hf-bitsandbytes-integration): "Inside the MatMul" shows a real int8 matmul that dequantizes only the output. ~15 min.

---

## Step 5: the real GPT-2 tests

> **The big idea:** on real weights, int8 costs almost nothing and int4 costs a little.

`tests/test_real_gpt2.py` runs Sprint 4's GPT-2 on a 57-token paragraph and measures NLL (see the [glossary](#glossary)):

| Weights | NLL | Difference from float | Test limit |
|---|---|---|---|
| float32 | 2.0820 | | |
| int8 per-channel | 2.0886 | +0.0066 | < 0.02 |
| int4, groups of 128 | 2.2315 | +0.149 | (not tested) |
| int4, groups of 32 | 2.1721 | +0.090 | < 0.3 |

Why is int8 nearly free? Its mean error per weight is about **1%** of the average weight's size (1.0% for `h.0.attn.c_attn`, 1.6% for `h.11.mlp.c_proj`). int4 with groups of 32 is about **11%**. The model shrugs off the first and partly absorbs the second.

`test_int8_halves_the_file` checks that int8 (243.3 MB) is under half of float32 (248.9 MB). It just makes it, because `wte` stays float.

> **Remember:** int8 per-channel: +0.007 nats. int4 group 32: +0.09 nats. Smaller groups cost bytes and buy quality.

#### Questions

1. Why does group 128 lose more than group 32?
   <details><summary>Answer</summary>Each scale covers 4× more weights, so it's more likely one loud weight sets a coarse step for many quiet ones (19% vs 15% of weights rounded to zero on `h.0.attn.c_attn`).</details>
2. Quantizing `wte` per row with int8 would shrink the int8 model to about how many MB? Would `test_int8_halves_the_file` still be close?
   <details><summary>Answer</summary>`wte` in int8 is 38.6 MB + 0.2 MB of row scales = 38.8 MB instead of 154.4, so the model drops to about 127.7 MB: far under half.</details>

---

## Running the benchmarks

`make quality` takes a few minutes. Both benchmarks need Sprint 4 (the model) and Sprint 5 (`forward_cached`).

### `make quality`

```
weights                MB  bits/byte  tokens/sec  greedy
float32               498      1.192       147.7  ' great scientist, but he was also a'
int8 per-channel      243      1.192        21.7  ' great scientist, but he was also a'
int4 group 128        203      1.265         5.7  ' great physicist, and he was a great'
int4 group 32         211      1.230         6.3  ' great physicist, but he was a great'
```

- **MB:** `nbytes()` / 1e6. Same on every machine.
- **bits/byte:** quality on 4,096 tokens of held-out WikiText-103. Lower is better. Same on every machine. int8 changes nothing in three decimals; int4 costs +3.2% (group 32) and +6.1% (group 128).
- **tokens/sec:** 16 timed decode steps. **Depends on the machine.** Compare ratios within one run: int8 is 6.8× slower than float32 here, int4 23–26×. Group 128 is no faster than group 32, because the cost is rebuilding the float matrix, not the number of scales.
- **greedy:** the 8 tokens after "Albert Einstein was a", always taking the most likely token. int8 is word-for-word the same; int4 drifts ("physicist") but stays sensible.

**What this tells you:** quantization buys size, int8 costs no measurable quality, and in NumPy every quantized model is slower.

### `make profile` and `make profile-int8`

One decode step (one new token, 256 tokens of context), split into parts. It reads weights through `p[name]` like the model, so dequantization lands in the "matmuls" row.

```
                          float32           int8              int4 (--bits 4)
matmuls (4 per block)     4.08 ms   63%    39.97 ms   92%    158.68 ms   97%
attention over cache      0.50 ms    8%     0.69 ms    2%      0.78 ms    0%
layer norm + gelu         0.51 ms    8%     0.67 ms    2%      0.77 ms    0%
output head               1.39 ms   21%     1.96 ms    5%      3.06 ms    2%
total                     6.50 ms          43.29 ms           163.29 ms
```

- **Compare the shares, not the times.** Times depend on the machine and its load. Our float32 shares (63 / 8 / 8 / 21%) are close to the README's.
- **float32 decode is memory-bound.** The block matmuls read 339.7 MB in 4.08 ms (about 83 GB/s), and each weight is used for one multiply-add per token. So reading 4× fewer bytes *could* make that row up to 4× faster.
- **With int8, the matmul row grows 10×** (4.08 → 39.97 ms): 48 freshly built float32 matrices per step. int4 is 4× worse again, because unpacking makes several passes (mask, shift, strided writes, a transpose copy, the multiply).
- **Amdahl's law limits a real kernel.** If only the block matmuls got 4× faster: 4.08/4 + 0.50 + 0.51 + 1.39 = **3.42 ms**, 1.9× overall. The output head would then be 41% of the step, the next thing to shrink.

**What this tells you:** the step is dominated by reading weights, so fewer bytes is the right lever, but only a kernel that computes on the integers can pull it.

#### Questions

1. int8 reads 4× fewer weight bytes than float32, yet it's about 7× slower here. Explain both halves.
   <details><summary>Answer</summary>The 4× is bytes *at rest*. But `p[name]` rebuilds each matrix as float32 every step, so the step writes and re-reads 339.7 MB of new float32 plus the int8 reads and the conversion work. The matmul row goes from 4.08 to 39.97 ms.</details>
2. Why is bits/byte a better comparison than "the greedy text looks the same"?
   <details><summary>Answer</summary>Greedy text is 8 tokens on one prompt and only shows the top choice. Bits/byte averages over 4,096 tokens and counts the probability given to every real next token, so it catches small losses (int4's +3.2%) that one sentence hides.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `quantize_int8` / `dequantize_int8`

| Step | Purpose | Without it |
|---|---|---|
| `max(abs(w), axis=0, ...)` | one scale per output column | `axis=None`: one loud column erases the quiet ones (141× worse) |
| `keepdims=True` | scale `(1, out)` broadcasts over `(in, out)` | with `axis=1`: `(2,3) / (2,)` broadcast `ValueError` |
| `np.where(abs_max == 0, 1.0, ...)` | all-zero column gets scale 1 | `0 / 0 = nan`, undefined int8 cast |
| `np.round` | nearest level, error ≤ half a step | truncation: -63.5 → -63, error up to a full step |
| `clip(-127, 127)`, `astype(int8)` | 1 byte, symmetric range | an escaped 128.0 casts to -128 |
| `q.astype(float32) * scale` | per-column dequantize | n/a |

### `pack_int4` / `unpack_int4`

| Step | Purpose | Without it |
|---|---|---|
| even-length check | pairs need partners | last value silently dropped |
| `+ 8` into `uint8` | -8..7 → clean 0..15 | `[-3, 2]` packs to `1111 1101`, the 2 is lost |
| even → low, odd → high | contract with unpack | `test_layout` fails; pairs come back swapped |
| `>> 4` on uint8 | bring the high nibble down | on int8, `0xF0 >> 4` is -1, not 15 |
| `astype(int8)` before `- 8` | allow negatives | in uint8, `4 - 8` = 252 |

### `quantize_int4` / `dequantize_int4`

| Step | Purpose | Without it |
|---|---|---|
| `n_in % group_size` check | groups tile the input axis | less clear error from `reshape` |
| `reshape(n_in // g, g, n_out)` | group = `g` consecutive rows of one column | per column: 24% of real weights round to 0 |
| `axis=1, keepdims=True` | scale `(n_groups, 1, out)` | `(2,32,6) / (2,6)` broadcast `ValueError` |
| `pack_int4(q.T)` | pack along the input axis, `(out, in/2)` | (64, 3) instead of (6, 32); odd `n_out` raises |
| `unpack_int4(packed).T` | back to `(in, out)` | `.reshape` scrambles silently: error 1.13 vs 0.086 |

### `QuantizedParams`

| Step | Purpose | Without it |
|---|---|---|
| `endswith(cls.QUANTIZE)` | only the 48 block matrices | quantizing `wte` / layer norms: quality cost for little size |
| `(q, scale)` in `self.packed` | compact form outside the dict | tuple in the dict: the matmul raises `ValueError` |
| `__getitem__` dequantizes | float32 on every `p[name]` | eager dequantize: no saving (417,280 bytes) |
| `nbytes` via `values()` + `packed` | bytes at rest | `qp[k].nbytes` measures float32 (417,280) |
| (limitation) `get`, `values`, `dict(qp)` | bypass `__getitem__` | `qp.get(block_name)` is None |

---

## Notes on the scaffold (for the maintainer)

- **`test_zero_column` doesn't catch a missing zero guard on Apple Silicon.** Without the guard, `0 / 0 = nan`, and on this Mac casting `nan` to int8 gives 0, so the test passes. The cast is undefined, and other CPUs give other values (`-128` is common on x86). A stronger test would assert the scale is nonzero or check for `nan` in `w / scale`.
- **The Makefile runs tests with `-W ignore::RuntimeWarning`**, which hides the "invalid value encountered in divide" warning that would otherwise reveal a missing guard. `profile_decode.py` also filters `RuntimeWarning`.
- **README speeds vary by machine.** The README's tokens/sec (49.5 / 9.3 / 2.6 / 3.7) and profile times (7.6 ms matmuls) were measured on 2 threads with other jobs running. We got 147.7 / 21.7 / 5.7 / 6.3 and 4.08 ms. MB and bits/byte matched exactly. The README's "60% to 91%" matmul share matches ours (63% → 92%) closely.
- **`test_forward_close_to_float` has a thin int8 margin:** 0.016 against a limit of 0.02 (int4: 0.355 against 0.5). A different seed or `scale` in `random_params` could tip it.
- **`profile_decode.py` approximates a decode step:** `x` and the key cache are random, three of the four matmuls take the same `x` (not each layer's real input), attention reuses the key cache as values, and only `ln_1` is timed (not `ln_2` or `ln_f`). Fine for shares, not for exact times.
- **`packed` is column-major in memory.** `pack_int4(q.T)` returns a (out, in/2) array with `F_CONTIGUOUS` set, because it's built through the transposed view. NumPy handles it; a kernel or file writer would need `np.ascontiguousarray` first.
- `test_int8_halves_the_file` passes by 5.6 MB (243.3 vs 248.9) only because `wte` stays float; quantizing `wte` would make it trivially true.

# Sprint 09 guide: what each function takes and returns

One input → output example per function, taken from the tests.

## The big picture

A float32 weight takes 4 bytes. Quantizing stores it as a **small integer**
plus one **float scale** shared by a group of weights:

```
w  ≈  q * scale
int8: q in [-127, 127]   1 byte per weight
int4: q in [-7, 7]       half a byte (two per byte)
```

**Symmetric** quantization, for one group:

```
scale = max(|w| in the group) / qmax          qmax = 127 (int8) or 7 (int4)
q     = round(w / scale), clipped to [-qmax, qmax]
back:   w ≈ q * scale                         worst error: half a step, scale / 2
```

The whole game is the **group**. One big outlier makes the group's scale big,
so every other weight in it gets coarse steps. Smaller groups mean smaller
errors, but more scales to store.

GPT-2 weights are `(in, out)` (Sprint 4's Conv1D layout). Each **column** is
one output unit.

---

## Step 1: int8, one scale per column

### `quantize_int8(w, axis=0)` → `(q, scale)`

`axis=0` means "reduce over the rows (inputs)", which gives one scale per
column. `scale` keeps that axis as size 1 (`keepdims=True`), so `q * scale`
broadcasts back.

```python
w = [[ 1.0, -4.0],
     [-0.5,  2.0]]
# column 0: max |w| = 1.0  -> scale 1/127;  column 1: max |w| = 4.0 -> scale 4/127
q, s = quantize_int8(w)
q      # -> [[ 127, -127],
       #     [ -64,   64]]        -0.5 * 127 = -63.5 -> -64;  2.0 / (4/127) = 63.5 -> 64
s      # -> [[1/127, 4/127]]      shape (1, 2), float32

w = random (8, 5)  ->  q: int8 (8, 5),  s: float32 (1, 5)
```

- `axis=None` means one scale for the whole matrix ("per-tensor"). The test
  shows per-column is at least 10× more accurate when one column is 100× louder.
- **A column that's all zeros** would give `scale = 0` and divide by zero.
  Use `scale = 1.0` for it instead (`np.where(scale == 0, 1.0, scale)`).
- `q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)`.

### `dequantize_int8(q, scale)`

`q.astype(np.float32) * scale`. The test checks that every error is at most `scale / 2`.

---

## Step 2: packing two int4 values into one byte

A byte has 8 bits: two **nibbles** of 4 bits, each holding 0..15. int4 values
are -8..7, so add 8 to get 0..15.

```
values:   a (EVEN index)   b (ODD index)
shift:    a + 8            b + 8
byte  =   (a + 8)  |  ((b + 8) << 4)      even in the LOW nibble, odd in the HIGH nibble
```

### `pack_int4(q)`: `(..., n)` ints → `(..., n/2)` uint8

```python
pack_int4([-8, 7])    # -8+8 = 0 (low), 7+8 = 15 (high)  ->  0xF0 = 240
pack_int4([1, 0])     #  1+8 = 9 (low), 0+8 = 8 (high)   ->  0x89 = 137

q = [[-8, -7, ..., -1], [0, 1, ..., 7]]     (2, 8)
pack_int4(q)                                 -> uint8, shape (2, 4)

pack_int4(np.zeros(3))                       # raises ValueError (odd length)
```

Even and odd elements along the last axis: `q[..., 0::2]` and `q[..., 1::2]`.
Widen them to uint8 **before** shifting, or `<< 4` overflows.

### `unpack_int4(packed)`: the inverse

```
low  = packed & 0x0F          (the even values + 8)
high = packed >> 4            (the odd values + 8)
interleave them back: even, odd, even, odd ...   then subtract 8, as int8
```

`np.stack([low, high], axis=-1).reshape(..., n)` does the interleaving.

---

## Step 3: int4 in groups of 32 rows

4 bits is too coarse for one scale per column, so each **column is cut
into groups of `group_size` consecutive rows**, and each group gets its own scale.

### `quantize_int4(w, group_size=32)` → `(packed, scale)`

```
w:                          (in, out)                    e.g. (64, 6)
view as groups:             (in/g, g, out)               (2, 32, 6)
scale = max|w| per group/7: (in/g, 1, out)               (2, 1, 6)     keepdims on axis 1
q = round(w / scale), clip to [-7, 7]   -> back to (in, out)
pack along the INPUT axis:  pack_int4 packs the LAST axis, so pack q.T
packed:                     (out, in/2)                  (6, 32) uint8
```

```python
w = random (64, 6)
p, s = quantize_int4(w, group_size=32)
p.dtype, p.shape     # -> uint8, (6, 32)
s.shape              # -> (2, 1, 6)
quantize_int4(np.zeros((40, 2)), group_size=32)   # raises ValueError: 40 isn't divisible by 32
```

All-zero groups get scale 1.0, the same as for int8.

### `dequantize_int4(packed, scale, group_size=32)`

The reverse: `unpack_int4(packed)` gives `(out, in)`. Transpose to `(in, out)`,
view as `(in/g, g, out)`, multiply by `scale`, then reshape back to `(in, out)` float32.

Tests:
- every error is at most `scale / 2`
- groups of 16 are more accurate than groups of 128

---

## Step 4: `QuantizedParams`: a dict that dequantizes on read

**Goal:** your Sprint 4 `GPT2` runs unchanged on quantized weights, because
it only ever does `p[name]`:

```python
qp = QuantizedParams.from_params(model.p, bits=8)
GPT2(cfg, qp).forward(ids)
```

### `from_params(params, bits, group_size)`

- **Names ending in `QUANTIZE`** (the 4 big matrices per block: `c_attn`,
  `attn.c_proj`, `c_fc`, `mlp.c_proj`): quantize them and store the result in
  `self.packed[name] = (q, scale)`.
- **Everything else** (`wte`, `wpe`, layer norms, biases): store as a normal
  dict entry with `self[name] = array`. These are small, or sensitive (`wte`
  is also the output head).

```python
qp = QuantizedParams.from_params(p, bits=8)
len(qp.packed)                       # -> 4 * n_layer
"wte.weight" in dict(qp)             # -> True   (stored as a plain float array)
"h.0.mlp.c_fc.weight" in qp          # -> True   (__contains__ checks packed too)
qp["h.0.mlp.c_fc.weight"].dtype      # -> float32 (dequantized when read)
```

### `__getitem__(name)`

If `name` is in `self.packed`, dequantize it (int8 or int4, depending on
`self.bits`) and return it. Otherwise return the normal dict lookup
(`super().__getitem__(name)`).

`__contains__` is already written: True if the name is in `self.packed` **or** in the dict.

### `nbytes()`: bytes at rest

The float entries' `.nbytes`, plus every `q.nbytes` and `scale.nbytes`. The test's formula:

```
int8:  rest + n         + 4 * cols          1 byte per weight + one float32 scale per column
int4:  rest + n // 2    + 4 * (n // 32)     half a byte per weight + one float32 per 32 weights
```

The forward pass with int8 must stay within 2% of float32, and int8 must be closer than int4.

**Why it runs slower in NumPy:** every `p[name]` dequantizes a whole matrix
again. Real speedups need kernels that compute directly on the integers
(llama.cpp, bitsandbytes). What you gain here is memory, not speed.

---

## Try it

```bash
make test
make quality             # float32 vs int8 vs int4 on real GPT-2: size, bits/byte, tokens/sec
make profile             # where the decode time goes
```

# Sprint 04 guide: GPT-2 in your own code, built from first principles

OpenAI trained GPT-2 on about 40 GB of text with a cluster of GPUs. We can't repeat that, but we can take the weights they published and run them on code we wrote: our own file reader, our own tokenizer, our own transformer in NumPy. When it works, our code completes "Albert Einstein was a" with "great scientist, but he was also a great philosopher", and scores **1.12 bits/byte** on held-out Wikipedia text, against 1.571 for the best Sprint 3 model.

Nothing here is new architecture. The work is making our code agree with OpenAI's on every detail, because a wrong detail usually doesn't crash. The model runs and writes "the the the the".

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`, GPT-2 small from `make download`), except the bits/byte and README speed figures, which are quoted from the README (see [Running the benchmarks](#running-the-benchmarks)). The code under "The fix" passes all 51 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-a-weight-file-is-a-header-and-a-pile-of-bytes) · [Step 2](#step-2-gpt-2s-byte-table-on-the-part-3-tokenizer) · [Step 3](#step-3-three-small-ops) · [Step 4](#step-4-all-heads-with-one-reshape) · [Step 5](#step-5-the-block) · [Step 6](#step-6-mapping-the-checkpoint-strictly) · [Step 7](#step-7-the-forward-pass) · [Step 8](#step-8-the-real-gpt-2) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **byte, hex** | 8 bits, a number 0..255. Hex writes it as two digits 0-9a-f. | `0x3f` = 63 |
| **hex dump** | A file shown as rows of hex bytes, with the offset of each row on the left. | `00000008  7b 22 ...` |
| **offset** | A position in a file, counted in bytes from some starting point. | data starts at offset 14,291 |
| **little-endian** | A multi-byte number stored lowest byte first. | 162 as 8 bytes: `a2 00 00 00 00 00 00 00` |
| **uint64** | An unsigned 64-bit (8-byte) integer. `struct` calls it `"<Q"` (little-endian). | |
| **JSON** | A text format for dicts and lists. | `{"dtype": "F32"}` |
| **dtype** | How NumPy reads the bytes of an array: float32 is 4 bytes per number, int64 is 8. | |
| **float32 / bfloat16** | 4-byte float / its top 2 bytes only (same range, fewer digits). | 3.14159 → bf16 3.140625 |
| **`.view(dtype)` vs `.astype(dtype)`** | `view` reads the same bytes as another type. `astype` converts each value. | 4 bytes `00 00 80 3f`: view as float32 → 1.0 |
| **memmap** | A NumPy array backed by a file on disk; bytes are read when touched. | `np.memmap(path, np.uint8, mode="r")` |
| **token, id** | A piece of text the model sees, and its number in the vocabulary. | `"Ġworld"` → 995 |
| **BPE merge, rank** | A rule "these two tokens become one"; rank is its position in the learned list (0 = learned first). | `"Ġ t"` is rank 0 |
| **UTF-8** | How text becomes bytes. ASCII is 1 byte; `é` is 2; 😀 is 4. | `"é".encode()` = `b'\xc3\xa9'` |
| **axis, keepdims** | Which dimension a reduction runs over / keep it as size 1 so the result still lines up. | `(4, 12).mean(-1, keepdims=True)` → `(4, 1)` |
| **broadcasting** | NumPy stretching size-1 axes so two shapes line up, matching from the right. | `(4, 12) - (4, 1)` works; `(4, 12) - (4,)` fails |
| **reshape vs transpose** | `reshape` re-reads the numbers in row order under a new shape. `transpose` reorders the axes. | see Step 4 |
| **Conv1D layout** | GPT-2 stores each weight as `(in, out)` and computes `x @ W`. Sprint 3's `Linear` stored `(out, in)` and computed `x @ W.T`. | `c_attn.weight` is (768, 2304) |
| **T, C, H, D, V** | Tokens in the sequence, model width (768), heads (12), head width (64), vocab size (50,257). | |
| **residual stream** | The `(T, C)` array that flows through the blocks; each block adds to it. | |
| **causal mask** | Stops position `t` from looking at positions after `t`. | |
| **logits** | Raw scores, one per vocabulary token, before softmax. | shape (T, 50257) |
| **tied head** | The output layer reuses the token embedding `wte`: `logits = x @ wte.T`. | |
| **NLL (nats)** | Average of `-ln p(true next token)`. Lower is better. A uniform guess over 50,257 tokens scores 10.82. | GPT-2 on the test paragraph: 2.082 |
| **bits per byte** | Total NLL in bits divided by bytes of text. Doesn't depend on the tokenizer. | GPT-2: 1.12 |

---

## The big picture

Sprint 3 trained a 3.7M-parameter model that completes "Albert Einstein was a" with "delegate and a new owner". GPT-2 small has 124,439,808 parameters and saw roughly 400× more text. The architecture is the same, so if we load its weights into our code correctly, we get its quality for free. "Correctly" is the whole sprint:

```
 data/gpt2/                         our code                                   out
 ┌──────────────────┐  Step 1   ┌──────────────┐  Step 6     ┌─────────────┐
 │ model.safetensors│ ────────> │ {name: array}│ ──────────> │ params dict │──┐
 │   548,105,171 B  │  load     │  160 tensors │ map_hf_names│ 148 tensors │  │
 └──────────────────┘           └──────────────┘             └─────────────┘  │
 ┌──────────────────┐  Step 2                                                 v   Steps 3-5, 7
 │ vocab.json       │ ────────> "Albert Einstein was a" ──> [42590, 24572, 373, 257] ──> GPT2.forward
 │ merges.txt       │  encode                                                    │
 └──────────────────┘                                                            v
                                              logits (4, 50257) ──> argmax ──> " great"
```

| Step | Functions | Tests |
|---|---|---|
| 1 | `read_header`, `bf16_to_f32`, `load` | `tests/test_safetensors.py` |
| 2 | `bytes_to_unicode`, `build_ranks`, `_encode_chunk`, `decode` | `tests/test_tokenizer.py` |
| 3 | `layer_norm`, `gelu`, `softmax` | `TestOps` |
| 4 | `attention` | `TestAttention` |
| 5 | `mlp`, `block` | `TestBlock` |
| 6 | `map_hf_names` | `TestLoading` |
| 7 | `GPT2.forward` | `TestModel` |
| 8 | (nothing new: real GPT-2) | `tests/test_real_gpt2.py` |

---

## Step 1: a weight file is a header and a pile of bytes
### `read_header` / `bf16_to_f32` / `load`

> **The big idea:** a `.safetensors` file is 8 bytes giving a length, a JSON header of that length, then raw numbers; every tensor is a slice of those raw numbers.

**Before you start:** byte, hex dump, little-endian, offset and `.view` vs `.astype` (see the [glossary](#glossary)).

#### The problem

`model.safetensors` is 548,105,171 bytes, and we need 160 named arrays out of it. PyTorch's older `.bin` format was a Python pickle, and [unpickling can run arbitrary code](https://docs.python.org/3/library/pickle.html). safetensors has nothing to run: a length, a header, numbers.

Here is a complete file, built byte by byte by the tests (`handmade_file`), holding a 2×2 float32 `a` and a 3-long int64 `b`:

```
offset    bytes                                              meaning
00000000  a2 00 00 00 00 00 00 00                            N = 0xa2 = 162   (uint64, little-endian)
00000008  7b 22 5f 5f 6d 65 74 61 64 61 74 61 5f 5f ...      {"__metadata__": {"format": "pt"},
          ...                                                 "a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
000000a0  ... 5b 31 36 2c 20 34 30 5d 7d 7d                   "b": {"dtype": "I64", "shape": [3], "data_offsets": [16, 40]}}
          ---------------- data section starts at 8 + 162 = 170 (0xaa) ----------------
000000aa  00 00 80 3f  00 00 00 40  00 00 40 40  00 00 80 40  a: 1.0  2.0  3.0  4.0      data bytes [0, 16)
000000ba  07 00 00 00 00 00 00 00  f8 ff ff ff ff ff ff ff    b: 7, -8, ...             data bytes [16, 40)
000000ca  09 00 00 00 00 00 00 00                               ..., 9
000000d2  end of file (210 bytes)
```

The real GPT-2 file starts the same way:

```
00000000  cb 37 00 00 00 00 00 00                            N = 0x37cb = 14,283
00000008  {"__metadata__":{"format":"pt"},"h.3.ln_2.bias":{"dtype":"F32","shape":[768],
          "data_offsets":[202420224,202423296]},"h.10.ln_1.weight":{ ...
000037d3  data section starts at 8 + 14,283 = 14,291
```

Three things to see. The length is little-endian, so `a2 00 ...` is 162, not a huge number. The header is in no particular order (`h.3.ln_2.bias` comes first). And **`data_offsets` count from the start of the data section**, not from the start of the file.

#### The obvious attempt

Slice the file at `data_offsets` directly:

```python
# not-solution
raw = np.memmap(path, dtype=np.uint8, mode="r")
raw[0:16].view(np.float32).reshape(2, 2)     # tensor "a", offsets from the file start
```

```
a  file-start: [[2.27e-43, 0.0], [1.61e+19, 2.82e+20]]     data-start: [[1.0, 2.0], [3.0, 4.0]]
b  file-start: [4189015466669531492, 7020393216920943392, ...]   data-start: [7, -8, 9]
```

We read the length field and the start of the JSON text as numbers. Nothing crashes: any 16 bytes are some four floats. A second trap: the header includes `"__metadata__"`, which is not a tensor. A loop over the header that keeps it fails with `KeyError: 'data_offsets'`.

#### The fix

```python
def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def bf16_to_f32(raw_u16):
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def load(path, names=None):
    header, data_start = read_header(path)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, entry in header.items():
        if names is not None and name not in names:
            continue
        begin, end = entry["data_offsets"]
        chunk = raw[data_start + begin : data_start + end]
        dtype = entry["dtype"]
        if dtype == "BF16":
            arr = bf16_to_f32(chunk.view(np.uint16))
        elif dtype in DTYPES:
            arr = np.array(chunk.view(DTYPES[dtype]))
        else:
            raise ValueError(f"unsupported dtype {dtype!r} for {name}")
        out[name] = arr.reshape(entry["shape"])
    return out
```

1. **`struct.unpack("<Q", ...)`**: `<` is little-endian, `Q` is uint64. It returns a tuple, hence `(n,)`. On the real file, `n` = 14,283 and `data_start` = 14,291.
2. **`header.pop("__metadata__", None)`** drops the one entry that isn't a tensor (`{"format": "pt"}` in both files). `test_handmade` checks the header is exactly `{"a", "b"}`.
3. **`data_start + begin`** is the fix for the obvious attempt. `wte.weight` has offsets `[287209472, 441598976]`: 154,389,504 bytes = 50,257 × 768 × 4.
4. **`chunk.view(DTYPES[dtype])`** reads the bytes in place as float32 or int64, with no conversion. `.reshape(entry["shape"])` restores the shape; a shape of `[]` gives a 0-d scalar. `np.array(...)` copies the bytes into a plain, writeable array, so it doesn't depend on the memmap staying open. (`.copy()` would also copy, but keeps the `np.memmap` type.)
5. **The `ValueError`** for an unknown dtype (`F8_E4M3` in the test). Guessing a dtype would load garbage of the wrong length.

**bfloat16** is the top half of a float32: same sign and exponent, 7 mantissa bits instead of 23. NumPy has no bf16 dtype, so we widen it by hand:

```
float32 1.0   0011 1111 1000 0000 | 0000 0000 0000 0000    0x3F800000
bf16    1.0   0011 1111 1000 0000                          0x3F80     (the top 16 bits)
widen:        0x3F80 as uint32, << 16 → 0x3F800000, .view(float32) → 1.0
```

Using `.astype(np.float32)` instead of `.view` converts the *integer* 0x3F800000 to a float: `1.0653532e+09` instead of 1.0. And shifting without widening first (`u16 << 16`) pushes every bit out of the 16-bit type: `[0, 0]`.

<details><summary>Going deeper</summary>

- **Precision.** bf16 keeps about 3 significant digits: 3.14159265 → 3.140625, 0.1 → 0.099609375. The range matches float32, so large and tiny values survive (1e-30 → 9.98e-31), unlike float16.
- **Byte order.** `.view(np.float32)` uses the machine's byte order, which is little-endian on every Mac and PC. A big-endian machine would need `np.dtype("<f4")`.
</details>

> **Remember:** read 8 bytes for N, parse N bytes of JSON, drop `__metadata__`. Each tensor is the bytes `[data_start + begin, data_start + end)`, viewed as its dtype and reshaped. bf16 is widened by shifting 16 bits left and viewing as float32.

#### Trace it

| question | handmade file | real GPT-2 |
|---|---|---|
| first 8 bytes | `a2 00 00 00 00 00 00 00` | `cb 37 00 00 00 00 00 00` |
| N | 162 | ? |
| `data_start` | ? | ? |
| file bytes of tensor `b` / `wpe.weight` (`data_offsets [267533312, 270679040]`) | ? | ? |
| bf16 `0x4049` / `0xC000` as float32 | ? | |

<details><summary>Answers</summary>

N for GPT-2: 0x37cb = 14,283. `data_start`: 170 and 14,291. `b`: file bytes [186, 210). `wpe.weight`: [267,547,603, 270,693,331), which is 3,145,728 bytes = 1024 × 768 × 4. bf16: `0x4049` → 3.140625, `0xC000` → -2.0.
</details>

#### Questions

1. Why does the format put the header's length first, instead of ending the header with a special byte?
   <details><summary>Answer</summary>So a reader knows exactly how many bytes to read, and where the data starts, after reading just 8 bytes. A marker byte would have to be searched for, and must never appear inside the JSON. Hugging Face's metadata example reads only the first 8 bytes with an HTTP range request, then fetches exactly the header.</details>
2. Why is `.view` right for F32 data but `.astype` right for widening bf16 to uint32?
   <details><summary>Answer</summary>The F32 bytes already *are* float32s, so we only reinterpret them. For bf16, we need a new, wider integer with the same value (`0x3F80` as a 32-bit number), so we convert; then we shift and reinterpret with `.view(np.float32)`.</details>
3. A tensor has dtype F16 and `data_offsets [100, 106]`. What shape can it have?
   <details><summary>Answer</summary>6 bytes / 2 bytes per float16 = 3 numbers: shape `[3]`, `[1, 3]`, `[3, 1]`, etc. The shape in the header must multiply out to 3.</details>

#### Further reading

- [safetensors README, "Format"](https://github.com/huggingface/safetensors): the official 5-line spec (8 bytes of N, N bytes of JSON, the data). ~3 min.
- [safetensors docs: Metadata parsing](https://huggingface.co/docs/safetensors/metadata_parsing): reads GPT-2's header over HTTP with `struct.unpack('<Q', ...)`. ~5 min.
- [bfloat16 (Wikipedia)](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format): the bit layout next to float32, and why truncating is a valid conversion. ~8 min.

---

## Step 2: GPT-2's byte table on the Part 3 tokenizer
### `bytes_to_unicode` / `build_ranks` / `_encode_chunk` / `decode`

> **The big idea:** GPT-2's tokenizer is Part 3's regex-split byte-level BPE; the new parts are a table that gives every byte a printable character, and a lookup from token pairs to merge ranks.

**Before you start:** UTF-8, token/id and BPE merge/rank (see the [glossary](#glossary)). Part 3's `_encode_chunk` and `merge_pair`.

#### The problem

GPT-2's tokenizer ships as two text files. `vocab.json` maps 50,257 token strings to ids. `merges.txt` lists 50,000 merges, one per line, as two token strings separated by a space:

```
#version: 0.2
Ġ t          rank 0: "Ġ" + "t" → "Ġt"
Ġ a          rank 1
h e          rank 2
```

But tokens are **bytes**: a token can be a space, a newline, or half of `é`. Written as-is, the merge " " + "t" becomes the line `"  t"`, and `"  t".split(" ")` gives `['', '', 't']`. A newline token would split a line in two.

So GPT-2 gives each of the 256 bytes a **printable stand-in character**. 188 bytes that already print (`!`..`~`, `¡`..`¬`, `®`..`ÿ`) stand for themselves. The other 68 move, in order, to `chr(256)`, `chr(257)`, ...:

```
byte   0  →  'Ā' U+0100       byte 32 (space) → 'Ġ' U+0120       byte 127 → 'ġ' U+0121
byte  10  →  'Ċ' U+010A       byte 65 ('A')   → 'A'              byte 173 → 'Ń' U+0143  (the last)
"é" = bytes c3 a9 → 'Ã' '©'      " world" → 'Ġworld' (id 995)
```

That's why GPT-2's vocab is full of `Ġ`: it's a leading space.

#### The obvious attempt

Use the identity table, `{b: chr(b) for b in range(256)}`. Encoding needs `vocab[table[b]]` for each byte, and the real vocab has no `" "` key: `encode("Hello world")` fails with `KeyError: ' '`. The tests fail 9 of 11, mostly with `KeyError: 'Ġ'`, and `test_every_char_is_printable` fails because `'\n'` is not printable.

The second trap is Part 3's assumption that **byte `b` is token id `b`**. In GPT-2, `'!'` is id 0, `'A'` is id 32, the space `'Ġ'` is id 220 and byte 0 is id 188. No byte has its own value as its id. Starting from the raw bytes of "Hello", `[72, 101, 108, 108, 111]`, gives ids GPT-2 decodes as `'i����'`.

#### The fix: the table

```python
def bytes_to_unicode():
    keep = (
        set(range(ord("!"), ord("~") + 1))
        | set(range(ord("¡"), ord("¬") + 1))
        | set(range(ord("®"), ord("ÿ") + 1))
    )
    table = {}
    n = 0
    for b in range(256):
        if b in keep:
            table[b] = chr(b)
        else:
            table[b] = chr(256 + n)
            n += 1
    return table
```

1. **The three ranges** are the printable, non-space characters among the first 256 code points. Byte 160 (no-break space) is a space and byte 173 (soft hyphen) is invisible, so both move.
2. **`chr(256 + n)` in increasing byte order** is the contract with OpenAI's files. Byte 0 → `chr(256)`, byte 32 → `chr(288)` = `'Ġ'`. Any other order produces different strings, and the vocab lookups fail.

#### The fix: ranks, encoding and decoding

```python
# inside class GPT2Tokenizer
@staticmethod
def build_ranks(vocab, merges):
    ranks = {}
    for rank, (left, right) in enumerate(merges):
        ranks[(vocab[left], vocab[right])] = (rank, vocab[left + right])
    return ranks

def _encode_chunk(self, chunk):
    ids = [self.vocab[self.byte_encoder[b]] for b in chunk.encode("utf-8")]
    while len(ids) >= 2:
        pairs = [p for p in zip(ids, ids[1:]) if p in self.ranks]
        if not pairs:
            break
        best = min(pairs, key=lambda p: self.ranks[p][0])
        ids = merge_pair(ids, best, self.ranks[best][1])
    return ids

def decode(self, ids, errors="replace"):
    text = "".join(self.inverse[i] for i in ids)
    raw = bytes(self.byte_decoder[c] for c in text)
    return raw.decode("utf-8", errors=errors)
```

3. **`build_ranks`** turns string pairs into id pairs once, so encoding never touches strings: `(id of "Ġ", id of "t") → (0, id of "Ġt")`. The rank is the line number in `merges.txt`.
4. **`_encode_chunk`** starts from *table characters' ids*, not raw bytes (the second trap), then repeats Part 3's loop: merge the adjacent pair with the **lowest rank**, everywhere it occurs, until no pair has a merge. On `" hello"`:

```
start         Ġ  h  e  l  l  o       ids [220, 71, 68, 75, 75, 78]
rank 2        Ġ  he    l  l  o       (h+e)
rank 41       Ġ  he    ll    o       (l+l)
rank 83       Ġhe      ll    o
rank 5712     Ġhell          o
rank 23492    Ġhello                 [23748]
```

5. **`decode`** runs the table backwards: ids → token strings → stand-in characters → bytes → UTF-8. One token can end mid-character: 😀 is two tokens, `[47249, 222]`, and decoding just the first gives 3 of its 4 bytes. With `errors="strict"` that raises `UnicodeDecodeError: ... unexpected end of data`; with `"replace"` it prints `�`, which is what streaming needs.

**Rank is not id.** In Part 3, merge `r` created id `256 + r`, so "lowest rank" and "lowest id" were the same. Here ids come from `vocab.json` and ranks from line order. The test's tiny vocab numbers its merges backwards, and comparing merged ids instead of ranks turns `"abc"` into `a + bc` instead of `ab + c` (`[97, 298] != [300, 99]`). In GPT-2's own files, merge `r` does happen to have id `256 + r` for all 50,000 merges, so on 2 million characters of WikiText both choices give the same 439,300 tokens. Look up ranks anyway: the format doesn't promise this.

<details><summary>Going deeper</summary>

- **Merges that start with `#`.** Eight merges in `merges.txt` begin with `#` (`# #`, `## ##`, ...). A loader that skipped every line starting with `#` would drop them and shift every later rank. The scaffold's `from_files` skips only the `#version` line.
</details>

> **Remember:** every byte gets a printable stand-in (`' '` → `'Ġ'`), and encoding starts from the stand-ins' ids, not the raw bytes. Merge by rank from `merges.txt`, never by id. Decode backwards with `errors="replace"`.

#### Trace it

Encode the chunk `" the"` by hand. The merges that exist among these pieces, with their ranks: `Ġ+t` 0, `h+e` 2, `Ġt+he` 6, `Ġt+h` 38, `t+h` 144. Fill in each round.

| round | tokens | lowest-rank pair |
|---|---|---|
| start | `Ġ t h e` | ? |
| 1 | ? | ? |
| 2 | ? | ? |
| end | ? | |

<details><summary>Answers</summary>

Start pairs: `Ġ+t` 0, `t+h` 144, `h+e` 2. Round 1 merges `Ġ+t` → `Ġt h e`. Now the pairs are `Ġt+h` 38 and `h+e` 2, so round 2 merges `h+e` → `Ġt he`. Round 3 merges `Ġt+he` (6) → `Ġthe`, id 262, the id `test_known_ids` expects for `" the"`.
</details>

#### Questions

1. What does the table map byte 9 (tab) and byte 13 (carriage return) to, and why are they moved?
   <details><summary>Answer</summary>`'ĉ'` (U+0109) and `'č'` (U+010D). They're control characters: whitespace in a text file, which would break `merges.txt`'s line and space structure.</details>
2. `"é"` encodes to one token (2634), but `"😀"` to two. What does that tell you about the merges?
   <details><summary>Answer</summary>GPT-2 learned a merge for `é`'s two bytes (`Ã` + `©`) because it's common. 😀's four bytes only merge into a 3-byte piece plus a single byte. Rare characters stay split into byte-level tokens.</details>
3. Why does `decode` default to `errors="replace"`, when `encode` → `decode` of whole strings never needs it?
   <details><summary>Answer</summary>Whole strings always decode to complete UTF-8. But a generator prints tokens one at a time, and one token can be part of a character (😀's first token is 3 of 4 bytes). Strict decoding would crash mid-stream.</details>

#### Further reading

- [OpenAI's `encoder.py`](https://github.com/openai/gpt-2/blob/master/src/encoder.py): the original `bytes_to_unicode`, with the comment about avoiding "whitespace/control characters the bpe code barfs on". ~5 min.
- [Karpathy's minbpe](https://github.com/karpathy/minbpe): byte-level BPE in a few hundred lines; its README notes the GPT-4 wrapper must handle "1-byte token permutations", the same trap as GPT-2's byte ids. ~15 min.

---

## Step 3: three small ops
### `layer_norm` / `gelu` / `softmax`

> **The big idea:** each op works on the last axis of each row, and each one must match GPT-2's exact formula and keep float32.

**Before you start:** axis, keepdims and broadcasting (see the [glossary](#glossary)).

#### The problem

These three functions run inside every block: two layer norms, one GELU and one softmax per block, 12 blocks. They're short, and each has one way to go wrong that NumPy won't flag.

- **Layer norm** rescales each token's 768 numbers to mean 0, variance 1, then applies a learned scale `w` and shift `b`. Before GPT-2's final layer norm, the rows have standard deviation 13 to 18 and values up to 356.
- **GELU** is a smooth ReLU. GPT-2 was trained with its tanh *approximation*.
- **Softmax** turns scores into probabilities along one axis.

#### The obvious attempt

**Layer norm without `keepdims`.** `x.mean(axis=-1)` on a (4, 12) array has shape (4,). Broadcasting matches shapes from the right, so `x - mean` lines (4,) up with the 12 *columns*:

```
ValueError: operands could not be broadcast together with shapes (4,12) (4,)
```

8 of the 25 model tests fail with this.

**Softmax as written in textbooks**, `np.exp(x) / np.exp(x).sum()`. On `[1000, 1000, -inf]`, `exp(1000)` overflows to `inf`, and `inf / inf` is `nan`: `[nan, nan, 0]` instead of `[0.5, 0.5, 0]`.

**GELU with `np.pi`.** `np.sqrt(2 / np.pi)` is a NumPy **float64 scalar**. Under NumPy 2's promotion rules, float32 array × float64 scalar gives float64. Every later matmul then converts the float32 weights to float64 first. The output is the same; it is slower. The README measured 2.4 tokens/sec with this bug and 12.3 after the fix. `test_stays_float32` catches it: `dtype('float64') != float32`.

#### The fix

```python
def layer_norm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def gelu(x):
    c = math.sqrt(2 / math.pi)
    return 0.5 * x * (1 + np.tanh(c * (x + 0.044715 * x**3)))


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)
```

1. **`keepdims=True`** gives `mean` and `var` shape (T, 1), which broadcasts across the row. On the test's `[[1, 3]]` with eps 0: mean 2, variance 1, normalized `[-1, 1]`, then `* [2, 2] + [10, 0]` = `[[8, 2]]`.
2. **Variance divides by C, and `eps` goes inside the square root.** That's how GPT-2 (and PyTorch's `LayerNorm`) define it. `np.sqrt` on an *array* keeps float32; only NumPy *scalars* cause promotion.
3. **`math.sqrt(2 / math.pi)`** is a plain Python float. Python floats are "weak" in NumPy 2: float32 array × Python float stays float32.
4. **The tanh approximation**, not the exact `0.5 * x * (1 + erf(x / √2))`. The two differ by up to 0.00047 (at x = -2.7); at x = 1 they give 0.841192 vs 0.841345. `test_gelu_values` checks to 1e-6, so the exact version fails it.
5. **Subtract the row max before `exp`.** Softmax doesn't change when you subtract the same number from every score, and now the largest score is `exp(0) = 1`, so nothing overflows. `exp(-inf) = 0` keeps masked positions at exactly 0.

<details><summary>Going deeper</summary>

- **How much does the exact GELU matter on real GPT-2?** Very little: NLL on the test paragraph goes from 2.081996 to 2.081972, the largest logit changes by 0.16, and the greedy text is identical. Swapping in ReLU, a genuinely different function, gives 6.490 and ", the, the, the, and".
</details>

> **Remember:** reduce over `axis=-1` with `keepdims=True` so the result broadcasts back over the row. Use GPT-2's tanh GELU. Subtract the max in softmax. Build constants with `math`, never `np`, so everything stays float32.

#### Trace it

| call | result |
|---|---|
| `layer_norm([[1., 3.]], w=[1, 1], b=[0, 0], eps=0)` | ? |
| `gelu(0.0)`, `gelu(-3.0)` | ? |
| `softmax([[2., 2., 2., 2.]])` | ? |
| `(np.ones(2, np.float32) / np.sqrt(64)).dtype` | ? |
| `(np.ones(2, np.float32) / math.sqrt(64)).dtype` | ? |

<details><summary>Answers</summary>

`[[-1, 1]]`. `0.0` and `-0.0036374` (GELU lets a little negative through). `[[0.25, 0.25, 0.25, 0.25]]`. `float64` (NumPy scalar). `float32` (Python float).
</details>

#### Questions

1. Why does `test_softmax` use 1000 and not, say, 5?
   <details><summary>Answer</summary>`exp(5)` is fine in float64, so a softmax without the max subtraction would pass. `exp(1000)` overflows to `inf`, which is the case the subtraction exists for.</details>
2. `layer_norm` is called with `x` of shape (T, C) and `w` of shape (C,). How does `* w` line up?
   <details><summary>Answer</summary>Broadcasting matches from the right: (C,) lines up with the last axis of (T, C), so every row is scaled by the same `w`. That's what we want: one scale per feature, shared by all tokens.</details>

#### Further reading

- [NumPy: Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html): the "General broadcasting rules" section, with a failing example. ~8 min.
- [NEP 50: promotion rules for Python scalars](https://numpy.org/neps/nep-0050-scalar-promotion.html): the table row `array([1.], float32) + float64(1.)` → float64 in NumPy 2. ~10 min.
- [GPT in 60 Lines of NumPy (Jay Mody)](https://jaykmody.com/blog/gpt-from-scratch/): the same GELU, softmax and layer norm, each with a small example. Read it after writing yours. ~30 min.

---

## Step 4: all heads with one reshape
### `attention`

> **The big idea:** one `(C, 3C)` matmul makes q, k and v for every head at once; a reshape plus a transpose then gives each of the 12 heads its own 64 columns.

**Before you start:** reshape vs transpose and Conv1D layout (see the [glossary](#glossary)). Sprint 3's attention head.

#### The problem

Sprint 3 had one module per head, each with its own small weight matrices. GPT-2 stores all of them fused:

```
c_attn.weight (768, 2304)  =  [ Wq (768, 768) | Wk (768, 768) | Wv (768, 768) ]
                               head 0..11      head 0..11      head 0..11
                               64 cols each

x (T, 768) @ c_attn.weight (768, 2304) + bias (2304,)  →  qkv (T, 2304)
```

Notice the order of the shape: **(in, out)**. OpenAI wrote GPT-2 with a layer they called Conv1D, which stores weights as `(in, out)` and computes `x @ W`. Sprint 3's `Linear` stored `(out, in)` and computed `x @ W.T`, like PyTorch's `nn.Linear`.

#### The obvious attempt

**Sprint 3's habit, `x @ W.T`.** On `c_attn` it crashes, which is the good case:

```
matmul: Input operand 1 has a mismatch in its core dimension 0 ... (size 2304 is different from 768)
```

But `c_proj.weight` is (768, 768). Square. `x @ W.T` runs, has the right shape, and is wrong. On real GPT-2, transposing only the 12 `attn.c_proj` matrices takes the test paragraph's NLL from 2.082 to **7.314**, and the greedy text becomes `' the the the the the the the the'`. No error anywhere.

**Splitting heads with one reshape.** q is (T, C), and we want (H, T, D). `q.reshape(H, T, D)` has the right shape. On T = 3, C = 4, H = 2, D = 2:

```
q (T=3, C=4)          right: reshape(T,H,D).transpose(1,0,2)     wrong: reshape(H,T,D)
token 0 [ 0  1 | 2  3]   head 0: [0 1] [4 5] [ 8  9]                head 0: [0 1] [2 3] [4  5]
token 1 [ 4  5 | 6  7]   head 1: [2 3] [6 7] [10 11]                head 1: [6 7] [8 9] [10 11]
token 2 [ 8  9 |10 11]          one row per token, own columns            rows mixed across tokens
        head0  head1
```

`reshape` re-reads the numbers in row order, so "head 0" gets token 0's head-0 *and* head-1 columns, then half of token 1. Two tests fail (`test_heads_are_independent_slices`, `test_first_position_sees_only_itself`), and on real GPT-2 the NLL is **7.487**.

#### The fix

```python
def attention(x, w_qkv, b_qkv, w_out, b_out, n_head):
    T = x.shape[0]
    qkv = x @ w_qkv + b_qkv                       # (T, 3C)
    C = qkv.shape[-1] // 3
    D = C // n_head
    q, k, v = qkv[:, :C], qkv[:, C : 2 * C], qkv[:, 2 * C :]

    def split_heads(a):                            # (T, C) -> (T, H, D) -> (H, T, D)
        return a.reshape(T, n_head, D).transpose(1, 0, 2)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(D)          # (H, T, T)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(future, -np.inf, scores)
    out = softmax(scores, axis=-1) @ v                        # (H, T, D)
    out = out.transpose(1, 0, 2).reshape(T, C)                # (T, H, D) -> (T, C)
    return out @ w_out + b_out
```

With real GPT-2 shapes for "Albert Einstein was a" (T = 4):

```
x            (4, 768)
qkv          (4, 2304)     x @ c_attn.weight: Conv1D, no transpose
q, k, v      (4, 768) each → reshape (4, 12, 64) → transpose (12, 4, 64)
scores       (12, 4, 4)    one T×T table per head
out          (12, 4, 64)   → transpose (4, 12, 64) → reshape (4, 768)
return       (4, 768)      @ c_proj.weight (768, 768)
```

1. **`x @ w_qkv`, no `.T`.** Conv1D layout. Take `C` from `qkv`'s width, not from `x`, so a test can pass a narrower `w_qkv` that holds one head.
2. **`reshape(T, H, D)` then `transpose(1, 0, 2)`.** The reshape splits each token's row into 12 runs of 64 columns, which is how the heads are laid out. The transpose moves the head axis first so `@` runs all heads as a batch. Merging back is the same two moves in reverse.
3. **`/ math.sqrt(D)`, with D = 64, not C.** Each head's dot product is over 64 numbers. Dividing by `sqrt(768)` instead makes softmax too flat: NLL 4.282 and `' a a a a a a a a'`. And `math`, not `np`: `np.sqrt(D)` turns the whole model float64 (Step 3).
4. **`np.triu(..., k=1)`** is True above the diagonal, where column > row: the future.

```
T = 4, True = masked       token 0 sees only itself; token 3 sees all four
 0 1 1 1
 0 0 1 1
 0 0 0 1
 0 0 0 0
```

Without the mask, four tests fail, and real GPT-2 scores 4.429 with `' man was a man was a man was'`. It was trained never to see the future, so seeing it confuses it.

<details><summary>Going deeper</summary>

- **One matmul instead of 12** is also why GPT-2 fuses q, k and v: one (768, 2304) multiply is faster than 36 small ones.
- **`-np.inf` vs a large negative number.** Both give exactly 0 after softmax here. `-inf` is safe because every row has at least one unmasked score (the diagonal), so the row max is finite.
</details>

> **Remember:** GPT-2's weights are `(in, out)`: `x @ W`, no transpose. Split heads with `reshape(T, H, D).transpose(1, 0, 2)`, never `reshape(H, T, D)`. Scale by `sqrt(D)`, and mask the future with `-inf` before softmax.

#### Trace it

GPT-2 small, T = 10. Fill in the shapes.

| array | shape |
|---|---|
| `qkv` | ? |
| `q` after `split_heads` | ? |
| `scores` | ? |
| `future.sum()` (number of masked entries) | ? |
| `out` before `w_out` | ? |

<details><summary>Answers</summary>

(10, 2304). (12, 10, 64). (12, 10, 10). 45 = 10 × 9 / 2. (10, 768).
</details>

#### Questions

1. Which of GPT-2's four block matrices can be accidentally transposed without a shape error?
   <details><summary>Answer</summary>Only `attn.c_proj.weight` (768, 768). `c_attn` (768, 2304), `mlp.c_fc` (768, 3072) and `mlp.c_proj` (3072, 768) all fail the matmul when transposed. That's why a square matrix needs a check that looks at values (the loss), not shapes.</details>
2. `test_first_position_sees_only_itself` expects output row 0 to equal `v[0] @ w_out + b_out`. Why is that true?
   <details><summary>Answer</summary>Token 0 can only attend to itself, so its softmax row is `[1, 0, 0, ...]`, and its output is its own v.</details>
3. Why does a wrong split (`reshape(H, T, D)`) still pass `test_shape` and `test_causal`?
   <details><summary>Answer</summary>`test_shape` only checks the shape. For `test_causal`: `reshape(H, T, D)` cuts the flat sequence of numbers into pieces *in order*, so each fake "row" holds numbers from the same or an earlier token than the rows after it. The mask then still only lets a piece see earlier tokens, so changing the last tokens can't change earlier outputs. The heads are scrambled, but causality survives. Only tests that check which numbers each head uses catch it.</details>

#### Further reading

- [Hugging Face `Conv1D`](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/pytorch_utils.py): search `class Conv1D`: "works like a linear layer but the weights are transposed", weight shape `(nx, nf)` = (in, out). ~3 min.
- [The Illustrated GPT-2 (Jay Alammar)](https://jalammar.github.io/illustrated-gpt2/): pictures of q/k/v, splitting into heads and masked self-attention. ~30 min.

---

## Step 5: the block
### `mlp` / `block`

> **The big idea:** a block reads the residual stream through a layer norm and *adds* its result back, twice: once for attention, once for the MLP.

**Before you start:** Steps 3 and 4, and the residual stream (see the [glossary](#glossary)).

#### The problem

GPT-2 is 12 copies of the same block, each with its own weights, named `h.0.` to `h.11.`. Sprint 3's block had the same shape. Two details have to match GPT-2: the layer norm goes **before** each sub-layer (pre-norm), and each sub-layer's output is added to `x` (the residual).

```
x ─┬──────────────────────────────────── + ─┬──────────────────────────── + ──> x
   └─ ln_1 ─ attention (c_attn, c_proj) ─┘  └─ ln_2 ─ c_fc ─ gelu ─ c_proj ┘
                                                (T,768)→(T,3072)→(T,768)
```

#### The obvious attempt

**Post-norm**, as in the original 2017 Transformer: `x = layer_norm(x + attention(x))`. With all weights zero, both sub-layers output 0, so a pre-norm block returns `x` unchanged. A post-norm block returns `layer_norm(x)`, and `test_zero_weights_is_identity` fails.

**Replacing instead of adding** (`x = attention(...)`) fails the same test plus `test_tied_head`. Without the residual, each block throws away what the earlier blocks wrote.

#### The fix

```python
def mlp(x, w_fc, b_fc, w_proj, b_proj):
    return gelu(x @ w_fc + b_fc) @ w_proj + b_proj


def block(x, p, i, n_head, eps=1e-5):
    h = f"h.{i}."
    a = layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], eps)
    x = x + attention(
        a,
        p[h + "attn.c_attn.weight"], p[h + "attn.c_attn.bias"],
        p[h + "attn.c_proj.weight"], p[h + "attn.c_proj.bias"],
        n_head,
    )
    m = layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], eps)
    x = x + mlp(
        m,
        p[h + "mlp.c_fc.weight"], p[h + "mlp.c_fc.bias"],
        p[h + "mlp.c_proj.weight"], p[h + "mlp.c_proj.bias"],
    )
    return x
```

1. **`mlp`**: (T, 768) @ (768, 3072) → GELU → @ (3072, 768). Conv1D layout again, so no `.T`.
2. **`x = x + ...`** twice. The block only ever adds. Each block's attention and MLP see a normalized copy (`a`, `m`), but the stream itself is never normalized. That's why it grows to values of 356 by the end (Step 3).
3. **`h = f"h.{i}."`** selects block `i`'s weights. Hard-coding `h.0.` passes the zero-weight test but fails `test_block_uses_its_own_layer`.

> **Remember:** pre-norm: `x = x + attention(ln_1(x))`, then `x = x + mlp(ln_2(x))`. Normalize the *input* to each sub-layer, never the stream.

#### Trace it

Block 0 of GPT-2 small. How many numbers in each weight?

| weight | shape | numbers |
|---|---|---|
| `attn.c_attn.weight` | (768, 2304) | 1,769,472 |
| `attn.c_proj.weight` | ? | ? |
| `mlp.c_fc.weight` | ? | ? |
| `mlp.c_proj.weight` | ? | ? |
| all 12 tensors of block 0 | | ? |

<details><summary>Answers</summary>

(768, 768) 589,824. (768, 3072) 2,359,296. (3072, 768) 2,359,296. The whole block, with 4 biases (2,304 + 768 + 3,072 + 768) and 4 layer-norm vectors (4 × 768): **7,087,872**. Twelve blocks: 85,054,464.
</details>

#### Questions

1. With all weights zero, what does `block` return, and why is that a good test?
   <details><summary>Answer</summary>`x` itself. Both sub-layers output exactly 0 (zero weights, zero biases), so only the residual path is left. A block that normalizes the stream or forgets an add fails it.</details>
2. Two-thirds of a block's weights are in the MLP. Check that.
   <details><summary>Answer</summary>MLP: 2,359,296 × 2 = 4,718,592. Attention: 1,769,472 + 589,824 = 2,359,296. 4.72M / 7.09M = 67%.</details>

#### Further reading

- [GPT in 60 Lines of NumPy (Jay Mody)](https://jaykmody.com/blog/gpt-from-scratch/): the "Decoder Block" section, the same pre-norm block in four lines. ~10 min.
- [Layer Normalization (arXiv 1607.06450)](https://arxiv.org/abs/1607.06450): the abstract, for what layer norm was designed to do. ~3 min.

---

## Step 6: mapping the checkpoint, strictly
### `map_hf_names`

> **The big idea:** turn the file's tensors into exactly the names and shapes the model expects, and refuse anything else loudly.

**Before you start:** Step 1's `load`. The scaffold's `expected_shapes(cfg)` lists all 148 parameters by name and shape.

#### The problem

Print the real checkpoint's names first:

```
160 tensors, all F32, no prefix
h.0.attn.bias  [1, 1, 1024, 1024]       <- not a weight
h.0.attn.c_attn.bias  [2304]
h.0.attn.c_attn.weight  [768, 2304]
...
wte.weight [50257, 768]   wpe.weight [1024, 768]   ln_f.weight [768]   ln_f.bias [768]
```

160 = 148 weights + 12 `h.{i}.attn.bias`. Those are not biases: each is the causal mask stored as a 1024×1024 grid of 0s and 1s, 50,331,648 bytes across the file (9% of it). Other exports of GPT-2 add a `transformer.` prefix, an `attn.masked_bias` fill value, or an `lm_head.weight` that is a copy of `wte.weight`.

#### The obvious attempt

**Pass the dict through.** On this exact file, it works: `forward` only reads the names it needs, so the NLL is the right 2.082. That's the trap. It fails 5 of the 6 `TestLoading` tests: the masks and `transformer.` prefixes stay in the dict, and a missing, transposed or unknown tensor goes unnoticed.

**Keep the names we know, drop the rest.** Better: the prefix and the extras are handled. But it still fails `test_missing_raises`, `test_wrong_shape_raises` and `test_unknown_name_raises`. A missing tensor becomes a `KeyError` deep inside `block`, or never surfaces. An unknown tensor (`h.0.attn.rotary` in the test) means the checkpoint is a different architecture, and we'd run it as GPT-2 anyway.

#### The fix

```python
def map_hf_names(tensors, cfg):
    params = {}
    for name, arr in tensors.items():
        if name.startswith("transformer."):
            name = name[len("transformer."):]
        if name.endswith((".attn.bias", ".attn.masked_bias")):
            continue
        if name == "lm_head.weight":
            continue
        params[name] = arr

    expected = expected_shapes(cfg)
    for name, shape in expected.items():
        if name not in params:
            raise KeyError(f"checkpoint is missing {name}")
        if tuple(params[name].shape) != tuple(shape):
            raise ValueError(f"{name}: checkpoint has shape {params[name].shape}, expected {shape}")
    unknown = sorted(set(params) - set(expected))
    if unknown:
        raise ValueError(f"unknown tensors in checkpoint: {unknown}")
    return {name: np.asarray(arr, dtype=np.float32) for name, arr in params.items()}
```

1. **Strip `transformer.`**, so both export styles give `h.0.ln_1.weight`.
2. **Drop the stored masks and `lm_head.weight`.** `attention` builds its own mask, and `forward` reuses `wte` as the output layer (Step 7). `endswith` takes a tuple and matches either suffix. `.attn.bias` doesn't match `.attn.c_attn.bias`, because the character before `attn` must be a dot.
3. **Every expected name, right shape.** On the real file with `h.11.ln_2.bias` deleted: `KeyError: 'checkpoint is missing h.11.ln_2.bias'`. With `c_attn` and `c_fc` stored transposed (as an `nn.Linear`-style export would): `ValueError: h.0.attn.c_attn.weight: checkpoint has shape (2304, 768), expected (768, 2304)`.
4. **Nothing unknown.** `ValueError: unknown tensors in checkpoint: ['h.0.attn.rotary']`.
5. **`np.asarray(..., dtype=np.float32)`** so a float16 or bf16-widened checkpoint feeds the model float32, and `test_stays_float32` holds.

The shape check has a blind spot: a transposed `attn.c_proj.weight` is still (768, 768), so it passes and the model scores 7.314 (Step 4). Only the real-model tests in Step 8 catch that.

> **Remember:** clean the names, drop what isn't a weight, then demand exactly `expected_shapes(cfg)`: missing is a `KeyError`, wrong shape or unknown is a `ValueError`. A loader that guesses turns a format mismatch into silent garbage.

#### Trace it

What does `map_hf_names` do with each name?

| raw name | result |
|---|---|
| `transformer.wpe.weight` (1024, 768) | kept as `wpe.weight` |
| `h.4.attn.bias` (1, 1, 1024, 1024) | ? |
| `h.4.attn.c_attn.bias` (2304,) | ? |
| `lm_head.weight` (50257, 768) | ? |
| `h.4.mlp.c_fc.weight` (3072, 768) | ? |
| `h.4.attn.rotary` (3,) | ? |

<details><summary>Answers</summary>

Dropped (stored mask). Kept (a real bias). Dropped (tied to `wte`). `ValueError`: expected (768, 3072). `ValueError`: unknown tensor.
</details>

#### Questions

1. The pass-through version works on this file. Why write the checks at all?
   <details><summary>Answer</summary>Because the failures it misses don't crash. A wrong layout, a missing layer or a different architecture would still produce logits, and we'd only notice from bad text, if at all. The checks turn each of those into an error that names the tensor.</details>
2. How many bytes of `model.safetensors` does `map_hf_names` throw away?
   <details><summary>Answer</summary>12 masks × 1024 × 1024 × 4 bytes = 50,331,648 bytes. The rest, 548,090,880 − 50,331,648 = 497,759,232 bytes, is the 124,439,808 float32 parameters.</details>

#### Further reading

- [GPT in 60 Lines of NumPy (Jay Mody)](https://jaykmody.com/blog/gpt-from-scratch/): it prints OpenAI's original TensorFlow checkpoint names and shapes (`model/h0/attn/c_attn/w: (768, 2304)`), the same Conv1D layout and the same names minus the prefix. ~5 min.

---

## Step 7: the forward pass
### `GPT2.forward`

> **The big idea:** token embedding plus position embedding, 12 blocks, a final layer norm, then the token embedding used backwards to score every vocabulary token.

**Before you start:** Steps 5 and 6. Tied head (see the [glossary](#glossary)).

#### The problem

`forward` takes T token ids and returns a score for every one of the 50,257 tokens, at every position. With "Albert Einstein was a":

```
ids  [42590, 24572, 373, 257]                         (4,)
 │
 ├─ wte[ids]          (50257, 768) indexed → (4, 768)   what each token is
 ├─ wpe[:4]           (1024, 768) sliced   → (4, 768)   where each token is
 └─ x = sum                                  (4, 768)
      │
      ├─ block 0 .. block 11                 (4, 768) → (4, 768), each adds to x
      ├─ ln_f                                (4, 768)
      └─ x @ wte.T    (4, 768) @ (768, 50257) → logits (4, 50257), float32
                                                         │
     last row, softmax: ' great' 0.040, ' physicist' 0.035, ' brilliant' 0.022,
                        ' scientist' 0.021, ' man' 0.021         → argmax id 1049 ' great'
```

There's no output matrix in the file. GPT-2 **ties** its head to the token embedding: row `j` of `wte` is the vector for token `j` going in, and the logit for token `j` coming out is the dot product of `x` with that same row. That saves 38,597,376 parameters, 31% of the model.

#### The obvious attempt

Each piece can be forgotten without a crash. On real GPT-2:

| Missing piece | NLL on the test paragraph | Greedy after "Albert Einstein was a" |
|---|---|---|
| (nothing, correct) | 2.082 | ` great scientist, but he was also a` |
| `+ wpe` | 8.034 | ` Albert Albert Albert Albert Albert ...` |
| final `ln_f` | 226.130 | `, the, the, the, the` |

Without `wpe`, the model can't tell positions apart: `test_position_matters` fails ("wpe not added?"). Without `ln_f`, the stream's values (up to 356) go straight into the dot products, and the logits are huge: `test_tied_head` fails.

#### The fix

```python
# inside class GPT2
def forward(self, ids):
    ids = np.asarray(ids)
    T = len(ids)
    assert T <= self.cfg.n_ctx, f"{T} tokens is longer than the context ({self.cfg.n_ctx})"
    p = self.p
    x = p["wte.weight"][ids] + p["wpe.weight"][:T]
    for i in range(self.cfg.n_layer):
        x = block(x, p, i, self.cfg.n_head, self.cfg.eps)
    x = layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], self.cfg.eps)
    return x @ p["wte.weight"].T
```

1. **`p["wte.weight"][ids]`** is fancy indexing: an array of ids picks those rows, giving (T, 768). `np.asarray(ids)` lets a Python list work the same way.
2. **`p["wpe.weight"][:T]`** is the first T position vectors. GPT-2 learned 1,024 of them, so the `assert` refuses longer input (`test_too_long_raises` passes 17 ids to a 16-context model).
3. **The loop** runs the 12 blocks in order; each takes and returns (T, 768).
4. **`ln_f`**, then **`@ wte.T`**. Here `.T` *is* right: `wte` is stored (vocab, 768), one row per token, and we need (768, vocab). The logits come out float32, which `test_stays_float32` checks.

<details><summary>Going deeper</summary>

- **Why tie the head?** Press and Wolf (2016) showed the output layer is itself a word embedding, and that sharing one matrix for both makes models smaller and often better.
- **No autograd.** Nothing here records a graph or calls `backward`. Serving a model only needs the forward pass, so every function takes arrays and returns arrays. That's why this is far simpler than Sprint 3's engine.
</details>

> **Remember:** `x = wte[ids] + wpe[:T]`, 12 blocks, `ln_f`, `logits = x @ wte.T`. The tied head reuses the embedding, so the output layer costs nothing.

#### Trace it

| quantity | value |
|---|---|
| `forward(ids)` shape for 57 ids | ? |
| parameters in `wte` + `wpe` | ? |
| parameters in 12 blocks + `ln_f` | ? |
| total (what `test_loads_124m_parameters` checks) | ? |

<details><summary>Answers</summary>

(57, 50257). 38,597,376 + 786,432 = 39,383,808. 85,054,464 + 1,536 = 85,056,000. Total **124,439,808**.
</details>

#### Questions

1. Why do we take the logits' *last* row to pick the next token?
   <details><summary>Answer</summary>Row `t` is the prediction for the token after position `t`, using tokens 0..t. The last row is the only one that has seen the whole prompt, and it predicts the token that comes next.</details>
2. `test_tied_head` zeroes every block, so `x` reaches `ln_f` as `wte[7] + wpe[0]`. What does it then check?
   <details><summary>Answer</summary>That the logits equal `layer_norm(wte[7] + wpe[0]) @ wte.T`. It catches a missing `wpe`, a missing `ln_f`, and a head that uses some other matrix.</details>

#### Further reading

- [Using the Output Embedding to Improve Language Models (arXiv 1608.05859)](https://arxiv.org/abs/1608.05859): the abstract recommends "tying the input embedding and this output embedding". ~3 min.
- [GPT in 60 Lines of NumPy (Jay Mody)](https://jaykmody.com/blog/gpt-from-scratch/): the "Projection to Vocab" section, `x @ wte.T`. ~5 min.

---

## Step 8: the real GPT-2

> **The big idea:** with every detail right, our code *is* GPT-2; with any one detail wrong it still runs and writes nonsense, and only the real-model tests can tell.

`make download` puts `config.json`, `model.safetensors`, `vocab.json` and `merges.txt` (550 MB) in `data/gpt2/`. Then `tests/test_real_gpt2.py` runs 6 tests:

| Test | Checks | Our result |
|---|---|---|
| `test_known_ids` | ids Hugging Face documents | `"Hello world"` → `[15496, 995]`, `" the"` → `[262]` |
| `test_eot`, `test_roundtrip` | 50,257 tokens, end-of-text id 50256, text survives encode/decode | pass |
| `test_loads_124m_parameters` | parameter count | 124,439,808 |
| `test_perplexity` | NLL on a 57-token paragraph < 3.5 | **2.082** |
| `test_greedy_text` | 4 greedy tokens | "Albert Einstein was a great scientist, but" |

With 12 tokens, greedy decoding continues: "Albert Einstein was a great scientist, but he was also a great philosopher. He".

What each silent bug from this guide does to the same run (each is the only change):

| Bug | Step | NLL | Greedy after "Albert Einstein was a" |
|---|---|---|---|
| none | | 2.082 | ` great scientist, but he was also a` |
| exact erf GELU | 3 | 2.082 | ` great scientist, but he was also a` |
| `attn.c_proj` as `x @ W.T` | 4 | 7.314 | ` the the the the the the the the` |
| heads via `reshape(H, T, D)` | 4 | 7.487 | ` " You--\n . . op` |
| scale by `sqrt(C)` | 4 | 4.282 | ` a a a a a a a a` |
| no causal mask | 4 | 4.429 | ` man was a man was a man was` |
| ReLU for GELU | 3 | 6.490 | `, the, the, the, and` |
| no `wpe` | 7 | 8.034 | ` Albert Albert Albert ...` |
| no `ln_f` | 7 | 226.130 | `, the, the, the, the` |

A uniform guess over the vocabulary scores ln 50257 = 10.82. Most bugs land near 4 to 8: a model that has learned something and is reading it wrong.

> **Remember:** the test paragraph's NLL is 2.082 when everything is right. Every structural mistake pushes it past 4, while the exact-vs-tanh GELU is invisible here and caught only by the unit test.

#### Questions

1. `test_perplexity` allows anything below 3.5. Which bugs in the table would slip under it?
   <details><summary>Answer</summary>Only the erf GELU (2.082). Every structural bug scores above 4.2.</details>
2. Why test 4 greedy tokens and not 40?
   <details><summary>Answer</summary>Greedy decoding from a correct model is deterministic, so 4 tokens already pin down the model exactly, and each token costs a full forward pass. Longer outputs would also be more sensitive to tiny float differences between machines, where two candidates are almost tied.</details>

---

## Running the benchmarks

A training run was using this machine (four Python processes at 100% CPU), so `make bpb` was not run, and the speed below is labelled.

### `make generate`

```
$ make generate TEXT="Albert Einstein was a"
Albert Einstein was a great scientist, but he was also a great philosopher. He was a great philosopher,
but he was also a great philosopher. He was a great philosopher, but he was also a great philosopher. He

40 tokens in 0.8s = 47.5 tokens/sec (no cache)
```

Measured on the dev Mac, 2026-12-08, **while another job was running**. The README records ~12 tokens/sec at 16 tokens of context and ~1.3 at 400 (2 threads).

- **The text** is fixed: greedy decoding always takes the top token. The loop ("a great philosopher, but he was also a great philosopher") is typical of greedy decoding; sampling (Sprint 5) breaks it.
- **tokens/sec depends on the machine.** Compare ratios: the README's 12 → 1.3 shows the cost of rerunning the whole sequence for every token, which grows with the context.

**What this tells you:** the model is right and slow; the slowness is the missing KV cache.

### `make bpb`

From the README (reference solution, dev Mac), on the last 1% of Sprint 3's WikiText-103 file, 32,768 tokens in 1,024-token windows:

| Model | Params | bits/byte |
|---|---|---|
| GPT-2 small (this sprint) | 124.4M | **~1.12** |
| Best Sprint 3 model (d256-n2, regex BPE 4k) | 3.7M | 1.571 |

- **bits/byte** is total NLL in bits divided by the bytes of text scored. It's the same on every machine, and comparable across tokenizers, which is why GPT-2 (50,257 tokens) and Sprint 3 (4,096) can share a table.
- **The counter covers all the work:** every token after the first in each window is scored, and its bytes counted.

**What this tells you:** same architecture, 33× the parameters and about 400× the training text: 1.12 vs 1.57. The gap is scale, not code. GPT-2 never trained on Wikipedia, so if anything the comparison favours Sprint 3.

#### Questions

1. Sprint 9's guide reports GPT-2 at 1.192 bits/byte, not 1.12. Is one of them wrong?
   <details><summary>Answer</summary>No. Sprint 9 scores 4,096 tokens; this benchmark scores 32,768. Different stretches of text give different scores. Compare models only on the same text.</details>
2. Why does the per-token speed drop from 12 to 1.3 tokens/sec as the context grows from 16 to 400?
   <details><summary>Answer</summary>Each new token reruns `forward` on the whole sequence: 400 tokens through 12 blocks instead of 16, and attention grows with T². Sprint 5 caches each token's keys and values so only the new token is computed.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `read_header` / `bf16_to_f32` / `load`

| Step | Purpose | Without it |
|---|---|---|
| `struct.unpack("<Q", 8 bytes)` | header length N | |
| `pop("__metadata__")` | only tensors remain | `KeyError: 'data_offsets'` |
| `data_start + begin` | offsets count from the data | `a` reads as `[[2.27e-43, 0], [1.61e+19, ...]]` |
| `.view(dtype)`, `.reshape(shape)` | bytes as numbers, in place | |
| `ValueError` on unknown dtype | never guess a layout | garbage of the wrong length |
| bf16: `astype(uint32) << 16`, `.view(float32)` | widen the top half | `.astype(float32)`: 1.0653532e+09; no widen: `[0, 0]` |

### `bytes_to_unicode` / `build_ranks` / `_encode_chunk` / `decode`

| Step | Purpose | Without it |
|---|---|---|
| 188 kept, 68 moved to `chr(256+n)` | every byte printable in text files | identity table: `KeyError: ' '` |
| start from the table chars' ids | GPT-2's byte ids aren't the bytes | raw bytes of "Hello" decode as `'i����'` |
| merge lowest **rank** | the learned order | by id on the test vocab: `"abc"` → `a + bc` |
| `errors="replace"` | half a character while streaming | `UnicodeDecodeError` |

### `layer_norm` / `gelu` / `softmax`

| Step | Purpose | Without it |
|---|---|---|
| `keepdims=True` | (T, 1) broadcasts over the row | `shapes (4,12) (4,)` `ValueError` |
| tanh GELU | GPT-2's formula | erf: off by up to 0.00047; `test_gelu_values` fails |
| `math`, not `np`, constants | stay float32 | float64 everywhere, ~5× slower (README) |
| subtract the max | no overflow | `[nan, nan, 0]` |

### `attention`

| Step | Purpose | Without it |
|---|---|---|
| `x @ W` (Conv1D) | GPT-2 stores (in, out) | `.T` on `c_proj`: NLL 7.314, no error |
| `reshape(T, H, D).transpose(1, 0, 2)` | each head gets its columns | `reshape(H, T, D)`: NLL 7.487 |
| `/ math.sqrt(D)` | per-head scale | `sqrt(C)`: NLL 4.282 |
| `triu(k=1)` → `-inf` | no peeking ahead | NLL 4.429, 4 tests fail |

### `mlp` / `block`

| Step | Purpose | Without it |
|---|---|---|
| layer norm *before* each sub-layer | pre-norm | post-norm fails `test_zero_weights_is_identity` |
| `x = x + ...` | residual | replacing `x` fails 2 tests |
| `f"h.{i}."` | block `i`'s own weights | `test_block_uses_its_own_layer` fails |

### `map_hf_names`

| Step | Purpose | Without it |
|---|---|---|
| strip `transformer.` | both export styles | `KeyError` on the prefixed test |
| drop `.attn.bias`, `.attn.masked_bias`, `lm_head.weight` | not weights | "unknown tensors" |
| missing → `KeyError`, shape → `ValueError` | fail loudly | missing / transposed tensors load silently |
| unknown → `ValueError` | wrong architecture | runs a non-GPT-2 checkpoint as GPT-2 |

### `GPT2.forward`

| Step | Purpose | Without it |
|---|---|---|
| `+ wpe[:T]` | position | NLL 8.034, "Albert Albert ..." |
| `ln_f` | normalize before the head | NLL 226.1 |
| `@ wte.T` | tied head | no output matrix exists |

---

## Notes on the scaffold (for the maintainer)

- **`test_arrays_outlive_the_file` doesn't catch a `load` that returns memmap views.** On macOS, deleting a file that is still memory-mapped leaves the mapping readable, so a `load` without `.copy()` passes all 7 `TestLoad` tests (checked). The arrays it returns are read-only views into the mapping. A stronger test could assert `out["x"].flags.writeable` (False for views of a `mode="r"` memmap, True for a copy).
- **README: "three details that break it silently" overstates the GELU.** On real GPT-2 the exact erf GELU gives NLL 2.081972 vs 2.081996 for tanh, the largest logit moves by 0.158, and the greedy text is identical. Only `test_gelu_values` (atol 1e-6, actual difference 4.1e-4) catches it.
- **README: "GPT-2's merge rank isn't its token id (your Part 3 assumed it was)".** In the real `vocab.json`, merge `r` has id `256 + r` for all 50,000 merges, so ordering by merged id gives the same tokens as ordering by rank (identical 439,300 tokens on the first 2M characters of `wiki103-100m.txt`). What actually differs from Part 3 is the *byte* ids (byte 65 'A' is id 32; no byte's id equals its value). The synthetic test is what forces the rank lookup.
- **`test_real_gpt2.test_perplexity`'s comment says "~2.9 nats/token"**; it measures 2.082. The 3.5 limit is fine: every structural bug in Step 8 scores above 4.2.
- **`layer_norm` with `(std + eps)`** in place of `sqrt(var + eps)` passes every test (real NLL 2.08204 vs 2.08200). No test pins eps placement.
- **README: "Load 124M parameters: 0.1 s (the file is memory-mapped)".** `load` copies every tensor (548 MB) out of the memmap, so the mapping doesn't avoid the read; the time depends on the OS file cache. We saw 0.06 s warm and 0.67 s for a full `load` earlier in the session.
- **README speeds.** `make generate` gave 47.5 tokens/sec for 40 tokens here, while a training job was running, against the README's ~12 at 16 tokens (2 threads). `make bpb` was not re-run (busy machine); 1.12 is the README's figure.
- **Verifier coverage.** `GPT2.from_dir` imports `load` as `load_safetensors`, so the real-model tests use `src/safetensors.load`, not the guide's `load`. The guide's `load` is covered by `test_safetensors.py` and `TestLoading.test_through_a_real_file`, and was separately checked to load all 160 real tensors identically.

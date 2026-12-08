# Sprint 01 guide: a BPE tokenizer, built from first principles

A language model never sees letters. It sees token ids, and the tokenizer decides what those ids mean. In this sprint we build a byte-level BPE tokenizer (the kind GPT-2 uses) in plain Python: it learns which byte sequences are common, gives each one an id, and turns any text into ids and back without losing a single character. Then we make it faster without changing one output (Part 2), and make it split text into words first, like real tokenizers do (Part 3).

The owner wrote up the build in two dev.to posts: [Building a BPE Tokenizer](https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-part-1-building-a-bpe-tokenizer-48m2) (Part 1) and [Optimizing the Tokenizer](https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-part-2-optimizing-the-tokenizer-lim) (Part 2).

Every number in this guide comes from running the code (Python 3.12 from the repo's `.venv`). The code under "The fix" in Steps 2–4 and 6–8 passes all 15 Part 1 tests and all 34 Part 3 tests; Step 5's code passes the Part 2 equivalence tests (see its note). Timings were either measured while another job was running, and say so, or are quoted from the posts.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1: text is bytes](#step-1-text-is-bytes) · [Step 2: count pairs, merge a pair](#step-2-count-pairs-merge-a-pair) · [Step 3: the training loop](#step-3-the-training-loop) · [Step 4: encode and decode](#step-4-encode-and-decode) · [Step 5: same output, less work](#step-5-same-output-less-work-part-2) · [Step 6: split into chunks first](#step-6-split-text-into-chunks-first-part-3) · [Step 7: train on chunk counts](#step-7-train-on-chunk-counts-part-3) · [Step 8: encode a chunk](#step-8-encode-a-chunk-lowest-rank-first-part-3) · [Benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Maintainer notes](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **`str`** | Python's text type: a sequence of characters. | `"café"` has 4 characters |
| **`bytes`** | Python's raw-data type: a sequence of numbers 0–255. | `b'caf\xc3\xa9'` has 5 bytes |
| **code point** | The number Unicode gives a character. `ord(c)` returns it. | `ord("é") = 233`, `ord("🚀") = 128640` |
| **UTF-8** | The standard way to write code points as bytes: 1 byte for ASCII, 2–4 for everything else. | `"é".encode("utf-8")` → `[195, 169]` |
| **encode / decode (UTF-8)** | `str.encode` turns text into bytes; `bytes.decode` turns bytes back into text. | `b'\xc3\xa9'.decode() == "é"` |
| **token / token id** | One unit the model sees, and its number. | `"the "` might be id 258 |
| **vocabulary, vocab size** | All the ids the tokenizer can produce. Ours = 256 byte ids + one per merge. | vocab 512 = 256 merges |
| **pair** | Two ids that sit next to each other. | in `[1, 2, 1]`: `(1, 2)` and `(2, 1)` |
| **merge** | A rule "replace pair `(a, b)` with a new id". | `(116, 104) → 256` means "th" |
| **merge rank** | The order merges were learned in. Lower id = learned earlier. | 256 is rank 0 |
| **BPE** | Byte Pair Encoding: repeatedly merge the most frequent pair. | |
| **compression, bytes/token** | How many text bytes one token covers on average. Higher = shorter sequences. | 4,646 bytes in 1,882 tokens = 2.47 |
| **regex** | A pattern language for matching text. Python's module is `re`. | `\d+` matches `1994` |
| **pre-tokenize, chunk** | Cut text into word-like pieces before BPE. Merges never cross a chunk edge. | `"Hello world"` → `"Hello"`, `" world"` |
| **round-trip** | `decode(encode(s)) == s`. Must hold for every string. | |

---

## The big picture

**The problem.** A model's input is a list of integers from a fixed vocabulary. The simplest choice is one id per byte: 256 ids, and any text fits. But then every byte is a token, and models pay for every token: attention cost grows with sequence length, and a 64-token context only holds 64 bytes of text. BPE keeps the 256 byte ids as a base and **learns** new ids for byte sequences that show up often. On this sprint's 4,646-byte corpus (the start of *Pride and Prejudice*), 256 learned merges cut the token count from 4,646 to 1,882, 59% fewer.

```
"the cat"  --UTF-8-->  bytes  116 104 101  32  99  97 116          7 tokens
                              \__th__/
                               256  101  32  99  97 116             merge (116,104) -> 256
                               \_the_/
                                257  32  99  97 116                 merge (256,101) -> 257
                                \the /
                                 258  99  97 116                    merge (257, 32) -> 258
                                                                    4 tokens

train:   text -> learn merges  {(116,104):256, (256,101):257, (257,32):258, ...}
encode:  text -> bytes -> apply merges in learned order -> ids
decode:  ids -> expand each id back to its bytes -> join -> UTF-8 decode -> text
```

These three merges are the first three the tokenizer really learns on `"the quick brown fox jumps over the lazy dog. " * 30`.

| Step | Functions | Tests |
|---|---|---|
| 1 | (none: UTF-8 bytes) | `test_untrained_tokenizer_is_byte_identity`, `test_roundtrip_unicode_is_lossless` |
| 2 | `get_stats`, `merge_pair` | `TestHelpers` |
| 3 | `BPETokenizer.train` | `TestTraining` |
| 4 | `encode`, `decode` | `TestRoundtrip` |
| 5 (Part 2) | faster `train`, table `decode` | `part2/test_equivalence.py` |
| 6 (Part 3) | `SPLIT_PATTERN`, `pre_tokenize` | `Test1PreTokenize` |
| 7 (Part 3) | `word_counts`, `get_stats_weighted`, `train_from_counts` | `Test2WordCounts`, `Test2bGetStatsWeighted`, `Test3Train` |
| 8 (Part 3) | `_encode_chunk` | `Test4EncodeChunk`, `Test5Tokenizer` |
| then | measure | `make benchmark`, `make compare`, `part3/compare_tokenizers.py` |

---

## Step 1: text is bytes

> **The big idea:** we tokenize the UTF-8 bytes of the text, not its characters, so 256 base ids cover every string ever written.

**Before you start:** `str`, `bytes`, code point and UTF-8 in the [glossary](#glossary).

#### The problem

A tokenizer needs a base vocabulary that can spell anything: English, accents, Japanese, emoji. Python offers two views of the same text:

```
"café"                        str:   4 characters    c   a   f   é
"café".encode("utf-8")        bytes: 5 numbers      99  97 102 195 169
                                                                \_é_/
```

UTF-8 writes plain ASCII as one byte (its usual code) and everything else as 2–4 bytes, each from 128 to 255:

| character | code point `ord(c)` | UTF-8 bytes |
|---|---|---|
| `A` | 65 | `[65]` |
| `é` | 233 | `[195, 169]` |
| `日` | 26085 | `[230, 151, 165]` |
| `🚀` | 128640 | `[240, 159, 154, 128]` |

`"日本語テスト"` is 6 characters but 18 bytes.

#### The obvious attempt

Use the characters themselves: id = `ord(c)`. That works for `"cat"`, but code points go up to `sys.maxunicode = 1114111`. The base vocabulary would need 1,114,112 entries, almost all of them never seen in training, so the model could learn nothing about them. And `🚀` alone would need id 128640.

#### The fix

Encode to UTF-8 first and use each byte as an id, 0–255. Any string becomes a list of small integers, and an untrained tokenizer is just this:

```python
# not-solution: what an untrained tokenizer does (test_untrained_tokenizer_is_byte_identity)
ids = list("café".encode("utf-8"))      # [99, 97, 102, 195, 169]
bytes(ids).decode("utf-8")              # 'café'
```

1. **`list(some_bytes)`** gives plain ints: indexing `bytes` gives an int (`"café".encode()[3]` is `195`), while indexing a `str` gives a character (`"café"[3]` is `'é'`).
2. **`bytes(ids)`** only accepts 0–255. `bytes([300])` raises `ValueError: bytes must be in range(0, 256)`. Step 4's first decode bug hits exactly this.
3. **Bytes of one character must stay together when decoding.** `b'caf\xc3'.decode("utf-8")` raises `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc3 in position 3: unexpected end of data`. Byte 195 says "a 2-byte character starts here", and the second byte is missing. So we always join all the bytes first and decode once at the end.

The cost: text gets longer (5 ids for 4 characters, 18 for 6 Japanese ones). BPE's whole job is to win that length back.

> **Remember:** encode text to UTF-8 bytes; each byte is an id from 0 to 255, so the base vocabulary is 256 and covers everything. Decode only the full joined byte string, never pieces of a character.

#### Trace it

| character | `ord(c)` | UTF-8 bytes |
|---|---|---|
| `A` | 65 | `[65]` |
| `€` | ? | ? |
| `😀` | ? | ? |

<details><summary>Answers</summary>

`€`: 8364, `[226, 130, 172]` (3 bytes). `😀`: 128512, `[240, 159, 152, 128]` (4 bytes).
</details>

#### Questions

1. `bytes([195]).decode("utf-8")` fails, but `bytes([99, 97, 102, 195, 169]).decode("utf-8")` works. Why?
   <details><summary>Answer</summary>195 is the first byte of a 2-byte character. On its own it is incomplete: `UnicodeDecodeError ... unexpected end of data`. With 169 after it, the pair decodes to `é`.</details>
2. Why does the README insist on the 256 byte values as the base, rather than, say, the characters seen in training?
   <details><summary>Answer</summary>So that any string can be encoded, including characters never seen in training. A character-based base vocabulary would have no id for a new character. With bytes, an unseen character just stays as its 2–4 byte ids.</details>

#### Further reading

- [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html): "Definitions" and "Encodings" explain code points and UTF-8; "Converting to Bytes" shows `encode`. ~15 min.
- [UTF-8 (Wikipedia)](https://en.wikipedia.org/wiki/UTF-8): the table in "Description" shows which bit patterns mark 1-, 2-, 3- and 4-byte characters. ~10 min.

---

## Step 2: count pairs, merge a pair
### `get_stats` / `merge_pair`

> **The big idea:** BPE needs only two tools: count every pair of neighbours, and replace one chosen pair everywhere with a new id.

**Before you start:** pair and merge in the [glossary](#glossary).

#### The problem

To learn that `"th"` is common, we have to count how often each pair of neighbouring ids appears, then rewrite the list so that pair becomes one new id. Both happen hundreds of times during training, so they must be exactly right on the awkward cases: runs of the same id (`[1, 1, 1]`), pairs at the very end, and lists of length 0 or 1.

#### The obvious attempt

Walk the list and, wherever the pair starts, write the new id:

```python
# not-solution: forgets to skip the second half of the pair
def merge_pair(ids, pair, new_id):
    out = []
    for i in range(len(ids)):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
        else:
            out.append(ids[i])
    return out
```

`merge_pair([1, 2, 1, 2, 1], (1, 2), 99)` returns `[99, 2, 99, 2, 1]`; the test wants `[99, 99, 1]`. The `2` that was swallowed into `99` gets written again on the next loop turn. A `for` loop always moves one step; here we need to move two.

#### The fix

```python
def get_stats(token_ids):
    counts = {}
    for pair in zip(token_ids, token_ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge_pair(token_ids, pair, new_id):
    out = []
    i = 0
    while i < len(token_ids):
        if i + 1 < len(token_ids) and (token_ids[i], token_ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(token_ids[i])
            i += 1
    return out
```

1. **`zip(token_ids, token_ids[1:])`** walks the list and the list shifted by one side by side, giving every neighbour pair: `[1, 2, 1, 2, 1]` → `(1,2) (2,1) (1,2) (2,1)` → `{(1, 2): 2, (2, 1): 2}`. For `[]` or `[7]` the shifted list is empty, so we get `{}` with no special case.
2. **Counting overlaps.** `get_stats([1, 1, 1])` is `{(1, 1): 2}`: both pairs exist in the text, so both count. This is a "how often could we merge here" estimate, and it can be more than we can actually merge (note 4).
3. **`while` with `i += 2` after a match** is the fix to the obvious attempt: both ids of the pair are consumed, and the scan continues after them.
4. **Left to right, no overlaps.** `merge_pair([1, 1, 1], (1, 1), 7)` gives `[7, 1]`, not `[1, 7]`. The first two merge, then the third has no partner. `[1, 1, 1, 1]` gives `[7, 7]`.
5. **A new list.** We build `out` and never edit `token_ids`, so `test_merge_pair_does_not_mutate_input` passes and the caller's list stays valid.

> **Remember:** `get_stats` counts every neighbour pair, overlaps included. `merge_pair` scans left to right, jumps two places after a match, and returns a new list.

#### Trace it

| call | result |
|---|---|
| `get_stats([1, 2, 3, 1, 2])` | `{(1, 2): 2, (2, 3): 1, (3, 1): 1}` |
| `get_stats([5, 5, 5, 5])` | ? |
| `merge_pair([5, 5, 5, 5], (5, 5), 9)` | ? |
| `merge_pair([5, 5, 5], (5, 5), 9)` | ? |
| `merge_pair([1, 2, 3, 1, 2], (2, 3), 7)` | ? |

<details><summary>Answers</summary>

`{(5, 5): 3}`. `[9, 9]`. `[9, 5]`. `[1, 7, 1, 2]`.
</details>

#### Questions

1. `get_stats([5, 5, 5, 5])` says `(5, 5)` occurs 3 times, but merging it only removes 2 ids. Is the count wrong?
   <details><summary>Answer</summary>No: it counts where the pair appears, and overlapping appearances compete for the same id. The tests (and the frozen v1) define it this way. It only matters for runs of one id; for most pairs, count and merges are equal.</details>
2. What would `merge_pair` return for `[1, 2, 3]` and pair `(3, 1)`?
   <details><summary>Answer</summary>`[1, 2, 3]`, a new list equal to the input. The last id has no right neighbour, which the `i + 1 < len(token_ids)` check handles.</details>

#### Further reading

- [Python docs: `zip`](https://docs.python.org/3/library/functions.html#zip): how it pairs items and stops at the shorter input. ~3 min.
- [Byte pair encoding (Wikipedia)](https://en.wikipedia.org/wiki/Byte_pair_encoding): the "Example" section merges `aaabdaaabac` by hand. ~5 min.

---

## Step 3: the training loop
### `BPETokenizer.train`

> **The big idea:** find the most frequent pair, give it the next id, merge it everywhere, and repeat; each merge can build on earlier ones.

**Before you start:** [Step 2](#step-2-count-pairs-merge-a-pair).

#### The problem

`train(text, vocab_size)` must learn `vocab_size - 256` merges, in order, into `self.merges`: a dict `{(left, right): new_id}` whose insertion order is the merge rank. On `"aaabdaaabac"`, the bytes are `[97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]`:

```
round  most frequent pair       ids after merging
  0    (97, 97)  "aa"  x4 ->256 [256, 97, 98, 100, 256, 97, 98, 97, 99]
  1    (256, 97) "aaa" x2 ->257 [257, 98, 100, 257, 98, 97, 99]
  2    (257, 98) "aaab" x2->258 [258, 100, 258, 97, 99]
  3    every pair occurs once: stop (min_frequency = 2)
```

Round 1's winner, `(256, 97)`, contains id 256, which didn't exist before round 0. That's how BPE builds long tokens out of short ones.

#### The obvious attempt

Count pairs once, then take the top `vocab_size - 256` of them:

```python
# not-solution: counts once, never sees pairs that contain new ids
def train_once(text, vocab_size):
    ids = list(text.encode("utf-8"))
    stats = get_stats(ids)
    ranked = sorted(stats, key=stats.get, reverse=True)[: vocab_size - 256]
    return {p: 256 + i for i, p in enumerate(ranked) if stats[p] >= 2}
```

On `"aaaaaaaa" * 20` with vocab 258 this learns only `{(97, 97): 256}`: the raw bytes contain no other pair. The real loop learns `{(97, 97): 256, (256, 256): 257}`, and `test_merge_rank_matters` needs that second merge: `"aaaa"` must encode to `[257]`, while `train_once`'s merges give `[256, 256]`. Pairs made of new ids only exist after a merge, so we have to recount after each one.

#### The fix

```python
# inside class BPETokenizer
def train(self, text, vocab_size, min_frequency=2):
    if vocab_size < 256:
        raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")
    self.merges = {}
    ids = list(text.encode("utf-8"))
    for new_id in range(256, vocab_size):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        if stats[pair] < min_frequency:
            break
        self.merges[pair] = new_id
        ids = merge_pair(ids, pair, new_id)
```

1. **`range(256, vocab_size)`** is the merge budget: vocab 256 allows none, 266 allows ten (`test_training_reaches_requested_vocab`), and each merge's id is the next free one. Below 256 we raise `ValueError`.
2. **`self.merges = {}`** starts fresh, so training twice doesn't stack two sets of merges with clashing ids.
3. **`max(stats, key=stats.get)`** returns the pair with the highest count. On a tie, Python's `max` returns the **first one it meets**, and `get_stats` builds its dict in the order pairs first appear in the text. So ties go to the pair that appears earliest. That rule is deterministic, which is what `test_training_is_deterministic` needs, and it matters again in [Step 5](#step-5-same-output-less-work-part-2).
4. **The two `break`s.** With no pairs left (text of 0 or 1 byte) or the best pair seen fewer than `min_frequency` times, more merges would only memorise one-off text. On `"the quick brown fox jumps over the lazy dog. " * 30` with vocab 320, training stops after 44 merges.
5. **Recounting every round** costs a full pass over the text per merge. It's simple and correct; Step 5 removes most of that cost.

<details><summary>Going deeper: ties are not rare</summary>

On the sprint corpus, 93 of the first 128 rounds have a tie for the top count. A different tie rule gives different merges from that round on. That's why Part 2's "same output" rule has to preserve this exact rule.
</details>

> **Remember:** recount after every merge, because new ids form new pairs. Pick the most frequent pair (earliest in the text on ties), record it with the next id, merge it, and stop at the budget or when no pair is frequent enough.

#### Trace it

Train on `"aaabdaaabac"` and fill in round 1.

| round | counts of the top pairs | chosen | new id |
|---|---|---|---|
| 0 | `(97,97)`: 4, `(97,98)`: 2, others 1 | `(97, 97)` | 256 |
| 1 | ? | ? | ? |

<details><summary>Answers</summary>

After round 0 the ids are `[256, 97, 98, 100, 256, 97, 98, 97, 99]`, and the counts are `(256,97)`: 2, `(97,98)`: 2, others 1. It's a tie; `(256, 97)` appears first in the text, so it wins and becomes 257. Wikipedia's version of this example merges `ab` here instead: a different tie rule, a different tokenizer.
</details>

#### Questions

1. Why does `(97, 97)` have count 4 in `"aaabdaaabac"` when only two merges happen?
   <details><summary>Answer</summary>Each `aaa` has two overlapping `aa` pairs, and there are two `aaa` runs. Merging consumes the first two `a`s of each run, so only 2 merges happen ([Step 2](#step-2-count-pairs-merge-a-pair), note 4).</details>
2. With `min_frequency=1`, what happens on `"abc"` with vocab 300?
   <details><summary>Answer</summary>Round 0 merges `(97, 98)` (count 1, earliest). Round 1 merges `(256, 99)`. Then the list is one id, `get_stats` returns `{}`, and training stops with 2 merges.</details>

#### Further reading

- [Python docs: `max`](https://docs.python.org/3/library/functions.html#max): "If multiple items are maximal, the function returns the first one encountered." ~2 min.
- [Hugging Face LLM course: Byte-Pair Encoding tokenization](https://huggingface.co/learn/llm-course/chapter6/5): the same training loop on a word list, step by step. ~20 min.

---

## Step 4: encode and decode
### `encode` / `decode`

> **The big idea:** encoding replays the merges in the order they were learned; decoding expands each id back into bytes, all the way down.

**Before you start:** [Step 3](#step-3-the-training-loop), and Step 1's [note 3](#step-1-text-is-bytes) about decoding whole characters.

#### The problem

After training, `self.merges` is a rulebook. `encode` must apply it to new text exactly as training would have, and `decode` must undo it so that `decode(encode(s)) == s` for every string, emoji included. Merged ids can be deep: with vocab 320 on the fox sentence, the whole sentence `"the quick brown fox jumps over the lazy dog"` (43 bytes) encodes to two ids, `[258, 293]`, and id 293 is built from 34 levels of merges.

#### The obvious attempt

**Encode in the wrong order.** Training on `"aaaaaaaa" * 20` learns `(97,97) → 256`, then `(256,256) → 257`. Apply them newest first to `"aaaa"`: `(256, 256)` isn't there yet, then `(97, 97)` gives `[256, 256]`. The test wants `[257]`. A later merge's left and right ids are made by earlier merges, so they only exist once the earlier merges have run.

**Decode one level.** The owner's first decode replaced each merged id once with the pair that made it:

```
[258, 293]  --one pass-->  [257, 32, 292, 103]
bytes([257, 32, 292, 103])  ->  ValueError: bytes must be in range(0, 256)
```

257 is still `"the"` and 292 is most of the sentence. One pass only peels off one layer.

#### The fix

```python
# inside class BPETokenizer
def encode(self, text):
    ids = list(text.encode("utf-8"))
    for pair, new_id in self.merges.items():
        ids = merge_pair(ids, pair, new_id)
    return ids


def decode(self, token_ids):
    children = {new_id: pair for pair, new_id in self.merges.items()}

    def expand(token_id):
        if token_id < 256:
            return bytes([token_id])
        left, right = children[token_id]
        return expand(left) + expand(right)

    return b"".join(expand(t) for t in token_ids).decode("utf-8")
```

1. **`for pair, new_id in self.merges.items()`** visits merges in insertion order, which is rank order, so 256 runs before 257. Each pass is a full `merge_pair` scan, and that's exactly what training did to the text, so `"aaaa"` becomes `[256, 256]`, then `[257]`.
2. **`children`** flips the dict: `{256: (97, 97), 257: (256, 256)}`. It answers "which pair made this id?" in one lookup.
3. **`expand` calls itself.** An id below 256 is a byte: done. Anything else is its two children's bytes joined, and each child may itself be merged, so we recurse until every leaf is a byte. 293's 34 levels unwind into its 39 bytes.
4. **Join the bytes, then decode once.** Decoding each token alone breaks characters split across tokens: for an untrained tokenizer `"café"` is `[99, 97, 102, 195, 169]`, and `bytes([195]).decode()` raises `UnicodeDecodeError ... unexpected end of data`. Decoding the joined `bytes` gives `'café'`.
5. **Strict UTF-8.** `errors="replace"` would hide bugs by swapping bad bytes for `�`; the README forbids it. Every id list that `encode` produces decodes exactly.

<details><summary>Going deeper: a faster encode</summary>

This encode does one full scan per merge: 256 scans for vocab 512, even when the text only contains a handful of those pairs. [Step 8](#step-8-encode-a-chunk-lowest-rank-first-part-3) gives the same answer by only looking at pairs actually present.
</details>

> **Remember:** encode = bytes, then every merge in learned order. Decode = expand every id recursively down to bytes, join them all, then UTF-8 decode once.

#### Trace it

Merges: `{(97, 97): 256, (256, 97): 257, (257, 98): 258}` (from Step 3's trace).

| text | encode |
|---|---|
| `"aaab"` | `[258]` |
| `"aaaa"` | ? |
| `"aab"` | ? |
| `"baaab"` | ? |
| `decode([256, 98])` | ? |

<details><summary>Answers</summary>

`"aaaa"` → `[256, 256]` (`(256, 97)` never appears). `"aab"` → `[256, 98]` (there's no `(256, 98)` merge). `"baaab"` → `[98, 258]`. `decode([256, 98])` → `"aab"`.
</details>

#### Questions

1. Why can't `decode` just use `self.merges` directly?
   <details><summary>Answer</summary>`self.merges` maps pair → id, and decode needs id → pair. Searching the dict for a value is a scan over all merges for every lookup, which the owner's v1 did; Step 5 shows that cost. Flipping it once gives direct lookups.</details>
2. Could `encode` ever produce an id list that `decode` can't turn back into text?
   <details><summary>Answer</summary>No. Encode starts from the exact UTF-8 bytes, and each merge only regroups neighbours. Expanding every id gives those same bytes back, which are valid UTF-8 because they came from a `str`.</details>

#### Further reading

- [Andrej Karpathy: Let's build the GPT Tokenizer (video)](https://www.youtube.com/watch?v=zduSFxRajkE): builds this same training loop, encode and decode live, then shows where GPT tokenizers go further (regex split, special tokens). 2 h 13 min; watch it in parts.
- [Sennrich, Haddow & Birch, *Neural Machine Translation of Rare Words with Subword Units* (arXiv 1508.07909)](https://arxiv.org/abs/1508.07909): the paper that brought BPE to language models. Abstract ~3 min.

---

## Step 5: same output, less work (Part 2)
### faster `train` / `decode` with a table

> **The big idea:** measure first, then remove repeated work, and prove the output didn't change by comparing against a frozen copy of the old code.

**Before you start:** Steps 3 and 4. This step's code is not run by the verifier: the Part 2 tests load `src/tokenizer.py` by file path. It was checked against `part2/test_equivalence.py` and all 15 Part 1 tests separately, so its blocks are marked `# not-solution` for the verifier only.

#### The problem

The owner's v1 was frozen as `part2/tokenizer_v1.py`. On the corpus repeated 30 times (139,380 bytes) it took **2.448 s** to train to vocab 384 and **0.124 s** to decode 30,000 tokens (Part 2 post). The rule for Part 2: **same merges, same ids, same order, same encodings**. Only time may change. The profile said where the time went (Part 2 post):

| v1 train | share | v1 decode | |
|---|---|---|---|
| recounting all pairs each round | ~37% | reverse-searching `self.merges` for each id | almost all |
| `merge_pair` scans | ~45% | | |
| picking the top pair (`sorted`) | <2% | | |

So replacing v1's `sorted(...)` with `max`, which made that one operation about 7× cheaper, barely moves the total: it was under 2% of it. That's **Amdahl's law**: a speed-up only helps in proportion to the share of time it removes. The real targets are decode's lookups and train's recounting.

#### The obvious attempt

Keep the counts between rounds, and after a merge patch the pairs around each merge site **using the old list's neighbours**. On `a b a b` (`97 98 97 98`) merging `(a, b) → N`:

```
before:        {(a,b): 2, (b,a): 1}
old-list fix:  {(N,a): 1, (b,a): -1, (b,N): 1}     <- wrong
fresh count:   {(N,N): 1}                          <- the truth for [N, N]
```

The middle `(b, a)` was removed twice (once per merge), and the new `(N, N)` was never seen, because `N` isn't in the old list. A second, quieter failure: even with correct counts, picking with `max(stats, key=stats.get)` breaks ties by the dict's order, which is no longer "first in the text". 16 equivalence checks fail; the first difference is merge 279: v1 learns `(97, 258)`, this version `(111, 32)`. Ties are common: 93 of the first 128 rounds on the corpus.

#### The fix

**Decode: build the id → bytes table once.** Every merge's children have smaller ids, so filling the table in id order means both children are already there:

```python
# not-solution (Part 2 version; checked against part2/test_equivalence.py)
# inside class BPETokenizer
def __init__(self):
    self.merges = {}
    self._table = [bytes([i]) for i in range(256)]


def _build_table(self):
    table = [bytes([i]) for i in range(256)]
    for (left, right), new_id in self.merges.items():  # learned order = id order
        table.append(table[left] + table[right])
    self._table = table


def decode(self, token_ids):
    return b"".join(self._table[t] for t in token_ids).decode("utf-8")
```

**Train: keep the counts true for the sequence as it is being rewritten.**

```python
# not-solution (Part 2 version; checked against part2/test_equivalence.py)
def _add(stats, pair, delta):
    count = stats.get(pair, 0) + delta
    if count:
        stats[pair] = count
    else:
        del stats[pair]


def merge_and_update(ids, pair, new_id, stats):
    out = []
    i, n = 0, len(ids)
    while i < n:
        if i + 1 < n and (ids[i], ids[i + 1]) == pair:
            # stats always describe the sequence  out + ids[i:]
            if out:
                _add(stats, (out[-1], ids[i]), -1)
                _add(stats, (out[-1], new_id), +1)
            if i + 2 < n:
                _add(stats, (ids[i + 1], ids[i + 2]), -1)
                _add(stats, (new_id, ids[i + 2]), +1)
            _add(stats, pair, -1)
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def pick_pair(stats, ids):
    best = max(stats.values())
    tied = {pair for pair, count in stats.items() if count == best}
    if len(tied) == 1:
        return tied.pop()
    for pair in zip(ids, ids[1:]):  # v1's tie rule: first one in the text
        if pair in tied:
            return pair


# inside class BPETokenizer
def train(self, text, vocab_size, min_frequency=2):
    if vocab_size < 256:
        raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")
    self.merges = {}
    ids = list(text.encode("utf-8"))
    stats = get_stats(ids)  # counted once, then kept up to date
    for new_id in range(256, vocab_size):
        if not stats:
            break
        pair = pick_pair(stats, ids)
        if stats[pair] < min_frequency:
            break
        self.merges[pair] = new_id
        ids = merge_and_update(ids, pair, new_id, stats)
    self._build_table()
```

1. **The table** turns every decode into one list lookup per token plus one join. The Part 2 post measured decode at 0.124 s → 0.010 s, **12.5×**, with the owner's equivalent fix (an id → pair dict instead of scanning `self.merges`).
2. **`_build_table()` at the end of `train`** keeps the table in step with the merges. Training again replaces both.
3. **The invariant** in `merge_and_update`: at every moment, `stats` counts the pairs of `out + ids[i:]`, the sequence half rewritten. At a match we remove the three pairs that touch the old two ids, `(left, a)`, `(a, b)`, `(b, right)`, and add the two that touch `N`. The left neighbour is `out[-1]`, which may be an `N` we just wrote, so `a b a b` comes out as `{(N, N): 1}`, exactly the fresh count.
4. **`_add` deletes pairs that reach 0**, so `if not stats` still means "no pairs left", as in v1.
5. **`pick_pair`** restores v1's tie rule: among the tied pairs, the one that appears first in the current text. That scan runs only on tie rounds.

This version trained in 0.717 s against v1's 1.815 s on the same input (measured while another job was running; the post's own numbers are 2.448 s → 1.705 s, 1.44×). It also folds counting into the merge scan, so each round makes one pass over the text (plus the tie scan on tie rounds) instead of two.

> **Remember:** profile first; a 7× faster sort that is 2% of the time is a rounding error. Decode got a build-once table; train keeps pair counts true for the half-rewritten sequence and re-applies v1's "first in the text" tie rule, and the equivalence tests prove nothing changed.

#### Trace it

Merge `(a, b) → N` in `a b c a b` with `merge_and_update`, starting from `{(a,b): 2, (b,c): 1, (c,a): 1}`.

| after | `out` | `stats` |
|---|---|---|
| start | `[]` | `{(a,b): 2, (b,c): 1, (c,a): 1}` |
| first match (i = 0) | ? | ? |
| `c` copied | `[N, c]` | (unchanged) |
| second match (i = 3) | ? | ? |

<details><summary>Answers</summary>

First match: `out = [N]`; `(b,c)` removed, `(N,c)` added, `(a,b)` down to 1 → `{(a,b): 1, (c,a): 1, (N,c): 1}`. Second match: `out = [N, c, N]`; `(c,a)` removed, `(c,N)` added, `(a,b)` removed (no right neighbour) → `{(N,c): 1, (c,N): 1}`, which equals `get_stats([N, c, N])`.
</details>

#### Questions

1. The owner's `sorted` → `max` change made picking about 7× faster. Why did train barely speed up from it?
   <details><summary>Answer</summary>Picking was under 2% of train time. Even removing it entirely saves under 2%. The big shares were recounting (~37%) and merging (~45%).</details>
2. Why do Part 2's tests compare against a frozen v1 instead of fixed expected outputs?
   <details><summary>Answer</summary>"Same output" covers every merge at four vocab sizes, every encoding and every decoding of 12 texts. Running the old code is the simplest complete oracle, and it catches subtle changes like the tie rule.</details>
3. Why is it safe to append to the table in the order of `self.merges.items()`?
   <details><summary>Answer</summary>Merges are inserted with ids 256, 257, ... in that order, so the list index equals the id. A merge's children were created earlier, so their entries already exist when it's appended.</details>

#### Further reading

- [Amdahl's law (Wikipedia)](https://en.wikipedia.org/wiki/Amdahl%27s_law): the formula and the "parallel portion" chart; the same idea applies to any partial speed-up. ~8 min.
- [Part 2 post: Optimizing the Tokenizer](https://dev.to/badjessab/rebuilding-the-ai-stack-by-hand-part-2-optimizing-the-tokenizer-lim): the owner's profile, the three changes and their measured effect, plus how production tokenizers differ. ~8 min.

---

## Step 6: split text into chunks first (Part 3)
### `SPLIT_PATTERN` / `pre_tokenize`

> **The big idea:** cut the text into word-like chunks with a regex, so no merge can glue the end of one word to the start of the next.

**Before you start:** regex and chunk in the [glossary](#glossary).

#### The problem

Part 1's BPE sees one long byte stream, and its most frequent pairs often straddle a word boundary. On the sprint corpus at vocab 512, **109 of its 256 merges end in a space** (`'e '`, `'t '`, `'the '`, `'and '`) and none starts with one. On WikiText-103, Sprint 3 found 126. A trailing space then changes the last token:

```
vocab 512 on the sprint corpus, last tokens only (␣ = space)
Part 1:  "Albert Einstein was a"    ... | in␣ | was␣ | a
         "Albert Einstein was a␣"   ... | in␣ | was␣ | a␣        <- last token changed
Part 3:  "Albert Einstein was a"    ... | in  | ␣was | ␣a
         "Albert Einstein was a␣"   ... | in  | ␣was | ␣a | ␣   <- same tokens, plus one
```

GPT-2's fix: split first, then run BPE inside each chunk. Every token is then part of one word (with its leading space), a number, a punctuation run, or whitespace.

#### The obvious attempt

`"Hello world, don't".split()` gives `['Hello', 'world,', "don't"]`. The spaces are gone, so `"x y"` and `"x   y"` give the same pieces and we can't rebuild the text. We need a split that **keeps every character**, and also separates punctuation and numbers from words.

#### The fix

A quick regex vocabulary for the pattern below. `A|B` tries `A`, then `B`. `x?` is "zero or one `x`", `x+` "one or more". `[...]` is a set of characters, `[^...]` everything not in the set. `\d` is a digit, `\s` whitespace, `\w` a "word character" (letter, digit or `_`), `\W` anything else. `(?:...)` groups without capturing. `(?!\S)` is a **lookahead**: "only if the next character is not a non-space", and it consumes nothing.

```python
import re

SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)
_PATTERN = re.compile(SPLIT_PATTERN)


def pre_tokenize(text):
    return _PATTERN.findall(text)
```

`findall` starts at the left, tries the alternatives in order, takes the first that matches, and continues after it.

| alternative | matches | example |
|---|---|---|
| `'(?:[sdmt]\|ll\|ve\|re)` | contractions | `don't` → `don` `'t`; `I'll` → `I` `'ll` |
| ` ?[^\W\d_]+` | a word, with at most one leading space | ` world`, `café` |
| ` ?\d+` | a number | ` 1994` |
| ` ?(?:[^\s\w]\|_)+` | a punctuation run | ` @-@`, `!!!`, `_` |
| `\s+(?!\S)` | whitespace, minus the last space before a word | `x···y` → `··` |
| `\s+` | leftover whitespace | |

1. **`[^\W\d_]` means "a letter".** `\W` is "not a word character", so `[^\W]` is a word character; also excluding `\d` and `_` leaves letters, in any script: `"café_1 日本"` gives `café` and `日本`. Stdlib `re` has no `\p{L}` ("any letter"), which GPT-2's pattern uses; this is the stdlib equivalent.
2. **`_` goes in the punctuation class.** If it's left out (` ?[^\s\w]+`), `_` matches nothing: it's not a letter, digit, space or "non-word" character. `findall` silently skips it: `"under_score snake_case"` → `['under', 'score', ' snake', 'case']`, and `test_lossless` fails. A regex split only keeps every character if some alternative can match every character.
3. **` ?` at the front** attaches one leading space to the word after it. That's why GPT-2 tokens look like `" the"`. Without it, `"Hello world"` gives `['Hello', ' ', 'world']` and six of the nine pre-tokenize tests fail.
4. **`\s+(?!\S)`** keeps the last space for the next word: `"x   y"` → `['x', '  ', ' y']`, so `" y"` is the same chunk it would be after one space. With plain `\s+` we get `['x', '   ', 'y']` and two tests fail.
5. **`re.compile` once** at import, not on every call.

<details><summary>Going deeper: what the tests don't pin</summary>

Using `\w+` for words (` ?\w+`) passes all nine pre-tokenize tests, but glues letters, digits and `_` into one chunk: `"abc123 x_1"` → `['abc123', ' x_1']` instead of `['abc', '123', ' x', '_', '1']`. GPT-2 keeps them apart.
</details>

> **Remember:** findall takes the first alternative that matches, left to right. Words carry one leading space; letters are `[^\W\d_]`; every character, `_` included, must be matched by something, or it silently disappears.

#### Trace it

| text | `pre_tokenize` |
|---|---|
| `"in 1994 ."` | `['in', ' 1994', ' .']` |
| `"I'll pay $5,000!"` | ? |
| `"  hi"` | ? |
| `"hi  there\n"` | ? |

<details><summary>Answers</summary>

`['I', "'ll", ' pay', ' $', '5', ',', '000', '!']`. `[' ', ' hi']`. `['hi', ' ', ' there', '\n']`.
</details>

#### Questions

1. Why is `"a\n\nb"` split into `['a', '\n', '\n', 'b']` and not `['a', '\n\n', 'b']`?
   <details><summary>Answer</summary>`\s+(?!\S)` tries `\n\n` first, but the next character `b` is a non-space, so it backs off to one `\n`, which is followed by `\n` (a space character). The second `\n` is then matched by the final `\s+`.</details>
2. Why does `"café 😀!"` give `['café', ' 😀!']`?
   <details><summary>Answer</summary>`é` is a letter, so `café` is one word. The emoji isn't a letter, digit or space, so ` 😀!` is matched as one punctuation run with its leading space.</details>

#### Further reading

- [Python Regular Expression HOWTO](https://docs.python.org/3/howto/regex.html): "Simple Patterns" for character classes and repetition, then "Lookahead Assertions". ~30 min.
- [karpathy/minbpe](https://github.com/karpathy/minbpe): its `RegexTokenizer` does this split before BPE, with GPT-2's and GPT-4's patterns. README ~10 min.

---

## Step 7: train on chunk counts (Part 3)
### `word_counts` / `get_stats_weighted` / `train_from_counts`

> **The big idea:** a corpus has millions of chunks but far fewer distinct ones, so count each distinct chunk once and weight its pairs by how often it occurs.

**Before you start:** [Step 3](#step-3-the-training-loop) and [Step 6](#step-6-split-text-into-chunks-first-part-3).

#### The problem

WikiText-103's 100M characters split into about 19M chunks but only about 242k distinct ones (the scaffold's docstring). `" the"` appears thousands of times; its pairs only need counting once, times its count. On the sprint corpus: 1,059 chunks, 426 distinct, led by `'\n'` (72), `','` (58), `'.'` (44) and `' the'` (41).

#### The obvious attempt

Join the chunks' bytes and reuse `get_stats`. For chunks `"ab"` and `"cd"`, `get_stats([97, 98] + [99, 100])` returns `{(97, 98): 1, (98, 99): 1, (99, 100): 1}`. `(98, 99)` crosses the chunk edge, the very thing Step 6 exists to prevent, and `test_never_pairs_across_chunks` fails.

#### The fix

```python
def word_counts(chunks):
    counts = {}
    for chunk in chunks:
        counts[chunk] = counts.get(chunk, 0) + 1
    return counts


def get_stats_weighted(chunks):
    stats = {}
    for ids, count in chunks:
        for pair in zip(ids, ids[1:]):
            stats[pair] = stats.get(pair, 0) + count
    return stats
```

```python
# inside class RegexBPETokenizer
def train_from_counts(self, counts, vocab_size, min_frequency=2):
    if vocab_size < 256:
        raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")
    self.merges = {}
    self._token_bytes = None
    self._cache = {}
    chunks = [(list(chunk.encode("utf-8")), n) for chunk, n in counts.items()]
    for new_id in range(256, vocab_size):
        stats = get_stats_weighted(chunks)
        if not stats:
            break
        pair = min(stats, key=lambda p: (-stats[p], p))
        if stats[pair] < min_frequency:
            break
        self.merges[pair] = new_id
        chunks = [(merge_pair(ids, pair, new_id), n) for ids, n in chunks]
```

1. **`word_counts`** turns a list of chunks into `{chunk: count}`: `["a", " b", "a"]` → `{"a": 2, " b": 1}`.
2. **`get_stats_weighted`** is `get_stats` per chunk, adding `count` instead of 1, and the `zip` never reaches across chunks: `[("ab", 3), ("abc", 2)]` → `{(97, 98): 5, (98, 99): 2}`.
3. **`min(stats, key=lambda p: (-stats[p], p))`** sorts by count, highest first (hence the minus), then by the pair itself. On `{"cd": 1, "ab": 1}` the dict order would pick `(99, 100)`; this picks `(97, 98)`, as `test_ties_pick_the_smallest_pair` requires. The winner no longer depends on the order chunks were counted in.
4. **Merging every chunk** with Step 2's `merge_pair` keeps each chunk's ids separate. On `"ab ab ab ab"` (chunks `{"ab": 1, " ab": 3}`), this learns `{(97, 98): 256, (32, 256): 257}`: `" ab"` as one token. Part 1 learns `(256, 32)` instead: `"ab "`, word plus the next space.
5. **Resetting `_token_bytes` and `_cache`** keeps the scaffold's decode table and encode cache from serving old merges if we train again.

The real file also prints progress every 256 merges. It still recounts every round; on WikiText-103 that's about 0.5 s a round, about 30 min for vocab 4096 (part3 README).

> **Remember:** count distinct chunks once, weight each chunk's pairs by its count, never pair across chunks, and break ties by the smallest pair so the result doesn't depend on dict order.

#### Trace it

| chunks `(ids, count)` | `get_stats_weighted` |
|---|---|
| `[([97, 98], 3), ([97, 98, 99], 2)]` | `{(97, 98): 5, (98, 99): 2}` |
| `[("the", 5), (" the", 3), ("he", 2)]` as bytes | ? |
| `[([1, 1, 1], 4)]` | ? |

<details><summary>Answers</summary>

`{(116, 104): 8, (104, 101): 10, (32, 116): 3}`: `th` 5 + 3, `he` 5 + 3 + 2, ` t` 3. `{(1, 1): 8}`: two overlapping pairs × 4.
</details>

#### Questions

1. On WikiText-103, why is a recount over chunk counts cheap when Part 1's recount over 100M bytes wouldn't be?
   <details><summary>Answer</summary>Each round touches about 242k distinct chunks once each instead of every byte of 19M chunks. Repeats cost nothing extra: they are one number.</details>
2. `test_spaces_only_lead_word_tokens` checks that a token with a letter has a space only as its first byte. Why does Step 6 guarantee it?
   <details><summary>Answer</summary>Every chunk with a letter is a word with at most one leading space, and merges stay inside chunks. So no token can contain a space after a letter.</details>

#### Further reading

- [Hugging Face LLM course: Byte-Pair Encoding tokenization](https://huggingface.co/learn/llm-course/chapter6/5): the training section counts pairs over word frequencies, exactly this design. ~20 min.

---

## Step 8: encode a chunk, lowest rank first (Part 3)
### `_encode_chunk`

> **The big idea:** instead of trying every merge in order, look at the pairs actually in the chunk and merge the one learned earliest, until none is known.

**Before you start:** [Step 4](#step-4-encode-and-decode) and merge rank in the [glossary](#glossary).

#### The problem

Step 4's encode runs one full scan per merge: 4,096-vocab means 3,840 scans of every chunk, even a 3-byte one that contains two of those pairs. We want the same output, `test_matches_applying_merges_in_order` checks it against that slow way, while looking only at the pairs present.

#### The obvious attempt

Merge the **leftmost** known pair first. With merges `{(98, 99): 256, (97, 98): 257}` (`bc` learned before `ab`), `"abc"` gives `[257, 99]` (`ab` + `c`). The test wants `[97, 256]` (`a` + `bc`): applying merges in learned order does `bc` first, and then `a` and `bc` don't form a known pair.

#### The fix

```python
# inside class RegexBPETokenizer
def _encode_chunk(self, chunk):
    ids = list(chunk)
    while len(ids) >= 2:
        pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
        if pair not in self.merges:
            break
        ids = merge_pair(ids, pair, self.merges[pair])
    return ids
```

1. **`self.merges.get(p, float("inf"))`** gives each present pair its merge id, and unknown pairs infinity. `min` picks the pair learned earliest.
2. **Why this equals the slow way.** The slow way applies merges in id order. Any merge whose pair isn't present does nothing, so we can skip straight to the lowest id that *is* present. Merging it can only create pairs with higher ids (they contain the new id), so the next lowest one is still the next merge the slow way would apply.
3. **`merge_pair`** merges *every* occurrence, left to right, like one pass of the slow way: with `{(97, 97): 256}`, `b"aaa"` → `[256, 97]`.
4. **Stop when the best pair is unknown** (or when one id is left). No merges at all gives bytes: `"é"` → `[195, 169]`.

On the sprint corpus at vocab 512, the slow oracle took 0.037 s and this took 0.002 s, and the scaffold's chunk cache brings it to 0.001 s, with identical output (measured while another job was running). The scaffold's `encode` runs `pre_tokenize`, then this per chunk, caching by chunk text: on WikiText-103, `_encode_chunk` runs about 242k times, not 19M.

> **Remember:** repeatedly merge the present pair with the lowest merge id; that's the same as applying all merges in order, but only touches pairs that exist.

#### Trace it

Merges: `{(98, 99): 256, (97, 98): 257, (97, 256): 258}`.

| chunk | `_encode_chunk` |
|---|---|
| `b"abc"` | `[258]` |
| `b"abcbc"` | ? |
| `b"aab"` | ? |
| `b"bcab"` | ? |

<details><summary>Answers</summary>

`b"abcbc"` → `bc` everywhere (`[97, 256, 256]`), then `(97, 256)` → `[258, 256]`. `b"aab"` → `[97, 257]`. `b"bcab"` → `[256, 257]`.
</details>

#### Questions

1. Why can a cache keyed by chunk text never return a wrong answer?
   <details><summary>Answer</summary>Chunks never interact: a chunk's ids depend only on its own bytes and the merges. The scaffold clears the cache whenever merges change.</details>
2. Why didn't Part 1's encode need this?
   <details><summary>Answer</summary>It doesn't; it was fine at vocab 512 on small texts. But one full scan per merge over the whole text grows with vocab × text length, which Part 3's 4,096 vocab and 100M-character corpus make painful.</details>

#### Further reading

- [openai/tiktoken](https://github.com/openai/tiktoken): OpenAI's production BPE library. In the README's "Extending tiktoken" example, an encoding is defined by a split pattern (`pat_str`) plus ranked merges (`mergeable_ranks`): the same two pieces as Part 3. README ~5 min.

---

## Running the benchmarks

No benchmark was re-run for this guide: another job was using the machine. The outputs below are the owner's recorded runs. Our own small runs reproduced the fixed numbers (2,346 tokens at vocab 384, 1,882 at 512).

### `make benchmark` (Part 1)

From the Part 1 post:

```
corpus: 4,644 chars / 4,646 bytes
vocab= 256  merges=  0  tokens= 4,646  ratio=100.00%  bytes/token=1.00  train=0.00s  encode=0.000s
vocab= 384  merges=128  tokens= 2,346  ratio=50.50%  bytes/token=1.98  train=0.10s  encode=0.041s
vocab= 512  merges=256  tokens= 1,882  ratio=40.51%  bytes/token=2.47  train=0.18s  encode=0.070s
```

- **merges, tokens, ratio, bytes/token** are fixed: the same on every machine. 4,644 characters but 4,646 bytes: the corpus's one em dash (`—`) takes 3 bytes.
- **train, encode** depend on the machine. Compare ratios.
- The first 128 merges save 2,300 tokens, the next 128 only 464: common pairs are found first.

**What this tells you:** BPE is compression, and each extra merge buys less than the one before.

### `make compare` (Part 2)

From the Part 2 post (corpus × 30, 139,380 bytes; best of repeated runs):

```
v1 (frozen) : train 2.448s
v2 (current): train 1.705s     speedup 1.44x
v1 (frozen) : decode[30000 tokens] 0.124s
v2 (current): decode[30000 tokens] 0.010s     speedup 12.53x
```

It refuses to time anything unless v1 and v2 produce identical merges and encodings. `part2/RESULTS.md` records an earlier run (train 1.01×, before incremental counts; encode 0.99×, unchanged code).

**What this tells you:** the big wins came from deleting repeated work (decode's searches, train's recounting), not from the operation that looked slow.

### `part3/compare_tokenizers.py` (Part 3)

Needs Sprint 3's 100M-character WikiText-103 file and takes minutes; recorded results from the README's Part 3 row:

| tokenizer | bytes/token | merges ending in a space |
|---|---|---|
| Part 1 @ 512 | 2.05 | 126 |
| Part 3 @ 512 | 2.05 | 0 |
| Part 3 @ 4096 | 3.41 | |

**What this tells you:** pre-splitting costs no compression at vocab 512 and removes the word-crossing tokens; a bigger vocab is what shortens sequences.

#### Questions

1. Going from vocab 512 to 4096 raises bytes/token from 2.05 to 3.41. How much shorter does a text get, and what does it cost the model?
   <details><summary>Answer</summary>3.41 / 2.05 = 1.66× fewer tokens. The embedding and output tables grow 8× in rows (512 → 4096), and rare tokens get fewer training examples each.</details>
2. On the small corpus, Part 3 at vocab 512 makes 1,899 tokens vs Part 1's 1,882. Why can it be slightly worse?
   <details><summary>Answer</summary>Part 3 can't learn word-crossing merges like `'e '` or `', '` that Part 1 uses. On WikiText-103 the two tie at 2.05; on 4.6 KB the restriction costs 17 tokens.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `get_stats` / `merge_pair`

| Step | Purpose | Without it |
|---|---|---|
| `zip(ids, ids[1:])` | every neighbour pair | `range(len(ids))` reads past the end |
| `i += 2` after a match | consume both ids | `[99, 2, 99, 2, 1]` instead of `[99, 99, 1]` |
| build `out` | new list | input mutated |

### `train`

| Step | Purpose | Without it |
|---|---|---|
| `vocab_size < 256` check | base vocab is 256 | test expects `ValueError` |
| `self.merges = {}` | fresh merges on retrain | v1: two merges with id 256 |
| recount each round | see pairs of new ids | `"aaaa"` → `[256, 256]`, not `[257]` |
| `max(..., key=stats.get)` | top pair, earliest on ties | |
| `min_frequency` break | don't memorise one-offs | |

### `encode` / `decode`

| Step | Purpose | Without it |
|---|---|---|
| merges in learned order | later merges use earlier ids | reverse order: `[256, 256]` |
| recursive `expand` | every id down to bytes | one pass: `ValueError: bytes must be in range(0, 256)` |
| join, then decode | whole characters | `UnicodeDecodeError` on `195` alone |

### Part 2 `train` / `decode`

| Step | Purpose | Without it |
|---|---|---|
| id → bytes table | one lookup per token | v1: 0.124 s vs 0.010 s per 30k tokens |
| neighbours from `out` | correct counts | `a b a b`: `{(N,a): 1, (b,a): -1, (b,N): 1}` |
| `pick_pair` tie scan | v1's tie rule | 16 equivalence failures |

### `pre_tokenize`

| Step | Purpose | Without it |
|---|---|---|
| `[^\W\d_]` | letters only | (`\w`: letters, digits, `_` glued; tests pass) |
| `_` in the punctuation class | lossless | `test_lossless` fails |
| ` ?` prefix | leading space joins the word | 6 of 9 tests fail |
| `\s+(?!\S)` | last space joins the next word | 2 tests fail |

### `train_from_counts` / `_encode_chunk`

| Step | Purpose | Without it |
|---|---|---|
| pairs per chunk | no cross-chunk merges | `(98, 99)` between `"ab"` and `"cd"` |
| `-count, pair` key | smallest pair on ties | `(99, 100)` beats `(97, 98)` |
| lowest merge id first | same as slow encode | leftmost: `[257, 99]` vs `[97, 256]` |

---

## Notes on the scaffold (for the maintainer)

- **No bugs found in `src/`.** The owner's incremental `train` matched the frozen v1's merges on 3,000 random short strings (alphabets like `ab`, `é a`, `xyz `, `min_frequency` 1–3): 0 mismatches.
- **The verifier can't check Part 2 code.** `part2/test_equivalence.py` and `compare.py` load `src/tokenizer.py` by file path, so patching `src.tokenizer` doesn't reach them. Step 5's code was checked with a separate script that points `test_equivalence.v2` at the patched module: 8 equivalence + 15 Part 1 tests OK, and 0 mismatches on the same 3,000-string fuzz.
- **Verifier command needs Part 3 on the path.** `part3/test_regex_tokenizer.py` imports `regex_tokenizer` as a top-level module, so the guide was verified with `PYTHONPATH=part3` and `--tests tests.test_tokenizer test_regex_tokenizer`.
- **Part 1 tests don't pin the tie rule.** `test_training_is_deterministic` only checks two runs agree; any deterministic rule passes. Ties decide 93 of the first 128 rounds on the corpus, so Part 2's equivalence tests are what pin it.
- **`\w` as "letter" passes all of `Test1PreTokenize`.** ` ?\w+` puts `"abc123 x_1"` into `['abc123', ' x_1']`. Only the "forgot `_`" mistake is caught (by `test_lossless`). A test like `pre_tokenize("abc123") == ["abc", "123"]` would close it.
- **`compare_tokenizers.py` reaches into a private method** (`tok._BPETokenizer__decode_single`). It works with the owner's `src/`, but any decode rewrite (including this guide's) breaks it.
- **The frozen v1 doesn't reset `merges` on retrain:** `train("aaaaaaaa", 258)` then `train("bbbbbbbb", 258)` leaves `{(97, 97): 256, (256, 256): 257, (98, 98): 256}`, two merges with id 256. Harmless for the equivalence tests (fresh objects), but worth knowing.
- **`part2/RESULTS.md` is stale:** machine and date are blank, and train shows 1.01× (before target 3). The post reports 1.44×. `TARGET3_PLAIN.md` says decode is "about 20×" faster; the recorded runs say 12.5–12.6×.
- **Stray files:** `sprint-01-bpe-tokenizer/test.py` (a v1-vs-current scratch script) and `src/test.md` (debug output of pair counts) aren't part of the scaffold.
- The README's "15 tests" (Part 1) and "34 tests" (Part 3) are right.

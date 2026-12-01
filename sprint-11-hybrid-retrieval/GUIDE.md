# Sprint 11 guide: what each function takes and returns

One input → output example per function, taken from the tests. The BM25
tests use these three documents:

```python
DOCS = {
    0: "the cat sat on the mat",                      # 6 terms
    1: "the dog chased the cat around the garden",    # 8 terms
    2: "stock markets fell sharply on monday",        # 6 terms
}
```

## The big picture

RAG means "retrieve some passages, then let the model answer from them".
The model can only be as good as what retrieval hands it. There are two
kinds of retrieval:

| | Lexical: **BM25** | Dense: **embeddings** |
|---|---|---|
| Matches | the same words | the same meaning |
| Good at | names, codes, numbers ("Valkyria Chronicles III") | synonyms ("car" ≈ "auto") |
| Bad at | synonyms | rare exact terms |

**Hybrid** runs both and merges the two ranked lists with Reciprocal Rank
Fusion (RRF).

```
query ──► BM25 ──► [0, 1, ...]  ─┐
      └─► dense ─► [2, 0, ...]  ─┴─► rrf ──► [0, 2, 1, ...]  top k
```

---

## Step 1: BM25

### `tokenize(text)`

```python
tokenize("The Cat's 3 lives, (2024)!")   # -> ["the", "cat", "s", "3", "lives", "2024"]
```

`WORD.findall(text.lower())`. `WORD` is the regex defined at the top of the file.

### `InvertedIndex.add(doc_id, text)`

An **inverted index** maps word → documents (the opposite of document → words).

```python
ix.postings["the"]     # -> {0: 2, 1: 3}            term -> {doc_id: times it appears}
ix.doc_len             # -> {0: 6, 1: 8, 2: 6}      doc_id -> number of terms
```

Tokenize, count each term with `Counter`, then for each term write
`self.postings[term][doc_id] = count`. Store `len(terms)` in `doc_len`.

### `idf(term)`: how rare a word is

```
idf = ln(1 + (N - df + 0.5) / (df + 0.5))       N = docs (3),  df = docs containing the term

idf("cat")    = ln(1 + (3 - 2 + 0.5) / (2 + 0.5))     # in 2 docs: low
idf("stock")  = ln(1 + (3 - 1 + 0.5) / (1 + 0.5))     # in 1 doc: higher
idf("unseen") > idf("stock")                          # in 0 docs: highest, still finite
```

`df = len(self.postings.get(term, {}))`.

### `bm25_scores(query)` → `{doc_id: score}`

For each query term t, and each doc d containing it:

```
score[d] += idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
            ─┬──    ─┬────────────   ─┬───────────────────────────────────────
         rare words  more matches      a long doc's matches count for less
         count more  help, but level off
```

with `k1 = 1.5`, `b = 0.75`, `tf = postings[t][d]` and
`avg_len = mean(doc_len.values())`.

```python
ix.bm25_scores("mat")     # {0: idf("mat") * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 6 / 6.667))}
ix.bm25_scores("cat")     # keys {0, 1}  (only docs containing "cat")
ix.bm25_scores("zebra")   # {}
ix.bm25_scores("")        # {}
```

**Only walk `self.postings[t]` for the query's terms.** Never loop over every
document; skipping them is the point of an inverted index. A repeated query
term counts again.

### `search(query, k)`: top k doc ids

Sort `bm25_scores(query)` by score (high first), break ties by smaller id,
and return the first k ids.

```python
ix.search("cat")           # -> [0, 1]   same tf, but doc 0 is shorter
ix.search("the markets")   # -> [2, ...] the rare "markets" beats the common "the"
```

The sort key `(-score, doc_id)` does both at once.

---

## Step 2: SIF embeddings (the dense side)

**SIF** (smooth inverse frequency) makes a sentence vector from token vectors
with no training:

```
v(text) = weighted mean of E[token] over the text's tokens        E: (vocab, dim), e.g. GPT-2's wte
weight(token) = a / (a + p(token))     p = how often the token appears in the corpus
                                       common tokens ("the") get small weights
then remove the direction every text shares, and normalize
```

The test setup: a 5-word vocab, `dim = 4`.

```python
vocab = {"cat": 0, "dog": 1, "car": 2, "auto": 3, "the": 4}
E = [[1.0, 0.1, 0.0, 0.5],    # cat
     [0.9, 0.2, 0.0, 0.5],    # dog   near cat
     [0.0, 0.1, 1.0, 0.5],    # car
     [0.1, 0.0, 0.9, 0.5],    # auto  near car
     [0.3, 0.3, 0.3, 3.0]]    # the   frequent, mostly the "shared direction"
texts = ["the cat", "the dog", "the car", "the auto", "the the cat"]
```

Already written: `__init__`, `_raw(text)` (the weighted mean, using
`self.weights`) and `embed(text)` (`_finish(_raw(text))`).

### `fit(texts)` → `(n, dim)` embeddings

1. Count every token id over all texts and turn the counts into frequencies:
   `p = count / total`. Tokens never seen get `p = 0`.
2. `self.weights = a / (a + p)`, an array with **one entry per vocab id**
   (length `E.shape[0]`). Unseen tokens get weight 1.
3. `V = np.stack([self._raw(t) for t in texts])`, shape `(n, dim)`.
   `self.pc = np.linalg.svd(V, full_matrices=False)[2][0]`, shape `(dim,)`:
   the direction most texts share. Don't subtract the mean first.
4. Return `np.stack([self._finish(v) for v in V])`.

### `_finish(v)`: remove the shared direction, normalize

```
v = v - (v @ pc) * pc       subtract v's component along pc
return v / |v|              a zero vector stays zero
```

What the tests check:
- `V.shape == (5, 4)`, and every row has length 1.
- `weights[4]` ("the", 6 times) < `weights[0]` ("cat", twice), and
  `weights[1] == weights[2]` (same count).
- `V @ pc ≈ 0`: the shared direction is gone.
- `sim("the car", "the auto") > sim("the car", "the cat")`: meaning, not spelling.
- `embed("zebra")` is all zeros (no known tokens).

---

## Step 3: fusion

### `rrf(rankings, k=60, weights=None)`

Each list votes `w / (k + rank)` for each id, with rank starting at **1**.
Add up the votes and sort high to low (ties: smaller id first).

```python
rrf([[1, 2, 3], [3, 1]], k=60)
#   id 1: 1/61 (1st in list A) + 1/62 (2nd in list B) = 0.03252
#   id 3: 1/63 (3rd in A)      + 1/61 (1st in B)      = 0.03227
#   id 2: 1/62 (2nd in A)                             = 0.01613
# -> [1, 3, 2]

rrf([[1, 2], [2, 1]], weights=[3.0, 1.0])[0]   # -> 1   (list A's vote counts 3x)
rrf([[1, 2], [2, 1]], weights=[1.0, 3.0])[0]   # -> 2
rrf([[5], [4]])                                # -> [4, 5]   tie, so smaller id first
```

Only ranks are used, never raw scores. BM25 scores (around 0–10) and cosine
similarities (−1 to 1) aren't comparable, but ranks are.

### `hybrid_search(index, dense_search, query, k, depth, bm25_weight)`

```python
lexical = index.search(query, depth)               # BM25 top `depth`
dense   = dense_search(query, depth)               # dense top `depth` (a function you're given)
return rrf([lexical, dense], weights=[bm25_weight, 1.0])[:k]
```

The test: BM25 for "cat" gives `[0, 1]`, and the fake dense search gives
`[2, 0, 1]`. Fused, the top 3 are `{0, 1, 2}`, with 0 first (BM25 #1 and dense #2).

---

## Step 4: metrics

### `recall_at_k(found, relevant, k)`

```python
recall_at_k([1, 2, 3, 4], [2, 9], 3)   # -> 0.5   top 3 = [1, 2, 3]; found 2 of {2, 9}
recall_at_k([1, 2, 3, 9], [2, 9], 3)   # -> 0.5   9 is 4th, past k
```

`len(set(found[:k]) & set(relevant)) / len(relevant)`.

### `mrr(found, relevant)`: mean reciprocal rank (for one query)

```python
mrr([5, 6, 7], [7])   # -> 1/3   first relevant result is at rank 3
mrr([5, 6], [7])      # -> 0.0   none found
```

---

## Try it

```bash
make test
make eval                # BM25 vs dense vs hybrid on WikiText sections
make eval-hard           # queries are section headings only
make rag Q="When was Valkyria Chronicles III released?"
```

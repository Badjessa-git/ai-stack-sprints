# Sprint 11 guide: hybrid retrieval and RAG, built from first principles

Retrieval-augmented generation (RAG) means: find the passages that answer a question, paste them into the prompt, and let the model answer from them. The model can only be as right as what retrieval hands it, so RAG is mostly a search problem. This sprint builds the search two ways, keyword (BM25) and meaning (SIF embeddings), fuses them, measures them honestly, and then runs RAG end to end against your own Sprint 8 server.

Every number here comes from running the guide's code (Python 3.12.13, NumPy 2.5.5 from the repo's `.venv`, Apple M4 Pro, the WikiText file from Sprint 3 and GPT-2's token table from Sprint 4). Recall and MRR are fixed by the data; timings were measured while a training run was using the machine, so treat them as rough. The code under "The fix" passes all 18 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1: BM25](#step-1-keyword-search-with-bm25) · [Step 2: SIF](#step-2-meaning-without-training-sif-embeddings) · [Step 3: fusion](#step-3-fusing-two-rankings-with-rrf) · [Step 4: metrics](#step-4-grading-a-ranking) · [Step 5: RAG](#step-5-rag-end-to-end) · [Benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Maintainer notes](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **document**, **corpus** | One searchable text / all of them. Here a document is one Wikipedia paragraph. | 10,976 paragraphs from 500 articles |
| **term**, **token** | A word as the keyword index sees it (lowercase letters/digits) / a GPT-2 sub-word id. | term `"valkyria"`; tokens `[569, 18354, 7496]` |
| **tf** (term frequency) | How many times a term appears in one document. | `"the"` in doc 1: 3 |
| **df** (document frequency) | How many documents contain the term at least once. | `"cat"`: 2 of 3 docs |
| **idf** | A term's weight from its rarity: high for rare terms, near 0 for terms in every document. | `"the"` on WikiText: 0.010; `"valkyria"`: 6.33 |
| **posting list**, **inverted index** | For one term, `{doc_id: tf}` / the dict of all of them: term → documents. | `postings["the"] = {0: 2, 1: 3}` |
| **BM25** | The standard keyword score: idf × a saturating tf, corrected for document length. | |
| **embedding**, **dense search** | A text turned into a vector / ranking documents by cosine similarity to the query's vector (Sprint 10). | |
| **SIF** | Smooth Inverse Frequency: a weighted average of token vectors, minus a shared direction. | |
| **principal component** (pc) | The single direction along which a set of vectors varies most (here: which they all share). | |
| **rank** | A result's position, starting at 1. | |
| **RRF** | Reciprocal Rank Fusion: merge rankings by summing `1 / (k + rank)`. | |
| **recall@k**, **MRR** | Share of the relevant documents found in the top k / 1 ÷ rank of the first relevant one, averaged over queries. | found 1 of 2 → 0.5; first hit at rank 3 → 0.333 |

---

## The big picture

**The problem.** We ask "What kind of game is Valkyria Chronicles III?". The answer is in paragraph 0 of the corpus: "...is a tactical role-playing video game developed by Sega and Media.Vision". `rag.py` pastes the top 2 paragraphs into the prompt. BM25 ranks paragraph 0 **third**. So the model never sees the answer, and the README's run shows SmolLM-135M inventing one: "a 2012 American action role-playing game (RPG) created by Nintendo". One rank decided the answer.

The benchmark: 10,976 paragraphs, 2,008 queries of the form "<article> <section heading>" (e.g. "Valkyria Chronicles III Gameplay"), and a query's relevant documents are its section's paragraphs.

```
                       ┌─► BM25 (Step 1) ─► [9, 13, 0, 2, 17, ...]  ─┐
 "What kind of game    │    term → {doc: tf}                         │
  is Valkyria ...?" ───┤                                             ├─► RRF (Step 3) ─► top k ─► prompt ─► LLM (Step 5)
                       │                                             │    1/(60+rank)       (2 paragraphs)   Sprint 8 server
                       └─► dense (Step 2) ─► [9, 13, 18, 2, 17, ...] ─┘
                            SIF vector, cosine (Sprint 10)

                                graded by recall@10 and MRR (Step 4)
```

| Step | Functions | Tests |
|---|---|---|
| 1 | `tokenize`, `InvertedIndex.add`, `idf`, `bm25_scores`, `search` | `TestBM25` (7) |
| 2 | `SIFEmbedder.fit`, `_finish` | `TestSIF` (5) |
| 3 | `rrf`, `hybrid_search` | `TestFusion` (4) |
| 4 | `recall_at_k`, `mrr` | `TestMetrics` (2) |
| 5 | `make eval`, `make eval-hard`, `make rag` | (none) |

Everything is in `src/retrieval.py`. The scaffold already gives `SIFEmbedder.__init__`, `_raw` and `embed`, plus the benchmark loader `src/data.py`.

---

## Step 1: keyword search with BM25

### `tokenize` / `InvertedIndex.add` / `idf` / `bm25_scores` / `search`

> **The big idea:** score each document by the query's words, where rare words count more, repeats help less and less, and long documents don't win just by being long; an inverted index lets us touch only the documents that contain a query word.

**Before you start:** the [glossary](#glossary) for tf, df, idf and posting list. The tests use three documents:

```
 0: "the cat sat on the mat"                    6 terms
 1: "the dog chased the cat around the garden"  8 terms     average length 20/3 = 6.667
 2: "stock markets fell sharply on monday"      6 terms
```

#### The problem

Two separate problems. **Speed:** a query must not read every document. Flip the storage around, from document → words to word → documents, and a query only reads the lists of its own words:

```
 forward (doc → terms)               inverted (term → {doc_id: tf})
 0: the cat sat on the mat           the     → {0: 2, 1: 3}
 1: the dog chased the cat ...       cat     → {0: 1, 1: 1}
 2: stock markets fell ...           on      → {0: 1, 2: 1}
                                     markets → {2: 1}       ... 14 terms in all
```

On WikiText, "Valkyria Chronicles III Gameplay" touches 201 of 10,976 paragraphs.

**Quality:** which documents matching the words are best?

#### The obvious attempt

Count how many times the query's words appear:

```python
# not-solution: score = number of query-word occurrences
def count_scores(ix, query):
    s = Counter()
    for t in tokenize(query):
        for d, tf in ix.postings.get(t, {}).items():
            s[d] += tf
    return dict(s)
```

For "the markets" this gives `{1: 3, 0: 2, 2: 1}`: doc 1 wins because it says "the" three times, and the only document about markets comes last. `test_rare_term_beats_common` fails with `AssertionError: 1 != 2`. On the real benchmark, counting gets recall@10 0.193.

Three fixes, each measured on the 2,008 real queries:

| Scoring | recall@10 | MRR | What it fixes |
|---|---:|---:|---|
| count of query words | 0.193 | 0.180 | |
| tf × idf | 0.352 | 0.305 | rare words count more |
| BM25 with `b = 0` (saturating tf, no length) | 0.448 | 0.384 | the 13th "of" adds almost nothing |
| BM25, `k1 = 1.5, b = 0.75` | **0.458** | 0.371 | long paragraphs penalized |

Each line is a piece of the BM25 formula. Rarity and saturation give the big gains here; length normalization adds a little recall.

#### The fix: `tokenize` and `add`

```python
# module level
def tokenize(text):
    return WORD.findall(text.lower())
```

```python
# inside class InvertedIndex
def add(self, doc_id, text):
    terms = tokenize(text)
    for term, tf in Counter(terms).items():
        self.postings[term][doc_id] = tf
    self.doc_len[doc_id] = len(terms)
```

1. **`WORD.findall(text.lower())`.** `WORD` is `[a-z0-9]+`: every run of letters or digits is a term. `text.split()` keeps punctuation and case: `['the', "cat's", '3', 'lives,', '(2024)!']`, so "lives," would never match a query for "lives". The test fails with `Lists differ`.
2. **Lower-case first.** The regex has no `A-Z`, so without `.lower()` "The" would lose its "T" and become "he".
3. **`Counter(terms)`** counts each term once per document; we store the count, not just "present". Storing 1 (a set) gives `{0: 1, 1: 1}` for "the", and `test_postings` fails.
4. **`doc_len` counts every term,** repeats included: BM25 needs the real length.

#### The fix: `idf`

```python
# inside class InvertedIndex
def idf(self, term):
    N = len(self.doc_len)
    df = len(self.postings.get(term, {}))
    return math.log(1 + (N - df + 0.5) / (df + 0.5))
```

The textbook BM25 idf is `ln((N - df + 0.5) / (df + 0.5))`. It goes **negative** for a term in more than half the documents: "cat" (2 of 3) gets −0.511. A negative weight means matching the word *lowers* a score, so the longer doc 1 beats doc 0 on "cat", and `test_shorter_doc_wins_on_equal_tf` fails with `Lists differ: [1, 0] != [0, 1]`. Lucene's `1 +` inside the log keeps it positive: "cat" 0.470, "stock" 0.981, "unseen" 2.079. On WikiText, "the" is in 10,866 of 10,976 paragraphs and gets 0.010: almost no say, but never a penalty.

`self.postings.get(term, {})`, not `self.postings[term]`: see note 2 below.

#### The fix: `bm25_scores` and `search`

```python
# inside class InvertedIndex
def bm25_scores(self, query):
    if not self.doc_len:
        return {}
    avg_len = sum(self.doc_len.values()) / len(self.doc_len)
    scores = defaultdict(float)
    for t in tokenize(query):
        docs = self.postings.get(t)
        if not docs:
            continue
        w = self.idf(t)
        for d, tf in docs.items():
            norm = 1 - self.b + self.b * self.doc_len[d] / avg_len
            scores[d] += w * tf * (self.k1 + 1) / (tf + self.k1 * norm)
    return dict(scores)


def search(self, query, k=10):
    scores = self.bm25_scores(query)
    return sorted(scores, key=lambda d: (-scores[d], d))[:k]
```

```
 score(d) += idf(t) ×  tf × (k1 + 1)  / ( tf + k1 × (1 - b + b × len(d) / avg_len) )
             ──┬───   ──────────────────┬─────────────────   ─────────┬────────────
          rare words    repeats help, but level off:         > 1 for long docs, < 1 for short
          count more    tf = 1, 2, 5, 10, 20 → 1.00, 1.43, 1.92, 2.17, 2.33  (k1 = 1.5, average length)
```

1. **Walk only the posting lists of the query's terms.** That is the whole point of the index. On 100 real queries: 1.1–1.6 ms per query this way, 8.7 ms scanning every document's word counts (measured while another job was running). The gap is only ~5× because "of" and "the" have posting lists almost as long as the corpus; real engines skip such words or stop early.
2. **`self.postings.get(t)`, not `self.postings[t]`.** `postings` is a `defaultdict(dict)`, and *reading* a missing key inserts it. Scoring "zebra unicorn" with `[]` grows the toy index from 14 to 16 terms. Nothing fails at once; the index just fills with junk from every query.
3. **`tf * (k1 + 1) / (tf + k1 * norm)`** is the saturation curve above: the 13th "of" in a long paragraph adds almost nothing. That alone took recall from 0.352 to 0.448.
4. **`norm`** is 0.925 for the 6-term docs and 1.15 for the 8-term doc. Same tf for "cat", so doc 0 scores 0.492 and doc 1 0.431: shorter wins.
5. **`(-scores[d], d)`**: best score first, ties by smaller id. Sorting by score alone ascends: `search("the markets")[0]` is 0, not 2.

A repeated query term counts again (the loop runs once per occurrence). `avg_len` is recomputed per query, about 0.03 ms on 10,976 documents.

> **Remember:** an inverted index maps term → `{doc: tf}`, so a query only reads its own words' lists. BM25 = idf (rarity) × a saturating tf, with long documents' tf counted for less. Use `.get` on the `defaultdict`, and sort by `(-score, id)`.

#### Trace it

The three test docs. idf("the") = idf("cat") = 0.470, idf("markets") = 0.981; `norm` = 0.925, 1.15, 0.925.

| | value |
|---|---|
| 1. `tokenize("Cat-flap, 2x!")` | ? |
| 2. `postings["on"]` | ? |
| 3. BM25 of doc 1 for "the" (tf = 3) | ? |
| 4. `bm25_scores("the markets")` | ? |
| 5. `search("the markets", 2)` | ? |

<details><summary>Answers</summary>

1. `['cat', 'flap', '2x']`
2. `{0: 1, 2: 1}`
3. 0.470 × 3 × 2.5 / (3 + 1.5 × 1.15) = 0.746
4. `{0: 0.694, 1: 0.746, 2: 1.027}`: doc 2 gets only "markets", but at idf 0.981
5. `[2, 1]`

</details>

#### Questions

1. Why does `idf("unseen")` need to be finite, when no document contains the word?
2. With `b = 0` (no length correction), which test fails?
3. Why is "Valkyria Chronicles III" an easy query for BM25 and "Gameplay" alone a hard one?

<details><summary>Answers</summary>

1. `bm25_scores` skips it anyway, but `idf` is a public method; the test checks it is the largest value (2.079), which is what "rarer = heavier" predicts at df = 0.
2. `test_score_by_hand`, whose expected value uses `b = 0.75`. The test named for length, `test_shorter_doc_wins_on_equal_tf`, still passes: both docs score 0.470 for "cat", and the id tie-break happens to put the shorter doc 0 first.
3. "valkyria" is in 19 paragraphs (idf 6.33), all in the right article. "gameplay" is in 44 paragraphs across many games. Headings-only queries drop BM25's recall@10 from 0.458 to 0.106.

</details>

#### Further reading

- [Okapi BM25 (Wikipedia)](https://en.wikipedia.org/wiki/Okapi_BM25): the formula with `k1`, `b` and the `1 +` idf used here. 10 minutes.
- [Practical BM25, part 2 (Elastic)](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables): idf, `k1` and `b` explained with worked examples. 10 minutes.
- [Inverted index (Wikipedia)](https://en.wikipedia.org/wiki/Inverted_index): forward vs inverted index, and why search engines use the latter. 5 minutes.

---

## Step 2: meaning without training, SIF embeddings

### `SIFEmbedder.fit` / `SIFEmbedder._finish`

> **The big idea:** average a text's token vectors, but weight common tokens down and then remove the one direction every text shares; what is left is mostly what the text is about.

**Before you start:** Sprint 4's `wte` (one 768-number row per GPT-2 token) and Sprint 10's cosine search. `_raw(text)` is given: the weighted mean of `E[token]` using `self.weights`.

#### The problem

BM25 cannot match "car" with "auto". Token vectors can: GPT-2 learned similar rows for similar tokens. The test's tiny table:

```
            dim0  dim1  dim2  dim3
 cat   0  [ 1.0,  0.1,  0.0,  0.5 ]
 dog   1  [ 0.9,  0.2,  0.0,  0.5 ]   near cat
 car   2  [ 0.0,  0.1,  1.0,  0.5 ]
 auto  3  [ 0.1,  0.0,  0.9,  0.5 ]   near car
 the   4  [ 0.3,  0.3,  0.3,  3.0 ]   frequent; points along dim3, which every row shares
 corpus: "the cat", "the dog", "the car", "the auto", "the the cat"
```

#### The obvious attempt

Average the token vectors and normalize:

```python
# not-solution: plain mean
def plain(text):
    v = E[encode(text)].mean(axis=0)
    return v / np.linalg.norm(v)
```

| | car·auto | car·cat | cat·dog |
|---|---:|---:|---:|
| plain mean | 0.999 | 0.930 | 0.999 |

Everything is similar to everything. "the" is half of each text and has the longest vector, so every average points along dim3: `plain("the car") = [0.08, 0.106, 0.345, 0.929]`. On WikiText it is worse: the average cosine between two paragraphs is 0.948, and plain-mean search gets recall@10 **0.113**. Stop words and punctuation dominate every average.

#### The fix

```python
# inside class SIFEmbedder
def fit(self, texts):
    counts = Counter()
    for t in texts:
        counts.update(self.encode(t))
    total = sum(counts.values())
    p = np.zeros(len(self.E))
    for i, c in counts.items():
        p[i] = c / total
    self.weights = (self.a / (self.a + p)).astype(np.float32)
    V = np.stack([self._raw(t) for t in texts])
    self.pc = np.linalg.svd(V, full_matrices=False)[2][0]
    return np.stack([self._finish(v) for v in V])


def _finish(self, v):
    v = v - (v @ self.pc) * self.pc
    n = np.linalg.norm(v)
    return v / n if n > 0 else v
```

1. **`p[i] = c / total`, `weight = a / (a + p)`.** A token's share of all tokens. On the toy corpus (11 tokens, `a = 0.1`): "the" (6) gets 0.155, "cat" (2) 0.355, the rest (1 each) 0.524. On WikiText (1,655,746 tokens, `a = 0.001`): " the" (5.1% of tokens) gets 0.019, "," 0.022, " game" 0.552, and the three tokens of " Valkyria" 0.74, 0.97, 0.95. The weights alone take real recall@10 from 0.113 to **0.300**.
2. **An array over the whole vocabulary,** zeros for unseen tokens. A token that never appears in the corpus gets `p = 0`, weight 1, so a query word the corpus never used still counts. A dict of seen tokens passes the tests but raises `KeyError` in `_raw` on the first query with a new token.
3. **`np.linalg.svd(V, full_matrices=False)[2][0]`.** `V` is `(n, dim)`; SVD returns `U (n, k)`, `S (k,)`, `Vh (k, dim)`. The rows of `Vh` are directions in embedding space, most important first, so `[2][0]` is the `(dim,)` direction the texts share most. On the toy: `pc = [-0.331, -0.115, -0.318, -0.881]`, mostly dim3. **No centering:** subtracting the mean first finds the direction texts *differ* most (here cat vs car) and removes the meaning. car·cat becomes 0.998, above car·auto 0.997, and `test_meaning_not_spelling` fails.
4. **`v - (v @ pc) * pc`.** `v @ pc` is how far `v` goes along `pc`; subtracting that much of `pc` leaves the part at right angles to it. Without it, `test_common_direction_removed` fails: `V @ pc` is about −0.93 for every text.
5. **`if n > 0`.** A text with no known tokens ("zebra") has a zero vector; 0/0 gives `[nan, nan, nan, nan]` and `test_empty_text` fails.

The three versions on the toy corpus:

```
                     car·auto   car·cat   cat·dog
 plain mean            0.999     0.930     0.999      all alike
 + SIF weights         0.996     0.732     0.996      "the" quieter
 + remove pc           0.986    -0.998     0.978      cars vs animals pulled apart
```

On WikiText, removing the pc brings the average cosine between paragraphs from 0.904 to 0.004, but recall@10 stays at 0.300 (MRR 0.273 → 0.269). Here the weights do the work.

> **Remember:** SIF = weighted mean (weight `a / (a + p)`, so frequent tokens fade), then remove the uncentered first principal component, then normalize, keeping zero vectors zero. The weights must cover the whole vocabulary.

#### Trace it

Toy weights: the 0.155, car 0.524.

| | value |
|---|---|
| 1. `p` for "the" | ? |
| 2. `_raw("the car")` = (0.155·E[the] + 0.524·E[car]) / 2 | ? |
| 3. `self.weights.shape` | ? |
| 4. `embed("zebra")` | ? |

<details><summary>Answers</summary>

1. 6 / 11 = 0.545
2. `[0.023, 0.049, 0.285, 0.363]`: the dim3 part is now not much larger than car's dim2
3. `(5,)`: one weight per vocabulary id
4. `[0, 0, 0, 0]`

</details>

#### Questions

1. Why is `pc` fitted on the corpus and then used, unchanged, on every query?
2. Why does SIF do worst on short queries?
3. Dense search found something for 78 queries where BM25 found nothing in its top 10. What kind of query would you expect those to be?

<details><summary>Answers</summary>

1. Query and documents must live in the same space; removing a different direction from the query would make its cosines with the documents meaningless.
2. A 4-token query is an average of 4 vectors; one off-topic token moves it a lot, and there is no repetition to reinforce the topic.
3. Ones where the section's paragraphs don't repeat the heading's words, e.g. "Tina Fey Early life": BM25's top 3 included other articles that mention Tina Fey.

</details>

#### Further reading

- [PrincetonML/SIF (GitHub)](https://github.com/PrincetonML/SIF): the authors' code for "A Simple but Tough-to-Beat Baseline for Sentence Embeddings" (Arora et al., 2017), with the paper link. 10 minutes.
- [`numpy.linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html): `full_matrices` and the `U, S, Vh` order. 5 minutes.
- [Principal component analysis (Wikipedia)](https://en.wikipedia.org/wiki/Principal_component_analysis): the "Overview" section; first component = direction of most variance, computed by SVD. 15 minutes.

---

## Step 3: fusing two rankings with RRF

### `rrf` / `hybrid_search`

> **The big idea:** BM25 scores and cosines are on different scales, so we fuse **ranks** instead: each list gives every document `w / (k + rank)`, and we add the votes.

**Before you start:** [rank](#glossary) starts at 1.

#### The problem

BM25 and dense search succeed on different queries. Counting a query as "hit" if anything relevant is in the top 10: BM25 hits 1,592 of 2,008, dense 1,180, both 1,102; 78 only dense, 490 only BM25. We want one ranking that keeps both.

#### The obvious attempt

Add the scores. For "Valkyria Chronicles III Gameplay", the top BM25 scores are 31.9, 30.8, 30.7; the top cosines are 0.68, 0.62, 0.61. A cosine can never move a document past a BM25 gap bigger than 1, so the sum *is* BM25: recall@10 0.459, against BM25's 0.458. Nothing was fused. Rescaling (e.g. to 0..1) depends on each query's score spread, which is fragile.

#### The fix

```python
# module level
def rrf(rankings, k=60, weights=None):
    if weights is None:
        weights = [1.0] * len(rankings)
    score = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, d in enumerate(ranking, start=1):
            score[d] += w / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def hybrid_search(index, dense_search, query, k=10, depth=50, bm25_weight=1.0):
    lexical = index.search(query, depth)
    dense = dense_search(query, depth)
    return rrf([lexical, dense], weights=[bm25_weight, 1.0])[:k]
```

```
 rrf([[1, 2, 3], [3, 1]], k=60)
              list A        list B        total
   id 1     1/61 (#1)  +  1/62 (#2)  =  0.03252   ← in both lists, near the top
   id 3     1/63 (#3)  +  1/61 (#1)  =  0.03227
   id 2     1/62 (#2)                =  0.01613   ← one list only
   → [1, 3, 2]
```

1. **`enumerate(ranking, start=1)`.** Ranks from 1, as in the paper. (From 0 the tests still pass; the first place just gets a slightly bigger vote.)
2. **`k = 60`.** It flattens the curve: rank 1 gets 1/61, rank 10 gets 1/70, so being in *both* lists matters more than being first in one. The paper fixed 60 in a pilot study. On this benchmark `k = 1` scores better (recall@10 0.427 vs 0.399) because it trusts the top of each list more.
3. **Every id that appears anywhere is returned.** An id missing from a list simply gets no vote from it.
4. **`(-score[d], d)`.** `rrf([[5], [4]])` is a tie (1/61 each); without the id tie-break, dict order returns `[5, 4]` and `test_rrf_ties_by_id` fails.
5. **`depth` vs `k`.** Fuse the top 50 of each, return the top 10: a document at rank 30 in both lists (2/90 = 0.0222) beats one at rank 1 in only one (1/61 = 0.0164).

The weight is the honest dial. On the real benchmark (recall@10): BM25 alone 0.458; RRF 1:1 **0.399**; 2:1 0.425; 4:1 0.440; 8:1 0.454. Equal-weight fusion made BM25 worse. One query shows why: for "USS Atlanta (1861) Description and career as Fingal", BM25's #1 is relevant (MRR 1.0). Dense search puts paragraphs from another article at its top, and one of them, also BM25's #10, gets votes from both lists and comes first. MRR falls to 0.111. **Fusion is only as good as its weaker half**, and SIF is weak here.

> **Remember:** fuse ranks, not scores: `w / (k + rank)` per list, summed, ties by id. Being high in both lists beats being first in one. Fusion helps only when the second retriever is good enough; weight the stronger one.

#### Trace it

| Call | Result |
|---|---|
| 1. `rrf([[7, 3], [3, 5]])` | ? |
| 2. same with `weights=[2, 1]`: score of 7? of 3? | ? |
| 3. `hybrid_search` for "cat" on the test docs, dense `[2, 0, 1]`: BM25 list? fused? | ? |

<details><summary>Answers</summary>

1. `[3, 7, 5]` (3: 1/62 + 1/61 = 0.0325; 7: 0.0164; 5: 0.0161)
2. 7: 2/61 = 0.0328; 3: 2/62 + 1/61 = 0.0487. Still `[3, 7, 5]`.
3. BM25 `[0, 1]`; fused `[0, 1, 2]`: 0 is #1 and #2, 1 is #2 and #3, 2 only dense #1.

</details>

#### Questions

1. Why can RRF fuse a BM25 list with a list from a system whose scores we never see?
2. With `bm25_weight` very large, what does `hybrid_search` return?
3. When would you expect hybrid to beat both of its halves?

<details><summary>Answers</summary>

1. It reads only positions. Any system that returns an ordered list can be fused.
2. BM25's order, with dense only breaking ties and filling slots past BM25's results (8:1 is already 0.454 vs 0.458).
3. When both are strong and fail on *different* queries, e.g. BM25 plus a trained embedding model. Here dense rarely finds what BM25 misses (78 queries) and often pushes wrong documents up.

</details>

#### Further reading

- [Cormack, Clarke & Büttcher, Reciprocal Rank Fusion (SIGIR 2009, PDF)](http://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf): two pages; the formula and why k = 60. 15 minutes.

---

## Step 4: grading a ranking

### `recall_at_k` / `mrr`

> **The big idea:** recall@k asks "how many of the right documents made the top k?", MRR asks "how far down was the first right one?"; together they tell RAG whether the answer reached the prompt, and how high.

**Before you start:** Sprint 10's `recall_at_k` compared against brute force; here the "truth" is the section's paragraphs.

#### The problem and the obvious attempts

```python
# not-solution: two wrong recalls
def recall_div_k(found, relevant, k):
    return len(set(found[:k]) & set(relevant)) / k            # precision, not recall

def recall_no_cut(found, relevant, k):
    return len(set(found) & set(relevant)) / len(relevant)    # ignores k
```

`recall_div_k([1, 2, 3, 4], [2, 9], 3)` gives 0.333 (the test wants 0.5: one of the two relevant documents was found). Dividing by k measures how *clean* the list is, not how complete; RAG cares that the answer got in. `recall_no_cut([1, 2, 3, 9], [2, 9], 3)` gives 1.0; but 9 was 4th, outside the 3 slots the prompt has room for.

#### The fix

```python
# module level
def recall_at_k(found, relevant, k):
    return len(set(found[:k]) & set(relevant)) / len(relevant)


def mrr(found, relevant):
    relevant = set(relevant)
    for rank, d in enumerate(found, start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0
```

1. **`found[:k]`, then sets.** Only the first k count, and order inside them doesn't.
2. **`/ len(relevant)`.** Share of the right answers found.
3. **`mrr` returns at the first hit.** Rank 1 → 1.0, rank 3 → 0.333; nothing found → 0.0. Averaged over queries it rewards putting *one* right answer at the top, which is what a 2-paragraph prompt needs.

> **Remember:** recall@k = relevant found in the top k ÷ all relevant. MRR = 1 ÷ rank of the first relevant result, 0 if none, averaged over queries.

#### Trace it

| Call | Result |
|---|---|
| 1. `recall_at_k([4, 8, 2], [2, 9], 2)` | ? |
| 2. `recall_at_k([4, 8, 2], [2, 9], 3)` | ? |
| 3. `mrr([4, 8, 2], [2, 9])` | ? |

<details><summary>Answers</summary>

1. 0.0
2. 0.5
3. 0.333

</details>

#### Questions

1. BM25's recall@10 is 0.458 but 79% of queries have a relevant paragraph in the top 10. How can both be true?
2. Why is MRR the better number for `rag.py --top 2`?

<details><summary>Answers</summary>

1. Sections have several paragraphs (Valkyria's Gameplay has 3). Finding one of three counts as a hit but only 0.333 recall.
2. Only ranks 1 and 2 reach the prompt. MRR rewards rank 1 most and gives rank 10 little; recall@10 counts rank 10 the same as rank 1.

</details>

#### Further reading

- [Mean reciprocal rank (Wikipedia)](https://en.wikipedia.org/wiki/Mean_reciprocal_rank): definition and a three-query example. 3 minutes.
- [Evaluation measures (information retrieval), Wikipedia](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)): recall, precision@k and MAP side by side. 15 minutes.

---

## Step 5: RAG end to end

> **The big idea:** RAG fails in two places, retrieval and generation, and we debug them in that order: first check whether the answer was in the prompt.

`rag.py` builds the BM25 index over the 500 articles, takes the top `--top` paragraphs (default 2, each cut to 120 words), and sends `context + "Question: ...\nAnswer:"` to `/v1/completions` with temperature 0.

**The README's run** (SmolLM-135M on the Sprint 8 server, recorded by the owner):

> Sources: [9] Valkyria Chronicles III: Concept work ...; [13] ... was not released in the west ...
> Answer: Valkyria Chronicles III is a 2012 American action role-playing game (RPG) created by Nintendo.

**Checking retrieval** with the guide's BM25 (no server needed for this part):

| Paragraph | What it says | BM25 rank | dense rank | hybrid 1:1 rank |
|---|---|---:|---:|---:|
| 9 | concept work, development | 1 | 1 | 1 |
| 13 | not released in the west | 2 | 2 | 2 |
| **0** | "**tactical role-playing video game developed by Sega**" | **3** | 6 | 4 |

Paragraph 9 wins because it says "valkyria" and "chronicles" 10 times each; saturation limits that, but paragraph 0 says them 4 and 2 times. So the answer was one slot short of the prompt. With `--top 3`, paragraph 0 is included (the prompt grows from 209 to 318 words).

**What it tells you:** both classic failures at once. Retrieval missed the answer at `--top 2`. Generation was not grounded: a 135M base model wrote a fluent sentence that matches neither source. Fix retrieval first (more passages, better ranking), then check whether the model uses what it is given.

**Running it without the real server.** The server ports 8000–8002 may be busy. A fake `/v1/completions` server checks the whole pipeline except the model:

```python
# not-solution: a fake completions server for testing rag.py
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        words = len(body["prompt"].split())
        data = json.dumps({"model": "fake", "choices": [{"text": f" (fake: got a {words}-word prompt)"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

HTTPServer(("127.0.0.1", 8765), Fake).serve_forever()
```

```
$ python3 rag.py "What kind of game is Valkyria Chronicles III?" --server http://127.0.0.1:8765 --top 3
Sources:
  [9] Valkyria Chronicles III: Concept work for Valkyria Chronicles III began after development finished on Valkyria Chro...
  [13] Valkyria Chronicles III: Unlike its two predecessors, Valkyria Chronicles III was not released in the west. Accordi...
  [0] Valkyria Chronicles III: Senjō no Valkyria 3: Unrecorded Chronicles (Japanese: 戦場のヴァルキュリア3, lit. Valkyria of the Ba...

Answer (fake): (fake: got a 318-word prompt)
```

For the real answer, start your Sprint 8 server (`cd ../sprint-08-modern-arch && make serve`) and run `make rag`.

> **Remember:** read the sources before the answer. If the answer isn't in them, it is a retrieval problem; if it is and the model still gets it wrong, it is a generation problem.

#### Questions

1. Would hybrid search have fixed this question at `--top 2`?
2. Why does `rag.py` cut each paragraph to 120 words?
3. After `--top 3`, the model still answers wrongly. Where do you look next?

<details><summary>Answers</summary>

1. No: hybrid 1:1 puts paragraph 0 at rank 4, worse than BM25's 3.
2. To fit the small model's context and keep the prompt short; the cost is that an answer late in a long paragraph is cut off.
3. Generation: the answer is now in the prompt. Try putting the best paragraph last (nearest the question), a larger or instruction-tuned model, or a prompt that asks it to quote.

</details>

**Further reading:** [Lewis et al., Retrieval-Augmented Generation (arXiv)](https://arxiv.org/abs/2005.11401), the paper that named RAG (abstract: 2 minutes); [Retrieval-Augmented Generation (Pinecone)](https://www.pinecone.io/learn/retrieval-augmented-generation/), the ingest–retrieve–augment–generate pipeline for beginners (10 minutes).

---

## Running the benchmarks

```bash
make eval        # all four systems on "<article> <section>" queries
make eval-hard   # the same, headings-only queries
```

Both load 500 WikiText articles (10,976 paragraphs, 2,008 queries), build the BM25 index (54,213 terms), fit SIF on GPT-2's `wte` (50,257 × 768) through Sprint 4's tokenizer, and run dense search through your **Sprint 10 `BruteForce`**. Each system returns 10 ids per query.

**Measured on this machine (Apple M4 Pro, 2026-12-08), while a training run was using it.** Sprint 10's `BruteForce` is not finished yet, so these come from the guide's code with an equivalent NumPy brute force (`V @ q`, best first) in its place; recall and MRR match the README's reference run exactly.

```
system             recall@10     MRR   headings-only recall@10   headings-only MRR
BM25                   0.458   0.371                     0.106               0.121
dense (SIF)            0.300   0.269                     0.065               0.071
hybrid, RRF 1:1        0.399   0.321                     0.099               0.105
hybrid, RRF 4:1        0.440   0.350                     0.109               0.118
```

Setup times: index 0.3 s, SIF fit 1.1 s (plus 0.8 s of GPT-2 tokenization). BM25 takes about 1–1.6 ms per query.

**Columns.** `recall@10` and `MRR` are means over the 2,008 queries ([Step 4](#step-4-grading-a-ranking)). `ms/query` (printed by `evaluate.py`) includes embedding the query for dense and hybrid, and for hybrid both searches at depth 50. Recall and MRR are fixed by the data; times depend on the machine, so compare ratios.

**What this tells you:**
- `make eval`: on keyword-friendly queries BM25 wins, and equal-weight fusion costs 6 points of recall.
- `make eval-hard`: without the article name every system collapses (BM25 0.458 → 0.106); 4:1 fusion is the only thing that edges past BM25 (0.109), and only just.

**Questions**

1. Why does the benchmark favour BM25?
2. What would you change first to make hybrid beat BM25 here?

<details><summary>Answers</summary>

1. The query contains the article title, and the title's rare words appear in that article's paragraphs. That is BM25's home ground.
2. The dense half. SIF over GPT-2's input embeddings is the weakest real embedding; a trained sentence-embedding model (the README's stretch goal: contrastive training with your Sprint 3.5 autograd) would fail on different queries than BM25, which is when fusion pays.

</details>

---

## Reference tables

| Step | Purpose | Without it |
|---|---|---|
| **`tokenize`** | | |
| `.lower()` + `[a-z0-9]+` | "lives," and "Lives" match "lives" | `['the', "cat's", ...]` |
| **`add`** | | |
| `Counter` → tf | repeats counted | `postings["the"] = {0: 1, 1: 1}` |
| `doc_len` = all terms | true length for BM25 | wrong `norm` |
| **`idf`** | | |
| `1 +` inside the log | idf always > 0 | "cat" −0.511, ranking flips to `[1, 0]` |
| **`bm25_scores`** | | |
| loop over posting lists only | touch only matching docs | 8.7 ms vs 1.1–1.6 ms per query |
| `.get(t)` on the `defaultdict` | no junk keys | index grows with every query |
| saturating tf | repeats level off | recall 0.352 instead of 0.448 |
| length `norm` | long docs don't win by length | recall 0.448 instead of 0.458 |
| **`search`** | | |
| `(-score, id)` | best first, stable ties | `search("the markets")[0]` = 0 |
| **`SIFEmbedder.fit`** | | |
| `a / (a + p)` weights | stop words fade | recall 0.113 instead of 0.300 |
| array over the whole vocab | unseen tokens weight 1 | `KeyError` on new query tokens |
| uncentered SVD | remove the shared direction | removes meaning: car·cat 0.998 |
| **`_finish`** | | |
| subtract `(v @ pc) * pc` | no shared direction | `V @ pc` ≈ −0.93 |
| `if n > 0` | zero stays zero | `[nan, nan, nan, nan]` |
| **`rrf`** | | |
| ranks, not scores | scale-free fusion | score sum = BM25 (0.459) |
| ties by id | deterministic | `[5, 4]` |
| **`recall_at_k`** | | |
| `found[:k]`, `/ len(relevant)` | completeness within k | 1.0 or 0.333, not 0.5 |

---

## Notes on the scaffold (for the maintainer)

- **Stub run.** `make test` on the stubs: `Ran 18 tests`, `FAILED (errors=18)`. README's "18 tests" is right.
- **`make eval` depends on Sprint 10.** `benchmarks/evaluate.py` builds `BruteForce` from Sprint 10's live `src/`. That sprint is in progress: `normalize` currently calls `np.linalog.norm` (an `AttributeError`). The guide's benchmark numbers used an equivalent NumPy brute force; they match the README's table to three decimals.
- **Test gaps (pass the tests, wrong on real data):**
  - `fit` with weights from raw **counts** instead of frequencies passes all 5 `TestSIF` tests.
  - `fit` storing weights as a **dict** of seen tokens passes all tests; it raises `KeyError` on any query token missing from the corpus.
  - The plain mean (no weights, no pc) still satisfies `sim(car, auto) > sim(car, cat)` (0.999 vs 0.930); `test_meaning_not_spelling` can't tell it from SIF. Real recall drops from 0.300 to 0.113.
  - `rrf` with ranks from 0 passes all `TestFusion` tests.
  - Looping over every document in `bm25_scores` passes; the "never scan" rule is untested. So is the `defaultdict` read that inserts keys (14 → 16 terms after one unknown query).
  - `test_shorter_doc_wins_on_equal_tf` passes even with `b = 0`: the scores tie (0.470 each) and the id tie-break gives `[0, 1]`. Only `test_score_by_hand` catches `b = 0`. Giving the shorter doc the larger id would make the test mean what it says.
- **Thin margin.** `test_meaning_not_spelling` with a centered SVD fails by 0.0006 (0.9974 vs 0.9980).
- **README "Retrieval missed".** True for `--top 2`, but the intro paragraph (doc 0) is BM25's rank 3, so `python3 rag.py "..." --top 3` retrieves it (`make rag` has no way to pass `--top`). Worth saying in the post: the miss was by one slot.
- **README "hybrid didn't win"** matches; on this data `k = 1` (0.427) beats `k = 60` (0.399), and score-sum "fusion" ties BM25 (0.459) because BM25 scores (~30) swamp cosines (<1).
- **`min_words=30` vs terms.** `data.load` filters by `split()` words (≥ 30) but the shortest paragraph has 21 BM25 terms, because `tokenize` drops punctuation tokens. Harmless.
- **`make rag` needs a server on port 8000**; `rag.py --server` lets you point it elsewhere (the guide uses a fake server on 8765).

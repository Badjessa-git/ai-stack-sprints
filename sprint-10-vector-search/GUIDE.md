# Sprint 10 guide: vector search, built from first principles

This sprint builds three ways to answer "which stored vectors are closest to this one?", the question under RAG, semantic search and recommendations. Brute force is exact and slow; IVF and HNSW are fast and sometimes wrong. The lesson is the trade between "how often am I right" and "how much work did I do".

Every number here comes from running the code (Python 3.9.6, NumPy 2.0.2, Apple M4 Pro). Timings will differ on your machine; counts, recalls and test messages will not. The code under "The fix" passes all 16 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1: exact search](#step-1-exact-search-the-ground-truth) · [Step 2: k-means](#step-2-k-means-grouping-similar-vectors) · [Step 3: IVF](#step-3-ivf-search-only-the-nearest-buckets) · [Step 4: graph search](#step-4-walking-a-graph-toward-the-query) · [Step 5: choosing links](#step-5-choosing-links-that-keep-the-graph-whole) · [Step 6: layers](#step-6-layers-build-and-search) · [Benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Maintainer notes](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning |
|---|---|
| **norm**, **normalize** | Length, `sqrt(sum of squares)`; dividing by it gives a **unit vector**: `[3, 4] → [0.6, 0.8]`. |
| **cosine similarity** | The dot product of two unit vectors. 1 = same direction, 0 = unrelated. **Higher = closer.** |
| **brute force**, **ground truth** | Compare the query with every stored vector; its exact top-k grades the other indexes. |
| **recall@k** | Of the true top-k, the share an index found. Found 2 of 4 → 0.5. |
| **centroid**, **k-means** | A group's centre / grouping by "join the nearest centroid, move centroids to their group's mean", repeated. |
| **IVF**, **`n_lists`**, **`nprobe`** | k-means into `n_lists` buckets; per query, scan the `nprobe` nearest buckets. |
| **HNSW** | Hierarchical Navigable Small World: a near-neighbour graph with sparser **layers** on top. |
| **`ef`**, **`ef_construction`** | Results a graph search keeps while exploring, at query / build time. |
| **`M`**, **`M0`** | Most links per node: `M` on upper layers, `M0 = 2M` on layer 0. M = 12 in the tests. |
| **comparisons** (`n_dist`) | Stored vectors a query was scored against. The cost that scales. |

---

## The big picture

**The problem.** We store N vectors and want the k most similar to a query. The exact answer compares the query with all N. Measured here with 768-number vectors (GPT-2's size):

| N stored vectors | float32 memory | ms per query (brute force) |
|---:|---:|---:|
| 10,000 | 31 MB | 0.44 |
| 100,000 | 307 MB | 2.69 |
| 300,000 | 922 MB | 7.05 |

Time grows in a straight line with N: about 23 seconds per query at a billion vectors, plus 3 TB to hold them. So we must answer **without looking at most of the vectors**, and accept sometimes missing one.

```
 Brute force      compare q with all N             exact      cost: N comparisons
 ─────────────────────────────────────────────────────────────────────────────────
 IVF              group vectors into buckets       approx.    cost: a few buckets
                  (k-means); scan only the
                  buckets whose centre is near q

     bucket 0      bucket 1      bucket 2      bucket 3
    [· · · ·]     [· · · ·]     [· · · ·]     [· · · ·]
                     ▲  ▲  q is closest to centres 1 and 2:
                     scan these two, skip the rest
 ─────────────────────────────────────────────────────────────────────────────────
 HNSW             a graph: each vector links to    approx.    cost: ~ a few hundred
                  near neighbours. Start at one               comparisons, barely
                  node, keep stepping to the                  growing with N
                  neighbour closest to q.

    layer 2   A ─────────────────── B                 few nodes, long links
    layer 1   A ────── C ────── D ─ B ──── E
    layer 0   A─a─b─C─c─d─D─e─f─B─g─h─E─i─j            every node, short links
```

**Grading.** Recall@k against brute force. The README's headline: on 10,000 GPT-2 token vectors, HNSW finds 92% of the true top-10 comparing 824 vectors, not 10,000.

**The test data.** `X = clustered(2000, 32, clusters=20)`: 2,000 vectors of 32 numbers in 20 tight blobs; `Q` is 50 queries from the same blobs. Clustered data is where careless indexes break.

| Step | Functions | Tests |
|---|---|---|
| 1 | `normalize`, `top_k`, `BruteForce.search`, `recall_at_k` | `TestBruteForce` (5) |
| 2 | `kmeans` | `TestKMeans` (2) |
| 3 | `IVFIndex.build` / `search` | `TestIVF` (3) |
| 4–6 | `HNSW._search_layer`, `_select`, `_connect`, `build`, `search` | `TestHNSW` (6) |

`TestHNSW` builds the whole graph first, so none of its tests pass until steps 4–6 are all written. Step 4 gives a hand-made graph to check `_search_layer` alone.

---

## Step 1: exact search, the ground truth

### `normalize` / `top_k` / `BruteForce.search` / `recall_at_k`

> **The big idea:** make every vector length 1, so "most similar" is "largest dot product"; one matrix-vector product then scores everything, and the best k scores are the exact answer every other index is graded against.

**Before you start:** the [glossary](#glossary) for norm and cosine. Broadcasting means NumPy stretches a size-1 axis to match the other array.

#### The problem

The natural score is the dot product, but it mixes **direction** with **length**, and only direction means "similar":

```python
a = np.array([1.0, 0.0])
b = np.array([0.9, 0.1])     # almost the same direction as a
c = np.array([5.0, 5.0])     # 45° away, but long
a @ b, a @ c                 # -> 0.9, 5.0       c "wins" only because it is long
```

Divide each vector by its length first, and the dot product becomes the cosine similarity, which only sees direction:

```python
normalize(a) @ normalize(b), normalize(a) @ normalize(c)   # -> 0.994, 0.707   b wins, as it should
```

On the test data (lengths 4.20 to 7.54), ranking by raw dot product with `Q[0]` gives top-5 `[915, 524, 897, 33, 1323]`; by cosine, `[1729, 1181, 106, 524, 870]`. They share one id.

#### The obvious attempt

**Normalize:** divide by the norm.

```python
X = np.array([[3.0, 4.0], [0.0, 0.0]])
X / np.linalg.norm(X, axis=1, keepdims=True)
# -> [[0.6, 0.8], [nan, nan]]  float64      RuntimeWarning: invalid value encountered in divide
```

0/0 is `nan`, which poisons every score it touches. The result is also float64; the test wants float32. Without `keepdims`, the norms have shape `(2,)` and broadcast across *columns*: silently wrong on 2×2, a crash on 3 rows:

```python
X / np.linalg.norm(X, axis=1)      # 2x2 -> [[0.6, inf], [0., nan]]   wrong, no error
X3 / np.linalg.norm(X3, axis=1)    # 3x2 -> ValueError: operands could not be broadcast together with shapes (3,2) (3,)
```

**Top-k:** `np.argsort(scores)[:k]` sorts ascending, so it returns the *worst* k: `[0, 2]` on `[0.1, 0.9, 0.5, 0.7]`. Sorting negated scores works (`[1, 3]`) but sorts all N to keep k: 71 ms on a million here.

**Recall,** by position:

```python
np.mean(np.array([1, 2, 3]) == np.array([3, 4, 1]))     # -> 0.0, but 1 and 3 were both found
```

Recall is about *which* ids were found. The test expects 0.5.

#### The fix

```python
# module level
def normalize(X):
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def top_k(scores, k):
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def recall_at_k(found, truth):
    truth = set(int(t) for t in truth)
    return len(truth & set(int(f) for f in found)) / len(truth)
```

```python
# inside class BruteForce
def search(self, q, k=10):
    scores = self.X @ normalize(q)
    ids = top_k(scores, k)
    return ids, scores[ids]
```

1. **`axis=-1, keepdims=True`.** `axis=-1` (the last axis) handles both `(d,)` and `(n, d)`. `keepdims` keeps the norms as an `(n, 1)` column, so row i is divided by its own length. Without it: the `inf` and the crash above.
2. **`norms[norms == 0] = 1.0`.** A zero row is divided by 1 and stays zero. Without it, `test_normalize` fails with `ACTUAL: [[0.6, 0.8], [nan, nan]]`.
3. **`np.argpartition(-scores, k - 1)[:k]`.** It only puts the k best in front, in any order: about 9× faster than a full sort on a million scores (7.9 ms vs 71 ms). Then we sort just those k:

   ```python
   s = [0.64, 0.27, 0.04, 0.02, 0.81, 0.91, 0.61, 0.73, 0.54, 0.94]
   np.argpartition(-s, 3)[:4]     # -> [5, 9, 4, 7]   scores 0.91, 0.94, 0.81, 0.73: not best first
   top_k(s, 4)                    # -> [9, 5, 4, 7]   scores 0.94, 0.91, 0.81, 0.73
   ```
4. **`k = min(k, len(scores))`.** 5 results from 2 scores should return 2. Without it, `test_top_k` errors with `ValueError: kth(=4) out of bounds (2)`.
5. **`self.X @ normalize(q)`.** `self.X` was normalized in `__init__`; the query must be too, or every score is scaled by its length: `test_finds_itself` fails with `6.6546196937561035 != 1.0`.

`recall_at_k` uses sets and divides by `len(truth)` (by `len(found)` it gives 0.667 on the test's example, not 0.5). A stored vector finds itself first: `search(X[123], 3)` → `[123, 1536, 1955]`, similarities `[1.0, 0.979, 0.969]`.

> **Remember:** normalize once (guarding zero rows), and similarity is a dot product. One matrix-vector product scores everything; `argpartition` then a small sort picks the best k. Recall is "how many of brute force's answers did you find", as a set.

#### Trace it

| Call | Result |
|---|---|
| 1. `normalize([3.0, 4.0])` | ? |
| 2. `normalize([[0.0, 0.0]])` | ? |
| 3. `top_k(np.array([0.1, 0.9, 0.5, 0.7]), 2)` | ? |
| 4. `top_k(np.array([1.0, 2.0]), 5)` | ? |
| 5. `recall_at_k([1, 2, 3], [3, 4, 1, 9])` | ? |
| 6. `recall_at_k([7, 3, 5], [3, 5, 7])` | ? |

<details><summary>Answers</summary>

1. `[0.6, 0.8]` (float32)
2. `[[0.0, 0.0]]`
3. `[1, 3]`
4. `[1, 0]`
5. `0.5` (found 3 and 1, of 4)
6. `1.0` (same ids, different order)

</details>

#### Questions

1. Why normalize the stored vectors once in `__init__`, but the query on every call?
2. Brute force at 10,000 vectors took 0.44 ms. Why is it still the wrong tool for a billion?
3. An index returns 10 ids and gets recall 0.9. What exactly went wrong?

<details><summary>Answers</summary>

1. Stored vectors never change, so normalizing them is paid once; each query is new. Doing the stored ones per query adds N divisions to every search.
2. Cost grows in a straight line with N (7.05 ms at 300,000), so about 23 s and 3 TB at a billion.
3. One true neighbour is missing, replaced by something less similar. Recall does not say how much worse.

</details>

#### Further reading

- [Cosine similarity (Wikipedia)](https://en.wikipedia.org/wiki/Cosine_similarity): the definition and its properties. 10 minutes.
- [`numpy.argpartition`](https://numpy.org/doc/stable/reference/generated/numpy.argpartition.html): order inside a partition is undefined, hence the final sort. 5 minutes.
- [Broadcasting (NumPy user guide)](https://numpy.org/doc/stable/user/basics.broadcasting.html): the rules behind `keepdims` and the error above. 15 minutes.

---

## Step 2: k-means, grouping similar vectors

### `kmeans`

> **The big idea:** group similar vectors ahead of time so a query only looks inside its own group; k-means finds groups by alternating "join your nearest centre" and "move each centre to its members' middle".

**Before you start:** Step 1's `normalize`. `np.argmax(A, axis=1)` gives, for each row of `A`, the column of its largest value.

#### The problem

IVF (Step 3) needs buckets of similar vectors, found from the vectors alone. Each bucket has a centroid; a vector belongs to its most similar centroid. The two unknowns depend on each other: given centroids, assignment is easy; given assignments, centroids are easy. k-means guesses one and alternates. A whole run on five 2-D unit vectors, k = 2:

```
 points (unit vectors)              start: centroids = rows 3 and 4 (picked by the seed)
 0  [ 0.995,  0.100]  east              c0 = [-0.100, 0.995]   (point 3)
 1  [ 0.995, -0.100]  east              c1 = [ 0.874, 0.486]   (point 4)
 2  [ 0.100,  0.995]  north
 3  [-0.100,  0.995]  north         assign: labels = [1, 1, 0, 0, 1]
 4  [ 0.874,  0.486]  in between    move:   c0 = [0.000, 1.000]   c1 = [0.986, 0.167]
                                    assign: labels = [1, 1, 0, 0, 1]   no change: stop
```

#### The obvious attempt

Move each centroid to the plain average of its members:

```python
C[j] = X[labels == j].mean(axis=0)
```

**The average of unit vectors is shorter than 1** (the mean of `[1, 0]` and `[0, 1]` has length 0.707). On the test's two groups the centroid lengths are `[0.998172, 0.997591]`, and `test_finds_obvious_clusters` fails: `Max relative difference among violations: 0.0024091`. The groups were right; the centroids were not unit vectors.

**A group can end up empty,** and its mean is `[nan, nan, ...]`. With 32 centroids on the test data, centroids 7 and 9 go empty after the first update. Worse, `np.argmax([0.2, nan, 0.9])` returns `1`: NumPy treats `nan` as the maximum. So on the next pass *every* vector joins a `nan` centroid, IVF gets one bucket of 2,000 and scans everything whatever `nprobe` is, and `test_recall_grows_with_nprobe` fails with `np.float64(1.0) not less than np.float64(1.0)`.

#### The fix

```python
# module level
def kmeans(X, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = None
    for _ in range(iters):
        new = np.argmax(X @ C.T, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            members = X[labels == j]
            if len(members):
                C[j] = normalize(members.mean(axis=0))
    return C, labels
```

1. **`rng.choice(len(X), k, replace=False)`.** Start from k *distinct* rows; identical centroids leave one with no members. The seeded `default_rng` makes runs repeatable (`test_deterministic`).
2. **`np.argmax(X @ C.T, axis=1)`.** `(n, d) @ (d, k)` gives `(n, k)`: every vector against every centroid in one product; `argmax` picks each row's best. That is the whole assignment step.
3. **`normalize(members.mean(axis=0))`.** Normalizing puts the mean back on the unit sphere: **spherical k-means**, k-means for cosine. It fixes the 0.998 lengths.
4. **`if len(members):`** An empty group keeps its old centroid. An empty bucket is harmless for IVF; a `nan` centroid destroys it.
5. **`np.array_equal(new, labels)`.** Same labels would give the same centroids, so we stop. On the test data with 32 centroids:

```
 pass:              0     1     2     3     4     5     6     7
 labels changed:    -   436   120    14    11     6     3     0  -> stop
 mean similarity  .770  .907  .934  .946  .946  .946  .946  .946
 (vector to its own centroid)
```

Most of the gain comes in two passes.

> **Remember:** k-means alternates two easy steps: assign each vector to its most similar centroid (`argmax` of `X @ C.T`), then move each centroid to the normalized mean of its members. Guard the empty group, or one `nan` centroid swallows every vector.

#### Trace it

One pass by hand. `p0 = [1, 0]`, `p1 = [0.8, 0.6]`, `p2 = [0, 1]`. Start: `c0 = p0`, `c1 = p2`.

| | sim to c0 | sim to c1 | label |
|---|---|---|---|
| p0 | ? | ? | ? |
| p1 | ? | ? | ? |
| p2 | ? | ? | ? |

New `c0` = normalize(mean of its members) = ?

<details><summary>Answers</summary>

p0: 1.0, 0.0 → 0. p1: 0.8, 0.6 → 0. p2: 0.0, 1.0 → 1. Mean of p0 and p1 = `[0.9, 0.3]`, length 0.949, so new `c0 = [0.949, 0.316]`. `c1` stays `[0, 1]`.

</details>

#### Questions

1. Why is "stop when no label changes" safe?
2. What goes wrong if two starting centroids are the same vector?
3. Why does IVF want *spherical* k-means rather than the plain kind?

<details><summary>Answers</summary>

1. Centroids come only from labels. Same labels give the same centroids, which give the same labels, forever.
2. `argmax` always picks the first of two equal scores, so the second gets no members and wastes a bucket.
3. IVF ranks centroids by dot product, which is cosine only for unit vectors. Shrunken centroids of spread-out groups would look less similar to everything, so the wrong buckets get probed.

</details>

#### Further reading

- [k-means clustering (Wikipedia)](https://en.wikipedia.org/wiki/K-means_clustering): "standard algorithm" is this loop and its stopping rule. 15 minutes.
- [Voronoi diagram (Wikipedia)](https://en.wikipedia.org/wiki/Voronoi_diagram): the regions k-means carves out; the intro pictures suffice. 5 minutes.

---

## Step 3: IVF, search only the nearest buckets

### `IVFIndex.build` / `IVFIndex.search`

> **The big idea:** sort stored vectors into k-means buckets once; per query, scan only the `nprobe` buckets with the most similar centroids, and accept missing neighbours in the others.

**Before you start:** Steps 1 and 2. `np.flatnonzero(mask)` gives the indices where a boolean array is `True`.

#### The problem

A query's neighbours sit in its own blob; knowing its bucket, we could score ~60 vectors, not 2,000. The catch is the **edge**: a query near a bucket border has true neighbours on both sides:

```
          bucket 26                      bucket 28
     ┌─────────────────────┐   ┌─────────────────────┐
     │   ·    ·   ·        │   │        ·   ·    ·   │
     │      ·    c26  · ·  │ q │  · ·  c28    ·      │
     │   ·     ·     · •  •│ × │• •  •    ·   ·      │
     └─────────────────────┘   └─────────────────────┘
          • = the query's true top-10: 6 in bucket 26, 4 in bucket 28
```

Test query 11's true top-10 falls in buckets `[28, 28, 26, 26, 28, 26, 26, 28, 26, 26]`, with centroid similarities 0.958 (28), 0.956 (26), then 0.359. k-means split one blob in two, and scanning one bucket finds 4 of the 10.

#### The obvious attempt

Scan only the nearest bucket (`nprobe = 1`). Across the 50 test queries:

```
 nprobe=1:  recall 0.858   vectors scanned per query: 86
```

Fast, and wrong on 1 in 7 neighbours, as pictured. The fix is a dial: scan more buckets.

#### The fix

```python
# inside class IVFIndex
def build(self, X):
    self.X = normalize(X)
    self.centroids, labels = kmeans(self.X, self.n_lists, seed=self.seed)
    self.lists = [np.flatnonzero(labels == j) for j in range(self.n_lists)]
    return self


def search(self, q, k=10, nprobe=4):
    q = normalize(q)
    nearest = top_k(self.centroids @ q, nprobe)
    cand = np.concatenate([self.lists[j] for j in nearest])
    scores = self.X[cand] @ q
    best = top_k(scores, k)
    return cand[best], scores[best]
```

1. **`self.lists`.** The "inverted file": each centroid's row ids. Each row has one label, so it is in exactly one list (`test_every_vector_in_one_list`).
2. **`return self`.** The tests write `IVFIndex(n_lists=32, seed=0).build(X)`. Without it, all three error with `AttributeError: 'NoneType' object has no attribute 'lists'`.
3. **`top_k(self.centroids @ q, nprobe)`.** Score the 32 centroids (cheap) and keep the `nprobe` best buckets: the only approximate line in the index.
4. **`cand[best]`, not `best`.** `top_k` returns positions *inside `cand`*, not row ids. Returning `best` gives recall 0.004 even probing every bucket: `np.float64(0.004) != 1.0`.
5. **Scoring inside buckets is exact,** so IVF misses only by not scanning a bucket, and `nprobe = n_lists` gives recall 1.0.

The dial on the 50 test queries (32 buckets, 2,000 vectors):

```
 nprobe   recall   vectors scanned      buckets ranked by similarity to q
    1     0.858          86             ┌──┬──┬──┬──┬──┬──┬──┬───── ... ──┐
    2     0.984         135             │#1│#2│#3│#4│#5│#6│#7│#8│        │
    4     1.000         262             └──┴──┴──┴──┴──┴──┴──┴──┴──── ... ─┘
    8     1.000         533              ◄─ nprobe=4 ─►
   16     1.000        1030              scan these, skip the rest
   32     1.000        2000  (= brute force)
```

Two buckets fix almost every border case here; more only cost work. On GPT-2's vectors, which form no tidy blobs, the dial climbs much more slowly ([benchmarks](#running-the-benchmarks)).

> **Remember:** IVF = k-means buckets + scan the `nprobe` nearest buckets exactly. It misses a neighbour only when that neighbour sits in an unscanned bucket, near a border. `nprobe` trades recall for work, from one bucket to brute force.

#### Trace it

Centroids: `c0 = [1, 0]`, `c1 = [0, 1]`, `c2 = [-1, 0]`. Lists: `lists[0] = [4, 7]`, `lists[1] = [2]`, `lists[2] = [0, 1]`. Query `q = [0.6, 0.8]`.

| | value |
|---|---|
| 1. `self.centroids @ q` | ? |
| 2. `nearest` for `nprobe = 2` | ? |
| 3. `cand` | ? |
| 4. If `best = [2, 0]`, which ids are returned? | ? |

<details><summary>Answers</summary>

1. `[0.6, 0.8, -0.6]`
2. `[1, 0]`
3. `[2, 4, 7]`
4. `cand[[2, 0]] = [7, 2]`

</details>

#### Questions

1. Why does `test_recall_grows_with_nprobe` need `r1 < r8`, rather than only `r8 > 0.9`?
2. If every query's neighbours always sat in its nearest bucket, what would the best `nprobe` be?
3. Why is IVF a poor fit for vectors that do not form clusters?

<details><summary>Answers</summary>

1. It checks that `nprobe` does something. Step 2's empty-cluster bug scanned everything: `r1 = r8 = 1.0`, which passes `r8 > 0.9`.
2. 1. Every extra bucket would add work and no recall.
3. Borders then run through dense regions, so many queries need a large `nprobe`. On GPT-2, `nprobe = 16` scans 2,625 of 10,000 for recall 0.903.

</details>

#### Further reading

- [Nearest Neighbor Indexes for Similarity Search (Pinecone)](https://www.pinecone.io/learn/series/faiss/vector-indexes/): IVF cells, the edge problem and `nprobe`, illustrated. The IVF part: 8 minutes.
- [Guidelines to choose an index (Faiss wiki)](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index): choosing flat, IVF or HNSW, and how many buckets. 10 minutes.

---

## Step 4: walking a graph toward the query

### `HNSW._search_layer`

> **The big idea:** if every vector links to its near neighbours, we can find the query's neighbours by walking toward it; keeping the `ef` best nodes seen (not just one) lets the walk get past dead ends.

**Before you start:** `heapq`: a list whose *smallest* item is at index 0; `heappush` adds, `heappop` removes the smallest. `(sim, id)` tuples are ordered by `sim`.

#### The problem

Buckets are coarse. A graph is finer: each stored vector is a node linked to a few near neighbours (`self.graph[layer][node] = [ids]`). To search, step from node to node toward the query, never looking at nodes far from the path. This step searches one layer; Step 6 adds the rest.

#### The obvious attempt

Pure greedy: step to the best neighbour; stop when none is better. Each node's similarity to the query is shown:

```
 sim to q:   .574   -.643   .000   .643   .985   .866
             [6] ── [0] ── [1] ── [2] ── [3] ── [4]
                     │              │
                     └──── [5] ─────┘
                          .342
 start at 0. Node 3 (.985) is the true best.
```

From 0, greedy steps to 6 (.574), the best of 1, 5 and 6. Node 6's only neighbour is 0, which is worse, so it stops there and never sees node 3: a **local optimum**. On the real test graph, pure greedy on layer 0 from the entry point finds the true nearest vector for only 44% of queries.

#### The fix

Keep the `ef` best nodes found; explore while a candidate could still improve them.

```python
# inside class HNSW
def _search_layer(self, q, entry, ef, layer):
    s = self._sim(q, entry)
    candidates = [(-s, entry)]
    best = [(s, entry)]
    visited = {entry}
    while candidates:
        neg_s, c = heapq.heappop(candidates)
        if len(best) >= ef and -neg_s < best[0][0]:
            break
        for n in self.graph[layer][c]:
            if n in visited:
                continue
            visited.add(n)
            s = self._sim(q, n)
            if len(best) < ef or s > best[0][0]:
                heapq.heappush(candidates, (-s, n))
                heapq.heappush(best, (s, n))
                if len(best) > ef:
                    heapq.heappop(best)
    return sorted(best, reverse=True)
```

1. **Two heaps pointing opposite ways.** `candidates` holds `(-sim, id)`, so `heappop` gives the *most* similar node to explore. `best` holds `(sim, id)`, so `best[0]` is the *worst* kept result, the one to evict. Negating turns Python's min-heap into a max-heap.
2. **The stopping rule.** `-neg_s < best[0][0]`: the best unexplored node is worse than the worst kept one, so nothing left can help. `len(best) >= ef` stops it quitting before it has `ef` results.
3. **`visited`.** Links go both ways; without it the search bounces between two nodes forever. It also scores each node once (each `_sim` adds 1 to `n_dist`).
4. **Only push nodes that could make the list.** This keeps the search narrow.
5. **`ef` is the dial.** `ef = 1` is pure greedy; a larger `ef` keeps second-best paths alive to back out of dead ends. The final sort is needed because a heap is only partly ordered.

On the small graph, `ef = 2` keeps node 5 alive while it visits the dead end 6, and reaches node 3 (see the trace below). On the real test graph:

```
 ef:            1      2      5      10     50
 recall@1:    0.78   0.98   1.00   1.00   1.00
 comparisons:   80     91    109    125    155
```

Check `_search_layer` alone, before steps 5 and 6 exist:

```python
# not-solution: a standalone check
import math
from src.vector_search import HNSW
def ang(*degrees):     # unit vectors at these angles, in 2-D
    return np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in degrees], dtype=np.float32)
h = HNSW(M=2)
h.X = ang(0, 40, 80, 120, 160, 60, 185)          # nodes 0..6
h.graph = [{0: [1, 5, 6], 1: [0, 2], 2: [1, 3, 5], 3: [2, 4], 4: [3], 5: [0, 2], 6: [0]}]
q = ang(130)[0]
h._search_layer(q, 0, 1, 0)    # -> [(0.5735764503479004, 6)]                         stuck
h._search_layer(q, 0, 2, 0)    # -> [(0.9848077297210693, 3), (0.866025447845459, 4)]  found it
```

> **Remember:** `candidates` (explore next, most similar first) and `best` (the `ef` best, worst on top). Stop when the best unexplored candidate cannot beat the worst kept result. Larger `ef` costs more comparisons and gets stuck less.

#### Trace it

Same graph, `ef = 2`, start at 0. Fill in `best` after each pop.

| Popped | Neighbours looked at | `best` after |
|---|---|---|
| 0 (-.643) | 1, 5, 6 | ? |
| 6 (.574) | 0 (visited) | ? |
| 5 (.342) | 0 (visited), 2 | ? |
| 2 (.643) | 1 (visited), 3, 5 (visited) | ? |
| 3 (.985) | 2 (visited), 4 | ? |
| 4 (.866) | 3 (visited) | ? |
| 1 (.000) | why does the search stop here? | |

<details><summary>Answers</summary>

After 0 and 6: (.574, 6), (.342, 5). After 5: (.643, 2), (.574, 6). After 2: (.985, 3), (.643, 2). After 3 and 4: (.985, 3), (.866, 4). At 1: `best` is full and .000 is below its worst (.866), so stop. 7 comparisons.

</details>

#### Questions

1. Why does `candidates` store `-sim` while `best` stores `sim`?
2. With `ef = 2`, node 1 (.000) was pushed onto `candidates` but never explored. Why was it pushed?
3. Why can a larger `ef` never make the top result worse on the same graph and start?

<details><summary>Answers</summary>

1. `heapq` pops the smallest. `candidates` must pop the *most* similar, so it stores `-sim`; `best` must expose the *least* similar to evict it, so it stores `sim`.
2. `best` held only node 0 and was not full, so any neighbour could make the list. Later, better nodes filled `best`, and the stopping rule caught 1.
3. A larger `ef` only stops later, so it sees everything the smaller search saw.

</details>

#### Further reading

- [`heapq` (Python docs)](https://docs.python.org/3/library/heapq.html): `heap[0]` is the smallest; the `(priority, item)` pattern. 10 minutes.
- [Best-first search (Wikipedia)](https://en.wikipedia.org/wiki/Best-first_search): the general pattern this function follows. 5 minutes.

---

## Step 5: choosing links that keep the graph whole

### `HNSW._select` / `HNSW._connect`

> **The big idea:** linking each node to its M closest splits clustered data into islands; skipping candidates that an already-chosen neighbour "covers" leaves room for links in other directions.

**Before you start:** Step 4.

#### The problem

Each node keeps at most `M0 = 2M` links on layer 0 (24 in the tests) and `M` above. Which ones? The test data is 20 tight blobs of about 100 vectors, so every node's 24 most similar vectors are in its own blob. Link only to those, and no link crosses a gap:

```
   blob A               blob B               blob C
  ┌─────────┐         ┌─────────┐         ┌─────────┐
  │ •─•─•   │         │  •─•    │         │ •─•─•   │
  │ │╲│╱│   │         │  │╳│    │         │  ╲│╱    │
  │ •─•─•   │         │  •─•─•  │         │ •─•─•   │
  └─────────┘         └─────────┘         └─────────┘
       no link crosses a gap: a search that starts in A can only ever return A
```

#### The obvious attempt

"Keep the m most similar":

```python
# not-solution: the obvious attempt
def _select(self, base, candidates, m):
    return list(candidates[:m])
```

Built on the test data with everything else correct:

```
 test_high_recall:   AssertionError: np.float64(0.5760000000000001) not greater than 0.95
 test_finds_itself:  AssertionError: 1196 != 77
```

11 of the 50 queries get recall 0.0: they ended in the wrong island. Layer 0 from the entry point reaches only 92 of 2,000 nodes, all in one blob; 334 nodes have no incoming links at all.

#### The fix

Keep a candidate only if it is **more similar to `base` than to every neighbour already kept**. Otherwise it is "behind" a kept neighbour, reachable through it, and a direct link wastes a slot that could point in a new direction.

```python
# inside class HNSW
def _select(self, base, candidates, m):
    kept, rejected = [], []
    for c in candidates:
        if len(kept) == m:
            break
        s_base = float(self.X[c] @ self.X[base])
        if all(s_base > float(self.X[c] @ self.X[r]) for r in kept):
            kept.append(c)
        else:
            rejected.append(c)
    for c in rejected:
        if len(kept) == m:
            break
        kept.append(c)
    return kept


def _connect(self, node, neighbours, layer):
    g = self.graph[layer]
    limit = self.M0 if layer == 0 else self.M
    g[node] = list(neighbours)
    for n in neighbours:
        g[n].append(node)
        if len(g[n]) > limit:
            links = sorted(g[n], key=lambda j: -float(self.X[j] @ self.X[n]))
            g[n] = self._select(n, links, limit)
```

On the unit circle, angle acts as distance. `base` at 0°, five candidates:

```
 angle:   -50   -40                  0     10    20    30
           5     3                  base    1     2     4

 candidates, most similar to base first:  1 (10°), 2 (20°), 4 (30°), 3 (-40°), 5 (-50°)

 1: first one, nothing kept yet                        keep      kept = [1]
 2: 20° from base, but only 10° from 1                 skip  (1 covers it)
 4: 30° from base, but only 20° from 1                 skip  (1 covers it)
 3: 40° from base, 50° from 1: base is closer          keep      kept = [1, 3]
 5: 50° from base, but only 10° from 3                 skip  (3 covers it)
 top up to m = 3 with the best skipped one (2):                  kept = [1, 3, 2]

 "m most similar" would have kept [1, 2, 4]: all on one side.
```

1. **`all(s_base > ... for r in kept)`.** One kept neighbour closer to the candidate than `base` is enough to skip it. (`all([])` is `True`, so the first candidate is always kept.)
2. **The top-up loop.** Fill spare slots with the best skipped ones; short links help inside a blob.
3. **Links both ways.** Without `g[n].append(node)`, nothing points *to* a new node, and recall drops to 0.000.
4. **Re-run `_select` on overflow.** Popular nodes collect back links. Uncapped, one layer-0 node reaches 161 and `test_degree_limits` fails with `AssertionError: False is not true`. Truncating to the `limit` *closest* brings back the islands (recall 0.718).
5. **`sorted(...)`.** `_select` expects candidates most similar first; a node's links are in insertion order.

With the heuristic, all 2,000 nodes are reachable on layer 0, all 20 blobs are connected, 743 nodes link into another blob, and recall at `ef = 64` is 1.000.

> **Remember:** "the M closest" makes islands on clustered data. Keep a candidate only if it is closer to the node than to every kept neighbour. Link both ways; on overflow, re-run the heuristic, don't truncate.

#### Trace it

`base` at 0°. Candidates (most similar first): A at 5°, B at -20°, C at 25°, D at -30°. `m = 2`. Smaller angle gap = more similar.

| Candidate | gap to base | gap to each kept | keep or skip? | kept after |
|---|---|---|---|---|
| A (5°) | ? | — | ? | ? |
| B (-20°) | ? | ? | ? | ? |
| C (25°) | (`kept` is full: stop) | | | |

Result: ? What would "m most similar" give?

<details><summary>Answers</summary>

A: 5°, keep, `[A]`. B: 20° to base, 25° to A: keep, `[A, B]`. Result `[A, B]`, the same as "m most similar": the two closest already point different ways. The heuristic only changes the answer when the closest bunch on one side.

</details>

#### Questions

1. Why is a link to a candidate that a kept neighbour "covers" wasted?
2. Why is the heuristic re-run in `_connect`, instead of keeping the `limit` most similar links?
3. On uniformly spread data with no clusters, would "m most similar" fail as badly?

<details><summary>Answers</summary>

1. A search heading that way reaches it in one short hop from the kept neighbour. The direct link saves at most one step; the slot could have reached a region with no link at all.
2. The newest back link is often a long link from another blob, the least similar. Truncating drops exactly those (recall 0.718).
3. Much less: with no gaps, the m nearest point in all directions anyway. The heuristic matters where data has gaps.

</details>

#### Further reading

- [Malkov & Yashunin, the HNSW paper (arXiv)](https://arxiv.org/abs/1603.09320): this heuristic is its Algorithm 4; read the abstract and Section 4. 30 minutes.
- [Hierarchical Navigable Small Worlds (Pinecone)](https://www.pinecone.io/learn/series/faiss/hnsw/): HNSW illustrated, including `M`, `M_max` and `M_max0`. 25 minutes.

---

## Step 6: layers, build and search

### `HNSW.build` / `HNSW.search`

> **The big idea:** a random level puts a few nodes on sparse upper layers with long links; search crosses the data in big hops at the top, then refines below, and building is "search for the new node, then link it to what you found".

**Before you start:** steps 4 and 5. The scaffold gives you `_random_level()` and `_level_of_entry` (the entry point's top layer).

#### The problem

**How is the graph built?** Nodes arrive one at a time and need good neighbours among those present. **Where does a search start?** A layer-0 walk from a fixed node takes many short, costly steps. The answer to the second is layers, like express trains:

```
 layer 2   A ═════════════════════════════════ B                        3 nodes
           ║                                   ║
 layer 1   A ═══════ C ═══════════ D ══════════ B ═══════ E             179 nodes
                     ║             ║                      ║
 layer 0   A─a─b─c─d─C─e─f─g─h─i─j─D─k─l─m─n─o─B─p─q─r─s─E─t─u─v       all 2,000

 search for q (which sits near "m"):
   layer 2: start at the entry A, hop to B (closer to q)            1 hop, long
   layer 1: from B, hop to D                                        1 hop, medium
   layer 0: from D, walk k, l, m with ef results                    short hops, precise
```

`_random_level()` returns `int(-ln(u) · mL)` with `mL = 1 / ln M`: level ≥ 1 with probability about 1/M, ≥ 2 about 1/M². Test layer sizes (M = 12): `[2000, 179, 14, 3]`.

#### The obvious attempt

Every node on layer 0 only. It works, but costs more:

```
                       test data, M = 12        10,000 synthetic (64-d, 50 blobs), M = 16
                       ef = 64                  ef = 64           ef = 16            k = 1, ef = 1 (greedy)
                       comparisons              comparisons       recall@10          recall@1
 flat (one layer)            207                   370              0.965              0.44
 layered (HNSW)              159                   271              1.000              0.995
```

The layers jump close to the target first, leaving layer 0 little to walk. The last column is clearest: pure greedy from a fixed node finds the true nearest 44% of the time; from where the upper layers lead, 99.5%.

#### The fix

```python
# inside class HNSW
def build(self, X):
    self.X = normalize(X)
    for i in range(len(self.X)):
        L = self._random_level()
        while len(self.graph) <= L:
            self.graph.append({})
        for layer in range(L + 1):
            self.graph[layer][i] = []
        if self.entry is None:
            self.entry = i
            continue
        q = self.X[i]
        top = self._level_of_entry
        ep = self.entry
        for layer in range(top, L, -1):
            ep = self._search_layer(q, ep, 1, layer)[0][1]
        for layer in range(min(L, top), -1, -1):
            found = self._search_layer(q, ep, self.ef_construction, layer)
            m = self.M0 if layer == 0 else self.M
            self._connect(i, self._select(i, [j for _, j in found], m), layer)
            ep = found[0][1]
        if L > top:
            self.entry = i
    return self


def search(self, q, k=10, ef=64):
    q = normalize(q)
    ep = self.entry
    for layer in range(self._level_of_entry, 0, -1):
        ep = self._search_layer(q, ep, 1, layer)[0][1]
    found = self._search_layer(q, ep, max(ef, k), 0)[:k]
    ids = np.array([j for _, j in found])
    sims = np.array([s for s, _ in found])
    return ids, sims
```

1. **Insertion is a search.** Search for node `i`'s own vector in the graph so far; what it finds are the candidates for its links. Build quality and search quality are the same thing.
2. **Two phases going down.** Above the new node's level `L`, we only need a good start: greedy, `ef = 1`. From `min(L, top)` down to 0, the node lives there, so we search with `ef_construction` (80 in the tests), then `_select` and `_connect`. `found[0][1]` is the entry for the layer below.
3. **`self.graph[layer][i] = []` first.** The node must exist on each of its layers before anyone appends to it; the `while` adds layers when a node rolls a new highest level.
4. **`if L > top: self.entry = i`.** The entry must be on the top layer, or searches would never use it.
5. **`max(ef, k)`.** The layer-0 search must keep at least `k` results to return `k`.

With this code the test index builds in 3.65 s and gives layer sizes `[2000, 179, 14, 3]`, at most 24 links on layer 0, recall@10 of 1.000 at `ef = 64`, 159 comparisons per query, and `search(X[77], 1)` returns 77 at similarity 1.0.

> **Remember:** a random level decides a node's layers; few reach the top. Search: greedy down the upper layers, then a wide `ef` search on layer 0. Build: that same search for each new node, then `_select` and `_connect` on each of its layers.

#### Trace it

Layers `[layer 0: all, layer 1: {A, B, C}, layer 2: {A}]`. The entry is A. A new node `n` rolls `L = 1`.

| Question | Answer |
|---|---|
| 1. `top` (level of the entry)? | ? |
| 2. Layers searched with `ef = 1`? | ? |
| 3. Layers where `n` gets links? | ? |
| 4. Does `n` become the entry? | ? |
| 5. Same questions if `n` rolls `L = 3`. | ? |

<details><summary>Answers</summary>

1. 2
2. Layer 2 only (`range(2, 1, -1)`).
3. 1, then 0.
4. No.
5. `top` = 2; no greedy layers (`range(2, 3, -1)` is empty); links on 2, 1, 0; layer 3 is created with no one to link to; `n` becomes the entry, since 3 > 2.

</details>

#### Questions

1. Why do the upper layers use `ef = 1`, when Step 4 showed greedy getting stuck?
2. Why does `test_recall_grows_with_ef` use `<=` rather than `<`?
3. What happens to recall and cost if `M` goes from 12 to 48?

<details><summary>Answers</summary>

1. Upper layers only deliver a *starting point*; being slightly off costs a few steps below. The precise search happens on layer 0, where every node is.
2. Recall saturates: 1.000 already at `ef = 10` on the test data.
3. Better connectivity and recall at a given `ef`, but more comparisons per visited node, more memory and a slower build. `mL = 1/ln M` shrinks, so fewer upper layers.

</details>

#### Further reading

- [Skip list (Wikipedia)](https://en.wikipedia.org/wiki/Skip_list): the 1-D model for HNSW's layers: random levels, express lanes. 10 minutes.
- [hnswlib ALGO_PARAMS](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md): `M`, `ef_construction` and `ef`, from the most-used HNSW library. 5 minutes.

---

## Running the benchmarks

```bash
make bench-synthetic   # 10,000 clustered random vectors (64-d, 50 blobs), no download
make bench             # first 10,000 GPT-2 token embeddings (768-d), needs Sprint 4's download
```

Both build each index once and grade recall@10 on 200 queries. `make bench` loads GPT-2 through your Sprint 4 code.

**Columns.** `build`: seconds, once. `recall`: mean recall@10. `ms/query`: time per query. `compared`: vectors scored per query (for IVF, not counting the `n_lists` centroids). `recall` and `compared` are fixed by data and seed; `build` and `ms/query` depend on the machine, so compare ratios.

**Measured on this machine (Apple M4 Pro), `make bench-synthetic`:**

```
10000 synthetic 64-d vectors, 200 queries, recall@10

index                        build  recall  ms/query  compared
brute force                      -   1.000      0.10    10,000
IVF nprobe=1                  0.0s   0.834      0.02       154
IVF nprobe=4                  0.0s   0.999      0.03       455
IVF nprobe=16                 0.0s   1.000      0.06     1,598
HNSW ef=16                   34.9s   1.000      0.17       227
HNSW ef=64                   34.9s   1.000      0.25       271
HNSW ef=128                  34.9s   1.000      0.33       288
```

**What this tells you:** on tidy clusters, IVF with a few probes is nearly perfect and almost free; HNSW compares fewer but builds for 35 s.

**Measured on this machine, `make bench`:**

```
first 10000 GPT-2 token embeddings (768-d), 200 queries, recall@10

index                        build  recall  ms/query  compared
brute force                      -   1.000      0.36    10,000
IVF nprobe=1                  0.1s   0.476      0.07       182
IVF nprobe=4                  0.1s   0.707      0.24       711
IVF nprobe=16                 0.1s   0.903      1.14     2,625
HNSW ef=16                   73.0s   0.604      0.29       355
HNSW ef=64                   73.0s   0.919      0.78       824
HNSW ef=128                  73.0s   0.965      1.34     1,346

nearest tokens to ' king': ' King', ' Queen', ' leader', ' president', ' god', ' mayor', ' Prince'
```

**What this tells you:** real embeddings form no tidy blobs, so both indexes work much harder, and HNSW gets more recall per comparison than IVF.

**As a chart** (GPT-2; I = IVF + `nprobe`, H = HNSW + `ef`, BF = brute force). **Up and left is better.**

```
1.00 |                                                    BF
0.95 |                             H128
0.90 |                        H64          I16
0.85 |
0.80 |
0.75 |
0.70 |                      I4
0.65 |
0.60 |              H16
0.55 |
0.50 |       I1
0.45 |
     +--------------------------------------------------------
      100         300           1k          3k            10k   vectors compared per query (log scale)
```

1. **Compare at the same recall.** The HNSW curve sits left of IVF's everywhere.
2. **The last points of recall cost the most.** HNSW goes from 0.919 to 0.965 with 63% more work (824 → 1,346).
3. **Comparisons scale; milliseconds here measure Python.** Brute force (0.36 ms) beats HNSW at `ef = 64` (0.78 ms) despite 12× more comparisons: one optimized matrix product against a Python loop of ~800 tiny dot products. But brute force grows in a straight line with N, and HNSW's comparisons barely grow. In C libraries the milliseconds follow the comparisons.

**Questions**

1. Why does IVF with `nprobe = 1` reach 0.834 recall on the synthetic data but only 0.476 on GPT-2?
2. At about 0.90 recall on GPT-2, which index compares fewer vectors?

<details><summary>Answers</summary>

1. Synthetic neighbours mostly share a blob, so a bucket. GPT-2's vectors have no blobs, so borders cut through dense regions (Step 3, question 3).
2. HNSW at `ef = 64`: 824 comparisons for 0.919, against IVF's 2,625 for 0.903 at `nprobe = 16`, about 3× fewer.

</details>

**Further reading:** [ann-benchmarks.com](https://ann-benchmarks.com/) plots this chart, with queries per second, for about 40 libraries (10 minutes); method in [ANN-Benchmarks (arXiv)](https://arxiv.org/abs/1807.05614) (abstract: 2 minutes).

---

## Reference tables

One block per function: step → purpose → what breaks without it.

| Step | Purpose | Without it |
|---|---|---|
| **`normalize`** | | |
| `keepdims=True` | one length per row | `[[0.6, inf], ...]` or broadcast `ValueError` |
| `norms[norms == 0] = 1.0` | zero rows stay zero | `nan` rows |
| **`top_k`** | | |
| `k = min(k, len(scores))` | allow k > n | `ValueError: kth(=4) out of bounds (2)` |
| `argpartition`, then sort the k | k best, best first | full sort ~9× slower at 1M |
| **`BruteForce.search`** | | |
| `normalize(q)` | true cosines | similarity 6.65, not 1.0 |
| **`recall_at_k`** | | |
| sets, `/ len(truth)` | share of true neighbours found | 0.0 or 0.667, not 0.5 |
| **`kmeans`** | | |
| `normalize(mean)` | unit centroids | lengths 0.998, test fails |
| `if len(members)` | empty group keeps its centroid | `nan` centroid takes every vector |
| **`IVFIndex`** | | |
| `return self` | `IVFIndex(...).build(X)` works | `AttributeError` |
| `cand[best]` | positions back to row ids | recall 0.004 |
| **`HNSW._search_layer`** | | |
| stop rule | finish once nothing can improve | explores the whole layer |
| `visited` | each node scored once | endless loop |
| **`HNSW._select` / `_connect`** | | |
| the heuristic | diverse links | islands: recall 0.576 |
| back links | new nodes reachable | recall 0.000 |
| re-`_select` on overflow | cap degree, keep long links | degree 161; truncating: recall 0.718 |
| **`HNSW.build` / `search`** | | |
| new top level → new entry | search starts on the top layer | upper layers unused |
| `max(ef, k)` on layer 0 | at least k results | fewer than k ids |

---

## Notes on the scaffold (for the maintainer)

- **Stub test count.** `make test` on the stubs prints `Ran 7 tests`, `FAILED (errors=9)`: both `setUpClass` methods fail before their 9 tests. README's "16 tests" holds once `build` works.
- **No HNSW test passes alone.** `TestHNSW.setUpClass` builds the full index, so the README's "watch `test_high_recall` fail" needs steps 4–6 first. Step 4's hand-made graph covers `_search_layer`.
- **`test_recall_grows_with_ef` shows no trade-off:** recall is 1.000 at `ef = 10`, so it checks `1.0 <= 1.0`. Only the heuristic test bites.
- **Spurious matmul `RuntimeWarning`s** (NumPy 2.0.2, macOS) on finite float32 products; checked, no `nan`/`inf`. Makefile and tests hide them; direct scripts show them.
- **IVF "compared"** omits the `n_lists` centroid comparisons (100 at N = 10,000); HNSW's counts everything.
- **README timings.** Recall and compared match. Brute force 0.36 ms here (README 0.91), IVF build 0.1 s (0.4 s), HNSW build 73 s (86 s). README omits the `nprobe=1` and `ef=16` rows.
- **`src/deps.py`**: `smollm_dir()` is an unused Sprint 8 leftover.
- **`Q`** is `clustered(50, ...)` with the same seed: same blob centres as `X`, fresh points, shifted by 0.05.

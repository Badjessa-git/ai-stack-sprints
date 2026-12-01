# Sprint 10 guide: what each function takes and returns

One input → output example per function, taken from the tests. The test
data is `X = clustered(2000, 32, clusters=20)`: 2,000 vectors of 32 numbers
in 20 blobs, plus 50 query vectors `Q`.

## The big picture

Given a query vector, find the stored vectors most similar to it.

**Similarity = cosine = dot product of unit vectors.** Normalize every vector
to length 1 once. After that, `a · b` is the cosine: 1 means the same
direction, 0 means unrelated. Higher is closer.

```
BruteForce   compare the query with all N vectors       exact, O(N)
IVF          cluster into buckets; scan only the nearest few buckets
HNSW         a graph of near-neighbour links; walk downhill toward the query
```

**Recall@k** is the share of the true top-k (from BruteForce) that an index
found. The approximate indexes trade a little recall for a lot of speed.

---

## Step 1: exact search

### `normalize(X)`

```python
normalize([[3.0, 4.0], [0.0, 0.0]])    # -> [[0.6, 0.8], [0.0, 0.0]]   float32
```

Divide each row by its length, `np.linalg.norm(X, axis=-1, keepdims=True)`.
A zero row stays zero, so don't divide by 0: replace zero lengths with 1 first.

### `top_k(scores, k)`: indices of the k highest, best first

```python
top_k([0.1, 0.9, 0.5, 0.7], 2)   # -> [1, 3]     (0.9 at index 1, then 0.7 at index 3)
top_k([1.0, 2.0], 5)             # -> 2 indices   (k bigger than n: return all)
```

`np.argpartition(-scores, k - 1)[:k]` finds the k best without sorting
everything. Then sort just those k by score.

### `BruteForce(X).search(q, k)` → `(ids, sims)`

```python
bf = BruteForce(X)                # stores normalize(X)
ids, sims = bf.search(X[123], 1)
ids[0], sims[0]                   # -> 123, 1.0   (a vector is most similar to itself)
```

`scores = self.X @ normalize(q)` gives one dot product per stored vector,
shape `(N,)`. Then `ids = top_k(scores, k)` and `sims = scores[ids]`.

### `recall_at_k(found, truth)`

```python
recall_at_k([1, 2, 3], [3, 4, 1, 9])    # -> 0.5   (found 2 of the 4 true ones: 3 and 1)
```

`len(set(found) & set(truth)) / len(truth)`.

---

## Step 2: `kmeans(X, k, iters, seed)` → `(centroids, labels)`

Split unit vectors into k groups of similar vectors.

```
1. pick k distinct rows of X as starting centroids:  np.random.default_rng(seed).choice(n, k, replace=False)
2. repeat iters times:
     labels = argmax over centroids of (X @ centroids.T)     (n, k) -> (n,)   nearest centroid
     for each cluster j: centroid j = normalize(mean of its rows)
                         (no rows left? keep the old centroid)
     no label changed? stop early
```

```python
a = 50 vectors near [1, 0, 0];  b = 50 vectors near [0, 1, 0]
C, labels = kmeans(np.vstack([a, b]), 2, seed=0)
labels[:50]       # all one value
labels[50:]       # all the other value
np.linalg.norm(C, axis=1)    # -> [1.0, 1.0]   (centroids are unit vectors)
```

The same seed must give the same labels.

---

## Step 3: IVF (inverted file)

### `IVFIndex(n_lists, seed).build(X)`

1. `self.X = normalize(X)`
2. `self.centroids, labels = kmeans(self.X, n_lists, seed=self.seed)`
3. `self.lists[j]` = array of the row ids with `labels == j`
4. **`return self`**: the tests write `IVFIndex(n_lists=32).build(X)`

Every vector ends up in exactly one list.

### `search(q, k, nprobe)` → `(ids, sims)`

```
q = normalize(q)
nearest = top_k(self.centroids @ q, nprobe)           the nprobe closest buckets
cand = np.concatenate([self.lists[j] for j in nearest])
scores = self.X[cand] @ q                             exact, but only for these rows
best = top_k(scores, k)
return cand[best], scores[best]
```

Tests:
- `nprobe = n_lists` (probe every bucket) is exact: recall 1.0.
- Recall grows with nprobe: nprobe 1 < nprobe 8, and nprobe 8 > 0.9.

---

## Step 4: HNSW (hierarchical navigable small world)

A graph where each vector links to some of its nearest neighbours.
**Search:** start somewhere and keep stepping to whichever neighbour is
closer to the query.

Layers make it fast. Layer 0 holds every node. Each layer above holds
about 1/M as many (randomly chosen), linked over longer distances, like
express trains. Search starts at the top and walks greedily, then drops a
layer and repeats.

```
self.graph[layer][node] = [neighbour ids]       a list of dicts, one per layer
self.entry = the node search starts from (on the top layer)
self.X     = normalized vectors
M  = max links per node above layer 0;   M0 = 2 * M on layer 0
```

Already written: `__init__`, `_sim(q, i)` (one dot product, counted in
`n_dist`), `_random_level()` and `_level_of_entry()`.

### `_search_layer(q, entry, ef, layer)` → up to `ef` `(sim, id)` pairs, best first

Best-first search using two heaps (Python's `heapq` is a **min**-heap):

```
candidates: to explore, most similar first   -> push (-sim, id)
best:       the ef best so far, WORST on top -> push (sim, id); pop when len > ef
visited = {entry}

loop while candidates:
    pop the most similar candidate c
    if best is full and c is worse than best[0] (the worst kept): stop
    for each neighbour n of c on this layer, not visited:
        mark visited
        if best isn't full or sim(n) > best[0]: push n into both heaps (trim best to ef)
return best sorted high to low
```

### `_select(base, candidates, m)` → up to m neighbour ids

The paper's heuristic. Walk the candidates (most similar to `base` first)
and **keep c only if c is more similar to base than to every neighbour already
kept**. Top up with the best rejected ones if fewer than m were kept.

Why not just take the m most similar? On clustered data those are all in
base's own cluster, so no link ever crosses between clusters and search
gets stuck on islands. The docstring says recall drops to about 0.6.

### `_connect(node, neighbours, layer)`

Add links in both directions. If a neighbour now has more than its limit
(M0 on layer 0, M above), re-choose its links with `_select` (its current
links, sorted most similar first).

### `build(X)`

Insert the rows one at a time, as the docstring describes:
- give each new node a level with `_random_level()`
- walk down from the top with `ef=1`
- on each layer from `min(L, top)` down to 0: `_search_layer` with
  `ef_construction`, `_select`, `_connect`

**`return self`**, as with IVF.

### `search(q, k, ef)` → `(ids, sims)`

Greedy (`ef=1`) from the top layer down to layer 1, then
`_search_layer(q, entry, max(ef, k), 0)`. Return the best k.

What the tests check:
- Layer sizes shrink going up, and layer 0 holds all 2,000.
- No node has more than M0 links on layer 0, or M above.
- Recall above 0.95 with `ef=64`, and recall never drops as ef grows.
- **Fewer than N/2 comparisons per query**, counted by `n_dist`. That's the
  whole point.
- `search(X[77], 1)` finds 77.

---

## Try it

```bash
make test
make bench               # recall vs latency for all three, 10k vectors
make bench-synthetic
```

"""Nearest-neighbour search over vectors: exact, IVF, and HNSW.

Retrieval for RAG, recommendations, de-duplication: all of them turn
items into vectors and ask "which stored vectors are closest to this
one?" Exact search compares the query with every vector. It's perfect,
and it's O(N) per query. Approximate indexes give up a little **recall**
(the share of the true top-k they find) for a lot of speed:

- **IVF** (inverted file): cluster the vectors with k-means into n_lists
  buckets. At query time, scan only the nprobe buckets whose centroids
  are nearest. A cheap, coarse cut.
- **HNSW** (hierarchical navigable small world, Malkov & Yashunin 2016):
  a graph where each vector links to its near neighbours, plus sparser
  "express" layers on top. Search starts at the top, walks greedily
  downhill, drops a layer, and repeats. Most vector databases use it.

Every index here uses cosine similarity on unit vectors (normalize once,
then similarity = dot product; higher = closer).

Order of work (tests/test_vector_search.py):
    1. normalize, BruteForce.search, recall_at_k     TestBruteForce
    2. kmeans                                        TestKMeans
    3. IVFIndex                                      TestIVF
    4. HNSW                                          TestHNSW
"""

import heapq
import math
import random

import numpy as np
from typing import Dict, List, Sequence, Tuple


def normalize(
    X: np.ndarray,  # (n, d)  or (d,) for one vector
) -> np.ndarray:  # same shape, float32, rows of length 1
    """Rows scaled to length 1 (float32). An all-zero row stays zero."""
    raise NotImplementedError("normalize (TestBruteForce)")


def top_k(
    scores: np.ndarray,  # (n,)  one score per row
    k: int,
) -> np.ndarray:  # (k,) row indices, best first
    """Indices of the k highest scores, best first (np.argpartition, then
    sort just those k)."""
    raise NotImplementedError("top_k (TestBruteForce)")


class BruteForce:
    def __init__(self, X: np.ndarray) -> None:  # X: (n, d)
        self.X = normalize(X)

    def search(
        self,
        q: np.ndarray,  # (d,)  one query vector
        k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:  # ids: (k,) int, best first;  sims: (k,) float
        """Return (ids, sims) of the k most similar rows, best first."""
        raise NotImplementedError("BruteForce.search (TestBruteForce)")


def recall_at_k(
    found: Sequence[int],  # ids an index returned
    truth: Sequence[int],  # the exact top-k ids (from BruteForce)
) -> float:  # 0.0 .. 1.0
    """Share of the true neighbours that were found: |found ∩ truth| / |truth|."""
    raise NotImplementedError("recall_at_k (TestBruteForce)")


def kmeans(
    X: np.ndarray,  # (n, d)  unit vectors
    k: int,  # number of clusters
    iters: int = 20,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:  # centroids: (k, d) unit vectors;  labels: (n,) ints in 0..k-1
    """Spherical k-means on unit vectors. Return (centroids (k, d), labels (n,)).

    1. start from k distinct rows of X picked with np.random.default_rng(seed)
    2. repeat `iters` times: assign every row to the centroid with the
       highest dot product; move each centroid to the normalized mean of
       its rows (a centroid that lost all its rows keeps its old position)
    3. stop early when no label changes."""
    raise NotImplementedError("kmeans (TestKMeans)")


class IVFIndex:
    def __init__(
        self,
        n_lists: int = 64,  # number of clusters (inverted lists)
        seed: int = 0,
    ) -> None:
        self.n_lists, self.seed = n_lists, seed

    def build(self, X: np.ndarray) -> "IVFIndex":  # X: (n, d); returns self, so IVFIndex(...).build(X) works
        """normalize; kmeans into n_lists; self.lists[j] = array of the row
        ids assigned to centroid j."""
        raise NotImplementedError("IVFIndex.build (TestIVF)")

    def search(
        self,
        q: np.ndarray,  # (d,)
        k: int = 10,
        nprobe: int = 4,  # lists to scan
    ) -> Tuple[np.ndarray, np.ndarray]:  # ids: (k,) int, best first;  sims: (k,) float
        """Scan the nprobe lists whose centroids are most similar to q;
        exact top-k among their rows. Return (ids, sims)."""
        raise NotImplementedError("IVFIndex.search (TestIVF)")


class HNSW:
    """Graph search. self.graph[layer][node] = list of neighbour ids.
    Layer 0 holds every node; each layer up holds about 1/M as many."""

    def __init__(
        self,
        M: int = 16,  # max links per node above layer 0 (M0 = 2M on layer 0)
        ef_construction: int = 100,  # candidate list size while building
        seed: int = 0,
    ) -> None:
        self.M, self.M0 = M, 2 * M  # max links per node on upper layers / layer 0
        self.ef_construction = ef_construction
        self.mL = 1 / math.log(M)
        self.rng = random.Random(seed)
        self.graph = []  # list of dicts
        self.entry = None
        self.X = None
        self.n_dist = 0  # distance computations, for the benchmark

    def _sim(
        self,
        q: np.ndarray,  # (d,)
        i: int,  # node id (row of self.X)
    ) -> float:
        self.n_dist += 1
        return float(self.X[i] @ q)

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self.rng.random()) * self.mL)

    def _search_layer(
        self,
        q: np.ndarray,  # (d,)
        entry: int,  # node id to start from
        ef: int,  # how many results to keep
        layer: int,
    ) -> List[Tuple[float, int]]:  # up to ef (sim, id) pairs, best first
        """Best-first search on one layer from `entry`. Return up to ef
        (sim, id) pairs, best first.

        Keep two heaps: `candidates` (to explore, most similar first: push
        (-sim, id)) and `best` (the ef best found so far, least similar on
        top: push (sim, id), pop when it grows past ef). Pop the most
        similar candidate; if it's worse than the worst in a full `best`,
        stop. Otherwise look at its unvisited neighbours on this layer:
        each one that beats the worst in `best` (or `best` isn't full)
        goes into both heaps."""
        raise NotImplementedError("_search_layer (TestHNSW)")

    def _select(
        self,
        base: int,  # node id the links are for
        candidates: List[int],  # ids, most similar to base first
        m: int,  # how many to keep
    ) -> List[int]:  # chosen neighbour ids
        """The paper's neighbour heuristic (Algorithm 4). From `candidates`
        (ids, most similar to `base` first), keep a candidate c only if c
        is more similar to base than to every neighbour already kept; stop
        at m. If fewer than m were kept, top up with the best rejected ones.

        Why not just "the m most similar"? On clustered data those are all
        in base's own cluster, so no link ever crosses to another cluster
        and the graph falls apart into islands a search can't leave
        (try it: recall drops to ~0.6 on the test data). The heuristic
        skips candidates an already-kept neighbour covers, which leaves
        room for the long links between clusters."""
        raise NotImplementedError("_select (TestHNSW)")

    def _connect(
        self,
        node: int,
        neighbours: List[int],
        layer: int,
    ) -> None:
        """Link node <-> each neighbour on `layer`. If a neighbour now has
        more than its limit (M0 on layer 0, M above), re-choose its links
        with _select (its current links, most similar first)."""
        raise NotImplementedError("_connect (TestHNSW)")

    def build(self, X: np.ndarray) -> "HNSW":  # X: (n, d); returns self, so HNSW(...).build(X) works
        """Insert rows one by one. For each new node with level L
        (_random_level()):
        - grow self.graph so it has layers 0..L
        - the first node just becomes the entry point
        - otherwise: from the entry point, walk down from the top layer to
          L + 1 with ef=1 (greedy: the best result becomes the next entry);
          then for each layer min(L, top) .. 0: _search_layer with
          ef_construction, _select up to M (M0 on layer 0) of the results,
          _connect to them, and use the best result as the entry for the
          layer below
        - if L is above the current top, this node becomes the entry point"""
        raise NotImplementedError("HNSW.build (TestHNSW)")

    @property
    def _level_of_entry(self) -> int:
        return max(layer for layer in range(len(self.graph)) if self.entry in self.graph[layer])

    def search(
        self,
        q: np.ndarray,  # (d,)
        k: int = 10,
        ef: int = 64,  # layer-0 candidate list size (bigger = better recall, slower)
    ) -> Tuple[np.ndarray, np.ndarray]:  # ids: (k,) int, best first;  sims: (k,) float
        """Greedy (ef=1) from the top layer down to layer 1, then
        _search_layer on layer 0 with max(ef, k). Return (ids, sims) of the
        best k."""
        raise NotImplementedError("HNSW.search (TestHNSW)")


def clustered(
    n: int = 2000,
    d: int = 32,
    clusters: int = 20,
    spread: float = 0.3,
    seed: int = 0,
) -> np.ndarray:  # (n, d) float32
    """Scaffold: n vectors in `clusters` gaussian blobs: easy to reason
    about, and harder than uniform noise for an index."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, d))
    return (centers[rng.integers(0, clusters, n)] + spread * rng.standard_normal((n, d))).astype(np.float32)

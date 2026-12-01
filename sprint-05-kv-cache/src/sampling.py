"""Turning logits into a choice, and the generation loop.

Greedy decoding (always take the top token) is deterministic and dull: it
loops ("I'm a writer, and I'm a writer"). Sampling picks at random in
proportion to the model's probabilities, with three knobs:

- **temperature**: divide the logits by T before softmax. T < 1 sharpens
  (closer to greedy), T > 1 flattens (more surprising). T = 0 means greedy.
- **top-k**: only the k most likely tokens can be picked.
- **top-p** ("nucleus"): only the smallest set of top tokens whose
  probabilities add up to at least p. It adapts: when the model is sure,
  that set is 1-2 tokens; when it's unsure, it's hundreds.

Order of work (tests/test_sampling.py):
    1. apply_temperature, top_k_filter, top_p_filter     TestFilters
    2. sample                                            TestSample
    3. generate                                          TestGenerate
"""

from typing import Container, Iterator, Optional, Sequence

import numpy as np

from .kv_cache import KVCache, forward_cached


def softmax(x: np.ndarray) -> np.ndarray:  # (V,) -> (V,) probabilities summing to 1
    e = np.exp(x - np.max(x))
    return e / e.sum()


def apply_temperature(
    logits: np.ndarray,  # (V,)  one row of forward_cached's output
    temperature: float,  # > 0
) -> np.ndarray:  # (V,) float64
    """logits / temperature, as float64. (temperature > 0; 0 is handled in
    sample() as greedy.)"""
    # np.asarray turns a list (or a float32 array) into a float64 array first
    return np.asarray(logits, dtype=np.float64) / temperature


def top_k_filter(
    logits: np.ndarray,  # (V,)
    k: int,
) -> np.ndarray:  # (V,)  same values, all but the top k set to -inf
    """Return a copy with everything except the k largest logits set to
    -inf. k >= len(logits) changes nothing. (np.argpartition finds the top k
    without a full sort.)"""
    logits = np.array(logits, dtype=np.float64)  # np.array copies: the caller's array stays as it was
    if k >= len(logits):  # keeping k >= V tokens keeps them all
        return logits
    non_top_k_idx = np.argpartition(logits, -k)[:-k]
    logits[non_top_k_idx] = -np.inf
    return logits


def top_p_filter(
    logits: np.ndarray,  # (V,)
    p: float,  # 0 < p <= 1
) -> np.ndarray:  # (V,)  same values, tokens outside the nucleus set to -inf
    """Return a copy keeping the smallest set of most-likely tokens whose
    probabilities sum to >= p; the rest become -inf. Always keep at least
    the top token.

    Sort probabilities high to low, take the running total (np.cumsum), and
    keep every token up to and including the first one where the total
    reaches p."""
    # No guard on p: p = 0 is allowed and keeps just the top token
    # (step 4's shift always keeps index 0).

    filtered_logits = np.array(logits, dtype=float, copy=True)

    # 1. Sort indices in descending order along the last axis
    sorted_indices = np.argsort(filtered_logits, axis=-1)[..., ::-1]
    sorted_logits = np.take_along_axis(filtered_logits, sorted_indices, axis=-1)

    # 2. Compute numerically stable softmax probabilities on sorted logits
    shifted = sorted_logits - np.max(sorted_logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    sorted_probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    # 3. Compute cumulative probabilities
    cumulative_probs = np.cumsum(sorted_probs, axis=-1)

    # 4. Identify tokens to remove (where cumulative probability exceeds p)
    sorted_indices_to_remove = cumulative_probs > p

    # Shift the mask right by 1 so the token that pushes the sum >= p is KEPT,
    # and the very first (highest-probability) token is ALWAYS kept
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].copy()
    sorted_indices_to_remove[..., 0] = False

    # 5. Scatter the boolean mask back to the original token order and apply -inf
    indices_to_remove = np.zeros_like(sorted_indices_to_remove, dtype=bool)
    np.put_along_axis(
        indices_to_remove, sorted_indices, sorted_indices_to_remove, axis=-1
    )

    filtered_logits[indices_to_remove] = -np.inf
    return filtered_logits


def sample(
    logits: np.ndarray,  # (V,)  ONE position's logits, e.g. forward_cached(...)[-1]
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:  # one token id
    """Pick one token id from a (V,) logits vector.

    temperature == 0: return the argmax (greedy), ignoring k and p.
    Otherwise: temperature, then top-k (if given), then top-p (if given),
    then softmax, then rng.choice over the ids with those probabilities.
    rng is a np.random.Generator; default np.random.default_rng()."""
    # Greedy: the single highest logit. Filters can't change the top token, so skip them.
    if temperature == 0:
        return int(np.argmax(logits))
    if rng is None:
        rng = np.random.default_rng()

    z = apply_temperature(logits, temperature)  # (V,) float64, sharper or flatter
    if top_k is not None:
        z = top_k_filter(z, top_k)  # all but the top k -> -inf
    if top_p is not None:
        z = top_p_filter(z, top_p)  # outside the nucleus -> -inf

    probs = softmax(z)  # (V,), -inf becomes probability 0, the rest sum to 1
    # Pick one id from 0..V-1, each with its probability: an id with p = 0.3
    # comes up about 30% of the time. Filtered ids (p = 0) never come up.
    return int(rng.choice(len(probs), p=probs))


def generate(
    model: "GPT2",  # Sprint 4 model (g4.GPT2)
    ids: Sequence[int],  # the prompt's token ids
    max_new: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
    stop_ids: Container[int] = (),  # e.g. {tok.eot_id}
    cache: Optional[KVCache] = None,
) -> Iterator[int]:  # yields new token ids one at a time
    """Yield new token ids one at a time (a generator, so a server can
    stream them as they're made).

    1. prefill: forward_cached on the whole prompt; sample from the LAST row
    2. decode: forward_cached on just the token you picked; sample again
    3. stop after max_new tokens, after yielding a token in stop_ids
       (e.g. GPT-2's <|endoftext|>), or when the cache is full.

    Use one rng = np.random.default_rng(seed) for the whole call, so the
    same seed gives the same text. Make a cache with KVCache.for_model if
    none is passed."""
    rng = np.random.default_rng(seed)  # ONE rng for the whole call: same seed, same text
    if cache is None:  # (not `cache or ...`: be explicit about None)
        cache = KVCache.for_model(model)

    # 1. Prefill: the whole prompt in one call. Fills the cache with
    #    len(ids) positions and gives logits (len(ids), V). Only the LAST
    #    row predicts the next token; the others predict tokens we already have.
    logits = forward_cached(model, ids, cache)

    for n in range(max_new):
        tok = sample(logits[-1], temperature, top_k, top_p, rng)  # (V,) -> one id
        yield tok  # hand it out now, so a server can stream it

        # 3. Stop: asked-for count reached, a stop token, or no room left in
        #    the cache to feed this token back in.
        if n == max_new - 1 or tok in stop_ids or cache.length >= cache.max_len:
            return

        # 2. Decode: feed ONLY the token we just picked. The cache supplies
        #    everything before it. logits is now (1, V).
        logits = forward_cached(model, [tok], cache)

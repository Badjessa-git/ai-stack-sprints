# Session notes: KV cache and sampling (2026-11-29 / 30)

Raw notes for the Sprint 05 post (see POST.md for the outline). These say
honestly who wrote what, what was confusing, and the numbers as measured.

## Who wrote what

| Piece | Written by |
|---|---|
| `top_k_filter`, `top_p_filter`, `apply_temperature` | me. Three bugs fixed by Claude (below) |
| `KVCache.update`, `attention_cached`, `forward_cached` | Claude, inserted at my request after walking through it in chat |
| `generate`, `sample` | Claude, inserted at my request |
| Type hints + shape comments on every signature (Sprint 4 `gpt2.py`, Sprint 5 `kv_cache.py`, `sampling.py`) | Claude, at my request. Only the `def` lines changed |

Being honest for the post: by this point I was leaning on Claude for the
matrix manipulation. The concepts landed; writing the reshape/transpose/index
code from scratch didn't.

## The idea, in the order it clicked

1. **The waste.** Sprint 4's `generate_greedy` calls `forward(ids)` on the
   whole sequence for every new token, then keeps only `[-1]`. Token 401
   reruns all 400 earlier tokens through all 12 blocks.
2. **Why old rows never change.** In a block, everything except attention
   treats each row on its own: layer_norm, the qkv projection, the MLP, the
   residual add. Attention is the only place rows mix, and the causal mask
   means row i only sees rows 0..i. Adding a token can't change anything
   computed for earlier tokens.
3. **Why K and V, not Q.** The new token needs the old tokens' keys (for
   its scores) and values (to mix). An old token's query was only used to
   compute its own output row, which is already done. So: a *KV* cache.
4. **The toy proof.** 5 tokens, width 4, one head. Full attention's last row
   == (new token's q) against (cached K + new k), (cached V + new v):
   `[-0.1689 -1.1559 2.3618 0.1561]` both ways.

## The three changes from Sprint 4 attention

Everything else is the Sprint 4 code unchanged.

1. **Store and fetch.** `k_all, v_all = cache.update(layer, k, v)`: write
   the new keys into the cache, get back all of them, `(H, start + T_new, D)`.
2. **Offset mask.** `(T_new, T_all)` instead of `(T, T)`:
   `np.triu(np.ones((T_new, T_all), bool), k=start + 1)`.
   - Prefill (start = 0) gives Sprint 4's mask.
   - Decode (T_new = 1) blocks nothing: the newest token may see everything.
3. **Positions continue.** `wpe[start : start + T_new]`, not `wpe[:T]`. This
   is the classic bug: get it wrong and the output looks plausible but
   degrades, and nothing crashes.

## Things that confused me (good material for the post)

- **Concatenate vs preallocate.** My first `update` was
  `np.concatenate(self.k, k_new)`. That's wrong three ways:
  - `concatenate` takes a list: `np.concatenate([a, b], axis=1)`.
  - It returns a new array and never changes `self.k`.
  - The scaffold preallocates `self.k` as zeros, `(n_layer, H, max_len, D)`,
    and `update` writes into a slice: `self.k[layer, :, start:end, :] = k_new`.
    Concatenating copies the whole cache every token; slicing copies one token.
- **Reading a 4-D index.** `self.k[layer, :, start:end, :]` reads as
  "this layer, all heads, slots start..end, all of D".
- **`update` doesn't touch `length`.** All 12 layers write the same slots in
  one forward pass, so `advance(T_new)` happens once, after the last layer.
- **No types on the scaffold** made shapes hard to follow, so we added
  `# (T_new, C)`-style comments to every argument. Worth a line in the post:
  shapes are the real type system in this code.

## Bugs in my sampling filters

| Function | Bug | Fix |
|---|---|---|
| `apply_temperature` | `list / float` fails (the test passes a list); also not float64 | `np.asarray(logits, dtype=np.float64) / temperature` |
| `top_k_filter` | Changed the caller's array (`logits[...] = -inf` in place) | `np.array(...)` copy first |
| `top_k_filter` | `k >= len(logits)` crashed `argpartition` | return the copy early |
| `top_p_filter` | My guard raised on `p = 0`, but the test wants "always keep 1" | Removed it. The mask shift already keeps index 0 |

The mutation bug was sneaky. `test_top_k` overwrote the test file's shared
`LOGITS`, so `test_top_p` failed with `1 != 2` even though top-p was fine.
Run alone, top-p passed. **A function that mutates its input breaks tests
that have nothing to do with it.**

## generate: the details that matter

- One `rng = np.random.default_rng(seed)` per call, so the same seed gives
  the same text. A new rng inside the loop would draw the same number every time.
- `yield` each token, so `stream.py` (and the Sprint 6 server) can print words as they come.
- Stop check comes **after** `yield`, **before** the next forward pass: a
  stop token is still emitted, and a token you won't sample from is never fed in.
- Full cache: the last token can be sampled but not fed back, so stop.
  A 20-token prompt with n_ctx 24 gives at most 5 new tokens.
- The cache can't slide like Sprint 4's `ids[-n_ctx:]`: every cached key has
  its absolute position baked in from `wpe`.

## Numbers

**Speed** (`make speed`, M-series Mac, NumPy float32, 64 new tokens):

| Prompt | No cache | KV cache | Speedup |
|---|---|---|---|
| 16 tokens | 40.9 tok/s | 209.4 tok/s | 5.1× |
| 400 tokens | 5.0 tok/s | 129.2 tok/s | **25.6×** |

The gap grows with context: without the cache each token costs the whole
sequence; with it, one row. (POST.md's working title says 22×; measured was 25.6×.)

**Correctness:**
- 30/30 Sprint 5 tests pass.
- Cached greedy output == Sprint 4 greedy output, token for token.
- Largest logit difference against the uncached forward: 0.0003, which is float32 rounding.

**Memory:** 12 layers × 2 (k, v) × 768 floats = 18,432 floats per token,
about 72 KB in float32. A full 1,024-token context is about 75 MB.

## Outputs, quoted

Greedy (temperature 0), the loop:

> Albert Einstein was a great scientist, but he was also a great
> philosopher. He was a great philosopher, but he was also ...

Temperature 0.8, top-p 0.9 (Claude's run):

> Albert Einstein was a well-known physicist who came to the attention of
> the twentieth century. Einstein was a wonderful writer, and a great friend
> of my father, who was a physician. He was born in 1928. ...

Temperature 0.8, top-p 0.9 (my run):

> Albert Einstein was a great physicist. So why do you think Einstein is
> even talking about physics today? Because Einstein is the only person who
> could really understand physics. He's the only person who can understand
> it. He's the only one who can write anything. He's the only one who can
> stop people from thinking that physics is just a theory, that it's just a
> theory.
>
> And he's not saying that, either. He's saying that we can make this
> theory. We can make this theory. We can get it to work.

What these show:
- Sampling breaks greedy's exact loop, but repetition doesn't go away
  ("He's the only one…" ×3, "We can make this theory." ×2). A 124M model has
  learned that repeating is a high-probability move.
- The facts are made up ("born in 1928").
- It stops mid-sentence at the token limit unless it samples `<|endoftext|>`.

## Experiments to run for the post

Fixed seed so only the knobs change (from `sprint-05-kv-cache/`, venv active):

```bash
# temperature alone
for t in 0 0.3 0.7 1.0 1.5 2.5; do
  echo "== temperature $t"; python3 benchmarks/stream.py "Albert Einstein was a" --tokens 60 --seed 0 --temperature $t
done
# top-k at T=1
for k in 1 5 40 500; do
  echo "== top-k $k"; python3 benchmarks/stream.py "Albert Einstein was a" --tokens 60 --seed 0 --temperature 1.0 --top-k $k
done
# top-p at T=1
for p in 0.1 0.5 0.9 0.99; do
  echo "== top-p $p"; python3 benchmarks/stream.py "Albert Einstein was a" --tokens 60 --seed 0 --temperature 1.0 --top-p $p
done
# high temperature, rescued by a filter
python3 benchmarks/stream.py "Albert Einstein was a" --tokens 60 --seed 0 --temperature 1.5
python3 benchmarks/stream.py "Albert Einstein was a" --tokens 60 --seed 0 --temperature 1.5 --top-p 0.9
```

Things to check:
- `--top-k 1` matches `--temperature 0` exactly.
- Temperature 1.5 plain falls apart; with top-p 0.9 it stays readable. That's
  the case for using them together: top-p removes the 50,000-token junk tail
  that high temperature makes reachable.
- Same seed twice gives identical text.

## Open threads

- Sliding past n_ctx with a cache (re-prefill the last window when full).
- Prefill vs decode: decode is memory-bound. Compare bandwidth ÷ model size
  against the measured tokens/sec (POST.md §3).
- Sprint 7: paging the cache.

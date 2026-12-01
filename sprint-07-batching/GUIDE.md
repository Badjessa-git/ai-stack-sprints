# Sprint 07 guide: what each function takes and returns

One input → output example per function, taken from the tests. The sprint
has three parts, done in order: a simulator (A), a paged cache (B), and the
real batching engine (C), which uses both.

## The big picture

Sprint 6 served one request at a time. Every token re-reads all 124M
weights, so 4 clients share the same ~55 tokens/sec. **Batching** runs one
decode step for B requests at once: the weights are read once and used B
times. A batch of 4 costs a bit more than a batch of 1, not 4 times more.

```
 waiting queue        running batch (≤ max_batch)          finished
 ┌──┬──┬──┐         ┌──────┬──────┬──────┐
 │r5│r4│r3│ ──admit─►│  r0  │  r1  │  r2  │ ──done──► freed
 └──┴──┴──┘ prefill  └──────┴──────┴──────┘
                      one decode step = 1 token for EVERY row
```

---

## Part A: the simulator — src/sim.py

No model, no real time. A `CostModel` says how long a step takes. The tests
use `UNIT`, where **every step takes exactly 1 second**, so you can predict
every timestamp by hand.

The objects:
- **`Request(id, arrival, prompt_len, output_len)`** has the fields
  `generated`, `first_token` and `finished`, which your code fills in.
- **`Batch(prefill=[...], decode=[...])`** is what runs in one step.
  - `prefill`: new requests. Their prompt runs, and they make their **first** token.
  - `decode`: requests already running. Each makes one more token.

A scheduler has 4 methods, and `simulate()` calls them in this loop:

```
add(req)           a request arrived: put it in self.waiting
has_work()         anything waiting or running?
schedule(now)      -> the Batch to run next
complete(batch, t) the step ended at time t: update the requests' fields
```

### `StaticBatcher`: take a batch, run it until ALL of it finishes

```python
s = StaticBatcher(2)
for r in [r0, r1, r2]:          # 3 requests, each output_len 2
    s.add(r)
b = s.schedule(0)               # nothing running: start a batch of 2
                                # -> Batch(prefill=[r0, r1], decode=[])
s.complete(b, 1)                # both made token 1 at t=1
b = s.schedule(1)               # batch still going
                                # -> Batch(prefill=[], decode=[r0, r1])
                                # r2 waits until BOTH r0 and r1 are done
```

Timeline (`UNIT`, each step 1 s). Two requests at t=0 with output_len 1 and 3:

```
t=0→1  prefill [r0, r1]   both make token 1 -> first_token = 1.0 for both; r0 finished = 1.0
t=1→2  decode  [r1]       r1 token 2
t=2→3  decode  [r1]       r1 token 3 -> finished = 3.0
```

A request arriving at t=0.5 while a 4-token batch runs has to wait for the
whole batch: it starts at t=4, so its `first_token` is 5.0.

**`_advance(batch, now)`** is a stub too: the token bookkeeping both policies
share. Write it once and call it from both `complete` methods. For every
request in the batch (prefill and decode):
- if `first_token` is None, set it to `now`
- `generated += 1`
- if `generated == output_len`, set `finished = now`

`StaticBatcher.complete(batch, now)` = `_advance(batch, now)`, then, if every
request in `self.running` is finished, empty `self.running`.

### `ContinuousBatcher`: decide again every step

Each step, everything running decodes, **and** waiting requests join right
away (prefilled in that same step) as long as there's room.

```python
c = ContinuousBatcher(2)
c.add(r0); c.add(r1); c.add(r2)      # output_len 1, 3, 2
b = c.schedule(0)                    # -> prefill [r0, r1]
c.complete(b, 1)                     # r0 is done: drop it from running NOW
b = c.schedule(1)                    # -> decode [r1], prefill [r2]   (r2 took r0's seat)
```

Same late-arrival case as above: the request arriving at t=0.5 joins at the
next step, so its `first_token` is 2.0 instead of 5.0.

`ContinuousBatcher.complete(batch, now)` = `_advance(batch, now)`, then drop
the finished requests from `self.running` right away.

### `summarize(requests)`: dict of numbers

```python
r0: arrival 0.0, generated 2, first_token 1.0, finished 2.0
r1: arrival 1.0, generated 2, first_token 3.0, finished 5.0
summarize([r0, r1])
# -> {"throughput": 0.8,        # (2 + 2) tokens / (5.0 last finish - 0.0 first arrival)
#     "ttft_p50": 2.0, "ttft_p99": 2.0,          # first_token - arrival: [1.0, 2.0]
#     "latency_p50": 4.0, "latency_p99": 4.0}    # finished - arrival:    [2.0, 4.0]
```

**Percentile, "nearest rank":** sort the values, then take
`values[min(n - 1, int(q * n))]`. With 2 values, p50 is `values[int(0.5 * 2)] = values[1]`.
With 10 latencies 1..10, p50 is `sorted[5] = 6.0` and p99 is `sorted[9] = 10.0`.

---

## Part B: the paged KV cache — src/paged_kv.py

**Problem:** Sprint 5's `KVCache` reserves 1,024 positions per request up
front. A request that stops at 20 tokens still holds all 1,024.

**Fix:** one shared pool of small **blocks** (16 positions each in real use,
4 in the tests). Each sequence has a **block table**, the list of block ids
holding its positions in order:

```
position p  ->  block table[p // block_size],  slot p % block_size

block_size 4, table for sequence "a" = [5, 2, 7]
positions:  0 1 2 3 | 4 5 6 7 | 8 9
block:      ─── 5 ──┴── 2 ────┴─ 7 ...
p = 6  ->  table[6 // 4] = table[1] = block 2,  slot 6 % 4 = 2
```

The pool: `self.k`, `self.v`, each `(n_layer, num_blocks, H, block_size, D)`.

### `BlockAllocator`: which block ids are free

```python
a = BlockAllocator(3)
{a.alloc(), a.alloc(), a.alloc()}   # -> {0, 1, 2}
a.num_free                          # -> 0
a.alloc()                           # raises OutOfBlocks
a.free(1)
a.num_free, a.alloc()               # -> (1, 1)
a.free(1); a.free(1)                # second free raises ValueError (double free)
```

A list used as a stack (`pop` / `append`) plus a set of allocated ids is enough.

### `PagedKVCache.reserve(seq_id, n_new)`: get enough blocks

This makes sure the table can hold positions `[length, length + n_new)`. It
allocates blocks until `len(table) * block_size >= length + n_new`.

```python
c = PagedKVCache(n_layer=2, n_head=2, head_dim=3, num_blocks=6, block_size=4)
c.add_sequence("a")              # length 0, table []
c.reserve("a", 1);  len(c.tables["a"])   # -> 1
c.reserve("a", 4);  len(c.tables["a"])   # -> 1   (4 positions fit in one block)
c.reserve("a", 9);  len(c.tables["a"])   # -> 3   (ceil(9 / 4))
```

It's **all or nothing**. If the pool runs out partway, give back the blocks
this call took, then re-raise `OutOfBlocks`. The table ends up as it was.

### `PagedKVCache.update(seq_id, layer, k_new, v_new)`: write, then gather

This is Sprint 5's `update`, paged:
- `k_new`, `v_new` are `(H, T_new, D)` for positions `[length, length + T_new)`.
- Write position p into `self.k[layer, table[p // bs], :, p % bs, :]`.
- Return everything so far as **one contiguous** `(H, length + T_new, D)` array.

```python
k1, v1 = ...                          # (2, 6, 3): 6 positions, spans 2 blocks
c.reserve("a", 6); c.update("a", 0, k1, v1); c.advance("a", 6)
k2, v2 = ...                          # (2, 3, 3)
c.reserve("a", 3); ka, va = c.update("a", 0, k2, v2)
ka.shape                              # -> (2, 9, 3)
ka == np.concatenate([k1, k2], axis=1)   # same values, in position order
```

**Gathering:** `self.k[layer, table]` is `(n_blocks, H, bs, D)`.
`transpose(1, 0, 2, 3)` gives `(H, n_blocks, bs, D)`. `reshape(H, n_blocks * bs, D)`
merges blocks and slots into one position axis. Then cut it to
`[:, :length + T_new]`.

Like Sprint 5, `update` does **not** change the length. `advance` does that.

### `free_sequence(seq_id)`

Free every block in its table, then delete the table and the length entry.

### `SequenceView`: make one sequence look like Sprint 5's `KVCache`

Sprint 5's `forward_cached(model, ids, cache)` only uses `cache.length`,
`cache.update(layer, k, v)` and `cache.advance(n)`. A `SequenceView` gives
one paged sequence exactly those, so **your Sprint 5 code runs on paged
memory unchanged**:

```python
view = SequenceView(cache, seq_id=0, max_len=32)
forward_cached(model, ids[:6], view)      # prefill 6
forward_cached(model, [ids[6]], view)     # decode... (4 times)
view.length                               # -> 10
len(cache.tables[0])                      # -> 3   (ceil(10 / 4) with block_size 4)
```

`update(layer, k, v)`:
- **on layer 0 only**, check `length + T_new <= max_len` (else ValueError),
  then `cache.reserve(seq_id, T_new)`. Layer 0 is the first moment it knows
  how many positions are coming.
- then return `cache.update(seq_id, layer, k, v)`.

---

## Part C: real batching — src/batch_engine.py

### `batched_decode(model, tokens, views)`: one step for B sequences

**In:** B newest tokens and B views. **Out:** logits `(B, V)`. Every view advances by 1.

This is Sprint 5's `forward_cached` with `T_new = 1`, but with B rows that
belong to **different** sequences at **different** positions:

```
x = wte[tokens] + wpe[[v.length for v in views]]        (B, C)   each row at ITS position
per block:
    a = layer_norm(x)
    qkv = a @ W_qkv + b                                  (B, 3C)  ONE matmul for all B  ← the win
    q, k, v -> reshape to (B, H, D)
    for b in range(B):                                   attention can't batch: different lengths
        k_all, v_all = views[b].update(layer, k[b][:, None], v[b][:, None])   (H, L_b, D)
        scores = q[b][:, None] @ k_all.transpose(0, 2, 1) / sqrt(D)          (H, 1, L_b)
        out_b = softmax(scores) @ v_all                                       (H, 1, D) -> (C,)
    stack -> (B, C), @ c_proj, residual, then the MLP on all B rows at once
advance every view by 1; ln_f; @ wte.T                   (B, V)
```

`k[b]` is `(H, D)`. `k[b][:, None]` adds the T axis to get `(H, 1, D)`, which
is the shape `update` expects.

The test: 4 prompts of different lengths, each prefilled into its own view.
`batched_decode` must give, for each row, the same logits as
`model.forward(prompt)[-1]` (float32, shape `(4, 40)`).

### `BatchingEngine.step()`: one scheduling round

The engine thread calls this in a loop. Its docstring gives the 4 steps:

1. **Admit.** While there's room and something is waiting: make a
   `SequenceView`, prefill with Sprint 5's `forward_cached(model, seq.ids, view)`,
   sample the first token, `_emit` it, then `_finish` it or add it to `self.running`.
   If the prefill raises `OutOfBlocks`, free it, put it back at the **front** of
   `waiting`, and stop admitting.
2. **Make room.** Each running sequence whose `length % block_size == 0` needs a
   new block for its next token. If there aren't that many free blocks, `_preempt`
   the newest (`self.running[-1]`) and check again.
3. **Decode.** `batched_decode` everything running (newest token = `seq.ids[-1]`),
   then `_sample` and `_emit` each one, then `_finish` and remove the done ones.
4. **Stats.** `steps += 1`; `max_running = max(max_running, len(running))`.

The helpers are already written:
- `_sample(seq, logits)`: one token id.
- `_emit(seq, tok)`: append it, send it to the client, return True if done.
- `_finish(seq)`: free its blocks.
- `_preempt(seq)`: free its blocks and re-queue it.

What the tests check:
- 4 concurrent greedy requests give the same tokens as running each alone.
- `stats["max_running"]` reaches 4 (they really were batched), and never
  goes above `max_batch`.
- Every block is free again once all requests finish.
- With only 10 blocks, sequences get preempted (`preemptions > 0`) and the
  output **still** matches the sequential run.

---

## Try it

```bash
make test
make sim                 # static vs continuous at several load levels
make serve               # Sprint 6's server with the batching engine
make load                # compare with Sprint 6's numbers
```

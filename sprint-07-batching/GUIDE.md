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

### What's going on: the simulator in plain words

Think of the scheduler as the **front desk of a kitchen**, and the model as
a cook who works in rounds. In each round the cook makes **one token for
every request on the counter**. A round costs about the same whether the
counter holds 1 order or 8, because reading the weights is the expensive
part. That's the whole reason batching pays off.

- `self.waiting` is the line at the door: arrived, not started.
- `self.running` is the counter: the requests the cook is working on.
- `schedule(now)` is the desk deciding **what goes on the counter for
  the next round**. It answers "which requests make a token this round?"
  It doesn't change any request's fields: nothing has happened yet.
- `complete(batch, now)` is the round **ending at time `now`**. Every request
  that was in the round now has one more token, so it updates their fields
  and clears finished ones off the counter.

`simulate()` (already written) is the clock. One pass of its loop:

```
1. let in everyone whose arrival time has passed      -> add(req)
2. if nothing to do, jump the clock to the next arrival
3. batch = schedule(now)                               the desk decides
4. now += cost(batch)                                  the round takes time (1 s with UNIT)
5. complete(batch, now)                                the round's results are recorded
```

**Prefill vs decode, and why they're separate lists.** A new request
first has to read its whole prompt: that's **prefill**, and it also
produces the request's **first** token. Every round after that, the
request makes one more token from the previous one: that's **decode**.
The cost model charges them differently: prefill costs per prompt token,
decode a little per request. As far as your bookkeeping is concerned,
though, both make exactly one token per round.

**The three timestamps, and what they're for.** They become the numbers
in `summarize()`:
- `first_token`: when the user sees something appear. Minus `arrival`,
  that's **time to first token (TTFT)**, how responsive it feels.
- `finished`: when the last token arrives. Minus `arrival`, that's the
  **latency**, how long the whole answer took.
- `generated`: the token counter, which tells you when it's done
  (`generated == output_len`).

**The one difference between the two policies** is *when* the desk lets
the line in and clears the counter:
- Static: only when the counter is completely empty, so everyone on it
  has to finish first.
- Continuous: every round. Finished requests leave right away, and
  their seats are refilled from the line.

### `StaticBatcher`: take a batch, run it until ALL of it finishes

**Your job:** `schedule(now)` decides who makes a token this round.
`complete(batch, now)` records that the round happened.

**The rules of this policy** (these are what the tests check):
- A new batch starts only when **no batch is in progress**. It takes up
  to `max_batch` requests from the line, oldest first.
- A request is never in the line and in the batch at the same time.
- A request stays in `self.running` until the **whole** batch is done,
  even after it finishes itself. That's the seat-holding waste this
  policy is known for.
- A finished request never makes another token.

**Trace it by hand before coding.** `max_batch = 2`, every round takes 1 s,
and three requests arrive at t=0: r0 (output_len 1), r1 (3) and r2 (2).
The first rows are filled in. Finish the table:

| round | line before | batch before | this round runs | after the round |
|---|---|---|---|---|
| t=0→1 | r0 r1 r2 | (none) | prefill r0, r1 | r0 done at 1.0, r1 has 1 token |
| t=1→2 | r2 | r0 (done), r1 | decode r1 | r1 has 2 tokens |
| t=2→3 | ? | ? | ? | ? |
| t=3→4 | ? | ? | ? | ? |
| … | | | | |

When does r2 get its first token, and when does it finish?

<details><summary>Check your table</summary>

t=2→3 decodes r1, so r1 is done at 3.0 and the whole batch is over.
t=3→4 starts a new batch: prefill r2, so `first_token = 4.0`. t=4→5
decodes r2, so `finished = 5.0`. r2 arrived at t=0 and saw nothing for
4 seconds, because it had to wait behind r1.
</details>

**Questions to answer before you write it:**
1. In `schedule`, how can you tell "no batch in progress" from "batch in
   progress" just by looking at your lists?
2. When a batch starts, its requests must leave the line. What would happen
   on a later round if they didn't?
3. Who goes in `decode`: everyone in `self.running`? Look at round t=1→2 in
   the table.
4. In `complete`, how do you check "every request in the batch has
   finished"? Python has a built-in for "this is true for every item".

### `_advance(batch, now)`: shared bookkeeping

Both policies record a round the same way, so this is written once and
called from both `complete` methods.

**Your job:** the round just ended at `now`, and every request that was in it
made exactly one token. Work out what that means for each of the three fields:
- `generated` counts tokens. What happens to it?
- `first_token` is when the user first saw output. When should it be set,
  and how can you tell this is a request's first token?
- `finished` is when the last token arrived. How do you know this token was
  the last one?

And one question that's easy to get wrong: **which** requests in the batch made a
token? Only the ones in `decode`? Think about what a prefill round produces.

### `ContinuousBatcher`: decide again every step

**The rules of this policy:**
- Every round, **every** request in `self.running` makes a token.
- `self.running` holds only unfinished requests: a request leaves it the
  moment it finishes.
- Empty seats are refilled from the line **in the same round**, oldest first,
  and the batch never grows past `max_batch`.
- A newcomer's first round is its prefill. A request that was already running
  decodes.

**Trace it by hand: the same three requests as the static table.**

| round | line before | running before | this round runs | after the round |
|---|---|---|---|---|
| t=0→1 | r0 r1 r2 | (none) | prefill r0, r1 | r0 done at 1.0 and leaves; r1 has 1 token |
| t=1→2 | r2 | r1 | ? | ? |
| t=2→3 | ? | ? | ? | ? |

<details><summary>Check your table</summary>

t=1→2: decode r1, prefill r2 (r2 takes r0's empty seat). Afterwards r1 has
2 tokens and r2 has 1, so `first_token = 2.0`. t=2→3: decode r1 and r2, and
both finish at 3.0. Everything is done at t=3 instead of t=5, and r2 waited
1 second instead of 4.
</details>

**Questions to answer before you write it:**
1. How many seats are free this round? What if the line is shorter than
   that?
2. A request that joins this round: which list does it belong in? Run your
   code in your head on round t=1→2. Does r2 end up in `decode` too? If it
   could, what decides whether it does?
3. In `complete`, finished requests leave `self.running`. You've met the trap
   in removing items from a list while looping over that same list. How do
   you avoid it here?

Test: `tests.test_sim.TestContinuous`. The late-arrival case is the payoff: a
request arriving at t=0.5 gets its first token at 2.0 here, and at 5.0 with
static batching.

### `summarize(requests)`: dict of numbers

**What it does:** turns the timestamps into the scorecard you compare the
two policies with. Throughput is how much work the server gets done in
total; TTFT and latency are how it feels to each user. p50 is the typical
user, and p99 is the unluckiest 1%, often stuck behind a long request.
Continuous batching's big win shows up in p99.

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

**What Part B is doing, in one picture.** It works like a parking garage.
The pool is the garage with `num_blocks` numbered spaces, and each space
holds `block_size` tokens' worth of K and V. A sequence doesn't book a
whole row up front. It takes **one space at a time as it grows**, and its
block table is its list of space numbers, in order. The spaces don't have
to be next to each other: the table is what keeps them in order. When the
sequence finishes, all its spaces go back to the garage.

### `BlockAllocator`: which block ids are free

**What it does:** the garage attendant. It only tracks **which space numbers
are free**. It never touches the K/V numbers. `alloc` hands out a free id,
`free` takes one back, and both refuse mistakes: no spaces left means
`OutOfBlocks`, and returning a space that isn't checked out is a double free.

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

**What it does:** "this sequence is about to write `n_new` more positions:
make sure it has spaces for them." Most calls allocate nothing, because
the last block still has room. It only allocates when the new positions
spill past the end of the last block. It runs **before** writing, so a
full pool is discovered before any data lands in the wrong place.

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

**What it does, in two halves:**
1. **Write:** put each new position's K and V into its space, found with
   the `p // bs`, `p % bs` lookup below.
2. **Gather:** attention needs this sequence's **whole history** as one array
   in position order. So it reads the sequence's blocks in table order and
   joins them into `(H, length + T_new, D)`, exactly what Sprint 5's cache
   returned. Attention never knows the memory was in pieces.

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

**What it does:** the sequence is done (finished, or preempted to make
room), so all its spaces go back to the garage for other sequences.

Free every block in its table, then delete the table and the length entry.

### `SequenceView`: make one sequence look like Sprint 5's `KVCache`

**What it does:** an adapter. Your Sprint 5 `forward_cached` expects one
private cache per request. The view **pretends to be** that cache, and
behind the scenes passes every call to the shared paged pool for one
`seq_id`, reserving spaces just in time. So prefill reuses your Sprint 5
code without changing a line.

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

**What Part C is doing:** Part A's front desk, running a real model. Part
A decided *which* requests share a round, and Part B gave each one memory
that grows as needed. Part C runs the round for real: one decode step that
makes a token for every running request with **one** pass over the weights.

### `batched_decode(model, tokens, views)`: one step for B sequences

**What it does:** Sprint 5's one-token decode step for B requests at once.
The parts that are the same for every request (the matmuls with the
weights: QKV, `c_proj`, the MLP) run **once on all B rows stacked
together**. That's the speedup: the weights are read once instead of B
times. Attention is the one part that has to stay per request: each request
has its own history, of its own length, in its own view, so it loops over `b`.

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

**What it does:** your `ContinuousBatcher` from Part A, now in charge of
the real model and real memory. A round is: let new requests in if there's
room (and memory), make sure everyone has a space for the token they're about
to write (bumping the newest request if memory is short), run one
`batched_decode`, then hand out the tokens and clear finished requests.
Same front desk, plus one new rule: **memory**, not just seats, can be what's full.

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

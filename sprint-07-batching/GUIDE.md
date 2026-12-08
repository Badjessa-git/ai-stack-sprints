# Sprint 07 guide: continuous batching and paged memory, built from first principles

Sprint 6's server ran one request at a time, so four clients shared the same tokens per second as one, and the last in line waited 1.44 s for its first word. In this sprint we make one decode step serve many requests at once, decide every step who is in that batch, give each request memory in small pages instead of one big reservation, and take memory back from a request when we run out. These are the two ideas (Orca's continuous batching and vLLM's paged KV cache) behind every modern LLM server.

Every number in this guide comes from running the code (NumPy 2.5.5 from the repo's `.venv`) or, for timings, from the sprint README, because a training run was using this machine. The code under "The fix" passes all 31 tests.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-static-batching) · [Step 2](#step-2-continuous-batching) · [Step 3](#step-3-scoring-a-policy) · [Step 4](#step-4-a-pool-of-numbered-blocks) · [Step 5](#step-5-a-kv-cache-made-of-blocks) · [Step 6](#step-6-one-decode-step-for-b-sequences) · [Step 7](#step-7-the-engine-admit-make-room-decode) · [Step 8](#step-8-the-real-gpt-2-test) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **prefill** | Running a request's whole prompt through the model once. It fills the KV cache and produces the first new token. | a 6-token prompt: one pass over 6 positions |
| **decode step** | One pass that makes one more token, from the newest token plus the cache. | |
| **batch** | The requests that share one step. **B** is how many. | B = 4 |
| **max_batch** | The most requests allowed in one step: the number of "seats". | |
| **static batching** | Fill the seats, then run that batch until every member is done. | |
| **continuous batching** | Decide every step: finished requests leave, waiting ones join. Orca calls it iteration-level scheduling. | |
| **TTFT** | Time to first token: `first_token - arrival`. How responsive it feels. | arrived 0.5, first token 2.0 → 1.5 s |
| **latency** | `finished - arrival`: how long the whole answer took. | |
| **throughput** | Tokens generated per second, across all requests. | 154 tokens/sec |
| **p50 / p99** | The value half / 99% of requests are at or under. We use the "nearest rank" rule: no averaging of neighbours. | 1..10 → p50 6, p99 10 |
| **KV cache** | Each layer's keys and values for every position so far, kept so a decode step doesn't redo the prompt (Sprint 5). | GPT-2 small: 73,728 bytes per position |
| **block** | A fixed-size piece of the KV cache: `block_size` positions, all layers, K and V. | 16 positions in the server, 4 in the tests |
| **block table** | One sequence's list of block ids, in position order. | `[5, 2, 7]` |
| **pool** | One big array holding every block. | `(n_layer, num_blocks, H, block_size, D)` |
| **allocator** | The bookkeeper for which block ids are free. | |
| **`SequenceView`** | An adapter that makes one sequence in the paged pool look like Sprint 5's private `KVCache`. | |
| **preemption** | Taking a running request's memory away and putting it back in line. | |
| **recompute** | How a preempted request resumes: prefill its prompt *and* the tokens it already made. | |
| **memory-bound** | The step's time goes on reading bytes from memory, not on arithmetic. | decode reads all 124M weights per step |
| **H, D, C** | Heads, size of one head, model width (`C = H × D`). | GPT-2 small: 12, 64, 768 |
| **greedy** | Always pick the most likely token (`temperature=0`), so the output is deterministic. | |
| **deque** | Python's double-ended queue: `append` / `popleft` / `appendleft` are all fast. | `collections.deque` |

---

## The big picture

A decode step reads every weight once to make one token. For a (1, 768) vector that's a bad deal: the CPU waits on memory, not on arithmetic. For a (16, 768) matrix it reads the same weights once and uses them 16 times. The README's reference run (2 threads):

| Batch | Step | Tokens/sec |
|---|---|---|
| 1 | 16 ms | 63 |
| 16 | 62 ms | 258 |

16 sequences cost about 4× one sequence's step, not 16×. Two problems stand between us and that number: **who** shares a step (scheduling) and **where** each request's KV cache lives (memory).

Three requests arrive at t=0 wanting 1, 3 and 2 tokens. Two seats, every step 1 s (from the simulator):

```
            step 1   step 2   step 3   step 4   step 5   step 6
one/time    r0       r1       r1       r1       r2       r2        all done at 6
static      r0 r1    -- r1    -- r1    r2 --    r2 --              all done at 5
continuous  r0 r1    r2 r1    r2 r1                                all done at 3
                                                       -- = an empty seat
```

On the simulator's workload at 1 request/sec, one at a time manages 35 tokens/sec with a median latency of **617 s**. Continuous batching with 16 seats manages 154 tokens/sec at **8.1 s**.

Part C puts it together:

```
client threads                 engine thread, one step() per loop
 generate(ids) --> waiting -->  1 admit: prefill into a SequenceView (paged blocks)
                    (deque)     2 make room: preempt the newest if blocks are short
                                3 batched_decode(every running sequence) -> (B, V)
 <-- tokens ---- out queue <--  4 sample, emit, finish (blocks go back to the pool)
```

| Step | Functions | Tests |
|---|---|---|
| 1 | `StaticBatcher.schedule` / `complete`, `_advance` | `TestStatic` |
| 2 | `ContinuousBatcher.schedule` / `complete` | `TestContinuous` |
| 3 | `summarize` | `TestSummary`, `TestPolicies` |
| 4 | `BlockAllocator` | `TestAllocator` |
| 5 | `PagedKVCache.reserve` / `update` / `free_sequence`, `SequenceView.update` | `TestPagedCache`, `TestSequenceView` |
| 6 | `batched_decode` | `TestBatchedDecode` |
| 7 | `BatchingEngine.step` | `TestEngine`, `TestPreemption` |
| 8 | (nothing new: real GPT-2) | `tests/test_real_gpt2.py` |
| then | measure | `make sim`, `make batch-speed`, `make load` |

Steps 1–3 need nothing. Steps 4–8 import your Sprints 4, 5 and 6.

---

## Step 1: static batching
### `StaticBatcher.schedule` / `complete` / `_advance`

> **The big idea:** take up to `max_batch` waiting requests and run them together until the last one finishes.

**Before you start:** prefill, decode step and batch (see the [glossary](#glossary)).

#### The problem

We want to compare scheduling policies before touching a model. `src/sim.py` gives us a simulated clock: `simulate()` lets arrived requests in, asks the scheduler for a `Batch`, moves the clock forward by the batch's cost, and tells the scheduler the step is done:

```
loop:  add(req) for every arrival   ->  batch = schedule(now)
       now += cost(batch)           ->  complete(batch, now)
```

A `Batch` has two lists. `prefill`: new requests, whose prompt runs and who make their **first** token. `decode`: requests already running, who make one more. Either way, every request in the batch makes exactly one token. The tests use a cost model where every step takes 1 s, so we can predict every timestamp by hand.

One at a time (`max_batch=1`) is Sprint 6. On the three requests above it finishes at t=6, and r2 sees its first token at t=5.

#### The obvious attempt

Static batching keeps finished requests in `self.running` until the whole batch is over (that's what "static" means). So the obvious `schedule` decodes everything in `self.running`:

```python
# not-solution
return Batch(decode=list(self.running))     # includes finished requests
```

r0 wants 1 token and r1 wants 3. After the batch, `(generated, output_len)` is `(3, 1)` and `(3, 3)`: r0 kept making tokens nobody asked for. `test_every_request_finishes` fails (`False is not true`), and the bogus tokens even inflate static's throughput to 224 tokens/sec, above continuous's 198, so `test_continuous_beats_static_under_load` fails too.

#### The fix

```python
# inside class StaticBatcher
def schedule(self, now):
    if not self.running:                       # no batch in progress: start one
        self.running = self.waiting[: self.max_batch]
        self.waiting = self.waiting[self.max_batch :]
        return Batch(prefill=list(self.running))
    return Batch(decode=[r for r in self.running if r.finished is None])

def complete(self, batch, now):
    _advance(batch, now)
    if all(r.finished is not None for r in self.running):
        self.running = []                      # the batch is over
```

```python
def _advance(batch, now):
    for r in batch.prefill + batch.decode:     # every request in the step made one token
        if r.first_token is None:
            r.first_token = now
        r.generated += 1
        if r.generated == r.output_len:
            r.finished = now
```

1. **`if not self.running`** is how we tell "no batch in progress". It works because `complete` empties `self.running` only when every member has finished.
2. **Moving requests out of `self.waiting`.** Leave them there and the next batch takes the same requests again, forever. With three 1-token requests and two seats, the simulation never ends (we stopped it after 200,000 steps).
3. **`r.finished is None` in decode.** A finished request keeps its seat (the waste static batching is known for) but makes no tokens.
4. **`_advance` counts `prefill` too.** A prefill step makes the first token. Count only `decode` and r0 (1 token) gets its first token and finishes at 2.0 instead of 1.0, and `test_late_arrival_waits_for_the_whole_batch` gets 7.0 instead of 5.0.
5. **`all(...)` in `complete`** ends the batch only when its slowest member is done. That rule is what we'll remove in Step 2.

> **Remember:** a static batch starts only when no batch is running, keeps every member's seat until the last one finishes, and only unfinished members decode. Every request in a step, prefill or decode, makes one token.

#### Trace it

Two seats, 1 s steps. r0, r1, r2 arrive at t=0 wanting 1, 3, 2 tokens.

| step | waiting before | this step runs | after |
|---|---|---|---|
| 0→1 | r0 r1 r2 | prefill r0, r1 | r0 done at 1.0, r1 has 1 |
| 1→2 | r2 | ? | ? |
| 2→3 | ? | ? | ? |
| 3→4 | ? | ? | ? |
| 4→5 | ? | ? | ? |

<details><summary>Answers</summary>

1→2: decode r1 (r0 holds its seat). 2→3: decode r1, done at 3.0, batch over. 3→4: prefill r2, `first_token = 4.0`. 4→5: decode r2, `finished = 5.0`. r2 waited 4 s for its first token.
</details>

#### Questions

1. In `test_late_arrival_waits_for_the_whole_batch`, r0 wants 4 tokens from t=0 and r1 wants 1, arriving at t=0.5. When does r1 get its first token, and why?
   <details><summary>Answer</summary>5.0. r1 arrives during r0's batch, which runs steps 0→4. A new batch starts at t=4, and r1's prefill ends at 5.0.</details>
2. Is static batching ever worse than one at a time?
   <details><summary>Answer</summary>Not in tokens/sec here, since a step for several costs little more than for one. But a short request stuck in a batch with a long one waits for the long one's whole answer before the next batch starts: that is the latency problem Step 2 fixes.</details>

#### Further reading

- [How continuous batching enables 23x throughput in LLM inference (Anyscale)](https://www.anyscale.com/blog/continuous-batching-llm-inference): the static-batching diagram, with idle seats after short sequences finish. ~15 min.

---

## Step 2: continuous batching
### `ContinuousBatcher.schedule` / `complete`

> **The big idea:** decide the batch again every step, so a finished request's seat is refilled at once.

**Before you start:** Step 1.

#### The problem

In Step 1, r0 finished at t=1 but its seat stayed empty until t=3, and r2 waited. The model doesn't care which requests share a step: each row of the batch is independent. So nothing forces us to wait for the batch to end. The rule becomes: every step, everyone running decodes, finished requests leave, and empty seats are filled from the line, oldest first.

#### The obvious attempt

Admit the newcomers into `self.running`, then decode everything in it:

```python
# not-solution
def schedule(self, now):
    free = self.max_batch - len(self.running)
    new = self.waiting[:free]
    self.waiting = self.waiting[free:]
    self.running.extend(new)
    return Batch(prefill=new, decode=list(self.running))   # newcomers are in both lists
```

A newcomer is now in `prefill` *and* `decode`, so it makes two tokens in its first step and counts twice against the seats. `test_never_exceeds_max_batch` sees a batch of **11** with 6 seats, and r0 (4 tokens) finishes at 3.0 instead of 4.0.

#### The fix

```python
# inside class ContinuousBatcher
def schedule(self, now):
    free = self.max_batch - len(self.running)
    new = self.waiting[:free]
    self.waiting = self.waiting[free:]
    batch = Batch(prefill=new, decode=list(self.running))   # decode = who was ALREADY running
    self.running = self.running + new
    return batch

def complete(self, batch, now):
    _advance(batch, now)
    self.running = [r for r in self.running if r.finished is None]
```

1. **`free = max_batch - len(self.running)`.** `self.running` holds only unfinished requests, so this counts real empty seats. Slicing `self.waiting[:free]` takes fewer if the line is short.
2. **Build `decode` before adding the newcomers.** That's the whole fix for the attempt above: a newcomer's first step is its prefill.
3. **`complete` builds a new list** of the unfinished ones. Removing items from the list we're looping over (`for r in self.running: ... self.running.remove(r)`) skips the item after each removal: with r0 and r1 both finishing in one step, r1 stays in `self.running` one extra step. The tests don't catch this (see the maintainer notes), so it's worth getting right on purpose.
4. **`_advance` is unchanged.** Bookkeeping is the same; only who's in the batch changes.

On the three requests: r2 takes r0's seat at step 2, gets its first token at 2.0 and finishes at 3.0, versus 4.0 and 5.0 with static.

> **Remember:** every step, everyone already running decodes, the free seats go to the front of the line as prefill, and finished requests leave right after the step.

#### Trace it

Same three requests, two seats.

| step | waiting before | running before | runs | after |
|---|---|---|---|---|
| 0→1 | r0 r1 r2 | — | prefill r0, r1 | r0 done, leaves; r1 has 1 |
| 1→2 | r2 | r1 | ? | ? |
| 2→3 | ? | ? | ? | ? |

<details><summary>Answers</summary>

1→2: decode r1, prefill r2; r1 has 2, r2 has 1 (`first_token = 2.0`). 2→3: decode r1 and r2; both done at 3.0.
</details>

#### Questions

1. `test_late_arrival_joins_next_step`: r0 wants 4 tokens from t=0, r1 wants 1 from t=0.5. When does r1 get its token here?
   <details><summary>Answer</summary>2.0. At t=1 the clock lets r1 in, there's a free seat, and its prefill runs in step 1→2 alongside r0's decode. With static batching it was 5.0.</details>
2. With `max_batch=1`, how do the two policies compare?
   <details><summary>Answer</summary>They're identical: one at a time. `test_batch_of_one_is_sprint6` checks they give the same throughput.</details>
3. A request arrives while every seat is full. Can continuous batching still make it wait a long time?
   <details><summary>Answer</summary>Yes, until some running request finishes. It waits for the *first* finisher, not the last, which is why its p99 TTFT drops from 35.3 s (static) to 2.7 s in `make sim` at 1 request/sec.</details>

#### Further reading

- [Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu): the abstract names "iteration-level scheduling", this step's idea. ~3 min (the paper is ~40 min).
- [Python: `list` comprehensions](https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions): building a filtered list instead of removing in place. ~5 min.

---

## Step 3: scoring a policy
### `summarize`

> **The big idea:** reduce a run to five numbers: total throughput, and typical and worst-case TTFT and latency.

**Before you start:** TTFT, latency, throughput, p50 / p99 (see the [glossary](#glossary)).

#### The problem

Static and continuous both finish every request. To say which is better we need numbers: throughput for the server, TTFT and latency for each user. Averages hide the unlucky few, so we report p50 (typical) and p99 (worst 1%).

#### The obvious attempt

`np.percentile`:

```python
# not-solution
latency_p50 = np.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50)   # 5.5
```

`test_nearest_rank` wants **6.0**. `np.percentile` interpolates between the 5th and 6th values by default; nobody had a latency of 5.5. The test fixes a rule so the numbers are comparable: sort, then take index `min(n - 1, int(q * n))`. It's the "nearest rank" idea: always report a value that really happened.

A second trap is throughput as the average of each request's own rate. On `test_values` that gives 0.75 instead of **0.8**: it measures how fast each request went, not how much work the server did per second.

#### The fix

```python
def _nearest_rank(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(requests):
    tokens = sum(r.generated for r in requests)
    span = max(r.finished for r in requests) - min(r.arrival for r in requests)
    ttft = [r.first_token - r.arrival for r in requests]
    latency = [r.finished - r.arrival for r in requests]
    return {
        "throughput": tokens / span,
        "ttft_p50": _nearest_rank(ttft, 0.50),
        "ttft_p99": _nearest_rank(ttft, 0.99),
        "latency_p50": _nearest_rank(latency, 0.50),
        "latency_p99": _nearest_rank(latency, 0.99),
    }
```

1. **`span`** runs from the first arrival to the last finish: the wall time the server was on the hook for. `test_values`: 4 tokens over 5.0 s = 0.8.
2. **`int(q * n)`** rounds down. With 10 values, p50 is index 5 (the 6th value) and p99 is index 9.
3. **`min(n - 1, ...)`** stops p99 running off the end for small lists. With 2 values, `int(0.99 × 2) = 1` is fine; with 100 values, `int(0.99 × 100) = 99` is the last index; but `q = 1.0` would give index `n`.
4. **One helper for both metrics.** Writing the sort-and-index four times is how off-by-one bugs get in.

`TestPolicies` then runs 300 requests at 20 per second with 16 seats and checks continuous beats static on throughput, p50 latency and p99 TTFT.

> **Remember:** throughput = all tokens / (last finish − first arrival). Percentiles are nearest rank: sort, index `min(n − 1, int(q × n))`, no interpolation.

#### Trace it

Summarize the three-request runs from Steps 1–2 (all arrive at 0; outputs 1, 3, 2).

| policy | first tokens | finishes | throughput | TTFT p99 | latency p50 |
|---|---|---|---|---|---|
| one at a time | 1, 2, 5 | 1, 4, 6 | 1.0 | 5.0 | ? |
| static | 1, 1, 4 | 1, 3, 5 | ? | ? | ? |
| continuous | 1, 1, 2 | 1, 3, 3 | ? | ? | ? |

<details><summary>Answers</summary>

One at a time: latency p50 = sorted [1, 4, 6][1] = 4.0. Static: 6 tokens / 5 s = 1.2, TTFT p99 = 4.0, latency p50 = 3.0. Continuous: 6 / 3 = 2.0, TTFT p99 = 2.0, latency p50 = 3.0.
</details>

#### Questions

1. Why is p99 TTFT, not p50, where continuous batching shines?
   <details><summary>Answer</summary>Most requests arrive to a free seat under either policy. The unlucky ones arrive just after a static batch started and wait for its longest member. Continuous batching removes exactly that case: 35.3 s → 2.7 s at 1 request/sec.</details>
2. With 3 values, which index is p50? p99?
   <details><summary>Answer</summary>`int(0.5 × 3) = 1` and `min(2, int(2.97)) = 2`: the middle and the largest.</details>

#### Further reading

- [Percentile (Wikipedia)](https://en.wikipedia.org/wiki/Percentile): "The nearest-rank method", and how it differs from interpolated percentiles. ~10 min.

---

## Step 4: a pool of numbered blocks
### `BlockAllocator`

> **The big idea:** keep a stack of free block ids; hand one out on `alloc`, take it back on `free`, and refuse anything that would let two sequences share a block.

**Before you start:** KV cache, block and pool (see the [glossary](#glossary)).

#### The problem

Sprint 5's `KVCache` allocates `max_len` positions up front: `np.zeros((n_layer, H, 1024, D))` for K and again for V. For GPT-2 small, one position across all layers is 12 × 768 × 4 bytes × 2 (K and V) = **73,728 bytes**, so every request reserves **75.5 MB**. A request with a 10-token prompt and a 20-token reply uses 30 positions, 2.2 MB. The rest sits empty, and we can't admit a new request until another 75.5 MB is free.

Paging, borrowed from operating systems: cut memory into fixed blocks (16 positions, 1.18 MB each for GPT-2 small) and hand them out as a sequence grows. Before any K/V moves, something has to track which block ids are free.

#### The obvious attempt

A counter: block ids `0, 1, 2, ...` handed out in order.

```python
# not-solution
def alloc(self):
    if self.next >= self.n:
        raise OutOfBlocks()
    self.next += 1
    return self.next - 1
```

It never reuses a block. With 3 blocks: alloc three times, free block 1, alloc again: `OutOfBlocks`. A server would run out after its first few requests.

The next attempt is a list of free ids with no checks in `free`. Then a double free puts a block on the list twice:

```
a = (4 blocks); b = a.alloc()      -> 3
a.free(3); a.free(3)
a.num_free                         -> 5   (of 4 blocks)
a.alloc(), a.alloc()               -> 3, 3
```

Two sequences now write their keys into the same block and silently read each other's history. `test_double_free_raises` fails: `ValueError not raised`.

#### The fix

```python
class BlockAllocator:
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks))   # a stack: pop and append at the end
        self._used = set()

    def alloc(self):
        if not self._free:
            raise OutOfBlocks(f"all {self.num_blocks} blocks are in use")
        block = self._free.pop()
        self._used.add(block)
        return block

    def free(self, block):
        if block not in self._used:
            raise ValueError(f"block {block} is not allocated")
        self._used.remove(block)
        self._free.append(block)

    @property
    def num_free(self):
        return len(self._free)
```

1. **A list used as a stack.** `pop()` and `append()` at the end are fast, and a freed block is reused first. `BlockAllocator(6)` hands out 5, 4, 3, ...: the ids don't need to be in order, because the block table (Step 5) keeps the order.
2. **`OutOfBlocks`** is a specific error, not an `IndexError` from popping an empty list. The engine in Step 7 catches exactly this one to decide "wait" or "preempt".
3. **The `_used` set** makes `free` check in constant time that the block is really out. It catches both a double free and a block that was never allocated (`a.free(1)` on a fresh allocator).
4. **`num_free`** is a property, so callers write `a.num_free` like a field. Step 7 compares it with the number of blocks the next decode needs.

> **Remember:** the allocator only tracks ids, never data. A stack of free ids makes reuse automatic; a set of used ids makes a double free an error instead of two sequences sharing memory.

#### Trace it

`a = BlockAllocator(4)`.

| call | returns | free stack after |
|---|---|---|
| `a.alloc()` | 3 | [0, 1, 2] |
| `a.alloc()` | ? | ? |
| `a.free(3)` | — | ? |
| `a.alloc()` | ? | ? |
| `a.num_free` | ? | |
| `a.free(2)`, then `a.free(2)` | ? | |

<details><summary>Answers</summary>

2, [0, 1]. Then [0, 1, 3]. Then 3, [0, 1]. `num_free` = 2. The second `free(2)` raises `ValueError: block 2 is not allocated`.
</details>

#### Questions

1. Why is a list a fine stack here but a poor queue?
   <details><summary>Answer</summary>`pop()` and `append()` at the end are constant time. Taking from the front (`pop(0)`) shifts every element. That's why the engine's waiting line is a `deque`.</details>
2. What could go wrong if `alloc` returned ids in order but `free` didn't check?
   <details><summary>Answer</summary>Same as the attempt above: a block freed twice appears twice on the free list, and two sequences get it.</details>

#### Further reading

- [Memory paging (Wikipedia)](https://en.wikipedia.org/wiki/Memory_paging): pages, page frames and page tables; "Page faults" and "Free page queue" are this step and the next in OS form. ~15 min.

---

## Step 5: a KV cache made of blocks
### `PagedKVCache.reserve` / `update` / `free_sequence`, `SequenceView.update`

> **The big idea:** a sequence's positions live in scattered blocks; a block table maps position `p` to block `table[p // bs]`, slot `p % bs`, and reading gathers the blocks back into one array.

**Before you start:** Step 4, and reshape vs transpose (Sprint 9's glossary, or the NumPy link below).

#### The problem

The pool is two arrays, `self.k` and `self.v`, each `(n_layer, num_blocks, H, block_size, D)`. A sequence owns some blocks, listed in order in `self.tables[seq_id]`:

```
block_size 4, table for sequence "a" = [5, 2, 7]

position:  0 1 2 3 | 4 5 6 7 | 8 9
block:     ---5--- | ---2--- | -7-
p = 6  ->  table[6 // 4] = table[1] = block 2,  slot 6 % 4 = 2
```

Attention (Sprint 5) wants all of the sequence's keys as one `(H, length, D)` array in position order. So we need four things: get blocks before writing (`reserve`), write and gather (`update`), give everything back (`free_sequence`), and let Sprint 5's `forward_cached` drive it unchanged (`SequenceView.update`).

#### The obvious attempts

**`reserve` that allocates until it fits.** With 6 blocks, "a" holds 4 and "b" asks for 12 positions (3 blocks):

```python
# not-solution
while len(table) * self.block_size < self.lengths[seq_id] + n_new:
    table.append(self.allocator.alloc())
```

It takes 2 blocks, then raises `OutOfBlocks`. "b"'s table is left as `[1, 0]` and **0** blocks are free: two blocks are held by a request that can't run. `test_reserve_is_all_or_nothing` fails.

**Gather with `reshape` alone.** `self.k[layer, table]` has shape `(n_blocks, H, bs, D)`. Reshaping straight to `(H, n_blocks × bs, D)` re-reads the numbers in memory order, which is block-major. On a 2-head, 4-position sequence where head 0 holds 0..3 and head 1 holds 10..13, in 2 blocks of 2:

```
self.k[layer, table]           (2 blocks, 2 heads, 2 slots, 1)
  block 3: head 0 [0 1]  head 1 [10 11]
  block 2: head 0 [2 3]  head 1 [12 13]

.reshape(2, 4, 1)              head 0 [0 1 10 11]   head 1 [2 3 12 13]   scrambled
.transpose(1, 0, 2, 3)
   .reshape(2, 4, 1)           head 0 [0 1 2 3]     head 1 [10 11 12 13] correct
```

No error, wrong keys. Two `TestPagedCache` tests fail on the values.

**A `SequenceView` that just forwards `update`.** No blocks were reserved, so `table[p // bs]` fails: `IndexError: list index out of range`.

#### The fix

```python
# inside class PagedKVCache
def reserve(self, seq_id, n_new):
    table = self.tables[seq_id]
    need = self.lengths[seq_id] + n_new
    taken = []
    try:
        while (len(table) + len(taken)) * self.block_size < need:
            taken.append(self.allocator.alloc())
    except OutOfBlocks:
        for block in taken:
            self.allocator.free(block)
        raise
    table.extend(taken)

def update(self, seq_id, layer, k_new, v_new):
    table, length, bs = self.tables[seq_id], self.lengths[seq_id], self.block_size
    H, T_new, D = k_new.shape
    for i in range(T_new):
        p = length + i
        block, slot = table[p // bs], p % bs
        self.k[layer, block, :, slot] = k_new[:, i]
        self.v[layer, block, :, slot] = v_new[:, i]
    n = length + T_new
    k_all = self.k[layer, table].transpose(1, 0, 2, 3).reshape(H, len(table) * bs, D)[:, :n]
    v_all = self.v[layer, table].transpose(1, 0, 2, 3).reshape(H, len(table) * bs, D)[:, :n]
    return k_all, v_all

def free_sequence(self, seq_id):
    for block in self.tables.pop(seq_id):
        self.allocator.free(block)
    del self.lengths[seq_id]
```

```python
# inside class SequenceView
def update(self, layer, k_new, v_new):
    T_new = k_new.shape[1]
    if layer == 0:
        if self.length + T_new > self.max_len:
            raise ValueError(f"{self.length} + {T_new} positions > max_len {self.max_len}")
        self.cache.reserve(self.seq_id, T_new)
    return self.cache.update(self.seq_id, layer, k_new, v_new)
```

1. **`reserve` is all or nothing.** New blocks go into `taken` and join the table only at the end; on `OutOfBlocks` they go back and the error is re-raised. The caller sees either "done" or "nothing happened", which is what lets Step 7 simply retry later. Most calls allocate nothing: with `block_size` 4, `reserve(1)` then `reserve(4)` both leave one block.
2. **The write uses `p // bs` and `p % bs`.** `self.k[layer, block, :, slot]` is `(H, D)`, and `k_new[:, i]` is position `i` for every head, also `(H, D)`.
3. **The gather is index, transpose, reshape, cut.** `self.k[layer, table]` picks the blocks in table order (a copy, because `table` is a list): `(n_blocks, H, bs, D)`. `transpose(1, 0, 2, 3)` puts heads first; only then can `reshape` merge blocks and slots into one position axis. `[:, :n]` drops the unused tail of the last block. Like Sprint 5, `update` doesn't change the length: `advance` does.
4. **`free_sequence`** returns every block and forgets the sequence. `test_free_sequence` checks all 6 blocks are free again.
5. **`SequenceView` reserves on layer 0.** Sprint 5's `forward_cached` calls `update` once per layer, then `advance` once. Layer 0 is the first moment we know `T_new`, and reserving before writing means a full pool raises before any data lands. The `max_len` check keeps Sprint 5's behaviour: `test_max_len` wants `ValueError` on the 5th position of a 4-position view.

With that, Sprint 5's code runs on pages unchanged: `test_sprint5_forward_cached_runs_on_pages` prefills 6 tokens and decodes 4, matches `model.forward` to 1e-4, and ends with 3 blocks (ceil(10 / 4)).

<details><summary>Going deeper</summary>

- **The gather is a copy every step.** For a sequence at position 500, each layer copies 500 positions of K and V. vLLM's PagedAttention kernel reads the blocks in place instead; that's what the kernel exists for.
- **Reserving on every layer would also pass.** `reserve` only allocates when `length + n_new` outgrows the table, and the length doesn't change until `advance`, so calls for layers 1–11 allocate nothing. Layer 0 is just the cheapest place.
</details>

> **Remember:** position `p` lives in block `table[p // bs]`, slot `p % bs`. Reserve before writing, all or nothing. Gather by indexing with the table, then `transpose(1, 0, 2, 3)` before `reshape`, then cut to the length.

#### Trace it

A pool of 8 blocks, `block_size` 4, one new sequence. After each `reserve(n)` we `advance(n)`.

| call | length after | table after | free |
|---|---|---|---|
| `reserve(3)` | 3 | [7] | 7 |
| `reserve(1)` | ? | ? | ? |
| `reserve(1)` | ? | ? | ? |
| `reserve(6)` | ? | ? | ? |

Then: where do positions 5, 9 and 13 live (table index, slot)?

<details><summary>Answers</summary>

4, [7], 7 (position 3 fits in block 7). 5, [7, 6], 6. 11, [7, 6, 5], 5. Position 5 → index 1, slot 1; 9 → index 2, slot 1; 13 → index 3, slot 1 (a 4th block would be needed).
</details>

#### Questions

1. What's the most memory a sequence can waste with paging?
   <details><summary>Answer</summary>Less than one block: the unused slots of its last block. With 16-position blocks in GPT-2 small, under 1.18 MB, against up to 75.5 MB with Sprint 5's full reservation.</details>
2. Why must `reserve` give back the blocks it took on failure, rather than leaving them for next time?
   <details><summary>Answer</summary>Because the request might not run again soon, and those blocks are unusable by anyone meanwhile. In the attempt above, two blocks sat in a waiting request's table with 0 free.</details>
3. `update` returns a fresh array. Why does that matter for Sprint 5's attention?
   <details><summary>Answer</summary>Attention needs `(H, L, D)` in position order. The blocks are scattered in the pool, so no view of the pool has that shape; the gather builds it.</details>

#### Further reading

- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://vllm.ai/blog/2023-06-20-vllm): block tables, on-demand allocation, and waste under 4% vs 60–80% before. ~10 min.
- [NumPy: Copies and views](https://numpy.org/doc/stable/user/basics.copies.html): why indexing with a list copies, and why reshaping a transposed array does too. ~5 min.

---

## Step 6: one decode step for B sequences
### `batched_decode`

> **The big idea:** stack the B newest tokens into one `(B, C)` matrix so every weight matmul runs once for all of them; only attention loops, because each sequence has its own history.

**Before you start:** Sprint 5's `forward_cached`, and Step 5's `SequenceView`.

#### The problem

The batch's rows belong to different sequences at different positions. In the test, 4 prompts are prefilled to lengths **2, 5, 1, 3**, and their last tokens are decoded together. Each row needs its own position embedding, and each row's attention covers its own 3, 6, 2 or 4 positions.

#### The obvious attempt

Batch everything, attention too: stack the four sequences' keys and do one matmul.

```
k_all shapes for the 4 sequences:  (3, 3, 4)  (3, 6, 4)  (3, 2, 4)  (3, 4, 4)
np.stack(...)  ->  ValueError: all input arrays must have the same shape
```

The histories have different lengths, so they don't form one array (padding them would work, but that's the waste paging just removed). A second trap is one position for everyone, `wpe[views[0].length]`. Row 0 still matches (max error 2.4e-7), but rows 1–3 are off by up to **1.55** in the logits.

#### The fix

```python
def batched_decode(model, tokens, views):
    p, cfg = model.p, model.cfg
    B, C, H = len(tokens), cfg.n_embd, cfg.n_head
    D = C // H
    positions = [v.length for v in views]                   # each row at ITS position
    x = p["wte.weight"][tokens] + p["wpe.weight"][positions]  # (B, C)

    for i in range(cfg.n_layer):
        h = f"h.{i}."
        a = g4.layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], cfg.eps)
        qkv = a @ p[h + "attn.c_attn.weight"] + p[h + "attn.c_attn.bias"]  # (B, 3C): one matmul
        q = qkv[:, :C].reshape(B, H, D)
        k = qkv[:, C : 2 * C].reshape(B, H, D)
        v = qkv[:, 2 * C :].reshape(B, H, D)

        outs = []
        for b in range(B):                                   # attention: per sequence
            k_all, v_all = views[b].update(i, k[b][:, None], v[b][:, None])  # (H, L_b, D)
            scores = q[b][:, None] @ k_all.transpose(0, 2, 1) / math.sqrt(D)  # (H, 1, L_b)
            out = g4.softmax(scores, axis=-1) @ v_all        # (H, 1, D)
            outs.append(out.reshape(C))
        att = np.stack(outs)                                 # (B, C)
        x = x + att @ p[h + "attn.c_proj.weight"] + p[h + "attn.c_proj.bias"]

        m = g4.layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], cfg.eps)
        x = x + g4.mlp(m, p[h + "mlp.c_fc.weight"], p[h + "mlp.c_fc.bias"],
                       p[h + "mlp.c_proj.weight"], p[h + "mlp.c_proj.bias"])

    for view in views:
        view.advance(1)
    x = g4.layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], cfg.eps)
    return x @ p["wte.weight"].T                             # (B, V)
```

1. **`p["wpe.weight"][positions]`** with a list of B positions picks B different rows: row `b` gets the embedding for `views[b].length`, the position its new token will sit at.
2. **`a @ W` on `(B, C)`** is the win. QKV, `c_proj`, both MLP matrices and the output head each run once for all B rows, so the weights are read once. Layer norm and GELU work row by row already, so they batch for free.
3. **`k[b][:, None]`** turns `(H, D)` into `(H, 1, D)`: one new position, the shape `update` expects. The view writes it into the sequence's blocks and returns all `L_b` positions.
4. **No causal mask.** The single new token is the last position, so it may see all of its history.
5. **`math.sqrt(D)`**, not `np.sqrt(D)`. `np.sqrt` returns a float64 scalar, which makes the scores float64 and then every activation; the test fails with `dtype('float64') != float32`. Advance every view once, at the end, after all layers have written.

The test compares each row with `model.forward(prompt)[-1]`: largest difference 7.7e-7.

> **Remember:** stack the newest tokens to `(B, C)`, give each row its own position, run every weight matmul once for all rows, and loop only for attention, through each sequence's own view.

#### Trace it

The test model: C = 12, H = 3, D = 4, vocab 40, B = 4, lengths before the step 2, 5, 1, 3.

| value | shape |
|---|---|
| `x` | ? |
| `qkv` | ? |
| `q` | ? |
| `k_all` for sequence 1 | ? |
| `scores` for sequence 1 | ? |
| result | ? |

<details><summary>Answers</summary>

(4, 12); (4, 36); (4, 3, 4); (3, 6, 4), its 5 old positions plus the new one; (3, 1, 6); (4, 40). For real GPT-2 the result is (B, 50257).
</details>

#### Questions

1. Why not just call `forward_cached` once per sequence in a loop?
   <details><summary>Answer</summary>It gives the same answer but reads every weight B times. The point of batching is one read for B rows: 62 ms for 16 sequences vs 16 ms for one in the README's run, 4× not 16×.</details>
2. Attention is still a Python loop. Why doesn't that ruin the speedup?
   <details><summary>Answer</summary>Its work is small next to the weight matmuls in decode: a few hundred positions of K and V per sequence, against 124M weights shared by the batch.</details>

#### Further reading

- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): the "Bandwidth" section explains memory-bound work, which is why a bigger batch is nearly free. ~25 min.

---

## Step 7: the engine: admit, make room, decode
### `BatchingEngine.step`

> **The big idea:** Step 2's continuous policy with real memory: admit while seats and blocks last, make sure every running sequence has a slot for its next token (preempting the newest if not), then decode everyone at once.

**Before you start:** Steps 2, 5 and 6, preemption and recompute (see the [glossary](#glossary)).

#### The problem

The engine thread calls `step()` in a loop. Server threads put `Seq` records on `self.waiting` (a `deque`) and read tokens from each `Seq`'s queue. The scaffold gives the helpers: `_sample` picks a token, `_emit` appends and sends it and returns True when the sequence is done, `_finish` frees its blocks and closes its stream, and `_preempt` frees its blocks and puts it back at the **front** of the line with its tokens so far.

The new problem is that memory, not seats, can run out. In `TestPreemption` four prompts (3, 6, 2 and 4 tokens) need 5 blocks of 4 to start, but 17 to reach 12 new tokens each. The engine has 10.

#### The obvious attempt

Steps 1 and 3 only: admit, then decode. After 5 steps the lengths are 8, 11, 7 and 9 with **0** blocks free. Sequence 0's next position, 8, starts a new block, so in step 6 `batched_decode` raises `OutOfBlocks` from inside layer 0. Some sequences in the batch have already written their keys for this step and some haven't, and nothing can roll that back. The memory check has to happen *before* the decode.

#### The fix

```python
# inside class BatchingEngine
def step(self):
    n_ctx = self.model.cfg.n_ctx

    # 1. Admit: fill free seats from the front of the line
    while len(self.running) < self.max_batch:
        with self._cv:                                   # generate() appends from other threads
            if not self.waiting:
                break
            seq = self.waiting.popleft()
        view = SequenceView(self.cache, seq.id, n_ctx)
        try:
            logits = s5.kv_cache.forward_cached(self.model, seq.ids, view)
        except OutOfBlocks:
            self.cache.free_sequence(seq.id)
            with self._cv:
                self.waiting.appendleft(seq)             # first in line next time
            break
        seq.view = view
        if self._emit(seq, self._sample(seq, logits[-1])):
            self._finish(seq)
        else:
            self.running.append(seq)

    # 2. Make room: a sequence whose next position starts a new block needs one
    bs = self.cache.block_size
    while self.running:
        need = sum(1 for s in self.running if s.view.length % bs == 0)
        if self.cache.allocator.num_free >= need:
            break
        self._preempt(self.running[-1])                  # the newest gives way

    # 3. Decode: one batched step for everyone running
    if self.running:
        self.stats["max_running"] = max(self.stats["max_running"], len(self.running))
        logits = batched_decode(self.model, [s.ids[-1] for s in self.running],
                                [s.view for s in self.running])
        still_running = []
        for seq, row in zip(self.running, logits):
            if self._emit(seq, self._sample(seq, row)):
                self._finish(seq)
            else:
                still_running.append(seq)
        self.running = still_running

    # 4. Stats
    self.stats["steps"] += 1
```

1. **Admit prefills `seq.ids`, not just the prompt.** For a new request they're the same. For a preempted one, `seq.ids` is prompt + every token it already sent, so the prefill recomputes its cache and the token sampled from the last row is simply the next one. Nothing is re-sent. On `OutOfBlocks` we forget the half-made sequence, put it back at the front, and stop admitting: no point trying the next one.
2. **`length % bs == 0`** means the next position is slot 0 of a block the sequence doesn't have yet. Only those sequences need a block this step, so the check is exact.
3. **Preempt the newest, then check again.** `self.running[-1]` was admitted last and has done the least work, so recomputing it is cheapest. One preemption frees all its blocks; the loop repeats until the decode fits.
4. **`with self._cv`** around every touch of `self.waiting`, because `generate()` appends to it from server threads.
5. **Rebuild `self.running`** from the unfinished, as in Step 2. `_finish` frees each finished sequence's blocks at once, so they're available next step.

In `TestPreemption` this gives 16 steps, 2 preemptions, outputs identical to running each prompt alone, and all 10 blocks free at the end.

> **Remember:** admit while seats and blocks last; before decoding, count the sequences about to start a block and preempt the newest until they fit; then one `batched_decode` for everyone. A preempted request keeps its tokens and recomputes its cache when it returns.

#### Trace it

`TestPreemption`, as it really ran. "running" lists (sequence, length) after the step.

| step | running after | waiting | free | what happened |
|---|---|---|---|---|
| 1 | (0,4) (1,7) (2,3) (3,5) | — | 4 | all four admitted and decoded once |
| 5 | (0,8) (1,11) (2,7) (3,9) | — | 0 | |
| 6 | (0,9) (1,12) (2,8) | 3 | 2 | ? |
| 7–9 | lengths +1 each step | 3 | 0 | ? |
| 10 | (0,13) (1,16) | 2, 3 | 2 | ? |
| 11 | — | 2, 3 | 10 | ? |
| 12 | (3,11) | — | 7 | ? |

<details><summary>Answers</summary>

- 6: sequence 0 is at 8, a new block, with 0 free. Sequence 3 (newest, length 9, 6 tokens made, 3 blocks) is preempted; 3 blocks free, 1 used by the decode.
- 7–9: admitting 3 needs `reserve(10)`: 3 blocks with 2, then 0, free, so `OutOfBlocks` and it stays first in line.
- 10: sequence 2 (length 11, 10 tokens made) is preempted to make room.
- 11: admitting 2 needs 12 positions (3 blocks) with 2 free; it waits. 0 and 1 decode their 12th token and finish, so all 10 blocks come back.
- 12: 2 and 3 are both admitted by recompute. 2 finishes in the same step's decode; 3 carries on alone until step 16.
</details>

#### Questions

1. Why does preemption not change the output, even with sampling?
   <details><summary>Answer</summary>Recompute rebuilds exactly the same cache from the same tokens, and each `Seq` keeps its own random generator, which has already been advanced by the tokens it sampled. The next token comes from the same logits and the same generator state.</details>
2. Why is the preempted request put at the front of the line, not the back?
   <details><summary>Answer</summary>It has already waited and already sent tokens to its client. At the back, a stream of new arrivals could keep it from ever finishing.</details>
3. vLLM can also *swap*: copy a preempted request's blocks to CPU memory and back. Why does this sprint only recompute?
   <details><summary>Answer</summary>Our KV cache is already in CPU memory; there's nowhere cheaper to put it. On a GPU, swapping trades GPU memory for a copy over the bus.</details>

#### Further reading

- [Efficient Memory Management for LLM Serving with PagedAttention (arXiv 2309.06180)](https://arxiv.org/abs/2309.06180): the vLLM paper's abstract: OS-style paging for the KV cache, and 2–4× the throughput of Orca. ~3 min.
- [Python: `collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque): `popleft` and `appendleft` in constant time, and thread-safe appends. ~5 min.

---

## Step 8: the real GPT-2 test

> **The big idea:** with real GPT-2 behind Sprint 6's server, four concurrent requests give exactly the text each gives alone, and they really share decode steps.

`tests/test_real_gpt2.py` starts `serve_batched.py`'s server (Sprint 6's server with its one-request lock replaced by a no-op), sends four prompts one at a time, then all four at once, greedy, 8 tokens each:

| Prompt | Completion (alone = together) |
|---|---|
| "Albert Einstein was a" | " great scientist, but he was also a" |
| "The capital of France is" | " the capital of the French Republic, and" |
| "Once upon a time" | ", the world was a place of great" |
| "Hello, my name is" | " John. I'm a writer, and" |

In our run of the same four prompts through the engine, `max_running` reached 4, with 0 preemptions.

**What it tells you:** batching changed nothing but speed. The engine's default pool holds `max_batch` full contexts (256 blocks of 16 for `max_batch=4`, 302 MB of K and V), so the server never preempts; the preemption path is proven by `TestPreemption`.

> **Remember:** the same text alone or together, and `max_running > 1` proves the requests shared steps.

#### Questions

1. Why does the test use greedy decoding?
   <details><summary>Answer</summary>So "alone" and "together" must give exactly the same text. With sampling and no seed, they'd differ for reasons that have nothing to do with batching.</details>
2. How many blocks would `max_batch=8` allocate by default, and how much memory?
   <details><summary>Answer</summary>8 × (1024 / 16) = 512 blocks × 1,179,648 bytes = 604 MB. A smaller `num_blocks` would admit as many requests with less memory, relying on preemption for the rare long ones.</details>

---

## Running the benchmarks

A training run was using this machine, so `make batch-speed` and `make load` were **not** re-run; their numbers below are the sprint README's. `make sim` uses a simulated clock, so its numbers don't depend on the machine; we ran it here (M4 Pro, 2026-12-08) and it matches the README exactly.

### `make sim`

```
max_batch 16, 400 requests, prompts 20-200, outputs 10-300 tokens

req/s  policy        tokens/sec  latency p50  TTFT p99
  0.5  one-at-a-time         35       409.1s    929.4s
  0.5  static                77         9.8s     11.6s
  0.5  continuous            77         5.4s      0.5s

    1  one-at-a-time         35       616.7s   1311.5s
    1  static               145        20.5s     35.3s
    1  continuous           154         8.1s      2.7s

    2  one-at-a-time         35       720.5s   1502.8s
    2  static               154        94.2s    191.7s
    2  continuous           199        48.5s    101.1s

    4  one-at-a-time         35       772.4s   1598.4s
    4  static               155       141.1s    285.1s
    4  continuous           200        97.5s    194.4s
```

- **req/s:** arrival rate. Requests average 151 output tokens.
- **tokens/sec, latency p50, TTFT p99:** Step 3's `summarize`. Simulated time from `CostModel` (25 ms per step + 2.3 ms per decoding sequence + 1.5 ms per prompt token, fitted to the reference `batch_speed` run), so these are fixed.
- One at a time is capped at about 35 tokens/sec whatever the load: 1 / 27.3 ms per step, less prefill.

**What this tells you:** at light load (0.5/s) both batchers keep up, but continuous cuts p99 TTFT from 11.6 s to 0.5 s; past 2/s static saturates at about 155 tokens/sec while continuous reaches 200, because its seats are never held by finished requests.

### `make batch-speed` (README, reference solution, dev Mac, 2 threads)

| Batch | Step | Tokens/sec |
|---|---|---|
| 1 | 16 ms | 63 |
| 4 | 37 ms | 109 |
| 8 | 47 ms | 171 |
| 16 | 62 ms | 258 |

- **Step:** one `batched_decode` on real GPT-2, 64-token prompts. **Tokens/sec:** B / step time. Times depend on the machine; compare ratios.
- Batch 1 is extra fast: one row uses a matrix-*vector* routine. From 2 rows it's matrix-matrix.

**What this tells you:** decode is memory-bound, so 16× the rows costs 3.9× the time.

### `make load` (README)

Run `make serve` in one terminal and `make load` in another. Sprint 6's load test sends 24 tokens per request from 1, 4 and 8 concurrent clients.

Reference solution, dev Mac, 2 threads, against Sprint 6:

| Clients | Sprint 6 tokens/sec | Batched tokens/sec | Sprint 6 TTFT max | Batched TTFT max |
|---|---|---|---|---|
| 1 | 55 | 53 | 0.02 s | 0.03 s |
| 4 | 55 | 101 | 1.44 s | 0.08 s |
| 8 | — | 141 | — | 0.27 s |

The owner's run (M4 Pro, 2026-12-02, `serve_batched.py`'s default 4 threads, **measured while the Sprint 6.5 training run was using the machine**):

| Clients | TTFT p50 | TTFT max | Latency p50 | Latency max | Tokens/sec |
|---|---|---|---|---|---|
| 1 | 0.06 s | 0.06 s | 0.27 s | 0.27 s | 124.1 |
| 4 | 0.05 s | 0.08 s | 0.55 s | 0.55 s | 237.9 |
| 8 | 0.06 s | 0.11 s | 0.76 s | 0.76 s | 348.1 |

- **TTFT:** request sent to first streamed token. **Latency:** to the last. **Tokens/sec:** all clients together.
- The two tables used different thread counts (2 vs 4) and load, so compare ratios within a table, not across them.

**What this tells you:** with batching, 4 clients get about 1.9× the throughput of 1 client in both tables, and TTFT stays near one step instead of growing with the queue (1.44 s → 0.08 s at 4 clients).

#### Questions

1. Why does the simulator's one-at-a-time row barely change from 0.5 to 4 requests/sec?
   <details><summary>Answer</summary>It's already saturated at 0.5/s: each request takes about 4.3 s (151 tokens × 27.3 ms, plus about 0.2 s of prefill), so arrivals every 2 s pile up. Throughput is capped by one sequence per step; only the queue (and latency) grows.</details>
2. In the reference load test, 1 client gets 53 tokens/sec batched vs 55 with Sprint 6. Why could batching be slightly slower for a single client?
   <details><summary>Answer</summary>The paged gather copies the cache every step, and the engine adds a thread hand-off. With one client there's nothing to share the weight reads with, so those costs aren't paid back.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `StaticBatcher` / `_advance`

| Step | Purpose | Without it |
|---|---|---|
| move requests out of `waiting` | each request runs once | the same batch forever (stopped at 200,000 steps) |
| decode only `finished is None` | finished members make no tokens | r0 makes 3 tokens for `output_len` 1 |
| `_advance` counts prefill | the prefill step makes token 1 | first token 2.0 instead of 1.0; 7.0 instead of 5.0 |

### `ContinuousBatcher`

| Step | Purpose | Without it |
|---|---|---|
| `decode` built before adding newcomers | a newcomer's first step is prefill only | batch of 11 with 6 seats |
| new list of unfinished in `complete` | finished leave at once | remove-while-looping keeps one for an extra step |

### `summarize`

| Step | Purpose | Without it |
|---|---|---|
| tokens / (last finish − first arrival) | server-wide rate | mean per-request rate: 0.75 instead of 0.8 |
| `values[min(n-1, int(q*n))]` | nearest rank | `np.percentile`: 5.5 instead of 6.0 |

### `BlockAllocator`

| Step | Purpose | Without it |
|---|---|---|
| free-id stack | reuse freed blocks | counter: `OutOfBlocks` right after a free |
| `_used` check in `free` | catch double frees | one block handed to two sequences (`num_free` 5 of 4) |

### `PagedKVCache` / `SequenceView`

| Step | Purpose | Without it |
|---|---|---|
| `reserve` all or nothing | failed reserve changes nothing | 2 blocks stuck in a waiting request, 0 free |
| `transpose(1, 0, 2, 3)` before `reshape` | positions in order per head | heads interleaved: `[0 1 10 11]` |
| view reserves on layer 0 | blocks exist before the write | `IndexError: list index out of range` |
| `max_len` check | Sprint 5's limit | `test_max_len`: `ValueError not raised` |

### `batched_decode`

| Step | Purpose | Without it |
|---|---|---|
| `wpe[positions]` per row | each row at its own position | rows 1–3 off by up to 1.55 |
| per-sequence attention loop | histories differ in length | `np.stack`: `ValueError: all input arrays must have the same shape` |
| `math.sqrt` | keep float32 | `dtype('float64') != float32` |

### `BatchingEngine.step`

| Step | Purpose | Without it |
|---|---|---|
| make room before decode | never run out mid-step | `OutOfBlocks` inside step 6's decode |

---

## Notes on the scaffold (for the maintainer)

- **Remove-while-looping in `ContinuousBatcher.complete` passes every test.** With r0 and r1 finishing in the same step, r1 stays in `self.running` one extra step (`running after: [(1, finished 1), (2, None)]`). On `make sim`'s 1 req/s workload all five numbers are identical to the correct version, so it is invisible in practice too. A test with two requests finishing together and a third waiting would catch it.
- **The admit-path `OutOfBlocks` handling is weakly tested.** It does run in `TestPreemption` (steps 7–11), but dropping `self.cache.free_sequence(seq.id)` there, or appending the sequence to the back instead of the front, still gives 16 steps, 2 preemptions, matching outputs and 10 free blocks. (`reserve` is all or nothing, so only an empty table entry would leak.)
- **Preempting the oldest (`running[0]`) also passes `TestPreemption`**: same 16 steps and 2 preemptions here.
- **A failing `TestPreemption` hangs the test process.** When `step()` raises (e.g. no make-room step: `OutOfBlocks` after 5 steps), the test reports the error but its client threads are non-daemon and block forever on `out.get()`, so `make test` never exits.
- **The tiny test model's greedy outputs are mostly one token.** Sequences 0–2 produce token 25 eleven or twelve times in 12; only sequence 3 varies. "Concurrent equals sequential" is a weaker check than it looks.
- **Thread counts differ across the README's numbers.** The reference `batch_speed` and `load` tables used `VECLIB_MAXIMUM_THREADS=2`; `serve_batched.py` sets 4 by default (`os.environ.setdefault`), and `benchmarks/batch_speed.py` sets nothing (the library default). The owner's 124 / 238 / 348 tokens/sec (4 threads, during training) and the reference 53 / 101 / 141 (2 threads) can't be compared directly; the README's "open question" (124 vs Sprint 6's 191) may partly be this.
- **`make serve` never preempts with the default pool.** `num_blocks` defaults to `max_batch` full contexts: 512 blocks, 604 MB of K and V for `max_batch=8`, all allocated up front with `np.zeros`. Paging's memory saving doesn't show in the server unless `num_blocks` is lowered.
- **`CostModel`'s docstring says B=4 is ~37 ms**; the fitted model gives 34.2 ms (25 + 4 × 2.3). B=16 matches (61.8 vs 62 ms).
- **The Makefile calls `python3`**, not the repo's `.venv`; the guide's numbers used `.venv/bin/python` (NumPy 2.5.5).
- `make sim` output matched the README's simulator table exactly (it's deterministic).

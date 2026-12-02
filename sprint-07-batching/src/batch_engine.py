"""Part C: continuous batching for real, behind Sprint 6's server.

Two pieces:

1. batched_decode: ONE decode step for B sequences at once. Every
   Linear layer (qkv, attention output, both MLP matrices, the head) runs
   as a single (B, C) @ W matmul, so the weights are read once for all B
   sequences. That's the entire win. Attention can't be batched the same
   way, because each sequence has its own length and its own cache, so it
   loops over sequences. It's small next to the matmuls.

2. BatchingEngine: Part A's ContinuousBatcher, with Part B's paged
   memory, running in a background thread. Server threads call
   engine.generate(ids, req) (the Sprint 6 engine interface) and get
   tokens from a queue. The engine thread loops on step(): admit,
   prefill, one batched decode, hand out tokens, retire the finished.

When memory runs out mid-decode, it **preempts**: it frees the newest
sequence's blocks and puts it back at the front of the queue with
everything it has generated so far. When it's re-admitted, its prefill
recomputes those tokens and it carries on. The client never notices
(vLLM's "recompute" preemption).

Order of work (tests/test_batch_engine.py):
    1. batched_decode            TestBatchedDecode
    2. BatchingEngine.step       TestEngine, TestPreemption
"""

import collections
import math
import queue
import threading
from dataclasses import dataclass

import numpy as np

from .deps import sprint
from .paged_kv import OutOfBlocks, PagedKVCache, SequenceView
from typing import Iterator, List, Optional, Tuple

g4 = sprint("sprint-04-gpt2").gpt2
s5 = sprint("sprint-05-kv-cache")


def batched_decode(
    model: "GPT2",  # Sprint 4 model: model.p, model.cfg
    tokens: List[int],  # (B,)  each sequence's newest token
    views: List[SequenceView],  # B views, same order as tokens
) -> np.ndarray:  # (B, V)  one row of logits per sequence
    """tokens: B ints (each sequence's newest token). views: B
    SequenceViews (same order). Returns logits (B, V) and advances every
    view by 1.

    Like Sprint 5's forward_cached with T_new = 1, but with B rows:
    - x = wte[tokens] + wpe[each view's length]      (B, C)
    - per block: layer_norm, qkv = x @ W + b for ALL rows at once (B, 3C),
      split into q, k, v of shape (B, H, D)
    - attention, per sequence b: views[b].update(layer, k[b][:, None],
      v[b][:, None]) gives (H, L_b, D); scores = q[b] (H, 1, D) @ kᵀ; no
      mask needed (the newest token may see everything); softmax; @ v
    - stack the B results to (B, C), then c_proj, residual, then the MLP
      on all rows at once
    - after the last block, advance every view by 1; ln_f; tied head.
    Keep float32 (math.sqrt: see Sprint 4)."""
    p, cfg = model.p, model.cfg
    B, C, H = len(tokens), cfg.n_embd, cfg.n_head
    D = C // H

    # each row: its token's embedding + ITS OWN position
    positions = [v.length for v in views]  # (B,)
    x = p["wte.weight"][tokens] + p["wpe.weight"][positions]  # (B, C)

    for i in range(cfg.n_layer):
        h = f"h.{i}."

        # --- attention half ---
        a = g4.layer_norm(x, p[h + "ln_1.weight"], p[h + "ln_1.bias"], cfg.eps)
        qkv = (
            a @ p[h + "attn.c_attn.weight"] + p[h + "attn.c_attn.bias"]
        )  # (B, 3C)  one matmul for all B
        q = qkv[:, :C].reshape(B, H, D)  # (B, H, D)
        k = qkv[:, C : 2 * C].reshape(B, H, D)
        v = qkv[:, 2 * C :].reshape(B, H, D)

        outs = []
        for b in range(B):  # per sequence: own history
            k_all, v_all = views[b].update(
                i, k[b][:, None], v[b][:, None]
            )  # (H, L_b, D)
            scores = (
                q[b][:, None] @ k_all.transpose(0, 2, 1) / math.sqrt(D)
            )  # (H, 1, L_b)
            out = g4.softmax(scores, axis=-1) @ v_all  # (H, 1, D)
            outs.append(out.reshape(C))  # (C,)  heads side by side
        att = np.stack(outs)  # (B, C)
        x = x + att @ p[h + "attn.c_proj.weight"] + p[h + "attn.c_proj.bias"]

        # --- MLP half: all B rows at once ---
        m = g4.layer_norm(x, p[h + "ln_2.weight"], p[h + "ln_2.bias"], cfg.eps)
        x = x + g4.mlp(
            m,
            p[h + "mlp.c_fc.weight"],
            p[h + "mlp.c_fc.bias"],
            p[h + "mlp.c_proj.weight"],
            p[h + "mlp.c_proj.bias"],
        )

    for view in views:
        view.advance(1)
    x = g4.layer_norm(x, p["ln_f.weight"], p["ln_f.bias"], cfg.eps)
    return x @ p["wte.weight"].T


@dataclass
class Seq:
    id: int
    ids: list  # prompt + every token generated so far
    prompt_len: int
    max_new: int  # tokens to generate in total
    req: object  # Sprint 6's CompletionRequest (temperature, top_p, ...)
    out: queue.Queue  # tokens for the client; None = finished
    rng: np.random.Generator
    view: SequenceView = None

    @property
    def generated(self) -> int:  # tokens made so far (ids minus prompt)
        return len(self.ids) - self.prompt_len


class BatchingEngine:
    def __init__(
        self,
        model: "GPT2",
        tokenizer: "GPT2Tokenizer",
        max_batch: int = 8,  # most sequences decoding at once
        num_blocks: Optional[int] = None,  # default: room for max_batch full contexts
        block_size: int = 16,
        name: str = "gpt2",
        start: bool = True,  # start the engine thread (tests pass False and call step())
    ) -> None:
        self.model, self.tok, self.name = model, tokenizer, name
        self.eot_id = tokenizer.eot_id
        self.max_batch = max_batch
        n_ctx = model.cfg.n_ctx
        # default: enough blocks for max_batch full contexts
        num_blocks = num_blocks or max_batch * -(-n_ctx // block_size)
        self.cache = PagedKVCache.for_model(model, num_blocks, block_size)
        self.waiting = collections.deque()
        self.running = []
        self.stats = {"steps": 0, "max_running": 0, "preemptions": 0}
        self._next_id = 0
        self._cv = threading.Condition()
        self._stop = False
        if start:
            threading.Thread(target=self._loop, daemon=True).start()

    # ---- the Sprint 6 engine interface ----------------------------------

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text)

    def token_bytes(self, i: int) -> bytes:
        return self.tok.token_bytes(i)

    def generate(
        self,
        ids: List[int],  # prompt token ids
        req: "CompletionRequest",  # Sprint 6's request: max_tokens, temperature, top_p, seed, ...
    ) -> Iterator[int]:  # yields new token ids
        """Queue the request; yield its tokens as the engine thread makes
        them. Safe to call from many threads at once."""
        room = self.model.cfg.n_ctx - len(ids)
        if room <= 0 or not ids:
            return
        out = queue.Queue()
        with self._cv:
            seq = Seq(
                self._next_id,
                list(ids),
                len(ids),
                min(req.max_tokens, room),
                req,
                out,
                np.random.default_rng(req.seed),
            )
            self._next_id += 1
            self.waiting.append(seq)
            self._cv.notify()
        while True:
            tok = out.get()
            if tok is None:
                return
            yield tok

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not (self.waiting or self.running or self._stop):
                    self._cv.wait()
                if self._stop:
                    return
            self.step()

    # ---- helpers for step() -----------------------------------------------

    def _sample(
        self,
        seq: Seq,
        logits: np.ndarray,  # (V,)  one row
    ) -> int:
        r = seq.req
        return s5.sampling.sample(
            logits, r.temperature, r.top_k, r.top_p if r.top_p < 1.0 else None, seq.rng
        )

    def _emit(self, seq: Seq, tok: int) -> bool:  # True = sequence is done
        """Record and send one token. Returns True if the sequence is done."""
        seq.ids.append(tok)
        seq.out.put(tok)
        return tok == self.eot_id or seq.generated >= seq.max_new

    def _finish(self, seq: Seq) -> None:
        self.cache.free_sequence(seq.id)
        seq.view = None
        seq.out.put(None)

    def _preempt(self, seq: Seq) -> None:
        """Free its memory; back to the FRONT of the queue, keeping its
        tokens so far. Re-admission prefills seq.ids (prompt + generated)."""
        self.cache.free_sequence(seq.id)
        seq.view = None
        self.running.remove(seq)
        with self._cv:
            self.waiting.appendleft(seq)
        self.stats["preemptions"] += 1

    # ---- the scheduler ----------------------------------------------------

    def step(self) -> None:
        """One scheduling round.

        1. Admit: while len(self.running) < max_batch and something is
           waiting (popleft under self._cv): give it a SequenceView(
           self.cache, seq.id, n_ctx) and prefill it with Sprint 5's
           s5.kv_cache.forward_cached(model, seq.ids, view). If that raises
           OutOfBlocks: free_sequence(seq.id), put the seq back at the
           front of self.waiting, and stop admitting. Otherwise sample a
           token from the last row, _emit it, and either _finish it (done)
           or add it to self.running.

           A preempted sequence comes back with generated > 0: its prefill
           covers prompt + generated, and the token sampled from it is
           simply the next one. Nothing gets re-sent.

        2. Make room: every running sequence needs 1 more position. If
           self.cache.allocator.num_free < the number of sequences whose
           next position starts a new block (length % block_size == 0),
           _preempt the most recently admitted sequence (self.running[-1])
           and check again.

        3. Decode: if anything is running, batched_decode all of them
           (newest token = seq.ids[-1]), sample one token each, _emit, and
           _finish + remove the done ones.

        4. stats: "steps" += 1; "max_running" = max(itself, len(running))
           as measured during the decode."""
        n_ctx = self.model.cfg.n_ctx

        # 1. Admit: fill free seats from the front of the line
        while len(self.running) < self.max_batch:
            with self._cv:  # generate() appends from other threads
                if not self.waiting:
                    break
                seq = self.waiting.popleft()
            view = SequenceView(self.cache, seq.id, n_ctx)
            try:
                logits = s5.kv_cache.forward_cached(
                    self.model, seq.ids, view
                )  # (len(ids), V)
            except OutOfBlocks:
                self.cache.free_sequence(seq.id)  # forget the half-made sequence
                with self._cv:
                    self.waiting.appendleft(seq)  # first in line next time
                break  # no memory: stop admitting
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
            self._preempt(self.running[-1])  # newest gives way

        # 3. Decode: one batched step for everyone running
        if self.running:
            self.stats["max_running"] = max(
                self.stats["max_running"], len(self.running)
            )
            logits = batched_decode(
                self.model,
                [s.ids[-1] for s in self.running],  # (B,) newest tokens
                [s.view for s in self.running],
            )  # -> (B, V)
            still_running = []
            for seq, row in zip(self.running, logits):
                if self._emit(seq, self._sample(seq, row)):
                    self._finish(seq)
                else:
                    still_running.append(seq)
            self.running = still_running

        # 4. Stats
        self.stats["steps"] += 1

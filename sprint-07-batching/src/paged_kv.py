"""Part B: a paged KV cache (the idea behind vLLM's PagedAttention).

Sprint 5's cache preallocates max_len positions for every request. With
many requests that's ruinous: a request that stops after 20 tokens still
holds 1,024 slots, and you can't admit a new request until memory for
its *worst case* is free. Most of the memory is reserved and empty.

Paging fixes it the way an operating system does. The cache is one big
pool of fixed-size **blocks** (here 16 positions each). A sequence owns a
**block table**, the list of block ids holding its positions in order:

    position p lives in block  table[p // block_size],  slot  p % block_size

A sequence takes a new block only when it fills its last one, and gives
every block back the moment it finishes. Waste is at most one partly
filled block per sequence.

Order of work (tests/test_paged_kv.py):
    1. BlockAllocator                          TestAllocator
    2. PagedKVCache.reserve / update / free    TestPagedCache
    3. SequenceView                            TestSequenceView
       (the adapter that lets Sprint 5's forward_cached run on a paged
       sequence, unchanged)
"""

import numpy as np
from typing import Dict, List, Tuple


class OutOfBlocks(RuntimeError):
    """No free block: the scheduler must wait (or preempt someone)."""


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        """Track which of num_blocks block ids are free. A list used as a
        stack is enough: alloc pops, free pushes."""
        self._stack = [i for i in range(num_blocks)]
        self._allocated = set()
        self.num_blocks = num_blocks

    def alloc(self) -> int:  # a free block id
        """Return a free block id. Raise OutOfBlocks if there is none."""
        if not self._stack:
            raise OutOfBlocks()

        block = self._stack.pop()
        self._allocated.add(block)
        return block

    def free(self, block: int) -> None:
        """Return a block to the pool. Freeing a block that isn't
        allocated is a bug in the caller: raise ValueError."""
        if not block in self._allocated:
            raise ValueError(f"block {block} is not allocated")

        self._stack.append(block)
        self._allocated.remove(block)

    @property
    def num_free(self) -> int:
        return len(self._stack)


class PagedKVCache:
    def __init__(
        self,
        n_layer: int,  # 12 for GPT-2 small
        n_head: int,  # H (12)
        head_dim: int,  # D (64)
        num_blocks: int,  # blocks in the shared pool
        block_size: int = 16,  # positions per block (bs)
        dtype: type = np.float32,
    ) -> None:  # self.k, self.v: (n_layer, num_blocks, H, bs, D)
        # the pool: one array per K and V, every layer, every block
        self.k = np.zeros((n_layer, num_blocks, n_head, block_size, head_dim), dtype)
        self.v = np.zeros_like(self.k)
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.tables = {}  # seq_id -> [block ids]
        self.lengths = {}  # seq_id -> positions filled

    @classmethod
    def for_model(
        cls, model: "GPT2", num_blocks: int, block_size: int = 16
    ) -> "PagedKVCache":
        c = model.cfg
        return cls(c.n_layer, c.n_head, c.n_embd // c.n_head, num_blocks, block_size)

    def add_sequence(self, seq_id: int) -> None:
        self.tables[seq_id] = []
        self.lengths[seq_id] = 0

    def reserve(
        self,
        seq_id: int,
        n_new: int,  # positions about to be written
    ) -> None:
        """Make sure the sequence has blocks for positions
        [length, length + n_new): allocate blocks until
        len(table) * block_size >= length + n_new.

        All or nothing: if the allocator runs out partway, give back the
        blocks this call took, then re-raise OutOfBlocks."""
        L = self.lengths[seq_id]
        M = L + n_new
        Z = len(self.tables[seq_id])

        block_ids = []
        while Z * self.block_size < M:
            try:
                block_id = self.allocator.alloc()
                block_ids.append(block_id)
                Z += 1  # Increment by 1 since we've just added the block id
            except OutOfBlocks as e:
                # Free all the blocks if there's not enough room
                for block_id in block_ids:
                    self.allocator.free(block_id)
                raise

        if block_ids:
            self.tables[seq_id].extend(block_ids)

    def update(
        self,
        seq_id: int,
        layer: int,
        k_new: np.ndarray,  # (H, T_new, D)
        v_new: np.ndarray,  # (H, T_new, D)
    ) -> Tuple[
        np.ndarray, np.ndarray
    ]:  # k_all, v_all: each (H, length + T_new, D), contiguous
        """Sprint 5's KVCache.update, paged. k_new, v_new: (H, T_new, D) for
        positions [length, length + T_new) (blocks already reserved).
        Write each position p into block table[p // bs], slot p % bs, then
        return (k_all, v_all) as CONTIGUOUS (H, length + T_new, D) arrays,
        gathered from the blocks in table order.

        Like Sprint 5: don't change the length here (advance does).
        Gathering: self.k[layer, table] is (n_blocks, H, bs, D); move H to
        the front and merge the block and slot axes, then cut to length."""

        table = self.tables[seq_id]
        length = self.lengths[seq_id]
        H, T_new, D = k_new.shape
        bs = self.block_size

        # 1. write: new position i is absolute position length + i
        for i in range(T_new):
            pos = length + i
            block, slot = table[pos // bs], pos % bs
            self.k[layer, block, :, slot, :] = k_new[:, i, :]
            self.v[layer, block, :, slot, :] = v_new[:, i, :]

        # 2. gather: this sequence's blocks, in table order
        n = length + T_new
        k_all = self.k[layer, table]  # (n_blocks, H, bs, D)
        k_all = k_all.transpose(1, 0, 2, 3)  # (H, n_blocks, bs, D)
        k_all = k_all.reshape(H, len(table) * bs, D)  # (H, n_blocks*bs, D)
        v_all = (
            self.v[layer, table].transpose(1, 0, 2, 3).reshape(H, len(table) * bs, D)
        )
        return (
            np.ascontiguousarray(k_all[:, :n]),  # (H, length + T_new, D)
            np.ascontiguousarray(v_all[:, :n]),
        )

    def advance(self, seq_id: int, n: int) -> None:
        self.lengths[seq_id] += n

    def free_sequence(self, seq_id: int) -> None:
        """Give back every block of the sequence and forget it."""
        for block_id in self.tables[seq_id]:
            self.allocator.free(block_id)

        del self.tables[seq_id]
        del self.lengths[seq_id]


class SequenceView:
    """One sequence of a PagedKVCache, dressed up as Sprint 5's KVCache:
    .length, .max_len, .update(layer, k, v), .advance(n). So Sprint 5's
    forward_cached(model, ids, view) runs on paged memory unchanged.

    forward_cached calls update() for layer 0, 1, 2, ... and then advance()
    once, so update() must reserve blocks when layer == 0 (that's the
    first moment it knows how many new positions are coming)."""

    def __init__(self, cache: PagedKVCache, seq_id: int, max_len: int) -> None:
        self.cache, self.seq_id, self.max_len = cache, seq_id, max_len
        if seq_id not in cache.tables:
            cache.add_sequence(seq_id)

    @property
    def length(self) -> int:
        return self.cache.lengths[self.seq_id]

    def update(
        self,
        layer: int,
        k_new: np.ndarray,  # (H, T_new, D)
        v_new: np.ndarray,  # (H, T_new, D)
    ) -> Tuple[
        np.ndarray, np.ndarray
    ]:  # each (H, length + T_new, D), like Sprint 5's KVCache
        """Reserve (on layer 0), then delegate to the cache. Raise
        ValueError, like Sprint 5, if length + T_new > max_len."""

        T_new = k_new.shape[1]
        if layer == 0:
            if self.length + T_new > self.max_len:
                raise ValueError(
                    f"sequence {self.seq_id}: {self.length} + {T_new} positions > max_len {self.max_len}"
                )
            self.cache.reserve(self.seq_id, T_new)
        return self.cache.update(self.seq_id, layer, k_new, v_new)

    def advance(self, n: int) -> None:
        self.cache.advance(self.seq_id, n)

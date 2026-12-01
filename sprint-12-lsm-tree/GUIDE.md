# Sprint 12 guide: what each function takes and returns

One input → output example per function, taken from the tests. Keys and
values are **bytes**. The tests make them with:

```python
k(7)  == b"key00007"
v(7)  == b"value-7-0"
```

## The big picture: an LSM tree

The design behind LevelDB, RocksDB and Cassandra. Its rule: **never change
a file once it's written.**

```
put(key, value)
   │
   ├─► 1. WAL (wal.log)   append to disk FIRST, so a crash loses nothing
   └─► 2. memtable        a plain dict in memory, so fresh reads are instant
            │
            │  memtable too big? flush:
            ▼
        SSTable file (000001.sst)   sorted, written once, never modified
        reset the WAL (its contents are safe in the SSTable now)
            │
            │  too many SSTables? compact:
            ▼
        merge them all into one; drop overwritten values and deletions

get(key):  memtable → newest SSTable → ... → oldest SSTable   (first hit wins)
```

- **Delete** is a write too. It writes a **tombstone** (value `None`) that
  hides older values until compaction removes both.
- **Bloom filter:** each SSTable has one. It answers "definitely not in this
  file" without reading the file.

Already written: `encode_record(key, value)` and
`decode_record(buf, off) -> (key, value_or_None, next_off)`. The record layout:

```
[u32 key_len][u32 val_len  (0xFFFFFFFF = tombstone)][key bytes][value bytes]
encode_record(b"a", b"1")  ->  01 00 00 00 | 01 00 00 00 | 61 | 31
```

---

## Step 1: `BloomFilter`

A bit array plus k hash functions. `add` sets k bits. `might_contain`
checks them: any bit at 0 means "definitely not here". All bits at 1 means
"probably here" (it could be a false positive).

### `__init__(n, fp_rate=0.01, m=None, k=None)`: sizing

```
m = ceil(-n * ln(fp_rate) / ln(2)**2)     bits; then round UP to a multiple of 8 (at least 8)
k = max(1, round(m / n * ln(2)))          number of hashes
self.bits = bytearray(m // 8)
```

```python
b = BloomFilter(1000, 0.01)
b.m           # -> 9592    (formula gives 9586, rounded up to a multiple of 8)
b.k           # -> 7
len(b.bits)   # -> 1199    (9592 // 8)
```

If `m` and `k` are passed (when loading from a file), use them directly.

### `_positions(key)`: k bit positions

```python
d = hashlib.blake2b(key, digest_size=16).digest()       # 16 bytes
h1 = int.from_bytes(d[:8], "little"); h2 = int.from_bytes(d[8:], "little")
positions = [(h1 + i * h2) % self.m for i in range(self.k)]
```

### `add(key)` and `might_contain(key)`

Bit p lives in byte `p // 8`, at bit `p % 8`:

```python
self.bits[p // 8] |= 1 << (p % 8)            # set
self.bits[p // 8] & (1 << (p % 8))           # test (non-zero = set)
```

Tests:
- 2,000 added keys are all found (no false negatives, ever).
- Fewer than 2% false positives on keys never added (at fp_rate 0.01).
- An empty filter says no.

---

## Step 2: `WAL` (write-ahead log)

Each entry on disk is **checksummed**, so a half-written or corrupted entry
can be detected:

```
[u32 crc32 of payload][u32 payload length][payload]        payload = encode_record(key, value)
```

### `append(key, value)`

```python
payload = encode_record(key, value)
self.f.write(struct.pack("<II", zlib.crc32(payload), len(payload)) + payload)
self.f.flush()                         # out of Python's buffer
if self.sync: os.fsync(self.f.fileno())   # onto the physical disk (slow, but survives a power cut)
```

### `replay(path)`: yield every intact entry, in order

```python
wal.append(b"a", b"1"); wal.append(b"b", None); wal.append(b"a", b"2")
list(WAL.replay(p))      # -> [(b"a", b"1"), (b"b", None), (b"a", b"2")]
```

Read the whole file, then walk it entry by entry. **Stop quietly (no
exception) at the first entry that's**:
- cut short (fewer than 8 header bytes left, or fewer payload bytes than the length says)
- corrupt (`zlib.crc32(payload) != stored crc`)

```python
# a crash cut the last entry in half:
list(WAL.replay(p))      # -> [(b"a", b"1")]       the whole entries before it survive
WAL.replay("nope")       # missing file -> yields nothing
```

---

## Step 3: SSTables

### `write_sstable(path, items, index_every=16, fp_rate=0.01)`

`items` is a list of sorted `(key, value_or_None)` pairs. The file layout:

```
[data]    every record, encode_record(key, value), in key order
[index]   every 16th record's key and where it starts:  encode_record(key, struct.pack("<Q", offset))
[bloom]   the Bloom filter's bytes (over EVERY key, tombstones included)
[footer]  FOOTER.pack(index_off, index_len, bloom_off, bloom_len, n_records, bloom.k, MAGIC)
```

The index is **sparse**: 100 records with `index_every=16` give 7 index
entries (records 0, 16, 32, ..., 96).

- **Keys must be strictly increasing**, or raise `ValueError`.
- **Write safely:** write to `path + ".tmp"`, `f.flush()`, `os.fsync`, then
  `os.replace(tmp, path)`. A crash mid-write never leaves a half file under
  the real name, and no `.tmp` is left behind.

### `SSTable(path)`: open a file

1. Read the file. The footer is the **last** `FOOTER.size` bytes. Unpack it,
   and if `magic != MAGIC`, raise `ValueError`.
2. Walk the index section with `decode_record` to fill `self.index_keys`
   (the keys) and `self.index_offs` (`struct.unpack("<Q", value)[0]`).
3. Rebuild the Bloom filter: `BloomFilter(n, m=bloom_len * 8, k=bloom_k)`,
   then set its `bits` to the stored bytes.
4. `self.data` = the data section's bytes. `self.n` = the record count.

### `get(key)` → `(found, value)`

```python
t.get(k(4))     # -> (True, b"value-4-0")
t.get(k(3))     # -> (True, None)     found, and it's a deletion
t.get(b"zzz")   # -> (False, None)    not in this file
```

1. `bloom.might_contain(key)` is False: return `(False, None)` without reading data.
2. `i = bisect.bisect_right(self.index_keys, key) - 1`. That's the last index
   key ≤ key. If `i < 0`, the key isn't here.
3. Scan records from `index_offs[i]` with `decode_record` until a key > key,
   or the next index block starts.

**The difference between "not here" and "deleted":** a tombstone returns
`(True, None)`, so the store stops looking. `(False, None)` means "check older files".

### `items()` (already written)

Yields every `(key, value_or_None)` in the data section, in order, using the
`self.data` your `__init__` sets.

---

## Step 4: `LSMStore`

On disk:

```
dir/
  MANIFEST      {"tables": ["000001.sst", "000002.sst"], "next": 3}    oldest first
  wal.log       writes since the last flush
  000001.sst ...
```

### `__init__(path, memtable_bytes, compact_at, sync)`

Open or create the store:
1. Read `MANIFEST` if it exists, and open each SSTable (oldest first, in `self.tables`).
2. Replay `wal.log` into `self.mem` with `_mem_put`. This is how unflushed
   writes survive a crash.
3. Open the WAL for appending.

`_mem_put` (already written) keeps `self.mem_size` = sum of
`len(key) + len(value or b"")`.

### `put(key, value)`, `delete(key)`

```python
s.put(b"a", b"1"); s.put(b"a", b"2"); s.put(b"b", b"x"); s.delete(b"b")
s.get(b"a"), s.get(b"b"), s.get(b"c")      # -> (b"2", None, None)
```

`put`: **WAL first**, then `_mem_put`, then flush if `mem_size > memtable_bytes`.
`delete` is `put(key, None)` (already written).

### `get(key)` → value or None

1. Check the memtable. If the key is there, its value wins (None = deleted).
2. Then the SSTables, **newest to oldest**. For each one:
   - its bloom filter says no: `stats["bloom_skips"] += 1`, skip it
   - otherwise: `stats["sstable_reads"] += 1`, call `table.get(key)`;
     if found, return the value (None for a tombstone)

The test checks that bloom skips outnumber actual reads by more than 10 to 1.

### `flush()`: memtable → SSTable

The order matters, for crash safety:

```
1. table = self._new_table(sorted(self.mem.items()))   tombstones included
2. self.tables.append(table); self._write_manifest()
3. THEN self.wal.reset(), self.mem = {}, self.mem_size = 0
4. len(self.tables) >= compact_at  ->  self.compact()
```

If the process crashes before step 2 finishes, the WAL still has everything.
After a flush, `wal.log` is 0 bytes.

### `_write_manifest()` and `_new_table(items)` (already written)

- `_write_manifest` writes `{"tables": [...file names...], "next": self.next_id}`
  to `MANIFEST.tmp`, fsyncs, then `os.replace`s it onto `MANIFEST`. It's the
  same safe pattern you use for SSTables, so read it as an example.
- `_new_table` calls your `write_sstable` with the next file name and returns
  the opened `SSTable`.

### `_merged(sources)`: merge sorted streams, newest wins

`sources` are sorted `(key, value)` iterators, **newest first**. Yield each key
once, with the value from the newest source that has it:

```
sources[0] (newest): (a, 2)  (c, None)
sources[1] (older):  (a, 1)  (b, 5)  (c, 3)
merged ->            (a, 2)  (b, 5)  (c, None)
```

`heapq.merge` over `(key, source_index, value)` tuples sorts equal keys by
source index, so the newest comes out first. Skip any key you just yielded.

### `compact()`

Merge **every** SSTable into one with `_merged` (newest first), **dropping
tombstones**: nothing older is left for them to hide. Write the new table
and the MANIFEST, then delete the old files.

```
100 keys written, then all 100 overwritten, then the 50 even ones deleted
compact()  ->  1 table, n == 50, the odd keys at their newest value, no .sst files left over
```

### `scan(lo=None, hi=None)`: a range read

Yield `(key, value)` with `lo <= key < hi`, in key order, newest value per
key, **tombstones hidden**. Sources: the sorted memtable first (it's newest),
then the SSTables newest to oldest, through `_merged`.

```python
# 60 keys; k(10) overwritten with b"new"; k(11) deleted
[key for key, _ in s.scan(k(8), k(14))]   # -> [k(8), k(9), k(10), k(12), k(13)]
dict(s.scan(k(8), k(14)))[k(10)]          # -> b"new"
len(list(s.scan()))                       # -> 59
```

---

## Try it

```bash
make test
make bench               # write and read throughput, with and without fsync
```

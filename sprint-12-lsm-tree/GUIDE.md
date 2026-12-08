# Sprint 12 guide: an LSM-tree key-value store, built from first principles

In this sprint we build a small database that stores `bytes` keys and values on disk and survives being killed at any moment. It uses the design under LevelDB, RocksDB and Cassandra, the log-structured merge tree: never change a file once it's written, only append and rewrite. We'll see why that makes writes fast, what it costs reads, and how a few bits per key and a careful write order pay most of that cost back.

Every number in this guide comes from running the code (Python 3.12.13 from the repo's `.venv`, on the dev Mac, 2026-12-08). The code under "The fix" passes all 26 tests. Timings were **measured while another job (a training run) was using the machine**; counts and sizes don't depend on that.

**Contents:** [Glossary](#glossary) · [The big picture](#the-big-picture) · [Step 1](#step-1-a-bloom-filter-a-few-bits-that-say-definitely-not-here) · [Step 2](#step-2-a-write-ahead-log-that-survives-a-crash) · [Step 3](#step-3-sstables-a-sorted-file-written-once) · [Step 4](#step-4-the-store-open-put-get) · [Step 5](#step-5-flush-and-the-order-of-writes) · [Step 6](#step-6-merging-and-compaction) · [Step 7](#step-7-range-scans) · [Running the benchmarks](#running-the-benchmarks) · [Reference tables](#reference-tables) · [Notes on the scaffold](#notes-on-the-scaffold-for-the-maintainer)

---

## Glossary

| Term | Plain meaning | Example |
|---|---|---|
| **`bytes`** | Python's immutable sequence of small integers 0..255. Keys and values here are `bytes`, compared byte by byte. | `b"key00007"`; `b"a" < b"b"` |
| **`bytearray`** | A mutable `bytes`: you can set one byte, or append. | `ba[2] \|= 0x08` |
| **hex dump** | Bytes written as two hex digits each. | `b"a1"` → `61 31` |
| **u32 / u64** | An unsigned integer stored in 4 / 8 bytes. | `1` as u32 → `01 00 00 00` |
| **little-endian** | Store the least significant byte first. `struct` format `<`. | `300` as `<I` → `2c 01 00 00` |
| **`struct.pack` / `unpack_from`** | Turn numbers into fixed-size bytes / read them back from a buffer at an offset. | `struct.pack("<II", 1, 1)` → 8 bytes |
| **offset** | A byte position in a file or buffer, counted from 0. | record 3 starts at offset 75 |
| **record** | One `(key, value)` encoded by the scaffold's `encode_record`: `[u32 key_len][u32 val_len][key][value]`. | `(b"a", b"1")` → 10 bytes |
| **tombstone** | A record that says "this key was deleted". Value `None`, stored as `val_len = 0xFFFFFFFF`. | `(b"cat", None)` |
| **buffered write** | `f.write` puts bytes in a buffer inside Python (8,192 bytes here). The file sees nothing yet. | 100 bytes written, file size 0 |
| **`f.flush()`** | Hand Python's buffer to the operating system. Survives the process dying, not a power cut. | file size 0 → 100 |
| **`os.fsync`** | Ask the OS to push the file's data to the drive. Survives a power cut (see Step 2 for a macOS catch). Slow. | 20 µs per call here |
| **atomic rename** | `os.replace(tmp, path)` swaps a file in one step: readers see the old file or the new one, never half. | `MANIFEST.tmp` → `MANIFEST` |
| **checksum, crc32** | A 32-bit fingerprint of some bytes. If any byte changes, it almost surely changes. | `zlib.crc32(b"\x01...a1")` = `0xea2c8a31` |
| **torn write** | A write cut short by a crash: only the first part reached the disk. | last entry 3 bytes short |
| **hash function** | Turns bytes into a big number that looks random but is always the same for the same input. | `blake2b(b"key00001")` |
| **WAL** | Write-ahead log: an append-only file of every write, written before anything else. | `wal.log` |
| **memtable** | The recent writes, in a dict in memory. | `self.mem` |
| **SSTable** | Sorted string table: an immutable file of records in key order, plus an index and a Bloom filter. | `000001.sst` |
| **flush** | Write the memtable out as a new SSTable and empty the WAL. | every ~29 puts in the tests |
| **MANIFEST** | A small JSON file listing the live SSTables. It is the store's single source of truth. | `{"tables": ["000001.sst"], "next": 2}` |
| **Bloom filter** | A bit array that answers "definitely not here" or "maybe here" for a key. | 9.6 bits per key for 1% wrong "maybe"s |
| **false positive** | The filter says "maybe" for a key that was never added. | about 1 in 100 |
| **sparse index** | The key and offset of every 16th record, not every record. | 100 records → 7 entries |
| **compaction** | Merge several SSTables into one, keeping only the newest value of each key. | 7 tables → 1 |
| **k-way merge** | Merge k sorted lists into one sorted list by always taking the smallest head. | `heapq.merge` |
| **write amplification** | Bytes written to disk ÷ bytes the user put. | 2.24× in the benchmark |
| **generator** | A function with `yield`: it produces values one at a time, on demand. | `WAL.replay` |

---

## The big picture

A database on one disk faces two facts. Appending to the end of a file is cheap; changing bytes in the middle of a big sorted file means rewriting it. And the process can die between any two lines of code. An LSM tree answers both: every write is an append, and files are never edited, only replaced whole.

```
put(k, v) ──► 1. wal.log   append [crc][len][record], flush    (crash safety)
          └─► 2. memtable  self.mem[k] = v                      (fast reads of new data)
                    │ memtable > memtable_bytes
                    ▼ flush
              000003.sst   sorted, written once, never changed
              MANIFEST     {"tables": [... "000003.sst"]}  then empty the WAL
                    │ len(tables) >= compact_at
                    ▼ compact
              000004.sst   one table, newest value per key, no tombstones

get(k):  memtable → 000003 → 000002 → 000001     first one that has k wins
              each table: Bloom filter "no"? skip it without reading
```

The stakes, from the benchmark (50,000 random 113-byte writes): **163,705 writes/sec** without fsync, **2.24×** write amplification. With Bloom filters, a lookup for a missing key searches **0.08** tables on average; without them it searches all **7**.

| Step | Functions | Tests |
|---|---|---|
| 1 | `BloomFilter.__init__`, `_positions`, `add`, `might_contain` | `TestBloom` |
| 2 | `WAL.append`, `WAL.replay` | `TestWAL` |
| 3 | `write_sstable`, `SSTable.__init__`, `SSTable.get` | `TestSSTable` |
| 4 | `LSMStore.__init__`, `put`, `get` | `TestStore` |
| 5 | `flush` | `TestRecovery` |
| 6 | `_merged`, `compact` | `TestCompaction` |
| 7 | `scan` | `TestScan` |
| then | measure | `make bench` |

The scaffold already gives you the record format. Learn to read it in hex, because every step uses it:

```
encode_record(b"a", b"1")      01 00 00 00 | 01 00 00 00 | 61 | 31
                               key_len=1     val_len=1     "a"  "1"      10 bytes
encode_record(b"cat", None)    03 00 00 00 | ff ff ff ff | 63 61 74
                               key_len=3     TOMBSTONE     "cat"         11 bytes, no value
```

`decode_record(buf, off)` reads one record starting at byte `off` and returns `(key, value, next_off)`. Walking a buffer is always the same loop: start at 0, decode, jump to `next_off`.

---

## Step 1: a Bloom filter, a few bits that say "definitely not here"
### `BloomFilter.__init__` / `_positions` / `add` / `might_contain`

> **The big idea:** set k bits per key; if any of a key's k bits is 0, the key was never added.

**Before you start:** `bytearray`, hash function, false positive (see the [glossary](#glossary)). Bit manipulation is used below: `1 << 3` is `0b1000`, `|=` turns a bit on, `&` tests it.

#### The problem

Later, a `get` for a key that doesn't exist must look in every SSTable before it can say "not found". In the benchmark that's 7 tables per missing key. We want a tiny in-memory summary of each table that can say "not here" without reading it. Storing the keys themselves is too big: a Python `set` of 2,000 keys takes about 213,288 bytes. A Bloom filter for the same keys at a 1% false-positive rate takes **2,397 bytes**.

#### The obvious attempt

Use Python's built-in `hash(key) % m` to pick bit positions. It works inside one process, but the filter is saved inside the SSTable file and read back by a later process. Two runs of the same line:

```
python -c "print(hash(b'key00001') % 9592)"     ->  2601
python -c "print(hash(b'key00001') % 9592)"     ->  4050
```

Python salts the hash of `str` and `bytes` with a random value per process (to defend against attacks on dicts). A filter written by one process would have its bits in the wrong places for the next. We need a hash that depends only on the bytes: `hashlib.blake2b`.

#### The fix

```python
# inside class BloomFilter
def __init__(self, n, fp_rate=0.01, m=None, k=None):
    if m is None:
        m = math.ceil(-n * math.log(fp_rate) / math.log(2) ** 2)
        m = max(8, (m + 7) // 8 * 8)
    if k is None:
        k = max(1, round(m / n * math.log(2)))
    self.m, self.k = m, k
    self.bits = bytearray(m // 8)
```

```python
# inside class BloomFilter
def _positions(self, key):
    d = hashlib.blake2b(key, digest_size=16).digest()
    h1 = int.from_bytes(d[:8], "little")
    h2 = int.from_bytes(d[8:], "little")
    return [(h1 + i * h2) % self.m for i in range(self.k)]

def add(self, key):
    for p in self._positions(key):
        self.bits[p // 8] |= 1 << (p % 8)

def might_contain(self, key):
    return all(self.bits[p // 8] & (1 << (p % 8)) for p in self._positions(key))
```

1. **Sizing.** `m = -n ln(p) / (ln 2)²` is the number of bits that gives false-positive rate `p` for `n` keys: about 9.6 bits per key at 1%. `k = (m/n) ln 2` is the number of hashes that minimises false positives for that `m`. For `n=1000, p=0.01`: the formula gives 9585.06, `ceil` 9586.
2. **Round `m` up to a multiple of 8.** The bits live in whole bytes, and Step 3 stores them as bytes and rebuilds `m = len(bytes) * 8`. 9,586 bits need 1,199 bytes, which reload as 9,592 bits. Every position is `% m`, so a different `m` moves every bit: `key00001` hits `[8609, 7041, ...]` when added and `[7863, 6891, ...]` when checked. Without the rounding, `test_sizing` fails (`9586 != 9592`) and so does `test_get_every_key` in Step 3: `(False, None) != (True, b'value-0-0')`.
3. **Double hashing.** One 16-byte blake2b digest is cut into two 64-bit numbers, and position `i` is `h1 + i·h2`. That gives k positions for the price of one hash. `int.from_bytes(d[:8], "little")` reads 8 bytes as one integer, lowest byte first.
4. **Byte `p // 8`, bit `p % 8`.** Bit 55 is bit 7 of byte 6. `|=` sets it without touching the other 7 bits in that byte.
5. **`might_contain` is `all(...)`.** One zero bit proves the key was never added, so there are no false negatives. All k bits set can also happen by chance, because other keys set them: that's a false positive.

A real filter of `n=10` (`m=96`, `k=7`) after `add(b"key00001")`:

```
h2 % 96 = 20, so positions step by 20:  55  75  95  19  39  59  79
bits (12 bytes):  00 00 08 00 80 00 80 08 00 88 00 80
                        ^byte 2 bit 3 (pos 19)   ^byte 9: bits 3 and 7 (pos 75, 79)
might_contain(b"key00002") -> positions [36, 5, 70, ...]: bit 36 is 0 -> False
```

<details><summary>Going deeper</summary>

- **The rate holds.** 2,000 keys added, 20,000 never-added keys checked:

  | `fp_rate` | `m` | `k` | bits/key | measured | share of bits set |
  |---|---|---|---|---|---|
  | 0.1 | 9,592 | 3 | 4.8 | 0.1013 | 0.47 |
  | 0.01 | 19,176 | 7 | 9.6 | 0.0102 | 0.52 |
  | 0.001 | 28,760 | 10 | 14.4 | 0.0010 | 0.50 |

  A well-sized filter ends up about half ones.
- **Too few or too many hashes.** Same `m` = 19,176: `k=1` gives 0.099, `k=3` 0.018, `k=7` 0.0102, `k=14` 0.025. More hashes check more bits, but also fill the array faster.
- **`n=0`** makes `m / n` raise `ZeroDivisionError`. Step 3 passes `max(1, len(items))`.
</details>

> **Remember:** the filter is `m` bits and `k` positions per key from a hash that is the same in every process. Round `m` to whole bytes so it survives the file. "No" is certain; "maybe" is wrong about `fp_rate` of the time.

#### Trace it

For the `n=10` filter above, fill in where each of `key00001`'s positions lives.

| position | byte `p // 8` | bit `p % 8` | mask `1 << bit` |
|---|---|---|---|
| 55 | 6 | 7 | `0x80` |
| 19 | ? | ? | ? |
| 39 | ? | ? | ? |
| 75 | ? | ? | ? |

<details><summary>Answers</summary>

19 → byte 2, bit 3, `0x08`. 39 → byte 4, bit 7, `0x80`. 75 → byte 9, bit 3, `0x08`. They match the hex dump: byte 2 is `08`, byte 4 is `80`, byte 9 is `88` (bit 3 from 75, bit 7 from 79).
</details>

#### Questions

1. `BloomFilter(10)` gives `m=96, k=7`. Check both numbers from the formulas.
   <details><summary>Answer</summary>`-10 × ln 0.01 / (ln 2)² = 95.85` → 96, already a multiple of 8. `k = round(96/10 × 0.693) = round(6.65) = 7`.</details>
2. Can `might_contain` ever return False for a key that was added? What about after the filter is saved and reloaded?
   <details><summary>Answer</summary>Not in one object: `add` set every bit it checks. After a reload it can, if the reloaded `m` differs (no rounding) or the hash differs between processes (`hash()`). Both make the "no false negatives" promise false, and the store would then miss keys that exist.</details>
3. A store has 7 SSTables, each with a 1% filter. About how many tables does a `get` for a missing key search?
   <details><summary>Answer</summary>7 × 0.01 = 0.07. The benchmark measures 0.08.</details>

#### Further reading

- [Bloom filter (Wikipedia)](https://en.wikipedia.org/wiki/Bloom_filter): "Probability of false positives" and "Optimal number of hash functions" derive the two formulas. ~15 min.
- [Python data model: `object.__hash__`](https://docs.python.org/3/reference/datamodel.html#object.__hash__): the note on `str` and `bytes` hashes being salted per process. ~3 min.
- [hashlib: BLAKE2](https://docs.python.org/3/library/hashlib.html): `digest_size` and why blake2b is fast. ~5 min.

---

## Step 2: a write-ahead log that survives a crash
### `WAL.append` / `WAL.replay`

> **The big idea:** append every write to a file before doing anything else, and give each entry a length and a checksum so replay can tell a whole entry from a broken one.

**Before you start:** `struct`, little-endian, buffered write, `f.flush()`, `os.fsync`, crc32, torn write (see the [glossary](#glossary)).

#### The problem

The memtable is a dict, so a crash erases it. The WAL is the copy on disk: on restart we read it back and rebuild the memtable. The hard part is the end of the file. A crash can stop a write halfway, and a disk can flip a byte. Replay must keep every entry written whole and stop at the first broken one, without raising.

#### The obvious attempt

Append bare records (`encode_record` output) and replay with `decode_record` in a loop. Two records, `(a, 1)` and `(b, 2)`, are 20 bytes. Then cut the file as a crash would:

```
full:         01 00 00 00 01 00 00 00 61 31 | 01 00 00 00 01 00 00 00 62 32
cut 3 bytes:  struct.error: unpack_from requires a buffer of at least 18 bytes for unpacking 8 bytes at offset 10 (actual buffer size is 17)
cut 1 byte:   [(b'a', b'1'), (b'b', b'')]            silently wrong value
flip byte 9:  [(b'a', b'\xce'), (b'b', b'2')]         silently wrong value
```

Without a length the reader can't tell a short entry from a short value, and without a checksum it can't tell a damaged byte from a real one. The crash case raises, which would stop the store from opening at all.

#### The fix

Wrap each record: `[u32 crc32 of payload][u32 payload length][payload]`.

```python
# inside class WAL
def append(self, key, value):
    payload = encode_record(key, value)
    header = struct.pack("<II", zlib.crc32(payload), len(payload))
    self.f.write(header + payload)
    self.f.flush()
    if self.sync:
        os.fsync(self.f.fileno())

@staticmethod
def replay(path):
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        buf = f.read()
    off = 0
    while off + 8 <= len(buf):
        crc, n = struct.unpack_from("<II", buf, off)
        payload = buf[off + 8 : off + 8 + n]
        if len(payload) < n or zlib.crc32(payload) != crc:
            return
        key, value, _ = decode_record(payload, 0)
        yield key, value
        off += 8 + n
```

```
WAL entry for put(b"a", b"1"):   31 8a 2c ea | 0a 00 00 00 | 01 00 00 00 01 00 00 00 61 31
                                 crc32       | length=10   | payload = encode_record     18 bytes
```

1. **`struct.pack("<II", crc, len)`** writes two u32s, little-endian, 8 bytes. `struct.unpack_from("<II", buf, off)` reads them back from any offset without slicing.
2. **`self.f.flush()`** moves the bytes from Python's buffer to the OS. Before it, a 100-byte write leaves the file at size 0. `test_unflushed_writes_survive_a_crash` reopens the store without closing it; without the flush it reads an empty WAL: `None != b'value-49-0'`.
3. **`os.fsync` only when `sync`.** `flush` survives the process dying; `fsync` survives the machine losing power, because it waits for the drive. Measured here: **1.3 µs** per append with `flush`, **20.3 µs** with `fsync`. That's why it's an option.
4. **Three stop conditions in `replay`:** fewer than 8 header bytes left (the `while` test), fewer payload bytes than the length says (`len(payload) < n`), or a crc mismatch. A slice past the end of `bytes` doesn't raise, it just comes back short, so we compare lengths. Flipping one byte changes the crc from `0xea2c8a31` to `0xc72e65bc`.
5. **`return` inside a generator** ends it cleanly. `replay` yields entries one by one, so the caller can feed them into the memtable without building a list.

<details><summary>Going deeper</summary>

- **Stopping, not skipping.** After a bad entry we stop, even if later bytes look fine. A wrong length means we no longer know where the next entry starts. LevelDB's log does more (fixed 32 KB blocks, so it can resync), at the cost of a more complex format.
- **fsync on macOS.** `os.fsync` hands data to the drive, but on macOS the drive may still hold it in its own cache. `fcntl.fcntl(fd, fcntl.F_FULLFSYNC)` forces it out: **4,047 µs** per append here, 200× slower than `fsync`. Linux's `fsync` flushes the drive cache.
</details>

> **Remember:** length + crc in front of every entry, `flush` after every append, `fsync` if you need power-cut safety. Replay yields whole, matching entries and stops quietly at the first one that isn't.

#### Trace it

Entries written: `(b"cat", None)` then `(b"key00001", b"value-1-0")`.

| entry | payload bytes | length field | entry bytes |
|---|---|---|---|
| `(b"cat", None)` | ? | ? | ? |
| `(b"key00001", b"value-1-0")` | ? | ? | ? |
| file cut to 50 bytes: `replay` yields | ? | | |

<details><summary>Answers</summary>

`cat`: 8 + 3 = 11 bytes, length `0b 00 00 00`, entry 19 bytes. `key00001`: 8 + 8 + 9 = 25, length `19 00 00 00`, entry 33. The file is 52 bytes; cut to 50, the second payload is 2 bytes short, so `replay` yields only `(b"cat", None)`.
</details>

#### Questions

1. `test_corruption_stops_replay` flips a byte inside entry 2 of 3. Why does it expect only entry 1, not entries 1 and 3?
   <details><summary>Answer</summary>Once an entry fails its crc we can't trust its length field, so we don't know where entry 3 starts. Real corruption usually means everything after it is suspect too.</details>
2. Could the WAL's own header be torn so that `n` is huge? What happens?
   <details><summary>Answer</summary>If the 8 header bytes are complete but wrong (a flipped length), the slice comes back shorter than `n` or the crc fails. Either way replay stops. If the header itself is incomplete, the `while off + 8 <= len(buf)` test stops it.</details>
3. With `sync=False`, what kind of failure can still lose a write that `put` returned from?
   <details><summary>Answer</summary>A power cut or OS crash. The bytes reached the OS (thanks to `flush`) but maybe not the drive. A crash of only our process loses nothing.</details>

#### Further reading

- [Python `struct`](https://docs.python.org/3/library/struct.html): "Byte Order, Size, and Alignment" and the format characters table (`I`, `Q`). ~10 min.
- [Python `os.fsync`](https://docs.python.org/3/library/os.html#os.fsync): why `f.flush()` must come first. ~2 min.
- [LevelDB log format](https://github.com/google/leveldb/blob/main/doc/log_format.md): a production WAL with a crc, a length and a record type in a 7-byte header. ~8 min.

---

## Step 3: SSTables, a sorted file written once
### `write_sstable` / `SSTable.__init__` / `SSTable.get`

> **The big idea:** write records in key order once, then find one with a small index, a Bloom filter and a footer that says where everything is.

**Before you start:** offset, record, sparse index, atomic rename (see the [glossary](#glossary)) and the Bloom filter from Step 1.

#### The problem

When the memtable is full we write it to a file. Later we need to find one key in that file quickly, know it's not there even faster, and read the file back after a restart. And a crash in the middle of writing must not leave a half file that looks real.

#### The obvious attempt

Write just the records, and look a key up by decoding from offset 0 until we pass it. On the test table (100 records): **50.5 records decoded per lookup on average, 100 at worst**, and every lookup of a missing key reads the whole file. A table of the benchmark's 34,800 records would decode about 17,400 records per lookup.

A dense index (every key and its offset in a dict) fixes the time but costs memory per key. We keep every 16th key instead.

#### The fix

The file layout, from a real 5-record table written with `index_every=2` (`key00003` is a tombstone):

```
offset  0        25       50       75       91       116                188     194          238
        |key0    |key1    |key2    |key3 (T)|key4    | index: 3 x 24 B   | bloom | footer 44 B |
        [------------------ data ----------------------][  key0->0       ][ 6 B ][index_off=116
                                                         key2->50         m=48   index_len=72
                                                         key4->91         k=7    bloom_off=188 ...]
```

The footer is at a known place: the last 44 bytes. It tells us where everything else is.

```python
import bisect  # add to the imports at the top of lsm.py


def write_sstable(path, items, index_every=16, fp_rate=0.01):
    items = list(items)
    for (a, _), (b, _) in zip(items, items[1:]):
        if a >= b:
            raise ValueError(f"keys not strictly increasing: {a!r} then {b!r}")
    bloom = BloomFilter(max(1, len(items)), fp_rate)
    data, index = bytearray(), bytearray()
    for i, (key, value) in enumerate(items):
        if i % index_every == 0:
            index += encode_record(key, struct.pack("<Q", len(data)))
        data += encode_record(key, value)
        bloom.add(key)
    index_off = len(data)
    bloom_off = index_off + len(index)
    footer = FOOTER.pack(index_off, len(index), bloom_off, len(bloom.bits),
                         len(items), bloom.k, MAGIC)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data + index + bloom.bits + footer)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path
```

1. **`len(data)` is the offset.** Before appending record `i`, the bytes written so far tell us where it starts. Every 16th record, we store `(key, offset)` as a record whose value is the offset packed as a u64. The test's 100 records give 7 index entries at offsets `[0, 411, 827, 1243, 1673, 2105, 2537]`.
2. **The strictly-increasing check.** The index and the lookup both assume order. `zip(items, items[1:])` pairs each key with the next one.
3. **Write to `.tmp`, `fsync`, then `os.replace`.** The rename is atomic, so the real name only ever points at a complete file. A file cut in half, read as an SSTable, takes its "footer" from the middle of the data: `ValueError: .../half.sst: bad magic 0x8`.
4. **`return path`.** The docstring says it returns nothing, but the tests do `SSTable(write_sstable(...))`. Without it: `TypeError: expected str, bytes or os.PathLike object, not NoneType`.

```python
# inside class SSTable
def __init__(self, path):
    self.path = path
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < FOOTER.size:
        raise ValueError(f"{path}: too short to be an SSTable")
    (index_off, index_len, bloom_off, bloom_len,
     self.n, bloom_k, magic) = FOOTER.unpack_from(buf, len(buf) - FOOTER.size)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic:#x}")
    self.data = buf[:index_off]
    self.index_keys, self.index_offs = [], []
    off = index_off
    while off < index_off + index_len:
        key, packed_off, off = decode_record(buf, off)
        self.index_keys.append(key)
        self.index_offs.append(struct.unpack("<Q", packed_off)[0])
    self.bloom = BloomFilter(self.n, m=bloom_len * 8, k=bloom_k)
    self.bloom.bits = bytearray(buf[bloom_off : bloom_off + bloom_len])

def get(self, key):
    if not self.bloom.might_contain(key):
        return False, None
    i = bisect.bisect_right(self.index_keys, key) - 1
    if i < 0:
        return False, None
    off = self.index_offs[i]
    end = self.index_offs[i + 1] if i + 1 < len(self.index_offs) else len(self.data)
    while off < end:
        k, v, off = decode_record(self.data, off)
        if k == key:
            return True, v
        if k > key:
            break
    return False, None
```

5. **The magic number.** `0x4C534D31` is "LSM1" in ASCII. A file that doesn't end with it isn't ours, or isn't finished. `test_bad_magic` feeds 64 zero bytes.
6. **`bisect_right(...) - 1`** finds the last index key `<=` the key: the block that must contain it if anything does. With `bisect_left`, a key that *is* an index key (`key00000`) lands one block too early, so `test_get_every_key` fails: `(False, None) != (True, b'value-0-0')`. With the index, a lookup decodes **8.26 records on average, 16 at most**.
7. **`(True, None)` vs `(False, None)`.** A tombstone is *found*, and it means "deleted, stop looking". Not found means "ask an older table". Step 4 depends on this difference.

<details><summary>Going deeper</summary>

- **Loading the whole file** into `self.data` is fine at this size. LevelDB keeps only the index and filter in memory and reads one 4 KB data block per lookup, using the same offsets.
- **Per record on disk**, the benchmark's tables use 124 bytes for a 113-byte key + value: 8 bytes of record header plus the index and filter shares.
</details>

> **Remember:** data, then a sparse index of `(key, offset)`, then the filter bits, then a fixed-size footer that locates them. Write to a temp name, fsync, rename. Lookup: filter, `bisect_right - 1`, scan one block. Found-a-tombstone is not the same as not-found.

#### Trace it

On the 5-record table above (index keys `key00000`, `key00002`, `key00004` at 0, 50, 91):

| `get(...)` | filter says | block `i` | records decoded | result |
|---|---|---|---|---|
| `key00003` | maybe | 1 (50..91) | key00002, key00003 | `(True, None)` |
| `key00004` | ? | ? | ? | ? |
| `key00008` | maybe (false positive) | ? | ? | ? |
| `b"a"` | no | ? | ? | ? |

<details><summary>Answers</summary>

`key00004`: maybe, block 2 (91..116), decodes key00004 → `(True, b'value-4-0')`. `key00008`: block 2, decodes key00004, reaches the end of the data → `(False, None)`. `b"a"`: the filter says no, so we return `(False, None)` before `bisect` (which would give `i = -1`).
</details>

#### Questions

1. Why does the footer go at the end of the file and not the start?
   <details><summary>Answer</summary>We only know the offsets after writing the data and index. At the end, we write everything in one pass; at the start, we'd have to reserve space and seek back.</details>
2. `index_every=16` on the benchmark's 2,320-record flushes: how many index entries, and how many records does a lookup decode at most?
   <details><summary>Answer</summary>ceil(2320 / 16) = 145 entries; at most 16 records per lookup.</details>
3. What happens if the process dies after `os.fsync(tmp)` but before `os.replace`?
   <details><summary>Answer</summary>A complete `.tmp` file is left over, but nothing refers to it. The table isn't in the MANIFEST yet (Step 5), so the store ignores it and the data is still in the WAL.</details>

#### Further reading

- [Python `bisect`](https://docs.python.org/3/library/bisect.html): `bisect_left` vs `bisect_right` on equal keys. ~5 min.
- [Python `os.replace`](https://docs.python.org/3/library/os.html#os.replace): "the renaming will be an atomic operation (this is a POSIX requirement)". ~2 min.
- [LevelDB table format](https://github.com/google/leveldb/blob/main/doc/table_format.md): the same layout with data blocks, a filter block, an index and a footer with a magic number. ~8 min.

---

## Step 4: the store: open, put, get
### `LSMStore.__init__` / `put` / `get`

> **The big idea:** the newest copy of a key wins, so read the memtable first and the tables from newest to oldest, and stop at the first place that knows the key, even if what it knows is "deleted".

**Before you start:** Step 2 (`replay`), Step 3 (`(found, value)`), MANIFEST and tombstone in the [glossary](#glossary).

#### The problem

After a few flushes, one key can have several versions: an old value in `000001.sst`, a newer one in `000002.sst`, a tombstone in the memtable. `get` must return the newest. And opening the store must rebuild everything: the tables from the MANIFEST, the memtable from the WAL.

#### The obvious attempt

Look in the tables in the order they're listed (oldest first). `test_across_flushes` writes 300 keys, overwrites every 3rd, deletes every 7th:

```
AssertionError: b'value-0-0' != None : 0
```

Key 0 was deleted, but the oldest table still has its first value. Treating a tombstone as "not here, keep looking" fails the same test with `b'value-0-1' != None`: the delete hides nothing.

#### The fix

```python
# inside class LSMStore
def __init__(self, path, memtable_bytes=64 * 1024, compact_at=4, sync=False):
    os.makedirs(path, exist_ok=True)
    self.path, self.memtable_bytes, self.compact_at = path, memtable_bytes, compact_at
    self.stats = dict(flushes=0, compactions=0, bytes_written=0,
                      bloom_skips=0, sstable_reads=0)
    self.tables, self.next_id = [], 1
    manifest = os.path.join(path, "MANIFEST")
    if os.path.exists(manifest):
        with open(manifest) as f:
            m = json.load(f)
        self.tables = [SSTable(os.path.join(path, name)) for name in m["tables"]]
        self.next_id = m["next"]
    self.mem, self.mem_size = {}, 0
    wal_path = os.path.join(path, "wal.log")
    for key, value in WAL.replay(wal_path):
        self._mem_put(key, value)
    self.wal = WAL(wal_path, sync)

def put(self, key, value):
    self.wal.append(key, value)
    self._mem_put(key, value)
    if self.mem_size > self.memtable_bytes:
        self.flush()

def get(self, key):
    if key in self.mem:
        return self.mem[key]
    for table in reversed(self.tables):
        if not table.bloom.might_contain(key):
            self.stats["bloom_skips"] += 1
            continue
        self.stats["sstable_reads"] += 1
        found, value = table.get(key)
        if found:
            return value
    return None
```

1. **Open = MANIFEST, then WAL.** Only tables named in the MANIFEST exist, in order, oldest first. Then `replay` puts every unflushed write back in the memtable. Replay before opening the WAL for appending, or we'd read a file we're writing.
2. **WAL first in `put`.** If we updated the memtable first and crashed before the append, a write the caller saw succeed would be lost. The other order loses nothing: a crash after the append is replayed.
3. **`key in self.mem`, not `self.mem.get(key) is not None`.** A tombstone in the memtable is a value of `None`, and it must stop the search. With `.get(...) is not None`, a key deleted while in the memtable falls through to an older table: `b'value-175-0' != None : 175`.
4. **`reversed(self.tables)`** is newest first. The first `found` wins, and `value` may be `None` (deleted).
5. **The stats** let the test see the filter working. Eleven tables, 100 missing keys: **1,081 skips, 19 searches** (19 false positives in 1,100 checks). `test_bloom_filters_skip_tables` wants skips > 10 × searches.

<details><summary>Going deeper</summary>

- **`table.get` checks the filter again.** We check it in the store to count skips; `SSTable.get` checks it again because it can be called alone. That's one extra hash per searched table.
- **`self.stats`** isn't described in the scaffold, but `_new_table`, the tests and the benchmark use `flushes`, `compactions` and `bytes_written`.
</details>

> **Remember:** open = tables from the MANIFEST + memtable from the WAL. Write the WAL before the memtable. Read memtable, then tables newest to oldest; the first place that knows the key answers, and "deleted" is an answer.

#### Trace it

`put(a,1) put(b,1) flush` → table 1. `put(a,2) delete(b) flush` → table 2. `put(c,3)` stays in the memtable.

| `get` | where it's answered | `bloom_skips` | `sstable_reads` | result |
|---|---|---|---|---|
| `a` | table 2 | 0 | 1 | `b"2"` |
| `b` | ? | ? | ? | ? |
| `c` | ? | ? | ? | ? |
| `d` | ? | ? | ? | ? |

<details><summary>Answers</summary>

`b`: table 2 has the tombstone: 0 skips, 1 read, `None`. `c`: the memtable, 0 and 0, `b"3"`. `d`: both filters say no: 2 skips, 0 reads, `None`.
</details>

#### Questions

1. Why does `get(b"b")` never look at table 1, which still says `b = 1`?
   <details><summary>Answer</summary>Table 2 is newer and returns `(True, None)`. Found means stop.</details>
2. In the tests, each put adds about 17–18 bytes to `mem_size`. With `memtable_bytes=500`, when does the first flush happen?
   <details><summary>Answer</summary>After the 29th put (10 × 17 + 19 × 18 = 512 > 500).</details>

#### Further reading

- [Log-structured merge-tree (Wikipedia)](https://en.wikipedia.org/wiki/Log-structured_merge-tree): the memtable / on-disk levels picture and the read path. ~8 min.
- [LevelDB implementation notes](https://github.com/google/leveldb/blob/main/doc/impl.md): "Files", "Log files" and "Recovery" describe the same MANIFEST + log design. ~10 min.

---

## Step 5: flush, and the order of writes
### `flush`

> **The big idea:** make the new data safe on disk and listed in the MANIFEST before you throw away the old copy.

**Before you start:** Steps 2–4, atomic rename (see the [glossary](#glossary)). The scaffold's `_write_manifest` writes `MANIFEST.tmp`, fsyncs and renames: the Step 3 pattern.

#### The problem

A flush does three things: write the SSTable, add it to the MANIFEST, empty the WAL. The process can die between any two. For every crash point, reopening the store must find every key either in a listed table or in the WAL.

#### The obvious attempt

Empty the WAL right after writing the table, then update the MANIFEST. We simulated a crash before each step: 50 keys put, flush, crash, reopen.

| order | crash before step 1 | step 2 | step 3 | no crash |
|---|---|---|---|---|
| table, **reset**, manifest | 50 of 50 | 50 | **0** | 50 |
| table, manifest, reset | 50 | 50 | 50 | 50 |

Crash between the reset and the manifest: the table file exists, but nothing lists it, and the WAL is empty. All 50 keys are gone. **No test catches this**: the bad order passes all 26 tests, because they only crash between whole calls.

#### The fix

```python
# inside class LSMStore
def flush(self):
    if not self.mem:
        return
    table = self._new_table(sorted(self.mem.items()))
    self.tables.append(table)
    self._write_manifest()
    self.wal.reset()
    self.mem, self.mem_size = {}, 0
    self.stats["flushes"] += 1
    if len(self.tables) >= self.compact_at:
        self.compact()
```

1. **`sorted(self.mem.items())`** gives `(key, value)` pairs in key order, tombstones included. The tombstones must go to disk: they hide older values in older tables.
2. **Table, then MANIFEST, then WAL.** Crash before the manifest: an unlisted table file is ignored and the WAL still has everything. Crash after it: the table is listed. The data always has at least one home.
3. **Crash after the manifest but before the reset** means the keys are in the table *and* in the WAL. Reopening replays them into the memtable. Same values, so nothing changes; they'll just be flushed again.
4. **`if not self.mem: return`.** Flushing nothing would make an empty table file for no reason.
5. **Compaction is triggered here,** once the table count reaches `compact_at`.

`test_flushed_and_unflushed` writes 200 keys with tiny memtables, closes, reopens: the tables come from the MANIFEST and the rest from the WAL. `test_wal_is_reset_after_flush` checks `wal.log` is 0 bytes.

> **Remember:** never delete the only copy. Write the new file, make it official with an atomic MANIFEST update, then delete the old copy (here: empty the WAL).

#### Questions

1. After a crash before the manifest, `000001.sst` is left on disk unlisted. What happens on the next flush?
   <details><summary>Answer</summary>`next_id` comes from the old MANIFEST, so the next flush writes `000001.sst` again and `os.replace` overwrites the orphan. Real systems also delete unlisted files on open.</details>
2. `test_unflushed_writes_survive_a_crash` never calls `close()`. Why is that a fair crash test, and what can't it test?
   <details><summary>Answer</summary>The second store sees only what reached the file, as after a process crash. It can't test a crash *inside* a call, or a power cut (that needs `fsync` and real hardware).</details>

#### Further reading

- [SQLite: Atomic Commit](https://www.sqlite.org/atomiccommit.html): the order-of-writes argument for a different database, step by step with pictures. ~25 min.
- [Files are hard (Dan Luu)](https://danluu.com/file-consistency/): why crash-safe file updates are harder than they look, with research results. ~20 min.

---

## Step 6: merging and compaction
### `_merged` / `compact`

> **The big idea:** walk all the sorted tables at once, newest first on ties, keep the first version of each key, and drop tombstones once nothing older remains.

**Before you start:** k-way merge, generator, write amplification (see the [glossary](#glossary)).

#### The problem

Every flush adds a table, and every table makes missing-key reads and overwritten keys more expensive. In the compaction test, 3 rounds of 100 puts and then 50 deletes make 350 writes for only 100 keys. We want one table with the newest value of each key and none of the deleted ones: **50 records**.

#### The obvious attempt

`heapq.merge` the tables' `(key, value)` streams directly, newest table first:

```
newest: (a, 2) (c, None)      older: (a, 1) (b, 5) (c, 3)
heapq.merge(newest, older)    TypeError: '<' not supported between instances of 'bytes' and 'NoneType'
```

On equal keys, tuples compare the next element: the *values*. That picks `(a, 1)` before `(a, 2)` because `b"1" < b"2"`, which has nothing to do with age, and it crashes on a tombstone.

#### The fix

```python
# inside class LSMStore
def _merged(self, sources):
    def tagged(i, source):
        for key, value in source:
            yield key, i, value

    last = None
    for key, _, value in heapq.merge(*(tagged(i, s) for i, s in enumerate(sources))):
        if key == last:
            continue
        last = key
        yield key, value

def compact(self):
    old = self.tables
    newest_first = [t.items() for t in reversed(old)]
    live = ((k, v) for k, v in self._merged(newest_first) if v is not None)
    self.tables = [self._new_table(live)]
    self._write_manifest()
    for t in old:
        os.remove(t.path)
    self.stats["compactions"] += 1
```

```
heapq.merge output:  (a,0,b"2") (a,1,b"1") (b,1,b"5") (c,0,None) (c,1,b"3")
keep first per key:  (a, b"2")             (b, b"5")  (c, None)
```

1. **Tag each item with its source index.** Sources are newest first, so for equal keys the tuple with the smaller `i` sorts first. Since keys are unique within a source, two tuples never tie on `(key, i)`, and the values are never compared.
2. **A helper generator, `tagged(i, source)`.** A nested generator expression `((k, i, v) for k, v in s)` looks the same but reads `i` when it runs, not when it's made. By then `i` is the last index for every source, and the merge crashes again with the same `TypeError`.
3. **`if key == last: continue`** keeps the first (newest) version and skips the rest. `heapq.merge` holds one item per source in memory, not whole tables.
4. **Drop tombstones only in a full compaction.** A tombstone exists to hide older values. Here every table is merged, so nothing older is left. Keeping them, the test gets `100 != 50`. Merging oldest-first gets `100 != 50` too: the old values win over the deletes.
5. **New table, MANIFEST, then delete the old files.** Same rule as Step 5. Deleting first and crashing before the manifest leaves a MANIFEST that lists missing files: the store won't open (`FileNotFoundError: ... 000001.sst`). This order also passes the tests.

<details><summary>Going deeper</summary>

- **Full compaction rewrites everything.** In the benchmark, the first compaction rewrites 18,560 records (2.3 MB) and the second 34,800 (4.3 MB): each one copies all the data again. RocksDB's leveled compaction merges a small range into the next level instead, so data is rewritten about once per level.
- **Tombstones in partial compactions** must be kept until the merge reaches the oldest level, or a deleted value comes back.
</details>

> **Remember:** merge `(key, source_index, value)` so ties break by age, keep the first per key. In a full compaction, drop tombstones. Write the new table and the MANIFEST before deleting anything.

#### Trace it

Tables, oldest to newest: T1 `(a,1) (b,1) (c,1)`, T2 `(b,2) (d,2)`, T3 `(a,None) (d,3)`. Fill in `compact()`'s output.

<details><summary>Answers</summary>

Newest first: T3, T2, T1. `a`: T3's tombstone wins → dropped. `b`: T2 → `(b,2)`. `c`: only T1 → `(c,1)`. `d`: T3 → `(d,3)`. Output: `(b,2) (c,1) (d,3)`, `n = 3`.
</details>

#### Questions

1. In the compaction test, why is `n` exactly 50?
   <details><summary>Answer</summary>100 keys; the 50 even ones end with a tombstone (dropped), the 50 odd ones keep their newest value (`gen 2`).</details>
2. Write amplification in the compaction test is 27,457 SSTable bytes for 5,770 bytes put (4.76×). Why so high?
   <details><summary>Answer</summary>The memtable is 300 bytes and `compact_at=4`, so there are 19 flushes and 7 compactions, and each compaction rewrites all the data. Records also carry 8 bytes of header for 8-byte keys.</details>

#### Further reading

- [Python `heapq.merge`](https://docs.python.org/3/library/heapq.html): "merge multiple sorted inputs into a single sorted output", lazily. ~3 min.
- [RocksDB wiki: Compaction](https://github.com/facebook/rocksdb/wiki/Compaction): leveled vs tiered compaction and their write, read and space amplification. ~15 min.

---

## Step 7: range scans
### `scan`

> **The big idea:** a range read is the same merge as compaction, over the memtable and every table, with the range applied and tombstones hidden at the end.

**Before you start:** Step 6's `_merged`.

#### The problem

`scan(lo, hi)` returns every live key in `[lo, hi)` in order. Sorted files make this cheap: every source is already sorted, so one merge produces the answer in order. The catch is the same as in `get`: newer versions and tombstones must win.

#### The obvious attempt

Drop tombstones from each source *before* merging, since we don't want them in the output anyway. In the test, `key00011` is deleted in the memtable but still has `value-11-0` in an older table:

```
AssertionError: Lists differ: [..., b'key00010', b'key00011', b'key00012', ...] != [..., b'key00010', b'key00012', ...]
```

Without its tombstone in the merge, the deleted key's old value has nothing to beat it.

#### The fix

```python
# inside class LSMStore
def scan(self, lo=None, hi=None):
    sources = [sorted(self.mem.items())] + [t.items() for t in reversed(self.tables)]
    for key, value in self._merged(sources):
        if lo is not None and key < lo:
            continue
        if hi is not None and key >= hi:
            break
        if value is not None:
            yield key, value
```

1. **The memtable goes first** (it's the newest) and must be sorted: a dict is in insertion order, and `heapq.merge` needs sorted inputs.
2. **Tombstones take part in the merge** and are hidden only after it chooses the newest version.
3. **`break` at `hi`.** Output is in key order, so the first key `>= hi` ends the scan. `lo` uses `continue`; a real store would seek to `lo` with the index instead of decoding from the start.

The test store has 3 tables and 10 keys in the memtable, including `key00010 → b"new"` and the tombstone for `key00011`. `scan(k(8), k(14))` gives `key00008, key00009, key00010 (b"new"), key00012, key00013`, and a full scan returns 59 keys.

> **Remember:** merge everything newest first, then filter. Tombstones are hidden after the merge, never before.

#### Questions

1. Why is `hi` exclusive?
   <details><summary>Answer</summary>Ranges then chain without overlap: `scan(a, m)` and `scan(m, z)` together cover `[a, z)` once. It's the same rule as Python slices.</details>
2. A scan is running (it's a generator) and the caller does a `put` that triggers a compaction. What could go wrong?
   <details><summary>Answer</summary>The scan's table iterators read `self.data` held in memory, so they keep working, but the scan sees a mix of old state and nothing new. With on-demand file reads, the deleted files would break it. Real stores pin a snapshot of the table list for the scan.</details>

#### Further reading

- [Python `heapq.merge`](https://docs.python.org/3/library/heapq.html): the same function, here used for output order. ~3 min.

---

## Running the benchmarks

```bash
make bench     # python3 benchmarks/bench.py --n 50000
```

Dev Mac, 2026-12-08, **measured while another job (a training run) was using the machine**, run from the scratchpad with this guide's code:

```
50,000 random writes, no fsync:     163,705 writes/sec  (21 flushes, 2 compactions, 7 tables now)
2,000 random writes, fsync each:    47,696 writes/sec
write amplification: 2.24x (SSTable bytes written / bytes put)

Bloom filters on   existing  keys:    12.3 µs/read, 1.03 tables searched/read
Bloom filters on   missing   keys:     9.2 µs/read, 0.08 tables searched/read
Bloom filters off  existing  keys:    16.6 µs/read, 5.89 tables searched/read
Bloom filters off  missing   keys:    31.6 µs/read, 7.00 tables searched/read
```

The README's recorded run (same machine, idle): 111,000 and 32,500 writes/sec; reads 17 / 12 / 26 / 45 µs.

- **Fixed numbers** (the same on any machine, and identical to the README): 21 flushes, 2 compactions, 7 tables, 2.24×, and the tables searched per read. They depend only on the seed, the sizes and the code.
- **Machine-dependent:** writes/sec and µs/read. Compare ratios: a missing key costs 3.4× more time without filters here (31.6 vs 9.2 µs; the README has 3.75×).
- **Write amplification** counts SSTable bytes only (21 flushes of 287,749 bytes + compactions of 2,301,682 and 4,315,615 bytes), not the WAL, which writes every byte once more.
- **The fsync run** uses the default 64 KB memtable, so its 2,000 writes include 3 flushes.
- **"Bloom off"** replaces `BloomFilter.might_contain` with `lambda self, k: True`, so every table is searched.

**What this tells you:**
- Writes: appends are cheap; fsync on every write costs most of the speed (and on macOS doesn't even reach the platter; see Step 2).
- Write amplification: every byte is written at least twice (WAL + flush), and each full compaction copies it again.
- Existing keys: newest first, most keys live in the big compacted table, which is the *oldest*, so without filters a read searches 5.89 tables to reach it; with filters, 1.03.
- Missing keys: filters turn "search all 7 tables" into 0.08.

#### Questions

1. Why is a missing key *faster* than an existing one with filters on (9.2 vs 12.3 µs)?
   <details><summary>Answer</summary>A missing key usually stops at 7 filter checks (0.08 searches). An existing key also decodes records in one table (1.03 searches).</details>
2. With `compact_at=8`, why are there 7 tables at the end?
   <details><summary>Answer</summary>The 8th table triggers a compaction down to 1. After the second compaction, 6 more flushes happened (21 − 15): 1 + 6 = 7 tables, plus 1,280 keys still in the memtable.</details>

---

## Reference tables

"Without it" comes from running each failure.

### `BloomFilter`

| Step | Purpose | Without it |
|---|---|---|
| `blake2b` (not `hash()`) | same positions in every process | `hash(b'key00001') % 9592`: 2601, then 4050 |
| round `m` up to a multiple of 8 | survives the bytes round-trip | `test_get_every_key`: `(False, None) != (True, ...)` |
| `h1 + i * h2` | k positions from one hash | n/a (k separate hashes, slower) |
| `all(...)` in `might_contain` | one zero bit = definitely absent | n/a |

### `WAL`

| Step | Purpose | Without it |
|---|---|---|
| `[crc][len]` header | detect torn and damaged entries | torn tail: `(b'b', b'')` or `struct.error` |
| `f.flush()` | bytes reach the OS | `test_unflushed_writes_survive_a_crash`: `None != b'value-49-0'` |
| `os.fsync` if `sync` | survives a power cut | 20.3 vs 1.3 µs per append |
| stop at first bad entry | never raise during recovery | store can't open after a crash |

### `write_sstable` / `SSTable`

| Step | Purpose | Without it |
|---|---|---|
| sparse index of `len(data)` offsets | jump near the key | 50.5 records decoded per lookup vs 8.26 |
| `.tmp` + fsync + `os.replace` | no half file under the real name | half file: `bad magic 0x8` |
| `return path` | the tests use it | `TypeError: ... not NoneType` |
| magic check | reject foreign or unfinished files | `test_bad_magic` fails |
| `bisect_right - 1` | last index key `<=` key | `bisect_left`: index keys not found |

### `LSMStore`

| Step | Purpose | Without it |
|---|---|---|
| WAL before memtable | no acknowledged write is lost | (crash window; not testable here) |
| `key in self.mem` | memtable tombstones stop the search | `b'value-175-0' != None` |
| `reversed(self.tables)` | newest wins | `b'value-0-0' != None` |
| `if found:` (not `if value`) | table tombstones stop the search | `b'value-0-1' != None` |
| flush: table, manifest, reset | data always has a home | crash between: 0 of 50 keys (tests pass) |
| `(key, i, value)` in the merge | ties break by age | `TypeError` on a tombstone |
| drop tombstones in `compact` | reclaim space | `100 != 50` |
| compact: manifest before delete | never list missing files | `FileNotFoundError` on open (tests pass) |
| tombstones hidden after the merge | deletes hide older values in scans | `key00011` reappears |

---

## Notes on the scaffold (for the maintainer)

- **`write_sstable`'s docstring and signature say `-> None`, but the tests use its return value** (`p = write_sstable(...)`, `SSTable(write_sstable(...))`). Returning nothing errors 7 of the 9 SSTable tests with `TypeError: expected str, bytes or os.PathLike object, not NoneType`. The docstring should say "return path".
- **`SSTable.get`'s docstring says to use `bisect.bisect_right`, but `lsm.py` doesn't import `bisect`.** The guide adds `import bisect` in the Step 3 block.
- **Undocumented attributes the scaffold and tests rely on:** `SSTable.path`, `SSTable.n` (`test_compaction_...` checks `tables[0].n == 50`), `SSTable.bloom`; `LSMStore.stats` with keys `flushes`, `compactions`, `bytes_written` (used by `_new_table`, the tests and the benchmark), `bloom_skips`, `sstable_reads`; `LSMStore.next_id`, `.wal`, `.path`.
- **`BloomFilter(0)` raises `ZeroDivisionError`** (`m / n`). A compaction that drops every key writes an empty table; the docstring doesn't warn about it. The guide passes `max(1, len(items))`.
- **Test gaps, crash ordering.** Two wrong orders pass all 26 tests: resetting the WAL before writing the MANIFEST in `flush` (a crash in between loses all 50 keys in our simulation), and deleting old tables before the MANIFEST in `compact` (the store then fails to open: `FileNotFoundError`). The tests only "crash" between whole calls. A test could monkeypatch `_write_manifest` to raise and then reopen.
- **No test checks the WAL-before-memtable order in `put`** (same reason).
- **README mismatches:** none in the counts; the benchmark reproduces the README's 21 flushes, 2 compactions, 2.2×, 1.03 / 0.08 / 5.9 / 7.0 tables exactly. The README's timings are from an idle machine; ours were taken during a training run and came out faster (163,705 vs 111,000 writes/sec).
- **Benchmark counters:** write amplification counts SSTable bytes only, not the WAL (which adds another 1.14×: 129-byte entries per 113 bytes put). The fsync row includes 3 flushes of the default 64 KB memtable.
- **The README's "fsync is a lie" note is right for this Mac:** `os.fsync` 20.3 µs per append vs `F_FULLFSYNC` 4,047 µs (measured while busy).

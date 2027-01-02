# Storage and API changes since 0.9.0

## Compatibility and migration

**KV and vector databases keep their existing table layouts, headers and value encodings.** The standalone DataPacker format is unchanged. Regression tests read a database created by 0.9.0 and require byte-identical KV rewrites; the original extension also reads new KV/vector records alongside new column tables. This is targeted compatibility evidence, not a guarantee covering every historical version or malformed file.

**Columns have a new, incompatible physical format.** New `kvault_col_*` tables use an independent version marker. Legacy `col_*` data is neither read, migrated nor deleted. If you have legacy columns, export them with the old version and re-create/import them with this version before switching applications. Merely opening the old file does not make old columns appear in the new catalog.

WAL and `synchronous=NORMAL` remain unchanged. Buffered acceptance, committed visibility and power-loss durability are different guarantees. Do not copy a live main database file without its committed WAL state; use a consistent backup.

## New in 1.4.4

- **On Windows a program no longer stands still** when it reads or writes its first array while one of its threads waits for input from a pipe. That happened in 1.4.3. When stdin is a pipe, numpy is loaded with `import kohakuvault` there, as in 1.4.2.

## New in 1.4.3

- **`import kohakuvault` is faster**: numpy is loaded by the first call that needs it. Opening a file, values that are no arrays, and columns of numbers from and to lists do without it. On the computer it was measured on, the import takes 65 ms instead of 157.
- Several threads whose first use was an array and a pickle that names numpy could end with a `_DeadlockError` of Python's import. They no longer do.
- An array that cannot be given back because numpy cannot be loaded raises the error of the import. It came back as bytes.
- Nothing changes in files or in the interface.

## New in 1.4.2

- **Python 3.15**, and one wheel for each system instead of one for each Python: it runs on 3.10 and everything newer (`cp310-abi3`). Free-threaded builds of Python are not covered, as before. The Android wheel stays one for Python 3.13.
- Nothing changes in files, in the interface or in speed: packing a small dict takes about 0.2 µs more.
- To build it yourself, `maturin build --release --features abi3`; without the feature the wheel is for the one Python that builds it.

## New in 1.4.1

- **MessagePack and CBOR hold bytes and keys that are not text**, in `DataPacker`, `msgpack` and `cbor` columns, `MsgPack()` and `Cbor()`; CBOR also whole numbers of any size. NaN and the infinities go on becoming `None`; `MsgPack()`, `Cbor()` and the new `DataPacker(..., keep_nan=True)` keep them. Python objects are converted directly, not by way of JSON values, which is up to six times as fast. All other bytes are those of 1.4.0. See [What MessagePack and CBOR hold](datapacker.md#what-messagepack-and-cbor-hold).
- **`synchronous="full"`** for `Vault`, `KVault`, `ColumnVault`, `TextVault` and `VectorKVault`, and on the Rust side: a commit that has returned survives a power failure. The default stays `"normal"`. See [Power failures](vault.md#power-failures).
- **Plain numbers and small arrays come back from a `KVault` as what they were.** Whole numbers from 10**12 on came back as floats, `0.0` as `0`, `-0.0` as `-9223372036854775808`, and arrays of up to eight stored bytes (an empty one, a single `float32` scalar, two `uint8`) as text or a number.
- `ColumnVault.ensure()` of one name by several threads at once gives all of them the same column. `create_column()` of a name that is there says so in its `RuntimeError`.
- Packing a list or dict that holds itself, or more than 1023 (CBOR: 256) in each other, raises `ValueError`; those could be written, or ended the process, but never be read.

**Files.** Nothing changes in a file that 1.4.1 opens, and 1.4.0 reads what 1.4.1 writes with automatic packing and its defaults: a dict or list with bytes or with keys that are not text goes on being stored as a pickle, because no earlier release can read it as MessagePack. With `use_pickle=False`, where such values were refused, they are stored as MessagePack, or as CBOR when a whole number is beyond 64 bits; earlier releases raise an error for these and for bytes in `MsgPack()`, `Cbor()` and columns.

**Numbers in files of earlier releases.** They do not say whether they are whole. 1.4.1 reads them as whole up to 2**52 either side of zero, which covers times in milli- and microseconds; larger ones, such as times in nanoseconds, still come back as floats until they are written anew. A real number closer to zero than 2.2e-308 is taken for a whole one.

## New in 1.4.0

- **Handles of one file in one process share one opening** (writer connection, readers, page cache), without a change to the program. Ten tables of one file hold the handles and the memory of one. See [One File, Many Tables](vault.md#sharing-one-opening) for when they do not share.
- **`Vault(path)`** hands out the tables of a file, and **`with vault.batch():`** writes into several of them as one: all of it or nothing, also after a killed process.
- **`Vault.enable_cache()`** lets rows and deletions of all key-value tables wait for one common commit. See [Rows that wait](vault.md#rows-that-wait).
- `DatabaseBusy.holder` names thread, task and line of a batch in the way. `BatchFailed` is new: nothing of the batch was written.
- **Chinese, Japanese and Korean text is found by any part of it** in new `TextVault` tables. Existing tables keep their way of breaking text into words; `TextVault.words` says which it is. See [Chinese, Japanese, Korean](textvault.md#chinese-japanese-korean).
- **`compress=True`** stores the values of a table compressed. Off by default. See [Compressed values](vault.md#compressed-values).
- `KVault.items()` and `values()` take `on_unreadable=`, called with the key and the error of each value that cannot be read, in place of ending the whole read.
- `KVault.waiting_keys()` lists what waits in the cache; `close(discard=True)` gives it up.
- `TextVault` has `close()`, `read_only=` and works as a context manager.

**Files.** Tables written by 1.0.0 to 1.3.0 open unchanged, and those releases open files of 1.4.0, with two limits. A compressed value raises `Unsupported header version: 2` in them. In a new text table they find Latin words as before, but not Chinese, Japanese or Korean, show a zero-width space (U+200B) beside each such character, and add text that 1.4.0 finds only by whole runs. Pass `words="plain"` for a table that older releases go on using.

**What a program may notice.** Two handles of one file used by the same thread no longer block each other. Cache sizes given to several handles of one file are not added up; the largest counts. The size of the page cache is therefore one per file, not one per table. Objects that a forked process inherits begin anew there: they open the file for themselves, and what waited in them stays with the parent, where 1.3.0 wrote it once for each child, see [Forked processes](vault.md#forked-processes). An iterator from before the fork, a database in memory and a file with an open batch raise an error in the child. `Column.append()` no longer raises for a row that it kept: an error of a full buffer comes before the row is taken, so trying again does not write it twice. Rows of a `ColumnVault` that nobody closed are written when the interpreter ends. A `ColumnVault` with a `flush_interval` is closed when nothing refers to it any more, like one without; keep it as long as you use its columns.

## New in 1.3.0

- **`enable_auto_pack(use_pickle=False)` also refuses to read pickles.** Reading a pickled value raises the new `PickleRefused` (a `KohakuVaultError`) with its `key` and runs no code, in `KVault`, `TextVault` and `VectorKVault`. The flag used to govern writing only. Listing keys and deleting work; `KVault.pop()` leaves a refused value in place.
- `del text_vault[key]` finds its row without decoding the value.
- The default (`use_pickle=True`) reads and writes as before. 1.3.0 changes no storage format; files of 1.0.0 to 1.2.1 open unchanged.

## New in 1.2.0

- Pure-Rust library crate support (`crate-type = ["cdylib", "rlib"]`): the `python` Cargo feature is now optional (`default = ["python", "schema-validation"]`), allowing Rust crates to depend on `kohakuvault` with `default-features = false` and zero Python linkage.
- Public pure-Rust APIs exposed at crate root: `KVault` (`KVaultOptions`, caching, atomic `put_many`/`get_many`, keyset scans, MessagePack header encoding), `ColumnVault` (fixed-width & variable-width bounded BLOB blocks, `ensure`, `take_fixed`, read-only snapshots), `TextVault` (FTS5 BM25 search, `insert_many`, newest-first `tail`, read-only mode), plus `CSBPlusTree` and `LockFreeSkipList`.
- 1.2.0 changes no storage format or Python API; 1.0.0 and 1.1.0 databases open unchanged.

## New in 1.1.0

- `TextVault.insert_many(items)` inserts an iterable of `(texts, value)` pairs in one transaction and returns the rowids in input order. Inputs are parsed and packed before the write starts; any failure inserts nothing.
- KV `keys()` reads only the key column, and skips the cache merge when nothing is pending.

1.1.0 changes no storage format; 1.0.0 databases open unchanged.

## New features

- Buffer-oriented columns: NumPy/tensor `append_array`, `read_array`, `read_buffer`, variable `read_buffers`, indexed `take`, and `iter_batches`. Reads fetch requested BLOB ranges rather than whole growing chunks.
- Atomic KV `put_many(list_or_tuple)` and ordered `get_many(keys, default=None)`. All entries in one explicit write batch commit together; duplicate keys use the last value. Numeric/structured values retain the existing serialization pipeline.
- Unlimited, keyset-paginated KV iteration with binary-prefix support and paired `items()` queries. `limit` caps total results; `batch_size` controls query size.
- File-backed independent readers, explicit `read_only=True`, snapshot-consistent multi-step reads, and pooled streaming output.
- Pending/in-flight KV cache ownership: committed and buffered reads proceed while SQLite blocks a cache flush. Failed flushes preserve newer pending replacements.
- KV reader policy controls `reader_cache_kb`, `reader_idle_limit`, inherited `mmap_size`, plus `reader_pool_stats()` for idle SQLite page-cache allocation.
- Transactional streaming overwrite, correct handling of short sink writes, retryable close, and nested cache-lock contexts.
- Vector input uses contiguous float32 buffers; vector/payload mutations commit atomically. Vector and column context managers release connections deterministically.

## Behavior changes requiring attention

| API | Change / action |
|---|---|
| Column storage | Incompatible with old column layout; export/import if needed. |
| Column slicing | Only unit-step slices; use `take()` for gathers. `read_array()` is read-only unless `copy=True`. Legacy chunk-tuning parameters are deprecated; use `block_bytes`. |
| KV iteration | No default 10,000-key cutoff. Supply `limit` when a bounded total is intended. |
| `update(other=(), **kwargs)` | Commits in batches of at most 1024 pairs instead of scalar cached writes. It bypasses cache buffering and rejects an enabled cache lock. Earlier batches survive a later failure; it is not whole-input atomic. Use a scalar loop for buffered updates or `put_many()` for a single explicit atomic batch. |
| `pop(key)` | Missing keys now raise `KeyError`; pass an explicit default (including `None`) for fallback. Removal is atomic and commits before decoding; decode errors do not undo deletion. |
| `setdefault(key, default=None)` | Supports typed defaults and optional None; returns decoded data rather than coercing defaults to bytes. Missing-key insertion commits directly and rejects an enabled cache lock. Existing defaults are not serialized. |
| `clear()` | One atomic SQL deletion, then pending retirement; SQL failure no longer leaves a partially cleared table. Commits directly like `delete()`. |
| Bytes-like KV values | `bytes`, `bytearray` and `memoryview` inputs are snapshotted as raw bytes consistently in scalar/bulk operations. Use an explicit serialization wrapper if preserving the Python container type is required. |
| `lock_cache()` | Nested scopes suppress future flush batches, not already in-flight commits. Not a transaction. Oversized bypass, close, or batch insert cannot silently discard locked pending data. |
| Background flushing | Failure warns, records `background_flush_error`, and stops that worker instead of silently swallowing errors. Retry with `flush_cache()`; successful unlocked flush clears the error. Explicitly re-enable a timed cache to restart the worker. |
| Streaming callbacks | `read(n)` must return bytes of at most n; sink `write()` must report positive integer progress, not None/bool. Zero/negative chunk sizes fail. Failed whole streams are not automatically replayed; same-vault stream callback reentry is rejected instead of deadlocking. |
| Scalar retry configuration | `retries` must be positive, backoff finite/nonnegative, and background intervals finite/positive. |
| Vector search metric | A query metric differing from the stored index metric now raises rather than being silently ignored. |
| Close/lifetime | Closed handles reject operations. Failed final flush leaves the handle retryable; close inside a KV cache-lock context is rejected. KV close now releases its writer/idle readers even if a traceback retains the native wrapper; in-progress readers retain their lease only until return. |

Serializer/deserializer callbacks run outside packer/database/cache locks and may reenter KV/vector APIs. Their nested side effects are independent operations, not rolled back with an outer serialization failure. Stream callbacks are more restricted because stream writes own a database transaction.

## Scope and operational limits

SQLite still serializes writers; no server, custom pager, ANN replacement, compression or public cross-column transaction API is added. Memory/SQLite-URI KV readers use the primary connection. Idle retention is not an active-reader cap; each active reader can allocate its own cache. Slow stream sinks can retain WAL snapshots. Iterators use fresh snapshots per page/batch, not one immutable whole-iteration snapshot. Explicit bulk calls materialize caller-bounded input. Column structural/variable-width updates remain replacement operations.

The native collection suite now compiles and runs. SkipList insert-if-absent behavior is unchanged; its stale Rust test is aligned with the existing Python contract, not changed to replacement semantics.

See [KV guide](kvault.md), [column guide](columnvault.md), [vector guide](vectors.md), and [measured performance](performance.md) for details and runnable examples.

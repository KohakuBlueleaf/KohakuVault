# One File, Many Tables

A file is opened once per process, however many tables of it are in use. `Vault` is the open form of that: it hands out the tables and writes into several of them as one.

```python
from kohakuvault import Vault

with Vault("session.db") as vault:
    events = vault.kv("events")
    notes = vault.text("notes")
    near = vault.vectors("near", dimensions=384)
    steps = vault.columns().ensure("steps", "i64")

    with vault.batch():
        events["1"] = {"kind": "note"}
        notes.insert("what happened", "1")
        near.insert(vector, "1")
        steps.append(1)
```

`kv()`, `text()`, `vectors()` and `columns()` return the ordinary `KVault`, `TextVault`, `VectorKVault` and `ColumnVault`. Asking again for a table gives the same object; asking for it with a different option (`compress=`, `words=`) raises `InvalidArgument`. Closing the vault closes all of them.

## Sharing one opening

`KVault("a.db", table="x")` and `TextVault("a.db")` need no `Vault`: handles of one file in one process share one writer connection, one pool of readers and one page cache by themselves. The file is closed with the last of them.

| Situation | What happens |
|---|---|
| Different cache or mmap sizes for one file | The largest counts. |
| One asks for `synchronous="full"` | It counts for all of them, see [Power failures](#power-failures). |
| `read_only=True`, or `enable_wal=False` | Shared only with handles that ask for the same. |
| `file:` addresses and `":memory:"` | Never shared. Tables of a memory database belong together only through one `Vault`. |
| One table is closed | Its waiting rows are written; the file stays open for the others. |
| The file was replaced by another one | A new handle opens the new file. Handles of the old one stay with the old one. |
| The file could not be read or written (I/O error) | No new handle joins that opening; the next one opens the file afresh. |
| `os.fork()` | The child's objects open the file for themselves, see [Forked processes](#forked-processes). |

Files are compared by identity, not by spelling. Move, replace or delete a file only while it is closed: Windows refuses it otherwise, and elsewhere the write-ahead log stays behind under the old name. On Unix, do not open a file with Python's own `sqlite3` module while a vault of the same process has it open: the two copies of SQLite undo each other's locks, which can damage the file. Use another process for that.

### Forked processes

Objects that a process inherits by `os.fork()` (on Linux the default of `multiprocessing` before Python 3.14, and so of PyTorch's `DataLoader`) begin anew in the child: each opens its file again at its first use, with the options it was made with, and is then as if it had just been made there. A dataset that is opened in the parent can be read by all its workers.

Nothing comes along. Rows that wait, the cache, half-filled columns and their timers stay with the parent, which writes them once; the child sees what is committed and may read and write from there. A cache is off in the child until it is enabled there.

Where beginning anew would mean something else, an error says what to do:

| Inherited | In the child |
|---|---|
| A batch that was open at the fork, or a value that was being streamed into the file | That file cannot be opened. |
| An iterator that was begun before the fork | It ends with an error; begin a new one. |
| A database in memory | It stays with the parent. |
| A read or write of another thread that did not end within 50 milliseconds, for which the fork waits | No file can be opened. |

In the first and the last case start the process with `multiprocessing.get_context("spawn")`, or fork while no thread uses a vault.

A child that opens nothing does nothing with SQLite, so forking to start another program is always safe. At the first opening of a file in the child the connections inherited for it are closed without touching the file. SQLite keeps one list for each process of the locks it holds, and the child has a copy of the parent's list but none of its locks; with the inherited connections in place it would take the parent's locks for its own, write without one, and lose commits.

### Reading through mapped memory

With `mmap_size` SQLite reads pages of the file through memory that maps it, which makes reading many small rows up to twice as fast. **If the drive goes away, reading a mapped page ends the process** (a bus error on Linux), where an ordinary read raises an error. Pass `mmap_size=0` for a file on a drive that can be unplugged or on a network share. `Vault` has it off; `KVault` and `VectorKVault` map up to 256 MiB of a file they open by path, and use what the vault has when they come from one.

## Batches

Everything written inside `with vault.batch():` is committed together at the end of the block. If the block raises, nothing of it remains and the exception comes out unchanged. After a killed process all of it is there or none of it. After a power failure the last commits may be missing, each of them as a whole, unless the file was opened with [`synchronous="full"`](#power-failures).

- **Who belongs to it.** Every handle of that file, used by the thread (and the asyncio or trio task) that opened the batch, also a `KVault(path)` of another part of the program. Their reads see what the batch has written.
- **Another thread** reads the state before the batch without waiting. Its writes wait for the end, at most `busy_seconds` (5), then raise `DatabaseBusy`.
- **Another task of the same thread** gets `DatabaseBusy` at once when it writes, because waiting would stop the batch as well. Do not `await` inside a batch, or write from another thread.
- **Another program** that is writing makes the `with` line itself wait and then raise `DatabaseBusy`.
- `DatabaseBusy.holder` names thread, task and source line of the batch in the way; it is `None` for another program.
- **Nested batches.** An inner block that raises takes back its own writes only. If the exception is caught, the outer one goes on.
- **A single refused write** that is caught leaves the rest of the batch valid.
- **A full disk or a write error** ends the batch: every later write and the end of the block raise `BatchFailed`, also when the first error was caught.
- **Rows that wait in a cache** are committed before the batch begins and are not taken back with it; what the file refuses goes on waiting. Inside a batch nothing is buffered.
- **Tables and columns made in a batch.** A table that was first opened in a batch exists also when the batch is taken back, empty. A column that was created in it does not: its `Column` raises `NotFound`.
- **Without a write-ahead log** a reader can delay the commit; after `busy_seconds` it raises `DatabaseBusy` and the whole batch is taken back.
- `KVault.optimize()` and `checkpoint()` cannot run inside a batch.

`with vault.batch() as batch:` gives the batch itself; `batch.commit()` commits before the end of the block, and what follows in it is written by itself. A batch object can be entered again, each block being a batch of its own. Values that a `put_file()` streams in hold the writer as long as data comes; others wait for it and give up after 30 seconds without a chunk.

## Power failures

```python
vault = Vault("ledger.db", synchronous="full")      # also KVault, ColumnVault, TextVault, VectorKVault
```

| `synchronous` | After a power failure or a crash of the system |
|---|---|
| `"normal"` (default) | The file is whole. The last commits can be missing. |
| `"full"` | The file is whole, and every commit that has returned is in it. |

A program that crashes or is killed loses no commit with either. `"full"` makes every commit wait until the drive has it, which takes from a fraction of a millisecond to some ten milliseconds each; `batch()` and `enable_cache()` make one commit out of many. Rows that wait in a cache are in no commit yet, so call `flush()` for those that must not be lost.

Tables of one file share one connection, and a commit is one for all of them. So the setting belongs to the file for as long as the process has it open: when one handle asks for `"full"`, every commit from then on is made like that, of the other tables too, and a batch that is open at that moment is covered. It ends when the last handle of the file is closed. `synchronous` of each object says what counts now. Other programs choose for their own commits. Handles that do not share an opening (`read_only=True`, `enable_wal=False`, `file:` addresses) do not share this either.

Whether a drive keeps what it has reported as written is up to the drive.

## Rows that wait

```python
vault.enable_cache(cap_bytes=64 << 20, flush_threshold=16 << 20)
events["2"] = {"kind": "late"}
events.delete("1")
events.waiting_keys()  # [b"1", b"2"]
vault.flush()          # one commit for all key-value tables; returns the number of rows
```

`Vault.enable_cache()` lets writes and deletions of all key-value tables wait together and commits them together. If the file refuses that commit everything goes on waiting and stays readable. A process that ends without `flush()` or `close()` loses what waits.

A flush takes the rows of all tables at one moment: a row that a thread wrote after another one is never in the file without it. The exception is a table that cannot be written although the file can, because it is damaged or was removed. Its rows go on waiting and are named in the error of `flush()`; those of the other tables are written.

`vault.close(discard=True)` gives up what waits and writes nothing more, for a drive that is gone.

## Compressed values

```python
events = vault.kv("events", compress=True)      # also TextVault, VectorKVault, KVault(path, ...)
```

Off by default, chosen per table and remembered by the file. Values of 128 bytes and more are stored with zlib when that makes them smaller; every value says itself whether it is compressed, so a table may hold both, and turning it off (`compress=False`) changes new values only. Reading is the same either way. Values streamed in with `put_file()` are stored as they come.

Releases before 1.4 answer such a value with `Unsupported header version: 2`. With auto-pack turned off they return the stored bytes, header included.

## In Rust

The pure-Rust `KVault`, `TextVault` and `ColumnVault` of the crate keep a connection of their own each; sharing and batches are part of the Python package. `KVaultOptions::synchronous(Synchronous::Full)` and `with_synchronous()` of the other two make commits survive a [power failure](#power-failures).

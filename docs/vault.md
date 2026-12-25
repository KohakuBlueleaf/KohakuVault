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
| `read_only=True`, or `enable_wal=False` | Shared only with handles that ask for the same. |
| `file:` addresses and `":memory:"` | Never shared. Tables of a memory database belong together only through one `Vault`. |
| One table is closed | Its waiting rows are written; the file stays open for the others. |
| The file was replaced by another one | A new handle opens the new file. Handles of the old one stay with the old one. |
| The file could not be read or written (I/O error) | No new handle joins that opening; the next one opens the file afresh. |
| `os.fork()` | The child has to open the file again, see [Forked processes](#forked-processes). |

Files are compared by identity, not by spelling. Move, replace or delete a file only while it is closed: Windows refuses it otherwise, and elsewhere the write-ahead log stays behind under the old name. On Unix, do not open a file with Python's own `sqlite3` module while a vault of the same process has it open: the two copies of SQLite undo each other's locks, which can damage the file. Use another process for that.

### Forked processes

Handles that a process inherits by `os.fork()` (on Linux the default of `multiprocessing` before Python 3.14) raise an error, and closing them does nothing. The child opens the file again and has an opening of its own; rows that waited in the parent stay with the parent.

A file that was in use at the very moment of the fork cannot be opened in the child: a batch was open, or another thread was just reading, writing, opening or closing it. SQLite would then take the parent's locks for the child's own, and commits could be lost, so opening raises an error that says so. Other files are not affected. Start such a process with `multiprocessing.get_context("spawn")`, or fork while nobody uses the file.

## Batches

Everything written inside `with vault.batch():` is committed together at the end of the block. If the block raises, nothing of it remains and the exception comes out unchanged. After a killed process all of it is there or none of it. After a power cut the last commits may be missing, each of them as a whole (`synchronous=NORMAL`).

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
- `optimize()` and `checkpoint()` cannot run inside a batch.

`with vault.batch() as batch:` gives the batch itself; `batch.commit()` commits before the end of the block, and what follows in it is written by itself. A batch object can be entered again, each block being a batch of its own. Values that a `put_file()` streams in hold the writer as long as data comes; others wait for it and give up after 30 seconds without a chunk.

## Rows that wait

```python
vault.enable_cache(cap_bytes=64 << 20, flush_threshold=16 << 20)
events["2"] = {"kind": "late"}
events.delete("1")
vault.waiting()        # {"events": [b"1", b"2"]}
vault.flush()          # one commit for all key-value tables; returns the number of rows
```

`Vault.enable_cache()` lets writes and deletions of all key-value tables wait together and commits them together. If the file refuses that commit everything goes on waiting and stays readable. A process that ends without `flush()` or `close()` loses what waits.

A flush takes the rows of all tables at one moment: a row that a thread wrote after another one is never in the file without it. The exception is a table that cannot be written although the file can, because it is damaged or was removed. Its rows go on waiting and are named in the error of `flush()`; those of the other tables are written.

`vault.close(discard=True)` gives up what waits and writes nothing more, for a drive that is gone.

## Being told of commits

```python
unsubscribe = vault.on_commit(lambda rows: print(rows))   # {"events": [b"2"], "state": [b"x"]}
```

The callback runs after each commit on the thread that made it, with the keys of each key-value table that were written or deleted. Of rows that were waiting when a batch began it is told at the end of the batch. It is called as long as the `Vault` exists and is not closed. Rows of text, vector and column tables are not told. Commits of other processes, and `clear()`, are not told. An exception of the callback is reported through `sys.unraisablehook` and does not reach the writer. A callback that writes is told of its own write too.

## Compressed values

```python
events = vault.kv("events", compress=True)      # also TextVault, VectorKVault, KVault(path, ...)
```

Off by default, chosen per table and remembered by the file. Values of 128 bytes and more are stored with zlib when that makes them smaller; every value says itself whether it is compressed, so a table may hold both, and turning it off (`compress=False`) changes new values only. Reading is the same either way. Values streamed in with `put_file()` are stored as they come.

Releases before 1.4 answer such a value with `Unsupported header version: 2`. With auto-pack turned off they return the stored bytes, header included.

## In Rust

The pure-Rust `KVault`, `TextVault` and `ColumnVault` of the crate keep a connection of their own each; sharing and batches are part of the Python package.

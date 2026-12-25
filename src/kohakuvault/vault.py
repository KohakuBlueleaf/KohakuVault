"""One file, opened once, with all its tables."""

import os
import threading
import weakref
from typing import Any, Callable, Dict, List, Optional

from . import errors as E
from ._kvault import _Vault
from .batch import Batch
from .column_proxy import ColumnVault
from .proxy import KVault, PathLike
from .text_proxy import TextVault
from .vector_proxy import VectorKVault


def _mapped(call, *args):
    try:
        return call(*args)
    except Exception as ex:
        mapped = E.map_exception(ex)
        if mapped is ex:
            raise
        raise mapped from ex


class Vault:
    """A file whose tables are used, and written, together.

    Examples
    --------
    >>> vault = Vault("session.db")
    >>> events = vault.kv("events")
    >>> notes = vault.text("notes")
    >>> with vault.batch():
    ...     events["1"] = {"kind": "note"}
    ...     notes.insert("what happened", 1)

    Parameters
    ----------
    path : str | Path | os.PathLike
        SQLite database file, or ``":memory:"``.
    read_only : bool, default=False
        Open an existing file without ever writing to it.
    enable_wal : bool, default=True
        Use a write-ahead log. Turn it off for a file on a network share.
    page_size : int, default=32768
        SQLite page size; counts for a new file only.
    cache_kb, mmap_size : int
        Page cache of the writer connection and memory-mapped I/O. When several
        openers of one file ask for different sizes the largest counts.
    reader_cache_kb, reader_idle_limit : int
        Page cache of each reader, and how many idle readers are kept.
    busy_seconds : float, default=5.0
        How long a write waits for a batch of somebody else, or for another program,
        before it raises ``DatabaseBusy``.
    """

    def __init__(
        self,
        path: PathLike,
        *,
        read_only: bool = False,
        enable_wal: bool = True,
        page_size: int = 32768,
        cache_kb: int = 8192,
        mmap_size: int = 0,
        reader_cache_kb: int = 8192,
        reader_idle_limit: int = 8,
        busy_seconds: float = 5.0,
    ):
        self._path = os.fspath(path)
        self._read_only = read_only
        self._lock = threading.RLock()
        self._tables: Dict[tuple, Any] = {}
        self._cache = None
        self._listeners: Dict[object, Callable] = {}
        self._closed = False
        self._process = os.getpid()
        self._native = _mapped(
            _Vault,
            self._path,
            read_only,
            enable_wal,
            page_size,
            cache_kb,
            mmap_size,
            reader_cache_kb,
            reader_idle_limit,
            busy_seconds,
        )

    @property
    def path(self) -> str:
        return self._path

    @property
    def closed(self) -> bool:
        return self._closed

    # Tables

    def _table(self, kind: str, name: str, make: Callable, wishes: Dict[str, Any]):
        """The open table, or a new one; asking again gives the same object."""
        with self._lock:
            if self._closed:
                raise ValueError("Vault is closed")
            table = self._tables.get((kind, name.lower()))
            if table is not None and not table.closed:
                for wish, value in wishes.items():
                    if value is not None and getattr(table, wish) != value:
                        raise E.InvalidArgument(
                            f"{name!r} is open with {wish}={getattr(table, wish)!r}, not {value!r}"
                        )
                return table
            table = self._tables[kind, name.lower()] = make()
            return table

    def kv(self, name: str = "kv", *, compress: Optional[bool] = None) -> KVault:
        """The key-value table ``name``, created if it is missing."""

        def make():
            table = KVault(self._path, table=name, compress=compress, retries=1, _vault=self)
            if self._cache is not None:
                table._enable_shared_cache(*self._cache)
            return table

        return self._table("kv", name, make, {"compress": compress})

    def text(
        self,
        name: str = "text_vault",
        columns: Optional[List[str]] = None,
        *,
        words: Optional[str] = None,
        compress: Optional[bool] = None,
    ) -> TextVault:
        """The full-text table ``name``, created if it is missing."""

        def make():
            return TextVault(self._path, name, columns, words=words, compress=compress, _vault=self)

        wishes = {"columns": columns, "words": words, "compress": compress}
        return self._table("text", name, make, wishes)

    def vectors(
        self,
        name: str = "vec_kvault",
        dimensions: int = 768,
        *,
        metric: str = "cosine",
        vector_type: str = "f32",
        compress: Optional[bool] = None,
    ) -> VectorKVault:
        """The vector table ``name``, created if it is missing."""

        def make():
            return VectorKVault(
                self._path, name, dimensions, metric, vector_type, compress=compress, _vault=self
            )

        wishes = {
            "dimensions": dimensions,
            "metric": metric,
            "vector_type": vector_type,
            "compress": compress,
        }
        return self._table("vectors", name, make, wishes)

    def columns(self) -> ColumnVault:
        """The typed columns of the file."""
        return self._table("columns", "", lambda: ColumnVault(self), {})

    # Writing together

    def batch(self) -> Batch:
        """Commit everything written in a ``with`` block together, or nothing of it.

        An exception takes all of it back and goes on. A batch inside a batch is taken
        back alone when its exception is caught. Every table of this file that this
        thread, or this task, writes to belongs to the batch, also a ``KVault(path)``
        opened elsewhere. Other threads go on reading what was there before; when they
        write they wait for the end, at most ``busy_seconds``.
        """
        columns = self._tables.get(("columns", ""))
        if columns is not None and not columns.closed and not self.in_batch():
            try:
                columns.flush_cache()
            except E.DatabaseBusy:
                raise
            except Exception:
                # They go on waiting. Whoever writes to that column next is told.
                pass
        return Batch(self._native)

    def in_batch(self) -> bool:
        """Whether what this thread and task write now belongs to a batch."""
        return _mapped(self._native.in_batch)

    # Writing later

    def enable_cache(self, *, cap_bytes: int = 64 << 20, flush_threshold: int = 16 << 20) -> None:
        """Let rows and deletions of all key-value tables wait in memory.

        They are written with one commit for all tables: by ``flush()``, before a batch,
        when one table has ``flush_threshold`` bytes waiting, and by ``close()``. Reads
        see them at once.
        """
        with self._lock:
            self._cache = (cap_bytes, flush_threshold)
            tables = [table for table in self._tables.values() if isinstance(table, KVault)]
        for table in tables:
            if not table.closed:
                table._enable_shared_cache(cap_bytes, flush_threshold)

    def flush(self) -> int:
        """Write all that waits with one commit, and return how many entries that were.

        When the file refuses it everything goes on waiting, and may be flushed again.
        Where it refuses single tables only, the rows of the others are written, and the
        error names those that go on waiting.
        """
        return _mapped(self._native.flush)

    def waiting(self) -> Dict[str, List[bytes]]:
        """The keys whose rows or deletions wait, for each table that has any."""
        return _mapped(self._native.waiting)

    def on_commit(self, listener: Callable[[Dict[str, List[bytes]]], None]) -> Callable[[], None]:
        """Call ``listener({table: [keys]})`` after each commit to a key-value table.

        It is called on the thread that wrote, once the rows are in the file; for rows
        that were waiting when a batch began that is after the batch. Keys that
        ``clear()`` removed are not named. Returns a function that ends it; it also ends
        with this ``Vault``.
        """
        key = object()
        self._listeners[key] = listener
        vault = weakref.ref(self)

        # The file is open as long as somebody uses it, so it must not refer to the vault.
        def tell(rows):
            listener = getattr(vault(), "_listeners", {}).get(key)
            if listener is not None:
                listener(rows)

        number = _mapped(self._native.on_commit, tell)

        def unsubscribe():
            if self._listeners.pop(key, None) is not None:
                self._native.off_commit(number)

        return unsubscribe

    # Upkeep

    def checkpoint(self) -> None:
        """Move what is in the write-ahead log into the file."""
        _mapped(self._native.checkpoint)

    def optimize(self) -> None:
        """Rebuild the file without its free pages. Can take long."""
        _mapped(self._native.optimize)

    def reader_pool_stats(self) -> Dict[str, int]:
        """Idle readers, and the bytes of their page caches."""
        count, cache_bytes = _mapped(self._native.reader_pool_stats)
        return {"idle_connections": count, "sqlite_cache_bytes": cache_bytes}

    def close(self, discard: bool = False) -> None:
        """Write what waits and close all tables.

        If that fails the vault stays open. With ``discard`` nothing more is written,
        for a drive that is gone.
        """
        with self._lock:
            if self._closed:
                return
            tables = list(self._tables.values())
        # What a fork has copied waits in the other process.
        discard = discard or self._process != os.getpid()
        if not discard:
            self.flush()
        for table in tables:
            if isinstance(table, (KVault, ColumnVault)):
                table.close(discard=discard)
            else:
                table.close()
        with self._lock:
            self._closed = True
            self._tables.clear()
            self._listeners.clear()
        self._native.close(discard)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Vault({self._path!r}, status={'closed' if self._closed else 'open'})"

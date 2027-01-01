"""Buffer-oriented columns backed by transactional SQLite blocks."""

import atexit
import operator
import os
import struct
import sys
import threading
import warnings
import weakref
from collections.abc import Iterator, MutableSequence
from contextlib import contextmanager

from . import errors as E
from ._kvault import _ColumnVault
from .arrays import np
from .batch import Batch
from .column_codec import ColumnCodec
from .forked import Handle, check_generation, generation, remember


def parse_dtype(dtype: str) -> tuple[str, int, bool]:
    codec = ColumnCodec(dtype)
    return dtype, codec.elem_size, codec.elem_size == 0


def _shifted(ends: bytes, base: int) -> bytes:
    """Row ends, each a u64, moved by ``base``."""
    # One sum of two long integers: no end comes near 2**64, so none carries into the next.
    moves = int.from_bytes(struct.pack("<Q", base) * (len(ends) // 8), "little")
    return (int.from_bytes(ends, "little") + moves).to_bytes(len(ends), "little")


class _ColumnState(Handle):
    """Shared lifetime state without a vault/column reference cycle."""

    def __init__(self, path: str, make, read_only: bool):
        self.read_only = read_only
        self._begin()
        super().__init__(path, make)

    def _begin(self) -> None:
        self.closing = False
        self.error = None
        self.lock = threading.Lock()
        self.generation = generation()

    def _start_anew(self) -> None:
        self._begin()
        super()._start_anew()

    def _check_open(self) -> None:
        if self.closed:
            raise ValueError("ColumnVault is closed")
        if self.error is not None:
            error, self.error = self.error, None
            raise RuntimeError("Automatic column flush failed; pending data is retained") from error

    def _check_writable(self) -> None:
        self._check_open()
        if self.closing:
            raise ValueError("ColumnVault is closing")
        if self.read_only:
            raise PermissionError("ColumnVault is read-only")


class Column(MutableSequence):
    """A typed column with scalar convenience and contiguous batch operations."""

    def __init__(self, vault, col_id, name: str, codec: ColumnCodec, block_bytes: int):
        self._vault = vault._state
        self._col_id = col_id
        self._name = name
        self._codec = codec
        self._dtype = codec.dtype
        self._elem_size = codec.elem_size
        self._block_bytes = block_bytes
        self._begin()

    def _begin(self) -> None:
        """Without rows that wait; those of a parent process are not of this one."""
        self._lock = threading.RLock()
        self._cache_enabled = False
        self._cap_bytes = 0
        self._flush_threshold = 0
        self._buffer = bytearray()
        self._offsets = bytearray(8)
        self._pending_rows = 0
        # How often rows went from the buffer to the file, or back.
        self._moves = 0
        # Last, because other threads go on once it is right.
        self._generation = self._vault.generation

    def _begin_anew(self) -> None:
        with self._vault.lock:
            if self._generation != self._vault.generation:
                self._begin()

    @property
    def name(self) -> str:
        return self._name

    def _check_open(self) -> None:
        if self._generation != self._vault.generation:
            self._begin_anew()
        self._vault._check_open()
        if self._col_id.is_gone():
            raise E.NotFound(self._name)

    def _check_writable(self) -> None:
        if self._generation != self._vault.generation:
            self._begin_anew()
        self._vault._check_writable()
        if self._col_id.is_gone():
            raise E.NotFound(self._name)

    @property
    def dtype(self) -> str:
        return self._dtype

    def __len__(self) -> int:
        self._check_open()
        while True:
            moves = self._moves
            # Asked before the lock is taken: whoever has the file waits for that lock.
            length = self._vault.native.length(self._col_id)
            with self._lock:
                if self._moves == moves:
                    return length + self._pending_rows

    def _index(self, index: int) -> int:
        try:
            index = operator.index(index)
        except TypeError as error:
            raise TypeError("Column indices must be integers or slices") from error
        length = len(self)
        if index < 0:
            index += length
        if not 0 <= index < length:
            raise IndexError("Column index out of range")
        return index

    def _read_ready(self) -> None:
        self._check_open()
        # Reads on a buffering writer publish its pending rows first.
        if self._cache_enabled or self._pending_rows:
            self.flush_cache()

    def read_buffer(self, start: int = 0, count: int | None = None) -> bytes:
        """Read packed fixed-width bytes without constructing scalar objects."""
        self._read_ready()
        if not self._elem_size:
            raise TypeError("Use read_buffers() for variable-width columns")
        return self._vault.native.read_fixed(self._col_id, start, count)

    def read_buffers(self, start: int = 0, count: int | None = None) -> "tuple[bytes, np.ndarray]":
        """Read variable-width payload and u64 offsets in one snapshot."""
        self._read_ready()
        if self._elem_size:
            raise TypeError("Use read_buffer() for fixed-width columns")
        payload, offsets = self._vault.native.read_variable(self._col_id, start, count)
        return payload, np.frombuffer(offsets, dtype="<u8")

    def read_array(
        self, start: int = 0, count: int | None = None, *, copy: bool = False
    ) -> "np.ndarray":
        """Return a read-only numeric batch, or a writable copy when requested."""
        return self._codec.array(self.read_buffer(start, count), copy=copy)

    def read(self, start: int = 0, count: int | None = None) -> list:
        self._read_ready()
        if self._elem_size:
            return self._codec.unpack_fixed(
                self._vault.native.read_fixed(self._col_id, start, count)
            )
        payload, offsets = self._vault.native.read_variable(self._col_id, start, count)
        return self._codec.unpack_variable(payload, offsets)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                return self.read(start, max(0, stop - start))
            raise ValueError("Step slicing not supported; use take(indices) instead")
        return self.read(self._index(key), 1)[0]

    def take(self, indices, *, as_array: bool = True):
        """Gather fixed-width rows by block, preserving order and duplicates."""
        self._read_ready()
        indices = [operator.index(index) for index in indices]
        if not self._elem_size:
            # Variable-width gathers remain a convenience path.
            return [self[index] for index in indices]
        data = self._vault.native.take_fixed(self._col_id, indices)
        if as_array and self._codec.numeric:
            return self._codec.array(data)
        return self._codec.unpack_fixed(data)

    def iter_batches(
        self,
        batch_size: int | None = None,
        *,
        batch_bytes: int = 1 << 20,
        start: int = 0,
        stop: int | None = None,
        as_array: bool = True,
    ) -> Iterator:
        """Iterate to the initial row count, with no total-row limit."""
        self._read_ready()
        if batch_bytes <= 0:
            raise ValueError("batch_bytes must be positive")
        if batch_size is None:
            batch_size = max(1, batch_bytes // (self._elem_size or 256))
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        length = len(self)
        start, stop, _ = slice(start, stop).indices(length)

        begun = generation()
        for offset in range(start, stop, batch_size):
            count = min(batch_size, stop - offset)
            if as_array and self._codec.numeric:
                yield self.read_array(offset, count)
            else:
                yield self.read(offset, count)
            check_generation(begun)

    def __iter__(self) -> Iterator:
        begun = generation()
        for batch in self.iter_batches(as_array=False):
            for value in batch:
                yield value
                check_generation(begun)

    def _commit(self, payload: bytes, offsets: bytes | None) -> None:
        if self._elem_size:
            self._vault.native.append_fixed(self._col_id, payload)
        else:
            self._vault.native.append_variable(self._col_id, payload, offsets)

    @contextmanager
    def _writing(self):
        """Hold the file for writing, then this column; commit before letting go of it.

        A thread that has a batch open waits for the column while it holds the file, so
        nobody waits for the file while holding the column.
        """
        self._check_writable()
        with Batch(self._vault) as batch, self._lock:
            self._check_writable()
            yield
            batch.commit()

    def _buffer_bytes(self) -> int:
        return len(self._buffer) + (len(self._offsets) - 8 if not self._elem_size else 0)

    def _keep(self, payload: bytes, offsets: bytes | None, count: int) -> bool:
        """Buffer rows if they fit, and tell whether the buffer is to be flushed."""
        base = len(self._buffer)
        self._buffer.extend(payload)
        if offsets is not None:
            if count == 1:
                self._offsets.extend(struct.pack("<Q", len(self._buffer)))
            else:
                self._offsets.extend(_shifted(offsets[8:], base))
        self._pending_rows += count
        return self._buffer_bytes() >= self._flush_threshold

    def _queue(self, payload: bytes, offsets: bytes | None, count: int) -> None:
        cost = len(payload) + (count * 8 if offsets is not None else 0)
        # What a batch writes is taken back with it, so it does not wait here.
        if self._cache_enabled and cost <= self._cap_bytes and not self._vault.native.in_batch():
            self._let_wait(payload, offsets, count, cost)
            return
        with self._lock:
            self._check_writable()
            waiting = self._pending_rows
        if count == 0:
            return
        if not waiting:
            self._commit(payload, offsets)
            return
        # Oversized batches bypass the cache instead of breaking its bound.
        with self._writing():
            self.flush_cache()
            self._commit(payload, offsets)

    def _let_wait(self, payload: bytes, offsets: bytes | None, count: int, cost: int) -> None:
        """Buffer rows, and flush once enough wait.

        An error means that these rows were not taken. A flush that fails after they were
        is told to whoever appends next.
        """
        flushed = False
        while True:
            with self._lock:
                # Recheck after serialization and acquiring the column lock.
                self._check_writable()
                if count == 0:
                    return
                size = self._buffer_bytes()
                fits = size + cost <= self._cap_bytes
                if fits and (flushed or size < self._flush_threshold):
                    full = self._keep(payload, offsets, count)
                    break
            # Nobody waits for a batch of somebody else while there is room.
            if not fits or not self._vault.native.has_batch_elsewhere():
                try:
                    self.flush_cache()
                except E.DatabaseBusy:
                    if not fits:
                        raise
            flushed = True
        if full and not flushed and not self._vault.native.has_batch_elsewhere():
            try:
                self.flush_cache()
            except Exception:
                pass

    def append(self, value) -> None:
        self._check_writable()
        payload = self._codec.pack_one(value)
        offsets = struct.pack("<QQ", 0, len(payload)) if not self._elem_size else None
        self._queue(payload, offsets, 1)

    def extend(self, values) -> None:
        self._check_writable()
        payload, offsets, count = self._codec.pack_batch(values)
        self._queue(payload, offsets, count)

    def append_array(self, values: "np.ndarray") -> None:
        """Append an (N, *shape) numeric batch without per-element serialization."""
        if not self._codec.numeric:
            raise TypeError("append_array requires a numeric or fixed-shape vector column")
        self.extend(values)

    def __setitem__(self, key, values) -> None:
        with self._writing():
            self.flush_cache()
            if isinstance(key, slice):
                start, stop, step = key.indices(len(self))
                values = list(values)
                if len(values) != len(range(start, stop, step)):
                    raise ValueError(
                        "Slice length mismatch: assignment must preserve the number of rows"
                    )
                if step != 1:
                    raise ValueError("Step slicing not supported; use explicit updates instead")
            else:
                start = self._index(key)
                stop = start + 1
                values = [values]

            if self._elem_size:
                payload, _, _ = self._codec.pack_batch(values)
                self._vault.native.overwrite_fixed(self._col_id, start, payload)
            else:
                current = self.read()
                current[start:stop] = values
                self._replace(current)

    def _replace(self, values) -> None:
        payload, offsets, _ = self._codec.pack_batch(values)
        if self._elem_size:
            self._vault.native.replace_fixed(self._col_id, payload)
        else:
            self._vault.native.replace_variable(self._col_id, payload, offsets)

    def __delitem__(self, key) -> None:
        with self._writing():
            self.flush_cache()
            current = self.read()
            del current[key]
            self._replace(current)

    def insert(self, index: int, value) -> None:
        with self._writing():
            self.flush_cache()
            current = self.read()
            current.insert(operator.index(index), value)
            self._replace(current)

    def clear(self) -> None:
        with self._writing():
            self.flush_cache()
            self._vault.native.clear(self._col_id)

    def enable_cache(self, cap_bytes: int = 8 << 20, flush_threshold: int | None = None) -> None:
        self._check_writable()
        if cap_bytes <= 0 or (flush_threshold is not None and flush_threshold <= 0):
            raise ValueError("Cache sizes must be positive")
        self.flush_cache()
        with self._lock:
            self._cap_bytes = cap_bytes
            self._flush_threshold = min(cap_bytes, flush_threshold or (1 << 20))
            self._cache_enabled = True

    def flush_cache(self) -> int:
        self._check_open()
        with self._lock:
            if not self._pending_rows:
                return 0
        nested = self._vault.native.in_batch()
        with Batch(self._vault) as batch, self._lock:
            if not self._pending_rows:
                return 0
            size, rows = self._buffer_bytes(), self._pending_rows
            payload = bytes(self._buffer)
            offsets = bytes(self._offsets) if not self._elem_size else None
            self._commit(payload, offsets)
            flushed = threading.Event()
            if nested:
                self._vault.native.when_undone(
                    lambda: self._put_back(payload, offsets, rows) if flushed.is_set() else None
                )
            batch.commit()

            # A failed transaction leaves the complete buffer available for retry.
            self._buffer.clear()
            self._offsets = bytearray(8)
            self._pending_rows = 0
            self._moves += 1
            flushed.set()
            return size

    def _put_back(self, payload: bytes, offsets: bytes | None, rows: int) -> None:
        """Let rows wait again, before all others, whose batch was taken back."""
        with self._lock:
            later, later_offsets, later_rows = self._buffer, self._offsets, self._pending_rows
            self._buffer = bytearray(payload)
            self._offsets = bytearray(8) if offsets is None else bytearray(offsets)
            self._pending_rows = rows
            self._moves += 1
            if later_rows:
                # Only the ends of the rows count; the leading zero is there already.
                self._keep(
                    bytes(later),
                    None if offsets is None else bytes(later_offsets),
                    later_rows,
                )

    def disable_cache(self) -> None:
        self._cache_enabled = False
        try:
            self.flush_cache()
        except BaseException:
            self._cache_enabled = True
            raise

    @contextmanager
    def cache(self, cap_bytes: int = 8 << 20, flush_threshold: int | None = None):
        previous = (self._cap_bytes, self._flush_threshold) if self._cache_enabled else None
        self.enable_cache(cap_bytes, flush_threshold)
        try:
            yield self
        finally:
            if previous is None:
                self.disable_cache()
            else:
                self.enable_cache(*previous)

    def storage_info(self) -> dict[str, int]:
        self._read_ready()
        blocks, used, capacity = self._vault.native.storage_info(self._col_id)
        return {"blocks": blocks, "payload_bytes": used, "capacity_bytes": capacity}

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, dtype={self.dtype!r}, length={len(self)})"
        )


class VarSizeColumn(Column):
    """Variable-width column using bounded payload blocks and u64 offsets."""


# Those whose rows are written when the interpreter ends.
_open_vaults = weakref.WeakSet()


@atexit.register
def _flush_open_vaults() -> None:
    for vault in list(_open_vaults):
        if vault._closed:
            continue
        try:
            vault._stop_worker()
            vault.flush_cache()
        except Exception as error:
            warnings.warn(f"Rows of {vault!r} were not written: {error}", ResourceWarning)


class ColumnVault:
    """Column catalog sharing a SQLite file with KV and vector vaults.

    Takes a path, or a ``Vault`` or ``KVault`` whose file it is to use.

    The new column format does not read legacy col_* tables. Use close() or a
    context manager to flush pending writes and release file handles explicitly.

    ``synchronous="full"`` makes commits survive a power failure, see ``Vault``.
    """

    def __init__(
        self,
        kvault_or_path,
        min_chunk_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        *,
        block_bytes: int = 1 << 20,
        read_only: bool = False,
        synchronous: str = "normal",
    ):
        # Old sizing keywords remain API aliases, not legacy-format support.
        if max_chunk_bytes is not None:
            block_bytes = max_chunk_bytes
        if block_bytes <= 0 or block_bytes > 512 << 20:
            raise ValueError("block_bytes must be between 1 and 512 MiB")
        if min_chunk_bytes is not None and not 0 < min_chunk_bytes <= block_bytes:
            raise ValueError("min_chunk_bytes must be positive and no larger than block_bytes")

        source = getattr(kvault_or_path, "_path", kvault_or_path)
        self._path = os.fspath(source)
        shared = getattr(kvault_or_path, "_shared", None)
        if shared is not None:
            read_only = kvault_or_path._read_only

        def make(path):
            native = None if shared is None else shared.ready()
            return _ColumnVault(path, read_only, native, synchronous)

        self._block_bytes = block_bytes
        self._read_only = read_only
        self._columns = {}
        # Deleted columns that somebody still has, or whose batch may be taken back.
        self._deleted = weakref.WeakSet()
        self._deletions = 0
        self._start_anew()
        self._state = _ColumnState(self._path, make, read_only)
        _open_vaults.add(self)
        remember(self)

    def _start_anew(self) -> None:
        self._lock = threading.RLock()
        self._cache_config = None
        self._pause_flush = 0
        self._daemon_stop = threading.Event()
        self._daemon_thread = None

    @property
    def _inner(self):
        return self._state.native

    @property
    def _closed(self) -> bool:
        return self._state.closed

    @property
    def closed(self) -> bool:
        return self._state.closed

    @property
    def synchronous(self) -> str:
        """How safe commits to the file are: "normal" or "full", see ``Vault``."""
        return self._inner.synchronous()

    def _check_open(self) -> None:
        self._state._check_open()

    def _check_writable(self) -> None:
        self._state._check_writable()

    def create_column(
        self,
        name: str,
        dtype: str,
        chunk_bytes: int | None = None,
        use_rust_packer: bool = True,
        *,
        block_bytes: int | None = None,
    ) -> Column:
        self._check_writable()
        codec = ColumnCodec(dtype)
        size = self._size(chunk_bytes, block_bytes)
        deletions = self._deletions
        col_id = self._inner.create(name, dtype, codec.elem_size, size)
        with self._lock:
            if self._deletions == deletions:
                return self._opened(name, col_id, codec, size)
        # Another thread may have deleted this very column again.
        try:
            found = self[name]
        except E.NotFound:
            found = None
        if found is not None and found._col_id == col_id:
            return found
        return self._column(name, col_id, codec, size)

    def _size(self, chunk_bytes: int | None, block_bytes: int | None) -> int:
        size = block_bytes if block_bytes is not None else chunk_bytes
        return self._block_bytes if size is None else size

    def __getitem__(self, name: str) -> Column:
        self._check_open()
        while True:
            known = self._columns.get(name)
            # Asked before the lock is taken: whoever has the file waits for that lock.
            try:
                col_id, dtype, block_bytes = self._inner.info(name)
            except KeyError as error:
                raise E.NotFound(name) from error
            if known is not None and known._col_id == col_id:
                return known
            with self._lock:
                if self._columns.get(name) is known:
                    return self._opened(name, col_id, ColumnCodec(dtype), block_bytes)

    def _column(self, name, col_id, codec, block_bytes) -> Column:
        cls = Column if codec.elem_size else VarSizeColumn
        return cls(self, col_id, name, codec, block_bytes)

    def _opened(self, name, col_id, codec, block_bytes) -> Column:
        """The one object for the column ``col_id``, whose rows ``flush_cache()`` writes."""
        with self._lock:
            known = self._columns.get(name)
            if known is not None and known._col_id == col_id:
                return known
            # Other threads find a column until the batch that deletes it is committed.
            column = next((one for one in self._deleted if one._col_id == col_id), None)
            if column is None:
                column = self._column(name, col_id, codec, block_bytes)
            self._columns[name] = column
            if self._cache_config is not None and not column._cache_enabled:
                column.enable_cache(*self._cache_config)
            return column

    def ensure(
        self,
        name: str,
        dtype: str,
        chunk_bytes: int | None = None,
        use_rust_packer: bool = True,
        *,
        block_bytes: int | None = None,
    ) -> Column:
        """The column ``name``, created if it is missing, by any number of threads at once."""
        while True:
            try:
                column = self[name]
                break
            except E.NotFound:
                self._check_writable()
                elem_size = ColumnCodec(dtype).elem_size
                self._inner.ensure(name, dtype, elem_size, self._size(chunk_bytes, block_bytes))
        if column.dtype != dtype:
            raise ValueError(f"Column {name!r} has dtype {column.dtype!r}, not {dtype!r}")
        return column

    def list_columns(self) -> list[tuple[str, str, int]]:
        self._check_open()
        return self._inner.list_columns()

    def delete_column(self, name: str) -> bool:
        self._check_writable()
        with Batch(self._state), self._lock:
            column = self._columns.get(name)
            there = column is not None and not column._col_id.is_gone()
            if there:
                column.flush_cache()
            deleted = self._inner.delete_column(name)
            self._columns.pop(name, None)
            self._deletions += 1
            if there:
                self._deleted.add(column)
                self._inner.when_undone(lambda: self._bring_back(column))
            return deleted

    def _bring_back(self, column: Column) -> None:
        with self._lock:
            self._columns[column.name] = column

    def checkpoint(self) -> tuple[int, int, int]:
        self._check_writable()
        self.flush_cache()
        return self._inner.checkpoint_wal()

    def enable_cache(
        self,
        cap_bytes: int = 8 << 20,
        flush_threshold: int | None = None,
        flush_interval: float | None = None,
    ) -> None:
        self._check_writable()
        if cap_bytes <= 0 or (flush_threshold is not None and flush_threshold <= 0):
            raise ValueError("Cache sizes must be positive")
        if flush_interval is not None and flush_interval <= 0:
            raise ValueError("flush_interval must be positive")
        with self._lock:
            columns = self._known_columns()
            self._cache_config = (cap_bytes, flush_threshold)
        for column in columns:
            column.enable_cache(cap_bytes, flush_threshold)
        if flush_interval is not None and self._daemon_thread is None:
            self._daemon_stop.clear()
            self._daemon_thread = threading.Thread(
                target=_flush_worker,
                args=(weakref.ref(self), self._daemon_stop, flush_interval),
                daemon=True,
            )
            self._daemon_thread.start()

    def _stop_worker(self) -> None:
        self._daemon_stop.set()
        worker = self._daemon_thread
        if worker is not None:
            # The worker itself can be the last to refer to this vault, and no thread goes
            # on once the interpreter ends.
            if worker is not threading.current_thread() and not sys.is_finalizing():
                worker.join()
            self._daemon_thread = None

    def _flush_in_time(self) -> bool:
        """Flush for the worker, and tell whether it goes on."""
        with self._lock:
            paused = self._pause_flush > 0
        if paused:
            return True
        try:
            self.flush_cache()
        except Exception as error:
            if isinstance(error, E.DatabaseBusy) and error.holder is not None:
                return True  # A batch is open; the rows go on waiting.
            self._state.error = error
            return False
        return True

    def _known_columns(self) -> list[Column]:
        """The columns in use, without those that were taken back with their batch."""
        with self._lock:
            for name, column in list(self._columns.items()):
                if column._col_id.is_gone():
                    del self._columns[name]
            return list(self._columns.values())

    def flush_cache(self) -> int:
        """Write what waits, column by column; the error of one does not stop the others."""
        self._check_open()
        size, problem = 0, None
        for column in self._known_columns():
            try:
                size += column.flush_cache()
            except E.DatabaseBusy:
                raise
            except Exception as error:
                problem = problem or error
        if problem is not None:
            raise problem
        return size

    def disable_cache(self) -> None:
        self._stop_worker()
        self._check_open()
        with self._lock:
            columns = self._known_columns()
            self._cache_config = None
        for column in columns:
            column.disable_cache()

    @contextmanager
    def cache(self, cap_bytes: int = 8 << 20, flush_threshold: int | None = None):
        previous = self._cache_config
        self.enable_cache(cap_bytes, flush_threshold)
        try:
            yield self
        finally:
            if previous is None:
                self.disable_cache()
            else:
                self.enable_cache(*previous)

    @contextmanager
    def lock_cache(self):
        """Pause timer flushes; this is not a multi-column transaction."""
        with self._lock:
            self._pause_flush += 1
        try:
            yield self
        finally:
            with self._lock:
                self._pause_flush -= 1

    def close(self, discard: bool = False) -> None:
        """Write what waits and let go of the file; with ``discard`` it is given up."""
        if self._closed:
            return
        self._state.closing = True
        try:
            self._stop_worker()
            if not discard:
                self.flush_cache()
            self._inner.close()
            self._state.closed = True
        finally:
            self._state.closing = False

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        if hasattr(self, "_closed") and not self._closed:
            try:
                self.close()
            except Exception:
                warnings.warn("ColumnVault closed without a successful flush", ResourceWarning)

    def __repr__(self) -> str:
        return f"ColumnVault({self._path!r}, closed={self._closed})"


def _flush_worker(vault: weakref.ref, stop: threading.Event, interval: float) -> None:
    """Flush a vault every ``interval`` seconds as long as somebody refers to it."""
    while not stop.wait(interval):
        found = vault()
        if found is None or not found._flush_in_time():
            return
        del found

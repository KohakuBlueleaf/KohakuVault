"""What a forked process does with the objects that came with it.

They begin anew: each opens its file at its first use, as if it had just been made there.
What waited in them, and what was open, stays with the parent.
"""

import os
import threading
import weakref

from . import errors as E
from ._kvault import _after_fork, _before_fork

_FORKS = hasattr(os, "register_at_fork")

# What is told in a forked child that it is one, by its id.
_known = weakref.WeakValueDictionary()
# How many forks led to this process.
_generation = 0


def remember(thing) -> None:
    """Let ``thing._start_anew()`` be called in each process forked from this one."""
    if _FORKS:
        _known[id(thing)] = thing


def generation() -> int:
    """A number that is another one in a forked child."""
    return _generation


def check_generation(begun: int) -> None:
    """An error if an iterator was begun before the fork that made this process."""
    if begun != _generation:
        raise E.KohakuVaultError(
            "This iterator was begun before the process was forked, and goes on in the parent. "
            "Begin a new one here"
        )


def _is_in_memory(path: str) -> bool:
    if path.startswith("file:"):
        return ":memory:" in path or "mode=memory" in path
    return path in ("", ":memory:")


def _from_here(path: str) -> str:
    """``path`` so that it leads to the same file from any folder."""
    if not _FORKS or path.startswith("file:") or _is_in_memory(path):
        return path
    try:
        return os.path.join(os.getcwd(), path)
    except OSError:
        return path


class Handle:
    """A native object, and how to open it again in a forked process."""

    __slots__ = ("native", "closed", "_make", "_path", "__weakref__")

    def __init__(self, path: str, make):
        """``make`` opens the native object of a path."""
        self.closed = False
        self._make = make
        self._path = _from_here(path)
        self.native = make(path)
        remember(self)

    def ready(self):
        """The native object itself, opened by now."""
        native = self.native
        return native.now() if isinstance(native, Unopened) else native

    def _start_anew(self) -> None:
        if not self.closed and self.native is not None:
            self.native = Unopened(self)


class Unopened:
    """Stands for a native object until something is asked of it."""

    __slots__ = ("_handle", "_before", "_lock")

    def __init__(self, handle: Handle):
        before = handle.native
        self._handle = handle
        self._before = before._before if isinstance(before, Unopened) else before
        self._lock = threading.Lock()

    def now(self):
        handle = self._handle
        with self._lock:
            if handle.native is not self:
                return handle.native
            if handle.closed:
                raise E.KohakuVaultError("Vault is closed")
            if _is_in_memory(handle._path):
                raise E.KohakuVaultError(
                    "A database in memory stays with the process that made it. Use a file, or "
                    "open one in memory after the fork"
                )
            try:
                native = handle._make(handle._path)
            except Exception as ex:
                mapped = E.map_exception(ex)
                if mapped is ex:
                    raise
                raise mapped from ex
            if hasattr(native, "take_settings"):
                native.take_settings(self._before)
            handle.native = native
            return native

    def __getattr__(self, name):
        return getattr(self.now(), name)

    # Nothing waits in it, so none of these needs the file.

    def close(self, discard: bool = False) -> None:
        pass

    def finish_close(self, discard: bool = False) -> None:
        pass

    def disable_cache(self) -> None:
        pass

    def flush(self) -> int:
        return 0

    def flush_cache(self) -> int:
        return 0


def _in_child() -> None:
    global _generation
    _generation += 1
    _after_fork(True)
    for found in _known.valuerefs():
        thing = found()
        if thing is not None:
            thing._start_anew()


if _FORKS:
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=lambda: _after_fork(False),
        after_in_child=_in_child,
    )

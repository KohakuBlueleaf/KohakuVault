"""Batches, and the names of those who hold them."""

import contextlib
import os
import sys
import threading

from . import errors as E
from ._kvault import _after_fork, _before_fork, _tell_tasks_apart

_OWN_FILES = (os.path.dirname(os.path.abspath(__file__)) + os.sep, contextlib.__file__)


def _running_task():
    """The asynchronous task of this thread, and whether a loop runs here at all."""
    asyncio = sys.modules.get("asyncio")
    current_task = getattr(asyncio, "current_task", None)
    if current_task is not None:
        try:
            return current_task(), True
        except RuntimeError:
            pass
    trio = sys.modules.get("trio")
    if trio is not None:
        try:
            return trio.lowlevel.current_task(), True
        except (AttributeError, RuntimeError):
            pass
    return None, False


def _task_now() -> int:
    """A number for the running task, 0 where there is no event loop."""
    task, in_loop = _running_task()
    if task is None:
        return int(in_loop)
    return id(task)


def _who_am_i() -> str:
    """This thread, its task, and the line of the caller outside of this library."""
    who = f"thread {threading.current_thread().name!r}"
    task, _ = _running_task()
    if task is not None:
        name = task.get_name() if hasattr(task, "get_name") else getattr(task, "name", "?")
        who += f", task {name!r}"
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_OWN_FILES):
        frame = frame.f_back
    if frame is not None:
        code = frame.f_code
        who += f" (in {code.co_name}, {code.co_filename}:{frame.f_lineno})"
    return who


def _end(opened, commit: bool) -> None:
    try:
        opened.end(commit)
    except Exception as ex:
        mapped = E.map_exception(ex)
        if mapped is ex:
            raise
        raise mapped from ex


class Batch:
    """The writes of one ``with`` block, committed together at its end or not at all.

    It may be entered again, also inside itself: each block is a batch of its own.
    """

    __slots__ = ("_native", "_open")

    def __init__(self, native):
        self._native = native
        # What each thread and task has open, the innermost last.
        self._open = {}

    def __enter__(self):
        try:
            opened = self._native.batch(_who_am_i())
        except Exception as ex:
            mapped = E.map_exception(ex)
            if mapped is ex:
                raise
            raise mapped from ex
        self._open.setdefault((threading.get_ident(), _task_now()), []).append(opened)
        return self

    def commit(self) -> None:
        """Commit now; what follows in the block is written by itself."""
        opened = self._open.get((threading.get_ident(), _task_now()))
        if opened:
            _end(opened[-1], True)

    def __exit__(self, kind, value, traceback):
        me = (threading.get_ident(), _task_now())
        if me not in self._open:
            # Entered elsewhere, as when a loop ends a block in another task.
            me = next(reversed(self._open))
        opened = self._open[me].pop()
        if not self._open[me]:
            del self._open[me]
        if kind is None:
            _end(opened, True)
            return
        # The error of the block is the one that counts.
        with contextlib.suppress(E.KohakuVaultError):
            _end(opened, False)


_tell_tasks_apart(_task_now)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=lambda: _after_fork(False),
        after_in_child=lambda: _after_fork(True),
    )

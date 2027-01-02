"""numpy, loaded by the first call that needs it and not by ``import kohakuvault``."""

import importlib
import os
import stat
import sys
from typing import TYPE_CHECKING


class _WhenUsed:
    """Stands for numpy; the first name asked of it loads the module."""

    def __getattr__(self, name: str):
        # Waits while another thread is loading it.
        value = getattr(importlib.import_module("numpy"), name)
        setattr(self, name, value)
        return value


if TYPE_CHECKING:
    import numpy as np
else:
    np = _WhenUsed()


def is_array(value) -> bool:
    """Whether ``value`` is a numpy array, told without loading numpy."""
    # There is no array before its module is there.
    array = getattr(sys.modules.get("numpy"), "ndarray", None)
    return array is not None and isinstance(value, array)


def _stdin_is_a_pipe() -> bool:
    try:
        return stat.S_ISFIFO(os.fstat(0).st_mode)
    except OSError:
        return False


# On Windows loading numpy asks for the kind of stdin, and stands still for as long as
# another thread waits for input from a pipe. So there it is loaded before anybody waits.
if sys.platform == "win32" and _stdin_is_a_pipe():
    importlib.import_module("numpy")

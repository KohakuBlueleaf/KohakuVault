"""numpy is loaded by the first call that needs it, and numbers are stored as by numpy."""

import random
import subprocess
import sys
import warnings

import numpy as np
import pytest

from kohakuvault import ColumnVault, KVault, VectorKVault

# Runs in a process of its own, over a file with arrays that another process wrote.
FRESH = """
import sys, threading, typing

def still_without(step):
    assert "numpy" not in sys.modules, step

import kohakuvault
from kohakuvault.column_proxy import Column
from kohakuvault.vector_proxy import VectorKVault
still_without("import")

path = sys.argv[1]
vault = kohakuvault.Vault(path)
kv, columns = vault.kv("plain"), vault.columns()
vectors = VectorKVault(path, table="vectors", dimensions=3)
still_without("open")

plain = {"text": "a", "bytes": b"b", "dict": {"a": [1, 2.5, None]}, "whole": 7, "real": 0.5}
for key, value in plain.items():
    kv[key] = value
assert {key: kv[key] for key in plain} == plain
still_without("values")

for dtype, rows in {
    "i64": [3, -1, 2**40],
    "f32": [0.5, 2, -1.25],
    "bool": [True, False, True],
    "str": ["a", "", "ccc"],
    "msgpack": [{"a": 1}, [2], None],
}.items():
    column = columns.create_column("c_" + dtype, dtype)
    column.extend(rows)
    column.extend(row for row in rows)
    column.append(rows[0])
    with column.cache():
        column.extend(rows)
        column.extend(rows)
    column[0] = rows[1]
    column[1:3] = rows[:2]
    everything = [rows[1], *rows[:2], *rows, rows[0], *rows, *rows]
    assert list(column) == column[:] == everything
    assert column[-1] == rows[-1]
    assert column.take([1, 0], as_array=False) == [everything[1], everything[0]]
    still_without(dtype)
columns.create_column("tensors", "vec:f32:2")
still_without("a column of tensors without rows")

for wrong in ("text", 5, None):
    try:
        vectors.insert(wrong, b"")
    except kohakuvault.InvalidArgument:
        pass
    else:
        raise AssertionError(wrong)
still_without("what is no array")

kept = vault.kv("arrays")
sys.modules["numpy"] = None
for read in (lambda: kept["array"], lambda: columns["numbers"].read_array()):
    try:
        found = read()
    except (ImportError, kohakuvault.KohakuVaultError):
        pass
    else:
        raise AssertionError(found)
del sys.modules["numpy"]
still_without("numpy that cannot be loaded")

reads = [
    lambda: kept["array"].tolist() == [[1.0, 2.0], [3.0, 4.0]],
    lambda: kept["pickled"][0].tolist() == [1, 2],
    lambda: columns["numbers"].read_array().tolist() == [1, 2, 3],
    lambda: columns["points"][0].tolist() == [1.0, 2.0],
    lambda: vectors.get_by_id(1)[0].tolist() == [1.0, 0.0, 0.0],
    lambda: vectors.search([1.0, 0.0, 0.0], k=1)[0][0] == 1,
] * 2
start, right = threading.Barrier(len(reads)), []

def first_use(read):
    start.wait()
    right.append(read())

threads = [threading.Thread(target=first_use, args=(read,)) for read in reads]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert right == [True] * len(reads), right

import numpy
assert typing.get_type_hints(Column.read_array)["return"] is numpy.ndarray
assert numpy.ndarray in typing.get_args(typing.get_type_hints(VectorKVault.insert)["vector"])
"""


def test_numpy_is_loaded_by_its_first_use(tmp_path):
    path = str(tmp_path / "kept.db")
    with KVault(path, table="arrays") as kv:
        kv["array"] = np.array([[1, 2], [3, 4]], dtype=np.float32)
        kv["pickled"] = (np.array([1, 2]), "beside")
    with ColumnVault(path) as columns:
        columns.create_column("numbers", "i32").extend([1, 2, 3])
        columns.create_column("points", "vec:f64:2").extend(np.array([[1.0, 2.0]]))
    with VectorKVault(path, table="vectors", dimensions=3) as vectors:
        vectors.insert(np.array([1, 0, 0], dtype=np.float32), b"one")

    result = subprocess.run(
        [sys.executable, "-c", FRESH, path], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


_LIMITS = {f"{kind}{bits}": bits for kind in "iu" for bits in (8, 16, 32, 64)}
_REALS = [0.0, -0.0, 1.5, -2.25, 1e-8, 65504.0, 1e-46, float("nan"), float("-inf"), True, 3]
_STRANGE = [
    [1.5, 2],
    ["7"],
    [None],
    [[1, 2]],
    [300],
    [-1],
    [2**63],
    [2**64],
    [10**400],
    [1e6],
    [1e300],
    [float("nan")],
    [np.int16(5), 2],
    [np.float32(0.1)],
    [True],
    [],
    (1, 0),
    range(3),
    b"\x01\x00",
    memoryview(b"\x01\x00"),
    np.arange(4, dtype=np.int16),
]


# One thread waits for a line that never comes, another one takes the first array.
WAITS = """
import os, sys, threading, time
import kohakuvault
threading.Thread(target=sys.stdin.readline, daemon=True).start()
time.sleep(0.5)
kv = kohakuvault.Vault(sys.argv[1]).kv("arrays")
print(kv["a"].sum(), flush=True)
os._exit(0)
"""


def test_an_array_is_read_while_somebody_waits_for_a_pipe(tmp_path):
    path = str(tmp_path / "waits.db")
    table = KVault(path, table="arrays")
    table["a"] = np.arange(100.0)
    table.close()
    process = subprocess.Popen(
        [sys.executable, "-c", WAITS, path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.wait(timeout=60) == 0
        assert process.stdout.read().strip() == "4950.0"
    finally:
        process.kill()
        process.communicate()


def _as_numpy_stores(dtype, values):
    """The bytes of ``values`` as numpy converts them, or the error it raises."""
    if not isinstance(values, (np.ndarray, list, tuple, memoryview)):
        values = list(values)
    try:
        array = np.asarray(values, dtype=dtype)
    except (TypeError, ValueError):
        return TypeError
    except OverflowError:
        return OverflowError
    return array.tobytes() if array.ndim == 1 else ValueError


@pytest.mark.parametrize("dtype", [*_LIMITS, "f16", "f32", "f64", "bool"])
def test_numbers_are_stored_and_read_as_numpy_does_it(dtype, tmp_path):
    layout = np.dtype("?" if dtype == "bool" else f"<{dtype[0]}{int(dtype[1:]) // 8}")
    chance = random.Random(dtype)
    if dtype in _LIMITS:
        bits, low = _LIMITS[dtype], 0 if dtype[0] == "u" else -(2 ** (_LIMITS[dtype] - 1))
        plain = [low, low + 2**bits - 1, True, False]
        plain += [chance.randrange(low, low + 2**bits) for _ in range(2000)]
    elif dtype == "bool":
        plain = [True, False, 2, 0, -1, 2**70]
    else:
        plain = _REALS + [chance.gauss(0, 1) * 10 ** chance.uniform(-9, 4) for _ in range(2000)]
        plain += [chance.randrange(2 ** chance.randrange(1, 15)) for _ in range(500)]
        if dtype != "f16":
            plain += [chance.randrange(2 ** chance.randrange(1, 100)) for _ in range(2000)]

    with ColumnVault(str(tmp_path / "numbers.db")) as vault, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for number, values in enumerate([plain, *_STRANGE]):
            column = vault.create_column(str(number), dtype)
            stored = _as_numpy_stores(layout, values)
            if isinstance(stored, type):
                with pytest.raises(stored):
                    column.extend(values)
                continue
            column.extend(values)
            assert column.read_buffer() == stored, values
            # repr tells -0.0 from 0.0, True from 1, and NaN equals itself.
            assert repr(column[:]) == repr(np.frombuffer(stored, dtype=layout).tolist())

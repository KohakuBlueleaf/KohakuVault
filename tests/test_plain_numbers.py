"""A number, or a small array, comes back from a KVault as what it was."""

import json
import math
import random
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

from kohakuvault import KVault, TextVault

WRITTEN_BY_1_4_0 = json.loads(
    (Path(__file__).parent / "fixtures" / "values_1_4_0.json").read_text(encoding="utf-8")
)["values"]


def _same(one, other):
    if isinstance(one, np.ndarray):
        same_kind = isinstance(other, np.ndarray) and one.dtype == other.dtype
        return same_kind and np.array_equal(np.atleast_1d(one), other)
    if type(one) is not type(other):
        return False
    if isinstance(one, float):
        return struct.pack("<d", one) == struct.pack("<d", other)
    return one == other


def _numbers():
    generator = random.Random(1)
    near_powers = [
        sign * 2**bits + by for bits in range(70) for sign in (1, -1) for by in (-1, 0, 1)
    ]
    wholes = [generator.randrange(-(2**63), 2**63) for _ in range(300)]
    zeros = [0.0, -0.0, 5e-324, 1e-310, -1e-310, math.inf, -math.inf, math.nan, -math.nan]
    reals = [struct.unpack("<d", generator.randbytes(8))[0] for _ in range(300)]
    reals += [generator.uniform(-1, 1) * 10.0 ** generator.randrange(-300, 300) for _ in range(300)]
    return [*near_powers, *wholes, 10**400, *zeros, *reals]


def _arrays():
    kinds = ("float32", "float64", "int8", "uint8", "int16", "uint16", "int32", "int64")
    shapes = ((0,), (1,), (2,), (3,), (0, 2), (1, 1))
    return [np.full(shape, 7, dtype=kind) for kind in kinds for shape in shapes]


@pytest.mark.parametrize("use_pickle", [True, False])
def test_every_number_and_small_array_comes_back(use_pickle):
    with KVault(":memory:") as kv, TextVault(":memory:") as texts:
        for table in (kv, texts):
            table.enable_auto_pack(use_pickle=use_pickle)
        for value in _numbers() + _arrays():
            kv["a"] = value
            assert _same(value, kv["a"]), (value, kv["a"])
        for value in (0.0, 1766700000123, 2**64):
            row = texts.insert("a number", value)
            assert _same(value, texts.get_by_id(row)[1])


def test_values_of_1_4_0_are_read_and_most_are_written_alike(tmp_path):
    path = tmp_path / "a.db"
    names = {"np": np}
    values = [eval(expression, dict(names)) for expression, _ in WRITTEN_BY_1_4_0]
    with KVault(path) as kv:
        kv.disable_auto_pack()
        for place, (_, stored) in enumerate(WRITTEN_BY_1_4_0):
            kv[str(place)] = bytes.fromhex(stored)
        kv.enable_auto_pack()
        for place, value in enumerate(values):
            assert _same(value, kv[str(place)]), WRITTEN_BY_1_4_0[place][0]
            kv[str(place)] = value
    with sqlite3.connect(path) as conn:
        rows = {int(key): value.hex() for key, value in conn.execute("SELECT key, value FROM kv")}
    changed = [
        expression
        for place, (expression, stored) in enumerate(WRITTEN_BY_1_4_0)
        if rows[place] != stored
    ]
    # These are the ones that 1.4.0 itself did not read back.
    assert changed == [
        "1099511627776",
        "-1099511627776",
        "1766700000123",
        "1766700000123456",
        "4503599627370495",
        "-4503599627370495",
        'np.array([], dtype="int64")',
        'np.array([1, 2], dtype="uint8")',
        'np.array([7], dtype="uint16")',
        'np.array(3, dtype="uint8")',
    ]

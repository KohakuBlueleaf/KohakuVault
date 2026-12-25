"""Values that are stored compressed, table by table."""

import io
import os
import sqlite3

import numpy as np
import pytest

from kohakuvault import KVault, Vault

VALUES = {
    "text": "the same words again " * 200,
    "bytes": b"abc" * 5000,
    "rows": [{"role": "user", "content": "hello there " * 20}] * 30,
    "array": np.zeros(4000, dtype=np.float32),
    "short": "short",
    "number": 7,
    "noise": os.urandom(5000),
}


def _stored(path, table):
    with sqlite3.connect(path) as plain:
        rows = dict(plain.execute(f"SELECT CAST(key AS TEXT), value FROM {table}"))
    plain.close()
    return rows


def _same(one, other):
    return np.array_equal(one, other) if isinstance(one, np.ndarray) else one == other


def test_compressed_values_are_the_same_values(tmp_path):
    path = tmp_path / "c.db"
    with Vault(path) as vault:
        plain, small = vault.kv("plain"), vault.kv("small", compress=True)
        assert (plain.compress, small.compress) == (False, True)
        for table in (plain, small):
            table.put_many(list(VALUES.items())[:4])
            for key in list(VALUES)[4:]:
                table[key] = VALUES[key]
        text = vault.text("notes", compress=True)
        near = vault.vectors("near", 2, compress=True)
        text_id, near_id = text.insert("a", VALUES["rows"]), near.insert([1, 0], VALUES["rows"])

    with Vault(path) as vault:
        # The table remembers it.
        small = vault.kv("small")
        assert small.compress and vault.text("notes").compress and vault.vectors("near", 2).compress
        assert not vault.kv("plain").compress
        for key, value in VALUES.items():
            assert _same(small[key], value), key
        assert all(_same(value, VALUES[key.decode()]) for key, value in small.items())
        assert vault.text("notes").get_by_id(text_id)[1] == VALUES["rows"]
        assert vault.vectors("near", 2).get_by_id(near_id)[1] == VALUES["rows"]
        out = io.BytesIO()
        assert small.get_to_file("bytes", out, chunk_size=1000) == 15000
        assert out.getvalue() == VALUES["bytes"]
        assert small.pop("rows") == VALUES["rows"]
        small["rows"] = VALUES["rows"]

    stored = {table: _stored(path, table) for table in ("plain", "small")}
    for key in ("text", "bytes", "rows", "array"):
        packed = stored["small"][key]
        assert len(packed) < len(stored["plain"][key]) / 5
        # The third byte is the version of the header: 1.3 says that it does not know 2.
        assert packed[:3] == b"\x89K\x02"
    for key in ("short", "number", "noise"):
        assert stored["small"][key] == stored["plain"][key]

    # Turned off again, old values are read and new ones are written plainly.
    with KVault(path, table="small", compress=False) as small:
        assert small["text"] == VALUES["text"]
        small["text"] = VALUES["text"]
    assert _stored(path, "small")["text"] == stored["plain"]["text"]
    with KVault(path, table="small") as small:
        assert not small.compress


def test_a_damaged_compressed_value_is_an_error(tmp_path):
    path = tmp_path / "d.db"
    with KVault(path, compress=True) as vault:
        vault["k"] = VALUES["text"]
    with sqlite3.connect(path) as plain:
        plain.execute("UPDATE kv SET value = substr(value, 1, 40)")
    plain.close()
    with KVault(path) as vault, pytest.raises(Exception, match="Damaged compressed value"):
        vault["k"]

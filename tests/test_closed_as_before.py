"""Tables are closed the way programs written for 1.1 to 1.3 do it, by private names."""

import os

import numpy as np
import pytest

from kohakuvault import ColumnVault, KVault, TextVault, Vault, VectorKVault
from tests.test_shared_opening import _forked, _forks


def _dispose(handle):
    """As KohakuTerrarium 2.2 lets go of a table."""
    if isinstance(handle, TextVault):
        try:
            del handle._vault
        except AttributeError:
            pass
        return True
    if isinstance(handle, KVault):
        daemon = getattr(handle, "_daemon_thread", None)
        handle.close()
        return not (daemon is not None and daemon.is_alive())
    handle.close()
    return True


def _is_disposed(handle):
    """As KohakuTerrarium 2.2 asks whether it did."""
    if isinstance(handle, TextVault):
        return not hasattr(handle, "_vault")
    if isinstance(handle, KVault):
        return bool(handle._closed) and handle._inner is None
    if isinstance(handle, VectorKVault):
        return handle._native is None
    return bool(getattr(handle, "_closed", False))


def _rows(path):
    table = KVault(path, table="rows")
    table.enable_cache(flush_interval=30)
    table["a"] = 1
    return table


def _texts(path):
    table = TextVault(path, table="texts")
    table.insert("words of a text", 1)
    assert table.search("words")[0][2] == 1
    return table


def _vectors(path):
    table = VectorKVault(path, table="vectors", dimensions=2)
    table.insert([1, 0], 1)
    assert table.search(np.array([1, 0]))[0][2] == 1
    return table


def _columns(path):
    vault = ColumnVault(path)
    vault.create_column("numbers", "i64").append(1)
    return vault


_KINDS = {"rows": _rows, "texts": _texts, "vectors": _vectors, "columns": _columns}


def _has_everything(path, kinds):
    with Vault(path) as vault:
        held = {
            "rows": lambda: vault.kv("rows")["a"],
            "texts": lambda: vault.text("texts").count(),
            "vectors": lambda: vault.vectors("vectors", 2).count(),
            "columns": lambda: vault.columns()["numbers"][0],
        }
        return all(held[kind]() == 1 for kind in kinds)


@pytest.mark.parametrize("kinds", [*([kind] for kind in _KINDS), list(_KINDS)], ids="+".join)
def test_a_file_is_free_once_its_tables_are_disposed_of(tmp_path, kinds):
    path, moved = str(tmp_path / "a.db"), str(tmp_path / "moved.db")
    tables = [_KINDS[kind](path) for kind in kinds]
    for table in tables:
        assert not _is_disposed(table)
    for table in tables:
        assert _dispose(table) and _is_disposed(table)
    # The objects are still there: it is not their end that lets go.
    assert os.listdir(tmp_path) == ["a.db"]
    os.rename(path, moved)
    for table in tables:
        assert _dispose(table) and _is_disposed(table)
        table.close()
    assert os.listdir(tmp_path) == ["moved.db"]
    assert _has_everything(moved, kinds)


def test_a_text_table_that_was_closed_can_still_be_disposed_of(tmp_path):
    path = str(tmp_path / "a.db")
    table = _texts(path)
    table.close()
    assert _dispose(table) and _is_disposed(table) and table.closed
    with pytest.raises(AttributeError):
        del table._vault
    with pytest.raises(Exception):
        table.search("words")
    os.rename(path, tmp_path / "moved.db")


@_forks
@pytest.mark.parametrize("used", [False, True], ids=["untouched", "used"])
def test_a_child_disposes_of_what_it_inherited(tmp_path, used):
    path = str(tmp_path / "a.db")
    tables = [make(path) for make in _KINDS.values()]
    rows, texts, vectors, columns = tables
    rows.flush_cache()

    def work():
        if used:
            assert (rows["a"], texts.count(), vectors.count()) == (1, 1, 1)
            assert columns["numbers"][0] == 1
        for table in tables:
            assert not _is_disposed(table)
            assert _dispose(table) and _is_disposed(table)

    assert _forked(work)()
    assert (rows["a"], texts.count(), vectors.count()) == (1, 1, 1)
    texts.insert("the parent goes on", 2)
    for table in tables:
        assert _dispose(table) and _is_disposed(table)
    assert os.listdir(tmp_path) == ["a.db"]

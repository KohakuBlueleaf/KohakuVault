"""What the objects of a parent do in a process that was forked from it."""

import contextlib
import os
import signal
import threading

import numpy as np
import pytest

from kohakuvault import ColumnVault, KohakuVaultError, KVault, PickleRefused, Vault
from kohakuvault.wrappers import Pickle
from tests.test_shared_opening import _forked, _forks, _open_files

pytestmark = _forks


def test_every_object_goes_on_in_a_child_and_nothing_of_the_parent_is_written_twice(tmp_path):
    path = tmp_path / "all.db"
    vault = Vault(path)
    rows, notes, places = vault.kv("rows"), vault.text("notes"), vault.vectors("places", 4)
    columns = vault.columns()
    numbers, names = columns.create_column("numbers", "i64"), columns.create_column("n", "str:utf8")
    alone = KVault(tmp_path / "alone.db")
    rows["parent"], alone["parent"] = 1, 1
    numbers.append(1)
    names.append("parent")
    notes.insert("words of the parent", 1)
    places.insert([1, 0, 0, 0], 1)
    vault.enable_cache()
    alone.enable_cache(flush_interval=0.5)
    columns.enable_cache()
    rows["waits"], alone["waits"] = 1, 1
    numbers.append(2)
    names.append("waits")

    def work():
        assert rows["parent"] == alone["parent"] == 1
        assert "waits" not in rows and "waits" not in alone
        assert (list(numbers), list(names)) == ([1], ["parent"])
        assert notes.search("parent")[0][2] == 1
        assert places.search(np.array([1, 0, 0, 0]))[0][2] == 1
        with vault.batch():
            rows["child"] = 2
            numbers.append(3)
            notes.insert("words of the child", 2)
        alone["child"] = 2
        assert vault.kv("rows") is rows and columns["numbers"] is numbers
        assert vault.flush() == alone.flush_cache() == 0

        def once_more():
            rows["grandchild"] = 3
            numbers.append(4)
            assert list(numbers) == [1, 3, 4]

        assert _forked(once_more)()
        vault.close()
        alone.close()

    assert _forked(work)()
    assert (rows["child"], rows["grandchild"], alone["child"]) == (2, 3, 2)
    vault.close()
    alone.close()
    with Vault(path) as again, KVault(tmp_path / "alone.db") as other:
        assert sorted(again.kv("rows")) == [b"child", b"grandchild", b"parent", b"waits"]
        assert sorted(other) == [b"child", b"parent", b"waits"]
        assert list(again.columns()["numbers"]) == [1, 3, 4, 2]
        assert list(again.columns()["n"]) == ["parent", "waits"]
        assert again.text("notes").count() == 2


def test_a_child_opens_the_same_file_with_the_same_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "elsewhere").mkdir()
    KVault("a.db", table="t")["pickled"] = Pickle({1, 2})
    careful, raw = KVault("a.db", table="t"), KVault("a.db", table="raw", compress=True)
    careful.enable_auto_pack(use_pickle=False)
    raw.disable_auto_pack()
    reader = KVault("a.db", table="t", read_only=True)

    def work():
        os.chdir(tmp_path / "elsewhere")
        with pytest.raises(PickleRefused):
            careful["pickled"]
        raw["bytes"] = b"b" * 9000
        assert raw["bytes"] == b"b" * 9000 and raw.compress
        with pytest.raises(KohakuVaultError):
            raw["number"] = 1
        with pytest.raises(KohakuVaultError, match="[Rr]ead-only"):
            reader["child"] = 1
        assert not list((tmp_path / "elsewhere").iterdir())

    assert _forked(work)()


def test_what_would_silently_be_something_else_raises_in_a_child(tmp_path):
    vault = Vault(tmp_path / "a.db")
    rows, numbers = vault.kv("rows"), vault.columns().create_column("numbers", "i64")
    rows.put_many([(f"{number:04}", number) for number in range(3000)])
    numbers.extend(range(3000))
    memory, columns_in_memory = KVault(":memory:"), ColumnVault(":memory:")
    held = columns_in_memory.create_column("numbers", "i64")
    memory["a"] = 1
    begun = [iter(rows), rows.items(), iter(numbers), numbers.iter_batches(10)]
    for iterator in begun:
        next(iterator)
    not_begun = rows.keys()

    def work():
        for iterator in begun:
            with pytest.raises(KohakuVaultError, match="begun before"):
                next(iterator)
        assert len(list(not_begun)) == len(list(rows)) == 3000
        for use in (lambda: memory["a"], lambda: "a" in memory, lambda: len(held)):
            with pytest.raises(KohakuVaultError, match="in memory"):
                use()
        memory.close()

    assert _forked(work)()
    assert [len(list(iterator)) for iterator in begun[:3]] == [2999] * 3
    assert memory["a"] == 1

    def leaves_the_batch():
        with pytest.raises(KohakuVaultError, match="begun by process"):
            batch.__exit__(None, None, None)

    with vault.batch() as batch:
        rows["parent"] = 1
        assert _forked(leaves_the_batch)()
    assert rows["parent"] == 1


def test_closing_what_was_never_used_opens_nothing(tmp_path):
    path = tmp_path / "a.db"
    vault, shut = Vault(path), KVault(tmp_path / "shut.db")
    rows = vault.kv("rows")
    vault.enable_cache()
    rows["waits"] = 1
    shut.close()
    given = _open_files(path)

    def work():
        with pytest.raises(ValueError):
            shut["a"] = 1
        vault.close()
        assert vault.closed and rows.closed
        assert _open_files(path) == given
        with pytest.raises(ValueError):
            rows["a"] = 1

    assert _forked(work)()
    vault.close()
    with KVault(path, table="rows") as again:
        assert dict(again) == {b"waits": 1}


def test_a_child_does_not_wait_for_locks_that_threads_of_the_parent_hold(tmp_path):
    columns = ColumnVault(tmp_path / "columns.db")
    numbers = columns.create_column("numbers", "i64")
    numbers.enable_cache(flush_threshold=80)
    rows = KVault(tmp_path / "rows.db")
    stop = threading.Event()

    def count():
        while not stop.is_set():
            numbers.append(1)
            len(numbers)

    def lock():
        while not stop.is_set():
            with rows.lock_cache():
                pass

    threads = [threading.Thread(target=use) for use in (count, count, lock)]
    for thread in threads:
        thread.start()

    def work():
        # Ends a child that hangs.
        signal.alarm(20)
        # Refused where a thread was in the middle of a write.
        with contextlib.suppress(KohakuVaultError):
            numbers.append(2)
            assert numbers[-1] in (1, 2)
        with contextlib.suppress(KohakuVaultError), rows.lock_cache():
            rows["child"] = 1

    try:
        assert all([_forked(work)() for _ in range(100)])
    finally:
        stop.set()
        for thread in threads:
            thread.join(20)
    columns.close()
    rows.close()

"""Rows that wait in memory and are committed with those written beside them."""

import threading

import pytest

from kohakuvault import KohakuVaultError, KVault, Vault


@pytest.fixture
def path(tmp_path):
    return tmp_path / "together.db"


@pytest.fixture
def vault(path):
    vault = Vault(path)
    vault.enable_cache()
    yield vault
    vault.close(discard=True)


def _written(path):
    """What another program finds in the file, by table."""
    with Vault(path, read_only=True) as reader:
        return {name: {k: v for k, v in reader.kv(name).items()} for name in ("a", "b")}


def _elsewhere(call):
    """Run `call` on a thread of its own and raise what it raised."""
    errors = []

    def run():
        try:
            call()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(20)
    assert not thread.is_alive()
    if errors:
        raise errors[0]


def test_no_flush_takes_a_part_of_a_group(vault, path):
    a, b = vault.kv("a"), vault.kv("b")
    b[b"old"] = b"1"
    vault.flush()

    def other():
        a[b"other"] = b"1"
        assert vault.flush() == 1

    with vault.together():
        a[b"k"] = b"1"
        assert vault.flush() == 0
        with vault.together():
            b[b"k"] = b"1"
        b.delete(b"old")
        _elsewhere(other)
        assert _written(path) == {"a": {b"other": b"1"}, "b": {b"old": b"1"}}
        assert a[b"k"] == b"1" and b"old" not in b
        assert sorted(vault.waiting()["b"]) == [b"k", b"old"]
    assert vault.flush() == 3
    assert _written(path) == {"a": {b"k": b"1", b"other": b"1"}, "b": {b"k": b"1"}}


def test_what_is_written_apart_waits_for_nobody(vault, path):
    a, b = vault.kv("a"), vault.kv("b")
    with vault.together():
        a[b"k"] = b"1"
        with vault.apart():
            b[b"mark"] = b"1"
            assert vault.flush() == 1
        a[b"l"] = b"1"
        assert vault.flush() == 0
        assert _written(path) == {"a": {}, "b": {b"mark": b"1"}}


def test_a_group_that_raised_ends_and_its_rows_go_on(vault, path):
    a = vault.kv("a")
    vault.kv("b")
    with pytest.raises(RuntimeError, match="stop"):
        with vault.together():
            a[b"k"] = b"1"
            raise RuntimeError("stop")
    assert vault.flush() == 1
    assert _written(path)["a"] == {b"k": b"1"}


def test_a_close_writes_a_group_that_is_open(path):
    vault = Vault(path)
    vault.enable_cache()
    vault.kv("b")
    with vault.together():
        vault.kv("a")[b"k"] = b"1"
        vault.close()
    assert _written(path)["a"] == {b"k": b"1"}


def test_a_group_larger_than_the_cache_is_refused_and_not_torn(path):
    with Vault(path) as vault:
        vault.enable_cache(cap_bytes=100, flush_threshold=100)
        a = vault.kv("a")
        vault.kv("b")
        with pytest.raises(KohakuVaultError):
            with vault.together():
                for number in range(10):
                    a[str(number)] = b"x" * 30
        # Nothing went to the file before the end of the group.
        assert _written(path)["a"] == {}
        vault.flush()
        found = list(_written(path)["a"])
        assert found and found == sorted(found) and found[0] == b"0"


def test_no_batch_begins_within_a_group(vault):
    a = vault.kv("a")
    with vault.together():
        a[b"k"] = b"1"
        with pytest.raises(KohakuVaultError, match="end that before a batch"):
            with vault.batch():
                pass
    with vault.batch():
        a[b"l"] = b"1"
    assert vault.waiting() == {}


def test_named_tables_are_written_alone(vault, path):
    vault.kv("a")[b"k"] = b"1"
    vault.kv("b")[b"k"] = b"1"
    assert vault.flush(["B"]) == 1
    assert _written(path) == {"a": {}, "b": {b"k": b"1"}}
    assert vault.waiting() == {"a": [b"k"]}


def test_a_flush_has_no_row_without_the_one_written_before_it(vault, path):
    """A reader of the file never sees the second table ahead of the first."""
    a, b = vault.kv("a"), vault.kv("b")
    stop = threading.Event()

    def flushing():
        while not stop.is_set():
            vault.flush()

    thread = threading.Thread(target=flushing)
    thread.start()
    try:
        with KVault(str(path), table="a", read_only=True) as first:
            with KVault(str(path), table="b", read_only=True) as second:
                for number in range(3000):
                    a[b"n"] = b"%d" % number
                    b[b"n"] = b"%d" % number
                    later = int(second.get(b"n", b"-1"))
                    assert int(first.get(b"n", b"-1")) >= later
    finally:
        stop.set()
        thread.join(20)

"""With use_pickle=False no pickled value is read, whatever way it comes out."""

import pickle

import numpy as np
import pytest

from kohakuvault import KohakuVaultError, KVault, Pickle, PickleRefused, TextVault, VectorKVault

RAN = []


def _run(value):
    RAN.append(value)
    return value


class Payload:
    """Runs code when its pickle is read."""

    def __reduce__(self):
        return (_run, ("ran",))


@pytest.fixture(autouse=True)
def _nothing_ran():
    RAN.clear()
    # The payload does run where pickles are read; otherwise these tests show nothing.
    assert pickle.loads(pickle.dumps(Payload())) == "ran" and RAN == ["ran"]
    RAN.clear()


def _file(tmp_path):
    path = str(tmp_path / "vault.db")
    with KVault(path) as kv:
        kv["a"] = {"plain": 1}
        kv["b"] = Payload()
        kv["c"] = [1, 2]
    return path


READS = {
    "index": lambda kv: kv["b"],
    "get": lambda kv: kv.get("b"),
    "get with default": lambda kv: kv.get("b", None),
    "get_many": lambda kv: kv.get_many(["a", "b"], default=None),
    "setdefault": lambda kv: kv.setdefault("b", 1),
    "pop": lambda kv: kv.pop("b"),
    "pop with default": lambda kv: kv.pop("b", None),
    "values": lambda kv: list(kv.values()),
    "items": lambda kv: list(kv.items()),
    "dict": lambda kv: dict(kv),
}


@pytest.mark.parametrize("cached", [False, True], ids=["stored", "cached"])
@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_kv_refuses_every_read_and_keeps_the_value(tmp_path, read, cached):
    with KVault(_file(tmp_path)) as kv:
        if cached:
            kv.enable_cache()
            kv["b"] = Payload()
        kv.enable_auto_pack(use_pickle=False)

        with pytest.raises(PickleRefused) as caught:
            read(kv)

        assert isinstance(caught.value, KohakuVaultError)
        assert caught.value.key == b"b"
        assert "b'b'" in str(caught.value) and "use_pickle=True" in str(caught.value)
        assert RAN == []
        assert "b" in kv

        kv.enable_auto_pack(use_pickle=True)
        assert kv["b"] == "ran"


def test_kv_lists_and_deletes_beside_a_pickle(tmp_path):
    with KVault(_file(tmp_path)) as kv:
        kv.enable_auto_pack(use_pickle=False)
        assert list(kv.keys()) == [b"a", b"b", b"c"] and len(kv) == 3
        assert kv["a"] == {"plain": 1}
        assert kv.pop("c") == [1, 2]
        assert kv.delete("b")
        assert dict(kv.items()) == {b"a": {"plain": 1}}
    assert RAN == []


def test_kv_read_only_handle_refuses(tmp_path):
    with KVault(_file(tmp_path), read_only=True) as kv:
        kv.enable_auto_pack(use_pickle=False)
        with pytest.raises(PickleRefused):
            kv["b"]
    assert RAN == []


def test_text_vault_refuses_and_still_deletes(tmp_path):
    tv = TextVault(str(tmp_path / "text.db"))
    plain = tv.insert("hello plain", {"x": 1})
    pickled = tv.insert("goodbye pickled", Payload())
    tv.enable_auto_pack(use_pickle=False)

    for read, key in (
        (lambda: tv.get("goodbye pickled"), "goodbye pickled"),
        (lambda: tv["goodbye pickled"], "goodbye pickled"),
        (lambda: tv.get_by_id(pickled), pickled),
        (lambda: tv.search("goodbye"), pickled),
        (lambda: tv.search_with_text("goodbye"), pickled),
        (lambda: tv.search_with_snippets("goodbye"), pickled),
    ):
        with pytest.raises(PickleRefused) as caught:
            read()
        assert caught.value.key == key

    assert tv.get_by_id(plain)[1] == {"x": 1}
    assert tv.keys() == [plain, pickled]
    del tv["goodbye pickled"]
    assert tv.keys() == [plain]
    with pytest.raises(KeyError):
        del tv["goodbye pickled"]
    assert RAN == []


def test_vector_vault_refuses_and_still_deletes(tmp_path):
    vault = VectorKVault(str(tmp_path / "vector.db"), dimensions=2)
    there = np.array([1.0, 0.0], dtype=np.float32)
    row = vault.insert(there, Payload())
    vault.enable_auto_pack(use_pickle=False)

    for read in (
        lambda: vault.get_by_id(row),
        lambda: vault.get(there),
        lambda: vault[there],
        lambda: vault.search(there, k=1),
    ):
        with pytest.raises(PickleRefused) as caught:
            read()
        assert caught.value.key == row

    vault.delete(row)
    assert len(vault) == 0
    assert RAN == []


def test_explicit_wrapper_is_refused_like_any_pickle():
    with KVault(":memory:") as kv:
        kv["wrapped"] = Pickle({"x": 1})
        assert kv["wrapped"] == {"x": 1}
        kv.enable_auto_pack(use_pickle=False)
        with pytest.raises(PickleRefused):
            kv["wrapped"]

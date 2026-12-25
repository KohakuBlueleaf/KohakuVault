"""Asking for commits that survive a power failure.

What such a commit leaves on the drive is shown in ``common/synchronous/tests.rs``.
"""

import numpy as np
import pytest

from kohakuvault import ColumnVault, InvalidArgument, KVault, TextVault, Vault, VectorKVault

KINDS = [Vault, KVault, ColumnVault, TextVault, VectorKVault]


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_takes_it_and_says_it(tmp_path, kind):
    path = tmp_path / "a.db"
    with kind(path) as one:
        assert one.synchronous == "normal"
    with kind(path, synchronous="full") as one:
        assert one.synchronous == "full"
    with pytest.raises((InvalidArgument, ValueError), match='"normal" or "full"'):
        kind(path, synchronous="sometimes")


def test_the_safest_wish_counts_for_all_tables_of_the_file(tmp_path):
    path = tmp_path / "a.db"
    with Vault(path) as vault, KVault(tmp_path / "b.db") as elsewhere:
        tables = [vault, vault.kv(), vault.text(), vault.vectors(dimensions=2), vault.columns()]
        with KVault(path, synchronous="full", table="other") as asking:
            assert {table.synchronous for table in [*tables, asking]} == {"full"}
            asking["a"] = 1
        with KVault(path, table="other") as later:
            assert later.synchronous == "full" and later["a"] == 1
        assert vault.synchronous == "full" and elsewhere.synchronous == "normal"

    # It is a wish of those who have the file open, and nothing of the file itself.
    with KVault(path) as again:
        assert again.synchronous == "normal"


def test_columns_of_a_vault_can_ask_as_well(tmp_path):
    with Vault(tmp_path / "a.db") as vault:
        with ColumnVault(vault, synchronous="full") as columns:
            columns.ensure("a", "i64").append(1)
        assert vault.synchronous == "full"


def test_asking_within_a_batch(tmp_path):
    path = tmp_path / "a.db"
    with Vault(path) as vault:
        numbers = vault.vectors(dimensions=2)
        with vault.batch(), KVault(path, synchronous="full") as kv:
            kv["a"] = 1
            numbers.insert(np.ones(2, dtype=np.float32), "one")
        assert vault.kv()["a"] == 1 and numbers.count() == 1

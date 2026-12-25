"""What open tables and columns believe about a file after a batch was taken back."""

import subprocess
import sys
import threading
from contextlib import suppress

import pytest

from kohakuvault import ColumnVault, DatabaseBusy, KVault, NotFound, Vault


class _Back(Exception):
    """Takes a batch back."""


def _on_another_thread(call):
    result = []
    thread = threading.Thread(target=lambda: result.append(call()))
    thread.start()
    thread.join(30)
    assert result, "the other thread failed"
    return result[0]


def _sql(path, *statements):
    """Run statements in a program of its own."""
    script = "import sqlite3, sys\nc = sqlite3.connect(sys.argv[1])\n"
    script += "for s in sys.argv[2:]: c.execute(s)\nc.commit()"
    subprocess.run([sys.executable, "-c", script, str(path), *statements], check=True, timeout=60)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_a_column_that_was_never_made_is_not_taken_for_a_later_one(tmp_path, cached, nested):
    path = tmp_path / "columns.db"
    with Vault(path) as vault, ColumnVault(path) as elsewhere:
        columns = vault.columns()
        if cached:
            columns.enable_cache()
            elsewhere.enable_cache()
        held = []
        with vault.batch():
            with suppress(_Back), vault.batch():
                held.append(columns.create_column("a", "i64"))
                held.append(elsewhere["a"])
                held[0].append(1)
                raise _Back
            if nested:
                b = columns.create_column("b", "i64")
        if not nested:
            b = columns.create_column("b", "i64")
        b.append(1)
        for gone in held:
            with pytest.raises(NotFound):
                gone.append(666)
            with pytest.raises(NotFound):
                len(gone)
        vault.flush()
        columns.flush_cache()
        assert b.read() == [1]
        # The name is free, and the new column of that name is another one.
        again = columns.create_column("a", "f64")
        again.append(0.5)
        assert columns["a"] is again and again.read() == [0.5] and elsewhere["a"].read() == [0.5]
        with pytest.raises(NotFound):
            held[0].append(666)
    with ColumnVault(path) as columns:
        assert columns["b"].read() == [1] and columns["a"].read() == [0.5]


def test_rows_for_a_column_whose_deletion_is_taken_back_are_written(tmp_path):
    path = tmp_path / "deleted.db"
    vault, columns = Vault(path), ColumnVault(path)
    columns.enable_cache()
    column = columns.create_column("s", "i64")
    column.append(1)
    with pytest.raises(_Back), vault.batch():
        columns.delete_column("s")
        raise _Back
    column.append(2)
    assert columns["s"] is column
    columns.close()
    vault.close()
    with ColumnVault(path) as columns:
        assert columns["s"].read() == [1, 2]


@pytest.mark.parametrize("times", [1, 2])
def test_rows_of_another_thread_for_a_column_whose_deletion_is_taken_back(tmp_path, times):
    path = tmp_path / "elsewhere.db"
    with Vault(path) as vault:
        columns = vault.columns()
        columns.enable_cache()
        columns.create_column("s", "i64").append(1)
        columns.flush_cache()

        def add():
            columns["s"].append(2)
            return columns["s"]

        with pytest.raises(_Back), vault.batch():
            columns.delete_column("s")
            for _ in range(times - 1):
                columns.create_column("s", "f64")
                columns.delete_column("s")
            found = _on_another_thread(add)
            raise _Back
        assert columns["s"] is found and found.read() == [1, 2]
    with ColumnVault(path) as columns:
        assert columns["s"].read() == [1, 2]


def test_a_table_that_cannot_be_made_again_at_once_is_made_later(tmp_path):
    path = tmp_path / "later.db"
    vault = Vault(path, busy_seconds=0.2)
    events, state = vault.kv("events"), vault.kv("state")
    _sql(
        path,
        "CREATE TRIGGER full BEFORE INSERT ON state "
        "BEGIN SELECT RAISE(ROLLBACK, 'database or disk is full'); END",
    )
    held = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sqlite3, sys\n"
            "c = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=20)\n"
            "sys.stdin.readline(); c.execute('BEGIN IMMEDIATE'); print('held', flush=True)\n"
            "sys.stdin.readline(); c.close()",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    with pytest.raises(Exception, match="full"), vault.batch():
        new, texts = vault.kv("new"), vault.text("texts")
        numbers = vault.columns()
        new["1"] = {"taken": "back"}
        with suppress(Exception):
            state["1"] = 1
        held.stdin.write("\n")
        held.stdin.flush()
        assert held.stdout.readline().strip() == "held"
    with pytest.raises(DatabaseBusy):
        events["refused"] = 1
    held.communicate("\n", timeout=20)

    # The first one to need them has them made, also one that only reads.
    assert list(new.keys()) == [] and len(texts) == 0
    new["2"] = {"later": True}
    texts.insert("later", 2)
    numbers.create_column("n", "i64").append(3)
    vault.close()
    with Vault(path) as vault:
        assert dict(vault.kv("new").items()) == {b"2": {"later": True}}
        assert vault.text("texts").words == "cjk" and vault.columns()["n"].read() == [3]


def test_a_table_the_file_refuses_does_not_hold_up_the_others(tmp_path):
    path = tmp_path / "refused.db"
    vault = Vault(path)
    good, bad = vault.kv("good"), vault.kv("bad")
    bad["old"] = 0
    vault.enable_cache()
    _sql(path, "ALTER TABLE bad RENAME TO away")
    good["1"], bad["1"] = 1, 1
    with pytest.raises(Exception, match="waits for bad .*no such table"):
        vault.flush()
    assert good.waiting_keys() == [] and bad.waiting_keys() == [b"1"]
    good["2"] = 2
    with vault.batch():
        good["3"] = 3
    assert good.waiting_keys() == [] and bad.waiting_keys() == [b"1"]
    assert bad["1"] == 1
    _sql(path, "ALTER TABLE away RENAME TO bad")
    assert vault.flush() == 1
    vault.close()
    with KVault(path, table="good") as good, KVault(path, table="bad") as bad:
        assert sorted(good.keys()) == [b"1", b"2", b"3"] and sorted(bad.keys()) == [b"1", b"old"]


def test_the_last_deletion_of_another_thread_counts(tmp_path):
    with Vault(tmp_path / "last.db") as vault:
        a = vault.kv("a")
        a["k"] = 0
        vault.enable_cache()

        def put_and_delete():
            a["k"] = "late"
            return a.delete("k")

        with vault.batch():
            _on_another_thread(lambda: a.delete("k"))
            a["k"] = "batch"
            assert _on_another_thread(put_and_delete) is True
        assert "k" not in a
        vault.flush()
        assert "k" not in a


def test_pages_in_a_batch_show_what_others_have_waiting(tmp_path):
    with Vault(tmp_path / "pages.db") as vault:
        a = vault.kv("a")
        for key in "abdefg":
            a[key] = key
        vault.enable_cache()
        with vault.batch():
            _on_another_thread(lambda: [a.put(key, "w") for key in "abch"])
            a.delete("a")
            a.delete("b")
            for size in (1, 2, 3, 100):
                assert b"".join(a.keys(batch_size=size)) == b"cdefgh", size


def test_one_batch_object_can_be_entered_again(tmp_path):
    with Vault(tmp_path / "again.db") as vault:
        a, batch = vault.kv("a"), vault.batch()
        with batch:
            a["outer"] = 1
            with suppress(_Back), batch:
                a["inner"] = 1
                raise _Back
            with batch:
                a["kept"] = 1
            a["after"] = 1
        with pytest.raises(_Back), batch:
            a["never"] = 1
            raise _Back
        assert sorted(a.keys()) == [b"after", b"kept", b"outer"]


def test_a_row_that_was_taken_is_no_error(tmp_path):
    vault = Vault(tmp_path / "taken.db", busy_seconds=0.2)
    column = vault.columns().create_column("c", "i64")
    column.enable_cache(cap_bytes=32, flush_threshold=8)

    def fill():
        taken = 0
        with suppress(DatabaseBusy):
            while True:
                column.append(taken)
                taken += 1
        return taken

    with vault.batch():
        taken = _on_another_thread(fill)
    assert taken == 4
    column.append(taken)
    assert column.read() == [0, 1, 2, 3, 4]

    # A flush the file refuses is told before the next row is taken, not after.
    _sql(
        tmp_path / "taken.db",
        "CREATE TRIGGER refuse BEFORE UPDATE OF length ON kvault_col_columns "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END",
    )
    column.append(5)
    with pytest.raises(Exception, match="refused"):
        column.append(6)
    _sql(tmp_path / "taken.db", "DROP TRIGGER refuse")
    column.append(6)
    assert column.read() == [0, 1, 2, 3, 4, 5, 6]
    vault.close()


def test_rows_of_a_column_vault_nobody_closed_are_written_at_the_end(tmp_path):
    path = tmp_path / "end.db"
    script = """
import sys
from kohakuvault import ColumnVault
columns = ColumnVault(sys.argv[1])
columns.enable_cache(flush_interval=60)
columns.create_column("n", "i64").extend([1, 2, 3])
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=60)
    with ColumnVault(path) as columns:
        assert columns["n"].read() == [1, 2, 3]


def test_two_threads_of_a_database_in_memory_do_not_wait_for_each_other(tmp_path):
    """One makes, deletes and fills columns, the other looks them up and counts rows."""
    columns = ColumnVault(":memory:")
    kept = columns.create_column("kept", "i64")
    kept.enable_cache()
    stop, problems, counts = threading.Event(), [], []

    def look():
        try:
            while not stop.is_set():
                counts.append(len(columns["kept"]))
        except Exception as error:
            problems.append(error)

    thread = threading.Thread(target=look)
    thread.start()
    try:
        for number in range(300):
            kept.append(number)
            if number % 7 == 0:
                kept.flush_cache()
            columns.create_column(f"{number}", "i64").append(number)
            assert columns.delete_column(f"{number}")
    finally:
        stop.set()
        thread.join(20)
    # Neither ever ran into ``DatabaseBusy``, and no row was counted twice or not at all.
    assert problems == [] and counts == sorted(counts)
    assert kept.read() == list(range(300))
    columns.close()

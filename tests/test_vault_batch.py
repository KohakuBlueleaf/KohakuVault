"""Several tables of one file written together, or not at all."""

import asyncio
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

from kohakuvault import BatchFailed, DatabaseBusy, KVault, Vault


def _vector(number):
    return np.full(4, number, dtype=np.float32)


@contextmanager
def _another_program(path, *statements):
    """Hold what `statements` leave open in a process of its own; gives the last answer.

    Two copies of SQLite in one process undo each other's locks on Unix.
    """
    script = """
import sqlite3, sys
connection = sqlite3.connect(sys.argv[1], isolation_level=None)
for statement in sys.argv[2:]:
    answer = connection.execute(statement).fetchone()
print(answer and answer[0], flush=True)
sys.stdin.readline()
connection.close()
"""
    program = subprocess.Popen(
        [sys.executable, "-c", script, str(path), *statements],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        yield program.stdout.readline().strip()
    finally:
        program.communicate("done\n", timeout=20)


def _in_thread(call):
    """What `call` returned or raised on a thread of its own, and how long it took."""
    result = []

    def run():
        begun = time.monotonic()
        try:
            value = call()
        except Exception as error:
            value = error
        result.extend((value, time.monotonic() - begun))

    thread = threading.Thread(target=run, name="other")
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    return tuple(result)


def test_every_kind_of_table_is_committed_and_taken_back_together(tmp_path):
    path = tmp_path / "all.db"
    with Vault(path, busy_seconds=0.2) as vault:
        events, notes = vault.kv("events"), vault.text("notes")
        near, cols = vault.vectors("near", 4), vault.columns()
        numbers = cols.create_column("numbers", "i64")
        numbers.enable_cache()
        numbers.append(0)
        elsewhere = KVault(path, table="elsewhere")

        def sizes():
            return (len(events), len(notes), len(near), len(numbers), len(elsewhere))

        def write(number):
            events[str(number)] = {"n": number}
            notes.insert(f"note {number}", number)
            near.insert(_vector(number), number)
            numbers.append(number)
            elsewhere[str(number)] = number

        with vault.batch():
            write(1)
            assert sizes() == (1, 1, 1, 2, 1)
            assert _in_thread(sizes)[0] == (0, 0, 0, 1, 0)

            # A part whose error is caught is taken back alone.
            with pytest.raises(RuntimeError, match="only this"):
                with vault.batch():
                    write(2)
                    assert vault.kv("made inside".replace(" ", "_")) is not None
                    raise RuntimeError("only this")
            assert sizes() == (1, 1, 1, 2, 1)
            write(3)
        assert _in_thread(sizes)[0] == (2, 2, 2, 3, 2)
        assert numbers.read() == [0, 1, 3]
        vault.kv("made_inside")["still"] = "there"

        with pytest.raises(ZeroDivisionError):
            with vault.batch():
                write(4)
                events.delete("1")
                del numbers[0]
                near.update(1, value="changed")
                1 / 0
        assert sizes() == (2, 2, 2, 3, 2)
        assert events["1"] == {"n": 1} and near.get_by_id(1)[1] == 1
        assert [score for score in near.search(_vector(4), k=9)].__len__() == 2
        elsewhere.close()

    with Vault(path, read_only=True) as vault:
        assert vault.kv("events")["3"] == {"n": 3}
        assert [value for _, _, value in vault.text("notes").search("note")] == [1, 3]


def test_who_waits_and_what_they_are_told(tmp_path):
    path = tmp_path / "wait.db"
    vault = Vault(path, busy_seconds=0.3)
    events = vault.kv("events")
    events["a"] = 1
    other_part = KVault(path, table="other")

    with vault.batch():
        events["a"] = 2
        assert _in_thread(lambda: events["a"])[0] == 1
        refused, took = _in_thread(lambda: events.put("b", 1))
        assert isinstance(refused, DatabaseBusy) and 0.25 < took < 3
        # Whoever is refused can find the batch that is in the way.
        assert "wait.db" in str(refused)
        assert "thread 'MainThread'" in refused.holder and refused.holder in str(refused)
        assert os.path.basename(__file__) in refused.holder

    # A short batch is only waited for.
    begun, end = threading.Event(), threading.Event()

    def hold():
        with vault.batch():
            events["held"] = 1
            begun.set()
            end.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    assert begun.wait(10)
    threading.Timer(0.1, end.set).start()
    other_part["b"] = 1
    holder.join(10)
    assert events["held"] == 1 and other_part["b"] == 1

    with _another_program(path, "BEGIN IMMEDIATE"):
        with pytest.raises(DatabaseBusy, match="another program") as busy:
            with vault.batch():
                raise AssertionError("the batch began")
        assert busy.value.holder is None
    with vault.batch():
        events["after"] = 1
    other_part.close()
    vault.close()


async def test_tasks_of_one_thread_do_not_write_into_each_others_batch(tmp_path):
    with Vault(tmp_path / "tasks.db") as vault:
        events = vault.kv("events")
        begun, end = asyncio.Event(), asyncio.Event()

        async def hold():
            with vault.batch():
                events["mine"] = 1
                begun.set()
                await end.wait()
                events["mine too"] = 1

        task = asyncio.create_task(hold(), name="the holder")
        await begun.wait()
        started = time.monotonic()
        with pytest.raises(DatabaseBusy, match="the holder"):
            events["not mine"] = 1
        # Waiting here would stop the task that is waited for.
        assert time.monotonic() - started < 1
        assert events.get("mine") is None
        end.set()
        await task
        assert sorted(events.keys()) == [b"mine", b"mine too"]


def test_a_batch_the_file_refuses_is_nothing_even_if_the_error_is_caught(tmp_path):
    path = tmp_path / "refused.db"
    vault = Vault(path)
    events, state = vault.kv("events"), vault.kv("state")
    vault.enable_cache()
    events["waiting"] = 1
    vault.flush()
    # Ends the transaction the way a full disk does.
    trigger = """CREATE TRIGGER full BEFORE INSERT ON state WHEN NEW.key = x'66756c6c'
        BEGIN SELECT RAISE(ROLLBACK, 'database or disk is full'); END"""
    with _another_program(path, trigger):
        pass

    with pytest.raises(BatchFailed):
        with vault.batch():
            events["1"] = 1
            with pytest.raises(Exception, match="full"):
                state["full"] = 1
            with pytest.raises(BatchFailed, match="refused.db"):
                events["2"] = 1
    assert list(events.keys()) == [b"waiting"] and list(state.keys()) == []

    # A flush that is refused leaves everything waiting, in every table.
    events["3"] = 3
    events.delete("waiting")
    state["full"] = 1
    with pytest.raises(Exception, match="full"):
        vault.flush()
    assert vault.waiting() == {"events": [b"3", b"waiting"], "state": [b"full"]}
    assert list(events.keys()) == [b"3"]
    state.delete("full")
    vault.close()
    with KVault(path, table="events") as events:
        assert dict(events.items()) == {b"3": 3}


def test_rows_wait_for_one_commit_and_are_told_after_it(tmp_path):
    path = tmp_path / "wait.db"
    vault = Vault(path)
    a, b = vault.kv("a"), vault.kv("b")
    a["old"] = "old"
    vault.enable_cache()
    told = []

    def listener(rows):
        with KVault(path, table="a", read_only=True) as committed:
            told.append((rows, len(committed)))

    unsubscribe = vault.on_commit(listener)
    for number in range(5):
        a[f"{number}"] = number
        b[f"{number}"] = number
    assert a.delete("old") is True and a.delete("never") is False
    assert "old" not in a and len(a) == 5 and [*a.keys()] == [b"0", b"1", b"2", b"3", b"4"]
    assert told == []
    assert vault.flush() == 11
    assert told == [({"a": [b"0", b"1", b"2", b"3", b"4", b"old"], "b": [*b.keys()]}, 5)]

    # What waits is in the file before a batch begins, and the batch lies over it.
    told.clear()
    a["0"] = "waiting"
    with vault.batch():
        a["0"] = "batch"
        a["5"] = 5
        # A listener that writes would otherwise write into the batch.
        assert a["0"] == "batch" and told == []
    assert told == [({"a": [b"0"]}, 6), ({"a": [b"0", b"5"]}, 6)]
    unsubscribe()
    with vault.batch() as batch:
        a["6"] = 6
        batch.commit()
        assert not vault.in_batch() and _in_thread(lambda: a["6"])[0] == 6
    vault.close()
    assert len(told) == 2


def test_without_a_log_a_reader_delays_the_end_and_nothing_is_half(tmp_path):
    path = tmp_path / "share.db"
    vault = Vault(path, enable_wal=False, busy_seconds=0.2)
    a, b = vault.kv("a"), vault.kv("b")
    with vault.batch():
        a["1"], b["1"] = 1, 1
    with _another_program(path, "BEGIN", "SELECT COUNT(*) FROM a") as seen:
        assert seen == "1"
        with pytest.raises(DatabaseBusy):
            with vault.batch():
                a["2"], b["2"] = 2, 2
    assert (len(a), len(b)) == (1, 1)
    with vault.batch():
        a["2"], b["2"] = 2, 2
    assert (len(a), len(b)) == (2, 2)
    vault.close()
    assert not (tmp_path / "share.db-wal").exists()


_WRITER = """
import sys
from kohakuvault import Vault

vault = Vault(sys.argv[1])
vault.enable_cache()
a, b, notes = vault.kv("a"), vault.kv("b"), vault.text("notes")
number = len(notes)
print("ready", flush=True)
while True:
    number += 1
    if number % 3:
        with vault.batch():
            a[str(number)] = b"x" * 3000
            b[str(number)] = number
            notes.insert(str(number), number)
    else:
        with vault.batch():
            notes.insert(str(number), number)
        a[str(number)], b[str(number)] = 1, 1
        vault.flush()
"""


def test_a_killed_program_leaves_tables_that_agree(tmp_path):
    path = tmp_path / "killed.db"
    seen = 0
    for turn in range(5):
        writer = subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(path)], stdout=subprocess.PIPE
        )
        assert writer.stdout.readline().strip() == b"ready"
        time.sleep(0.15 + 0.037 * turn)
        writer.kill()
        writer.wait()
        writer.stdout.close()
        with Vault(path) as vault:
            a, b = set(vault.kv("a").keys()), set(vault.kv("b").keys())
            notes = vault.text("notes")
            written = {str(notes.get_by_id(id)[1]).encode() for id in notes.keys(limit=10**6)}
            assert a == b
            # The rows of every third turn wait for a commit of their own.
            assert {key for key in written if int(key) % 3} == {key for key in a if int(key) % 3}
            assert len(a) > seen
            seen = len(a)
        with _another_program(path, "PRAGMA integrity_check") as said:
            assert said == "ok"

"""The tables of one file that a process has open share one opening of it."""

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from kohakuvault import ColumnVault, KohakuVaultError, KVault, TextVault, Vault, VectorKVault


def _open_files(path):
    """How many handles of this process lead to ``path`` or to a file beside it."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        system = ctypes.WinDLL("kernel32")
        system.GetFileType.argtypes = [wintypes.HANDLE]
        name_of = system.GetFinalPathNameByHandleW
        name_of.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        names, name = [], ctypes.create_unicode_buffer(1024)
        on_disk = 1
        for handle in range(4, 1 << 15, 4):
            if system.GetFileType(handle) == on_disk and name_of(handle, name, 1024, 0):
                names.append(name.value)
    elif os.path.isdir("/proc/self/fd"):
        names = []
        for handle in os.listdir("/proc/self/fd"):
            with contextlib.suppress(OSError):
                names.append(os.readlink(f"/proc/self/fd/{handle}"))
    elif sys.platform == "darwin":
        import fcntl

        names = []
        for handle in range(3, 4096):
            with contextlib.suppress(OSError):
                name = fcntl.fcntl(handle, fcntl.F_GETPATH, bytes(1024))
                names.append(name.split(b"\0")[0].decode())
    else:
        pytest.skip("this system does not tell")
    return sum(os.path.basename(name).startswith(path.name) for name in names)


def test_ten_tables_open_the_file_once_and_close_it_with_the_last(tmp_path):
    path = tmp_path / "shared.db"
    first = KVault(path)
    alone = _open_files(path)
    assert alone > 0
    tables = [KVault(path, table=f"t{number}") for number in range(8)]
    tables += [TextVault(str(path)), VectorKVault(str(path), dimensions=4), ColumnVault(path)]
    assert _open_files(path) <= alone + 2

    for number, table in enumerate(tables[:8]):
        table.enable_cache()
        table["k"] = number
    # Closing one writes its rows and leaves the file to the others.
    first.close()
    for number, table in enumerate(tables[:8]):
        table.close()
        with KVault(path, table=f"t{number}", read_only=True) as reading:
            assert reading["k"] == number
    tables[8].insert("still here", 1)
    for table in tables[8:]:
        table.close()
    assert _open_files(path) == 0
    os.remove(path)
    assert os.listdir(tmp_path) == []


def test_a_file_put_in_place_of_an_open_one_is_not_mixed_up_with_it(tmp_path):
    path, other = tmp_path / "a.db", tmp_path / "b.db"
    for file, value in ((path, "old"), (other, "new")):
        with KVault(file, enable_wal=False) as vault:
            vault["which"] = value
    old = KVault(path, enable_wal=False)
    try:
        os.replace(path, tmp_path / "moved.db")
        os.replace(other, path)
    except PermissionError:
        old.close()
        pytest.skip("this system keeps open files in place")
    new = KVault(path, enable_wal=False)
    assert (old["which"], new["which"]) == ("old", "new")
    new["which"] = "newer"
    # SQLite does not write to a file that was taken away from its name.
    with pytest.raises(KohakuVaultError):
        old["which"] = "older"
    assert (old["which"], new["which"]) == ("old", "newer")
    old.close()
    new.close()


def test_many_threads_write_their_own_tables_of_one_file(tmp_path):
    path, errors = tmp_path / "many.db", []

    def work(number):
        try:
            with KVault(path, table=f"t{number % 3}") as vault:
                for turn in range(60):
                    vault[f"{number}-{turn}"] = turn
                    assert vault[f"{number}-{turn}"] == turn
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(number,)) for number in range(9)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert errors == []
    with Vault(path) as vault:
        assert [len(vault.kv(f"t{number}")) for number in range(3)] == [180] * 3


def test_a_value_that_streams_in_is_waited_for_while_it_comes(tmp_path):
    path = tmp_path / "stream.db"
    streaming, other = KVault(path, table="big"), KVault(path, table="small")
    reading = threading.Event()

    class Slow:
        def read(self, size):
            reading.set()
            time.sleep(0.05)
            return b"x" * size

    thread = threading.Thread(
        target=lambda: streaming.put_file("k", Slow(), size=20_000, chunk_size=1000)
    )
    thread.start()
    assert reading.wait(10)
    other["k"] = 1
    thread.join(30)
    assert other["k"] == 1 and streaming["k"] == b"x" * 20_000
    streaming.close()
    other.close()


def test_what_waits_can_be_given_up(tmp_path):
    path = tmp_path / "gone.db"
    vault = Vault(path)
    vault.kv("a")["written"] = 1
    vault.enable_cache()
    vault.kv("a")["given up"] = 1
    vault.close(discard=True)
    with KVault(path, table="a") as table:
        assert list(table.keys()) == [b"written"]


def test_a_damaged_value_does_not_end_the_reading_of_the_others(tmp_path):
    path = tmp_path / "damaged.db"
    vault = KVault(path)
    for number in range(20):
        vault[f"{number:02}"] = {"n": number}
    vault.disable_auto_pack()
    good = vault["07"]
    for key in ("07", "08", "19"):
        vault[key] = good[:-1]
    vault.enable_auto_pack(use_pickle=False)

    with pytest.raises(KohakuVaultError):
        list(vault.items())
    for batch_size in (1, 3, 200):
        left_out = {}
        rows = dict(vault.items(batch_size=batch_size, on_unreadable=left_out.__setitem__))
        assert sorted(left_out) == [b"07", b"08", b"19"] and len(rows) == 17
        assert all(isinstance(error, KohakuVaultError) for error in left_out.values())
        assert len(list(vault.items(limit=9, batch_size=batch_size, on_unreadable=print))) == 9

    def refuse(key, error):
        raise LookupError(key)

    with pytest.raises(LookupError):
        list(vault.items(on_unreadable=refuse))
    vault.close()


_forks = pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")


def _forked(work):
    """Run ``work`` in a forked child; gives a function that waits for it to succeed."""
    child = os.fork()
    if child == 0:
        code = 1
        try:
            work()
            code = 0
        finally:
            os._exit(code)
    return lambda: os.waitpid(child, 0)[1] == 0


@_forks
def test_a_forked_child_opens_the_file_for_itself(tmp_path):
    path = tmp_path / "fork.db"
    vault = Vault(path)
    a = vault.kv("a")
    a["parent"] = 1
    vault.enable_cache()
    a["waits"] = 1

    def work():
        with KVault(path, table="a") as own:
            own["child"] = 1
            assert "waits" not in own and "waits" not in a
            assert a["child"] == 1

    assert _forked(work)()
    assert a["child"] == 1
    vault.close()
    with KVault(path, table="a") as own:
        assert sorted(own.keys()) == [b"child", b"parent", b"waits"]


@_forks
@pytest.mark.parametrize("wal", [True, False])
def test_a_child_loses_nothing_when_the_parent_closes_first(tmp_path, wal):
    path = tmp_path / "first.db"
    vault = Vault(path, enable_wal=wal)
    vault.kv("a")["parent"] = 1
    assert dict(vault.kv("a").items()) == {b"parent": 1}
    (heard, tell), (hears, told) = os.pipe(), os.pipe()

    def work():
        own = Vault(path, enable_wal=wal)
        own.kv("a")["before"] = 1
        os.write(told, b"1")
        os.read(heard, 1)
        own.kv("a")["after"] = 1
        os.write(told, b"1")
        os.read(heard, 1)

    ended = _forked(work)
    os.read(hears, 1)
    vault.close()
    os.write(tell, b"1")
    os.read(hears, 1)
    # Asked while the child still has the file open, by a program that knows of nothing.
    script = "import sys, kohakuvault as k; print(sorted(k.KVault(sys.argv[1], table='a')))"
    seen = subprocess.run(
        [sys.executable, "-c", script, str(path)], capture_output=True, text=True, timeout=60
    )
    os.write(tell, b"1")
    assert ended()
    assert seen.stdout.strip() == "[b'after', b'before', b'parent']", seen.stderr


@_forks
def test_a_child_may_not_open_a_file_that_was_in_use_at_the_fork(tmp_path):
    path, other = tmp_path / "used.db", tmp_path / "other.db"
    vault = Vault(path)
    a = vault.kv("a")

    def work():
        for use in (lambda: Vault(path), lambda: a["parent"], lambda: "parent" in a):
            with pytest.raises(KohakuVaultError, match="spawn"):
                use()
        with KVault(other) as own:
            own["child"] = 1

    with vault.batch():
        a["parent"] = 1
        ended = _forked(work)
        assert ended()
    begun, end = threading.Event(), threading.Event()

    def hold():
        with vault.batch():
            a["thread"] = 1
            begun.set()
            end.wait(20)

    holder = threading.Thread(target=hold)
    holder.start()
    assert begun.wait(10)
    ended = _forked(work)
    assert ended()
    end.set()
    holder.join(20)
    vault.close()
    with KVault(path, table="a") as own:
        assert sorted(own.keys()) == [b"parent", b"thread"]


@_forks
def test_a_child_lets_go_of_what_it_was_given_when_it_opens_the_file(tmp_path):
    path = tmp_path / "given.db"
    a = KVault(path)
    a["parent"] = 1
    assert a["parent"] == 1
    given = _open_files(path)
    assert given > 0

    def work():
        # A fork closes nothing, and an inherited handle that is gone neither.
        assert _open_files(path) == given
        a.close()
        KVault(tmp_path / "other.db").close()
        assert _open_files(path) == given
        with KVault(f"file:{path}") as own:
            own["child"] = 1
        assert _open_files(path) == 0

    assert _forked(work)()
    assert a["child"] == 1
    a.close()


@_forks
@pytest.mark.parametrize("opens", [False, True])
def test_no_child_hangs_while_threads_work(tmp_path, opens):
    """Locks of SQLite that a thread of the parent holds are never let go of in a child."""
    idle, busy = KVault(tmp_path / "idle.db"), KVault(tmp_path / "busy.db")
    idle["parent"] = 1
    stop = threading.Event()

    def use(name):
        number = 0
        while not stop.is_set():
            number += 1
            busy[f"{name}{number % 500}"] = b"v" * 300
            busy.get(f"{name}{number * 7 % 500}")

    threads = [threading.Thread(target=use, args=(name,)) for name in "abc"]
    for thread in threads:
        thread.start()

    def work(number):
        # Ends a child that hangs.
        signal.alarm(20)
        if opens:
            with contextlib.suppress(KohakuVaultError):
                with KVault(tmp_path / "idle.db") as own:
                    own[f"{number}"] = 1

    try:
        assert all([_forked(lambda: work(number))() for number in range(150)])
    finally:
        stop.set()
        for thread in threads:
            thread.join(20)
        idle.close()
        busy.close()

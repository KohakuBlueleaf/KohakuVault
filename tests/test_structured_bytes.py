"""MessagePack and CBOR hold every value they have a form for, in the bytes of 1.4.0."""

import array
import collections
import hashlib
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from kohakuvault import Cbor, ColumnVault, DataPacker, KVault, MsgPack, TextVault

KINDS = ("msgpack", "cbor")
WRITTEN_BY_1_4_0 = json.loads(
    (Path(__file__).parent / "fixtures" / "values_1_4_0.json").read_text(encoding="utf-8")
)
NAMES = {"array": array, "collections": collections, "np": np}


def _value(expression):
    return eval(expression, dict(NAMES))


def _encoding(kv, key):
    stored = io.BytesIO()
    kv.get_to_file(key, stored)
    return stored.getvalue()[3]


def _is_nested(value, depth):
    """Whether ``value`` is 1 in ``depth`` lists; ``==`` ends at 1000 before Python 3.12."""
    for _ in range(depth):
        if type(value) is not list or len(value) != 1:
            return False
        value = value[0]
    return value == 1


@pytest.mark.parametrize("column, kind", list(enumerate(KINDS, 1)))
def test_what_worked_before_has_the_same_bytes(column, kind):
    packer = DataPacker(kind)
    for row in WRITTEN_BY_1_4_0["structured"]:
        assert packer.pack(_value(row[0])).hex() == row[column], row[0]
    for row in WRITTEN_BY_1_4_0["structured_sha256"]:
        assert hashlib.sha256(packer.pack(_value(row[0]))).hexdigest() == row[column], row[0]

    near_powers = {
        sign * 2**bits + by for bits in range(65) for sign in (1, -1) for by in (-1, 0, 1)
    }
    wholes = sorted(number for number in near_powers if -(2**63) <= number < 2**64)
    packed = [packer.pack(number) for number in wholes]
    digest = hashlib.sha256(b"".join(packed)).hexdigest()
    assert digest == WRITTEN_BY_1_4_0["whole_numbers_sha256"][kind]
    assert [packer.unpack(data, 0) for data in packed] == wholes


# The bytes are those of the specifications of the two formats.
NEW_FORMS = [
    (b"", "c400", "40"),
    (b"\x00\xff", "c40200ff", "4200ff"),
    (bytearray(b"ab"), "c4026162", "426162"),
    ({"png": b"\x89P"}, "81a3706e67c4028950", "a163706e67428950"),
    ({1: "a", None: 2}, "8201a161c002", "a2016161f602"),
    ({b"k": 1, "k": 2}, "82c4016b01a16b02", "a2416b01616b02"),
    ({(1, 2): 3}, "8192010203", "a182010203"),
    (2**64, None, "c249010000000000000000"),
    (-(2**64) - 1, None, "c349010000000000000000"),
]


@pytest.mark.parametrize("value, msgpack, cbor", NEW_FORMS)
def test_bytes_and_keys_and_numbers_beyond_json(value, msgpack, cbor):
    for kind, data in zip(KINDS, (msgpack, cbor)):
        packer = DataPacker(kind)
        if data is None:
            with pytest.raises(ValueError, match="64 bits"):
                packer.pack(value)
            continue
        assert packer.pack(value).hex() == data
        assert packer.unpack(bytes.fromhex(data), 0) == value


BEYOND_JSON = {"a": [math.inf, -math.inf], "b": math.nan}


def test_nan_and_the_infinities_are_null_unless_a_program_keeps_them(tmp_path):
    """Published programs send what they read on as JSON, and that must go on working."""
    as_null = {"a": [None, None], "b": None}
    # As 1.4.0 wrote them.
    for kind, data in zip(KINDS, ("82a16192c0c0a162c0", "a2616182f6f66162f6")):
        assert DataPacker(kind).pack(BEYOND_JSON).hex() == data
    with ColumnVault(tmp_path / "a.db") as columns:
        for kind in KINDS:
            column = columns.ensure(kind, kind)
            column.append(BEYOND_JSON)
            assert column[0] == as_null
    with KVault(":memory:") as kv, TextVault(":memory:") as texts:
        for table in (kv, texts):
            for use_pickle in (True, False):
                table.enable_auto_pack(use_pickle=use_pickle)
                table["a"] = BEYOND_JSON
                assert table["a"] == as_null

        kept = (
            ("82a16192cb7ff0000000000000cbfff0000000000000a162cb7ff8000000000000", MsgPack),
            ("a2616182f97c00f9fc006162f97e00", Cbor),
        )
        for kind, (data, wrapper) in zip(KINDS, kept):
            packer = DataPacker(kind, keep_nan=True)
            assert packer.pack(BEYOND_JSON).hex() == data
            kv["a"] = wrapper(BEYOND_JSON)
            for read in (packer.unpack(bytes.fromhex(data), 0), kv["a"]):
                assert read["a"] == BEYOND_JSON["a"] and math.isnan(read["b"])


def test_whole_numbers_of_any_size_in_cbor():
    packer = DataPacker("cbor")
    generator = random.Random(1)
    numbers = [
        sign * 2**bits + by for bits in (64, 127, 128, 500) for sign in (1, -1) for by in (-1, 0, 1)
    ]
    numbers += [generator.randrange(-(2**200), 2**200) for _ in range(200)]
    for number in numbers:
        assert packer.unpack(packer.pack(number), 0) == number


@pytest.mark.parametrize(
    "kind, data",
    [
        ("msgpack", "c1"),
        ("msgpack", "93c0"),
        ("msgpack", "c4ff00"),
        ("msgpack", "d4012a"),
        ("msgpack", "8181a1610102"),
        ("cbor", "4401"),
        ("cbor", "ff"),
        ("cbor", "c074323031332d30332d32315432303a30343a30305a"),
        ("cbor", "a1a1616101 02".replace(" ", "")),
    ],
)
def test_what_is_damaged_or_has_no_type_in_python_is_an_error(kind, data):
    with pytest.raises(ValueError, match="decoding failed"):
        DataPacker(kind).unpack(bytes.fromhex(data), 0)


@pytest.mark.parametrize("kind, depth", [("msgpack", 1023), ("cbor", 256)])
def test_as_deep_as_it_can_be_read_again(kind, depth):
    packer = DataPacker(kind)
    value = 1
    for _ in range(depth):
        value = [value]
    assert _is_nested(packer.unpack(packer.pack(value), 0), depth)
    endless = {}
    endless["again"] = endless
    for too_deep in ([value], endless):
        with pytest.raises(ValueError, match="in each other"):
            packer.pack(too_deep)


def test_a_mapping_that_does_not_keep_its_word_does_no_harm():
    class Shrinking(collections.UserList):
        def __getitem__(self, place):
            if place:
                raise IndexError(place)
            return self.data[place]

    with pytest.raises(ValueError):
        DataPacker("msgpack").pack({"a": Shrinking([1, 2])})


def test_a_schema_sees_json_only():
    packer = DataPacker.with_json_schema({"type": "object"})
    assert packer.pack({"b": 1, "a": [1.5]}).hex() == "82a16191cb3ff8000000000000a16201"
    with pytest.raises(ValueError, match="Validation"):
        packer.pack([1])
    with pytest.raises(ValueError):
        packer.pack({"a": b"x"})


def test_columns_and_wrappers_take_bytes(tmp_path):
    row = {"name": "a.png", "data": b"\x89PNG", "size": (4, 4)}
    read = {**row, "size": [4, 4]}
    path = tmp_path / "a.db"
    with ColumnVault(path) as columns:
        for kind in (*KINDS, "msgpack:64", "cbor:64"):
            column = columns.ensure(kind.replace(":", "_"), kind)
            column.extend([row, row])
            assert list(column) == [read, read]
    with KVault(path) as kv:
        for encoding, wrapper in ((4, MsgPack), (5, Cbor)):
            kv["row"] = wrapper(row)
            assert _encoding(kv, "row") == encoding
            assert kv["row"] == read


# Pickle 1, MessagePack 4, CBOR 5
@pytest.mark.parametrize(
    "value, with_pickle, without",
    [
        ({"a": [1, None, "x"]}, 4, 4),
        ({"a": b"x"}, 1, 4),
        ([bytearray(b"x")], 1, 4),
        ({1: 2}, 1, 4),
        ([2**64], 1, 5),
    ],
)
def test_automatic_packing_prefers_what_every_release_reads(tmp_path, value, with_pickle, without):
    with KVault(tmp_path / "a.db") as kv:
        for use_pickle, encoding in ((True, with_pickle), (False, without)):
            kv.enable_auto_pack(use_pickle=use_pickle)
            kv["a"] = value
            assert _encoding(kv, "a") == encoding
            assert kv["a"] == value


def test_a_list_that_holds_itself_is_kept():
    with KVault(":memory:") as kv:
        endless = [1]
        endless.append(endless)
        kv["a"] = endless
        read = kv["a"]
        assert read[0] == 1 and read[1] is read

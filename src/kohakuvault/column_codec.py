"""Column-specific buffer codecs; KV/vector DataPacker encodings remain unchanged."""

import math
import struct
import sys
from collections.abc import Iterable
from functools import cached_property
from itertools import accumulate

from ._kvault import DataPacker
from .arrays import is_array, np

_NUMERIC = {
    "bool": ("?", "?"),
    "i8": ("i1", "b"),
    "i16": ("<i2", "h"),
    "i32": ("<i4", "i"),
    "i64": ("<i8", "q"),
    "u8": ("u1", "B"),
    "u16": ("<u2", "H"),
    "u32": ("<u4", "I"),
    "u64": ("<u8", "Q"),
    "f16": ("<f2", "e"),
    "f32": ("<f4", "f"),
    "f64": ("<f8", "d"),
}

_WHOLE = frozenset((int, bool))
_REAL = frozenset((float, int, bool))


class ColumnCodec:
    """Encode batches without scalar boxing on numeric/tensor paths."""

    def __init__(self, dtype: str):
        self.dtype = dtype
        self.element = None
        self.shape = ()
        self.scalar = None
        self.packer = None
        self.encoding = None
        self.raw_bytes = dtype == "bytes"

        if dtype in _NUMERIC:
            self.element, self.code = _NUMERIC[dtype]
            self.plain = _REAL if self.code in "efd" else _WHOLE
            self.scalar = struct.Struct("<" + self.code)
            self.elem_size = self.scalar.size
        elif dtype.startswith(("vec:", "vector:")) and len(dtype.split(":")) > 2:
            parts = dtype.split(":")
            if parts[1] not in _NUMERIC:
                raise ValueError(f"Unsupported vector element type: {parts[1]}")
            self.element, code = _NUMERIC[parts[1]]
            self.shape = tuple(int(part) for part in parts[2:])
            if any(size <= 0 for size in self.shape):
                raise ValueError("Vector dimensions must be positive")
            self.elem_size = math.prod(self.shape) * struct.calcsize("<" + code)
        elif dtype in ("str", "string") or (
            dtype.startswith("str:")
            and len(dtype.split(":")) == 2
            and not dtype.split(":")[1].isdigit()
        ):
            self.encoding = "utf8" if ":" not in dtype else dtype.split(":")[1]
            self.encoding = {"utf16le": "utf-16-le", "utf16be": "utf-16-be"}.get(
                self.encoding, self.encoding
            )
            "".encode(self.encoding)
            self.elem_size = 0
        elif self.raw_bytes:
            self.elem_size = 0
        else:
            # Keep generic serialized objects off the numeric fast path.
            self.packer = DataPacker(dtype)
            self.elem_size = self.packer.elem_size

        if self.elem_size > 512 << 20:
            raise ValueError("A fixed-width record cannot exceed 512 MiB")

    @property
    def numeric(self) -> bool:
        """Whether rows are numbers or tensors of one shape, which numpy can hold."""
        return self.element is not None

    @cached_property
    def numpy_dtype(self) -> "np.dtype | None":
        return np.dtype(self.element) if self.numeric else None

    def _pack_plain(self, values) -> bytes | None:
        """The row bytes of a list of Python's own numbers, or None if numpy has to judge."""
        if self.scalar is None or type(values) not in (list, tuple):
            return None
        if not self.plain.issuperset(map(type, values)):
            return None
        try:
            return struct.pack(f"<{len(values)}{self.code}", *values)
        except (struct.error, OverflowError):
            return None

    def _unpack_plain(self, data: bytes) -> list:
        # A view reads in the order of this computer, and not before Python 3.12 half floats.
        if data and sys.byteorder == "little" and self.code != "e":
            return memoryview(data).cast(self.code).tolist()
        return list(struct.unpack(f"<{len(data) // self.elem_size}{self.code}", data))

    def pack_one(self, value) -> bytes:
        if self.scalar is not None:
            return self.scalar.pack(value)
        if self.numeric:
            array = np.asarray(value, dtype=self.numpy_dtype)
            if array.shape != self.shape:
                raise ValueError(f"Expected vector shape {self.shape}, got {array.shape}")
            return array.tobytes(order="C")
        if self.raw_bytes:
            if not isinstance(value, (bytes, bytearray, memoryview)):
                raise TypeError("A bytes column requires bytes-like values")
            return bytes(value)
        if self.encoding is not None:
            if not isinstance(value, str):
                raise TypeError("A string column requires str values")
            if self.encoding == "ascii" and not value.isascii():
                raise ValueError("String contains non-ASCII characters")
            return value.encode(self.encoding)
        return self.packer.pack(value)

    def pack_batch(self, values: Iterable) -> tuple[bytes, bytes | None, int]:
        if self.numeric:
            if not isinstance(values, (list, tuple, memoryview)) and not is_array(values):
                values = list(values)
            plain = self._pack_plain(values)
            if plain is not None:
                return plain, None, len(values)
            try:
                array = np.asarray(values, dtype=self.numpy_dtype)
            except (TypeError, ValueError) as error:
                raise TypeError(f"Values cannot be encoded as {self.dtype}") from error
            if array.ndim == 1 and array.size == 0:
                array = array.reshape((0, *self.shape))
            if array.ndim != 1 + len(self.shape) or array.shape[1:] != self.shape:
                raise ValueError(f"Expected batch shape (N, {self.shape}), got {array.shape}")
            return array.tobytes(order="C"), None, len(array)

        items = list(values)
        if self.elem_size:
            return self.packer.pack_many(items), None, len(items)

        packed = [self.pack_one(value) for value in items]
        ends = accumulate(map(len, packed), initial=0)
        offsets = struct.pack(f"<{len(packed) + 1}Q", *ends)
        return b"".join(packed), offsets, len(items)

    def array(self, data: bytes, *, copy: bool = False) -> "np.ndarray":
        if not self.numeric:
            raise TypeError("Array reads require a numeric or fixed-shape vector column")
        result = np.frombuffer(data, dtype=self.numpy_dtype).reshape((-1, *self.shape))
        return result.copy() if copy else result

    def unpack_fixed(self, data: bytes) -> list:
        if self.scalar is not None:
            return self._unpack_plain(data)
        if self.numeric:
            return list(self.array(data))
        return self.packer.unpack_many(data, count=len(data) // self.elem_size)

    def unpack_variable(self, data: bytes, offsets: bytes) -> list:
        positions = struct.unpack(f"<{len(offsets) // 8}Q", offsets)
        items = [data[a:b] for a, b in zip(positions, positions[1:])]
        if self.raw_bytes:
            return items
        if self.encoding is not None:
            return [item.decode(self.encoding) for item in items]
        return [self.packer.unpack(item, 0) for item in items]

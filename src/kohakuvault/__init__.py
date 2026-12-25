"""
KohakuVault: SQLite-backed storage with vector search and auto-packing.

Features:
- Auto-packing: Store any Python object (numpy, dict, list, primitives)
- Vector search: Fast similarity search with sqlite-vec
- Vector storage: Efficient array/tensor storage in columns
- One opening per file, with batches over all its tables
- Streaming support for large files
- Write-back caching
- Thread-safe with retry logic
"""

from importlib.metadata import version as _distribution_version

from .column_proxy import Column, ColumnVault, VarSizeColumn
from .errors import (
    BatchFailed,
    DatabaseBusy,
    InvalidArgument,
    IoError,
    KohakuVaultError,
    NotFound,
    PickleRefused,
)
from .proxy import KVault
from .text_proxy import TextVault
from .vault import Vault
from .vector_proxy import VectorKVault
from .wrappers import Cbor, Json, MsgPack, Pickle

# The installed distribution's version, which maturin takes from Cargo.toml.
__version__ = _distribution_version("kohakuvault")

# Try to import DataPacker and CSBTree (will be available after maturin build)
try:
    from ._kvault import DataPacker

    _DATAPACKER_AVAILABLE = True
except ImportError:
    _DATAPACKER_AVAILABLE = False
    DataPacker = None

try:
    from ._kvault import CSBTree, SkipList

    _CSBTREE_AVAILABLE = True
except ImportError:
    _CSBTREE_AVAILABLE = False
    CSBTree = None
    SkipList = None

__all__ = [
    "Vault",
    "KVault",
    "VectorKVault",
    "TextVault",
    "Column",
    "ColumnVault",
    "VarSizeColumn",
    "DataPacker",
    "CSBTree",
    "SkipList",
    "MsgPack",
    "Json",
    "Cbor",
    "Pickle",
    "KohakuVaultError",
    "NotFound",
    "DatabaseBusy",
    "BatchFailed",
    "InvalidArgument",
    "IoError",
    "PickleRefused",
    "_CSBTREE_AVAILABLE",
    "_DATAPACKER_AVAILABLE",
]

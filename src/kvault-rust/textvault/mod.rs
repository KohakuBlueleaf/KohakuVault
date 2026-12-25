//! TextVault - Full-text search storage with BM25 ranking
//!
//! This module provides a KVault-like interface with full-text search capabilities.
//! Built on top of SQLite's FTS5 extension.
//!
//! Features:
//! - Full-text search with BM25 ranking
//! - Exact match key-value lookups
//! - Flexible multi-column schema
//! - Auto-packing for arbitrary Python values

#[cfg(feature = "python")]
mod core;
pub mod native;
#[cfg(feature = "python")]
mod ops;
#[cfg(feature = "python")]
mod search;
mod words;

pub use words::Words;

pub use native::{escape_fts5_query, TextRecord, TextSearchHit, TextVault};

#[cfg(feature = "python")]
use core::TextVault as PyTextVaultCore;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

#[cfg(feature = "python")]
use crate::common::opening::Wish;
#[cfg(feature = "python")]
use crate::vault::{_Vault, opening_for, synchronous_of};

/// TextVault - Full-text search with arbitrary values
///
/// Schema:
/// - FTS5 virtual table: stores indexed text and value references
/// - separate blob table: stores actual values
///
/// Example:
/// ```python
/// tv = TextVault("data.db", columns=["title", "body"])
/// doc_id = tv.insert({"title": "Hello", "body": "World"}, document_bytes)
/// results = tv.search("hello", k=10)
/// ```
#[cfg(feature = "python")]
#[pyclass(name = "_TextVault")]
pub struct _TextVault {
    inner: PyTextVaultCore,
}

#[cfg(feature = "python")]
#[pymethods]
impl _TextVault {
    /// Create or open a TextVault
    ///
    /// Args:
    ///     path: Database file path
    ///     table: Table name (default: "text_vault")
    ///     columns: List of indexed text columns (default: ["content"])
    ///     words: "cjk" or "plain" (default: what the table says; "cjk" for a new one)
    ///     compress: Whether new values are compressed (default: what the table says)
    ///     vault: The opening to be a table of, in place of the one `path` leads to
    ///     synchronous: "full" for commits that survive a power failure (default: "normal")
    #[new]
    #[pyo3(signature = (path, table="text_vault", columns=None, read_only=false, words=None, compress=None, vault=None, synchronous="normal"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: &str,
        table: &str,
        columns: Option<Vec<String>>,
        read_only: bool,
        words: Option<&str>,
        compress: Option<bool>,
        vault: Option<PyRef<'_, _Vault>>,
        synchronous: &str,
    ) -> PyResult<Self> {
        let words = words
            .map(|name| {
                Words::from_name(name).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("words must be \"cjk\" or \"plain\"")
                })
            })
            .transpose()?;
        let given = vault.map(|vault| vault.share()).transpose()?;
        let mut wish = Wish::plain(read_only);
        wish.synchronous = synchronous_of(synchronous)?;
        let inner = py.allow_threads(|| {
            let (opening, patience) = opening_for(path, given, wish)?;
            PyTextVaultCore::new(opening, patience, table, columns, words, compress)
        })?;
        Ok(Self { inner })
    }

    /// Let go of the file, which closes with its last table
    fn close(&self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    /// How the text of this table is broken into words: "cjk" or "plain"
    fn words(&self) -> &'static str {
        self.inner.words.name()
    }

    /// How safe commits to the file are: "normal" or "full"
    fn synchronous(&self) -> PyResult<&'static str> {
        Ok(self.inner.opening()?.synchronous().name())
    }

    /// Whether new values are compressed
    fn compresses(&self) -> bool {
        self.inner.values.compresses()
    }

    /// Encode values as `other` does
    fn take_settings(&self, other: PyRef<'_, Self>) {
        self.inner.values.take_over(&other.inner.values);
    }

    /// Insert a document with text content and value
    ///
    /// Args:
    ///     texts: Text content - string for single column, dict for multiple columns
    ///     value: Value to store (bytes-like, or any object when auto-pack enabled)
    ///     metadata: Optional dict of metadata (not yet supported)
    ///
    /// Returns:
    ///     int: ID of inserted document
    #[pyo3(signature = (texts, value, metadata=None))]
    fn insert(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        metadata: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<i64> {
        self.inner.insert(py, texts, value, metadata)
    }

    /// Insert many documents in one transaction
    ///
    /// Args:
    ///     items: Iterable of (texts, value) pairs, each as accepted by insert()
    ///
    /// Returns:
    ///     list[int]: IDs of the inserted documents, in input order
    #[pyo3(signature = (items))]
    fn insert_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        self.inner.insert_many(py, items)
    }

    /// Search documents using FTS5 with BM25 ranking
    ///
    /// Args:
    ///     query: FTS5 query string (supports standard FTS5 query syntax)
    ///     k: Maximum number of results to return (default: 10)
    ///     column: Optional column to search in (for multi-column vaults)
    ///     escape: If true, escape special FTS5 characters for literal matching (default: true)
    ///             Set to false to use raw FTS5 query syntax (AND, OR, NOT, *, etc.)
    ///
    /// Returns:
    ///     List of (id, bm25_score, value) tuples, sorted by relevance
    ///     Higher scores indicate more relevant results
    #[pyo3(signature = (query, k=10, column=None, escape=true))]
    fn search(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        column: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, PyObject)>> {
        self.inner.search(py, query, k, column, escape)
    }

    /// Get the ID of the best match of a literal query, without reading its value
    ///
    /// Returns:
    ///     int | None: Row ID, None without a match
    #[pyo3(signature = (query))]
    fn best_match(&self, py: Python<'_>, query: &str) -> PyResult<Option<i64>> {
        Ok(py.allow_threads(|| self.inner.best_match(query))?)
    }

    /// Search and return documents with their text content
    ///
    /// Returns:
    ///     List of (id, bm25_score, texts, value) tuples
    #[pyo3(signature = (query, k=10, column=None, escape=true))]
    fn search_with_text(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        column: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, PyObject, PyObject)>> {
        self.inner.search_with_text(py, query, k, column, escape)
    }

    /// Search with highlighted snippets
    ///
    /// Args:
    ///     query: FTS5 query string
    ///     k: Maximum number of results
    ///     snippet_column: Column to generate snippet from (default: first column)
    ///     snippet_tokens: Number of tokens around match (default: 10)
    ///     highlight_start: Highlight start marker (default: "**")
    ///     highlight_end: Highlight end marker (default: "**")
    ///     escape: If true, escape special FTS5 characters (default: true)
    ///
    /// Returns:
    ///     List of (id, bm25_score, snippet, value) tuples
    #[pyo3(signature = (query, k=10, snippet_column=None, snippet_tokens=None, highlight_start=None, highlight_end=None, escape=true))]
    #[allow(clippy::too_many_arguments)]
    fn search_with_snippets(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        snippet_column: Option<&str>,
        snippet_tokens: Option<i32>,
        highlight_start: Option<&str>,
        highlight_end: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, String, PyObject)>> {
        self.inner.search_with_snippets(
            py,
            query,
            k,
            snippet_column,
            snippet_tokens,
            highlight_start,
            highlight_end,
            escape,
        )
    }

    /// Get value by exact key match (single-column TextVault only)
    ///
    /// Args:
    ///     key: Exact text to match
    ///
    /// Returns:
    ///     Value associated with the key (auto-decoded)
    ///
    /// Raises:
    ///     KeyError: If key not found
    ///     ValueError: If vault has multiple columns
    #[pyo3(signature = (key))]
    fn get(&self, py: Python<'_>, key: &str) -> PyResult<PyObject> {
        self.inner.get(py, key)
    }

    /// Get document text and value by ID
    ///
    /// Args:
    ///     id: Row ID
    ///
    /// Returns:
    ///     (texts, value) tuple where texts is string (single column) or dict (multiple columns)
    ///     Value is auto-decoded
    ///
    /// Raises:
    ///     RuntimeError: If ID doesn't exist
    #[pyo3(signature = (id))]
    fn get_by_id(&self, py: Python<'_>, id: i64) -> PyResult<(PyObject, PyObject)> {
        self.inner.get_by_id(py, id)
    }

    /// Delete document by ID
    ///
    /// Args:
    ///     id: Row ID to delete
    #[pyo3(signature = (id))]
    fn delete(&self, py: Python<'_>, id: i64) -> PyResult<()> {
        py.allow_threads(|| self.inner.delete(id))
    }

    /// Update document text or value by ID
    ///
    /// Args:
    ///     id: Row ID
    ///     texts: New text content (optional)
    ///     value: New value (optional)
    #[pyo3(signature = (id, texts=None, value=None))]
    fn update(
        &self,
        py: Python<'_>,
        id: i64,
        texts: Option<&Bound<'_, PyAny>>,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.inner.update(py, id, texts, value)
    }

    /// Check if ID exists
    ///
    /// Args:
    ///     id: Row ID
    ///
    /// Returns:
    ///     bool: True if exists
    #[pyo3(signature = (id))]
    fn exists(&self, py: Python<'_>, id: i64) -> PyResult<bool> {
        Ok(py.allow_threads(|| self.inner.exists(id))?)
    }

    /// Get total count of documents
    ///
    /// Returns:
    ///     int: Number of documents
    fn count(&self, py: Python<'_>) -> PyResult<i64> {
        Ok(py.allow_threads(|| self.inner.count())?)
    }

    /// Count documents matching a query
    ///
    /// Args:
    ///     query: FTS5 query string
    ///
    /// Returns:
    ///     int: Number of matching documents
    #[pyo3(signature = (query))]
    fn count_matches(&self, py: Python<'_>, query: &str) -> PyResult<i64> {
        Ok(py.allow_threads(|| self.inner.count_matches(query))?)
    }

    /// Get TextVault info
    ///
    /// Returns:
    ///     dict: Table info (table, columns, count)
    fn info(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self.inner.info(py)
    }

    /// Get column names
    ///
    /// Returns:
    ///     list: Column names
    fn columns(&self) -> Vec<String> {
        self.inner.get_columns().to_vec()
    }

    /// Clear all documents
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.clear())
    }

    /// Get document IDs with optional pagination
    ///
    /// Args:
    ///     limit: Maximum number of IDs to return (default: no limit)
    ///     offset: Number of IDs to skip (default: 0)
    ///
    /// Returns:
    ///     list: Rowids in the vault
    #[pyo3(signature = (limit=None, offset=None))]
    fn keys(&self, py: Python<'_>, limit: Option<i64>, offset: Option<i64>) -> PyResult<Vec<i64>> {
        Ok(py.allow_threads(|| self.inner.keys(limit, offset))?)
    }

    // ----------------------------
    // Auto-packing Management (EXACTLY SAME AS KVault/VectorKVault)
    // ----------------------------

    /// Enable auto-packing (allows arbitrary Python objects as values)
    ///
    /// When enabled, TextVault automatically serializes Python objects:
    /// - numpy arrays → DataPacker vec:*
    /// - dicts/lists → MessagePack
    /// - int/float → DataPacker i64/f64
    /// - bytes → Raw (no header)
    /// - Custom objects → Pickle (if use_pickle=True)
    ///
    /// Args:
    ///     use_pickle: Allow pickle for custom objects as last resort (default: True)
    #[pyo3(signature = (use_pickle=true))]
    fn enable_auto_pack(&self, use_pickle: bool) -> PyResult<()> {
        self.inner.values.enable_auto_pack(use_pickle);
        Ok(())
    }

    /// Disable auto-packing (return to bytes-only mode)
    fn disable_auto_pack(&self) {
        self.inner.values.disable_auto_pack()
    }

    /// Check if auto-packing is enabled
    ///
    /// Returns:
    ///     bool: True if auto-packing is enabled
    fn auto_pack_enabled(&self) -> bool {
        self.inner.values.packer().is_some()
    }

    /// Enable header format for new writes
    fn enable_headers(&self) {
        self.inner.values.set_headers(true)
    }

    /// Disable header format (return to raw bytes mode)
    fn disable_headers(&self) {
        self.inner.values.set_headers(false)
    }

    /// Check if headers are enabled
    ///
    /// Returns:
    ///     bool: True if headers are enabled
    fn headers_enabled(&self) -> bool {
        self.inner.values.has_headers()
    }
}

/// Register TextVault types with Python module
#[cfg(feature = "python")]
pub fn register_textvault_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<_TextVault>()?;
    Ok(())
}

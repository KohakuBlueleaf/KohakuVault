// Allow PyO3-specific false positive warnings
#![allow(clippy::useless_conversion)]

//! KVault implementation - Key-value storage with caching
//!
//! This module provides a key-value store backed by SQLite with:
//! - Write-back caching for improved write performance
//! - One opening per file, shared with every other table of it
//! - Streaming support for large values via BLOB API
//! - Flexible key types (bytes or strings)
//! - Optional header system for encoding type detection
//! - Auto-packing for arbitrary Python objects

#[cfg(feature = "python")]
pub(crate) mod autopacker;
#[cfg(feature = "python")]
mod batch;
pub(crate) mod cache;
pub(crate) mod compress;
pub mod header;
#[cfg(feature = "python")]
mod mapping;
pub mod native;
#[cfg(feature = "python")]
mod ops;
#[cfg(feature = "python")]
mod scan;
#[cfg(feature = "python")]
mod stream;
#[cfg(feature = "python")]
pub(crate) mod values;

pub use header::{EncodingType, Header, HeaderFlags, HEADER_SIZE};
pub use native::{KVault, KVaultOptions};

#[cfg(feature = "python")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "python")]
use std::sync::{Arc, RwLock};
#[cfg(feature = "python")]
use std::time::Duration;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;
#[cfg(feature = "python")]
use rusqlite::{params, Connection};

#[cfg(feature = "python")]
use self::cache::{upsert_sql, Entry, KvCache, Waiting};
#[cfg(feature = "python")]
use self::values::Values;
#[cfg(feature = "python")]
use crate::common::meta::{self, MetaTable};
#[cfg(feature = "python")]
use crate::common::opening::{Mode, Opening, Sizes, Steps, Wish};
#[cfg(feature = "python")]
use crate::common::{checkpoint_wal, CacheError, VaultError};
#[cfg(feature = "python")]
use crate::vault::{_Vault, opening_for};

/// Main KVault struct exposed to Python.
/// Provides a dict-like interface for key-value storage.
#[cfg(feature = "python")]
#[pyclass]
pub struct _KVault {
    pub(crate) slot: parking_lot::Mutex<Option<Arc<Opening>>>,
    /// Rows are admitted to the cache under its read half, never while waiting for the
    /// writer connection.
    pub(crate) mutation_gate: RwLock<()>,
    pub(crate) closed: AtomicBool,
    pub(crate) read_only: bool,
    pub(crate) table: String,
    pub(crate) waiting: Arc<Waiting>,
    pub(crate) chunk_size: usize,
    pub(crate) values: Values,
    pub(crate) patience: Duration,
}

// Python-exposed methods (single #[pymethods] block required by PyO3)
#[cfg(feature = "python")]
#[pymethods]
impl _KVault {
    /// Create a new KVault instance.
    ///
    /// # Arguments
    /// * `path` - SQLite file path
    /// * `table` - Table name (default "kv")
    /// * `chunk_size` - Streaming chunk size in bytes (default 1 MiB)
    /// * `enable_wal` - Enable WAL mode for concurrent access (default true)
    /// * `page_size` - SQLite page size (default 32KB)
    /// * `mmap_size` - Memory-mapped I/O size (default 256MB)
    /// * `cache_kb` - SQLite cache size in KB (default 100MB)
    /// * `compress` - Whether new values are compressed (default: what the table says)
    /// * `vault` - The opening to be a table of, in place of the one `path` leads to
    #[new]
    #[pyo3(signature = (path, table="kv", chunk_size=1<<20, enable_wal=true, page_size=32768, mmap_size=268_435_456, cache_kb=100_000, read_only=false, reader_cache_kb=8192, reader_idle_limit=8, compress=None, vault=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        _py: Python<'_>,
        path: &str,
        table: &str,
        chunk_size: usize,
        enable_wal: bool,
        page_size: u32,
        mmap_size: u64,
        cache_kb: i64,
        read_only: bool,
        reader_cache_kb: i64,
        reader_idle_limit: usize,
        compress: Option<bool>,
        vault: Option<PyRef<'_, _Vault>>,
    ) -> PyResult<Self> {
        if reader_cache_kb <= 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "reader_cache_kb must be positive",
            ));
        }
        let given = vault.map(|vault| vault.share()).transpose()?;
        let wish = Wish {
            mode: match (read_only, enable_wal) {
                (true, _) => Mode::Read,
                (false, true) => Mode::Write,
                (false, false) => Mode::WriteNoWal,
            },
            page_size,
            make_folders: true,
            sizes: Sizes {
                cache_kb,
                mmap_size,
                reader_cache_kb,
                reader_mmap_size: mmap_size,
                reader_idle_limit,
            },
        };
        _py.allow_threads(|| {
            let (opening, patience) = opening_for(path, given, wish)?;
            let compressed = Self::prepare_table(&opening, patience, table, compress)?;
            let waiting = Arc::new(Waiting::new(table));
            opening.add_kv(&waiting);
            Ok(Self {
                read_only: opening.is_read_only(),
                slot: parking_lot::Mutex::new(Some(opening)),
                mutation_gate: RwLock::new(()),
                closed: AtomicBool::new(false),
                table: table.to_string(),
                waiting,
                chunk_size,
                values: Values::new(compressed),
                patience,
            })
        })
    }

    /// Enable header format for new writes
    ///
    /// When enabled, all new values will be written with a 10-byte header
    /// that indicates the encoding type. This allows for:
    /// - Auto-packing of Python objects (future)
    /// - Mixed encoding types in same vault
    /// - Compression/encryption flags (future)
    ///
    /// Note: Existing values without headers are still readable (backward compatible)
    fn enable_headers(&self, py: Python<'_>) -> PyResult<()> {
        self.check_stream_reentry()?;
        self.values.set_headers(true);
        Ok(py.allow_threads(|| self.register_feature(meta::KV_FEATURE_HEADERS))?)
    }

    /// Disable header format (return to raw bytes mode)
    fn disable_headers(&self) {
        self.values.set_headers(false);
    }

    /// Check if headers are enabled
    fn headers_enabled(&self) -> bool {
        self.values.has_headers()
    }

    /// Whether new values are compressed
    fn compresses(&self) -> bool {
        self.values.compresses()
    }

    /// Enable auto-packing (allows arbitrary Python objects)
    ///
    /// When enabled, KVault automatically serializes Python objects:
    /// - numpy arrays → DataPacker vec:*
    /// - dicts/lists → MessagePack
    /// - int/float → DataPacker i64/f64
    /// - bytes → Raw (no header)
    /// - Custom objects → Pickle (if use_pickle=True)
    #[pyo3(signature = (use_pickle=true))]
    fn enable_auto_pack(&self, py: Python<'_>, use_pickle: bool) -> PyResult<()> {
        self.check_stream_reentry()?;
        self.values.enable_auto_pack(use_pickle);
        Ok(py.allow_threads(|| self.register_feature(meta::KV_FEATURE_AUTO_PACK))?)
    }

    /// Disable auto-packing (return to bytes-only mode)
    fn disable_auto_pack(&self) {
        self.values.disable_auto_pack();
    }

    /// Check if auto-packing is enabled
    fn auto_pack_enabled(&self) -> bool {
        self.values.packer().is_some()
    }

    /// Enable write-back cache (bytes-bounded). Flush when threshold reached.
    /// Daemon thread for auto-flush is handled in Python layer.
    ///
    /// # Arguments
    /// * `cap_bytes` - Maximum cache size in bytes (default 64MB)
    /// * `flush_threshold` - Auto-flush trigger point (default 16MB)
    /// * `_flush_interval` - Ignored (handled by Python daemon thread)
    /// * `deletions` - Whether deletions wait as well
    /// * `together` - Flush in one commit with the other tables that have this set
    #[pyo3(signature = (cap_bytes=64<<20, flush_threshold=16<<20, _flush_interval=None, deletions=false, together=false))]
    fn enable_cache(
        &self,
        py: Python<'_>,
        cap_bytes: usize,
        flush_threshold: usize,
        _flush_interval: Option<f64>,
        deletions: bool,
        together: bool,
    ) -> PyResult<()> {
        self.ensure_writable()?;
        if cap_bytes == 0 || flush_threshold == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("cache sizes must be positive"));
        }
        Ok(py.allow_threads(|| {
            self.with_nothing_waiting("cannot reset a locked nonempty cache", |cache| {
                let mut new = KvCache::new(cap_bytes, flush_threshold.min(cap_bytes));
                new.deletions = deletions;
                *cache = Some(new);
                self.waiting.together.store(together, Ordering::Relaxed);
            })
        })?)
    }

    /// Stop mutation admission only after a successful final flush.
    ///
    /// With `discard` the waiting rows are let go and nothing is written any more.
    #[pyo3(signature = (discard=false))]
    fn finish_close(&self, py: Python<'_>, discard: bool) -> PyResult<()> {
        self.check_stream_reentry()?;
        Ok(py.allow_threads(|| -> Result<(), VaultError> {
            if self.closed.load(Ordering::Acquire) {
                return Ok(());
            }
            if self
                .slot
                .lock()
                .as_ref()
                .is_some_and(|opening| !opening.is_ours())
            {
                // A copy made by a fork: what waits here belongs to the other process.
                self.closed.store(true, Ordering::Release);
                self.slot.lock().take();
                return Ok(());
            }
            let close = |cache: &mut Option<KvCache>| {
                *cache = None;
                self.closed.store(true, Ordering::Release);
            };
            if discard {
                let _mutation = self.mutation_gate.write().unwrap();
                close(&mut self.waiting.cache.lock().unwrap());
            } else {
                if self.waiting.is_locked() {
                    return Err(VaultError::Cache("cannot close while cache is locked".into()));
                }
                self.with_nothing_waiting("cannot flush a locked nonempty cache", close)?;
            }
            let opening = self.slot.lock().take();
            if let Some(opening) = opening.filter(|_| discard) {
                opening.skip_checkpoint();
            }
            Ok(())
        })?)
    }

    /// Disable cache (auto-flushes first).
    fn disable_cache(&self, py: Python<'_>) -> PyResult<()> {
        self.check_stream_reentry()?;
        Ok(py.allow_threads(|| -> Result<(), VaultError> {
            self.ensure_open()?;
            if !self.waiting.is_enabled() {
                return Ok(());
            }
            let locked = "cannot disable cache while flushing is locked";
            if self.waiting.is_locked() {
                return Err(VaultError::Cache(locked.into()));
            }
            self.with_nothing_waiting(locked, |cache| *cache = None)
        })?)
    }

    /// Flush write-back cache (if enabled) in a single transaction.
    /// Respects the cache lock - won't flush if locked.
    ///
    /// # Returns
    /// Number of entries flushed
    fn flush_cache(&self, _py: Python<'_>) -> PyResult<usize> {
        _py.allow_threads(|| self.flush_cache_native())
            .map_err(Into::into)
    }

    /// Keys whose row or deletion waits for its commit.
    fn waiting_keys(&self, py: Python<'_>) -> Vec<Py<PyBytes>> {
        let keys = py.allow_threads(|| {
            let cache = self.waiting.cache.lock().unwrap();
            cache.as_ref().map(KvCache::keys).unwrap_or_default()
        });
        keys.iter()
            .map(|key| PyBytes::new(py, key).unbind())
            .collect()
    }

    /// Vacuum & optimize (blocks writer).
    fn optimize(&self, _py: Python<'_>) -> PyResult<()> {
        self.ensure_writable()?;
        Ok(_py.allow_threads(|| {
            self.opening()?.outside_batches(self.patience, |conn| {
                Ok(conn.execute_batch("PRAGMA optimize; VACUUM;")?)
            })
        })?)
    }

    /// Get number of keys in the store.
    fn len(&self, py: Python<'_>) -> PyResult<i64> {
        Ok(py.allow_threads(|| -> Result<i64, VaultError> {
            self.ensure_open()?;
            let opening = self.opening()?;
            let waiting = self.waiting_page(&opening, None, None, None).map;
            opening.read(self.patience, true, |conn| {
                let sql = format!("SELECT COUNT(*) FROM {}", self.table);
                let mut count: i64 = conn.query_row(&sql, [], |row| row.get(0))?;
                let sql = format!("SELECT EXISTS(SELECT 1 FROM {} WHERE key = ?1)", self.table);
                let mut statement = conn.prepare_cached(&sql)?;
                for (key, entry) in waiting {
                    let exists: bool = statement.query_row([key], |row| row.get(0))?;
                    count += i64::from(entry.is_some()) - i64::from(exists);
                }
                Ok(count)
            })
        })?)
    }

    /// Native diagnostic snapshot: pending entries, in-flight entries, total payload bytes.
    fn cache_stats(&self, py: Python<'_>) -> (usize, usize, usize) {
        py.allow_threads(|| {
            let cache = self.waiting.cache.lock().unwrap();
            cache.as_ref().map_or((0, 0, 0), KvCache::stats)
        })
    }

    /// Set cache lock status (for Python lock_cache() context manager).
    fn set_cache_locked(&self, py: Python<'_>, locked: bool) -> PyResult<()> {
        self.check_stream_reentry()?;
        py.allow_threads(|| {
            // Serialize with batch publication; an already active batch may finish.
            let _guard = self.waiting.cache.lock().unwrap();
            self.waiting.locked.store(locked, Ordering::Relaxed);
        });
        Ok(())
    }

    /// Manually checkpoint WAL file to main database.
    /// This helps prevent WAL from growing too large.
    ///
    /// # Returns
    /// Success indicator (0 on success)
    fn checkpoint_wal(&self, py: Python<'_>) -> PyResult<i64> {
        self.check_stream_reentry()?;
        Ok(py.allow_threads(|| {
            self.opening()?
                .outside_batches(self.patience, checkpoint_wal)
        })?)
    }

    // ===== Core Operations =====

    fn put(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.put_impl(py, key, value)
    }

    fn put_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        self.put_many_impl(py, items)
    }

    #[pyo3(signature = (keys, default=None))]
    fn get_many(
        &self,
        py: Python<'_>,
        keys: &Bound<'_, PyAny>,
        default: Option<PyObject>,
    ) -> PyResult<Vec<PyObject>> {
        self.get_many_impl(py, keys, default)
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.clear_impl(py)
    }

    fn pop(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.pop_impl(py, key)
    }

    #[pyo3(signature = (key, default=None))]
    fn setdefault(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: Option<PyObject>,
    ) -> PyResult<PyObject> {
        self.setdefault_impl(py, key, default.unwrap_or_else(|| py.None()))
    }

    fn reader_pool_stats(&self, py: Python<'_>) -> PyResult<(usize, i64)> {
        self.ensure_open()?;
        let opening = self.opening()?;
        Ok(py.allow_threads(|| opening.reader_stats()))
    }

    fn get(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.get_impl(py, key)
    }

    fn delete(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.delete_impl(py, key)
    }

    fn exists(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.exists_impl(py, key)
    }

    #[pyo3(signature = (prefix=None, limit=None, after=None))]
    fn scan_keys(
        &self,
        py: Python<'_>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Py<PyBytes>>> {
        self.scan_keys_page(py, prefix, limit, after)
    }

    #[pyo3(signature = (prefix=None, limit=None, after=None))]
    fn scan_items(
        &self,
        py: Python<'_>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(Py<PyBytes>, PyObject)>> {
        self.scan_items_page(py, prefix, limit, after)
    }

    /// Like `scan_items`, but a value that cannot be read is given to `on_unreadable`
    /// with its key and left out. Also returns the key to go on after, if any.
    #[pyo3(signature = (on_unreadable, prefix=None, limit=None, after=None))]
    fn scan_readable(
        &self,
        py: Python<'_>,
        on_unreadable: &Bound<'_, PyAny>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<scan::ReadablePage> {
        self.scan_readable_page(py, on_unreadable, prefix, limit, after)
    }

    // ===== Streaming Operations =====

    #[pyo3(signature = (key, reader, size, chunk_size=None))]
    fn put_stream(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        reader: &Bound<'_, PyAny>,
        size: usize,
        chunk_size: Option<usize>,
    ) -> PyResult<()> {
        self.ensure_writable()?;
        self.put_stream_impl(py, key, reader, size, chunk_size)
    }

    #[pyo3(signature = (key, writer, chunk_size=None))]
    fn get_to_file(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        writer: &Bound<'_, PyAny>,
        chunk_size: Option<usize>,
    ) -> PyResult<usize> {
        self.get_to_file_impl(py, key, writer, chunk_size)
    }
}

// Helper methods (not exposed to Python)
#[cfg(feature = "python")]
impl _KVault {
    /// Create the table if it is missing, and tell whether it compresses its values.
    fn prepare_table(
        opening: &Opening,
        patience: Duration,
        table: &str,
        compress: Option<bool>,
    ) -> Result<bool, VaultError> {
        let (exists, marked) = opening.peek(patience, |conn| {
            let exists = MetaTable::has_tables(conn, &[table, meta::META_TABLE])?;
            Ok((exists, MetaTable::mark(conn, meta::COMPRESS_MARK, table)?.is_some()))
        })?;
        if opening.is_read_only() {
            opening.read(patience, false, |conn| {
                conn.prepare(&format!("SELECT key, value FROM {table} LIMIT 0"))?;
                Ok::<_, VaultError>(())
            })?;
            return Ok(marked);
        }
        let compress = compress.unwrap_or(marked);
        if !exists || compress != marked {
            opening.write(patience, Steps::Several, |writing| -> Result<(), VaultError> {
                writing.make(meta::META_SQL.to_string())?;
                writing.make(format!(
                    "CREATE TABLE IF NOT EXISTS {table} (
                        key   BLOB PRIMARY KEY NOT NULL,
                        value BLOB NOT NULL
                    );"
                ))?;
                if compress != marked {
                    let value = compress.then_some("zlib");
                    writing.make(MetaTable::mark_sql(meta::COMPRESS_MARK, table, value))?;
                }
                Ok(())
            })?;
        }
        Ok(compress)
    }

    fn register_feature(&self, feature: &str) -> Result<(), VaultError> {
        if self.read_only {
            return Ok(());
        }
        let opening = self.opening()?;
        let known = opening.peek(self.patience, |conn| {
            Ok(MetaTable::has_feature(conn, meta::KV_FEATURES_KEY, feature)?)
        })?;
        if known {
            return Ok(());
        }
        opening.write(self.patience, Steps::Several, |conn| {
            Ok(MetaTable::register_feature(conn, meta::KV_FEATURES_KEY, feature)?)
        })
    }

    pub(crate) fn opening(&self) -> Result<Arc<Opening>, VaultError> {
        let opening = self.slot.lock().clone();
        let opening = opening.ok_or_else(|| VaultError::Py("KVault is closed".into()))?;
        opening.check_process()?;
        Ok(opening)
    }

    pub(crate) fn ensure_open(&self) -> Result<(), VaultError> {
        self.check_stream_reentry()?;
        if self.closed.load(Ordering::Acquire) {
            return Err(VaultError::Py("KVault is closed".into()));
        }
        Ok(())
    }

    pub(crate) fn ensure_writable(&self) -> PyResult<()> {
        self.ensure_open()?;
        if self.read_only {
            return Err(pyo3::exceptions::PyPermissionError::new_err("KVault is read-only"));
        }
        Ok(())
    }

    /// Read with one statement.
    pub(crate) fn with_point_reader<T>(
        &self,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.ensure_open()?;
        self.opening()?.read(self.patience, false, operation)
    }

    /// Read with several statements that see one state.
    pub(crate) fn with_reader<T>(
        &self,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.ensure_open()?;
        self.opening()?.read(self.patience, true, operation)
    }

    /// What waits for `key`, as this thread is to see it: its own batch comes later.
    pub(crate) fn waiting_entry(&self, opening: &Opening, key: &[u8]) -> Option<Entry> {
        let entry = {
            let cache = self.waiting.cache.lock().unwrap();
            cache.as_ref().and_then(|cache| cache.look(key))?
        };
        if opening.in_batch() && opening.is_overwritten(&self.waiting, key, &entry) {
            return None;
        }
        Some(entry)
    }

    /// Like [`Self::waiting_entry`] for the keys of a page.
    pub(crate) fn waiting_page(
        &self,
        opening: &Opening,
        prefix: Option<&[u8]>,
        after: Option<&[u8]>,
        limit: Option<usize>,
    ) -> cache::Page {
        let mut page = {
            let cache = self.waiting.cache.lock().unwrap();
            match cache.as_ref() {
                Some(cache) => cache.page(prefix, after, limit),
                None => cache::Page { map: Default::default(), complete_to: None },
            }
        };
        if !page.map.is_empty() && opening.in_batch() {
            page.map
                .retain(|key, entry| !opening.is_overwritten(&self.waiting, key, entry));
        }
        page
    }

    /// Let a value or a deletion wait in memory. `false` when it has to be written now.
    pub(crate) fn let_wait(
        &self,
        opening: &Opening,
        key: &[u8],
        entry: Entry,
    ) -> Result<bool, VaultError> {
        if opening.in_batch() {
            return Ok(false);
        }
        // Asked before any lock is taken, because it can run Python.
        let group = opening.group_now();
        // Retry cache admission if another writer fills it during a flush.
        loop {
            let mutation = self.mutation_gate.read().unwrap();
            self.ensure_open()?;
            let mut guard = self.waiting.cache.lock().unwrap();
            let Some(cache) = guard.as_mut() else {
                return Ok(false);
            };
            if entry.is_none() && !cache.deletions {
                return Ok(false);
            }
            let admitted = cache.admit(key, entry.clone(), group);
            let flush = cache.should_flush();
            drop(guard);
            drop(mutation);
            match admitted {
                Ok(()) if flush => {
                    self.flush_at_threshold(opening)?;
                    return Ok(true);
                }
                Ok(()) => return Ok(true),
                Err(CacheError::ValueTooLarge) => return Ok(false),
                Err(CacheError::NeedFlush) => {
                    if self.waiting.is_locked() {
                        return Err(VaultError::Cache(
                            "cache is full while flushing is locked".into(),
                        ));
                    }
                    let written = self.flush_cache_native()?;
                    let grouped = || {
                        let cache = self.waiting.cache.lock().unwrap();
                        cache.as_ref().is_some_and(KvCache::has_grouped)
                    };
                    if written == 0 && grouped() {
                        return Err(VaultError::Cache(
                            "cache is full of rows that are being put together".into(),
                        ));
                    }
                }
            }
        }
    }

    /// Flush because enough waits. During a batch of somebody else there is still room.
    pub(crate) fn flush_at_threshold(&self, opening: &Opening) -> Result<(), VaultError> {
        if !opening.has_batch_elsewhere() {
            self.flush_cache_native()?;
        }
        Ok(())
    }

    /// Write directly to database (bypass cache).
    pub(crate) fn write_direct(&self, opening: &Opening, k: &[u8], v: &[u8]) -> PyResult<()> {
        self.ensure_writable()?;
        // A batch puts the waiting row back when it is taken back.
        if !opening.in_batch() && self.waiting.is_locked() && self.waiting.is_enabled() {
            return Err(
                VaultError::Cache("direct write prohibited while cache is locked".into()).into()
            );
        }
        opening.write(self.patience, Steps::One, |writing| -> Result<(), VaultError> {
            writing
                .prepare_cached(&upsert_sql(&self.table))?
                .execute(params![k, v])?;
            writing.wrote(&self.waiting, k);
            Ok(())
        })?;
        Ok(())
    }

    pub(crate) fn flush_cache_native(&self) -> Result<usize, VaultError> {
        self.ensure_open()?;
        if self.waiting.is_locked() {
            return Ok(0);
        }
        let opening = self.opening()?;
        if !self.waiting.together.load(Ordering::Relaxed) {
            return opening.flush(self.patience, std::slice::from_ref(&self.waiting), false);
        }
        let mut kvs = opening.kvs();
        kvs.retain(|kv| kv.together.load(Ordering::Relaxed));
        opening.flush(self.patience, &kvs, false)
    }

    /// Flush what waits here and call `then` while nothing is admitted.
    ///
    /// `locked` is the error when rows wait and flushing is locked.
    fn with_nothing_waiting<T>(
        &self,
        locked: &str,
        then: impl FnOnce(&mut Option<KvCache>) -> T,
    ) -> Result<T, VaultError> {
        loop {
            {
                let _mutation = self.mutation_gate.write().unwrap();
                self.ensure_open()?;
                let mut cache = self.waiting.cache.lock().unwrap();
                if cache.as_ref().is_none_or(KvCache::is_empty) {
                    return Ok(then(&mut cache));
                }
                if self.waiting.is_locked() {
                    return Err(VaultError::Cache(locked.into()));
                }
            }
            // Not under the gate: a batch that has the connection may have to pass it.
            self.opening()?
                .flush(self.patience, std::slice::from_ref(&self.waiting), true)?;
        }
    }
}

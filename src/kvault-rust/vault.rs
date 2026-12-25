//! One file whose tables are used, and written, together.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::common::opening::{Mode, OpenBatch, OpenGroup, Opening, Sizes, Wish, Written, PATIENCE};
use crate::common::{checkpoint_wal, VaultError};
use crate::kv::cache::KvCache;

/// An opening, and how long its user waits for others.
pub(crate) type Share = (Arc<Opening>, Duration);

/// The opening that was given, as it is, else the one that `path` leads to.
pub(crate) fn opening_for(
    path: &str,
    given: Option<Share>,
    wish: Wish,
) -> Result<Share, VaultError> {
    match given {
        Some(share) => Ok(share),
        None => Ok((Opening::join(path, wish)?, PATIENCE)),
    }
}

/// Begin a batch and hand it to Python. With `flush` the rows that wait are written first.
pub(crate) fn begin_batch(
    py: Python<'_>,
    (opening, patience): Share,
    who: String,
    flush: bool,
) -> PyResult<_Batch> {
    let open = py.allow_threads(|| opening.begin_batch(patience, who, flush))?;
    Ok(_Batch { open: Mutex::new(Some(open)) })
}

/// `{table: [key, ...]}` in the order of the writes, each key once.
fn by_table(py: Python<'_>, written: &Written) -> PyResult<Py<PyDict>> {
    let tables = PyDict::new(py);
    for (table, key) in written {
        let keys = match tables.get_item(&**table)? {
            Some(keys) => keys.downcast_into::<PyDict>()?,
            None => {
                let keys = PyDict::new(py);
                tables.set_item(&**table, &keys)?;
                keys
            }
        };
        keys.set_item(PyBytes::new(py, key), py.None())?;
    }
    let result = PyDict::new(py);
    for (table, keys) in tables {
        result.set_item(table, keys.downcast::<PyDict>()?.keys())?;
    }
    Ok(result.unbind())
}

#[pyclass]
pub struct _Vault {
    slot: Mutex<Option<Arc<Opening>>>,
    patience: Duration,
    listeners: Mutex<Vec<u64>>,
}

impl _Vault {
    fn opening(&self) -> Result<Arc<Opening>, VaultError> {
        self.slot
            .lock()
            .clone()
            .ok_or_else(|| VaultError::Py("Vault is closed".into()))
    }

    /// What a table of this vault works on.
    pub(crate) fn share(&self) -> Result<Share, VaultError> {
        Ok((self.opening()?, self.patience))
    }
}

#[pymethods]
impl _Vault {
    #[new]
    #[pyo3(signature = (path, read_only=false, enable_wal=true, page_size=32768, cache_kb=8192, mmap_size=0, reader_cache_kb=8192, reader_idle_limit=8, busy_seconds=5.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: &str,
        read_only: bool,
        enable_wal: bool,
        page_size: u32,
        cache_kb: i64,
        mmap_size: u64,
        reader_cache_kb: i64,
        reader_idle_limit: usize,
        busy_seconds: f64,
    ) -> PyResult<Self> {
        if reader_cache_kb <= 0 {
            return Err(PyValueError::new_err("reader_cache_kb must be positive"));
        }
        let patience = Duration::try_from_secs_f64(busy_seconds)
            .ok()
            .filter(|patience| patience.as_millis() <= i32::MAX as u128)
            .ok_or_else(|| {
                PyValueError::new_err("busy_seconds must be zero or more, and below 24 days")
            })?;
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
        let opening = py.allow_threads(|| Opening::join(path, wish))?;
        Ok(Self { slot: Mutex::new(Some(opening)), patience, listeners: Mutex::new(Vec::new()) })
    }

    /// Begin a batch of this thread and task, or one nested in it. `who` names it to
    /// those who have to wait.
    fn batch(&self, py: Python<'_>, who: String) -> PyResult<_Batch> {
        begin_batch(py, self.share()?, who, true)
    }

    /// Whether this thread and task have a batch open on the file.
    fn in_batch(&self) -> PyResult<bool> {
        Ok(self.opening()?.in_batch())
    }

    /// Write what waits in all kv tables, or in those of `tables`, with one commit, and
    /// count it.
    #[pyo3(signature = (tables=None))]
    fn flush(&self, py: Python<'_>, tables: Option<Vec<String>>) -> PyResult<usize> {
        let opening = self.opening()?;
        let mut kvs = opening.kvs();
        if let Some(tables) = tables {
            kvs.retain(|kv| {
                tables
                    .iter()
                    .any(|name| name.eq_ignore_ascii_case(&kv.table))
            });
        }
        Ok(py.allow_threads(|| opening.flush(self.patience, &kvs, false))?)
    }

    /// A block whose waiting rows are written together, or with `apart` by themselves.
    fn group(&self, apart: bool) -> PyResult<_Group> {
        Ok(_Group { opening: Mutex::new(Some(self.opening()?)), apart, open: Mutex::new(None) })
    }

    /// The keys that wait for their commit, for each kv table that has any.
    fn waiting(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let opening = self.opening()?;
        let waiting: Written = py.allow_threads(|| {
            let mut waiting = Written::new();
            for kv in opening.kvs() {
                let keys = kv.cache.lock().unwrap().as_ref().map(KvCache::keys);
                let keys = keys.unwrap_or_default().into_iter();
                waiting.extend(keys.map(|key| (Arc::clone(&kv.table), key)));
            }
            waiting
        });
        by_table(py, &waiting)
    }

    /// Call `listener` with `{table: [key, ...]}` after each commit to a kv table.
    fn on_commit(&self, listener: Py<PyAny>) -> PyResult<u64> {
        let call = move |written: &Written| {
            Python::with_gil(|py| {
                let called = by_table(py, written).and_then(|keys| listener.call1(py, (keys,)));
                // The rows are written: an error here is not one of the write.
                if let Err(error) = called {
                    error.write_unraisable(py, Some(listener.bind(py)));
                }
            });
        };
        let number = self.opening()?.listen(Arc::new(call));
        self.listeners.lock().push(number);
        Ok(number)
    }

    /// End what `on_commit` began.
    fn off_commit(&self, number: u64) {
        self.listeners.lock().retain(|other| *other != number);
        if let Ok(opening) = self.opening() {
            opening.stop_listening(number);
        }
    }

    fn checkpoint(&self, py: Python<'_>) -> PyResult<i64> {
        let opening = self.opening()?;
        Ok(py.allow_threads(|| opening.outside_batches(self.patience, checkpoint_wal))?)
    }

    fn optimize(&self, py: Python<'_>) -> PyResult<()> {
        let opening = self.opening()?;
        Ok(py.allow_threads(|| {
            opening.outside_batches(self.patience, |conn| {
                Ok(conn.execute_batch("PRAGMA optimize; VACUUM;")?)
            })
        })?)
    }

    fn reader_pool_stats(&self, py: Python<'_>) -> PyResult<(usize, i64)> {
        let opening = self.opening()?;
        Ok(py.allow_threads(|| opening.reader_stats()))
    }

    /// Let go of the file. With `discard` nothing more is written to it.
    #[pyo3(signature = (discard=false))]
    fn close(&self, py: Python<'_>, discard: bool) {
        let opening = self.slot.lock().take();
        let listeners = std::mem::take(&mut *self.listeners.lock());
        py.allow_threads(move || {
            let Some(opening) = opening else { return };
            for number in listeners {
                opening.stop_listening(number);
            }
            if discard {
                opening.skip_checkpoint();
            }
        });
    }
}

#[pyclass]
pub struct _Batch {
    open: Mutex<Option<OpenBatch>>,
}

#[pymethods]
impl _Batch {
    /// Commit, or take everything back. A second call does nothing.
    fn end(&self, py: Python<'_>, commit: bool) -> PyResult<()> {
        let open = self.open.lock().take();
        Ok(py.allow_threads(move || open.map_or(Ok(()), |open| open.end(commit)))?)
    }
}

#[pyclass]
pub struct _Group {
    opening: Mutex<Option<Arc<Opening>>>,
    apart: bool,
    open: Mutex<Option<OpenGroup>>,
}

#[pymethods]
impl _Group {
    fn __enter__(&self) -> PyResult<()> {
        let Some(opening) = self.opening.lock().take() else {
            return Err(PyValueError::new_err("this block was used before"));
        };
        *self.open.lock() = Some(opening.begin_group(self.apart));
        Ok(())
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) {
        let open = self.open.lock().take();
        // It may be the last user of the opening.
        py.allow_threads(move || drop(open));
    }
}

pub(crate) fn register_vault_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<_Vault>()?;
    m.add_class::<_Batch>()?;
    m.add_class::<_Group>()?;
    Ok(())
}

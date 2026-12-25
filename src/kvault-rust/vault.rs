//! One file whose tables are used, and written, together.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::opening::{Mode, OpenBatch, Opening, Sizes, Wish, PATIENCE};
use crate::common::{Synchronous, VaultError};

/// An opening, and how long its user waits for others.
pub(crate) type Share = (Arc<Opening>, Duration);

/// The opening that was given, as it is, else the one that `path` leads to.
pub(crate) fn opening_for(
    path: &str,
    given: Option<Share>,
    wish: Wish,
) -> Result<Share, VaultError> {
    match given {
        Some(share) => {
            share.0.sync_at_least(wish.synchronous);
            Ok(share)
        }
        None => Ok((Opening::join(path, wish)?, PATIENCE)),
    }
}

/// The setting that Python calls `name`.
pub(crate) fn synchronous_of(name: &str) -> PyResult<Synchronous> {
    Synchronous::from_name(name)
        .ok_or_else(|| PyValueError::new_err("synchronous must be \"normal\" or \"full\""))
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

#[pyclass]
pub struct _Vault {
    slot: Mutex<Option<Arc<Opening>>>,
    patience: Duration,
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
    #[pyo3(signature = (path, read_only=false, enable_wal=true, page_size=32768, cache_kb=8192, mmap_size=0, reader_cache_kb=8192, reader_idle_limit=8, busy_seconds=5.0, synchronous="normal"))]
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
        synchronous: &str,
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
            synchronous: synchronous_of(synchronous)?,
        };
        let opening = py.allow_threads(|| Opening::join(path, wish))?;
        Ok(Self { slot: Mutex::new(Some(opening)), patience })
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

    /// How safe commits to the file are: "normal" or "full"
    fn synchronous(&self) -> PyResult<&'static str> {
        Ok(self.opening()?.synchronous().name())
    }

    /// Write what waits in all kv tables with one commit, and count it.
    fn flush(&self, py: Python<'_>) -> PyResult<usize> {
        let opening = self.opening()?;
        Ok(py.allow_threads(|| opening.flush(self.patience, &opening.kvs(), false)?.all())?)
    }

    /// Let go of the file. With `discard` nothing more is written to it.
    #[pyo3(signature = (discard=false))]
    fn close(&self, py: Python<'_>, discard: bool) {
        let opening = self.slot.lock().take();
        py.allow_threads(move || {
            let Some(opening) = opening else { return };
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

pub(crate) fn register_vault_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<_Vault>()?;
    m.add_class::<_Batch>()?;
    Ok(())
}

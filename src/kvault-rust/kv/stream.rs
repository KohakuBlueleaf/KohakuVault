//! Transactional streaming with validated Python I/O callbacks.

use std::cell::RefCell;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes};
use rusqlite::{params, Connection};

use super::cache::{upsert_sql, Entry};
use super::compress::{expand, is_compressed};
use super::header::HEADER_SIZE;
use super::{_KVault, ops::to_key_bytes};
use crate::common::opening::{Pause, Steps};
use crate::common::{open_blob, VaultError};

thread_local! {
    static CALLBACK_VAULTS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct StreamError(PyErr);

impl From<rusqlite::Error> for StreamError {
    fn from(error: rusqlite::Error) -> Self {
        Self(VaultError::from(error).into())
    }
}

impl From<VaultError> for StreamError {
    fn from(error: VaultError) -> Self {
        Self(error.into())
    }
}

impl From<PyErr> for StreamError {
    fn from(error: PyErr) -> Self {
        Self(error)
    }
}

struct CallbackGuard;

impl Drop for CallbackGuard {
    fn drop(&mut self) {
        CALLBACK_VAULTS.with(|active| {
            active.borrow_mut().pop();
        });
    }
}

impl _KVault {
    pub(crate) fn check_stream_reentry(&self) -> Result<(), VaultError> {
        let address = self as *const Self as usize;
        if CALLBACK_VAULTS.with(|active| active.borrow().contains(&address)) {
            return Err(VaultError::Py(
                "reentrant access from a stream callback is not supported".into(),
            ));
        }
        Ok(())
    }

    fn stream_callback<T>(&self, callback: impl FnOnce(Python<'_>) -> PyResult<T>) -> PyResult<T> {
        CALLBACK_VAULTS.with(|active| active.borrow_mut().push(self as *const Self as usize));
        let _guard = CallbackGuard;
        let _pause = Pause::new();
        Python::with_gil(callback)
    }

    fn stream_chunk(&self, requested: Option<usize>) -> PyResult<usize> {
        let chunk = requested.unwrap_or(self.chunk_size);
        if chunk == 0 || chunk > i32::MAX as usize {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "chunk_size must be between 1 and 2147483647",
            ));
        }
        Ok(chunk)
    }

    fn write_stream_chunk(&self, writer: &Py<PyAny>, bytes: &[u8]) -> PyResult<()> {
        let mut offset = 0;
        while offset < bytes.len() {
            let count = self.stream_callback(|py| {
                let result = writer
                    .bind(py)
                    .call_method1("write", (PyBytes::new(py, &bytes[offset..]),))?;
                if result.is_none() || result.is_instance_of::<PyBool>() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "writer.write() must return a positive byte count",
                    ));
                }
                let count: usize = result.extract()?;
                if count == 0 || count > bytes.len() - offset {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "writer.write() returned an invalid byte count",
                    ));
                }
                Ok(count)
            })?;
            offset += count;
        }
        Ok(())
    }

    pub(crate) fn put_stream_impl(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        reader: &Bound<'_, PyAny>,
        size: usize,
        chunk_size: Option<usize>,
    ) -> PyResult<()> {
        self.ensure_writable()?;
        let key = to_key_bytes(py, key)?;
        let chunk = self.stream_chunk(chunk_size)?;
        if size > i32::MAX as usize {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stream size exceeds SQLite BLOB limit",
            ));
        }
        let who: String = py
            .import("threading")?
            .call_method0("current_thread")?
            .getattr("name")?
            .extract()?;
        let reader = reader.clone().unbind();
        py.allow_threads(move || {
            self.ensure_open()?;
            let opening = self.opening()?;
            // The value is written in place as it comes, so it is stored as it is.
            opening
                .write(self.patience, Steps::Several, |writing| -> Result<(), StreamError> {
                    opening.announce_stream(format!("thread '{who}'"));
                    let sql = upsert_sql(&self.table).replace("?2", "zeroblob(?2)");
                    writing.execute(&sql, params![&key, size as i64])?;
                    if size > 0 {
                        let rowid: i64 = writing.query_row(
                            &format!("SELECT rowid FROM {} WHERE key=?1", self.table),
                            [&key],
                            |row| row.get(0),
                        )?;
                        let moved = || opening.stream_moved();
                        self.fill_blob(writing, rowid, &reader, size, chunk, moved)?;
                    }
                    writing.wrote(&self.waiting, &key);
                    Ok(())
                })
                .map_err(|error| error.0)
        })
    }

    fn fill_blob(
        &self,
        conn: &Connection,
        rowid: i64,
        reader: &Py<PyAny>,
        size: usize,
        chunk: usize,
        moved: impl Fn(),
    ) -> PyResult<()> {
        let mut blob = open_blob(conn, &self.table, "value", rowid, false)?;
        let mut written = 0;
        while written < size {
            let requested = chunk.min(size - written);
            let data = self.stream_callback(|py| {
                let result = reader.bind(py).call_method1("read", (requested,))?;
                let bytes = result.downcast::<PyBytes>().map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err("reader.read() must return bytes")
                })?;
                if bytes.as_bytes().len() > requested {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "reader.read() returned more bytes than requested",
                    ));
                }
                Ok(bytes.as_bytes().to_vec())
            })?;
            if data.is_empty() {
                let message = format!("short write: wrote {written} of {size} bytes");
                return Err(VaultError::Py(message).into());
            }
            blob.write_at(&data, written).map_err(VaultError::from)?;
            written += data.len();
            moved();
        }
        Ok(())
    }

    fn write_stored(&self, writer: &Py<PyAny>, stored: &[u8], chunk: usize) -> PyResult<usize> {
        let value = expand(stored).map_err(pyo3::exceptions::PyValueError::new_err)?;
        for bytes in value.chunks(chunk) {
            self.write_stream_chunk(writer, bytes)?;
        }
        Ok(value.len())
    }

    pub(crate) fn get_to_file_impl(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        writer: &Bound<'_, PyAny>,
        chunk_size: Option<usize>,
    ) -> PyResult<usize> {
        self.ensure_open()?;
        let key = to_key_bytes(py, key)?;
        let chunk = self.stream_chunk(chunk_size)?;
        let writer = writer.clone().unbind();
        py.allow_threads(move || {
            let opening = self.opening()?;
            match self.waiting_entry(&opening, &key) {
                Some(Entry::Value(value)) => return self.write_stored(&writer, &value, chunk),
                Some(Entry::Deletion(_)) => {
                    return Err(VaultError::NotFound("Key not found".into()).into())
                }
                None => {}
            }
            let read = |conn: &Connection| -> PyResult<usize> {
                let (rowid, size): (i64, usize) = conn
                    .query_row(
                        &format!("SELECT rowid, LENGTH(value) FROM {} WHERE key=?1", self.table),
                        [&key],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .map_err(|error| match error {
                        rusqlite::Error::QueryReturnedNoRows => {
                            VaultError::NotFound("Key not found".into())
                        }
                        other => VaultError::from(other),
                    })?;
                if size > 0 {
                    let blob = open_blob(conn, &self.table, "value", rowid, true)?;
                    let mut start = [0; HEADER_SIZE];
                    if size >= HEADER_SIZE {
                        blob.read_at(&mut start, 0).map_err(VaultError::from)?;
                    }
                    if is_compressed(&start) {
                        let mut stored = vec![0; size];
                        blob.read_at(&mut stored, 0).map_err(VaultError::from)?;
                        return self.write_stored(&writer, &stored, chunk);
                    }
                    let mut buffer = vec![0; chunk.min(size)];
                    let mut offset = 0;
                    while offset < size {
                        let count = buffer.len().min(size - offset);
                        let read = blob
                            .read_at(&mut buffer[..count], offset)
                            .map_err(VaultError::from)?;
                        if read == 0 {
                            return Err(
                                VaultError::Py("unexpected end of stored BLOB".into()).into()
                            );
                        }
                        self.write_stream_chunk(&writer, &buffer[..read])?;
                        offset += read;
                    }
                }
                Ok(size)
            };
            opening
                .read(self.patience, true, |conn| read(conn).map_err(StreamError))
                .map_err(|error| error.0)
        })
    }
}

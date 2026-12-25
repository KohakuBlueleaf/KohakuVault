//! KV operations using unchanged value encodings and independent read snapshots.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use rusqlite::{params, OptionalExtension};

use super::_KVault;
use super::autopacker::ValueKey;
use super::cache::{delete_sql, Entry, SharedValue};
use crate::common::opening::Steps;
use crate::common::VaultError;

pub(crate) fn to_key_bytes(_py: Python<'_>, obj: &Bound<'_, PyAny>) -> Result<Vec<u8>, VaultError> {
    if let Ok(bytes) = obj.downcast::<PyBytes>() {
        Ok(bytes.as_bytes().to_vec())
    } else if let Ok(text) = obj.downcast::<PyString>() {
        Ok(text
            .to_str()
            .map_err(|error| VaultError::Py(error.to_string()))?
            .as_bytes()
            .to_vec())
    } else {
        Err(VaultError::Py("key must be bytes or str".into()))
    }
}

impl _KVault {
    pub(crate) fn put_impl(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.ensure_writable()?;
        let key = to_key_bytes(py, key)?;
        let data = Arc::new(self.values.pack_bytes_like(py, value)?);
        let opening = self.opening()?;

        // Avoid a GIL round trip for uncontended memory-only cache admission.
        let admitted = match self.mutation_gate.try_read() {
            Ok(_mutation) if !opening.in_batch() => {
                self.ensure_open()?;
                self.waiting.cache.try_lock().ok().and_then(|mut guard| {
                    let cache = guard.as_mut()?;
                    cache
                        .insert(&key, &data)
                        .ok()
                        .map(|()| cache.should_flush())
                })
            }
            _ => None,
        };
        if let Some(flush) = admitted {
            if flush {
                py.allow_threads(|| self.flush_at_threshold(&opening))?;
            }
            return Ok(());
        }
        py.allow_threads(|| {
            if self.let_wait(&opening, &key, Entry::Value(Arc::clone(&data)))? {
                return Ok(());
            }
            self.write_direct(&opening, &key, &data)
        })
    }

    /// The stored bytes of `key` in the file.
    pub(crate) fn stored(&self, key: &[u8]) -> Result<Option<SharedValue>, VaultError> {
        self.with_point_reader(|conn| {
            let sql = format!("SELECT value FROM {} WHERE key = ?1", self.table);
            let mut find = conn.prepare_cached(&sql)?;
            let value = find.query_row([key], |row| row.get(0)).optional()?;
            Ok(value.map(Arc::new))
        })
    }

    /// The stored bytes of `key`, waiting ones first.
    pub(crate) fn current(&self, key: &[u8]) -> Result<Option<SharedValue>, VaultError> {
        match self.waiting_entry(&*self.opening()?, key) {
            Some(entry) => Ok(entry.into_value()),
            None => self.stored(key),
        }
    }

    pub(crate) fn get_impl(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.ensure_open()?;
        let key = to_key_bytes(py, key)?;
        // A value that waits is there without a GIL round trip.
        let quick = match self.waiting.cache.try_lock() {
            Ok(cache) => cache
                .as_ref()
                .and_then(|cache| cache.look(&key))
                .and_then(Entry::into_value),
            Err(_) => None,
        };
        if let Some(value) = quick {
            if !self.opening()?.in_batch() {
                return self.values.unpack(py, ValueKey::Bytes(&key), &value);
            }
        }
        let value = py
            .allow_threads(|| self.current(&key))?
            .ok_or_else(|| VaultError::NotFound("Key not found".into()))?;
        self.values.unpack(py, ValueKey::Bytes(&key), &value)
    }

    pub(crate) fn delete_impl(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.ensure_writable()?;
        let key = to_key_bytes(py, key)?;
        Ok(py.allow_threads(|| -> Result<bool, VaultError> {
            self.ensure_open()?;
            let opening = self.opening()?;
            if self.deletions_wait() && !opening.in_batch() {
                if self.current(&key)?.is_none() {
                    return Ok(false);
                }
                if self.let_wait(&opening, &key, Entry::deletion())? {
                    return Ok(true);
                }
            }
            opening.write(self.patience, Steps::One, |writing| {
                // Whoever has the connection sees no rows in flight.
                let waited = self.waiting_entry(&opening, &key);
                let deleted = writing
                    .prepare_cached(&delete_sql(&self.table))?
                    .execute([&key])?;
                writing.wrote(&self.waiting, &key);
                Ok(waited.map_or(deleted > 0, |entry| entry.value().is_some()))
            })
        })?)
    }

    fn deletions_wait(&self) -> bool {
        let cache = self.waiting.cache.lock().unwrap();
        cache.as_ref().is_some_and(|cache| cache.deletions)
    }

    pub(crate) fn exists_impl(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.ensure_open()?;
        let key = to_key_bytes(py, key)?;
        Ok(py.allow_threads(|| -> Result<bool, VaultError> {
            if let Some(entry) = self.waiting_entry(&*self.opening()?, &key) {
                return Ok(entry.value().is_some());
            }
            self.with_point_reader(|conn| {
                let sql = format!("SELECT 1 FROM {} WHERE key = ?1", self.table);
                Ok(conn
                    .prepare_cached(&sql)?
                    .query_row(params![key], |_| Ok(()))
                    .optional()?
                    .is_some())
            })
        })?)
    }
}

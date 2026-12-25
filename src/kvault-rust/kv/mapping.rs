//! Atomic mapping operations; Python conversion never runs under database locks.

use std::sync::Arc;

use pyo3::prelude::*;
use rusqlite::params;

use super::_KVault;
use super::autopacker::{pickle_refused, ValueKey};
use super::cache::{delete_sql, upsert_sql, SharedValue};
use super::ops::to_key_bytes;
use super::values::refuses;
use crate::common::opening::{Opening, Steps, Writing};
use crate::common::VaultError;

impl _KVault {
    /// The bytes of `key` as the writer sees them.
    fn value_for_writer(
        &self,
        opening: &Opening,
        writing: &Writing<'_>,
        key: &[u8],
    ) -> Result<Option<SharedValue>, VaultError> {
        if let Some(entry) = self.waiting_entry(opening, key) {
            return Ok(entry.into_value());
        }
        let sql = format!("SELECT value FROM {} WHERE key=?1", self.table);
        let mut find = writing.prepare_cached(&sql)?;
        let mut rows = find.query([key])?;
        Ok(rows
            .next()?
            .map(|row| row.get(0))
            .transpose()?
            .map(Arc::new))
    }

    pub(crate) fn clear_impl(&self, py: Python<'_>) -> PyResult<()> {
        self.ensure_writable()?;
        Ok(py.allow_threads(|| -> Result<(), VaultError> {
            self.ensure_open()?;
            self.opening()?.write(self.patience, Steps::One, |writing| {
                writing.execute(&format!("DELETE FROM {}", self.table), [])?;
                writing.wrote_all(&self.waiting);
                Ok(())
            })
        })?)
    }

    pub(crate) fn pop_impl(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.ensure_writable()?;
        let key = to_key_bytes(py, key)?;
        let packer = self.values.packer();
        let (value, refused) = py.allow_threads(|| -> Result<_, VaultError> {
            self.ensure_open()?;
            let opening = self.opening()?;
            opening.write(self.patience, Steps::Several, |writing| {
                let value = self.value_for_writer(&opening, writing, &key)?;
                // A value that may not be read stays where it is.
                let refused = value.as_ref().is_some_and(|value| refuses(packer, value));
                if value.is_some() && !refused {
                    writing
                        .prepare_cached(&delete_sql(&self.table))?
                        .execute([&key])?;
                    writing.wrote(&self.waiting, &key);
                }
                Ok((value, refused))
            })
        })?;
        if refused {
            return Err(pickle_refused(py, ValueKey::Bytes(&key)));
        }
        match value {
            Some(value) => self.values.unpack(py, ValueKey::Bytes(&key), &value),
            None => Err(pyo3::exceptions::PyKeyError::new_err("Key not found")),
        }
    }

    pub(crate) fn setdefault_impl(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        default: PyObject,
    ) -> PyResult<PyObject> {
        self.ensure_open()?;
        let key = to_key_bytes(py, key)?;
        // Avoid converting an unused default (which may not be serializable).
        if let Some(value) = py.allow_threads(|| self.current(&key))? {
            return self.values.unpack(py, ValueKey::Bytes(&key), &value);
        }
        self.ensure_writable()?;
        let encoded = Arc::new(self.values.pack_bytes_like(py, default.bind(py))?);
        let value = py.allow_threads(|| -> Result<SharedValue, VaultError> {
            self.ensure_open()?;
            let opening = self.opening()?;
            opening.write(self.patience, Steps::Several, |writing| {
                // Recheck after serialization and writer reservation for independent callers.
                if let Some(value) = self.value_for_writer(&opening, writing, &key)? {
                    return Ok(value);
                }
                if !opening.in_batch() && self.waiting.is_locked() && self.waiting.is_enabled() {
                    return Err(VaultError::Cache(
                        "setdefault insertion prohibited while cache is locked".into(),
                    ));
                }
                writing
                    .prepare_cached(&upsert_sql(&self.table))?
                    .execute(params![&key, encoded.as_slice()])?;
                writing.wrote(&self.waiting, &key);
                Ok(encoded)
            })
        })?;
        self.values.unpack(py, ValueKey::Bytes(&key), &value)
    }
}

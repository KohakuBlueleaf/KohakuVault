//! Explicit, eagerly materialized batches. No Python callbacks run under SQL locks.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rusqlite::{params, OptionalExtension};

use super::_KVault;
use super::autopacker::ValueKey;
use super::cache::{upsert_sql, Entry};
use super::ops::to_key_bytes;
use crate::common::opening::Steps;
use crate::common::VaultError;

/// Copy references using the builtin container APIs, never arbitrary iteration.
/// Keeping owned references also insulates serialization from list mutations in
/// a user's pickle callback.
fn explicit_batch(value: &Bound<'_, PyAny>, description: &str) -> PyResult<Vec<PyObject>> {
    if let Ok(list) = value.downcast::<PyList>() {
        Ok(list.iter().map(Bound::unbind).collect())
    } else if let Ok(tuple) = value.downcast::<PyTuple>() {
        Ok(tuple.iter().map(Bound::unbind).collect())
    } else {
        Err(PyTypeError::new_err(format!("{description} must be a list or tuple")))
    }
}

impl _KVault {
    pub(crate) fn put_many_impl(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<()> {
        // Even an empty batch must reject readonly or closed vaults.
        self.ensure_writable()?;
        let items = explicit_batch(items, "items")?;
        let mut pairs = Vec::with_capacity(items.len());
        for item in &items {
            let pair = explicit_batch(item.bind(py), "each batch item")?;
            if pair.len() != 2 {
                return Err(PyValueError::new_err(
                    "each batch item must contain exactly (key, value)",
                ));
            }
            pairs.push(pair);
        }

        // Preserve the single-put pipeline, including raw bytes and headers.
        // Serialize every occurrence, including superseded duplicates: an error
        // anywhere in the explicit batch must precede any database mutation.
        let mut encoded = Vec::with_capacity(pairs.len());
        for pair in &pairs {
            let key = to_key_bytes(py, pair[0].bind(py))?;
            let value = pair[1].bind(py);
            let data = self.values.pack_bytes_like(py, value)?;
            encoded.push((key, data));
        }

        Ok(py.allow_threads(|| -> Result<(), VaultError> {
            self.ensure_open()?;
            let opening = self.opening()?;
            if !opening.in_batch() && self.waiting.is_locked() && self.waiting.is_enabled() {
                return Err(VaultError::Cache(
                    "batch write prohibited while cache is locked".into(),
                ));
            }
            if encoded.is_empty() {
                return Ok(());
            }
            opening.write(self.patience, Steps::Several, |writing| {
                let mut upsert = writing.prepare_cached(&upsert_sql(&self.table))?;
                for (key, value) in &encoded {
                    upsert.execute(params![key, value])?;
                }
                for (key, _) in &encoded {
                    writing.wrote(&self.waiting, key);
                }
                Ok(())
            })
        })?)
    }

    pub(crate) fn get_many_impl(
        &self,
        py: Python<'_>,
        keys: &Bound<'_, PyAny>,
        default: Option<PyObject>,
    ) -> PyResult<Vec<PyObject>> {
        self.ensure_open()?;
        let keys = explicit_batch(keys, "keys")?;
        let keys = keys
            .iter()
            .map(|key| to_key_bytes(py, key.bind(py)))
            .collect::<Result<Vec<_>, _>>()?;

        let values = py.allow_threads(|| -> Result<Vec<Option<Arc<Vec<u8>>>>, VaultError> {
            self.ensure_open()?;
            // Clone only matching Arc handles, not the whole cache or payloads.
            let opening = self.opening()?;
            let waiting: Vec<Option<Entry>> = keys
                .iter()
                .map(|key| self.waiting_entry(&opening, key))
                .collect();
            let known: Vec<bool> = waiting.iter().map(Option::is_some).collect();
            let mut values: Vec<_> = waiting
                .into_iter()
                .map(|entry| entry.and_then(Entry::into_value))
                .collect();
            if !known.iter().all(|known| *known) {
                self.with_reader(|conn| {
                    // All committed lookups share one snapshot, not one
                    // transaction per key. Pending values take precedence.
                    let sql = format!("SELECT value FROM {} WHERE key = ?1", self.table);
                    {
                        let mut stmt = conn.prepare_cached(&sql)?;
                        for ((key, value), known) in keys.iter().zip(values.iter_mut()).zip(known) {
                            if !known {
                                let stored: Option<Vec<u8>> =
                                    stmt.query_row([key], |row| row.get(0)).optional()?;
                                *value = stored.map(Arc::new);
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            Ok(values)
        })?;

        // Deserialization can invoke Python; release all cache/SQL locks and
        // end the snapshot before doing so. Missing is distinct from stored None.
        let default = default.unwrap_or_else(|| py.None());
        keys.iter()
            .zip(values)
            .map(|(key, value)| match value {
                Some(value) => self.values.unpack(py, ValueKey::Bytes(key), &value),
                None => Ok(default.clone_ref(py)),
            })
            .collect()
    }
}

//! Keyset pagination for complete, bounded-memory KV iteration.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusqlite::{params_from_iter, types::Value};

use super::_KVault;
use super::autopacker::ValueKey;
use super::cache::{merged_page, SharedValue};
use super::ops::to_key_bytes;
use crate::common::VaultError;

type RawItems = Vec<(Vec<u8>, SharedValue)>;
/// Rows that could be read, and the key of the last one looked at if more may follow.
pub(crate) type ReadablePage = (Vec<(Py<PyBytes>, PyObject)>, Option<Py<PyBytes>>);

fn prefix_end(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    while let Some(byte) = end.pop() {
        if byte != 255 {
            end.push(byte + 1);
            return Some(end);
        }
    }
    None
}

impl _KVault {
    fn scan_page(
        &self,
        prefix: Option<Vec<u8>>,
        limit: Option<usize>,
        after: Option<Vec<u8>>,
        include_values: bool,
    ) -> Result<RawItems, VaultError> {
        if limit == Some(0) {
            return Ok(Vec::new());
        }
        if limit.is_some_and(|limit| i64::try_from(limit).is_err()) {
            return Err(VaultError::Py("iteration limit is too large".into()));
        }
        self.ensure_open()?;
        let opening = self.opening()?;
        merged_page(
            limit,
            after,
            |after, limit| self.waiting_page(&opening, prefix.as_deref(), after, limit),
            |after, limit| self.stored_page(prefix.as_deref(), limit, after, include_values),
        )
    }

    /// One page of what is in the file, in the order of the keys.
    fn stored_page(
        &self,
        prefix: Option<&[u8]>,
        limit: Option<usize>,
        after: Option<&[u8]>,
        include_values: bool,
    ) -> Result<RawItems, VaultError> {
        let fields = if include_values { "key, value" } else { "key" };
        let mut sql = format!("SELECT {fields} FROM {} WHERE 1 = 1", self.table);
        let mut parameters = Vec::<Value>::new();

        if let Some(prefix) = prefix {
            sql.push_str(" AND key >= ?");
            parameters.push(Value::Blob(prefix.to_vec()));
            if let Some(end) = prefix_end(prefix) {
                sql.push_str(" AND key < ?");
                parameters.push(Value::Blob(end));
            }
        }
        if let Some(after) = after {
            sql.push_str(" AND key > ?");
            parameters.push(Value::Blob(after.to_vec()));
        }
        sql.push_str(" ORDER BY key LIMIT ?");
        parameters.push(Value::Integer(limit.map_or(-1, |limit| limit as i64)));

        // Keys-only rows share one empty payload instead of allocating per row.
        let empty: SharedValue = Arc::new(Vec::new());
        self.with_point_reader(|conn| {
            let mut statement = conn.prepare_cached(&sql)?;
            let result = statement.query_map(params_from_iter(parameters), |row| {
                let value = if include_values {
                    Arc::new(row.get::<_, Vec<u8>>(1)?)
                } else {
                    Arc::clone(&empty)
                };
                Ok((row.get::<_, Vec<u8>>(0)?, value))
            })?;
            Ok(result.collect::<Result<Vec<_>, _>>()?)
        })
    }

    pub(crate) fn scan_keys_page(
        &self,
        py: Python<'_>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<Py<PyBytes>>> {
        let prefix = prefix.map(|value| to_key_bytes(py, value)).transpose()?;
        let after = after.map(|value| to_key_bytes(py, value)).transpose()?;
        let rows = py.allow_threads(|| self.scan_page(prefix, limit, after, false))?;
        Ok(rows
            .into_iter()
            .map(|(key, _)| PyBytes::new(py, &key).unbind())
            .collect())
    }

    pub(crate) fn scan_items_page(
        &self,
        py: Python<'_>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<(Py<PyBytes>, PyObject)>> {
        let prefix = prefix.map(|value| to_key_bytes(py, value)).transpose()?;
        let after = after.map(|value| to_key_bytes(py, value)).transpose()?;
        let rows = py.allow_threads(|| self.scan_page(prefix, limit, after, true))?;
        rows.into_iter()
            .map(|(key, value)| {
                let value = self.values.unpack(py, ValueKey::Bytes(&key), &value)?;
                Ok((PyBytes::new(py, &key).unbind(), value))
            })
            .collect()
    }

    pub(crate) fn scan_readable_page(
        &self,
        py: Python<'_>,
        on_unreadable: &Bound<'_, PyAny>,
        prefix: Option<&Bound<'_, PyAny>>,
        limit: Option<usize>,
        after: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ReadablePage> {
        let prefix = prefix.map(|value| to_key_bytes(py, value)).transpose()?;
        let after = after.map(|value| to_key_bytes(py, value)).transpose()?;
        let rows = py.allow_threads(|| self.scan_page(prefix, limit, after, true))?;
        let last = rows.last().filter(|_| Some(rows.len()) == limit);
        let last = last.map(|(key, _)| PyBytes::new(py, key).unbind());

        let mut readable = Vec::with_capacity(rows.len());
        for (key, value) in rows {
            let name = PyBytes::new(py, &key);
            match self.values.unpack(py, ValueKey::Bytes(&key), &value) {
                Ok(value) => readable.push((name.unbind(), value)),
                // Not for an interrupt or an exit.
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                    on_unreadable.call1((name, error.into_value(py)))?;
                }
                Err(error) => return Err(error),
            }
        }
        Ok((readable, last))
    }
}

#[cfg(test)]
mod tests {
    use super::prefix_end;

    #[test]
    fn arbitrary_binary_prefix_bounds() {
        assert_eq!(prefix_end(b"ab"), Some(b"ac".to_vec()));
        assert_eq!(prefix_end(b"a\xff"), Some(b"b".to_vec()));
        assert_eq!(prefix_end(b"\xff\xff"), None);
        assert_eq!(prefix_end(b""), None);
    }
}

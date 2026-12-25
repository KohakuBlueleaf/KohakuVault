//! Atomic vector/payload mutations with Python conversion outside database locks.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rusqlite::{params, OptionalExtension};

use super::core::VectorKVault;
use crate::common::opening::Writing;
use crate::common::VaultError;
use crate::kv::autopacker::ValueKey;

impl VectorKVault {
    fn value_ref(&self, conn: &Writing<'_>, id: i64) -> Result<Option<i64>, VaultError> {
        let sql = format!("SELECT value_ref FROM {} WHERE rowid = ?1", self.table);
        Ok(conn.query_row(&sql, [id], |row| row.get(0)).optional()?)
    }

    pub fn insert(
        &self,
        py: Python<'_>,
        vector: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        _metadata: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<i64> {
        self.ensure_writable()?;
        let vector_blob = self.prepare_vector_blob(vector)?;
        let value_bytes = self.values.pack(py, value)?;

        Ok(py.allow_threads(|| {
            self.write(|conn| {
                let value_id: i64 = conn.query_row(
                    &format!("INSERT INTO {}_values (value) VALUES (?1) RETURNING id", self.table),
                    params![value_bytes],
                    |row| row.get(0),
                )?;

                // Both tables become visible together, or neither is published.
                conn.execute(
                    &format!("INSERT INTO {} (vector, value_ref) VALUES (?1, ?2)", self.table),
                    params![vector_blob, value_id],
                )?;
                Ok(conn.last_insert_rowid())
            })
        })?)
    }

    pub fn get_by_id(&self, py: Python<'_>, id: i64) -> PyResult<(Py<PyBytes>, PyObject)> {
        let result: Option<(Vec<u8>, Vec<u8>)> = py.allow_threads(|| {
            self.with_reader(|conn| {
                let sql = format!(
                    "SELECT v.vector, b.value FROM {} v
                 JOIN {}_values b ON v.value_ref = b.id WHERE v.rowid = ?1",
                    self.table, self.table,
                );
                Ok(conn
                    .prepare_cached(&sql)?
                    .query_row([id], |r| Ok((r.get(0)?, r.get(1)?)))
                    .optional()?)
            })
        })?;
        let (vector, value) =
            result.ok_or_else(|| PyRuntimeError::new_err(format!("ID {id} not found")))?;
        let value = self.values.unpack(py, ValueKey::Id(id), &value)?;
        Ok((PyBytes::new(py, &vector).unbind(), value))
    }

    pub fn delete(&self, id: i64) -> PyResult<()> {
        self.ensure_writable()?;
        Ok(self.write(|conn| {
            if let Some(value_id) = self.value_ref(conn, id)? {
                conn.execute(&format!("DELETE FROM {} WHERE rowid = ?1", self.table), [id])?;
                conn.execute(
                    &format!("DELETE FROM {}_values WHERE id = ?1", self.table),
                    [value_id],
                )?;
            }
            Ok(())
        })?)
    }

    pub fn update(
        &self,
        py: Python<'_>,
        id: i64,
        vector: Option<&Bound<'_, PyAny>>,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.ensure_writable()?;
        if vector.is_none() && value.is_none() {
            return Err(PyValueError::new_err("Must provide either vector or value to update"));
        }
        let vector_blob = vector
            .map(|value| self.prepare_vector_blob(value))
            .transpose()?;
        let value_bytes = value.map(|value| self.values.pack(py, value)).transpose()?;

        Ok(py.allow_threads(|| {
            self.write(|conn| {
                let value_id = self
                    .value_ref(conn, id)?
                    .ok_or_else(|| VaultError::NotFound(format!("ID {id} not found")))?;
                if let Some(vector_blob) = vector_blob {
                    conn.execute(
                        &format!("UPDATE {} SET vector = ?1 WHERE rowid = ?2", self.table),
                        params![vector_blob, id],
                    )?;
                }
                if let Some(value_bytes) = value_bytes {
                    conn.execute(
                        &format!("UPDATE {}_values SET value = ?1 WHERE id = ?2", self.table),
                        params![value_bytes, value_id],
                    )?;
                }
                Ok(())
            })
        })?)
    }
}

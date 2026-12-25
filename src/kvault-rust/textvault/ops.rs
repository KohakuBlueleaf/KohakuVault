//! CRUD operations for TextVault

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use rusqlite::types::Value;
use rusqlite::{params, params_from_iter, OptionalExtension};

use super::words::Words;
use crate::common::opening::Writing;
use crate::common::VaultError;
use crate::kv::autopacker::ValueKey;
use crate::textvault::core::TextVault;

impl TextVault {
    /// Insert a document with text content and value
    ///
    /// For single-column TextVault: texts can be a string
    /// For multi-column TextVault: texts should be a dict mapping column names to values
    pub fn insert(
        &self,
        py: Python<'_>,
        texts: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        _metadata: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<i64> {
        self.ensure_writable()?;
        let row = (self.parse_text_input(texts)?, self.values.pack(py, value)?);
        let ids = py.allow_threads(|| self.write(|writing| self.add_rows(writing, vec![row])))?;
        Ok(ids[0])
    }

    /// Insert many `(texts, value)` documents in one transaction
    ///
    /// Every input is parsed and packed before the database lock is taken; a
    /// failure anywhere inserts nothing. Returns the rowids in input order.
    pub fn insert_many(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        self.ensure_writable()?;
        let mut rows: Vec<(Vec<String>, Vec<u8>)> = Vec::new();
        for item in items.try_iter()? {
            let item = item?;
            let (texts, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item
                .extract()
                .map_err(|_| PyValueError::new_err("insert_many expects (texts, value) pairs"))?;
            rows.push((self.parse_text_input(&texts)?, self.values.pack(py, &value)?));
        }
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        Ok(py.allow_threads(|| self.write(|writing| self.add_rows(writing, rows)))?)
    }

    fn add_rows(
        &self,
        conn: &Writing<'_>,
        rows: Vec<(Vec<String>, Vec<u8>)>,
    ) -> Result<Vec<i64>, VaultError> {
        let mut value_stmt = conn.prepare_cached(&format!(
            "INSERT INTO {}_values (value) VALUES (?) RETURNING id",
            self.table
        ))?;
        let mut doc_stmt = conn.prepare_cached(&format!(
            "INSERT INTO {} ({}, value_ref) VALUES ({}, ?)",
            self.table,
            self.columns.join(", "),
            vec!["?"; self.columns.len()].join(", ")
        ))?;
        let mut ids = Vec::with_capacity(rows.len());
        for (texts, value) in rows {
            let value_id: i64 = value_stmt.query_row(params![value], |row| row.get(0))?;
            let mut row: Vec<Value> = texts.into_iter().map(Value::Text).collect();
            row.push(Value::Integer(value_id));
            doc_stmt.execute(params_from_iter(row))?;
            ids.push(conn.last_insert_rowid());
        }
        Ok(ids)
    }

    /// The stored form of one text.
    fn text(&self, text: &Bound<'_, PyAny>) -> PyResult<String> {
        let text: String = match text.extract() {
            Ok(text) => text,
            // Half a surrogate pair has no UTF-8 form.
            Err(_) if self.words == Words::Cjk && text.is_instance_of::<PyString>() => text
                .call_method1("encode", ("utf-8", "replace"))?
                .call_method1("decode", ("utf-8",))?
                .extract()?,
            Err(error) => return Err(error),
        };
        Ok(self.words.split(&text).into_owned())
    }

    /// Parse text input based on column configuration
    ///
    /// Single column: accepts string directly
    /// Multiple columns: accepts dict mapping column names to values
    fn parse_text_input(&self, texts: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        if self.columns.len() == 1 {
            // Single column: accept string directly or dict with one key
            if texts.is_instance_of::<PyString>() {
                return Ok(vec![self.text(texts)?]);
            }
            if let Ok(dict) = texts.downcast::<PyDict>() {
                if let Some(value) = dict.get_item(&self.columns[0])? {
                    return Ok(vec![self.text(&value)?]);
                }
            }
            return Err(PyValueError::new_err(format!(
                "Expected string or dict with key '{}' for single-column TextVault",
                &self.columns[0]
            )));
        }

        // Multiple columns: must be a dict
        let dict = texts.downcast::<PyDict>().map_err(|_| {
            PyValueError::new_err(format!(
                "Expected dict with keys {:?} for multi-column TextVault",
                &self.columns
            ))
        })?;

        let mut values = Vec::with_capacity(self.columns.len());
        for col in &self.columns {
            let value = dict.get_item(col)?.ok_or_else(|| {
                PyValueError::new_err(format!("Missing column '{}' in input", col))
            })?;
            values.push(self.text(&value)?);
        }

        Ok(values)
    }

    /// The texts of a row: a string for a single column, else a dict
    pub(crate) fn texts_to_python(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<PyObject> {
        let mut texts = texts.into_iter().map(|text| self.words.join(text));
        if self.columns.len() == 1 {
            let text = texts.next().unwrap_or_default();
            return Ok(PyString::new(py, &text).into_any().unbind());
        }
        let dict = PyDict::new(py);
        for (col, text) in self.columns.iter().zip(texts) {
            dict.set_item(col, text)?;
        }
        Ok(dict.into_any().unbind())
    }

    /// Get document text and value by ID
    pub fn get_by_id(&self, py: Python<'_>, id: i64) -> PyResult<(PyObject, PyObject)> {
        let found = py.allow_threads(|| {
            self.read(|conn| {
                let sql = format!(
                    "SELECT {}, b.value
                     FROM {} t
                     JOIN {}_values b ON t.value_ref = b.id
                     WHERE t.rowid = ?",
                    self.columns.join(", "),
                    self.table,
                    self.table
                );
                let width = self.columns.len();
                Ok(conn
                    .prepare_cached(&sql)?
                    .query_row(params![id], |row| {
                        let texts = (0..width)
                            .map(|i| row.get(i))
                            .collect::<Result<Vec<_>, _>>()?;
                        Ok((texts, row.get::<_, Vec<u8>>(width)?))
                    })
                    .optional()?)
            })
        })?;
        let (texts, value) =
            found.ok_or_else(|| PyRuntimeError::new_err(format!("ID {} not found", id)))?;
        let texts = self.texts_to_python(py, texts)?;
        Ok((texts, self.values.unpack(py, ValueKey::Id(id), &value)?))
    }

    /// Get value by exact key match (single column only)
    ///
    /// Uses FTS5 exact phrase matching with quotes
    pub fn get(&self, py: Python<'_>, key: &str) -> PyResult<PyObject> {
        if self.columns.len() != 1 {
            return Err(PyValueError::new_err(
                "get() with string key only works for single-column TextVault. Use get_by_id() or search() instead.",
            ));
        }

        let found: Option<Vec<u8>> = py.allow_threads(|| {
            self.read(|conn| {
                let sql = format!(
                    "SELECT b.value
                     FROM {} t
                     JOIN {}_values b ON t.value_ref = b.id
                     WHERE t.{} MATCH ?1
                     LIMIT 1",
                    self.table, self.table, self.columns[0]
                );
                let phrase = format!("\"{}\"", self.words.split(key).replace('"', "\"\""));
                Ok(conn
                    .query_row(&sql, [phrase], |row| row.get(0))
                    .optional()?)
            })
        })?;
        match found {
            Some(value) => self.values.unpack(py, ValueKey::Text(key), &value),
            None => Err(PyKeyError::new_err(format!("Key not found: {}", key))),
        }
    }

    fn value_ref(&self, conn: &Writing<'_>, id: i64) -> Result<Option<i64>, VaultError> {
        let sql = format!("SELECT value_ref FROM {} WHERE rowid = ?", self.table);
        Ok(conn
            .prepare_cached(&sql)?
            .query_row([id], |row| row.get(0))
            .optional()?)
    }

    /// Delete document by ID
    pub fn delete(&self, id: i64) -> PyResult<()> {
        self.ensure_writable()?;
        Ok(self.write(|conn| {
            let Some(value_id) = self.value_ref(conn, id)? else {
                return Ok(());
            };
            conn.prepare_cached(&format!("DELETE FROM {} WHERE rowid = ?", self.table))?
                .execute([id])?;
            conn.prepare_cached(&format!("DELETE FROM {}_values WHERE id = ?", self.table))?
                .execute([value_id])?;
            Ok(())
        })?)
    }

    /// Update document text or value by ID
    pub fn update(
        &self,
        py: Python<'_>,
        id: i64,
        texts: Option<&Bound<'_, PyAny>>,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if texts.is_none() && value.is_none() {
            return Err(PyValueError::new_err("Must provide either texts or value to update"));
        }
        self.ensure_writable()?;
        let texts = texts.map(|t| self.parse_text_input(t)).transpose()?;
        let value = value.map(|v| self.values.pack(py, v)).transpose()?;

        Ok(py.allow_threads(|| {
            self.write(|conn| {
                if let Some(texts) = texts {
                    let columns: Vec<String> = self
                        .columns
                        .iter()
                        .map(|col| format!("{} = ?", col))
                        .collect();
                    let sql =
                        format!("UPDATE {} SET {} WHERE rowid = ?", self.table, columns.join(", "));
                    let mut row: Vec<Value> = texts.into_iter().map(Value::Text).collect();
                    row.push(Value::Integer(id));
                    conn.prepare_cached(&sql)?.execute(params_from_iter(row))?;
                }
                if let Some(value) = value {
                    let value_id = self
                        .value_ref(conn, id)?
                        .ok_or_else(|| VaultError::NotFound(format!("ID {id} not found")))?;
                    let sql = format!("UPDATE {}_values SET value = ? WHERE id = ?", self.table);
                    conn.prepare_cached(&sql)?
                        .execute(params![value, value_id])?;
                }
                Ok(())
            })
        })?)
    }

    /// Clear all documents from the vault
    pub fn clear(&self) -> PyResult<()> {
        self.ensure_writable()?;
        Ok(self.write(|conn| {
            conn.execute(&format!("DELETE FROM {}", self.table), [])?;
            conn.execute(&format!("DELETE FROM {}_values", self.table), [])?;
            Ok(())
        })?)
    }

    /// Get rowids (for iteration) with optional limit and offset
    pub fn keys(&self, limit: Option<i64>, offset: Option<i64>) -> Result<Vec<i64>, VaultError> {
        self.read(|conn| {
            let sql = format!("SELECT rowid FROM {} LIMIT ? OFFSET ?", self.table);
            let mut stmt = conn.prepare_cached(&sql)?;
            let ids =
                stmt.query_map([limit.unwrap_or(-1), offset.unwrap_or(0)], |row| row.get(0))?;
            Ok(ids.collect::<Result<_, _>>()?)
        })
    }
}

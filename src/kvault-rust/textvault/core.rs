//! Core TextVault struct and initialization
//!
//! TextVault provides full-text search using SQLite's FTS5 extension with BM25 ranking.
//! It also supports exact key-value lookups using FTS5 exact phrase matching.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use pyo3::exceptions::{PyPermissionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rusqlite::Connection;

use super::words::Words;
use crate::common::meta::{self, MetaTable};
use crate::common::opening::{Opening, Steps, Writing};
use crate::common::VaultError;
use crate::kv::values::Values;

/// TextVault - Full-text search with arbitrary values
///
/// Uses SQLite's FTS5 extension for text indexing with BM25 ranking.
/// Supports multiple indexed text columns and exact match lookups.
pub struct TextVault {
    slot: Mutex<Option<Arc<Opening>>>,
    patience: Duration,
    read_only: bool,
    pub(crate) table: String,
    pub(crate) columns: Vec<String>,
    pub(crate) words: Words,
    pub(crate) values: Values,
}

impl TextVault {
    /// Create or open the table `table` of an opening
    ///
    /// Args:
    ///     columns: List of indexed text columns (default: ["content"])
    ///     words: How text is broken into words (default: what the table says)
    ///     compress: Whether new values are compressed (default: what the table says)
    pub(crate) fn new(
        opening: Arc<Opening>,
        patience: Duration,
        table: &str,
        columns: Option<Vec<String>>,
        words: Option<Words>,
        compress: Option<bool>,
    ) -> PyResult<Self> {
        // Default to single "content" column if none specified
        let columns = columns.unwrap_or_else(|| vec!["content".to_string()]);

        // Validate column names (must be valid SQL identifiers)
        for col in &columns {
            if col.is_empty() || col.chars().any(|c| !c.is_alphanumeric() && c != '_') {
                return Err(PyValueError::new_err(format!(
                    "Invalid column name: '{}'. Column names must contain only alphanumeric characters and underscores.",
                    col
                )));
            }
        }

        let (words, compress) =
            Self::prepare_tables(&opening, patience, table, &columns, words, compress)?;
        Ok(Self {
            read_only: opening.is_read_only(),
            slot: Mutex::new(Some(opening)),
            patience,
            table: table.to_string(),
            columns,
            words,
            values: Values::new(compress),
        })
    }

    /// Create tables if they don't exist, and tell how they keep text and values
    fn prepare_tables(
        opening: &Opening,
        patience: Duration,
        table: &str,
        columns: &[String],
        words: Option<Words>,
        compress: Option<bool>,
    ) -> Result<(Words, bool), VaultError> {
        let values = format!("{table}_values");
        let (there, whole, marked_words, marked_compress) = opening.peek(patience, |conn| {
            Ok((
                MetaTable::has_tables(conn, &[table])?,
                MetaTable::has_tables(conn, &[table, &values])?,
                MetaTable::mark(conn, meta::WORDS_MARK, table)?,
                MetaTable::mark(conn, meta::COMPRESS_MARK, table)?.is_some(),
            ))
        })?;
        // A table without a mark is as it is written: plain, unless the caller knows better.
        let words = match marked_words.as_deref().and_then(Words::from_name) {
            Some(marked) if there => marked,
            _ if there => words.unwrap_or(Words::Plain),
            _ => words.unwrap_or(Words::DEFAULT),
        };
        let compress = compress.unwrap_or(marked_compress);
        if opening.is_read_only() {
            opening.read(patience, false, |conn| {
                conn.prepare(&format!("SELECT rowid FROM {table} LIMIT 0"))?;
                Ok::<_, VaultError>(())
            })?;
            return Ok((words, marked_compress));
        }
        if whole && compress == marked_compress {
            return Ok((words, compress));
        }

        opening.write(patience, Steps::Several, |writing| -> Result<(), VaultError> {
            // value_ref is only a reference to the row of the values table
            writing.make(format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING fts5({}, value_ref UNINDEXED);",
                columns.join(", ")
            ))?;
            writing.make(format!(
                "CREATE TABLE IF NOT EXISTS {values} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    value BLOB NOT NULL
                );"
            ))?;
            writing.make(meta::META_SQL.to_string())?;
            if !there {
                writing.make(MetaTable::mark_sql(meta::WORDS_MARK, table, Some(words.name())))?;
            }
            if compress != marked_compress {
                let value = compress.then_some("zlib");
                writing.make(MetaTable::mark_sql(meta::COMPRESS_MARK, table, value))?;
            }
            Ok(())
        })?;
        Ok((words, compress))
    }

    pub(crate) fn opening(&self) -> Result<Arc<Opening>, VaultError> {
        self.slot.lock().clone().ok_or(VaultError::Closed)
    }

    /// Let go of the file, which closes with its last table
    pub(crate) fn close(&self) {
        let opening = self.slot.lock().take();
        drop(opening);
    }

    pub(crate) fn read<T>(
        &self,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.opening()?.read(self.patience, true, operation)
    }

    pub(crate) fn write<T>(
        &self,
        operation: impl FnOnce(&Writing<'_>) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.opening()?
            .write(self.patience, Steps::Several, operation)
    }

    pub(crate) fn ensure_writable(&self) -> PyResult<()> {
        if self.read_only {
            return Err(PyPermissionError::new_err("TextVault is read-only"));
        }
        Ok(())
    }

    /// Get table information
    pub fn info(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("table", &self.table)?;
        dict.set_item("columns", &self.columns)?;
        dict.set_item("words", self.words.name())?;
        dict.set_item("count", py.allow_threads(|| self.count())?)?;

        Ok(dict.unbind())
    }

    /// Get total count of documents
    pub fn count(&self) -> Result<i64, VaultError> {
        self.read(|conn| {
            let sql = format!("SELECT COUNT(*) FROM {}", self.table);
            Ok(conn.query_row(&sql, [], |row| row.get(0))?)
        })
    }

    /// Check if ID exists
    pub fn exists(&self, id: i64) -> Result<bool, VaultError> {
        self.read(|conn| {
            let sql = format!("SELECT EXISTS(SELECT 1 FROM {} WHERE rowid = ?)", self.table);
            Ok(conn
                .prepare_cached(&sql)?
                .query_row([id], |row| row.get(0))?)
        })
    }

    /// Get the column names
    pub fn get_columns(&self) -> &[String] {
        &self.columns
    }
}

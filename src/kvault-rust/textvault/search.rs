//! Search operations for TextVault
//!
//! Provides full-text search using FTS5 with BM25 ranking.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusqlite::{params, OptionalExtension, Row};

use super::words::MARKS;
use crate::common::VaultError;
use crate::kv::autopacker::ValueKey;
use crate::textvault::core::TextVault;

/// Escape a query string for safe FTS5 literal/phrase matching.
///
/// FTS5 uses double quotes for phrase queries. To include literal special
/// characters (?, +, @, etc.), the query must be wrapped in double quotes.
/// Internal double quotes are escaped by doubling them ("").
///
/// Example:
///   "hello world" -> "\"hello world\""
///   "What is this?" -> "\"What is this?\""
///   "He said \"hi\"" -> "\"He said \"\"hi\"\"\""
fn escape_fts5_query(query: &str) -> String {
    // If query is empty, return empty
    if query.trim().is_empty() {
        return String::new();
    }

    // Escape internal double quotes by doubling them, then wrap in quotes
    let escaped = query.replace('"', "\"\"");
    format!("\"{}\"", escaped)
}

/// One match: row ID, score (higher is more relevant), what was asked for, stored value.
type Hit<T> = (i64, f64, T, Vec<u8>);

impl TextVault {
    /// The FTS5 expression for `query` in the word form of this table
    fn expression(&self, query: &str, escape: bool) -> String {
        let query = self.words.split(query);
        if escape {
            escape_fts5_query(&query)
        } else {
            query.into_owned()
        }
    }

    fn column_index(&self, column: &str) -> PyResult<usize> {
        self.columns
            .iter()
            .position(|c| c == column)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Column '{}' not found. Available columns: {:?}",
                    column, &self.columns
                ))
            })
    }

    /// The best `k` matches, each with what `fields` selects
    ///
    /// SQLite's bm25() is negative (more negative = more relevant); it is returned
    /// positive.
    fn ranked<T>(
        &self,
        expression: String,
        k: usize,
        fields: &str,
        width: usize,
        extract: impl Fn(&Row<'_>) -> rusqlite::Result<T>,
    ) -> Result<Vec<Hit<T>>, VaultError> {
        if expression.is_empty() {
            return Ok(Vec::new());
        }
        // FTS5 tables require using the table name directly for rowid, not aliases
        let sql = format!(
            "SELECT {table}.rowid, bm25({table}), {fields}{table}_values.value
             FROM {table}
             JOIN {table}_values ON {table}.value_ref = {table}_values.id
             WHERE {table} MATCH ?
             ORDER BY bm25({table})
             LIMIT ?",
            table = &self.table
        );
        self.read(|conn| {
            let mut stmt = conn.prepare_cached(&sql)?;
            let rows = stmt.query_map(params![expression, k as i64], |row| {
                Ok((row.get(0)?, -row.get::<_, f64>(1)?, extract(row)?, row.get(2 + width)?))
            })?;
            Ok(rows.collect::<Result<_, _>>()?)
        })
    }

    fn in_column(&self, expression: String, column: Option<&str>) -> PyResult<String> {
        match column {
            Some(column) if !expression.is_empty() => {
                self.column_index(column)?;
                Ok(format!("{column}:{expression}"))
            }
            _ => Ok(expression),
        }
    }

    /// Search documents using FTS5 with BM25 ranking
    ///
    /// Args:
    ///     query: FTS5 query string (supports standard FTS5 query syntax)
    ///     k: Maximum number of results to return (default: 10)
    ///     column: Optional column to search in (for multi-column vaults)
    ///     escape: If true, escape special FTS5 characters for safe literal matching (default: true)
    ///
    /// Returns:
    ///     List of (id, bm25_score, value) tuples, sorted by relevance (best first)
    pub fn search(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        column: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, PyObject)>> {
        let expression = self.in_column(self.expression(query, escape), column)?;
        let hits = py.allow_threads(|| self.ranked(expression, k, "", 0, |_| Ok(())))?;
        hits.into_iter()
            .map(|(id, score, (), value)| {
                Ok((id, score, self.values.unpack(py, ValueKey::Id(id), &value)?))
            })
            .collect()
    }

    /// The id of the best match of a literal query, without reading its value
    pub fn best_match(&self, query: &str) -> Result<Option<i64>, VaultError> {
        let query = self.expression(query, true);
        if query.is_empty() {
            return Ok(None);
        }
        let sql = format!(
            "SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}) LIMIT 1",
            table = &self.table
        );
        self.read(|conn| {
            Ok(conn
                .query_row(&sql, params![query], |row| row.get(0))
                .optional()?)
        })
    }

    /// Search and return documents with their text content
    ///
    /// Returns:
    ///     List of (id, bm25_score, texts, value) tuples
    pub fn search_with_text(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        column: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, PyObject, PyObject)>> {
        let expression = self.in_column(self.expression(query, escape), column)?;
        let width = self.columns.len();
        let fields: String = self
            .columns
            .iter()
            .map(|column| format!("{}.{column}, ", self.table))
            .collect();
        let hits = py.allow_threads(|| {
            self.ranked(expression, k, &fields, width, |row| {
                (0..width)
                    .map(|i| row.get(2 + i))
                    .collect::<Result<Vec<String>, _>>()
            })
        })?;
        hits.into_iter()
            .map(|(id, score, texts, value)| {
                let texts = self.texts_to_python(py, texts)?;
                Ok((id, score, texts, self.values.unpack(py, ValueKey::Id(id), &value)?))
            })
            .collect()
    }

    /// Search with highlighted snippets
    ///
    /// Returns search results with matching text snippets highlighted.
    ///
    /// Args:
    ///     query: FTS5 query string
    ///     k: Maximum number of results
    ///     snippet_column: Column to generate snippet from (default: first column)
    ///     snippet_tokens: Number of tokens around match (default: 10)
    ///     highlight_start: Highlight start marker (default: "**")
    ///     highlight_end: Highlight end marker (default: "**")
    ///     escape: If true, escape special FTS5 characters (default: true)
    ///
    /// Returns:
    ///     List of (id, bm25_score, snippet, value) tuples
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_snippets(
        &self,
        py: Python<'_>,
        query: &str,
        k: usize,
        snippet_column: Option<&str>,
        snippet_tokens: Option<i32>,
        highlight_start: Option<&str>,
        highlight_end: Option<&str>,
        escape: bool,
    ) -> PyResult<Vec<(i64, f64, String, PyObject)>> {
        let expression = self.expression(query, escape);
        if expression.is_empty() {
            return Ok(Vec::new());
        }
        let column = snippet_column.map_or(Ok(0), |column| self.column_index(column))?;
        let field = format!(
            "snippet({}, {column}, '{}', '{}', '...', {}), ",
            self.table,
            MARKS[0],
            MARKS[1],
            snippet_tokens.unwrap_or(10)
        );
        let hits = py.allow_threads(|| {
            self.ranked(expression, k, &field, 1, |row| row.get::<_, String>(2))
        })?;
        let marks = [
            highlight_start.unwrap_or("**"),
            highlight_end.unwrap_or("**"),
        ];
        hits.into_iter()
            .map(|(id, score, snippet, value)| {
                let value = self.values.unpack(py, ValueKey::Id(id), &value)?;
                Ok((id, score, self.words.join_snippet(snippet, marks), value))
            })
            .collect()
    }

    /// Count documents matching a query
    pub fn count_matches(&self, query: &str) -> Result<i64, VaultError> {
        let query = self.expression(query, false);
        let sql = format!("SELECT COUNT(*) FROM {} WHERE {} MATCH ?", &self.table, &self.table);
        self.read(|conn| Ok(conn.query_row(&sql, params![query], |row| row.get(0))?))
    }
}

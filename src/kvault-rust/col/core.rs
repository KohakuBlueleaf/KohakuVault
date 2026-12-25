//! Column catalog, connection ownership, and transactional publication.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use rusqlite::{params, Connection, OptionalExtension};

use super::{ColError, ColResult};
use crate::common::meta::MetaTable;
use crate::common::opening::{Gone, Opening, Steps, Wish, Writing, PATIENCE};
use crate::common::{Synchronous, VaultError};

pub(crate) const FORMAT_VERSION: i64 = 1;
pub(crate) const MAX_BLOCK_BYTES: usize = 512 << 20;
pub type ColumnInfo = (i64, String, usize, usize, usize);

#[derive(Clone)]
pub(crate) struct Meta {
    pub id: i64,
    pub elem_size: usize,
    pub length: usize,
    pub block_bytes: usize,
}

/// Which column is meant. One that was made in a batch and taken back with it is never
/// mistaken for a later one that got its number.
#[derive(Clone)]
pub struct ColumnId {
    pub(crate) number: i64,
    pub(crate) gone: Option<Gone>,
}

impl From<i64> for ColumnId {
    fn from(number: i64) -> Self {
        Self { number, gone: None }
    }
}

impl ColumnId {
    pub(crate) fn is_gone(&self) -> bool {
        self.gone
            .as_ref()
            .is_some_and(|gone| gone.load(Ordering::Acquire))
    }
}

pub(crate) fn meta(conn: &Connection, column: &ColumnId) -> ColResult<Meta> {
    if column.is_gone() {
        return Err(ColError::NotFound);
    }
    let id = column.number;
    let found = conn
        .query_row(
            "SELECT elem_size, length, block_bytes FROM kvault_col_columns WHERE col_id = ?1",
            [id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?, row.get::<_, i64>(2)?)),
        )
        .optional()?;

    let (elem_size, length, block_bytes) = found.ok_or(ColError::NotFound)?;
    if elem_size < 0
        || length < 0
        || block_bytes <= 0
        || elem_size as u64 > MAX_BLOCK_BYTES as u64
        || block_bytes as u64 > MAX_BLOCK_BYTES as u64
    {
        return Err(ColError::Corrupt("invalid column metadata".into()));
    }

    Ok(Meta {
        id,
        elem_size: elem_size as usize,
        length: usize::try_from(length).map_err(|_| ColError::Bounds)?,
        block_bytes: block_bytes as usize,
    })
}

pub(crate) fn range_count(start: usize, count: Option<usize>, length: usize) -> ColResult<usize> {
    if start > length {
        return Err(ColError::Bounds);
    }

    let count = count.unwrap_or(length - start);
    if count > length - start {
        return Err(ColError::Bounds);
    }

    Ok(count)
}

pub(crate) fn new_length(length: usize, count: usize) -> ColResult<usize> {
    length
        .checked_add(count)
        .filter(|&value| value <= i64::MAX as usize)
        .ok_or_else(|| ColError::Invalid("column length overflow".into()))
}

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS kvault_col_format (
                singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                version INTEGER NOT NULL
            );
            INSERT OR IGNORE INTO kvault_col_format VALUES (1, 1);
            CREATE TABLE IF NOT EXISTS kvault_col_columns (
                col_id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                dtype TEXT NOT NULL,
                elem_size INTEGER NOT NULL CHECK(elem_size >= 0),
                length INTEGER NOT NULL DEFAULT 0 CHECK(length >= 0),
                block_bytes INTEGER NOT NULL CHECK(block_bytes > 0)
            );
            CREATE TABLE IF NOT EXISTS kvault_col_blocks (
                block_id INTEGER PRIMARY KEY,
                col_id INTEGER NOT NULL REFERENCES kvault_col_columns(col_id) ON DELETE CASCADE,
                block_no INTEGER NOT NULL,
                first_row INTEGER NOT NULL,
                row_count INTEGER NOT NULL,
                used_bytes INTEGER NOT NULL,
                capacity_bytes INTEGER NOT NULL,
                row_capacity INTEGER NOT NULL,
                UNIQUE(col_id, block_no)
            );
            CREATE INDEX IF NOT EXISTS kvault_col_row_index
                ON kvault_col_blocks(col_id, first_row);
            CREATE TABLE IF NOT EXISTS kvault_col_data (
                block_id INTEGER PRIMARY KEY REFERENCES kvault_col_blocks(block_id) ON DELETE CASCADE,
                payload BLOB NOT NULL,
                offsets BLOB
            );";

pub(crate) struct Core {
    slot: Mutex<Option<Arc<Opening>>>,
    patience: Duration,
}

impl Core {
    pub(crate) fn open(path: &str, read_only: bool, synchronous: Synchronous) -> ColResult<Self> {
        if path.is_empty() || path.starts_with("file:") {
            return Err(ColError::Invalid(
                "use a filesystem path or :memory:, not a SQLite URI".into(),
            ));
        }
        if read_only && path == ":memory:" {
            return Err(ColError::Invalid(
                "an in-memory database cannot be opened read-only".into(),
            ));
        }
        let wish = Wish { synchronous, ..Wish::plain(read_only) };
        Self::of(Opening::join(path, wish)?, PATIENCE)
    }

    /// The columns of an opening.
    pub(crate) fn of(opening: Arc<Opening>, patience: Duration) -> ColResult<Self> {
        let exist = opening
            .peek(patience, |conn| Ok(MetaTable::has_tables(conn, &["kvault_col_format"])?))?;
        if !exist && !opening.is_read_only() {
            opening.write(patience, Steps::Several, |writing| -> ColResult<()> {
                Ok(writing.make(SCHEMA.to_string())?)
            })?;
        }
        let version: i64 = opening.peek(patience, |conn| {
            let sql = "SELECT version FROM kvault_col_format WHERE singleton = 1";
            Ok(conn.query_row(sql, [], |row| row.get(0))?)
        })?;
        if version != FORMAT_VERSION {
            return Err(ColError::Invalid(format!("unsupported column format version {version}")));
        }
        Ok(Self { slot: Mutex::new(Some(opening)), patience })
    }

    pub(crate) fn opening(&self) -> ColResult<Arc<Opening>> {
        self.slot.lock().clone().ok_or(ColError::Closed)
    }

    #[cfg(feature = "python")]
    pub(crate) fn patience(&self) -> Duration {
        self.patience
    }

    pub(crate) fn read<T>(
        &self,
        operation: impl FnOnce(&Connection) -> ColResult<T>,
    ) -> ColResult<T> {
        self.opening()?.read(self.patience, true, operation)
    }

    pub(crate) fn write<T>(
        &self,
        operation: impl FnOnce(&Writing<'_>) -> ColResult<T>,
    ) -> ColResult<T> {
        let opening = self.opening()?;
        if opening.is_read_only() {
            return Err(ColError::ReadOnly);
        }
        // The write reservation is taken before append positions are read.
        opening.write(self.patience, Steps::Several, operation)
    }

    pub(crate) fn create(
        &self,
        name: &str,
        dtype: &str,
        elem_size: usize,
        block_bytes: usize,
    ) -> ColResult<i64> {
        self.make(name, dtype, elem_size, block_bytes, |_| {
            Err(VaultError::Column(format!("there is a column {name:?} already")).into())
        })
    }

    /// The number of the column `name`, which is made if there is none.
    pub(crate) fn ensure(
        &self,
        name: &str,
        dtype: &str,
        elem_size: usize,
        block_bytes: usize,
    ) -> ColResult<i64> {
        match self.info(name) {
            Ok((id, ..)) => Ok(id),
            Err(ColError::NotFound) => self.make(name, dtype, elem_size, block_bytes, Ok),
            Err(error) => Err(error),
        }
    }

    /// Make a column. If somebody else has made it, `there` gets its number.
    fn make(
        &self,
        name: &str,
        dtype: &str,
        elem_size: usize,
        block_bytes: usize,
        there: impl FnOnce(i64) -> ColResult<i64>,
    ) -> ColResult<i64> {
        if name.is_empty()
            || dtype.is_empty()
            || block_bytes == 0
            || block_bytes > MAX_BLOCK_BYTES
            || elem_size > MAX_BLOCK_BYTES
        {
            return Err(ColError::Invalid("invalid column name, dtype, or block size".into()));
        }

        // Asked in the transaction that makes it, so that nobody comes between.
        self.write(|tx| {
            let sql = "SELECT col_id FROM kvault_col_columns WHERE name = ?1";
            if let Some(id) = tx.query_row(sql, [name], |row| row.get(0)).optional()? {
                return there(id);
            }
            tx.execute(
                "INSERT INTO kvault_col_columns(name, dtype, elem_size, block_bytes) VALUES (?1, ?2, ?3, ?4)",
                params![name, dtype, elem_size as i64, block_bytes as i64],
            )?;
            let id = tx.last_insert_rowid();
            tx.made_column(id);
            Ok(id)
        })
    }

    pub(crate) fn info(&self, name: &str) -> ColResult<ColumnInfo> {
        self.read(|conn| {
            let row: Option<(i64, String)> = conn
                .query_row(
                    "SELECT col_id, dtype FROM kvault_col_columns WHERE name = ?1",
                    [name],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let (id, dtype) = row.ok_or(ColError::NotFound)?;
            let meta = meta(conn, &id.into())?;
            Ok((id, dtype, meta.elem_size, meta.length, meta.block_bytes))
        })
    }

    /// The column `number`, as it is seen now.
    #[cfg(feature = "python")]
    pub(crate) fn column(&self, number: i64) -> ColResult<ColumnId> {
        Ok(ColumnId { number, gone: self.opening()?.column_of_batch(number) })
    }

    pub(crate) fn clear(&self, column: &ColumnId) -> ColResult<()> {
        self.write(|tx| {
            let id = meta(tx, column)?.id;
            tx.execute("DELETE FROM kvault_col_blocks WHERE col_id = ?1", [id])?;
            tx.execute("UPDATE kvault_col_columns SET length = 0 WHERE col_id = ?1", [id])?;
            Ok(())
        })
    }

    pub(crate) fn checkpoint(&self) -> ColResult<(i64, i64, i64)> {
        let opening = self.opening()?;
        if opening.is_read_only() {
            return Err(ColError::ReadOnly);
        }
        Ok(opening.outside_batches(self.patience, |conn| {
            Ok(conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })?)
        })?)
    }

    /// Let go of the file, which closes with its last table.
    pub(crate) fn close(&self) {
        let opening = self.slot.lock().take();
        drop(opening);
    }
}

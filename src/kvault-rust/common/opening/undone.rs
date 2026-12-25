//! What follows from a write once it is committed, or once it is taken back.
//!
//! Open tables, columns and buffers believe things about the file: that their table is
//! there, that their column has this number, that their rows are written. A batch that is
//! taken back undoes what they rest on. Each such belief is noted here with its write and
//! put right in one place, whatever kind of table it is of.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rusqlite::Connection;

use super::{Opening, Written};
use crate::common::VaultError;
use crate::kv::cache::{same_entry, Entry, Waiting};

/// Set once the column it belongs to was never made.
pub(crate) type Gone = Arc<AtomicBool>;
type Undo = Box<dyn FnOnce() + Send>;

#[derive(Default)]
pub(super) struct Notes {
    pub(super) written: Written,
    /// What waited for a key when it was written past the cache.
    overwritten: Vec<(Arc<Waiting>, Vec<u8>, Entry)>,
    /// Statements that made what outlives the batch.
    pub(super) made: Vec<String>,
    /// Columns that end with the batch, by their number.
    pub(super) columns: Vec<(i64, Gone)>,
    pub(super) undo: Vec<Undo>,
}

/// Where the notes stood when a nested batch began.
#[derive(Clone, Copy)]
pub(super) struct Mark {
    written: usize,
    overwritten: usize,
    made: usize,
    columns: usize,
    undo: usize,
}

impl Notes {
    pub(super) fn overwrite(&mut self, kv: &Arc<Waiting>, key: Vec<u8>, entry: Entry) {
        self.overwritten.push((Arc::clone(kv), key, entry));
    }

    pub(super) fn has_overwritten(&self, kv: &Arc<Waiting>, key: &[u8], entry: &Entry) -> bool {
        self.overwritten
            .iter()
            .any(|(other, k, e)| Arc::ptr_eq(other, kv) && k == key && same_entry(e, entry))
    }

    pub(super) fn append(&mut self, mut later: Self) {
        self.written.append(&mut later.written);
        self.overwritten.append(&mut later.overwritten);
        self.made.append(&mut later.made);
        self.columns.append(&mut later.columns);
        self.undo.append(&mut later.undo);
    }

    pub(super) fn mark(&self) -> Mark {
        Mark {
            written: self.written.len(),
            overwritten: self.overwritten.len(),
            made: self.made.len(),
            columns: self.columns.len(),
            undo: self.undo.len(),
        }
    }

    /// Take out what was noted since `mark`.
    pub(super) fn since(&mut self, mark: Mark) -> Self {
        Self {
            written: self.written.split_off(mark.written),
            overwritten: self.overwritten.split_off(mark.overwritten),
            made: self.made.split_off(mark.made),
            columns: self.columns.split_off(mark.columns),
            undo: self.undo.split_off(mark.undo),
        }
    }

    /// The writes are committed: drop what waited for the same keys.
    pub(super) fn settle(self) -> Written {
        for (kv, key, entry) in self.overwritten {
            kv.retire(&key, &entry);
        }
        self.written
    }

    /// The writes are taken back. Gives what is to be done once the connection is free.
    #[must_use]
    pub(super) fn taken_back(self) -> Actions {
        for (_, gone) in &self.columns {
            gone.store(true, Ordering::Release);
        }
        Actions(self.undo)
    }
}

/// What puts right the memory of open objects. It can run Python.
pub(super) struct Actions(Vec<Undo>);

impl Actions {
    pub(super) fn run(self) {
        for action in self.0.into_iter().rev() {
            action();
        }
    }
}

impl Opening {
    /// Whether something that open tables rest on is missing in the file.
    pub(super) fn owes(&self) -> bool {
        self.owing.load(Ordering::Acquire)
    }

    /// Have `made` made again with the next transaction.
    pub(super) fn owe(&self, made: Vec<String>) {
        if !made.is_empty() {
            let mut owed = self.owed.lock();
            owed.extend(made);
            self.owing.store(true, Ordering::Release);
        }
    }

    /// Make what is missing, in the open transaction of `conn`, and tell what was made: it
    /// is owed again if that transaction comes to nothing. What cannot be made stays owed.
    pub(super) fn make_owed(&self, conn: &Connection) -> Result<Vec<String>, VaultError> {
        if !self.owes() {
            return Ok(Vec::new());
        }
        let mut owed = self.owed.lock();
        let (mut made, mut left) = (Vec::new(), Vec::new());
        for sql in owed.iter() {
            match conn.execute_batch(sql) {
                Ok(()) => made.push(sql.clone()),
                // SQLite took back what was made before this one, too.
                Err(error) if conn.is_autocommit() => return Err(error.into()),
                Err(_) => left.push(sql.clone()),
            }
        }
        *owed = left;
        self.owing.store(!owed.is_empty(), Ordering::Release);
        Ok(made)
    }

    /// Make what is missing now, if the file lets that happen at once.
    pub(super) fn try_make_owed(&self, conn: &Connection) {
        if !self.owes() || conn.execute_batch("BEGIN IMMEDIATE").is_err() {
            return;
        }
        if let Ok(made) = self.make_owed(conn) {
            if conn.execute_batch("COMMIT").is_ok() {
                return;
            }
            self.owe(made);
        }
        if !conn.is_autocommit() {
            let _ = conn.execute_batch("ROLLBACK");
        }
    }

    /// Whether the column `id` was made in the open batch: what tells when it is gone.
    pub(crate) fn column_of_batch(&self, id: i64) -> Option<Gone> {
        if !self.in_batch() {
            return None;
        }
        let notes = self.notes.lock();
        let made = notes.columns.iter().rev().find(|(other, _)| *other == id);
        made.map(|(_, gone)| Arc::clone(gone))
    }
}

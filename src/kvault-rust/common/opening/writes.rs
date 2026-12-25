//! Writing, in a transaction of its own or in the open batch.

use std::cell::RefCell;
use std::ops::Deref;
use std::sync::Arc;
use std::time::Duration;

use rusqlite::Connection;

use super::gate::Entered;
use super::shared::{last_reason, Opening, Turn, Writer};
use super::undone::{Gone, Notes};
use crate::common::VaultError;
use crate::kv::cache::Waiting;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Steps {
    /// One statement, whole by itself.
    One,
    /// All of them or none.
    Several,
}

/// The connection for one write, and what is to happen when it is committed or undone.
pub(crate) struct Writing<'a> {
    conn: &'a Connection,
    notes: RefCell<Notes>,
}

impl<'a> Writing<'a> {
    fn new(conn: &'a Connection) -> Self {
        Self { conn, notes: Default::default() }
    }

    /// The row of `key` was written or deleted here: what waits for it now is outdated.
    pub(crate) fn wrote(&self, kv: &Arc<Waiting>, key: &[u8]) {
        let entry = kv
            .cache
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|cache| cache.map.get(key).cloned());
        if let Some(entry) = entry {
            self.notes.borrow_mut().overwrite(kv, key.to_vec(), entry);
        }
    }

    /// Everything that waits for `kv` now is outdated.
    pub(crate) fn wrote_all(&self, kv: &Arc<Waiting>) {
        let waiting = kv
            .cache
            .lock()
            .unwrap()
            .as_ref()
            .map(|cache| cache.map.clone());
        let mut notes = self.notes.borrow_mut();
        for (key, entry) in waiting.unwrap_or_default() {
            notes.overwrite(kv, key, entry);
        }
    }

    /// Create something, again if a batch that does so is taken back.
    pub(crate) fn make(&self, sql: String) -> rusqlite::Result<()> {
        self.conn.execute_batch(&sql)?;
        self.notes.borrow_mut().made.push(sql);
        Ok(())
    }

    /// The column `id` was made here.
    pub(crate) fn made_column(&self, id: i64) {
        self.notes.borrow_mut().columns.push((id, Gone::default()));
    }

    /// Run `action` if what is written here is taken back.
    pub(crate) fn when_undone(&self, action: Box<dyn FnOnce() + Send>) {
        self.notes.borrow_mut().undo.push(action);
    }
}

impl Deref for Writing<'_> {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        self.conn
    }
}

impl Opening {
    /// Write one statement, or several that belong together.
    pub(crate) fn write<T, E>(
        &self,
        patience: Duration,
        steps: Steps,
        operation: impl FnOnce(&Writing<'_>) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<VaultError>,
    {
        let turn = self.turn(patience)?;
        if self.is_read_only() {
            return Err(VaultError::ReadOnly(self.path.clone()).into());
        }
        match turn.entered {
            Some(Entered::InBatch) => self.write_in_batch(turn, steps, operation),
            _ => self.write_alone(turn, steps, operation),
        }
    }

    fn write_alone<T, E>(
        &self,
        turn: Turn<'_>,
        steps: Steps,
        operation: impl FnOnce(&Writing<'_>) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<VaultError>,
    {
        let conn = &turn.writer.conn;
        let several = steps == Steps::Several || self.owes();
        if several {
            conn.execute_batch("BEGIN IMMEDIATE")
                .map_err(VaultError::from)?;
        }
        let made = match self.make_owed(conn) {
            Ok(made) => made,
            Err(error) => {
                self.look_at_failure(conn);
                return Err(error.into());
            }
        };
        let writing = Writing::new(conn);
        let mut result = operation(&writing);
        let notes = writing.notes.into_inner();
        if several && result.is_ok() {
            if let Err(error) = conn.execute_batch("COMMIT") {
                result = Err(VaultError::from(error).into());
            }
        }
        if result.is_err() {
            self.look_at_failure(conn);
            if !conn.is_autocommit() {
                let _ = conn.execute_batch("ROLLBACK");
            }
            self.owe(made);
            let actions = notes.taken_back();
            drop(turn);
            actions.run();
            return result;
        }
        notes.settle();
        result
    }

    fn write_in_batch<T, E>(
        &self,
        mut turn: Turn<'_>,
        steps: Steps,
        operation: impl FnOnce(&Writing<'_>) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<VaultError>,
    {
        turn.check_batch()?;
        let Writer { conn, batch, .. } = &mut *turn.writer;
        if let Ok(made) = self.make_owed(conn) {
            self.notes.lock().made.extend(made);
        }
        let several = steps == Steps::Several;
        if several {
            conn.execute_batch("SAVEPOINT kv_step")
                .map_err(VaultError::from)?;
        }
        let writing = Writing::new(conn);
        let mut result = operation(&writing);
        let notes = writing.notes.into_inner();
        if several && result.is_ok() {
            if let Err(error) = conn.execute_batch("RELEASE kv_step") {
                result = Err(VaultError::from(error).into());
            }
        }
        if result.is_ok() {
            self.notes.lock().append(notes);
            return result;
        }

        self.look_at_failure(conn);
        // SQLite itself ends the transaction when the disk is full or gone.
        let reason = last_reason(conn);
        if several && !conn.is_autocommit() {
            let _ = conn.execute_batch("ROLLBACK TO kv_step; RELEASE kv_step");
        }
        if conn.is_autocommit() {
            if let Some(batch) = batch.as_mut() {
                batch.failed = Some(reason);
            }
        }
        let actions = notes.taken_back();
        drop(turn);
        actions.run();
        result
    }

    /// Run something that cannot be part of a transaction.
    pub(crate) fn outside_batches<T>(
        &self,
        patience: Duration,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        let turn = self.turn(patience)?;
        if turn.entered == Some(Entered::InBatch) {
            return Err(VaultError::Invalid("this cannot be done inside a batch".into()));
        }
        operation(&turn.writer.conn)
    }
}

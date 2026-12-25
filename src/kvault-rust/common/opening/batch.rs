//! Writes into several tables of one opening that are committed together.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use super::gate::Entered;
use super::{last_reason, Opening, Written};
use crate::common::{is_busy, VaultError};
use crate::kv::cache::{same_entry, Entry, Waiting};

/// The open batch of an opening.
pub(super) struct Batch {
    number: u64,
    // Where the notes stood when each nested batch began.
    marks: Vec<Mark>,
    /// Why nothing of the batch can be written any more.
    pub(super) failed: Option<String>,
}

impl Batch {
    pub(super) fn check(&self, path: &str) -> Result<(), VaultError> {
        match &self.failed {
            Some(reason) => Err(VaultError::BatchFailed(format!(
                "nothing of this batch was written to {path}: {reason}"
            ))),
            None => Ok(()),
        }
    }
}

#[derive(Clone, Copy)]
struct Mark {
    written: usize,
    overwritten: usize,
    made: usize,
    undo: usize,
}

type Undo = Box<dyn FnOnce() + Send>;

/// What follows from writes, once they are committed or taken back.
#[derive(Default)]
pub(super) struct Notes {
    pub(super) written: Written,
    overwritten: Vec<(Arc<Waiting>, Vec<u8>, Entry)>,
    pub(super) made: Vec<String>,
    pub(super) undo: Vec<Undo>,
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
        self.undo.append(&mut later.undo);
    }

    fn mark(&self) -> Mark {
        Mark {
            written: self.written.len(),
            overwritten: self.overwritten.len(),
            made: self.made.len(),
            undo: self.undo.len(),
        }
    }

    /// Take out what was noted since `mark`.
    fn since(&mut self, mark: Mark) -> Self {
        Self {
            written: self.written.split_off(mark.written),
            overwritten: self.overwritten.split_off(mark.overwritten),
            made: self.made.split_off(mark.made),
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

    /// The writes are taken back.
    pub(super) fn undo(self) {
        for action in self.undo.into_iter().rev() {
            action();
        }
    }
}

/// A batch, or one nested in it. Taken back when it is dropped before its end.
pub(crate) struct OpenBatch {
    opening: Arc<Opening>,
    number: u64,
    level: usize,
    ended: bool,
}

impl OpenBatch {
    /// Commit, or take back.
    pub(crate) fn end(mut self, commit: bool) -> Result<(), VaultError> {
        self.ended = true;
        self.opening.end_batch(self.number, self.level, commit)
    }
}

impl Drop for OpenBatch {
    fn drop(&mut self) {
        if !self.ended && self.opening.check_process().is_ok() {
            let _ = self.opening.end_batch(self.number, self.level, false);
        }
    }
}

impl Opening {
    /// Begin a batch for this thread and task. `who` names it to those who wait for it.
    ///
    /// With `flush` the rows that wait are written first, in a commit of their own.
    pub(crate) fn begin_batch(
        self: &Arc<Self>,
        patience: Duration,
        who: String,
        flush: bool,
    ) -> Result<OpenBatch, VaultError> {
        if self.is_read_only() {
            return Err(VaultError::ReadOnly(self.path.clone()));
        }
        if self.group_now().is_some() {
            return Err(VaultError::Invalid(
                "rows that wait are being put together here; end that before a batch".into(),
            ));
        }
        let mut turn = self.turn(patience)?;
        if turn.entered == Some(Entered::InBatch) {
            turn.check_batch()?;
            let mark = self.notes.lock().mark();
            let writer = &mut *turn.writer;
            let Some(batch) = writer.batch.as_mut() else {
                return Err(VaultError::Invalid("the batch has ended".into()));
            };
            let level = batch.marks.len() + 1;
            writer
                .conn
                .execute_batch(&format!("SAVEPOINT kv_batch_{level}"))?;
            batch.marks.push(mark);
            let number = batch.number;
            return Ok(OpenBatch { opening: Arc::clone(self), number, level, ended: false });
        }

        let waiting = if flush { self.kvs() } else { Vec::new() };
        let flushed = self.flush_in_turn(&turn, &waiting, false);
        let (_, written) = flushed.map_err(|error| match error {
            VaultError::Sqlite(error) => self.busy_elsewhere(error, patience),
            other => other,
        })?;
        if let Err(error) = turn.writer.conn.execute_batch("BEGIN IMMEDIATE") {
            self.look_at_failure(&turn.writer.conn);
            drop(turn);
            self.tell(written);
            return Err(self.busy_elsewhere(error, patience));
        }
        let number = self.numbers.fetch_add(1, Ordering::Relaxed);
        turn.writer.batch = Some(Batch { number, marks: Vec::new(), failed: None });
        turn.entered = None;
        self.gate.hold(who);
        drop(turn);
        self.tell(written);
        Ok(OpenBatch { opening: Arc::clone(self), number, level: 0, ended: false })
    }

    fn busy_elsewhere(&self, error: rusqlite::Error, patience: Duration) -> VaultError {
        if !is_busy(&error) {
            return error.into();
        }
        VaultError::BusyElsewhere(format!(
            "{} is busy: database is locked by another program, or by another opening of the \
             file in this one, which did not let go within {} seconds",
            self.path,
            patience.as_secs_f64()
        ))
    }

    fn end_batch(&self, number: u64, level: usize, commit: bool) -> Result<(), VaultError> {
        self.check_process()?;
        // Waits for an operation of the batch that is still running.
        let mut guard = self.writer.lock();
        let writer = &mut *guard;
        let conn = &writer.conn;
        let Some(batch) = writer.batch.as_mut().filter(|batch| batch.number == number) else {
            return Ok(());
        };

        if level > 0 {
            let Some(mark) = batch.marks.get(level - 1).copied() else {
                return Ok(());
            };
            batch.marks.truncate(level - 1);
            let mut result = batch.check(&self.path);
            if commit && result.is_ok() {
                match conn.execute_batch(&format!("RELEASE kv_batch_{level}")) {
                    Ok(()) => return Ok(()),
                    Err(error) => result = Err(error.into()),
                }
            }
            let taken_back = self.notes.lock().since(mark);
            if !conn.is_autocommit() {
                let _ = conn.execute_batch(&format!(
                    "ROLLBACK TO kv_batch_{level}; RELEASE kv_batch_{level}"
                ));
                self.make_again(conn, &taken_back.made, true);
            }
            drop(guard);
            taken_back.undo();
            return if commit { result } else { Ok(()) };
        }

        let failed = batch.check(&self.path);
        writer.batch = None;
        let notes = std::mem::take(&mut *self.notes.lock());
        let mut result = if commit { failed } else { Ok(()) };
        let mut committed = false;
        if commit && result.is_ok() {
            match conn.execute_batch("COMMIT") {
                Ok(()) => committed = true,
                Err(error) => {
                    self.look_at_failure(conn);
                    result = Err(if is_busy(&error) {
                        self.busy_elsewhere(error, writer.patience)
                    } else {
                        VaultError::BatchFailed(format!(
                            "nothing of this batch was written to {}: {}",
                            self.path,
                            last_reason(conn)
                        ))
                    });
                }
            }
        }
        if committed {
            let written = notes.settle();
            self.gate.let_go();
            drop(guard);
            self.tell(written);
            return Ok(());
        }
        if !conn.is_autocommit() {
            let _ = conn.execute_batch("ROLLBACK");
        }
        self.make_again(conn, &notes.made, false);
        self.gate.let_go();
        drop(guard);
        notes.undo();
        result
    }

    /// Tables that were first opened inside a batch outlive it, whatever becomes of it.
    fn make_again(&self, conn: &rusqlite::Connection, made: &[String], in_batch: bool) {
        for sql in made {
            if conn.execute_batch(sql).is_ok() && in_batch {
                self.notes.lock().made.push(sql.clone());
            }
        }
    }
}

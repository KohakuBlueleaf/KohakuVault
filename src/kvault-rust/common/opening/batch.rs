//! Writes into several tables of one opening that are committed together.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use super::gate::Entered;
use super::undone::Mark;
use super::{last_reason, Opening, Written};
use crate::common::{is_busy, VaultError};

/// The open batch of an opening.
pub(super) struct Batch {
    number: u64,
    // Where the notes stood when each nested batch began.
    marks: Vec<Mark>,
    /// Keys whose rows waited and were committed right before the batch.
    before: Written,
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
    /// With `flush` the rows that wait are written first, in a commit of their own; those
    /// that the file refuses go on waiting.
    pub(crate) fn begin_batch(
        self: &Arc<Self>,
        patience: Duration,
        who: String,
        flush: bool,
    ) -> Result<OpenBatch, VaultError> {
        if self.is_read_only() {
            return Err(VaultError::ReadOnly(self.path.clone()));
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
        let before = flushed
            .map_err(|error| match error {
                VaultError::Sqlite(error) => self.busy_elsewhere(error, patience),
                other => other,
            })?
            .written;
        let conn = &turn.writer.conn;
        let begun = conn
            .execute_batch("BEGIN IMMEDIATE")
            .map_err(|error| self.busy_elsewhere(error, patience))
            .and_then(|()| self.make_owed(conn));
        let made = match begun {
            Ok(made) => made,
            Err(error) => {
                self.look_at_failure(conn);
                drop(turn);
                self.tell(before);
                return Err(error);
            }
        };
        self.notes.lock().made.extend(made);
        let number = self.numbers.fetch_add(1, Ordering::Relaxed);
        turn.writer.batch = Some(Batch { number, marks: Vec::new(), before, failed: None });
        turn.entered = None;
        self.gate.hold(who);
        drop(turn);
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
            let mut taken_back = self.notes.lock().since(mark);
            self.owe(std::mem::take(&mut taken_back.made));
            if !conn.is_autocommit() {
                let _ = conn.execute_batch(&format!(
                    "ROLLBACK TO kv_batch_{level}; RELEASE kv_batch_{level}"
                ));
                if let Ok(made) = self.make_owed(conn) {
                    self.notes.lock().made.extend(made);
                }
            }
            let actions = taken_back.taken_back();
            drop(guard);
            actions.run();
            return if commit { result } else { Ok(()) };
        }

        let failed = batch.check(&self.path);
        let before = std::mem::take(&mut batch.before);
        writer.batch = None;
        let mut notes = std::mem::take(&mut *self.notes.lock());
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
            self.tell(before);
            self.tell(written);
            return Ok(());
        }
        if !conn.is_autocommit() {
            let _ = conn.execute_batch("ROLLBACK");
        }
        self.owe(std::mem::take(&mut notes.made));
        let actions = notes.taken_back();
        // Whoever has the file locked now is not waited for a second time.
        writer.patience = Duration::ZERO;
        let _ = conn.busy_timeout(writer.patience);
        self.try_make_owed(conn);
        drop(guard);
        actions.run();
        self.gate.let_go();
        self.tell(before);
        result
    }
}

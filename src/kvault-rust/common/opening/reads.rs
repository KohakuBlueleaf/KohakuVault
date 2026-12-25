//! Reading what is committed, on a reader or on the writer connection.

use std::time::Duration;

use rusqlite::Connection;

use super::fork::Work;
use super::gate::Entered;
use super::shared::Opening;
use crate::common::read_pool::NoReader;
use crate::common::VaultError;

impl Opening {
    /// Read what is committed; within a batch also what the batch wrote. With `snapshot`
    /// several statements see the same state.
    pub(crate) fn read<T, E>(
        &self,
        patience: Duration,
        snapshot: bool,
        operation: impl FnOnce(&Connection) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<VaultError> + From<rusqlite::Error>,
    {
        self.check_process()?;
        self.make_owed_for_readers();
        if !self.in_batch() {
            if let Some(readers) = self.readers.as_ref() {
                let _work = Work::new();
                match readers.take() {
                    Ok(reader) => {
                        let (result, lost) = readers.run(reader, snapshot, operation);
                        if lost {
                            self.let_nobody_join();
                        }
                        return result;
                    }
                    Err(NoReader::Failed(error)) => return Err(error.into()),
                    // The writer still has the file that this opening is about.
                    Err(NoReader::OtherFile) => self.let_nobody_join(),
                }
            }
        }

        let turn = self.turn(patience)?;
        let conn = &turn.writer.conn;
        if turn.entered == Some(Entered::InBatch) || !snapshot {
            return operation(conn);
        }
        conn.execute_batch("BEGIN DEFERRED")?;
        let result = operation(conn);
        if !conn.is_autocommit() {
            conn.execute_batch("ROLLBACK")?;
        }
        result
    }

    /// Make what is missing before somebody reads it, unless the file is in use.
    fn make_owed_for_readers(&self) {
        if !self.owes() || self.is_read_only() || self.gate.is_batch_thread() {
            return;
        }
        let work = Work::new();
        if let Some(entered) = self.gate.try_enter() {
            if let Ok(turn) = self.take_writer(entered, Duration::ZERO, work) {
                self.try_make_owed(&turn.writer.conn);
            }
        }
    }

    /// Look something up on the writer connection if it is free, else on a reader.
    pub(crate) fn peek<T>(
        &self,
        patience: Duration,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.check_process()?;
        let work = Work::new();
        match self.gate.try_enter() {
            Some(entered) => operation(&self.take_writer(entered, patience, work)?.writer.conn),
            None => {
                drop(work);
                self.read(patience, false, operation)
            }
        }
    }
}

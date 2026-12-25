//! Rows that wait in memory, written for all tables with one commit.

use std::sync::{Arc, Weak};
use std::time::Duration;

use rusqlite::{ffi, Connection};

use super::gate::Entered;
use super::shared::{Opening, Turn};
use crate::common::VaultError;
use crate::kv::cache::{Entry, FlushBatch, KvCache, Waiting};

type Batches<'a> = Vec<(&'a Arc<Waiting>, Arc<FlushBatch>)>;

/// What a flush wrote.
#[derive(Default)]
pub(crate) struct Flushed {
    count: usize,
    /// How many tables had rows waiting.
    tables: usize,
    /// Tables whose rows go on waiting, and why.
    refused: Vec<(Arc<str>, VaultError)>,
}

impl Flushed {
    /// How many entries were written; an error when any table was refused.
    pub(crate) fn all(self) -> Result<usize, VaultError> {
        let names: Vec<_> = self.refused.iter().map(|(table, _)| &**table).collect();
        let names = names.join(", ");
        match self.refused.into_iter().next() {
            Some((_, error)) if self.tables == 1 => Err(error),
            Some((_, error)) => Err(error.about(&format!(
                "what waits for {names} could not be written and goes on waiting, all other \
                 rows are written"
            ))),
            None => Ok(self.count),
        }
    }

    /// An error when `table` was refused.
    pub(crate) fn of(self, table: &str) -> Result<usize, VaultError> {
        match self.refused.iter().any(|(other, _)| **other == *table) {
            true => self.all(),
            false => Ok(self.count),
        }
    }
}

/// Whether `error` says something about the table that was written, and nothing about the
/// file.
fn is_of_one_table(error: &VaultError) -> bool {
    let VaultError::Sqlite(error) = error else {
        return false;
    };
    let code = error.sqlite_error().map(|error| error.extended_code & 0xff);
    matches!(
        code,
        Some(
            ffi::SQLITE_ERROR
                | ffi::SQLITE_CONSTRAINT
                | ffi::SQLITE_CORRUPT
                | ffi::SQLITE_MISMATCH
                | ffi::SQLITE_TOOBIG
        )
    )
}

fn finish_flushes(batches: Batches<'_>, committed: bool) {
    for (kv, batch) in batches {
        let retired = kv
            .cache
            .lock()
            .unwrap()
            .as_mut()
            .and_then(|cache| cache.finish_flush(committed));
        drop(retired);
        drop(batch);
    }
}

impl Opening {
    /// Let `waiting` be flushed together with the other tables of this file.
    pub(crate) fn add_kv(&self, waiting: &Arc<Waiting>) {
        let mut kvs = self.kvs.lock();
        kvs.retain(|kv| kv.strong_count() > 0);
        kvs.push(Arc::downgrade(waiting));
    }

    /// The kv tables in use, in the order in which they were opened.
    pub(crate) fn kvs(&self) -> Vec<Arc<Waiting>> {
        self.kvs.lock().iter().filter_map(Weak::upgrade).collect()
    }

    /// Write what waits in `kvs` with one commit.
    ///
    /// When the file refuses it everything goes on waiting. When it refuses the rows of
    /// single tables, only these do. A locked table is left out, or with `required` an
    /// error.
    pub(crate) fn flush(
        &self,
        patience: Duration,
        kvs: &[Arc<Waiting>],
        required: bool,
    ) -> Result<Flushed, VaultError> {
        if kvs.iter().all(|kv| kv.is_empty()) {
            return Ok(Flushed::default());
        }
        let turn = self.turn(patience)?;
        if turn.entered == Some(Entered::InBatch) {
            // What waits here came from other threads; they are not part of this batch.
            if required {
                return Err(VaultError::Cache(
                    "rows of other threads wait here; end the batch first".into(),
                ));
            }
            return Ok(Flushed::default());
        }
        self.flush_in_turn(&turn, kvs, required)
    }

    pub(super) fn flush_in_turn(
        &self,
        turn: &Turn<'_>,
        kvs: &[Arc<Waiting>],
        required: bool,
    ) -> Result<Flushed, VaultError> {
        let mut batches: Batches<'_> = Vec::new();
        {
            // All at once: what a thread put into one table and then into another is
            // never written without the first.
            let mut caches: Vec<_> = kvs
                .iter()
                .map(|kv| (kv, kv.cache.lock().unwrap()))
                .collect();
            let waits = |cache: &Option<KvCache>| cache.as_ref().is_some_and(|c| !c.is_empty());
            if required
                && caches
                    .iter()
                    .any(|(kv, cache)| kv.is_locked() && waits(cache))
            {
                return Err(VaultError::Cache("cannot flush a locked nonempty cache".into()));
            }
            for (kv, cache) in &mut caches {
                if kv.is_locked() {
                    continue;
                }
                if let Some(batch) = cache.as_mut().and_then(KvCache::begin_flush) {
                    batches.push((*kv, batch));
                }
            }
        }

        let conn = &turn.writer.conn;
        let mut flushed = Flushed { tables: batches.len(), ..Default::default() };
        while !batches.is_empty() {
            let Err((place, error)) = self.commit_waiting(conn, &batches) else {
                break;
            };
            let alone = place.filter(|_| !conn.is_autocommit() && is_of_one_table(&error));
            self.look_at_failure(conn);
            if !conn.is_autocommit() {
                let _ = conn.execute_batch("ROLLBACK");
            }
            let Some(place) = alone else {
                finish_flushes(batches, false);
                return Err(error);
            };
            let refused = batches.remove(place);
            flushed.refused.push((Arc::clone(&refused.0.table), error));
            finish_flushes(vec![refused], false);
        }

        flushed.count = batches.iter().map(|(_, batch)| batch.map.len()).sum();
        // SQL has committed before readers stop seeing the rows.
        finish_flushes(batches, true);
        Ok(flushed)
    }

    /// One transaction for all of `batches`. A failure says in which of them it was, if in
    /// one.
    fn commit_waiting(
        &self,
        conn: &Connection,
        batches: &Batches<'_>,
    ) -> Result<(), (Option<usize>, VaultError)> {
        conn.execute_batch("BEGIN IMMEDIATE")
            .map_err(|error| (None, error.into()))?;
        let made = self.make_owed(conn).map_err(|error| (None, error))?;
        let written = batches
            .iter()
            .enumerate()
            .try_for_each(|(place, (kv, batch))| {
                let written = batch.write(conn, &kv.table);
                written.map_err(|error| (Some(place), error.into()))
            });
        let committed = written.and_then(|()| {
            conn.execute_batch("COMMIT")
                .map_err(|error| (None, error.into()))
        });
        if committed.is_err() {
            self.owe(made);
        }
        committed
    }

    /// Whether `entry` waits for `key` although the open batch has written that key since.
    pub(crate) fn is_overwritten(&self, kv: &Arc<Waiting>, key: &[u8], entry: &Entry) -> bool {
        self.notes.lock().has_overwritten(kv, key, entry)
    }
}

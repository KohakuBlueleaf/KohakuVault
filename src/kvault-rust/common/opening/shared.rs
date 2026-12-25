//! The connections of an opening, and the turn of the writer.

use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Weak;
use std::time::Duration;

use parking_lot::{Mutex, MutexGuard};
use rusqlite::Connection;

use super::batch::Batch;
use super::fork::Work;
use super::gate::{Entered, Gate};
use super::identity::{file_key, FileKey};
use super::registry::{self, names_a_file};
use super::undone::Notes;
use super::wish::{Mode, Sizes, Wish, PATIENCE};
use crate::common::read_pool::{close_untouched, last_code, out_of_reach, ReadPool};
use crate::common::{open_readonly_connection, open_writer, reader_pool, Synchronous, VaultError};
use crate::kv::cache::Waiting;

const STATEMENTS_KEPT: usize = 128;
pub(super) struct Writer {
    pub(super) conn: Connection,
    sizes: Sizes,
    synchronous: Synchronous,
    pub(super) patience: Duration,
    pub(super) batch: Option<Batch>,
}

pub(crate) struct Opening {
    pub(super) path: String,
    process: u32,
    mode: Mode,
    pub(super) gate: Gate,
    // Not dropped in a forked process, which closes them in its own time or never.
    pub(super) writer: ManuallyDrop<Mutex<Writer>>,
    pub(super) readers: ManuallyDrop<Option<ReadPool>>,
    wanted: Mutex<(Sizes, Synchronous)>,
    /// What the open batch did so far.
    pub(super) notes: Mutex<Notes>,
    /// Statements that make what open tables rest on and the file does not have.
    pub(super) owed: Mutex<Vec<String>>,
    pub(super) owing: AtomicBool,
    pub(super) kvs: Mutex<Vec<Weak<Waiting>>>,
    /// How many batches were begun.
    pub(super) batches: AtomicU64,
    /// Nobody joins any more, because the file could not be reached.
    lost: AtomicBool,
    no_checkpoint: AtomicBool,
}

impl Opening {
    /// Open `path` for one owner that shares it by itself.
    pub(super) fn open(path: &str, wish: Wish) -> Result<Self, VaultError> {
        let Sizes { cache_kb, mmap_size, .. } = wish.sizes;
        let conn = match wish.mode {
            Mode::Read => open_readonly_connection(path, mmap_size, cache_kb)?,
            mode => {
                let folder = Path::new(path).parent().filter(|_| names_a_file(path));
                let missing =
                    folder.is_some_and(|folder| !folder.as_os_str().is_empty() && !folder.exists());
                if missing && !wish.make_folders {
                    let code = rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CANTOPEN);
                    let message = format!("unable to open database file: {path}");
                    return Err(rusqlite::Error::SqliteFailure(code, Some(message)).into());
                }
                open_writer(
                    path,
                    mode == Mode::Write,
                    wish.page_size,
                    mmap_size,
                    cache_kb,
                    wish.synchronous,
                )?
            }
        };
        conn.set_prepared_statement_cache_capacity(STATEMENTS_KEPT);
        conn.pragma_update(None, "foreign_keys", true)?;

        let readers = reader_pool(path).map(|pool| {
            let Sizes { reader_cache_kb, reader_mmap_size, reader_idle_limit, .. } = wish.sizes;
            pool.configured(reader_cache_kb, reader_mmap_size, reader_idle_limit)
                .of_file(file_key(Path::new(path)))
        });
        let Wish { sizes, synchronous, .. } = wish;
        let writer = Writer { conn, sizes, synchronous, patience: PATIENCE, batch: None };
        Ok(Self {
            path: path.to_string(),
            process: std::process::id(),
            mode: wish.mode,
            gate: Gate::default(),
            writer: ManuallyDrop::new(Mutex::new(writer)),
            readers: ManuallyDrop::new(readers),
            wanted: Mutex::new((sizes, synchronous)),
            notes: Mutex::new(Notes::default()),
            owed: Mutex::new(Vec::new()),
            owing: AtomicBool::new(false),
            kvs: Mutex::new(Vec::new()),
            batches: AtomicU64::new(0),
            lost: AtomicBool::new(false),
            no_checkpoint: AtomicBool::new(false),
        })
    }

    pub(crate) fn is_read_only(&self) -> bool {
        self.mode == Mode::Read
    }

    /// Give this opening at least the memory of `sizes`; the writer takes it over with
    /// its next turn.
    pub(crate) fn grow(&self, sizes: Sizes) {
        let mut wanted = self.wanted.lock();
        let largest = wanted.0.largest(sizes);
        wanted.0 = largest;
        if let Some(readers) = self.readers.as_ref() {
            readers.grow(
                largest.reader_cache_kb,
                largest.reader_mmap_size,
                largest.reader_idle_limit,
            );
        }
    }

    /// Have every commit from now on be at least as safe as `synchronous` says.
    pub(crate) fn sync_at_least(&self, synchronous: Synchronous) {
        let mut wanted = self.wanted.lock();
        wanted.1 = wanted.1.max(synchronous);
    }

    /// How safe commits are.
    #[cfg(feature = "python")]
    pub(crate) fn synchronous(&self) -> Synchronous {
        self.wanted.lock().1
    }

    pub(crate) fn reader_stats(&self) -> (usize, i64) {
        let _work = Work::new();
        self.readers.as_ref().map_or((0, 0), ReadPool::stats)
    }

    /// Close without the final checkpoint, for a drive that is gone.
    pub(crate) fn skip_checkpoint(&self) {
        self.no_checkpoint.store(true, Ordering::Relaxed);
    }

    /// Whether what this thread and task do now belongs to an open batch.
    pub(crate) fn in_batch(&self) -> bool {
        self.gate.in_batch()
    }

    /// Whether another thread or task has a batch open.
    pub(crate) fn has_batch_elsewhere(&self) -> bool {
        self.gate.has_batch() && !self.gate.in_batch()
    }

    /// An error in a process that was forked from the one that opened the file.
    pub(crate) fn check_process(&self) -> Result<(), VaultError> {
        if cfg!(unix) && std::process::id() != self.process {
            return Err(VaultError::OtherProcess(format!(
                "a batch on {} was begun by process {} before this one was forked from it, and \
                 ends there. Begin another one here",
                self.path, self.process
            )));
        }
        Ok(())
    }

    /// The file behind this opening, whatever its path looked like.
    pub(super) fn file(&self) -> Option<FileKey> {
        let writer = self.writer.lock();
        let path = writer.conn.path().filter(|path| !path.is_empty())?;
        file_key(Path::new(path))
    }

    /// In a process that was forked: close the connections that came with it, if nobody
    /// had the turn at that moment. The file is not touched.
    pub(super) fn close_inherited(&self) -> bool {
        if !self.gate.is_free() || !self.readers.as_ref().is_none_or(ReadPool::close_inherited) {
            return false;
        }
        let Some(mut writer) = self.writer.try_lock() else {
            return false;
        };
        let Ok(nothing) = Connection::open_in_memory() else {
            return false;
        };
        close_untouched(std::mem::replace(&mut writer.conn, nothing))
    }

    /// Wait for the writer connection.
    pub(super) fn turn(&self, patience: Duration) -> Result<Turn<'_>, VaultError> {
        self.check_process()?;
        let work = Work::new();
        if let Some(entered) = self.gate.try_enter() {
            return self.take_writer(entered, patience, work);
        }
        // Waiting is no work.
        drop(work);
        let (entered, work) = self.gate.enter(&self.path, patience)?;
        self.take_writer(entered, patience, work)
    }

    pub(super) fn take_writer(
        &self,
        entered: Entered,
        patience: Duration,
        work: Work,
    ) -> Result<Turn<'_>, VaultError> {
        let mut turn =
            Turn { opening: self, entered: Some(entered), writer: self.writer.lock(), _work: work };
        let (wanted, synchronous) = *self.wanted.lock();
        let writer = &mut *turn.writer;
        if writer.sizes != wanted {
            writer
                .conn
                .pragma_update(None, "cache_size", -wanted.cache_kb)?;
            writer
                .conn
                .pragma_update(None, "mmap_size", wanted.mmap_size)?;
            writer.sizes = wanted;
        }
        if writer.synchronous != synchronous && writer.conn.is_autocommit() {
            synchronous.set_on(&writer.conn)?;
            writer.synchronous = synchronous;
        }
        if writer.patience != patience {
            writer.conn.busy_timeout(patience)?;
            writer.patience = patience;
        }
        Ok(turn)
    }

    /// Say who is about to stream a value in, so that others wait only while it comes.
    pub(crate) fn announce_stream(&self, who: String) {
        self.gate.announce_stream(who);
    }

    pub(crate) fn stream_moved(&self) {
        self.gate.stream_moved();
    }

    /// After the commit of a batch: a table that joined while it was open can have asked
    /// for more than that commit gave, and a transaction keeps what it began with.
    pub(super) fn sync_batch(&self, writer: &mut Writer) {
        let synchronous = self.wanted.lock().1;
        if writer.synchronous == synchronous || synchronous.set_on(&writer.conn).is_err() {
            return;
        }
        writer.synchronous = synchronous;
        // Whatever is committed next has all that came before synced as well.
        let conn = &writer.conn;
        let again = conn.execute_batch("BEGIN IMMEDIATE").and_then(|()| {
            let version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
            conn.execute_batch(&format!("PRAGMA user_version = {version}; COMMIT"))
        });
        if again.is_err() && !conn.is_autocommit() {
            let _ = conn.execute_batch("ROLLBACK");
        }
    }

    pub(super) fn look_at_failure(&self, conn: &Connection) {
        if out_of_reach(conn) {
            self.let_nobody_join();
        }
    }

    pub(super) fn let_nobody_join(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub(super) fn may_be_joined(&self) -> bool {
        !self.lost.load(Ordering::Acquire)
    }
}

impl Drop for Opening {
    fn drop(&mut self) {
        // What a fork has copied belongs to the parent.
        if self.check_process().is_err() {
            return;
        }
        let _work = Work::new();
        // Taken exactly once, here.
        let (readers, writer) = unsafe {
            (ManuallyDrop::take(&mut self.readers), ManuallyDrop::take(&mut self.writer))
        };
        drop(readers);
        let writer = writer.into_inner();
        if !self.is_read_only() && !self.no_checkpoint.load(Ordering::Relaxed) {
            let _ = writer.conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE)");
        }
        drop(writer);
        registry::forget(self);
    }
}

/// The writer connection, for as long as this thread has the turn.
pub(super) struct Turn<'a> {
    opening: &'a Opening,
    // `None` once a batch keeps the turn.
    pub(super) entered: Option<Entered>,
    pub(super) writer: MutexGuard<'a, Writer>,
    _work: Work,
}

impl Turn<'_> {
    /// An error if the open batch cannot be written any more.
    pub(super) fn check_batch(&mut self) -> Result<(), VaultError> {
        let Writer { conn, batch, .. } = &mut *self.writer;
        let ended = conn.is_autocommit();
        let Some(batch) = batch.as_mut() else {
            return Ok(());
        };
        if ended && batch.failed.is_none() {
            batch.failed = Some("SQLite ended its transaction".into());
        }
        batch.check(&self.opening.path)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        if let Some(entered) = self.entered.take() {
            self.opening.gate.leave(entered);
        }
    }
}

/// What SQLite says about the last failure on `conn`.
pub(super) fn last_reason(conn: &Connection) -> String {
    match last_code(conn) {
        rusqlite::ffi::SQLITE_OK | rusqlite::ffi::SQLITE_ROW | rusqlite::ffi::SQLITE_DONE => {
            "SQLite ended its transaction".into()
        }
        // The caller has the connection to itself, and the text is copied at once.
        _ => unsafe { CStr::from_ptr(rusqlite::ffi::sqlite3_errmsg(conn.handle())) }
            .to_string_lossy()
            .into_owned(),
    }
}

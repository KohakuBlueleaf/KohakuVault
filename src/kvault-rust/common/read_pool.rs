//! Short-lived read snapshots on independent SQLite connections.

use parking_lot::Mutex;
use rusqlite::{ffi, Connection, OpenFlags};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use super::opening::{file_key, FileKey};

const STATEMENTS_KEPT: usize = 64;

struct State {
    open: bool,
    // Each with the number of the settings it was given.
    idle: Vec<(Connection, u64)>,
    cache_kb: i64,
    mmap_size: u64,
    idle_limit: usize,
    settings: u64,
}

/// Retain a small number of idle readers without serializing active reads.
pub struct ReadPool {
    path: String,
    file: Option<FileKey>,
    state: Mutex<State>,
    /// Readers that are being opened or used.
    lent: AtomicUsize,
}

/// A reader that was handed out, with the number of its settings.
pub(crate) struct Reader<'a> {
    conn: Connection,
    settings: u64,
    _lent: Lent<'a>,
}

struct Lent<'a>(&'a AtomicUsize);

impl<'a> Lent<'a> {
    fn new(count: &'a AtomicUsize) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(count)
    }
}

impl Drop for Lent<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Why a reader could not be had.
pub(crate) enum NoReader {
    /// The path no longer leads to the file this pool belongs to.
    OtherFile,
    Failed(rusqlite::Error),
}

impl From<rusqlite::Error> for NoReader {
    fn from(error: rusqlite::Error) -> Self {
        Self::Failed(error)
    }
}

impl ReadPool {
    pub fn new(path: String, cache_kb: i64) -> Self {
        let state = State {
            open: true,
            idle: Vec::new(),
            cache_kb,
            mmap_size: 0,
            idle_limit: 8,
            settings: 0,
        };
        Self { path, file: None, state: Mutex::new(state), lent: AtomicUsize::new(0) }
    }

    pub fn configured(mut self, cache_kb: i64, mmap_size: u64, idle_limit: usize) -> Self {
        let state = self.state.get_mut();
        state.cache_kb = cache_kb;
        state.mmap_size = mmap_size;
        state.idle_limit = idle_limit;
        self
    }

    /// Hand out no reader of another file that takes the place of `file` at this path.
    pub(crate) fn of_file(mut self, file: Option<FileKey>) -> Self {
        self.file = file;
        self
    }

    /// Raise the settings to what is asked for here; nothing gets smaller.
    pub(crate) fn grow(&self, cache_kb: i64, mmap_size: u64, idle_limit: usize) {
        let mut state = self.state.lock();
        if cache_kb > state.cache_kb || mmap_size > state.mmap_size {
            state.cache_kb = state.cache_kb.max(cache_kb);
            state.mmap_size = state.mmap_size.max(mmap_size);
            state.settings += 1;
        }
        state.idle_limit = state.idle_limit.max(idle_limit);
    }

    pub fn read<T, E>(&self, operation: impl FnOnce(&Connection) -> Result<T, E>) -> Result<T, E>
    where
        E: From<rusqlite::Error>,
    {
        self.lease(true, operation)
    }

    /// A single SELECT already owns its SQLite snapshot until its statement ends.
    pub fn query<T, E>(&self, operation: impl FnOnce(&Connection) -> Result<T, E>) -> Result<T, E>
    where
        E: From<rusqlite::Error>,
    {
        self.lease(false, operation)
    }

    fn lease<T, E>(
        &self,
        snapshot: bool,
        operation: impl FnOnce(&Connection) -> Result<T, E>,
    ) -> Result<T, E>
    where
        E: From<rusqlite::Error>,
    {
        match self.take() {
            Ok(reader) => self.run(reader, snapshot, operation).0,
            Err(NoReader::Failed(error)) => Err(error.into()),
            Err(NoReader::OtherFile) => Err(rusqlite::Error::InvalidQuery.into()),
        }
    }

    /// A reader of this file, kept or new.
    pub(crate) fn take(&self) -> Result<Reader<'_>, NoReader> {
        let _lent = Lent::new(&self.lent);
        // Do not hold the pool lock while opening or using a connection.
        let (kept, cache_kb, mmap_size, settings) = {
            let mut state = self.state.lock();
            if !state.open {
                return Err(rusqlite::Error::InvalidQuery.into());
            }
            (state.idle.pop(), state.cache_kb, state.mmap_size, state.settings)
        };
        let conn = match kept {
            Some((conn, given)) if given == settings => {
                return Ok(Reader { conn, settings, _lent })
            }
            Some((conn, _)) => conn,
            None => self.connect()?,
        };
        conn.pragma_update(None, "cache_size", -cache_kb)?;
        conn.pragma_update(None, "mmap_size", mmap_size)?;
        Ok(Reader { conn, settings, _lent })
    }

    fn connect(&self) -> Result<Connection, NoReader> {
        let opened = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_ONLY);
        if self.file.is_some() && file_key(Path::new(&self.path)) != self.file {
            return Err(NoReader::OtherFile);
        }
        let conn = opened?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.set_prepared_statement_cache_capacity(STATEMENTS_KEPT);
        Ok(conn)
    }

    /// Run `operation` on a reader and keep it for the next one. Also tells whether the
    /// file could not be reached.
    pub(crate) fn run<T, E>(
        &self,
        Reader { conn, settings, _lent }: Reader<'_>,
        snapshot: bool,
        operation: impl FnOnce(&Connection) -> Result<T, E>,
    ) -> (Result<T, E>, bool)
    where
        E: From<rusqlite::Error>,
    {
        // Metadata and payload reads must observe the same committed version.
        if snapshot {
            if let Err(error) = conn.execute_batch("BEGIN DEFERRED") {
                return (Err(error.into()), out_of_reach(&conn));
            }
        }
        let result = operation(&conn);
        let lost = result.is_err() && out_of_reach(&conn);
        let cleanup = if conn.is_autocommit() {
            Ok(())
        } else {
            conn.execute_batch("ROLLBACK")
        };

        let mut closing = Some(conn);
        if cleanup.is_ok() && !lost {
            let mut state = self.state.lock();
            if state.open && state.idle.len() < state.idle_limit {
                state
                    .idle
                    .extend(closing.take().map(|conn| (conn, settings)));
            }
        }
        // Closed, if it is, before it counts as given back.
        drop(closing);
        let result = result.and_then(|value| cleanup.map(|()| value).map_err(E::from));
        (result, lost)
    }

    /// SQLite page-cache allocation of idle connections, not total process RSS.
    pub fn stats(&self) -> (usize, i64) {
        let state = self.state.lock();
        let bytes = state
            .idle
            .iter()
            .map(|(conn, _)| {
                let mut current = 0;
                let mut highwater = 0;
                // Each idle connection is exclusively owned under the pool lock.
                unsafe {
                    ffi::sqlite3_db_status(
                        conn.handle(),
                        ffi::SQLITE_DBSTATUS_CACHE_USED,
                        &mut current,
                        &mut highwater,
                        0,
                    );
                }
                i64::from(current)
            })
            .sum();
        (state.idle.len(), bytes)
    }

    /// In a process that was forked: close the readers that came with it, if none was in
    /// use at that moment.
    #[cfg(feature = "python")]
    pub(crate) fn close_inherited(&self) -> bool {
        if self.lent.load(Ordering::Acquire) > 0 {
            return false;
        }
        let Some(mut state) = self.state.try_lock() else {
            return false;
        };
        state.open = false;
        let mut idle = std::mem::take(&mut state.idle).into_iter();
        idle.all(|(conn, _)| close_untouched(conn))
    }

    pub fn clear(&self) {
        let retired = std::mem::take(&mut self.state.lock().idle);
        drop(retired);
    }

    pub fn close(&self) {
        // Leased readers finish normally but cannot be returned to a closed pool.
        self.state.lock().open = false;
        self.clear();
    }
}

/// Close `conn` without a checkpoint, and without a look at who else has the file.
#[cfg(feature = "python")]
pub(crate) fn close_untouched(conn: Connection) -> bool {
    let setting = rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE;
    conn.set_db_config(setting, true).is_ok() && conn.close().is_ok()
}

/// The code of the last failure on `conn`.
pub(crate) fn last_code(conn: &Connection) -> i32 {
    // The caller has the connection to itself.
    unsafe { ffi::sqlite3_extended_errcode(conn.handle()) }
}

/// Whether the last failure on `conn` was one of reaching the file.
pub(crate) fn out_of_reach(conn: &Connection) -> bool {
    let code = last_code(conn);
    code == ffi::SQLITE_READONLY_DBMOVED
        || matches!(code & 0xff, ffi::SQLITE_IOERR | ffi::SQLITE_CANTOPEN | ffi::SQLITE_NOTADB)
}

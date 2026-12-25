//! One opening of a file, shared by every table of it in this process.
//!
//! An opening has one writer connection, one pool of readers and one page cache. Tables
//! join it by the file they name; it closes with the last of them. Operations of one
//! table are transactions of their own, unless a batch is open: then they belong to it.

// Without Python only the columns use an opening, and nothing opens a batch.
#![cfg_attr(not(feature = "python"), allow(dead_code))]

mod batch;
mod gate;
mod identity;
mod registry;
mod undone;

use std::ffi::CStr;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use parking_lot::{Mutex, MutexGuard};
use rusqlite::Connection;

#[cfg(feature = "python")]
pub(crate) use batch::OpenBatch;
#[cfg(feature = "python")]
pub(crate) use gate::tell_tasks_apart;
pub(crate) use identity::{file_key, FileKey};
#[cfg(feature = "python")]
pub(crate) use registry::{hold_registry, release_registry};
pub(crate) use undone::Gone;

use self::batch::Batch;
use self::gate::{Entered, Gate};
use self::registry::names_a_file;
use self::undone::Notes;
#[cfg(feature = "python")]
use super::read_pool::close_untouched;
use super::read_pool::{last_code, out_of_reach, NoReader, ReadPool};
use super::{open_connection, open_readonly_connection, reader_pool, VaultError};
use crate::kv::cache::{Entry, FlushBatch, KvCache, Waiting};

const STATEMENTS_KEPT: usize = 128;
/// How long a table waits for somebody else unless it is told otherwise.
pub(crate) const PATIENCE: Duration = Duration::from_secs(5);

/// What a file is opened for. Only equal ones share an opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mode {
    Write,
    /// Without a write-ahead log.
    WriteNoWal,
    Read,
}

/// Memory for one opening. When tables ask for different sizes the largest counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sizes {
    pub(crate) cache_kb: i64,
    pub(crate) mmap_size: u64,
    pub(crate) reader_cache_kb: i64,
    pub(crate) reader_mmap_size: u64,
    pub(crate) reader_idle_limit: usize,
}

impl Sizes {
    /// What a table takes that has no wishes of its own.
    pub(crate) const PLAIN: Self = Self {
        cache_kb: 8192,
        mmap_size: 0,
        reader_cache_kb: 8192,
        reader_mmap_size: 0,
        reader_idle_limit: 8,
    };

    fn largest(self, other: Self) -> Self {
        Self {
            cache_kb: self.cache_kb.max(other.cache_kb),
            mmap_size: self.mmap_size.max(other.mmap_size),
            reader_cache_kb: self.reader_cache_kb.max(other.reader_cache_kb),
            reader_mmap_size: self.reader_mmap_size.max(other.reader_mmap_size),
            reader_idle_limit: self.reader_idle_limit.max(other.reader_idle_limit),
        }
    }
}

/// How a file is to be opened.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wish {
    pub(crate) mode: Mode,
    /// Counts for a new file only.
    pub(crate) page_size: u32,
    /// Whether missing folders on the way to the file are made.
    pub(crate) make_folders: bool,
    pub(crate) sizes: Sizes,
}

impl Wish {
    pub(crate) fn plain(read_only: bool) -> Self {
        Self {
            mode: if read_only { Mode::Read } else { Mode::Write },
            page_size: 4096,
            make_folders: false,
            sizes: Sizes::PLAIN,
        }
    }
}

struct Writer {
    conn: Connection,
    sizes: Sizes,
    patience: Duration,
    batch: Option<Batch>,
}

/// Keys of kv tables whose rows were written or deleted, in their order.
pub(crate) type Written = Vec<(Arc<str>, Vec<u8>)>;
type Listener = Arc<dyn Fn(&Written) + Send + Sync>;

pub(crate) struct Opening {
    path: String,
    process: u32,
    mode: Mode,
    gate: Gate,
    // Not dropped in a forked process, where they were closed at the fork or never can be.
    writer: ManuallyDrop<Mutex<Writer>>,
    readers: ManuallyDrop<Option<ReadPool>>,
    wanted: Mutex<Sizes>,
    /// What the open batch did so far.
    notes: Mutex<Notes>,
    /// Statements that make what open tables rest on and the file does not have.
    owed: Mutex<Vec<String>>,
    owing: AtomicBool,
    kvs: Mutex<Vec<Weak<Waiting>>>,
    listeners: Mutex<Vec<(u64, Listener)>>,
    listening: AtomicUsize,
    numbers: AtomicU64,
    /// Nobody joins any more, because the file could not be reached.
    lost: AtomicBool,
    no_checkpoint: AtomicBool,
}

impl Opening {
    /// Open `path` for one owner that shares it by itself.
    fn open(path: &str, wish: Wish) -> Result<Self, VaultError> {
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
                open_connection(path, mode == Mode::Write, wish.page_size, mmap_size, cache_kb)?
            }
        };
        conn.set_prepared_statement_cache_capacity(STATEMENTS_KEPT);
        conn.pragma_update(None, "foreign_keys", true)?;

        let readers = reader_pool(path).map(|pool| {
            let Sizes { reader_cache_kb, reader_mmap_size, reader_idle_limit, .. } = wish.sizes;
            pool.configured(reader_cache_kb, reader_mmap_size, reader_idle_limit)
                .of_file(file_key(Path::new(path)))
        });
        let writer = Writer { conn, sizes: wish.sizes, patience: PATIENCE, batch: None };
        Ok(Self {
            path: path.to_string(),
            process: std::process::id(),
            mode: wish.mode,
            gate: Gate::default(),
            writer: ManuallyDrop::new(Mutex::new(writer)),
            readers: ManuallyDrop::new(readers),
            wanted: Mutex::new(wish.sizes),
            notes: Mutex::new(Notes::default()),
            owed: Mutex::new(Vec::new()),
            owing: AtomicBool::new(false),
            kvs: Mutex::new(Vec::new()),
            listeners: Mutex::new(Vec::new()),
            listening: AtomicUsize::new(0),
            numbers: AtomicU64::new(1),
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
        *wanted = wanted.largest(sizes);
        if let Some(readers) = self.readers.as_ref() {
            readers.grow(wanted.reader_cache_kb, wanted.reader_mmap_size, wanted.reader_idle_limit);
        }
    }

    pub(crate) fn reader_stats(&self) -> (usize, i64) {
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

    /// Whether this process opened the file, and not the one it was forked from.
    pub(crate) fn is_ours(&self) -> bool {
        cfg!(not(unix)) || std::process::id() == self.process
    }

    pub(crate) fn check_process(&self) -> Result<(), VaultError> {
        if !self.is_ours() {
            return Err(VaultError::OtherProcess(format!(
                "{} was opened by process {}. A process made by fork has to open the file again",
                self.path, self.process
            )));
        }
        Ok(())
    }

    /// The file behind this opening, whatever its path looked like.
    fn file(&self) -> Option<FileKey> {
        let writer = self.writer.lock();
        let path = writer.conn.path().filter(|path| !path.is_empty())?;
        file_key(Path::new(path))
    }

    /// In a process that was forked: close the connections that came with it, if none was
    /// in use at that moment. The file is not touched.
    #[cfg(feature = "python")]
    fn close_inherited(&self) -> bool {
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
    fn turn(&self, patience: Duration) -> Result<Turn<'_>, VaultError> {
        self.check_process()?;
        let entered = self.gate.enter(&self.path, patience)?;
        self.take_writer(entered, patience)
    }

    fn take_writer(&self, entered: Entered, patience: Duration) -> Result<Turn<'_>, VaultError> {
        let mut turn = Turn { opening: self, entered: Some(entered), writer: self.writer.lock() };
        let wanted = *self.wanted.lock();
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
        if writer.patience != patience {
            writer.conn.busy_timeout(patience)?;
            writer.patience = patience;
        }
        Ok(turn)
    }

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
        if let Some(entered) = self.gate.try_enter() {
            if let Ok(turn) = self.take_writer(entered, Duration::ZERO) {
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
        match self.gate.try_enter() {
            Some(entered) => operation(&self.take_writer(entered, patience)?.writer.conn),
            None => self.read(patience, false, operation),
        }
    }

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
        let writing = Writing::new(self, conn);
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
        let written = notes.settle();
        drop(turn);
        self.tell(written);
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
        let writing = Writing::new(self, conn);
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

    /// Say who is about to stream a value in, so that others wait only while it comes.
    pub(crate) fn announce_stream(&self, who: String) {
        self.gate.announce_stream(who);
    }

    pub(crate) fn stream_moved(&self) {
        self.gate.stream_moved();
    }

    fn look_at_failure(&self, conn: &Connection) {
        if out_of_reach(conn) {
            self.let_nobody_join();
        }
    }

    fn let_nobody_join(&self) {
        self.lost.store(true, Ordering::Release);
    }

    fn may_be_joined(&self) -> bool {
        !self.lost.load(Ordering::Acquire)
    }

    // Rows that wait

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
        let flushed = self.flush_in_turn(&turn, kvs, required);
        drop(turn);
        let mut flushed = flushed?;
        self.tell(std::mem::take(&mut flushed.written));
        Ok(flushed)
    }

    fn flush_in_turn(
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
        if self.is_listened_to() {
            for (kv, batch) in &batches {
                let keys = batch.map.keys();
                flushed
                    .written
                    .extend(keys.map(|key| (Arc::clone(&kv.table), key.clone())));
            }
        }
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

    // Who wants to know

    pub(crate) fn listen(&self, listener: Listener) -> u64 {
        let number = self.numbers.fetch_add(1, Ordering::Relaxed);
        let mut listeners = self.listeners.lock();
        listeners.push((number, listener));
        self.listening.store(listeners.len(), Ordering::Release);
        number
    }

    pub(crate) fn stop_listening(&self, number: u64) {
        let mut listeners = self.listeners.lock();
        let gone = listeners.iter().position(|(other, _)| *other == number);
        let gone = gone.map(|place| listeners.remove(place));
        self.listening.store(listeners.len(), Ordering::Release);
        drop(listeners);
        drop(gone);
    }

    fn is_listened_to(&self) -> bool {
        self.listening.load(Ordering::Acquire) > 0
    }

    fn tell(&self, written: Written) {
        if written.is_empty() {
            return;
        }
        let listeners: Vec<_> = self
            .listeners
            .lock()
            .iter()
            .map(|(_, listener)| Arc::clone(listener))
            .collect();
        for listener in listeners {
            listener(&written);
        }
    }
}

type Batches<'a> = Vec<(&'a Arc<Waiting>, Arc<FlushBatch>)>;

/// What a flush wrote.
#[derive(Default)]
pub(crate) struct Flushed {
    count: usize,
    /// How many tables had rows waiting.
    tables: usize,
    written: Written,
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
    use rusqlite::ffi;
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

/// What SQLite says about the last failure on `conn`.
fn last_reason(conn: &Connection) -> String {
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

impl Drop for Opening {
    fn drop(&mut self) {
        // What a fork has copied belongs to the parent.
        if self.check_process().is_err() {
            return;
        }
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
struct Turn<'a> {
    opening: &'a Opening,
    // `None` once a batch keeps the turn.
    entered: Option<Entered>,
    writer: MutexGuard<'a, Writer>,
}

impl Turn<'_> {
    /// An error if the open batch cannot be written any more.
    fn check_batch(&mut self) -> Result<(), VaultError> {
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
    listened_to: bool,
    notes: std::cell::RefCell<Notes>,
}

impl<'a> Writing<'a> {
    fn new(opening: &Opening, conn: &'a Connection) -> Self {
        Self { conn, listened_to: opening.is_listened_to(), notes: Default::default() }
    }

    /// The row of `key` was written or deleted here: what waits for it now is outdated,
    /// and who listens hears of it after the commit.
    pub(crate) fn wrote(&self, kv: &Arc<Waiting>, key: &[u8]) {
        let entry = kv
            .cache
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|cache| cache.map.get(key).cloned());
        let mut notes = self.notes.borrow_mut();
        if let Some(entry) = entry {
            notes.overwrite(kv, key.to_vec(), entry);
        }
        if self.listened_to {
            notes.written.push((Arc::clone(&kv.table), key.to_vec()));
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

#[cfg(test)]
mod tests;

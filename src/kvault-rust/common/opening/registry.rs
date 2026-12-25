//! Which files this process has open.

use std::path::Path;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use rusqlite::{Connection, OpenFlags};

use super::fork::{was_cut, Work};
use super::identity::{file_key, FileKey};
use super::shared::Opening;
use super::wish::{Mode, Wish};
use crate::common::VaultError;

struct Entry {
    file: FileKey,
    mode: Mode,
    /// Whether tables that name the file may join.
    shared: bool,
    opening: Weak<Opening>,
}

struct Registry {
    entries: Vec<Entry>,
    /// What came with the fork that made this process, and is not closed yet.
    inherited: Vec<(FileKey, Arc<Opening>)>,
    /// Files that somebody had the turn of at that moment. They stay shut here.
    in_use: Vec<FileKey>,
}

static REGISTRY: Mutex<Registry> =
    Mutex::new(Registry { entries: Vec::new(), inherited: Vec::new(), in_use: Vec::new() });

/// Whether `path` names a file, and not a database in memory or an SQLite address.
pub(super) fn names_a_file(path: &str) -> bool {
    !path.is_empty() && path != ":memory:" && !path.starts_with("file:")
}

fn find(file: &FileKey, mode: Mode) -> Option<Arc<Opening>> {
    // Dropped after the lock is: the last user of an opening asks for it itself.
    let candidates: Vec<_> = REGISTRY
        .lock()
        .entries
        .iter()
        .filter(|entry| entry.shared && entry.mode == mode && entry.file == *file)
        .filter_map(|entry| entry.opening.upgrade())
        .collect();
    candidates
        .into_iter()
        .find(|opening| opening.may_be_joined())
}

impl Opening {
    /// The opening of the file at `path`, made if there is none that has the same mode.
    pub(crate) fn join(path: &str, wish: Wish) -> Result<Arc<Self>, VaultError> {
        if was_cut() {
            return Err(cut_off(path));
        }
        let _work = Work::new();
        let shared = names_a_file(path);
        clear_inherited(path, wish.mode)?;
        let file = file_key(Path::new(path)).filter(|_| shared);
        if let Some(file) = &file {
            if let Some(found) = find(file, wish.mode) {
                found.grow(wish.sizes);
                found.sync_at_least(wish.synchronous);
                return Ok(found);
            }
        }

        let made = Arc::new(Self::open(path, wish)?);
        let Some(file) = made.file() else {
            return Ok(made);
        };
        // Another thread can have opened the same file meanwhile.
        let mut registry = REGISTRY.lock();
        let others: Vec<_> = registry
            .entries
            .iter()
            .filter(|entry| shared && entry.shared)
            .filter(|entry| entry.mode == wish.mode && entry.file == file)
            .filter_map(|entry| entry.opening.upgrade())
            .collect();
        let first = others
            .iter()
            .find(|opening| opening.may_be_joined())
            .map(Arc::clone);
        // One that is given up here closes the file, so it is known as well.
        let opening = Arc::downgrade(&made);
        let shared = shared && first.is_none();
        registry
            .entries
            .push(Entry { file: file.clone(), mode: wish.mode, shared, opening });
        drop(registry);
        drop(others);
        match first {
            Some(first) => {
                first.grow(wish.sizes);
                first.sync_at_least(wish.synchronous);
                Ok(first)
            }
            None => Ok(made),
        }
    }
}

/// The file that `path` leads to. Nothing of it is read or locked.
fn file_of(path: &str, mode: Mode) -> Option<FileKey> {
    if !path.starts_with("file:") {
        return file_key(Path::new(path)).filter(|_| names_a_file(path));
    }
    let access = match mode {
        Mode::Read => OpenFlags::SQLITE_OPEN_READ_ONLY,
        _ => OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    };
    let conn = Connection::open_with_flags(path, access | OpenFlags::SQLITE_OPEN_URI).ok()?;
    let file = conn.path().filter(|path| !path.is_empty())?;
    file_key(Path::new(file))
}

/// Make sure that a connection to the file at `path` can be opened in this process.
///
/// SQLite keeps a list of the locks a process has on each file. A forked child has a copy
/// of it and none of the locks: a connection of its own would believe that it is
/// protected. The entry goes with the inherited connections, so they are closed first,
/// without touching the file.
fn clear_inherited(path: &str, mode: Mode) -> Result<(), VaultError> {
    {
        let registry = REGISTRY.lock();
        if registry.inherited.is_empty() && registry.in_use.is_empty() {
            return Ok(());
        }
    }
    let Some(file) = file_of(path, mode) else {
        return Ok(());
    };
    let mut registry = REGISTRY.lock();
    let inherited = std::mem::take(&mut registry.inherited);
    for (other, opening) in inherited {
        if other != file {
            registry.inherited.push((other, opening));
        } else if !opening.close_inherited() {
            registry.in_use.push(other);
        }
    }
    match registry.in_use.contains(&file) {
        true => Err(cut_off(path)),
        false => Ok(()),
    }
}

fn cut_off(path: &str) -> VaultError {
    VaultError::OtherProcess(format!(
        "{path} cannot be opened here, because this process was forked while a thread was \
         using a vault or had a batch open: what is written could be lost. Start the process \
         with multiprocessing.get_context(\"spawn\"), or fork while no thread uses a vault"
    ))
}

/// Take an opening whose file is closed out of the registry.
pub(super) fn forget(opening: &Opening) {
    REGISTRY
        .lock()
        .entries
        .retain(|entry| !std::ptr::eq(entry.opening.as_ptr(), opening));
}

/// In a process that was just forked: keep what came with it, so that nothing closes it.
/// `false` if that cannot be told.
#[cfg(feature = "python")]
pub(super) fn inherit() -> bool {
    let Some(mut registry) = REGISTRY.try_lock() else {
        return false;
    };
    let registry = &mut *registry;
    for Entry { file, opening, .. } in registry.entries.drain(..) {
        match opening.upgrade() {
            Some(opening) => registry.inherited.push((file, opening)),
            // A thread that is not here was about to close it.
            None => registry.in_use.push(file),
        }
    }
    true
}

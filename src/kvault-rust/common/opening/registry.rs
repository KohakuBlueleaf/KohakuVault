//! Which files this process has open.

use std::path::Path;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use super::{file_key, FileKey, Mode, Opening, Wish};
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
    /// Paths that threads are opening now.
    coming: Vec<String>,
    /// Files that this process inherited in the middle of something from the one it was
    /// forked from, and may not open.
    in_use: Vec<FileKey>,
}

static REGISTRY: Mutex<Registry> =
    Mutex::new(Registry { entries: Vec::new(), coming: Vec::new(), in_use: Vec::new() });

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

/// A path in `Registry::coming`, taken out when this is dropped.
struct Coming<'a>(&'a str);

impl<'a> Coming<'a> {
    fn new(path: &'a str) -> Self {
        REGISTRY.lock().coming.push(path.to_string());
        Self(path)
    }
}

impl Drop for Coming<'_> {
    fn drop(&mut self) {
        let coming = &mut REGISTRY.lock().coming;
        if let Some(place) = coming.iter().position(|path| path == self.0) {
            coming.swap_remove(place);
        }
    }
}

impl Opening {
    /// The opening of the file at `path`, made if there is none that has the same mode.
    pub(crate) fn join(path: &str, wish: Wish) -> Result<Arc<Self>, VaultError> {
        let shared = names_a_file(path);
        let file = file_key(Path::new(path)).filter(|_| shared);
        if let Some(file) = &file {
            check_in_use(path, file)?;
            if let Some(found) = find(file, wish.mode) {
                found.grow(wish.sizes);
                return Ok(found);
            }
        }

        let coming = Coming::new(path);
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
        drop((others, coming));
        if let Err(error) = check_in_use(path, &file) {
            made.skip_checkpoint();
            return Err(error);
        }
        match first {
            Some(first) => {
                first.grow(wish.sizes);
                Ok(first)
            }
            None => Ok(made),
        }
    }
}

fn check_in_use(path: &str, file: &FileKey) -> Result<(), VaultError> {
    if !REGISTRY.lock().in_use.contains(file) {
        return Ok(());
    }
    Err(VaultError::OtherProcess(format!(
        "{path} was being used at the very moment in which this process was forked, and \
         cannot be opened here: what is written could be lost. Start the process with \
         multiprocessing.get_context(\"spawn\"), or fork while no thread uses the file and \
         no batch is open"
    )))
}

/// Take an opening whose file is closed out of the registry.
pub(super) fn forget(opening: &Opening) {
    REGISTRY
        .lock()
        .entries
        .retain(|entry| !std::ptr::eq(entry.opening.as_ptr(), opening));
}

/// Keep the registry still while the process is forked.
#[cfg(feature = "python")]
pub(crate) fn hold_registry() {
    std::mem::forget(REGISTRY.lock());
}

/// End what [`hold_registry`] began.
///
/// SQLite keeps a list of the locks this process has on a file. The child has a copy of it
/// and none of the locks: until the inherited connections are closed, a connection of its
/// own would believe that it is protected. So they are closed here, without touching the
/// file. One that was in use at that moment cannot be, and its file stays shut.
#[cfg(feature = "python")]
pub(crate) fn release_registry(in_child: bool) {
    // Locked by `hold_registry` on this thread.
    unsafe {
        if in_child {
            let registry = &mut *REGISTRY.data_ptr();
            let mut in_use = std::mem::take(&mut registry.in_use);
            for path in registry.coming.drain(..) {
                in_use.extend(file_key(Path::new(&path)));
            }
            for entry in registry.entries.drain(..) {
                // One without users is being closed by a thread that is not here.
                let closed = entry
                    .opening
                    .upgrade()
                    .is_some_and(|it| it.close_inherited());
                if !closed {
                    in_use.push(entry.file);
                }
            }
            registry.in_use = in_use;
        }
        REGISTRY.force_unlock();
    }
}

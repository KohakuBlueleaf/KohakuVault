//! Which files this process has open.

use std::path::Path;
use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use super::{file_key, FileKey, Mode, Opening, Wish};
use crate::common::VaultError;

struct Entry {
    file: FileKey,
    mode: Mode,
    opening: Weak<Opening>,
}

#[derive(Default)]
struct Registry {
    entries: Vec<Entry>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry { entries: Vec::new() });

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
        .filter(|entry| entry.mode == mode && entry.file == *file)
        .filter_map(|entry| entry.opening.upgrade())
        .collect();
    candidates
        .into_iter()
        .find(|opening| opening.may_be_joined())
}

impl Opening {
    /// The opening of the file at `path`, made if there is none that has the same mode.
    pub(crate) fn join(path: &str, wish: Wish) -> Result<Arc<Self>, VaultError> {
        if !names_a_file(path) {
            return Ok(Arc::new(Self::open(path, wish)?));
        }
        if let Some(found) = file_key(Path::new(path)).and_then(|file| find(&file, wish.mode)) {
            found.grow(wish.sizes);
            return Ok(found);
        }

        let made = Arc::new(Self::open(path, wish)?);
        let Some(file) = file_key(Path::new(path)) else {
            return Ok(made);
        };
        // Another thread can have opened the same file meanwhile.
        let mut registry = REGISTRY.lock();
        let others: Vec<_> = registry
            .entries
            .iter()
            .filter(|entry| entry.mode == wish.mode && entry.file == file)
            .filter_map(|entry| entry.opening.upgrade())
            .collect();
        let first = others
            .iter()
            .find(|opening| opening.may_be_joined())
            .map(Arc::clone);
        if first.is_none() {
            let opening = Arc::downgrade(&made);
            registry
                .entries
                .push(Entry { file, mode: wish.mode, opening });
        }
        drop(registry);
        drop(others);
        match first {
            Some(first) => {
                first.grow(wish.sizes);
                Ok(first)
            }
            None => Ok(made),
        }
    }
}

/// Take an opening that is being closed out of the registry.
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

/// End what [`hold_registry`] began. The child starts without any opening.
#[cfg(feature = "python")]
pub(crate) fn release_registry(in_child: bool) {
    // Locked by `hold_registry` on this thread.
    unsafe {
        if in_child {
            std::mem::forget(std::mem::take(&mut *REGISTRY.data_ptr()));
        }
        REGISTRY.force_unlock();
    }
}

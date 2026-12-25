//! What the tables of a file ask of its opening.

use std::time::Duration;

use crate::common::Synchronous;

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

    pub(super) fn largest(self, other: Self) -> Self {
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
    /// When tables ask for different ones the safest counts.
    pub(crate) synchronous: Synchronous,
}

impl Wish {
    pub(crate) fn plain(read_only: bool) -> Self {
        Self {
            mode: if read_only { Mode::Read } else { Mode::Write },
            page_size: 4096,
            make_folders: false,
            sizes: Sizes::PLAIN,
            synchronous: Synchronous::default(),
        }
    }
}

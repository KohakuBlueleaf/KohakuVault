//! What is left of the last commits when the power fails.

use rusqlite::Connection;

/// How safe a commit is once it has returned. The file stays whole with either, and a
/// program that is killed loses nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Synchronous {
    /// A power failure can take the last commits.
    #[default]
    Normal,
    /// Every commit waits until the drive has it, so a power failure takes none.
    Full,
}

impl Synchronous {
    /// The setting called "normal" or "full".
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Normal, Self::Full]
            .into_iter()
            .find(|one| one.name().eq_ignore_ascii_case(name))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Full => "full",
        }
    }

    /// Have `conn` commit like this. It must not be in a transaction.
    pub(crate) fn set_on(self, conn: &Connection) -> rusqlite::Result<()> {
        // With a write-ahead log EXTRA is the same as FULL; without one only EXTRA keeps
        // the last commit.
        let level = match self {
            Self::Normal => "NORMAL",
            Self::Full => "EXTRA",
        };
        conn.pragma_update(None, "synchronous", level)?;
        // On macOS an ordinary sync does not reach the drive itself.
        conn.pragma_update(None, "fullfsync", self == Self::Full)
    }
}

#[cfg(test)]
mod tests;

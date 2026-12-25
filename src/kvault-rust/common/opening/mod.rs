//! One opening of a file, shared by every table of it in this process.
//!
//! An opening has one writer connection, one pool of readers and one page cache. Tables
//! join it by the file they name; it closes with the last of them. Operations of one
//! table are transactions of their own, unless a batch is open: then they belong to it.

// Without Python only the columns use an opening, and nothing opens a batch.
#![cfg_attr(not(feature = "python"), allow(dead_code))]

mod batch;
mod flushes;
mod fork;
mod gate;
mod identity;
mod reads;
mod registry;
mod shared;
#[cfg(test)]
mod tests;
mod undone;
mod wish;
mod writes;

#[cfg(feature = "python")]
pub(crate) use batch::OpenBatch;
#[cfg(feature = "python")]
pub(crate) use flushes::Flushed;
#[cfg(feature = "python")]
pub(crate) use fork::{after_fork_in_child, after_fork_in_parent, before_fork, Pause};
#[cfg(feature = "python")]
pub(crate) use gate::tell_tasks_apart;
pub(crate) use identity::{file_key, FileKey};
pub(crate) use shared::Opening;
pub(crate) use undone::Gone;
#[cfg(any(feature = "python", test))]
pub(crate) use wish::Mode;
#[cfg(feature = "python")]
pub(crate) use wish::Sizes;
pub(crate) use wish::{Wish, PATIENCE};
pub(crate) use writes::{Steps, Writing};

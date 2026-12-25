// Allow PyO3-specific false positive warnings
#![allow(clippy::useless_conversion)]

//! KohakuVault - SQLite-backed KV, column, text, and vector storage.
//!
//! Usable both as a pure-Rust library crate (`default-features = false`) and as
//! the Python extension module `kohakuvault._kvault` (`--features python`).

pub use rusqlite;

pub mod col;
pub mod common;
pub mod kv;
#[cfg(feature = "python")]
mod packer;
pub mod skiplist;
pub mod textvault;
pub mod tree;
#[cfg(feature = "python")]
mod vault;
#[cfg(feature = "python")]
mod vector_utils;
#[cfg(feature = "python")]
mod vkvault;

pub use col::{ColError, ColResult, ColumnId, ColumnInfo, ColumnVault};
pub use common::{Synchronous, VaultError};
pub use kv::{EncodingType, Header, HeaderFlags, KVault, KVaultOptions, HEADER_SIZE};
pub use textvault::{escape_fts5_query, TextRecord, TextSearchHit, TextVault, Words};

#[cfg(feature = "python")]
mod py {
    use pyo3::prelude::*;
    use rusqlite::ffi::sqlite3_auto_extension;
    use sqlite_vec::sqlite3_vec_init;
    use std::ffi::c_char;

    use crate::common::opening::{
        after_fork_in_child, after_fork_in_parent, before_fork, tell_tasks_apart,
    };
    use crate::{col, kv, packer, skiplist, textvault, tree, vault, vkvault};

    static TASK_NOW: std::sync::OnceLock<Py<PyAny>> = std::sync::OnceLock::new();

    /// Take `task_now`, which returns a number for the running task and 0 for none.
    #[pyfunction]
    fn _tell_tasks_apart(task_now: Py<PyAny>) {
        let _ = TASK_NOW.set(task_now);
        tell_tasks_apart(|| {
            Python::with_gil(|py| {
                TASK_NOW
                    .get()
                    .and_then(|task_now| task_now.call0(py).ok()?.extract(py).ok())
                    .unwrap_or(0)
            })
        });
    }

    /// To be called right before the process is forked.
    #[pyfunction]
    fn _before_fork() {
        before_fork();
    }

    /// To be called right after, in both processes.
    #[pyfunction]
    fn _after_fork(in_child: bool) {
        if in_child {
            after_fork_in_child();
        } else {
            after_fork_in_parent();
        }
    }

    // Register sqlite-vec once before concurrent connection creation.
    static VEC_INIT: std::sync::Once = std::sync::Once::new();
    static VEC_INIT_RESULT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

    fn init_sqlite_vec() -> PyResult<()> {
        VEC_INIT.call_once(|| {
            let result = unsafe {
                sqlite3_auto_extension(Some(std::mem::transmute::<
                    *const (),
                    unsafe extern "C" fn(
                        *mut rusqlite::ffi::sqlite3,
                        *mut *const c_char,
                        *const rusqlite::ffi::sqlite3_api_routines,
                    ) -> i32,
                >(sqlite3_vec_init as *const ())))
            };
            VEC_INIT_RESULT.store(result, std::sync::atomic::Ordering::Release);
        });
        if VEC_INIT_RESULT.load(std::sync::atomic::Ordering::Acquire) != rusqlite::ffi::SQLITE_OK {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "sqlite-vec registration failed",
            ));
        }
        Ok(())
    }

    #[pymodule]
    fn _kvault(m: &Bound<'_, PyModule>) -> PyResult<()> {
        // Initialize sqlite-vec extension before anything else
        init_sqlite_vec()?;

        m.add_function(wrap_pyfunction!(_tell_tasks_apart, m)?)?;
        m.add_function(wrap_pyfunction!(_before_fork, m)?)?;
        m.add_function(wrap_pyfunction!(_after_fork, m)?)?;

        vault::register_vault_types(m)?;
        m.add_class::<kv::_KVault>()?;
        m.add_class::<col::_ColumnVault>()?;
        m.add_class::<col::_ColumnId>()?;
        m.add_class::<packer::DataPacker>()?;

        // Register CSB+Tree (Python object keys & values)
        tree::register_tree_types(m)?;

        // Register SkipList
        skiplist::register_skiplist_types(m)?;

        // Register VectorKVault
        vkvault::register_vkvault_types(m)?;

        // Register TextVault
        textvault::register_textvault_types(m)?;

        Ok(())
    }
}

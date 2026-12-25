//! What a power failure leaves of each kind of table.
//!
//! A drive that keeps only what it was told to: beside every file lies a copy, made
//! whenever SQLite syncs that file. A deletion counts with the next sync of any file; on a
//! harsh drive only when the folder is synced as well.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, CStr};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once};
use std::time::Duration;

use rusqlite::{ffi, Connection};

use super::Synchronous;
use crate::common::opening::{Mode, Opening, Steps, Wish, PATIENCE};
use crate::common::VaultError;
use crate::{ColumnVault, KVault, KVaultOptions, TextVault};

const MARK: &str = "kohakuvault-power";
const HARSH: &str = "harsh";
const ALL: [Synchronous; 2] = [Synchronous::Normal, Synchronous::Full];

type Methods = &'static ffi::sqlite3_io_methods;
/// The files that are open, by their address in SQLite.
static OPEN: Mutex<Option<HashMap<usize, (PathBuf, Methods)>>> = Mutex::new(None);
/// Files whose deletion the drive does not know yet.
static DELETED: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn on_drive(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".on-drive");
    name.into()
}

fn file_of(file: *mut ffi::sqlite3_file) -> (PathBuf, Methods) {
    OPEN.lock().unwrap().as_ref().unwrap()[&(file as usize)].clone()
}

unsafe fn real() -> *mut ffi::sqlite3_vfs {
    let shim = ffi::sqlite3_vfs_find(c"power".as_ptr());
    ffi::sqlite3_vfs_find((*shim).pAppData as *const c_char)
}

unsafe extern "C" fn open(
    _: *mut ffi::sqlite3_vfs,
    name: *const c_char,
    file: *mut ffi::sqlite3_file,
    flags: c_int,
    out: *mut c_int,
) -> c_int {
    let real = real();
    let code = (*real).xOpen.unwrap()(real, name, file, flags, out);
    if code != ffi::SQLITE_OK || name.is_null() {
        return code;
    }
    let path = CStr::from_ptr(name).to_string_lossy().into_owned();
    if path.contains(MARK) {
        let methods: Methods = &*(*file).pMethods;
        let own = ffi::sqlite3_io_methods { xSync: Some(sync), xClose: Some(close), ..*methods };
        let mut open = OPEN.lock().unwrap();
        open.get_or_insert_default()
            .insert(file as usize, (path.into(), methods));
        (*file).pMethods = Box::leak(Box::new(own));
    }
    code
}

unsafe extern "C" fn sync(file: *mut ffi::sqlite3_file, flags: c_int) -> c_int {
    let (path, methods) = file_of(file);
    let folder = path.parent();
    DELETED.lock().unwrap().retain(|deleted| {
        let known = deleted.parent() == folder;
        if known {
            let _ = fs::remove_file(on_drive(deleted));
        }
        !known
    });
    fs::copy(&path, on_drive(&path)).unwrap();
    methods.xSync.unwrap()(file, flags)
}

unsafe extern "C" fn close(file: *mut ffi::sqlite3_file) -> c_int {
    let (_, methods) = file_of(file);
    OPEN.lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .remove(&(file as usize));
    methods.xClose.unwrap()(file)
}

unsafe extern "C" fn delete(
    _: *mut ffi::sqlite3_vfs,
    name: *const c_char,
    sync_folder: c_int,
) -> c_int {
    let path = PathBuf::from(CStr::from_ptr(name).to_string_lossy().into_owned());
    if sync_folder != 0 {
        let _ = fs::remove_file(on_drive(&path));
    } else if !path.to_string_lossy().contains(HARSH) {
        DELETED.lock().unwrap().push(path);
    }
    let real = real();
    (*real).xDelete.unwrap()(real, name, sync_folder)
}

/// A folder on such a drive.
struct Drive(PathBuf);

impl Drive {
    fn new(name: &str) -> Self {
        static PLUGGED_IN: Once = Once::new();
        PLUGGED_IN.call_once(|| unsafe {
            ffi::sqlite3_initialize();
            let real = &*ffi::sqlite3_vfs_find(std::ptr::null());
            let shim = ffi::sqlite3_vfs {
                zName: c"power".as_ptr(),
                pNext: std::ptr::null_mut(),
                pAppData: real.zName as *mut _,
                xOpen: Some(open),
                xDelete: Some(delete),
                ..*real
            };
            let shim = Box::leak(Box::new(shim));
            assert_eq!(ffi::sqlite3_vfs_register(shim, 1), ffi::SQLITE_OK);
        });
        let folder = std::env::temp_dir().join(format!("{MARK}-{}-{name}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }

    fn file(&self) -> String {
        self.0.join("a.db").to_string_lossy().into_owned()
    }

    /// How many rows of `table` are there after the power has failed now.
    fn left(&self, table: &str) -> i64 {
        let after = self.0.join("after");
        fs::create_dir_all(&after).unwrap();
        for end in ["", "-wal", "-journal"] {
            let copy = on_drive(Path::new(&format!("{}{end}", self.file())));
            if copy.exists() {
                fs::copy(copy, after.join(format!("a.db{end}"))).unwrap();
            }
        }
        let conn = Connection::open(after.join("a.db")).unwrap();
        let count = conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| row.get(0));
        let whole: String = conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))
            .unwrap();
        assert_eq!(whole, "ok");
        drop(conn);
        fs::remove_dir_all(after).unwrap();
        count.unwrap_or(0)
    }
}

impl Drop for Drive {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn join(drive: &Drive, mode: Mode, synchronous: Synchronous) -> std::sync::Arc<Opening> {
    let opening =
        Opening::join(&drive.file(), Wish { mode, synchronous, ..Wish::plain(false) }).unwrap();
    write(&opening, "CREATE TABLE IF NOT EXISTS t (x)");
    opening
}

fn write(opening: &Opening, sql: &str) {
    opening
        .write(PATIENCE, Steps::One, |writing| -> Result<(), VaultError> {
            Ok(writing.execute_batch(sql)?)
        })
        .unwrap();
}

#[test]
fn full_keeps_every_commit_with_and_without_a_log() {
    for mode in [Mode::Write, Mode::WriteNoWal] {
        for synchronous in ALL {
            let drive = Drive::new(&format!("{HARSH}{mode:?}{synchronous:?}"));
            let opening = join(&drive, mode, synchronous);
            write(&opening, "INSERT INTO t VALUES (1)");
            write(&opening, "INSERT INTO t VALUES (2)");
            let left = drive.left("t");
            match synchronous {
                Synchronous::Normal => assert!(left < 2, "{mode:?}: {left}"),
                Synchronous::Full => assert_eq!(left, 2, "{mode:?}"),
            }
        }
    }
}

#[test]
fn whoever_asks_for_full_later_gets_it_for_the_whole_file() {
    let drive = Drive::new("later");
    let first = join(&drive, Mode::Write, Synchronous::Normal);
    write(&first, "INSERT INTO t VALUES (1)");
    assert_eq!(drive.left("t"), 0);

    let second = join(&drive, Mode::Write, Synchronous::Full);
    write(&first, "INSERT INTO t VALUES (2)");
    assert_eq!(drive.left("t"), 2);

    // The one that asks for less changes nothing, and nor does the end of the other.
    let third = join(&drive, Mode::Write, Synchronous::Normal);
    drop(second);
    write(&third, "INSERT INTO t VALUES (3)");
    assert_eq!(drive.left("t"), 3);
}

#[test]
fn whoever_asks_for_full_within_a_batch_gets_it_for_that_batch() {
    let drive = Drive::new("batch");
    let opening = join(&drive, Mode::Write, Synchronous::Normal);
    let batch = opening
        .begin_batch(Duration::from_secs(1), "me".into(), false)
        .unwrap();
    let joined = join(&drive, Mode::Write, Synchronous::Full);
    write(&joined, "INSERT INTO t VALUES (1)");
    batch.end(true).unwrap();
    assert_eq!(drive.left("t"), 1);
}

#[test]
fn the_tables_of_the_rust_side_take_the_setting() {
    for synchronous in ALL {
        let kept = i64::from(synchronous == Synchronous::Full);

        let drive = Drive::new(&format!("kv{synchronous:?}"));
        let options = KVaultOptions::default().synchronous(synchronous);
        let kv = KVault::open_with(&drive.file(), options).unwrap();
        kv.put(b"a", b"1").unwrap();
        assert_eq!(drive.left("kv"), kept);

        let drive = Drive::new(&format!("columns{synchronous:?}"));
        let columns = ColumnVault::open(&drive.file(), false)
            .and_then(|columns| columns.with_synchronous(synchronous))
            .unwrap();
        columns.create("a", "i64", 8, 1024).unwrap();
        assert_eq!(drive.left("kvault_col_columns"), kept);

        let drive = Drive::new(&format!("text{synchronous:?}"));
        let text = TextVault::open(&drive.file(), "texts", None, false)
            .and_then(|text| text.with_synchronous(synchronous))
            .unwrap();
        text.insert(&["some words"], b"1").unwrap();
        assert_eq!(drive.left("texts_values"), kept);
    }
}

#[test]
fn a_setting_is_found_by_its_name() {
    for synchronous in ALL {
        assert_eq!(Synchronous::from_name(synchronous.name()), Some(synchronous));
    }
    assert_eq!(Synchronous::from_name("FULL"), Some(Synchronous::Full));
    assert_eq!(Synchronous::from_name("extra"), None);
}

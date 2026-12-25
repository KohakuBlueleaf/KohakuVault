//! What a file is, whatever it is called.

use std::path::Path;

/// Tells one file from another: by what the file system says, else by its path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FileKey {
    Id(u64, [u8; 16]),
    Path(String),
}

/// The key of the file at `path`; `None` when there is none.
pub(crate) fn file_key(path: &Path) -> Option<FileKey> {
    if !path.exists() {
        return None;
    }
    if let Some((volume, id)) = system_id(path) {
        return Some(FileKey::Id(volume, id));
    }
    let whole = std::fs::canonicalize(path).ok()?;
    Some(FileKey::Path(whole.to_string_lossy().into_owned()))
}

// Opening the file here would drop the locks this process has on it.
#[cfg(unix)]
fn system_id(path: &Path) -> Option<(u64, [u8; 16])> {
    use std::os::unix::fs::MetadataExt;
    let found = std::fs::metadata(path).ok()?;
    let mut id = [0; 16];
    id[..8].copy_from_slice(&found.ino().to_le_bytes());
    Some((found.dev(), id))
}

#[cfg(windows)]
fn system_id(path: &Path) -> Option<(u64, [u8; 16])> {
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    #[derive(Default)]
    struct FileIdInfo {
        volume: u64,
        id: [u8; 16],
    }
    const FILE_ID_INFO: i32 = 18;
    const SHARE_ALL: u32 = 7;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            file: *mut c_void,
            class: i32,
            info: *mut c_void,
            size: u32,
        ) -> i32;
    }

    // No access is asked for, so nobody who has the file open is in the way.
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .share_mode(SHARE_ALL)
        .open(path)
        .ok()?;
    let mut info = FileIdInfo::default();
    let good = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle().cast(),
            FILE_ID_INFO,
            (&mut info as *mut FileIdInfo).cast(),
            std::mem::size_of::<FileIdInfo>() as u32,
        )
    };
    (good != 0 && info.id != [0; 16]).then_some((info.volume, info.id))
}

#[cfg(not(any(unix, windows)))]
fn system_id(_path: &Path) -> Option<(u64, [u8; 16])> {
    None
}

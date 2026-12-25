use std::sync::Arc;
use std::time::Duration;

use super::*;
use crate::kv::cache::KvCache;

const SHORT: Duration = Duration::from_millis(50);

struct Folder(std::path::PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let folder =
            std::env::temp_dir().join(format!("kohakuvault-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        Self(folder)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn table(opening: &Opening, name: &str) -> Arc<Waiting> {
    opening
        .write(SHORT, Steps::Several, |writing| -> Result<(), VaultError> {
            Ok(writing.make(format!(
                "CREATE TABLE IF NOT EXISTS {name} (key BLOB PRIMARY KEY, value BLOB NOT NULL)"
            ))?)
        })
        .unwrap();
    let waiting = Arc::new(Waiting::new(name));
    opening.add_kv(&waiting);
    waiting
}

fn put(opening: &Opening, kv: &Arc<Waiting>, key: &str) -> Result<(), VaultError> {
    opening.write(SHORT, Steps::One, |writing| {
        writing.execute(&crate::kv::cache::upsert_sql(&kv.table), (key.as_bytes(), b"v"))?;
        writing.wrote(kv, key.as_bytes());
        Ok(())
    })
}

fn count(opening: &Opening, name: &str) -> i64 {
    opening
        .read(SHORT, false, |conn| -> Result<i64, VaultError> {
            Ok(conn.query_row(&format!("SELECT COUNT(*) FROM {name}"), [], |row| row.get(0))?)
        })
        .unwrap()
}

#[test]
fn a_file_is_opened_once_for_equal_wishes() {
    let folder = Folder::new("once");
    let path = folder.file("one.db");
    let one = Opening::join(&path, Wish::plain(false)).unwrap();
    let mut greedy = Wish::plain(false);
    greedy.sizes.cache_kb = 20_000;
    let other = Opening::join(&path, greedy).unwrap();
    assert!(Arc::ptr_eq(&one, &other));
    table(&one, "a");
    let cache: i64 = one
        .peek(SHORT, |conn| Ok(conn.pragma_query_value(None, "cache_size", |row| row.get(0))?))
        .unwrap();
    assert_eq!(cache, -20_000);

    let reading = Opening::join(&path, Wish::plain(true)).unwrap();
    assert!(!Arc::ptr_eq(&one, &reading));
    drop((one, other, reading));
    // Closed with its last user, or Windows would refuse this.
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_batch_is_seen_by_others_after_its_end() {
    let folder = Folder::new("batch");
    let opening = Opening::join(&folder.file("a.db"), Wish::plain(false)).unwrap();
    let (a, b) = (table(&opening, "a"), table(&opening, "b"));
    let batch = opening.begin_batch(SHORT, "me".into(), true).unwrap();
    put(&opening, &a, "1").unwrap();
    put(&opening, &b, "1").unwrap();
    assert_eq!((count(&opening, "a"), count(&opening, "b")), (1, 1));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert_eq!(count(&opening, "a"), 0);
            match put(&opening, &a, "2").unwrap_err() {
                VaultError::Busy { holder, .. } => assert_eq!(holder, "me"),
                other => panic!("{other}"),
            }
        });
    });
    batch.end(true).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| assert_eq!((count(&opening, "a"), count(&opening, "b")), (1, 1)));
    });
}

#[test]
fn what_is_taken_back_leaves_nothing_but_its_tables() {
    let folder = Folder::new("back");
    let opening = Opening::join(&folder.file("a.db"), Wish::plain(false)).unwrap();
    let a = table(&opening, "a");
    let outer = opening.begin_batch(SHORT, "me".into(), true).unwrap();
    put(&opening, &a, "1").unwrap();
    let inner = opening.begin_batch(SHORT, "me".into(), true).unwrap();
    let late = table(&opening, "late");
    put(&opening, &late, "1").unwrap();
    put(&opening, &a, "2").unwrap();
    drop(inner);
    assert_eq!((count(&opening, "a"), count(&opening, "late")), (1, 0));
    put(&opening, &late, "2").unwrap();
    outer.end(false).unwrap();
    assert_eq!((count(&opening, "a"), count(&opening, "late")), (0, 0));
}

#[test]
fn a_flush_is_one_commit_for_all_tables_or_none() {
    let folder = Folder::new("flush");
    let opening = Opening::join(&folder.file("a.db"), Wish::plain(false)).unwrap();
    let (a, b) = (table(&opening, "a"), table(&opening, "b"));
    put(&opening, &b, "gone").unwrap();
    for kv in [&a, &b] {
        *kv.cache.lock().unwrap() = Some(KvCache::new(1000, 1000));
    }
    let admit = |kv: &Waiting, key: &[u8], entry: Entry| {
        kv.cache
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .admit(key, entry, opening.group_now())
            .unwrap();
    };
    admit(&a, b"1", Some(Arc::new(vec![1])));
    admit(&b, b"gone", None);
    let refuse = |sql: &str| {
        opening
            .write(SHORT, Steps::Several, |conn| Ok::<_, VaultError>(conn.execute_batch(sql)?))
            .unwrap();
    };
    refuse("CREATE TRIGGER refuse BEFORE DELETE ON b BEGIN SELECT RAISE(ABORT, 'refused'); END");
    assert!(opening.flush(SHORT, &opening.kvs(), false).is_err());
    assert_eq!((count(&opening, "a"), count(&opening, "b")), (0, 1));
    assert!(!a.is_empty() && !b.is_empty());

    refuse("DROP TRIGGER refuse");
    assert_eq!(opening.flush(SHORT, &opening.kvs(), false).unwrap(), 2);
    assert_eq!((count(&opening, "a"), count(&opening, "b")), (1, 0));
    assert!(a.is_empty() && b.is_empty());
}

#[test]
fn a_group_is_written_after_its_end_and_others_before() {
    let folder = Folder::new("group");
    let opening = Opening::join(&folder.file("a.db"), Wish::plain(false)).unwrap();
    let (a, b) = (table(&opening, "a"), table(&opening, "b"));
    for kv in [&a, &b] {
        *kv.cache.lock().unwrap() = Some(KvCache::new(1000, 1000));
    }
    let admit = |kv: &Waiting, key: &[u8]| {
        let mut cache = kv.cache.lock().unwrap();
        let (group, value) = (opening.group_now(), Some(Arc::new(vec![1])));
        cache.as_mut().unwrap().admit(key, value, group).unwrap();
    };
    let group = opening.begin_group(false);
    admit(&a, b"1");
    let within = opening.begin_group(false);
    admit(&b, b"1");
    drop(within);
    let apart = opening.begin_group(true);
    admit(&b, b"apart");
    drop(apart);
    assert!(opening.begin_batch(SHORT, "me".into(), true).is_err());
    std::thread::scope(|scope| {
        scope.spawn(|| {
            admit(&a, b"other");
            assert_eq!(opening.flush(SHORT, &opening.kvs(), false).unwrap(), 2);
        });
    });
    assert_eq!((count(&opening, "a"), count(&opening, "b")), (1, 1));
    assert_eq!(opening.flush(SHORT, &opening.kvs(), false).unwrap(), 0);
    drop(group);
    assert_eq!(opening.flush(SHORT, &opening.kvs(), false).unwrap(), 2);
    assert_eq!((count(&opening, "a"), count(&opening, "b")), (2, 2));
}

#[test]
fn a_full_file_ends_the_batch() {
    let folder = Folder::new("full");
    let opening = Opening::join(&folder.file("a.db"), Wish::plain(false)).unwrap();
    let a = table(&opening, "a");
    opening
        .peek(SHORT, |conn| {
            let pages: i64 = conn.pragma_query_value(None, "page_count", |row| row.get(0))?;
            let limit = format!("PRAGMA max_page_count = {}", pages + 2);
            Ok(conn.query_row(&limit, [], |_| Ok(()))?)
        })
        .unwrap();
    let batch = opening.begin_batch(SHORT, "me".into(), true).unwrap();
    put(&opening, &a, "small").unwrap();
    let refused = opening.write(SHORT, Steps::Several, |conn| -> Result<(), VaultError> {
        conn.execute("INSERT INTO a VALUES (x'00', zeroblob(200000))", [])?;
        Ok(())
    });
    assert!(refused.is_err());
    assert!(matches!(put(&opening, &a, "later"), Err(VaultError::BatchFailed(_))));
    assert!(matches!(batch.end(true), Err(VaultError::BatchFailed(_))));
    assert_eq!(count(&opening, "a"), 0);
    put(&opening, &a, "after").unwrap();
    assert_eq!(count(&opening, "a"), 1);
}

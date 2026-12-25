//! KV overlays. The writer connection serializes batch publication and retirement.

#![cfg_attr(not(feature = "python"), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rusqlite::{params, Connection};

use crate::common::CacheError;

pub(crate) type SharedValue = Arc<Vec<u8>>;
/// What waits for one key: a value, or its deletion.
pub(crate) type Entry = Option<SharedValue>;
pub(crate) type CacheMap = BTreeMap<Vec<u8>, Entry>;

pub(crate) fn same_entry(one: &Entry, other: &Entry) -> bool {
    match (one, other) {
        (Some(one), Some(other)) => Arc::ptr_eq(one, other),
        (None, None) => true,
        _ => false,
    }
}

fn size_of(key: &[u8], entry: &Entry) -> usize {
    key.len() + entry.as_ref().map_or(0, |value| value.len())
}

pub(crate) struct FlushBatch {
    pub(crate) map: CacheMap,
    bytes: usize,
}

impl FlushBatch {
    /// Write everything into `table`; the caller has a transaction open.
    pub(crate) fn write(&self, conn: &Connection, table: &str) -> rusqlite::Result<()> {
        let mut upsert = conn.prepare_cached(&upsert_sql(table))?;
        let mut delete = None;
        for (key, entry) in &self.map {
            match entry {
                Some(value) => upsert.execute(params![key, value.as_slice()])?,
                None => {
                    if delete.is_none() {
                        delete = Some(conn.prepare_cached(&delete_sql(table))?);
                    }
                    delete
                        .as_mut()
                        .map_or(Ok(0), |delete| delete.execute([key]))?
                }
            };
        }
        Ok(())
    }
}

pub(crate) fn upsert_sql(table: &str) -> String {
    format!(
        "INSERT INTO {table}(key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value"
    )
}

pub(crate) fn delete_sql(table: &str) -> String {
    format!("DELETE FROM {table} WHERE key = ?1")
}

/// The rows of one table that wait for their commit, as its opening sees them.
pub(crate) struct Waiting {
    pub(crate) table: Arc<str>,
    pub(crate) cache: Mutex<Option<KvCache>>,
    /// Nothing is flushed while this is set.
    pub(crate) locked: AtomicBool,
    /// Flushed in one commit with the other tables that have this set.
    pub(crate) together: AtomicBool,
}

impl Waiting {
    pub(crate) fn new(table: &str) -> Self {
        Self {
            table: table.into(),
            cache: Mutex::new(None),
            locked: AtomicBool::new(false),
            together: AtomicBool::new(false),
        }
    }

    pub(crate) fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Relaxed)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.cache
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(KvCache::is_empty)
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.cache.lock().unwrap().is_some()
    }

    /// Drop what waits for `key` if it is still `entry`.
    pub(crate) fn retire(&self, key: &[u8], entry: &Entry) {
        if let Some(cache) = self.cache.lock().unwrap().as_mut() {
            if cache.map.get(key).is_some_and(|now| same_entry(now, entry)) {
                cache.remove(key);
            }
        }
    }
}

/// Which entries a page needs, and up to which key they are all of them.
pub(crate) struct Page {
    pub(crate) map: CacheMap,
    pub(crate) complete_to: Option<Vec<u8>>,
}

pub(crate) struct KvCache {
    // Kept ordered so each scan copies only its requested page of references.
    pub(crate) map: CacheMap,
    pending_bytes: usize,
    /// The group of each entry that was put in within one.
    grouped: HashMap<Vec<u8>, u64>,
    inflight: Option<Arc<FlushBatch>>,
    cap_bytes: usize,
    flush_threshold: usize,
    /// Whether deletions wait as well.
    pub(crate) deletions: bool,
}

impl KvCache {
    pub(crate) fn new(cap_bytes: usize, flush_threshold: usize) -> Self {
        Self {
            map: BTreeMap::new(),
            pending_bytes: 0,
            grouped: HashMap::new(),
            inflight: None,
            cap_bytes,
            flush_threshold,
            deletions: false,
        }
    }

    pub(crate) fn stats(&self) -> (usize, usize, usize) {
        (
            self.map.len(),
            self.inflight.as_ref().map_or(0, |batch| batch.map.len()),
            self.pending_bytes + self.inflight.as_ref().map_or(0, |batch| batch.bytes),
        )
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.map.is_empty() && self.inflight.is_none()
    }

    pub(crate) fn should_flush(&self) -> bool {
        self.pending_bytes >= self.flush_threshold
    }

    pub(crate) fn insert(&mut self, key: &[u8], value: &SharedValue) -> Result<(), CacheError> {
        self.admit(key, Some(Arc::clone(value)), None)
    }

    /// Take in a value, or with `None` a deletion, for the open `group` if any.
    pub(crate) fn admit(
        &mut self,
        key: &[u8],
        entry: Entry,
        group: Option<u64>,
    ) -> Result<(), CacheError> {
        let size = size_of(key, &entry);
        if size > self.cap_bytes {
            return Err(CacheError::ValueTooLarge);
        }
        let replaced = self.map.get(key).map_or(0, |old| size_of(key, old));
        let projected = (self.stats().2 - replaced).saturating_add(size);
        if projected > self.cap_bytes {
            return Err(CacheError::NeedFlush);
        }
        self.pending_bytes = self.pending_bytes - replaced + size;
        self.map.insert(key.to_vec(), entry);
        match group {
            Some(group) => {
                self.grouped.insert(key.to_vec(), group);
            }
            None if self.grouped.is_empty() => {}
            None => {
                self.grouped.remove(key);
            }
        }
        Ok(())
    }

    /// Whether an entry was put in within a group, which may have ended since.
    pub(crate) fn has_grouped(&self) -> bool {
        !self.grouped.is_empty()
    }

    /// What waits for `key`; `None` when nothing does.
    pub(crate) fn look(&self, key: &[u8]) -> Option<Entry> {
        self.map
            .get(key)
            .or_else(|| self.inflight.as_ref().and_then(|batch| batch.map.get(key)))
            .cloned()
    }

    pub(crate) fn remove(&mut self, key: &[u8]) -> Option<Entry> {
        let entry = self.map.remove(key)?;
        self.pending_bytes -= size_of(key, &entry);
        self.grouped.remove(key);
        Some(entry)
    }

    pub(crate) fn take_pending(&mut self) -> CacheMap {
        self.pending_bytes = 0;
        self.grouped.clear();
        std::mem::take(&mut self.map)
    }

    pub(crate) fn keys(&self) -> Vec<Vec<u8>> {
        let pending = self.map.keys();
        let inflight = self.inflight.iter().flat_map(|batch| batch.map.keys());
        pending
            .chain(inflight)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .cloned()
            .collect()
    }

    /// Entries after `after` with `prefix`, until `limit` values are among them.
    pub(crate) fn page(
        &self,
        prefix: Option<&[u8]>,
        after: Option<&[u8]>,
        limit: Option<usize>,
    ) -> Page {
        let lower = match (prefix, after) {
            (Some(prefix), Some(after)) if after < prefix => Included(prefix),
            (_, Some(after)) => Excluded(after),
            (Some(prefix), None) => Included(prefix),
            (None, None) => Unbounded,
        };
        fn within<'a>(
            map: &'a CacheMap,
            lower: std::ops::Bound<&[u8]>,
            prefix: Option<&'a [u8]>,
        ) -> impl Iterator<Item = (&'a Vec<u8>, &'a Entry)> {
            map.range::<[u8], _>((lower, Unbounded))
                .take_while(move |(key, _)| prefix.is_none_or(|prefix| key.starts_with(prefix)))
        }

        let mut older = self
            .inflight
            .iter()
            .flat_map(|batch| within(&batch.map, lower, prefix))
            .peekable();
        let mut newer = within(&self.map, lower, prefix).peekable();
        let mut page = Page { map: BTreeMap::new(), complete_to: None };
        let mut values = 0;
        // Pending entries hide those in flight for the same key.
        loop {
            let next = match (older.peek(), newer.peek()) {
                (None, None) => break,
                (Some(_), None) => older.next(),
                (None, Some(_)) => newer.next(),
                (Some((old, _)), Some((new, _))) => match old.cmp(new) {
                    std::cmp::Ordering::Less => older.next(),
                    std::cmp::Ordering::Greater => newer.next(),
                    std::cmp::Ordering::Equal => {
                        older.next();
                        newer.next()
                    }
                },
            };
            let Some((key, entry)) = next else { break };
            page.map.insert(key.clone(), entry.clone());
            values += usize::from(entry.is_some());
            if Some(values) == limit {
                page.complete_to = Some(key.clone());
                break;
            }
        }
        page
    }

    /// Take out what is to be written now: all but the entries of `open` groups.
    // The caller must hold the writer connection until finish_flush completes.
    pub(crate) fn begin_flush(&mut self, open: &HashSet<u64>) -> Option<Arc<FlushBatch>> {
        debug_assert!(self.inflight.is_none());
        self.grouped.retain(|_, group| open.contains(group));
        let mut map = std::mem::take(&mut self.map);
        let mut bytes = std::mem::take(&mut self.pending_bytes);
        for key in self.grouped.keys() {
            if let Some((key, entry)) = map.remove_entry(key) {
                let size = size_of(&key, &entry);
                bytes -= size;
                self.pending_bytes += size;
                self.map.insert(key, entry);
            }
        }
        if map.is_empty() {
            return None;
        }
        let batch = Arc::new(FlushBatch { map, bytes });
        self.inflight = Some(Arc::clone(&batch));
        Some(batch)
    }

    // Return retired storage so its destruction happens outside the cache lock.
    pub(crate) fn finish_flush(&mut self, committed: bool) -> Option<Arc<FlushBatch>> {
        let batch = self.inflight.take()?;
        if committed {
            return Some(batch);
        }
        for (key, entry) in &batch.map {
            if !self.map.contains_key(key) {
                self.pending_bytes += size_of(key, entry);
                self.map.insert(key.clone(), entry.clone());
            }
        }
        Some(batch)
    }
}

type Rows = Vec<(Vec<u8>, SharedValue)>;

/// One page of a table in the order of its keys, with what waits laid over it.
///
/// `waiting` gives the entries after a key, `stored` the rows of the file after it.
pub(crate) fn merged_page<E>(
    limit: Option<usize>,
    after: Option<Vec<u8>>,
    waiting: impl Fn(Option<&[u8]>, Option<usize>) -> Page,
    mut stored: impl FnMut(Option<&[u8]>, Option<usize>) -> Result<Rows, E>,
) -> Result<Rows, E> {
    let mut found = Rows::new();
    let mut after = after;
    loop {
        let left = limit.map(|limit| limit - found.len());
        // What waits is read first: a row that is committed in between is then in the file.
        let page = waiting(after.as_deref(), left);
        let rows = stored(after.as_deref(), left)?;
        if page.map.is_empty() {
            found.extend(rows);
            return Ok(found);
        }

        let stored_to = match left {
            Some(left) if rows.len() == left => rows.last().map(|(key, _)| key.clone()),
            _ => None,
        };
        let complete_to = match (page.complete_to, stored_to) {
            (Some(one), Some(other)) => Some(one.min(other)),
            (one, other) => one.or(other),
        };
        let mut merged: CacheMap = rows
            .into_iter()
            .map(|(key, value)| (key, Some(value)))
            .collect();
        merged.extend(page.map);
        found.extend(
            merged
                .into_iter()
                .take_while(|(key, _)| complete_to.as_ref().is_none_or(|end| key <= end))
                .filter_map(|(key, entry)| entry.map(|value| (key, value)))
                .take(left.unwrap_or(usize::MAX)),
        );
        // Deletions that wait can leave a page short although more rows follow.
        if complete_to.is_none() || Some(found.len()) == limit {
            return Ok(found);
        }
        after = complete_to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_insert_and_limits() {
        let mut cache = KvCache::new(100, 50);
        assert!(cache.is_empty());
        assert!(!cache.should_flush());
        cache.insert(b"k1", &Arc::new(vec![0; 40])).unwrap();
        assert_eq!(cache.stats(), (1, 0, 42));
        assert!(!cache.is_empty());
        assert!(matches!(
            cache.insert(b"large", &Arc::new(vec![0; 200])),
            Err(CacheError::ValueTooLarge)
        ));
        assert!(matches!(
            cache.insert(b"k2", &Arc::new(vec![0; 70])),
            Err(CacheError::NeedFlush)
        ));
        cache.insert(b"k1", &Arc::new(vec![1; 50])).unwrap();
        assert!(cache.should_flush());
        assert_eq!(cache.stats(), (1, 0, 52));
    }

    #[test]
    fn committed_batch_retires_without_losing_pending() {
        let mut cache = KvCache::new(1000, 500);
        cache
            .insert(b"key1", &Arc::new(b"value1".to_vec()))
            .unwrap();
        cache
            .insert(b"key2", &Arc::new(b"value2".to_vec()))
            .unwrap();
        let batch = cache.begin_flush(&HashSet::new()).unwrap();
        assert_eq!(batch.map.len(), 2);
        assert_eq!(cache.stats(), (0, 2, 20));
        assert_eq!(cache.look(b"key1").unwrap().unwrap().as_slice(), b"value1");
        drop(batch);
        drop(cache.finish_flush(true));
        assert!(cache.is_empty());
        assert_eq!(cache.stats(), (0, 0, 0));
    }

    #[test]
    fn failed_batch_preserves_newest_and_counts_inflight() {
        let mut cache = KvCache::new(100, 100);
        cache.insert(b"k", &Arc::new(vec![0; 40])).unwrap();
        cache.admit(b"gone", None, None).unwrap();
        drop(cache.begin_flush(&HashSet::new()));
        cache.insert(b"k", &Arc::new(vec![1; 40])).unwrap();
        assert_eq!(cache.stats(), (1, 2, 86));
        assert!(matches!(
            cache.insert(b"other", &Arc::new(vec![0; 20])),
            Err(CacheError::NeedFlush)
        ));
        cache.finish_flush(false);
        assert_eq!(cache.stats(), (2, 0, 45));
        assert_eq!(cache.look(b"k").unwrap().unwrap().as_slice(), &[1; 40]);
        assert!(cache.look(b"gone").unwrap().is_none());
    }

    /// Every page size gives the same rows as a plain map does.
    #[test]
    fn pages_go_on_behind_deletions_that_wait() {
        let mut cache = KvCache::new(1 << 20, 1 << 20);
        let mut file: BTreeMap<Vec<u8>, SharedValue> = BTreeMap::new();
        for number in 0..60u8 {
            if number % 2 == 0 {
                file.insert(vec![number], Arc::new(vec![1]));
            }
        }
        for number in 0..60u8 {
            match number % 7 {
                0..=3 => cache.admit(&[number], None, None).unwrap(),
                4 => cache.insert(&[number], &Arc::new(vec![2])).unwrap(),
                _ => {}
            }
            if number == 30 {
                cache.begin_flush(&HashSet::new());
            }
        }
        let mut expected = file.clone();
        for key in cache.keys() {
            match cache.look(&key).unwrap() {
                Some(value) => expected.insert(key, value),
                None => expected.remove(&key),
            };
        }
        for limit in [Some(1), Some(2), Some(5), Some(100), None] {
            let (mut seen, mut after) = (Rows::new(), None);
            loop {
                let page = merged_page::<()>(
                    limit,
                    after.clone(),
                    |after, limit| cache.page(None, after, limit),
                    |after, limit| {
                        let rows = file
                            .iter()
                            .filter(|(key, _)| after.is_none_or(|after| key.as_slice() > after))
                            .take(limit.unwrap_or(usize::MAX));
                        Ok(rows
                            .map(|(key, value)| (key.clone(), value.clone()))
                            .collect())
                    },
                )
                .unwrap();
                after = page.last().map(|(key, _)| key.clone());
                let full = Some(page.len()) == limit;
                seen.extend(page);
                if !full {
                    break;
                }
            }
            assert_eq!(seen, expected.clone().into_iter().collect::<Rows>(), "{limit:?}");
        }
    }
}

//! Rows that wait in memory and are to be committed together.
//!
//! What a thread lets wait while it has a group open is left out of every flush until
//! the group ends. Rows of others are written meanwhile.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;

use super::gate::{this_task, this_thread};
use super::Opening;

/// A stretch of one thread and task in which rows belong to a group, or to none.
struct Place {
    number: u64,
    who: (u64, u64),
    group: Option<u64>,
}

#[derive(Default)]
struct State {
    places: Vec<Place>,
    open: HashSet<u64>,
    numbers: u64,
}

#[derive(Default)]
pub(super) struct Groups {
    state: Mutex<State>,
    places: AtomicUsize,
}

fn me() -> (u64, u64) {
    (this_thread(), this_task())
}

impl State {
    fn now(&self, who: (u64, u64)) -> Option<u64> {
        let last = self.places.iter().rev().find(|place| place.who == who);
        last.and_then(|place| place.group)
    }
}

impl Groups {
    /// The group that rows of this thread and task belong to now.
    pub(super) fn now(&self) -> Option<u64> {
        if self.places.load(Ordering::Acquire) == 0 {
            return None;
        }
        let who = me();
        self.state.lock().now(who)
    }

    /// The groups that have not ended.
    pub(super) fn open(&self) -> HashSet<u64> {
        if self.places.load(Ordering::Acquire) == 0 {
            return HashSet::new();
        }
        self.state.lock().open.clone()
    }

    fn enter(&self, apart: bool) -> u64 {
        let who = me();
        let mut state = self.state.lock();
        state.numbers += 1;
        let number = state.numbers;
        let group = if apart {
            None
        } else {
            Some(state.now(who).unwrap_or(number))
        };
        if group == Some(number) {
            state.open.insert(number);
        }
        state.places.push(Place { number, who, group });
        self.places.store(state.places.len(), Ordering::Release);
        number
    }

    fn leave(&self, number: u64) {
        let mut state = self.state.lock();
        state.open.remove(&number);
        state.places.retain(|place| place.number != number);
        self.places.store(state.places.len(), Ordering::Release);
    }
}

/// Ends its group, or its stretch without one, when it is dropped.
pub(crate) struct OpenGroup {
    opening: Arc<Opening>,
    number: u64,
}

impl Drop for OpenGroup {
    fn drop(&mut self) {
        self.opening.groups.leave(self.number);
    }
}

impl Opening {
    /// Let what this thread and task put into the waiting rows from now on be committed
    /// together. Within a group it goes on; with `apart` it belongs to none.
    pub(crate) fn begin_group(self: &Arc<Self>, apart: bool) -> OpenGroup {
        OpenGroup { opening: Arc::clone(self), number: self.groups.enter(apart) }
    }

    /// The group that rows of this thread and task belong to now.
    pub(crate) fn group_now(&self) -> Option<u64> {
        self.groups.now()
    }
}

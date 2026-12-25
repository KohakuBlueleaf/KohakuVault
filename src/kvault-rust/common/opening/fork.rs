//! What a fork must not cut in two.
//!
//! SQLite has locks and lists of its own that all files of a process share. A child has a
//! copy of them as they were at the fork, without the threads that would have gone on. So
//! work on connections is counted, and a fork waits a moment for it to end; a child whose
//! copy was made in the middle of such work opens no file.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How long a fork waits for running work.
const FORK_WAITS: Duration = Duration::from_millis(50);
/// How long new work waits for a fork.
const WORK_WAITS: Duration = Duration::from_millis(250);
pub(super) const PAUSE: Duration = Duration::from_micros(50);

/// How much work runs in this process now.
static RUNNING: AtomicIsize = AtomicIsize::new(0);
/// How many threads are about to fork.
static FORKING: AtomicUsize = AtomicUsize::new(0);
/// Whether this process is the copy of one in which work ran at that moment.
static CUT: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// How much of the work is this thread's.
    static DEPTH: Cell<isize> = const { Cell::new(0) };
}

fn begin(count: isize) {
    RUNNING.fetch_add(count, Ordering::SeqCst);
    DEPTH.set(DEPTH.get() + count);
}

fn end(count: isize) {
    DEPTH.set(DEPTH.get() - count);
    RUNNING.fetch_sub(count, Ordering::SeqCst);
}

/// Begin unless a fork is about to happen; one that is does not see this work.
fn try_begin(count: isize) -> bool {
    let within = DEPTH.get() > 0;
    if !within && FORKING.load(Ordering::SeqCst) > 0 {
        return false;
    }
    begin(count);
    if within || FORKING.load(Ordering::SeqCst) == 0 {
        return true;
    }
    end(count);
    false
}

fn begin_after_forks(count: isize) {
    let until = Instant::now() + WORK_WAITS;
    while !try_begin(count) {
        if Instant::now() >= until {
            return begin(count);
        }
        std::thread::sleep(PAUSE);
    }
}

/// Work on connections, for as long as this lives.
pub(super) struct Work(());

impl Work {
    /// Begin, after a fork that is about to happen.
    pub(super) fn new() -> Self {
        begin_after_forks(1);
        Self(())
    }

    /// Begin, or tell that a fork is about to happen. One that takes long since `waiting`
    /// is not waited for any more.
    pub(super) fn try_new(waiting: &mut Option<Instant>) -> Option<Self> {
        if try_begin(1) {
            return Some(Self(()));
        }
        let since = *waiting.get_or_insert_with(Instant::now);
        (since.elapsed() >= WORK_WAITS).then(|| {
            begin(1);
            Self(())
        })
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        end(1);
    }
}

/// Code of somebody else in the middle of work; no connection is used meanwhile.
#[cfg(feature = "python")]
pub(crate) struct Pause(isize);

#[cfg(feature = "python")]
impl Pause {
    pub(crate) fn new() -> Self {
        let depth = DEPTH.get();
        end(depth);
        Self(depth)
    }
}

#[cfg(feature = "python")]
impl Drop for Pause {
    fn drop(&mut self) {
        begin_after_forks(self.0);
    }
}

/// Whether SQLite is unusable here since the fork.
pub(super) fn was_cut() -> bool {
    CUT.load(Ordering::Acquire)
}

/// Let running work end, and none begin, before this thread forks.
#[cfg(feature = "python")]
pub(crate) fn before_fork() {
    FORKING.fetch_add(1, Ordering::SeqCst);
    let until = Instant::now() + FORK_WAITS;
    while RUNNING.load(Ordering::SeqCst) > DEPTH.get() && Instant::now() < until {
        std::thread::sleep(PAUSE);
    }
}

#[cfg(feature = "python")]
pub(crate) fn after_fork_in_parent() {
    FORKING.fetch_sub(1, Ordering::SeqCst);
}

/// Note in the child what it was given. Nothing of SQLite is called.
#[cfg(feature = "python")]
pub(crate) fn after_fork_in_child() {
    let cut = RUNNING.swap(0, Ordering::SeqCst) > 0;
    DEPTH.set(0);
    FORKING.store(0, Ordering::SeqCst);
    if cut || !super::registry::inherit() {
        CUT.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_within_work_ends_with_the_outer_one() {
        let outer = Work::new();
        let inner = Work::new();
        assert_eq!(DEPTH.get(), 2);
        drop(inner);
        assert_eq!(DEPTH.get(), 1);
        drop(outer);
        assert_eq!(DEPTH.get(), 0);
    }
}

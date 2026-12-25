//! Who may write to an opening now.
//!
//! One thread has the turn at a time: for one operation, or for a whole batch. The
//! others get it in the order in which they came.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::common::VaultError;

static THREADS: AtomicU64 = AtomicU64::new(1);
/// Names the asynchronous task that runs on this thread; 0 for none.
static TASK_NOW: OnceLock<fn() -> u64> = OnceLock::new();

thread_local! {
    static THREAD: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn this_thread() -> u64 {
    THREAD.with(|number| {
        if number.get() == 0 {
            number.set(THREADS.fetch_add(1, Ordering::Relaxed));
        }
        number.get()
    })
}

pub(crate) fn tell_tasks_apart(task_now: fn() -> u64) {
    let _ = TASK_NOW.set(task_now);
}

fn this_task() -> u64 {
    TASK_NOW.get().map_or(0, |task_now| task_now())
}

/// How a thread came to its turn.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entered {
    /// For one operation of its own.
    Alone,
    /// Within the batch that it has open.
    InBatch,
}

/// How long a value that is streamed in may stand still while others wait.
const STANDSTILL: Duration = Duration::from_secs(30);

/// Who has the turn for longer than one short operation.
#[derive(Clone, Default)]
struct Holder {
    who: String,
    /// When something last came of a value that is streamed in; `None` for a batch.
    moved: Option<Instant>,
}

impl Holder {
    /// Until when somebody waits who came at `came`.
    fn waited_for_until(&self, came: Instant, patience: Duration) -> Instant {
        match self.moved {
            Some(moved) => moved.max(came) + STANDSTILL,
            None => came + patience,
        }
    }

    fn refusal(&self, path: &str, patience: Duration) -> VaultError {
        let Self { who, moved } = self;
        let message = match moved {
            Some(_) => format!(
                "{path} is busy: {who} is streaming a value into it, and nothing came for {} seconds",
                STANDSTILL.as_secs()
            ),
            None => format!(
                "{path} is busy: {who} has a batch open on it and did not end it within {} seconds",
                patience.as_secs_f64()
            ),
        };
        VaultError::Busy { message, holder: who.clone() }
    }
}

#[derive(Default)]
struct State {
    // 0 while nobody has the turn.
    thread: u64,
    working: bool,
    holder: Option<Holder>,
    queue: VecDeque<u64>,
    tickets: u64,
}

#[derive(Default)]
pub(crate) struct Gate {
    state: Mutex<State>,
    freed: Condvar,
    batch_thread: AtomicU64,
    batch_task: AtomicU64,
}

/// The turn is taken by this very thread, further up in its stack.
fn reentered() -> VaultError {
    VaultError::Py("reentrant access from a stream callback is not supported".into())
}

impl Gate {
    /// Whether what this thread does now belongs to an open batch.
    pub(crate) fn in_batch(&self) -> bool {
        self.batch_thread.load(Ordering::Acquire) == this_thread() && self.is_task_of_batch()
    }

    pub(crate) fn has_batch(&self) -> bool {
        self.batch_thread.load(Ordering::Acquire) != 0
    }

    /// Whether this thread opened the batch, in this task or another one.
    pub(crate) fn is_batch_thread(&self) -> bool {
        self.batch_thread.load(Ordering::Acquire) == this_thread()
    }

    fn is_task_of_batch(&self) -> bool {
        let task = self.batch_task.load(Ordering::Acquire);
        task == 0 || task == this_task()
    }

    /// Wait for the turn. A batch of somebody else is waited for `patience`, a single
    /// operation until it is over.
    pub(crate) fn enter(&self, path: &str, patience: Duration) -> Result<Entered, VaultError> {
        if self.is_batch_thread() {
            return self.enter_batch(path);
        }
        let me = this_thread();
        let mut state = self.state.lock();
        if state.thread == me {
            return Err(reentered());
        }
        if state.thread == 0 && state.queue.is_empty() {
            state.thread = me;
            state.working = true;
            return Ok(Entered::Alone);
        }

        let ticket = state.tickets;
        state.tickets += 1;
        state.queue.push_back(ticket);
        let came = Instant::now();
        loop {
            if state.thread == 0 && state.queue.front() == Some(&ticket) {
                state.queue.pop_front();
                state.thread = me;
                state.working = true;
                return Ok(Entered::Alone);
            }
            let Some(holder) = &state.holder else {
                self.freed.wait(&mut state);
                continue;
            };
            let until = holder.waited_for_until(came, patience);
            if Instant::now() < until {
                self.freed.wait_until(&mut state, until);
                continue;
            }
            let refusal = holder.refusal(path, patience);
            state.queue.retain(|other| *other != ticket);
            self.freed.notify_all();
            return Err(refusal);
        }
    }

    fn enter_batch(&self, path: &str) -> Result<Entered, VaultError> {
        let mine = self.is_task_of_batch();
        let mut state = self.state.lock();
        if !mine {
            let by = state.holder.clone().unwrap_or_default().who;
            return Err(VaultError::Busy {
                message: format!(
                    "{path} is busy: {by} has a batch open on it, on this same thread. Waiting \
                     here would stop that batch as well. End a batch before the next await, or \
                     write from another thread"
                ),
                holder: by,
            });
        }
        if state.working {
            return Err(reentered());
        }
        state.working = true;
        Ok(Entered::InBatch)
    }

    /// Take the turn if nobody has it, or if it is this thread's own batch.
    pub(crate) fn try_enter(&self) -> Option<Entered> {
        if self.is_batch_thread() {
            return self.enter_batch("").ok();
        }
        let mut state = self.state.lock();
        if state.thread != 0 || !state.queue.is_empty() {
            return None;
        }
        state.thread = this_thread();
        state.working = true;
        Some(Entered::Alone)
    }

    /// Whether nobody has the turn, told without waiting.
    #[cfg(feature = "python")]
    pub(crate) fn is_free(&self) -> bool {
        self.state.try_lock().is_some_and(|state| state.thread == 0)
    }

    /// Give back what [`Self::enter`] gave.
    pub(crate) fn leave(&self, entered: Entered) {
        let mut state = self.state.lock();
        state.working = false;
        if entered == Entered::Alone {
            state.thread = 0;
            state.holder = None;
            self.freed.notify_all();
        }
    }

    /// Say that `who`, who has the turn, streams a value in, which can take long.
    pub(crate) fn announce_stream(&self, who: String) {
        let mut state = self.state.lock();
        if state.holder.is_none() {
            state.holder = Some(Holder { who, moved: Some(Instant::now()) });
            self.freed.notify_all();
        }
    }

    /// Something came of the value that is streamed in.
    pub(crate) fn stream_moved(&self) {
        if let Some(Holder { moved: Some(moved), .. }) = &mut self.state.lock().holder {
            *moved = Instant::now();
        }
    }

    /// Keep the turn of this thread for a batch; `who` names it to those who wait.
    pub(crate) fn hold(&self, who: String) {
        let task = this_task();
        let mut state = self.state.lock();
        state.working = false;
        state.holder = Some(Holder { who, moved: None });
        self.batch_task.store(task, Ordering::Release);
        self.batch_thread.store(state.thread, Ordering::Release);
        // Who waits for an operation without an end now waits for a batch.
        self.freed.notify_all();
    }

    /// End the turn that [`Self::hold`] kept.
    pub(crate) fn let_go(&self) {
        let mut state = self.state.lock();
        self.batch_thread.store(0, Ordering::Release);
        self.batch_task.store(0, Ordering::Release);
        state.holder = None;
        state.working = false;
        state.thread = 0;
        self.freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Arc};

    const SHORT: Duration = Duration::from_millis(30);

    #[test]
    fn those_who_wait_get_their_turn_in_order() {
        let gate = Arc::new(Gate::default());
        gate.enter("f", SHORT).unwrap();
        let (said, heard) = mpsc::channel();
        let mut others = Vec::new();
        for number in 0..4 {
            let (other, said) = (Arc::clone(&gate), said.clone());
            others.push(std::thread::spawn(move || {
                let entered = other.enter("f", SHORT).unwrap();
                said.send(number).unwrap();
                other.leave(entered);
            }));
            while gate.state.lock().queue.len() <= number {
                std::thread::yield_now();
            }
        }
        gate.leave(Entered::Alone);
        for other in others {
            other.join().unwrap();
        }
        assert_eq!(heard.try_iter().collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn a_batch_is_waited_for_only_so_long_and_named() {
        let gate = Arc::new(Gate::default());
        gate.enter("f", SHORT).unwrap();
        gate.hold("thread 'one'".into());
        let other = Arc::clone(&gate);
        let refused = std::thread::spawn(move || other.enter("f", SHORT).err().unwrap())
            .join()
            .unwrap();
        assert!(refused.to_string().contains("thread 'one'"));
        assert!(gate.enter("f", SHORT).unwrap() == Entered::InBatch);
        gate.leave(Entered::InBatch);
        gate.let_go();
        assert!(gate.enter("f", SHORT).unwrap() == Entered::Alone);
    }
}

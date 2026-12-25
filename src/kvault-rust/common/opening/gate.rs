//! Who may write to an opening now.
//!
//! One thread has the turn at a time: for one operation, or for a whole batch. The
//! others get it in the order in which they came. One that comes while they are only just
//! waiting may go first, so that two busy threads need not wake each other every time.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::fork::{Work, PAUSE};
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

/// How long those who wait may be overtaken.
const OVERTAKEN: Duration = Duration::from_micros(500);
/// How often a thread looks before it sleeps.
const LOOKS: u32 = 10;
const LOOKS_AGAIN: Duration = Duration::from_millis(20);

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

struct Waiter {
    ticket: u64,
    came: Instant,
    wake: Arc<Condvar>,
    /// Whether it was woken and has not looked yet.
    woken: bool,
}

impl Waiter {
    fn call(&mut self) {
        if !self.woken {
            self.woken = true;
            self.wake.notify_one();
        }
    }
}

#[derive(Default)]
struct State {
    // 0 while nobody has the turn.
    thread: u64,
    working: bool,
    holder: Option<Holder>,
    queue: VecDeque<Waiter>,
    tickets: u64,
}

impl State {
    /// Whether somebody who does not wait yet may have the turn.
    fn is_open(&self) -> bool {
        let first = self.queue.front();
        self.thread == 0 && first.is_none_or(|first| first.came.elapsed() <= OVERTAKEN)
    }

    fn take(&mut self, thread: u64) -> Entered {
        self.thread = thread;
        self.working = true;
        Entered::Alone
    }

    fn call_first(&mut self) {
        if let Some(first) = self.queue.front_mut() {
            first.call();
        }
    }

    fn free(&mut self) {
        self.working = false;
        self.thread = 0;
        self.holder = None;
        self.call_first();
    }
}

#[derive(Default)]
pub(crate) struct Gate {
    state: Mutex<State>,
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

    /// Wait for the turn, and begin to work with it. A batch of somebody else is waited for
    /// `patience`, a single operation until it is over.
    pub(super) fn enter(
        &self,
        path: &str,
        patience: Duration,
    ) -> Result<(Entered, Work), VaultError> {
        if self.is_batch_thread() {
            return Ok((self.enter_batch(path)?, Work::new()));
        }
        let mut fork = None;
        let me = this_thread();
        let mut state = self.state.lock();
        if state.thread == me {
            return Err(reentered());
        }
        for look in 0..LOOKS {
            if state.is_open() {
                if let Some(work) = Work::try_new(&mut fork) {
                    return Ok((state.take(me), work));
                }
            }
            MutexGuard::unlocked(&mut state, || match look {
                0..=2 => (0..4 << look).for_each(|_| std::hint::spin_loop()),
                _ => std::thread::yield_now(),
            });
        }

        let ticket = state.tickets;
        state.tickets += 1;
        let (came, wake) = (Instant::now(), Arc::new(Condvar::new()));
        state
            .queue
            .push_back(Waiter { ticket, came, wake: Arc::clone(&wake), woken: false });
        loop {
            let first = state.queue.front().map(|first| first.ticket);
            if state.thread == 0 && first == Some(ticket) {
                if let Some(work) = Work::try_new(&mut fork) {
                    state.queue.pop_front();
                    return Ok((state.take(me), work));
                }
                wake.wait_for(&mut state, PAUSE);
                continue;
            }
            let now = Instant::now();
            let mut until = came + patience;
            if let Some(holder) = &state.holder {
                until = holder.waited_for_until(came, patience);
                if now >= until {
                    let refusal = holder.refusal(path, patience);
                    state.queue.retain(|other| other.ticket != ticket);
                    if state.thread == 0 {
                        state.call_first();
                    }
                    return Err(refusal);
                }
            }
            if let Some(me) = state.queue.iter_mut().find(|other| other.ticket == ticket) {
                me.woken = false;
            }
            // Who waits for one operation looks now and then whether a batch came after it.
            wake.wait_until(&mut state, until.max(now + LOOKS_AGAIN));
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
        state.is_open().then(|| state.take(this_thread()))
    }

    /// Whether nobody has the turn, told without waiting.
    pub(crate) fn is_free(&self) -> bool {
        self.state.try_lock().is_some_and(|state| state.thread == 0)
    }

    /// Give back what [`Self::enter`] gave.
    pub(crate) fn leave(&self, entered: Entered) {
        let mut state = self.state.lock();
        match entered {
            Entered::Alone => state.free(),
            Entered::InBatch => state.working = false,
        }
    }

    /// Say that `who`, who has the turn, streams a value in, which can take long.
    pub(crate) fn announce_stream(&self, who: String) {
        let mut state = self.state.lock();
        if state.holder.is_none() {
            state.holder = Some(Holder { who, moved: Some(Instant::now()) });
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
    }

    /// End the turn that [`Self::hold`] kept.
    pub(crate) fn let_go(&self) {
        let mut state = self.state.lock();
        self.batch_thread.store(0, Ordering::Release);
        self.batch_task.store(0, Ordering::Release);
        state.free();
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
                let (entered, _work) = other.enter("f", SHORT).unwrap();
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
        assert!(gate.enter("f", SHORT).unwrap().0 == Entered::InBatch);
        gate.leave(Entered::InBatch);
        gate.let_go();
        assert!(gate.enter("f", SHORT).unwrap().0 == Entered::Alone);
    }
}

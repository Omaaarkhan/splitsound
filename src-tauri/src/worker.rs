//! A single background thread that runs jobs one at a time, in order,
//! behind a panic boundary. Used for the split queue and the instrument
//! scan queue.

use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use crate::util::{CancelToken, lock};

/// A job with a key (the session id) used to find it for cancellation.
pub trait Job: Send + 'static {
    fn key(&self) -> &str;
}

impl Job for String {
    fn key(&self) -> &str {
        self
    }
}

/// What [`Worker::cancel`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Cancelled<J> {
    /// The job had not started; it was removed from the queue.
    Queued(J),
    /// The job is running; its token was cancelled.
    Running,
    /// No such job.
    Idle,
}

struct State<J> {
    pending: VecDeque<J>,
    running: Option<(String, CancelToken)>,
    shutdown: bool,
}

struct Inner<J> {
    state: Mutex<State<J>>,
    cv: Condvar,
}

pub struct Worker<J: Job> {
    inner: Arc<Inner<J>>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
}

/// Turns a panic payload into text for the log.
pub fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

impl<J: Job> Worker<J> {
    /// Starts the thread. `run` executes each job; if it panics,
    /// `on_panic(key, message)` is called and the worker carries on.
    pub fn start(
        name: &str,
        run: impl Fn(J, &CancelToken) + Send + 'static,
        on_panic: impl Fn(String, String) + Send + 'static,
    ) -> Self {
        let inner = Arc::new(Inner {
            state: Mutex::new(State {
                pending: VecDeque::<J>::new(),
                running: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let i = inner.clone();
        let thread = thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                loop {
                    let (job, token) = {
                        let mut st = lock(&i.state);
                        loop {
                            if st.shutdown {
                                return;
                            }
                            if let Some(job) = st.pending.pop_front() {
                                let token = CancelToken::new();
                                st.running = Some((job.key().to_string(), token.clone()));
                                break (job, token);
                            }
                            st = i.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let key = job.key().to_string();
                    let result = panic::catch_unwind(AssertUnwindSafe(|| run(job, &token)));
                    if let Err(p) = result {
                        let msg = panic_message(p.as_ref());
                        log::error!("job {key} panicked: {msg}");
                        let _ = panic::catch_unwind(AssertUnwindSafe(|| on_panic(key, msg)));
                    }
                    lock(&i.state).running = None;
                    i.cv.notify_all();
                }
            })
            .expect("failed to spawn a worker thread");
        Worker {
            inner,
            thread: Mutex::new(Some(thread)),
        }
    }

    pub fn push(&self, job: J) {
        lock(&self.inner.state).pending.push_back(job);
        self.inner.cv.notify_all();
    }

    /// Queues `job` if fewer than `max_pending` jobs are waiting; otherwise
    /// returns `Err(job)` without queueing it.
    pub fn try_push(&self, job: J, max_pending: usize) -> Result<(), J> {
        let mut st = lock(&self.inner.state);
        if st.pending.len() >= max_pending {
            return Err(job);
        }
        st.pending.push_back(job);
        drop(st);
        self.inner.cv.notify_all();
        Ok(())
    }

    pub fn cancel(&self, key: &str) -> Cancelled<J> {
        let mut st = lock(&self.inner.state);
        if let Some(i) = st.pending.iter().position(|j| j.key() == key) {
            return Cancelled::Queued(st.pending.remove(i).expect("index is valid"));
        }
        match &st.running {
            Some((k, token)) if k == key => {
                token.cancel();
                Cancelled::Running
            }
            _ => Cancelled::Idle,
        }
    }

    /// Removes every queued job. The running one carries on.
    pub fn take_pending(&self) -> Vec<J> {
        lock(&self.inner.state).pending.drain(..).collect()
    }

    /// Removes every queued job and cancels the running job, if any.
    pub fn cancel_all(&self) -> Vec<J> {
        let mut st = lock(&self.inner.state);
        let drained: Vec<J> = st.pending.drain(..).collect();
        if let Some((_, token)) = &st.running {
            token.cancel();
        }
        drained
    }

    /// True if a job with this key is queued or running.
    pub fn contains(&self, key: &str) -> bool {
        let st = lock(&self.inner.state);
        st.pending.iter().any(|j| j.key() == key)
            || st.running.as_ref().is_some_and(|(k, _)| k == key)
    }

    /// True if any job is queued or running.
    pub fn is_busy(&self) -> bool {
        let st = lock(&self.inner.state);
        !st.pending.is_empty() || st.running.is_some()
    }

    pub fn is_running(&self, key: &str) -> bool {
        lock(&self.inner.state)
            .running
            .as_ref()
            .is_some_and(|(k, _)| k == key)
    }

    /// Waits up to `timeout` for the job `key` to stop running.
    pub fn wait_until_stopped(&self, key: &str, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut st = lock(&self.inner.state);
        while st.running.as_ref().is_some_and(|(k, _)| k == key) {
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            st = self
                .inner
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    /// Cancels everything and tells the thread to stop, without waiting.
    pub fn signal_shutdown(&self) {
        {
            let mut st = lock(&self.inner.state);
            st.shutdown = true;
            st.pending.clear();
            if let Some((_, t)) = &st.running {
                t.cancel();
            }
        }
        self.inner.cv.notify_all();
    }

    /// Like [`Worker::shutdown`], but gives up at `deadline`: a job that is
    /// still running then is left behind. Returns whether the thread stopped.
    pub fn shutdown_by(&self, deadline: Instant) -> bool {
        self.signal_shutdown();
        let mut st = lock(&self.inner.state);
        while let Some((key, _)) = &st.running {
            let now = Instant::now();
            if now >= deadline {
                log::warn!("job {key} did not stop in time; leaving it behind");
                drop(st);
                // Forget the handle, so that dropping the worker won't wait.
                lock(&self.thread).take();
                return false;
            }
            st = self
                .inner
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        drop(st);
        self.shutdown();
        true
    }

    /// Cancels everything and stops the thread.
    pub fn shutdown(&self) {
        self.signal_shutdown();
        if let Some(t) = lock(&self.thread).take() {
            // The last owner may be the worker itself (it upgrades a weak
            // reference while running a job); never join from inside.
            if t.thread().id() != thread::current().id() {
                let _ = t.join();
            }
        }
    }
}

impl<J: Job> Drop for Worker<J> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Default)]
struct TaskSetState {
    tokens: Vec<CancelToken>,
    closed: bool,
}

/// Cancellable work that runs on threads of its callers rather than on a
/// [`Worker`], or as one part of a worker's job.
#[derive(Default)]
pub struct TaskSet {
    state: Mutex<TaskSetState>,
    cv: Condvar,
}

/// A task in a [`TaskSet`], until dropped.
pub struct Task<'a> {
    set: &'a TaskSet,
    token: CancelToken,
}

impl Task<'_> {
    pub fn token(&self) -> &CancelToken {
        &self.token
    }
}

impl Drop for Task<'_> {
    fn drop(&mut self) {
        lock(&self.set.state)
            .tokens
            .retain(|t| !t.same(&self.token));
        self.set.cv.notify_all();
    }
}

impl TaskSet {
    /// Registers a task. Its token is also cancelled when `job` is.
    pub fn enter(&self, job: &CancelToken) -> Task<'_> {
        let token = job.child();
        let mut st = lock(&self.state);
        if st.closed {
            token.cancel();
        }
        st.tokens.push(token.clone());
        Task { set: self, token }
    }

    pub fn is_busy(&self) -> bool {
        !lock(&self.state).tokens.is_empty()
    }

    /// Cancels the tasks registered now. Later ones are not affected.
    pub fn cancel_all(&self) {
        for token in &lock(&self.state).tokens {
            token.cancel();
        }
    }

    /// Cancels every task, now and from now on.
    pub fn close(&self) {
        lock(&self.state).closed = true;
        self.cancel_all();
    }

    /// Waits until every task has ended. Returns false if some are still
    /// running at `deadline`.
    pub fn wait_until_idle(&self, deadline: Instant) -> bool {
        let mut st = lock(&self.state);
        while !st.tokens.is_empty() {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            st = self
                .cv
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn runs_in_order_survives_panics_and_cancels() {
        let (tx, rx) = mpsc::channel::<String>();
        let (ptx, prx) = mpsc::channel::<String>();
        let w = Worker::<String>::start(
            "test-worker",
            move |job, token| {
                if job == "boom" {
                    panic!("kaboom");
                }
                if job == "slow" {
                    while !token.is_cancelled() {
                        thread::sleep(Duration::from_millis(5));
                    }
                    tx.send("slow cancelled".into()).unwrap();
                    return;
                }
                tx.send(job).unwrap();
            },
            move |key, msg| ptx.send(format!("{key}: {msg}")).unwrap(),
        );
        w.push("a".into());
        w.push("boom".into());
        w.push("b".into());
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), "a");
        assert_eq!(
            prx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "boom: kaboom"
        );
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), "b");
        w.push("slow".into());
        w.push("queued".into());
        while !w.is_running("slow") {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(w.cancel("queued"), Cancelled::Queued("queued".to_string()));
        assert_eq!(w.cancel("slow"), Cancelled::Running);
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "slow cancelled"
        );
        assert!(w.wait_until_stopped("slow", Duration::from_secs(2)));
        assert_eq!(w.cancel("nothing"), Cancelled::Idle);
        assert!(!w.contains("queued"));

        // Bounded queue cap and cancel_all.
        w.push("slow".into());
        while !w.is_running("slow") {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(w.try_push("q1".into(), 2).is_ok());
        assert!(w.try_push("q2".into(), 2).is_ok());
        assert_eq!(w.try_push("q3".into(), 2), Err("q3".to_string()));
        let drained = w.cancel_all();
        assert_eq!(drained, vec!["q1".to_string(), "q2".to_string()]);
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "slow cancelled"
        );
        assert!(w.wait_until_stopped("slow", Duration::from_secs(2)));
        assert!(!w.contains("q1") && !w.contains("q2"));
        w.shutdown();
    }

    #[test]
    fn shutdown_by_leaves_a_stuck_job_behind() {
        let (release, released) = mpsc::channel::<()>();
        let w = Worker::<String>::start(
            "test-stuck",
            move |_, _| {
                let _ = released.recv();
            },
            |_, _| {},
        );
        w.push("stuck".into());
        while !w.is_running("stuck") {
            thread::sleep(Duration::from_millis(2));
        }
        let started = Instant::now();
        assert!(!w.shutdown_by(started + Duration::from_millis(100)));
        // Dropping the worker doesn't wait for the job either.
        drop(w);
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(release);
    }

    #[test]
    fn task_set_cancels_registered_tasks_and_waits_for_them() {
        let set = TaskSet::default();
        let job = CancelToken::new();
        let first = set.enter(&job);
        assert!(set.is_busy());
        set.cancel_all();
        assert!(first.token().is_cancelled());
        assert!(!job.is_cancelled(), "the rest of the job carries on");
        assert!(!set.wait_until_idle(Instant::now() + Duration::from_millis(20)));
        drop(first);
        assert!(set.wait_until_idle(Instant::now()));

        let second = set.enter(&job);
        assert!(!second.token().is_cancelled(), "a new task starts afresh");
        set.close();
        assert!(second.token().is_cancelled());
        assert!(set.enter(&job).token().is_cancelled());
    }
}

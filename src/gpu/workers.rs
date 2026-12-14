//! Threads kept between calls, for host work split many times per token.
//! Workers spin for a while after each round, since the next one comes soon
//! in decode, and sleep once the rounds stop.

use std::any::Any;
use std::hint;
use std::mem;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// How long a worker spins for the next round before it sleeps.
const SPIN: Duration = Duration::from_millis(1);

type Task = dyn Fn(usize) + Sync;

/// The task of a round, on the stack of `Workers::run`, which waits until
/// every worker is done with it.
struct Job(*const Task);

struct Shared {
    job: AtomicPtr<Job>,
    round: AtomicU64,
    left: AtomicUsize,
    quit: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Workers below this part index take part in the current round.
    active: AtomicUsize,
    /// Held while a sleeping worker checks `round`, so no wake is lost.
    sleep: Mutex<()>,
    /// One per part index, so a round wakes only its workers.
    wake: Vec<Condvar>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) struct Workers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    /// `count` parts per run: the calling thread and `count - 1` workers.
    pub fn new(count: usize) -> Self {
        let shared = Arc::new(Shared {
            job: AtomicPtr::new(ptr::null_mut()),
            round: AtomicU64::new(0),
            left: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            panic: Mutex::new(None),
            active: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: (0..count.max(1)).map(|_| Condvar::new()).collect(),
        });
        let threads = (1..count.max(1))
            .filter_map(|i| {
                let shared = shared.clone();
                thread::Builder::new()
                    .name(format!("zetna-host-{i}"))
                    .spawn(move || work(&shared, i))
                    .ok()
            })
            .collect();
        Self { shared, threads }
    }

    pub fn count(&self) -> usize {
        self.threads.len() + 1
    }

    /// Calls `f` with each part index below `parts`, at most `count`, part
    /// 0 on this thread, and returns once every call has. Workers past
    /// `parts` stay asleep.
    pub fn run<'a>(&self, parts: usize, f: &'a (dyn Fn(usize) + Sync + 'a)) {
        let parts = parts.clamp(1, self.count());
        if parts == 1 {
            f(0);
            return;
        }
        let sh = &*self.shared;
        // SAFETY: only the lifetime changes, and this function waits for
        // every worker to finish with `f` before it returns or unwinds.
        let mut job =
            Job(unsafe { mem::transmute::<*const (dyn Fn(usize) + Sync + 'a), *const Task>(f) });
        sh.job.store(&raw mut job, Ordering::Release);
        sh.left.store(parts - 1, Ordering::Release);
        sh.active.store(parts, Ordering::Release);
        sh.round.fetch_add(1, Ordering::AcqRel);
        drop(lock(&sh.sleep));
        for w in &sh.wake[1..parts] {
            w.notify_one();
        }
        let own = panic::catch_unwind(AssertUnwindSafe(|| f(0)));
        let mut spins = 0u32;
        while sh.left.load(Ordering::Acquire) > 0 {
            spins += 1;
            match spins < 1 << 16 {
                true => hint::spin_loop(),
                false => thread::yield_now(),
            }
        }
        sh.job.store(ptr::null_mut(), Ordering::Release);
        let theirs = lock(&sh.panic).take();
        if let Err(p) = own {
            panic::resume_unwind(p);
        }
        if let Some(p) = theirs {
            panic::resume_unwind(p);
        }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Release);
        drop(lock(&self.shared.sleep));
        for w in &self.shared.wake {
            w.notify_one();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work(sh: &Shared, part: usize) {
    let mut seen = 0;
    let mut idle = Instant::now();
    loop {
        if sh.quit.load(Ordering::Acquire) {
            return;
        }
        let r = sh.round.load(Ordering::Acquire);
        if r != seen {
            seen = r;
            if part < sh.active.load(Ordering::Acquire) {
                run_part(sh, part);
                idle = Instant::now();
            }
            continue;
        }
        if idle.elapsed() < SPIN {
            hint::spin_loop();
            continue;
        }
        let mut g = lock(&sh.sleep);
        while sh.round.load(Ordering::Acquire) == seen && !sh.quit.load(Ordering::Acquire) {
            g = sh.wake[part].wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn run_part(sh: &Shared, part: usize) {
    let job = sh.job.load(Ordering::Acquire);
    // SAFETY: `run` keeps the job and its task alive until `left` reaches zero.
    let failed = unsafe { job.as_ref() }
        .and_then(|j| panic::catch_unwind(AssertUnwindSafe(|| unsafe { (*j.0)(part) })).err());
    if let Some(p) = failed {
        lock(&sh.panic).get_or_insert(p);
    }
    sh.left.fetch_sub(1, Ordering::AcqRel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_runs_once_per_round() {
        let w = Workers::new(4);
        let hits: Vec<AtomicUsize> = (0..w.count()).map(|_| AtomicUsize::new(0)).collect();
        for round in 0..1000 {
            if round % 100 == 0 {
                thread::sleep(SPIN * 2);
            }
            w.run(1 + round % 4, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
        }
        let want = [1000, 750, 500, 250];
        assert!(
            hits.iter()
                .zip(want)
                .all(|(h, w)| h.load(Ordering::Relaxed) == w)
        );
    }
}

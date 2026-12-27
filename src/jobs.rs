//! Images and videos that are being created, or wait to be collected. They do not depend on a connection: people
//! can reload the page or leave the app meanwhile. Only the browser that asked knows the random ID of a job.

use crate::sd_manager::{Image, Progress};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;
use tokio::sync::watch;
use tokio::task::AbortHandle;
use tokio::time::Instant;

/// How long finished ones are kept, only in memory
pub const KEEP: Duration = Duration::from_secs(30 * 60);
const MAX_KEPT_BYTES: usize = 200_000_000;
/// So that nobody can fill the memory with requests
const MAX_JOBS: usize = 100;

#[derive(Clone)]
pub enum State {
    Running(Progress),
    /// The error is what the user sees
    Finished(Result<Arc<Image>, String>),
}

struct Job {
    state: watch::Receiver<State>,
    task: AbortHandle,
    started: Instant,
    finished: Option<Instant>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Ends a job without an ID as soon as nobody waits for it.
pub struct StopOnDrop(AbortHandle);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[derive(Default)]
pub struct Jobs(Arc<Mutex<HashMap<String, Job>>>);

pub fn is_valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `then` runs after it has finished.
fn run<F, Fut>(work: F, then: impl Future<Output = ()> + Send + 'static) -> (watch::Receiver<State>, AbortHandle)
where
    F: FnOnce(Box<dyn Fn(Progress) + Send + Sync>) -> Fut,
    Fut: Future<Output = Result<Image, String>> + Send + 'static,
{
    let (sender, state) = watch::channel(State::Running(Progress::default()));
    let sender = Arc::new(sender);
    let progress = Arc::clone(&sender);
    let work = work(Box::new(move |p| { progress.send_replace(State::Running(p)); }));
    let task = tokio::spawn(async move {
        let result = work.await.map(Arc::new);
        sender.send_replace(State::Finished(result));
        // Whoever still listens has a copy of the result
        then.await;
    });
    (state, task.abort_handle())
}

impl Jobs {
    fn lock(&self) -> MutexGuard<'_, HashMap<String, Job>> {
        let mut jobs = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut sizes = Vec::new();
        for (id, job) in jobs.iter_mut() {
            if let State::Finished(result) = &*job.state.borrow() {
                let finished = *job.finished.get_or_insert_with(Instant::now);
                sizes.push((finished, id.clone(), result.as_ref().map_or(0, |image| image.data.len())));
            }
        }
        // The newest first
        sizes.sort_by(|a, b| b.0.cmp(&a.0));
        let mut total = 0;
        for (_, id, size) in sizes {
            total += size;
            if total > MAX_KEPT_BYTES {
                jobs.remove(&id);
            }
        }
        jobs
    }

    /// Starts something that nobody else can collect. It ends when the second value is dropped.
    pub fn start_once<F, Fut>(work: F) -> (watch::Receiver<State>, StopOnDrop)
    where
        F: FnOnce(Box<dyn Fn(Progress) + Send + Sync>) -> Fut,
        Fut: Future<Output = Result<Image, String>> + Send + 'static,
    {
        let (state, task) = run(work, async {});
        (state, StopOnDrop(task))
    }

    /// Starts a job, unless there already is one with this ID.
    pub fn start<F, Fut>(&self, id: &str, work: F) -> Result<watch::Receiver<State>>
    where
        F: FnOnce(Box<dyn Fn(Progress) + Send + Sync>) -> Fut,
        Fut: Future<Output = Result<Image, String>> + Send + 'static,
    {
        if !is_valid_id(id) {
            bail!("The ID of the job is not valid");
        }
        let mut jobs = self.lock();
        if let Some(job) = jobs.get(id) {
            return Ok(job.state.clone());
        }
        if jobs.len() >= MAX_JOBS {
            // Finished ones that nobody collected make room
            let oldest = jobs.iter().filter(|(_, j)| j.finished.is_some()).min_by_key(|(_, j)| j.started);
            let Some(oldest) = oldest.map(|(id, _)| id.clone()) else {
                bail!("This node has too much to do. Try again later.");
            };
            jobs.remove(&oldest);
        }
        let (all, own_id) = (Arc::downgrade(&self.0), id.to_string());
        let (state, task) = run(work, async move {
            tokio::time::sleep(KEEP).await;
            if let Some(all) = all.upgrade() {
                all.lock().unwrap_or_else(|e| e.into_inner()).remove(&own_id);
            }
        });
        jobs.insert(id.into(), Job { state: state.clone(), task, started: Instant::now(), finished: None });
        Ok(state)
    }

    pub fn find(&self, id: &str) -> Result<watch::Receiver<State>> {
        match self.lock().get(id) {
            Some(job) => Ok(job.state.clone()),
            None => bail!("The node no longer has this result."),
        }
    }

    /// Stops a job, or forgets its result.
    pub fn remove(&self, id: &str) {
        self.lock().remove(id);
    }

    pub fn clear(&self) {
        self.lock().clear();
    }
}

//! Loading and unloading models, with programs that only pretend. Time is simulated.

use anyhow::{bail, Result};
use futures_util::future::BoxFuture;
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::time::{sleep, timeout, Instant};
use yume_engine::e2ee::unix_now;
use yume_engine::engine::{describe_minutes, Memory, Pause, Place, Program, Settings, Space, State};

const LOADING: Duration = Duration::from_secs(10);
/// Much smaller than real models, so that the memory of this computer does not matter
const UNIT: f64 = 0.0001;

type Log = Arc<Mutex<Vec<String>>>;

struct Fake {
    name: &'static str,
    units: f64,
    is_image: bool,
    is_broken: AtomicBool,
    runs: AtomicBool,
    starts: AtomicUsize,
    log: Log,
}

impl Program for Fake {
    fn memory_gb(&self) -> f64 {
        self.units * UNIT
    }
    fn is_image(&self) -> bool {
        self.is_image
    }
    fn start(&self, _port: u16) -> BoxFuture<'_, Result<()>> {
        Box::pin(async {
            sleep(LOADING).await;
            if self.is_broken.load(SeqCst) {
                bail!("broken file");
            }
            assert!(!self.runs.swap(true, SeqCst), "started twice");
            self.starts.fetch_add(1, SeqCst);
            self.log.lock().unwrap().push(format!("+{}", self.name));
            Ok(())
        })
    }
    fn stop(&self) -> BoxFuture<'_, ()> {
        Box::pin(async {
            if self.runs.swap(false, SeqCst) {
                self.log.lock().unwrap().push(format!("-{}", self.name));
            }
        })
    }
}

struct Computer {
    memory: Arc<Memory>,
    log: Log,
}

impl Computer {
    fn new(units: f64) -> Self {
        let space = Space { gb: units * UNIT, is_known_card: true };
        Self { memory: Memory::new(Settings::new(None, None), Some(space)), log: Log::default() }
    }

    async fn add(&self, name: &'static str, units: f64) -> (Place, Arc<Fake>) {
        let fake = Arc::new(Fake {
            name, units, is_image: name.starts_with("image"), log: Arc::clone(&self.log),
            is_broken: false.into(), runs: false.into(), starts: 0.into(),
        });
        (self.memory.add(Arc::clone(&fake) as _, Path::new(".")).await, fake)
    }

    fn log(&self) -> String {
        std::mem::take(&mut *self.log.lock().unwrap()).join(" ")
    }
}

fn state(place: &Place) -> State {
    place.status().unwrap().state
}

/// Uses the model for this long, and returns how long that took with waiting.
async fn use_it(place: &Place, seconds: u64) -> u64 {
    let started = Instant::now();
    let turn = timeout(Duration::from_secs(3600), place.turn()).await.expect("waits forever").unwrap();
    sleep(Duration::from_secs(seconds)).await;
    drop(turn);
    started.elapsed().as_secs()
}

async fn minutes(n: u64) {
    sleep(Duration::from_secs(n * 60)).await;
}

#[tokio::test(start_paused = true)]
async fn sleeps_until_needed_and_after_half_an_hour() {
    let computer = Computer::new(10.0);
    let (a, fake) = computer.add("a", 6.0).await;
    minutes(60).await;
    assert_eq!((state(&a), computer.log().as_str()), (State::Sleeping, ""));

    // Several requests at once load it only once
    let times = tokio::join!(use_it(&a, 5), use_it(&a, 5), use_it(&a, 5));
    assert_eq!(times, (15, 15, 15));
    assert_eq!((state(&a), fake.starts.load(SeqCst)), (State::Ready, 1));
    assert_eq!(a.status().unwrap().message()["load_seconds"], 10);
    minutes(29).await;
    assert_eq!(use_it(&a, 1).await, 1);
    minutes(29).await;
    assert_eq!(state(&a), State::Ready);
    minutes(2).await;
    assert_eq!((state(&a), computer.log().as_str()), (State::Sleeping, "+a -a"));
    // A long reply is not idle time
    use_it(&a, 45 * 60).await;
    minutes(1).await;
    assert_eq!(computer.log(), "+a");
}

#[tokio::test(start_paused = true)]
async fn models_that_fit_stay_loaded_together() {
    let computer = Computer::new(10.0);
    let (a, _) = computer.add("a", 6.0).await;
    let (b, _) = computer.add("b", 4.0).await;
    let (c, _) = computer.add("c", 5.0).await;
    use_it(&a, 1).await;
    use_it(&b, 1).await;
    assert_eq!((state(&a), state(&b)), (State::Ready, State::Ready));
    minutes(5).await;
    use_it(&a, 1).await;
    computer.log();
    // b was not used for longer, but unloading it would not be enough, and without a it can stay
    use_it(&c, 1).await;
    assert_eq!(computer.log(), "-a +c");
    assert_eq!(state(&b), State::Ready);

    // Larger than the memory: possible, but alone
    let (huge, _) = computer.add("huge", 50.0).await;
    minutes(5).await;
    use_it(&huge, 1).await;
    assert_eq!((state(&huge), state(&c)), (State::Ready, State::Busy));
}

#[tokio::test(start_paused = true)]
async fn does_not_switch_back_and_forth() {
    let computer = Computer::new(10.0);
    let (a, _) = computer.add("a", 6.0).await;
    let (b, _) = computer.add("b", 6.0).await;
    use_it(&a, 1).await;
    let status = b.status().unwrap();
    assert_eq!((status.state, status.message()["busy_seconds"].as_u64()), (State::Busy, Some(119)));
    // Waits for the rest of the two minutes, while a can still be used
    let (b_time, a_time) = tokio::join!(use_it(&b, 1), use_it(&a, 1));
    assert_eq!((b_time, a_time), (119 + 10 + 1, 1));
    assert_eq!(state(&a), State::Busy);
    minutes(2).await;
    // Nothing else changed, but it is noticed that the time is over
    assert_eq!(state(&a), State::Sleeping);
    assert_eq!(use_it(&a, 1).await, 11);

    // Two people who always want different models
    minutes(10).await;
    computer.log();
    let started = Instant::now();
    let person = |place: Place| async move {
        while started.elapsed() < Duration::from_secs(3600) {
            use_it(&place, 3).await;
            sleep(Duration::from_secs(1)).await;
        }
    };
    tokio::join!(person(a.clone()), person(b.clone()));
    let switches = computer.log().split('+').count() - 1;
    assert!((20..=30).contains(&switches), "{switches} in an hour");
}

#[tokio::test(start_paused = true)]
async fn constant_use_does_not_keep_others_waiting_forever() {
    let computer = Computer::new(10.0);
    let (a, fake) = computer.add("a", 6.0).await;
    let (b, _) = computer.add("b", 6.0).await;
    // Overlapping requests, so that a never has a free moment
    let users: Vec<_> = (0..3)
        .map(|i| {
            let a = a.clone();
            tokio::spawn(async move {
                sleep(Duration::from_secs(i * 7)).await;
                loop {
                    use_it(&a, 20).await;
                }
            })
        })
        .collect();
    sleep(Duration::from_secs(30)).await;
    let time = use_it(&b, 1).await;
    assert!((100..=140).contains(&time), "{time}");
    // And a comes back after that
    minutes(5).await;
    assert_eq!((state(&a), fake.starts.load(SeqCst)), (State::Ready, 2));
    users.iter().for_each(|user| user.abort());
}

#[tokio::test(start_paused = true)]
async fn failures_and_cancelled_requests_leave_nothing_behind() {
    let computer = Computer::new(10.0);
    let (a, fake) = computer.add("a", 6.0).await;
    let (b, _) = computer.add("b", 6.0).await;
    fake.is_broken.store(true, SeqCst);
    assert!(a.turn().await.err().unwrap().to_string().contains("broken file"));
    assert_eq!(state(&a), State::Sleeping);
    fake.is_broken.store(false, SeqCst);

    // Cancelled while loading, while working, and while waiting in the queue
    assert!(timeout(Duration::from_secs(5), use_it(&a, 1)).await.is_err());
    assert!(timeout(Duration::from_secs(15), use_it(&a, 60)).await.is_err());
    assert!(timeout(Duration::from_secs(5), use_it(&b, 1)).await.is_err());
    assert_eq!(use_it(&a, 1).await, 1);
    minutes(3).await;
    assert_eq!(use_it(&b, 1).await, 11);
    assert_eq!(computer.log(), "+a -a +b");

    // Removed while it is used, loading, or waited for
    let (c, _) = computer.add("c", 1.0).await;
    let waiting = tokio::spawn({ let a = a.clone(); async move { a.turn().await.is_err() } });
    sleep(Duration::from_secs(1)).await;
    a.remove().await;
    assert!(waiting.await.unwrap() && a.status().is_none());
    let loading = tokio::spawn({ let c = c.clone(); async move { c.turn().await.is_err() } });
    sleep(Duration::from_secs(1)).await;
    c.remove().await;
    assert!(loading.await.unwrap());
    let turn = b.turn().await.unwrap();
    b.remove().await;
    drop(turn);
    minutes(1).await;
    assert_eq!(computer.log(), "-b");
}

#[tokio::test(start_paused = true)]
async fn trying_out_does_not_take_the_memory_from_others() {
    let computer = Computer::new(10.0);
    let (a, _) = computer.add("a", 6.0).await;
    let (b, fake) = computer.add("b", 6.0).await;
    a.try_out().await.unwrap();
    // Nobody used a, so it makes space at once
    assert_eq!((state(&a), state(&b)), (State::Ready, State::Sleeping));
    use_it(&b, 1).await;
    let started = Instant::now();
    a.try_out().await.unwrap();
    assert_eq!((started.elapsed(), state(&b), fake.starts.load(SeqCst)), (Duration::ZERO, State::Ready, 1));
}

#[tokio::test(start_paused = true)]
async fn a_card_of_unknown_size_gets_one_image_model() {
    let memory = Memory::new(Settings::new(None, None), Some(Space { gb: 100.0 * UNIT, is_known_card: false }));
    let computer = Computer { memory, log: Log::default() };
    let (text, _) = computer.add("text", 5.0).await;
    let (one, _) = computer.add("image one", 5.0).await;
    let (two, _) = computer.add("image two", 5.0).await;
    use_it(&text, 1).await;
    use_it(&one, 1).await;
    assert_eq!([&text, &one, &two].map(state), [State::Ready, State::Ready, State::Busy]);
}

#[tokio::test(start_paused = true)]
async fn busy_if_other_programs_need_the_memory() {
    // No computer has this much
    let memory = Memory::new(Settings::new(None, None), Some(Space { gb: 1e9, is_known_card: false }));
    let (place, _) = Computer { memory, log: Log::default() }.add("a", 1e8 / UNIT).await;
    minutes(2).await;
    assert_eq!(state(&place), State::Busy);
    // Someone who still wants it can have it
    assert_eq!(use_it(&place, 1).await, 11);
}

#[test]
fn settings_have_limits() {
    let seconds = |idle, min| { let s = Settings::new(idle, min); (s.idle.as_secs(), s.min_loaded.as_secs()) };
    assert_eq!(seconds(None, None), (1800, 120));
    assert_eq!(seconds(Some(0), Some(0)), (60, 0));
    assert_eq!(seconds(Some(5), Some(9999)), (300, 300));
    let status = yume_engine::engine::Status { state: State::Busy, load_time: None, free_at: None, pause: None };
    assert_eq!(status.message(), json!({ "type": "status", "state": "busy", "load_seconds": null, "busy_seconds": null, "paused_until": null }));
}

#[tokio::test(start_paused = true)]
async fn a_pause_frees_the_memory_at_once() {
    let computer = Computer::new(10.0);
    let (a, _) = computer.add("a", 6.0).await;
    let (b, b_fake) = computer.add("b", 6.0).await;
    let (ollama, _) = computer.add("ollama", 0.0).await;
    let turn = a.turn().await.unwrap();
    let waiting = tokio::spawn({ let b = b.clone(); async move { b.turn().await.map(drop) } });
    sleep(Duration::from_secs(1)).await;

    let started = Instant::now();
    computer.memory.pause(Pause { until: None }).await;
    assert_eq!((computer.log().as_str(), started.elapsed().as_secs()), ("+a -a", 0), "in use, but freed");
    for place in [&a, &b, &ollama] {
        assert_eq!(state(place), State::Paused);
        assert_eq!(place.turn().await.err().unwrap().to_string(), "The owner of this node paused it for now.");
    }
    assert!(waiting.await.unwrap().is_err(), "does not wait for hours");
    assert!(a.explain(anyhow::anyhow!("Connection lost")).to_string().contains("paused"));
    drop(turn);
    // New nodes are not tried out
    b.try_out().await.unwrap();
    minutes(60).await;
    assert_eq!(computer.log(), "");

    computer.memory.set_pause(None);
    assert_eq!((state(&a), state(&b)), (State::Sleeping, State::Sleeping));
    assert_eq!(a.explain(anyhow::anyhow!("Connection lost")).to_string(), "Connection lost");
    // Also ends the loading of a model
    let loading = tokio::spawn({ let b = b.clone(); async move { b.try_out().await } });
    sleep(LOADING / 2).await;
    computer.memory.pause(Pause { until: None }).await;
    loading.await.unwrap().unwrap();
    computer.memory.set_pause(None);
    assert_eq!((state(&b), b_fake.starts.load(SeqCst)), (State::Sleeping, 0));
    assert_eq!(use_it(&b, 1).await, 11);
}

/// In real time, since the end of a pause is a time of day
#[tokio::test]
async fn a_pause_ends_by_itself() {
    let computer = Computer::new(10.0);
    let (a, _) = computer.add("a", 6.0).await;
    let until = unix_now() + 2;
    computer.memory.pause(Pause { until: Some(until) }).await;
    let message = a.status().unwrap().message();
    assert_eq!((&message["state"], &message["paused_until"]), (&json!("paused"), &json!(until)));
    assert!(a.turn().await.err().unwrap().to_string().ends_with("about 1 min."));
    // Reported without a request
    let mut changes = a.changes();
    while state(&a) == State::Paused || changes.has_changed().unwrap() {
        timeout(Duration::from_secs(5), changes.changed()).await.expect("nobody was told").unwrap();
    }
    assert_eq!((state(&a), a.status().unwrap().message()["paused_until"].is_null()), (State::Sleeping, true));
    assert!(unix_now() >= until);
    assert_eq!([5, 60, 125].map(describe_minutes), ["5 min", "1 h", "2 h 5 min"]);
}

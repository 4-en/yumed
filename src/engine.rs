//! Which models are in memory. They are only loaded when someone needs them, and unloaded when nobody did
//! for a while or when another model needs the space. So a computer can offer more models than fit into
//! its memory, and is free for other things while nobody uses them.

use crate::e2ee::unix_now;
use crate::hardware::{self, System};
use crate::llama_manager::LlamaManager;
use crate::sd_manager::SdManager;
use anyhow::{anyhow, bail, Result};
use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::{info, warn};

/// How often to look whether other programs, like games, need the memory
const MEMORY_CHECK: Duration = Duration::from_secs(60);
/// Parts of a model can stay in the normal memory, so it does not need all of its space
const ENOUGH: f64 = 0.85;

/// The owner needs the computer for something else, such as a game. No model is loaded meanwhile.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pause {
    /// In Unix time, so that it also ends on time if the computer was asleep or restarted. Missing: until the
    /// owner ends it.
    pub until: Option<i64>,
}

impl Pause {
    pub fn is_over(&self) -> bool {
        self.until.is_some_and(|until| until <= unix_now())
    }

    /// Rounded up
    pub fn minutes_left(&self) -> Option<u64> {
        self.until.map(|until| (until - unix_now()).max(1) as u64).map(|seconds| seconds.div_ceil(60))
    }

    /// What people see who wanted to use a model
    fn error(&self) -> anyhow::Error {
        match self.minutes_left() {
            Some(minutes) => {
                let time = describe_minutes(minutes);
                anyhow!("The owner of this node paused it. It is available again in about {time}.")
            }
            None => anyhow!("The owner of this node paused it for now."),
        }
    }
}

/// For example "2 h 5 min"
pub fn describe_minutes(minutes: u64) -> String {
    match (minutes / 60, minutes % 60) {
        (0, minutes) => format!("{minutes} min"),
        (hours, 0) => format!("{hours} h"),
        (hours, minutes) => format!("{hours} h {minutes} min"),
    }
}

#[derive(Clone)]
pub enum Engine {
    Text(Arc<LlamaManager>),
    Image(Arc<SdManager>),
}

impl Engine {
    pub fn program(&self) -> Arc<dyn Program> {
        match self {
            Self::Text(manager) => Arc::clone(manager) as _,
            Self::Image(manager) => Arc::clone(manager) as _,
        }
    }
}

/// A program that has a model in memory while it runs
pub trait Program: Send + Sync {
    fn memory_gb(&self) -> f64;
    fn is_image(&self) -> bool;
    /// Something that yumed did not start and cannot stop
    fn is_external(&self) -> bool {
        false
    }
    fn start(&self, port: u16) -> BoxFuture<'_, Result<()>>;
    fn stop(&self) -> BoxFuture<'_, ()>;
}

impl Program for LlamaManager {
    fn memory_gb(&self) -> f64 {
        LlamaManager::memory_gb(self)
    }
    fn is_image(&self) -> bool {
        false
    }
    fn is_external(&self) -> bool {
        self.uses_other_server()
    }
    fn start(&self, port: u16) -> BoxFuture<'_, Result<()>> {
        Box::pin(self.start_llama_server(port))
    }
    fn stop(&self) -> BoxFuture<'_, ()> {
        Box::pin(self.stop_server())
    }
}

impl Program for SdManager {
    fn memory_gb(&self) -> f64 {
        SdManager::memory_gb(self)
    }
    fn is_image(&self) -> bool {
        true
    }
    fn start(&self, port: u16) -> BoxFuture<'_, Result<()>> {
        Box::pin(SdManager::start(self, port))
    }
    fn stop(&self) -> BoxFuture<'_, ()> {
        Box::pin(self.sidecar.stop())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Models are unloaded when nobody used them for this long
    pub idle: Duration,
    /// A model that was just loaded is not unloaded for another one before this, even if it is not used.
    /// Otherwise two people with different models would make the computer load all the time.
    pub min_loaded: Duration,
}

impl Settings {
    pub fn from_env() -> Self {
        let number = |name| std::env::var(name).ok().and_then(|value| value.trim().parse::<u64>().ok());
        Self::new(number("YUME_IDLE_MINUTES"), number("YUME_MIN_LOADED_SECONDS"))
    }

    pub fn new(idle_minutes: Option<u64>, min_loaded_seconds: Option<u64>) -> Self {
        Self {
            idle: Duration::from_secs(idle_minutes.unwrap_or(30).clamp(1, 7 * 24 * 60) * 60),
            // Others wait for this long, so it must not be too much
            min_loaded: Duration::from_secs(min_loaded_seconds.unwrap_or(120).min(300)),
        }
    }
}

/// Where models are kept
#[derive(Clone, Copy, Debug)]
pub struct Space {
    pub gb: f64,
    /// Otherwise this is the normal memory, and image models may use a card of unknown size
    pub is_known_card: bool,
}

impl Space {
    fn detect(work_dir: &Path) -> Self {
        // For people who need part of the memory for something else
        if let Some(gb) = std::env::var("YUME_GPU_MEMORY_GB").ok().and_then(|gb| gb.trim().parse().ok()) {
            return Self { gb, is_known_card: true };
        }
        let system = System::detect(work_dir);
        match system.gpu_memory_gb {
            Some(gb) => Self { gb, is_known_card: true },
            None => Self { gb: system.ram_gb * 0.6, is_known_card: false },
        }
    }
}

/// What the server and the apps are told about a node
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Status {
    pub state: State,
    /// How long loading took the last time
    pub load_time: Option<Duration>,
    /// When a busy node can probably be used, if that is known
    pub free_at: Option<Instant>,
    /// Only while paused
    pub pause: Option<Pause>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// In memory
    Ready,
    /// Can be loaded right away
    Sleeping,
    /// Not in memory, and something else needs the space
    Busy,
    /// Not available until the owner wants that again
    Paused,
}

impl Status {
    pub fn message(&self) -> Value {
        let state = match self.state {
            State::Ready => "ready",
            State::Sleeping => "sleeping",
            State::Busy => "busy",
            State::Paused => "paused",
        };
        let seconds = |time: Duration| time.as_secs_f64().ceil() as u64;
        json!({
            "type": "status", "state": state, "load_seconds": self.load_time.map(seconds),
            "busy_seconds": self.free_at.map(|at| seconds(at.saturating_duration_since(Instant::now()))),
            "paused_until": self.pause.and_then(|pause| pause.until),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Asleep,
    Loading,
    Loaded,
    Stopping,
}

struct Slot {
    id: u64,
    program: Arc<dyn Program>,
    gb: f64,
    phase: Phase,
    /// Requests that it works on
    running: usize,
    loaded_at: Instant,
    used_at: Instant,
    held_until: Option<Instant>,
    load_time: Option<Duration>,
    /// Ends when the slot is removed
    _alive: watch::Sender<()>,
}

impl Slot {
    fn is_held(&self, now: Instant) -> bool {
        self.held_until.is_some_and(|until| until > now)
    }
}

#[derive(Default)]
struct Inner {
    slots: Vec<Slot>,
    /// Requests that did not start yet, as ticket and slot. The oldest come first.
    queue: VecDeque<(u64, u64)>,
    last_id: u64,
    space: Option<Space>,
    /// Memory that no program uses, if that is known, and when it was measured
    free: Option<(Option<f64>, Instant)>,
    pause: Option<Pause>,
    /// See activity.rs
    is_auto_paused: bool,
}

impl Inner {
    fn next_id(&mut self) -> u64 {
        self.last_id += 1;
        self.last_id
    }

    fn pause(&self) -> Option<Pause> {
        self.own_pause().or(self.is_auto_paused.then_some(Pause { until: None }))
    }

    /// The one that the owner started
    fn own_pause(&self) -> Option<Pause> {
        self.pause.filter(|pause| !pause.is_over())
    }

    fn slot(&self, id: u64) -> Option<&Slot> {
        self.slots.iter().find(|s| s.id == id)
    }

    fn slot_mut(&mut self, id: u64) -> Option<&mut Slot> {
        self.slots.iter_mut().find(|s| s.id == id)
    }

    /// Only one thing is loaded or unloaded at a time
    fn is_moving(&self) -> bool {
        self.slots.iter().any(|s| matches!(s.phase, Phase::Loading | Phase::Stopping))
    }

    fn fits<'a>(&self, slots: impl Iterator<Item = &'a Slot>) -> bool {
        let slots: Vec<_> = slots.filter(|s| s.gb > 0.0).collect();
        // A single model may be larger than the card. Then a part of it stays in the normal memory.
        slots.len() < 2
            || self.space.is_some_and(|space| {
                slots.iter().map(|s| s.gb).sum::<f64>() <= space.gb
                    && (space.is_known_card || slots.iter().filter(|s| s.program.is_image()).count() < 2)
            })
    }

    fn loaded_except(&self, id: u64) -> Vec<&Slot> {
        self.slots.iter().filter(|s| s.id != id && s.phase == Phase::Loaded).collect()
    }

    /// Removes models from `loaded`, in this order, until there is space for this one.
    fn make_space<'a>(&self, slot: &'a Slot, loaded: &[&'a Slot], order: &[&'a Slot]) -> Option<Vec<u64>> {
        let mut unload = Vec::new();
        let mut order = order.iter();
        while !self.fits(loaded.iter().copied().filter(|s| !unload.contains(&s.id)).chain([slot])) {
            unload.push(order.next()?.id);
        }
        // A small one that came first may be able to stay after all
        for id in unload.clone() {
            let rest: Vec<_> = unload.iter().copied().filter(|other| *other != id).collect();
            if self.fits(loaded.iter().copied().filter(|s| !rest.contains(&s.id)).chain([slot])) {
                unload = rest;
            }
        }
        Some(unload)
    }

    /// What has to be unloaded to load this model now, or when it is worth trying again.
    fn plan(&self, slot: &Slot, now: Instant) -> Result<Vec<u64>, Option<Instant>> {
        let loaded = self.loaded_except(slot.id);
        let mut idle: Vec<_> = loaded.iter().copied().filter(|s| s.running == 0 && !s.is_held(now)).collect();
        idle.sort_by_key(|s| s.used_at);
        self.make_space(slot, &loaded, &idle)
            .ok_or_else(|| loaded.iter().filter_map(|s| s.held_until).filter(|until| *until > now).min())
    }

    /// The oldest request for a model that is not loaded, as ticket and slot
    fn next_to_load(&self) -> Option<(u64, u64)> {
        self.queue.iter().copied().find(|(_, id)| self.slot(*id).is_some_and(|s| s.phase == Phase::Asleep))
    }

    /// Whether this loaded model has to make space, so new requests come after the one that waits for that.
    /// Without this, a model that is always in use would never be unloaded.
    fn must_yield(&self, slot: &Slot, ticket: u64, now: Instant) -> bool {
        let Some((waiting, id)) = self.next_to_load() else { return false };
        let Some(next) = self.slot(id).filter(|_| waiting < ticket && !slot.is_held(now)) else { return false };
        let mut loaded = self.loaded_except(id);
        loaded.sort_by_key(|s| s.loaded_at);
        self.make_space(next, &loaded, &loaded).is_some_and(|unload| unload.contains(&slot.id))
    }

    fn status(&self, slot: &Slot, now: Instant) -> Status {
        let status = |state, free_at| Status { state, load_time: slot.load_time, free_at, pause: None };
        if let Some(pause) = self.pause() {
            return Status { pause: Some(pause), ..status(State::Paused, None) };
        }
        match slot.phase {
            Phase::Loaded => return status(State::Ready, None),
            Phase::Loading => return status(State::Sleeping, None),
            Phase::Asleep | Phase::Stopping => {}
        }
        if self.is_moving() || self.next_to_load().is_some_and(|(_, id)| id != slot.id) {
            return status(State::Busy, None);
        }
        match self.plan(slot, now) {
            Err(free_at) => status(State::Busy, free_at),
            Ok(unload) => {
                let own: f64 = unload.iter().filter_map(|id| self.slot(*id)).map(|s| s.gb).sum();
                let limit = self.space.map_or(f64::MAX, |space| space.gb * ENOUGH);
                let is_free = self.free.and_then(|(free, _)| free).is_none_or(|free| free + own >= slot.gb.min(limit));
                status(if is_free { State::Sleeping } else { State::Busy }, None)
            }
        }
    }
}

pub struct Memory {
    settings: Settings,
    inner: Mutex<Inner>,
    /// Anything that could change a status or let a request continue
    changed: watch::Sender<()>,
    has_keeper: AtomicBool,
}

/// What a request should do next
enum Step {
    Go(Turn),
    Load(JoinHandle<Result<()>>),
    Wait(Option<Instant>),
}

impl Memory {
    /// The space is found out later if it is not given.
    pub fn new(settings: Settings, space: Option<Space>) -> Arc<Self> {
        Arc::new(Self {
            settings,
            inner: Mutex::new(Inner { space, ..Inner::default() }),
            changed: watch::Sender::new(()),
            has_keeper: AtomicBool::new(false),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn notify(&self) {
        self.changed.send_replace(());
    }

    pub fn paused(&self) -> Option<Pause> {
        self.lock().pause()
    }

    /// Whether a model works, or someone waits for one
    pub fn is_in_use(&self) -> bool {
        let inner = self.lock();
        inner.is_moving() || !inner.queue.is_empty() || inner.slots.iter().any(|s| s.running > 0)
    }

    pub fn is_auto_paused(&self) -> bool {
        let inner = self.lock();
        inner.is_auto_paused && inner.own_pause().is_none()
    }

    /// Only sets it. For the start, when nothing is loaded yet.
    pub fn set_pause(&self, pause: Option<Pause>) {
        self.lock().pause = pause;
        self.notify();
    }

    /// Unloads everything at once, and loads nothing until this is over. Replies that are being written fail.
    /// Returns when the memory is free.
    pub async fn pause(&self, pause: Pause) {
        self.set_pause(Some(pause)); // also ends the loading of a model
        self.unload_all().await;
    }

    /// The same, but independent of the pauses that the owner starts
    pub async fn set_auto_pause(&self, is_paused: bool) {
        {
            let mut inner = self.lock();
            if inner.is_auto_paused == is_paused {
                return;
            }
            inner.is_auto_paused = is_paused;
        }
        self.notify();
        if is_paused {
            self.unload_all().await;
        }
    }

    async fn unload_all(&self) {
        let mut changed = self.changed.subscribe();
        loop {
            changed.borrow_and_update();
            let (unload, is_done) = {
                let mut inner = self.lock();
                if inner.pause().is_none() {
                    return; // already over
                }
                let loaded = |s: &&mut Slot| s.phase == Phase::Loaded && !s.program.is_external();
                let unload: Vec<_> = inner.slots.iter_mut().filter(loaded).map(|slot| {
                    slot.phase = Phase::Stopping;
                    (slot.id, Arc::clone(&slot.program))
                }).collect();
                let is_done = unload.is_empty() && !inner.is_moving();
                (unload, is_done)
            };
            if !unload.is_empty() {
                self.unload(unload).await;
                self.notify();
            } else if is_done || changed.changed().await.is_err() {
                return;
            }
        }
    }

    /// Adds a model without loading it.
    pub async fn add(self: &Arc<Self>, program: Arc<dyn Program>, work_dir: &Path) -> Place {
        if self.lock().space.is_none() {
            let dir = work_dir.to_path_buf();
            let space = tokio::task::spawn_blocking(move || Space::detect(&dir)).await.ok();
            self.lock().space = space;
        }
        let now = Instant::now();
        let id = {
            let mut inner = self.lock();
            let id = inner.next_id();
            let (gb, is_external) = (program.memory_gb(), program.is_external());
            inner.slots.push(Slot {
                id,
                gb: if is_external { 0.0 } else { gb },
                phase: if is_external { Phase::Loaded } else { Phase::Asleep },
                program,
                running: 0,
                loaded_at: now,
                used_at: now,
                held_until: None,
                load_time: None,
                _alive: watch::Sender::new(()),
            });
            id
        };
        if !self.has_keeper.swap(true, Ordering::SeqCst) {
            tokio::spawn(Self::keep(Arc::downgrade(self), self.changed.subscribe()));
        }
        self.notify();
        Place { memory: Arc::clone(self), id }
    }

    /// Unloads what nobody uses, and notices when something else changes with time.
    async fn keep(memory: Weak<Self>, mut changed: watch::Receiver<()>) {
        loop {
            let next = {
                let Some(memory) = memory.upgrade() else { return };
                changed.borrow_and_update();
                memory.unload_idle().await;
                memory.measure_free().await;
                memory.next_event()
            };
            tokio::select! {
                _ = tokio::time::sleep_until(next) => match memory.upgrade() {
                    Some(memory) => memory.notify(),
                    None => return,
                },
                result = changed.changed() => if result.is_err() { return },
            }
        }
    }

    fn next_event(&self) -> Instant {
        let now = Instant::now();
        let inner = self.lock();
        let loaded = inner.slots.iter().filter(|s| s.phase == Phase::Loaded && !s.program.is_external());
        loaded
            .flat_map(|s| [(s.running == 0).then(|| s.used_at + self.settings.idle), s.held_until])
            .flatten()
            .chain(inner.pause().and_then(|p| p.until).map(|until| now + Duration::from_secs((until - unix_now()).max(0) as u64)))
            .filter(|at| *at > now)
            .chain([now + MEMORY_CHECK])
            .min()
            .unwrap_or(now + MEMORY_CHECK)
    }

    async fn unload_idle(&self) {
        let now = Instant::now();
        let mut unload = Vec::new();
        {
            let mut inner = self.lock();
            if inner.is_moving() {
                return;
            }
            let Inner { slots, queue, .. } = &mut *inner;
            for slot in slots.iter_mut().filter(|s| s.phase == Phase::Loaded && !s.program.is_external()) {
                let is_wanted = slot.running > 0 || queue.iter().any(|(_, id)| *id == slot.id);
                if !is_wanted && slot.used_at + self.settings.idle <= now {
                    slot.phase = Phase::Stopping;
                    unload.push((slot.id, Arc::clone(&slot.program)));
                }
            }
        }
        if !unload.is_empty() {
            info!("Unloading {} model(s) that nobody used for a while.", unload.len());
            self.unload(unload).await;
            self.notify();
        }
    }

    async fn unload(&self, programs: Vec<(u64, Arc<dyn Program>)>) {
        for (id, program) in programs {
            program.stop().await;
            let mut inner = self.lock();
            if let Some(slot) = inner.slot_mut(id) {
                slot.phase = Phase::Asleep;
            }
            inner.free = None; // no longer true
        }
    }

    async fn measure_free(&self) {
        let is_card = {
            let inner = self.lock();
            let is_recent = inner.free.is_some_and(|(_, at)| at.elapsed() < MEMORY_CHECK);
            // Only matters for models that are not loaded
            if is_recent || inner.is_moving() || inner.pause().is_some() || !inner.slots.iter().any(|s| s.phase == Phase::Asleep && s.gb > 0.0) {
                return;
            }
            inner.space.is_some_and(|space| space.is_known_card)
        };
        let free = tokio::task::spawn_blocking(move || hardware::free_memory_gb(is_card)).await.ok().flatten();
        let mut inner = self.lock();
        if !inner.is_moving() {
            inner.free = Some((free, Instant::now()));
            drop(inner);
            // Does not wake up `keep` for nothing: it would only see that this is recent
            self.notify();
        }
    }

    fn step(self: &Arc<Self>, ticket: u64, id: u64) -> Result<Step> {
        let now = Instant::now();
        let mut inner = self.lock();
        let slot = inner.slot(id).ok_or_else(|| anyhow!("The node was stopped"))?;
        if let Some(pause) = inner.pause() {
            return Err(pause.error());
        }
        match slot.phase {
            Phase::Loaded => {
                if inner.must_yield(slot, ticket, now) {
                    return Ok(Step::Wait(None));
                }
                if let Some(slot) = inner.slot_mut(id) {
                    slot.running += 1;
                }
                Ok(Step::Go(Turn(Place { memory: Arc::clone(self), id })))
            }
            Phase::Loading | Phase::Stopping => Ok(Step::Wait(None)),
            Phase::Asleep => {
                // In order, so that a large model is not overtaken by small ones forever
                if inner.is_moving() || inner.next_to_load().is_some_and(|(_, next)| next != id) {
                    return Ok(Step::Wait(None));
                }
                let unload = match inner.plan(slot, now) {
                    Ok(unload) => unload,
                    Err(until) => return Ok(Step::Wait(until)),
                };
                let mut programs = Vec::new();
                for slot in inner.slots.iter_mut().filter(|s| unload.contains(&s.id)) {
                    slot.phase = Phase::Stopping;
                    programs.push((slot.id, Arc::clone(&slot.program)));
                }
                let slot = inner.slot_mut(id).expect("found above");
                slot.phase = Phase::Loading;
                let (program, removed) = (Arc::clone(&slot.program), slot._alive.subscribe());
                drop(inner);
                self.notify();
                // A task of its own, so that it is not left half done when the request is cancelled
                Ok(Step::Load(tokio::spawn(Arc::clone(self).load(id, program, removed, programs))))
            }
        }
    }

    async fn load(
        self: Arc<Self>,
        id: u64,
        program: Arc<dyn Program>,
        mut removed: watch::Receiver<()>,
        unload: Vec<(u64, Arc<dyn Program>)>,
    ) -> Result<()> {
        if !unload.is_empty() {
            info!("Unloading {} model(s) to make space for another one.", unload.len());
            self.unload(unload).await;
        }
        let started = Instant::now();
        let result = match free_port() {
            Ok(port) => tokio::select! {
                result = program.start(port) => result,
                _ = removed.changed() => Err(anyhow!("The node was stopped")),
                pause = self.wait_for_pause() => Err(pause.error()),
            },
            Err(e) => Err(e),
        };
        let is_unwanted = self.paused().is_some();
        if is_unwanted {
            // Before the slot says so, since `pause` waits for that
            program.stop().await;
        }
        let is_removed = {
            let mut inner = self.lock();
            inner.free = None;
            let now = Instant::now();
            match inner.slot_mut(id) {
                Some(slot) if result.is_ok() && !is_unwanted => {
                    slot.phase = Phase::Loaded;
                    slot.load_time = Some(now - started);
                    slot.held_until = Some(now + self.settings.min_loaded);
                    (slot.loaded_at, slot.used_at) = (now, now);
                    false
                }
                Some(slot) => {
                    slot.phase = Phase::Asleep;
                    false
                }
                None => true,
            }
        };
        if is_removed {
            program.stop().await;
        }
        self.notify();
        if let Err(e) = &result {
            warn!("A model could not be loaded: {e:#}");
        }
        result
    }

    async fn wait_for_pause(&self) -> Pause {
        let mut changed = self.changed.subscribe();
        loop {
            changed.borrow_and_update();
            if let Some(pause) = self.paused() {
                return pause;
            }
            let _ = changed.changed().await; // cannot fail while this exists
        }
    }
}

/// A node's model in the memory
#[derive(Clone)]
pub struct Place {
    memory: Arc<Memory>,
    id: u64,
}

/// Held while a model works. It is not unloaded meanwhile.
pub struct Turn(Place);

impl Drop for Turn {
    fn drop(&mut self) {
        if let Some(slot) = self.0.memory.lock().slot_mut(self.0.id) {
            slot.running -= 1;
            slot.used_at = Instant::now();
        }
        self.0.memory.notify();
    }
}

/// A place in the queue, given up when the request ends
struct Ticket<'a>(&'a Memory, u64);

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.0.lock().queue.retain(|(ticket, _)| *ticket != self.1);
        self.0.notify();
    }
}

impl Place {
    /// Waits until the model may work, and loads it if needed.
    pub async fn turn(&self) -> Result<Turn> {
        let mut changed = self.memory.changed.subscribe();
        let ticket = {
            let mut inner = self.memory.lock();
            let ticket = inner.next_id();
            inner.queue.push_back((ticket, self.id));
            Ticket(&self.memory, ticket)
        };
        self.memory.notify();
        loop {
            changed.borrow_and_update();
            match self.memory.step(ticket.1, self.id)? {
                Step::Go(turn) => return Ok(turn),
                Step::Load(task) => match task.await {
                    Ok(result) => result?,
                    Err(e) => bail!("Loading the model failed: {e}"),
                },
                Step::Wait(until) => tokio::select! {
                    _ = changed.changed() => {}
                    _ = tokio::time::sleep_until(until.unwrap_or_else(Instant::now)), if until.is_some() => {}
                },
            }
        }
    }

    /// Loads the model once to see whether it works. Skipped if others would have to wait for that.
    pub async fn try_out(&self) -> Result<()> {
        if self.status().is_some_and(|s| s.state == State::Sleeping) {
            match self.turn().await {
                Ok(turn) => drop(turn),
                // Says nothing about the model. It is loaded when someone needs it.
                Err(_) if self.memory.paused().is_some() => return Ok(()),
                Err(e) => return Err(e),
            }
            // Nobody asked for it yet
            if let Some(slot) = self.memory.lock().slot_mut(self.id) {
                slot.held_until = None;
            }
        }
        Ok(())
    }

    /// Nothing if the node was removed
    pub fn status(&self) -> Option<Status> {
        let inner = self.memory.lock();
        inner.slot(self.id).map(|slot| inner.status(slot, Instant::now()))
    }

    /// What went wrong for someone who used the model. Pausing stops its program, which looks like a failure.
    pub fn explain(&self, error: anyhow::Error) -> anyhow::Error {
        self.memory.paused().map_or(error, |pause| pause.error())
    }

    /// Notified when the status may be different.
    pub fn changes(&self) -> watch::Receiver<()> {
        self.memory.changed.subscribe()
    }

    /// Unloads the model for good.
    pub async fn remove(&self) {
        let slot = {
            let mut inner = self.memory.lock();
            let index = inner.slots.iter().position(|s| s.id == self.id);
            index.map(|index| inner.slots.remove(index))
        };
        if let Some(slot) = slot {
            slot.program.stop().await;
            self.memory.lock().free = None;
            self.memory.notify();
        }
    }
}

/// Chosen by the system. Unlike std's TcpListener, this never returns a port with connections that ended a
/// moment ago, which sd-server cannot use yet.
pub fn free_port() -> Result<u16> {
    let socket = tokio::net::TcpSocket::new_v4()?;
    socket.bind(([127, 0, 0, 1], 0).into())?;
    Ok(socket.local_addr()?.port())
}

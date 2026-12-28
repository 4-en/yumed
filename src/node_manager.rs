use crate::activity::{self, AutoPause, Watcher};
use crate::autostart::Autostart;
use crate::downloader::{set_step, ClearStep, Downloader};
use crate::engine::{Place, self, describe_minutes, Engine, Memory, Pause, Settings};
use crate::image_models;
use crate::e2ee::{parse_pairing_secret, unix_now, write_private_file, NodeIdentity};
use crate::hardware::System;
use crate::llama_installer::LlamaInstaller;
use crate::llama_manager::LlamaManager;
use crate::local_server::ConnectPayload;
use crate::models;
use crate::relay_client::{seconds_since_request, RelayClient, Worker};
use crate::sd_installer;
use crate::sd_manager::{self, SdManager};
use crate::storage::{self, Storage, StorageOptions};
use crate::own_programs;
use crate::update::{self, Updater};
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Mutex};
use tracing::{info, warn};

/// Node IDs become directory names, so anything that could escape the work dir is rejected.
fn is_valid_node_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

async fn use_own_program(path: PathBuf) -> Result<PathBuf> {
    info!("Using your own program: {}", path.display());
    tokio::task::spawn_blocking(move || own_programs::check(&path).map(|()| path)).await?
}

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct DaemonConfig {
    pub nodes: Vec<ConfiguredNode>,
    /// Whether the user was asked about starting yumed automatically
    #[serde(default)]
    pub autostart_asked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause: Option<Pause>,
    #[serde(default)]
    pub auto_pause: AutoPause,
    /// Not set if yumed was not installed with the script, for example while developing it. Then it stays off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_update: Option<bool>,
    /// The owner's own programs, used instead of the downloaded ones
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_server: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_server: Option<PathBuf>,
    /// Added to the options of llama-server for all models
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub llama_args: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct UpdateInfo {
    pub current: String,
    /// Only if there is a newer version
    pub latest: Option<String>,
    /// Whether it is installed without asking
    pub auto: bool,
    /// Why the last attempt failed
    pub error: Option<String>,
    /// The version that is being installed right now
    #[serde(default)]
    pub installing: Option<String>,
    /// Whether cargo compiles new versions here, which takes minutes
    #[serde(default)]
    pub uses_cargo: bool,
}

/// Held while an update is installed
pub struct Installing {
    pub version: String,
    current: Arc<std::sync::Mutex<Option<String>>>,
}

impl Drop for Installing {
    fn drop(&mut self) {
        *self.current.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[derive(Default)]
struct UpdateState {
    latest: Option<String>,
    checked_at: Option<Instant>,
    error: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ConfiguredNode {
    pub node_id: String,
    pub token: String,
    pub relay_url: String,
    #[serde(default)]
    pub model_source: Option<String>,
    #[serde(default)]
    pub model_name: Option<String>,
    #[serde(default)]
    pub node_type: Option<String>,
    /// Shared with the owner's browser only, never with the relay
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairing_secret: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_error: Option<String>,
    /// Only for storage nodes
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<StorageOptions>,
}

pub struct ActiveNode {
    pub node_id: String,
    pub token: String,
    pub relay_url: String,
    pub model_source: Option<String>,
    pub model_name: Option<String>,
    pub node_type: Option<String>,
    pub worker: Worker,
    pub cancel_tx: oneshot::Sender<()>,
    pub identity: Arc<NodeIdentity>,
    pub pairing_tx: watch::Sender<Option<String>>,
}

pub struct NodeManager {
    pub work_dir: PathBuf,
    pub mock_mode: bool,
    pub local_api_url: Option<String>,
    pub default_relay_url: Option<String>,
    active_nodes: Arc<Mutex<HashMap<String, ActiveNode>>>,
    memory: Arc<Memory>,
    /// Notices when the owner needs the computer
    watcher: std::sync::Mutex<Watcher>,
    auto_pause: watch::Sender<AutoPause>,
    /// Held while a node is started, stopped or removed. Starting can include long downloads, during
    /// which `active_nodes` must stay free so that status requests are answered.
    changing_nodes: Mutex<()>,
    pub downloader: Downloader,
    /// The graphics card that chat models use, or `Some(None)` for the processor. Unknown before the first one starts.
    pub chat_device: std::sync::Mutex<Option<Option<String>>>,
    /// Asks the main program to exit
    pub shutdown: tokio::sync::Notify,
    /// Asks the main program to start again, as the version that was just installed
    pub restart: tokio::sync::Notify,
    update: Mutex<UpdateState>,
    installing: Arc<std::sync::Mutex<Option<String>>>,
    pub autostart: Option<Autostart>,
    pub updater: Option<Updater>,
}

/// How long to wait before the first new attempt to start a node, doubled after each failure
pub const RETRY_DELAY: Duration = Duration::from_secs(30);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(600);
const UPDATE_CHECK: Duration = Duration::from_secs(24 * 3600);
/// Updates that nobody asked for wait until there was no request for this long
const UPDATE_QUIET_SECONDS: i64 = 600;
const MAX_PAUSE_MINUTES: u64 = 7 * 24 * 60;

impl NodeManager {
    pub fn new(work_dir: PathBuf, mock_mode: bool, local_api_url: Option<String>) -> Self {
        let memory = Memory::new(Settings::from_env(), None);
        // A restart does not end a pause
        let config = Self::load_config_file(&work_dir.join("config.json"));
        memory.set_pause(config.pause);
        Self {
            work_dir,
            mock_mode,
            local_api_url,
            default_relay_url: None,
            active_nodes: Arc::new(Mutex::new(HashMap::new())),
            memory,
            watcher: Default::default(),
            auto_pause: watch::Sender::new(config.auto_pause),
            changing_nodes: Mutex::new(()),
            downloader: Downloader::new(),
            chat_device: Default::default(),
            shutdown: tokio::sync::Notify::new(),
            restart: tokio::sync::Notify::new(),
            update: Default::default(),
            installing: Default::default(),
            autostart: None,
            updater: None,
        }
    }

    pub fn set_default_relay_url(&mut self, url: Option<String>) {
        self.default_relay_url = url;
    }

    pub fn is_busy(&self) -> bool {
        self.changing_nodes.try_lock().is_err()
    }

    pub fn paused(&self) -> Option<Pause> {
        self.memory.paused()
    }

    pub fn is_auto_paused(&self) -> bool {
        self.memory.is_auto_paused()
    }

    /// Frees the memory at once and keeps it free. Storage nodes stay available, since they need almost nothing.
    /// Does not wait for a node that is being started, which can take long.
    pub async fn pause(&self, minutes: Option<u64>) -> Result<String> {
        if minutes.is_some_and(|m| !(1..=MAX_PAUSE_MINUTES).contains(&m)) {
            return Err(anyhow!("A pause can last from 1 minute to 7 days"));
        }
        let pause = Pause { until: minutes.map(|m| unix_now() + m as i64 * 60) };
        self.save_pause(Some(pause))?;
        self.memory.pause(pause).await;
        let msg = match minutes {
            Some(minutes) => format!("Models are paused for {}.", describe_minutes(minutes)),
            None => "Models are paused until you resume them.".to_string(),
        };
        info!("{}", msg);
        Ok(msg)
    }

    /// Also ends an automatic pause, until the owner needs the computer the next time.
    pub async fn resume(&self) -> Result<String> {
        self.save_pause(None)?;
        self.watcher().overrule();
        self.memory.set_pause(None);
        self.memory.set_auto_pause(false).await;
        let msg = "Models are available again. They are loaded when someone needs them.";
        info!("{}", msg);
        Ok(msg.to_string())
    }

    fn watcher(&self) -> std::sync::MutexGuard<'_, Watcher> {
        self.watcher.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn auto_pause(&self) -> AutoPause {
        self.auto_pause.borrow().clone()
    }

    pub fn set_auto_pause(&self, settings: AutoPause) -> Result<()> {
        if !activity::IS_SUPPORTED && settings.mode != activity::Mode::Off {
            return Err(anyhow!("Pausing automatically only works on Linux for now"));
        }
        let settings = settings.checked()?;
        let path = self.config_path();
        let mut config = Self::load_config_file(&path);
        config.auto_pause = settings.clone();
        Self::save_config_file(&path, &config)?;
        self.auto_pause.send_replace(settings);
        Ok(())
    }

    /// Pauses the models while the owner needs the computer, if that is wanted. Never returns.
    pub async fn watch_activity(&self) {
        let mut settings = self.auto_pause.subscribe();
        loop {
            let current = settings.borrow_and_update().clone();
            if current.mode == activity::Mode::Off {
                *self.watcher() = Watcher::default();
                self.memory.set_auto_pause(false).await;
                let _ = settings.changed().await; // costs nothing until then
                continue;
            }
            let is_needed = tokio::task::spawn_blocking(move || current.is_needed()).await.unwrap_or(false);
            let is_paused = self.watcher().update(is_needed, tokio::time::Instant::now());
            self.memory.set_auto_pause(is_paused).await;
            tokio::select! {
                _ = tokio::time::sleep(activity::CHECK_INTERVAL) => {}
                // Without the time that a pause lasts longer: that was for the old settings
                _ = settings.changed() => *self.watcher() = Watcher::default(),
            }
        }
    }

    fn updater(&self) -> Result<&Updater> {
        self.updater.as_ref().ok_or_else(|| anyhow!("Updates are not available"))
    }

    fn auto_update(&self) -> bool {
        Self::load_config_file(&self.config_path()).auto_update.unwrap_or(false)
    }

    pub fn set_auto_update(&self, enabled: bool) -> Result<()> {
        let path = self.config_path();
        let mut config = Self::load_config_file(&path);
        config.auto_update = Some(enabled);
        Self::save_config_file(&path, &config)
    }

    /// Looks for a newer version, unless that was done a short time ago.
    pub async fn check_update(&self, max_age: Duration) -> UpdateInfo {
        let mut state = self.update.lock().await;
        if state.checked_at.is_none_or(|at| at.elapsed() >= max_age) {
            state.checked_at = Some(Instant::now());
            let result = async { self.updater()?.check().await }.await;
            match result {
                Ok(latest) => (state.latest, state.error) = (latest, None),
                Err(e) => state.error = Some(format!("Could not look for updates: {e:#}")),
            }
        }
        UpdateInfo {
            current: update::CURRENT.to_string(),
            latest: state.latest.clone(),
            auto: self.auto_update(),
            error: state.error.clone(),
            installing: self.installing.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            uses_cargo: self.updater.as_ref().is_some_and(Updater::uses_cargo),
        }
    }

    /// The first step of an update. Nothing if there is no newer version.
    pub async fn begin_update(&self) -> Result<Option<Installing>> {
        let info = self.check_update(Duration::ZERO).await;
        let Some(version) = info.latest else {
            return info.error.map_or(Ok(None), |e| Err(anyhow!(e)));
        };
        // Downloads would start again, and the programs of other nodes could be left running
        drop(self.changing_nodes.try_lock().map_err(|_| anyhow!("A node is being started. Try again when that is done"))?);
        {
            let mut current = self.installing.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(version) = current.as_ref() {
                bail!("yumed {version} is already being installed");
            }
            *current = Some(version.clone());
        }
        let installing = Installing { version, current: Arc::clone(&self.installing) };
        self.update.lock().await.error = None;
        Ok(Some(installing))
    }

    /// Installs the new version and starts it a moment later, which ends replies that are being written. An
    /// automatic one does not get in the way: false if it was given up for that.
    pub async fn finish_update(&self, installing: Installing, is_automatic: bool) -> Result<bool> {
        info!("Installing yumed {}...", installing.version);
        let work = async {
            let updater = self.updater()?;
            let ready = tokio::select! {
                ready = updater.prepare(&installing.version) => ready?,
                // The owner needs the computer for something else
                _ = self.until_paused(), if is_automatic => return Ok(false),
            };
            // Someone could have come back while it was compiled
            while is_automatic && !self.is_quiet() {
                tokio::time::sleep(Duration::from_secs(10)).await;
            }
            let _changing = self.changing_nodes.lock().await;
            updater.apply(ready).await?;
            Ok(true)
        };
        let result = work.await;
        let mut state = self.update.lock().await;
        match &result {
            Ok(true) => {
                // Not twice, if it was asked for twice
                state.latest = None;
                self.restart.notify_one();
            }
            Ok(false) => {
                info!("The update was stopped for now, because the models are paused.");
                self.updater.as_ref().inspect(|updater| updater.clean());
            }
            Err(e) => state.error = Some(format!("{e:#}")),
        }
        result
    }

    /// Returns nothing if there is no newer version.
    pub async fn install_update(&self) -> Result<Option<String>> {
        let Some(installing) = self.begin_update().await? else { return Ok(None) };
        let version = installing.version.clone();
        self.finish_update(installing, false).await?;
        Ok(Some(version))
    }

    async fn until_paused(&self) {
        while self.paused().is_none() {
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    fn is_quiet(&self) -> bool {
        seconds_since_request() >= UPDATE_QUIET_SECONDS && !self.memory.is_in_use() && !self.is_busy()
    }

    /// Installs updates when nobody uses this computer's nodes, if that is wanted. Never returns.
    pub async fn keep_updated(&self, first_delay: Duration) {
        let mut wait = first_delay;
        loop {
            tokio::time::sleep(wait).await;
            wait = Duration::from_secs(10 * 60);
            if !self.auto_update() || self.check_update(UPDATE_CHECK).await.latest.is_none() {
                continue;
            }
            // Compiling needs the whole processor
            let is_in_the_way = self.paused().is_some() && self.updater.as_ref().is_some_and(Updater::uses_cargo);
            if !self.is_quiet() || is_in_the_way {
                continue;
            }
            let result = match self.begin_update().await {
                Ok(Some(installing)) => self.finish_update(installing, true).await,
                Ok(None) => continue,
                Err(e) => Err(e),
            };
            if let Err(e) = result {
                warn!("The update failed: {e:#}");
                wait = UPDATE_CHECK;
            }
        }
    }

    fn save_pause(&self, pause: Option<Pause>) -> Result<()> {
        let path = self.config_path();
        let mut config = Self::load_config_file(&path);
        config.pause = pause;
        Self::save_config_file(&path, &config)
    }

    pub fn config_path(&self) -> PathBuf {
        self.work_dir.join("config.json")
    }

    pub fn load_config_file(path: &Path) -> DaemonConfig {
        if path.exists() {
            if let Ok(data) = std::fs::read(path) {
                if let Ok(config) = serde_json::from_slice::<DaemonConfig>(&data) {
                    return config;
                }
            }
        }
        DaemonConfig::default()
    }

    pub fn save_config_file(path: &Path, config: &DaemonConfig) -> Result<()> {
        let json_bytes = serde_json::to_vec_pretty(config)?;
        // Contains node tokens and pairing secrets
        write_private_file(path, &json_bytes)?;
        Ok(())
    }

    /// Load saved nodes from config.json and resume connections for enabled nodes.
    pub async fn load_and_resume_config(&self) -> Result<usize> {
        let config_file = self.config_path();
        let config = Self::load_config_file(&config_file);
        let mut resumed_count = 0;

        for node in config.nodes {
            if !node.enabled {
                info!(
                    "Skipping stopped/disabled node '{}' during auto-resume.",
                    node.node_id
                );
                continue;
            }

            match self
                .connect_node_internal(
                    node.node_id.clone(),
                    node.token,
                    node.relay_url,
                    node.model_source,
                    node.model_name,
                    node.node_type,
                    node.pairing_secret,
                    None,
                    false,
                )
                .await
            {
                Ok(_) => {
                    info!("Resumed compute node '{}' from config.", node.node_id);
                    resumed_count += 1;
                }
                Err(e) => {
                    self.keep_enabled(&node.node_id);
                    warn!(
                        "Failed to auto-resume node '{}' from config: {}",
                        node.node_id, e
                    );
                }
            }
        }

        Ok(resumed_count)
    }

    /// A node that worked before stays enabled after a failure, so that it is tried again.
    fn keep_enabled(&self, node_id: &str) {
        let path = self.config_path();
        let mut config = Self::load_config_file(&path);
        if let Some(node) = config.nodes.iter_mut().find(|n| n.node_id == node_id && n.last_error.is_some()) {
            node.enabled = true;
            let _ = Self::save_config_file(&path, &config);
        }
    }

    /// Starts enabled nodes that are not running again, for example after a crash, or if the network
    /// or the graphics driver was not ready when the computer started. Never returns.
    pub async fn supervise(&self, first_delay: Duration) {
        let mut waiting: HashMap<String, (Instant, Duration)> = HashMap::new();
        loop {
            tokio::time::sleep(first_delay / 4).await;
            let running = self.list_nodes().await;
            let config = Self::load_config_file(&self.config_path());
            for node in config.nodes.into_iter().filter(|n| n.enabled) {
                let id = node.node_id;
                if running.contains(&id) {
                    // Forget earlier failures once it has been running for a while
                    if waiting.get(&id).is_some_and(|(next, _)| next.elapsed() > MAX_RETRY_DELAY) {
                        waiting.remove(&id);
                    }
                    continue;
                }
                let (next, delay) = *waiting.entry(id.clone()).or_insert((Instant::now() + first_delay, first_delay));
                if Instant::now() < next {
                    continue;
                }
                info!("Node '{}' is not running. Starting it again...", id);
                let result = self
                    .connect_node_internal(
                        id.clone(),
                        node.token,
                        node.relay_url,
                        node.model_source,
                        node.model_name,
                        node.node_type,
                        node.pairing_secret,
                        None,
                        false,
                    )
                    .await;
                if result.is_err() {
                    self.keep_enabled(&id);
                }
                let delay = (delay * 2).min(MAX_RETRY_DELAY);
                waiting.insert(id, (Instant::now() + delay, delay));
            }
        }
    }

    pub async fn connect_node(
        &self,
        node_id: String,
        token: String,
        relay_url: String,
        model_source: Option<String>,
        model_name: Option<String>,
        node_type: Option<String>,
    ) -> Result<String> {
        self.connect_node_internal(
            node_id,
            token,
            relay_url,
            model_source,
            model_name,
            node_type,
            None,
            None,
            true,
        )
        .await
    }

    /// Like `connect_node`, with everything a connect string can contain.
    pub async fn connect(&self, payload: ConnectPayload) -> Result<String> {
        self.connect_node_internal(
            payload.node_id,
            payload.token,
            payload.relay_url.unwrap_or_default(),
            payload.model_source,
            payload.model_name,
            payload.node_type,
            payload.pairing_secret,
            payload.storage,
            true,
        )
        .await
    }

    /// Installs llama.cpp and the model if needed. There is deliberately no fallback
    /// to mock replies: they would look like a broken model.
    async fn prepare_llama(
        &self,
        model_source: Option<&str>,
        crash_tx: tokio::sync::mpsc::Sender<String>,
    ) -> Result<Engine> {
        let own = Self::load_config_file(&self.config_path());
        let (mut bin_path, mut model_path, mut vision_path) = (None, None, None);
        if !self.mock_mode && self.local_api_url.is_none() {
            let binary = match own.llama_server {
                Some(path) => use_own_program(path).await?,
                None => LlamaInstaller::ensure_installed(&self.work_dir)
                    .await
                    .map_err(|e| anyhow!("Could not install llama.cpp: {}", e))?,
            };
            let program = binary.clone();
            let device = tokio::task::spawn_blocking(move || LlamaInstaller::device(&program)).await?;
            info!("Chat models run on {}.", device.as_deref().unwrap_or("the processor, because no usable graphics card was found"));
            *self.chat_device.lock().unwrap_or_else(|e| e.into_inner()) = Some(device);
            bin_path = Some(binary);
            let (source, vision) = model_source.map(models::split_vision).unzip();
            model_path = Some(self.resolve_model_path(source).await?);
            let own = vision.flatten().map(String::from);
            let suggested = own.is_none().then(|| source.and_then(models::find)?.vision).flatten();
            let is_own = own.is_some();
            if let Some(vision) = own.or(suggested) {
                // With its folders, because these files have the same name everywhere
                match image_models::resolve(&vision, &self.work_dir.join("models").join("vision"), &self.downloader).await {
                    Ok(path) => vision_path = Some(path),
                    Err(e) if is_own => return Err(e),
                    // The model can still chat
                    Err(e) => warn!("This model cannot see pictures for now: {e}"),
                }
            }
        }
        let manager = Arc::new(LlamaManager::new(
            self.work_dir.clone(),
            self.local_api_url.clone(),
            self.mock_mode,
            bin_path,
            model_path,
        ).with_vision(vision_path));
        manager.set_crash_sender(crash_tx).await;
        if let Some(model) = model_source.and_then(models::find) {
            *manager.model_args.lock().await = model.args;
            manager.checks_before_tools.store(model.checks_before_search, Ordering::SeqCst);
        }
        // Last, so that they win
        manager.model_args.lock().await.extend(own.llama_args);
        Ok(Engine::Text(manager))
    }

    /// The same for images and videos, with stable-diffusion.cpp.
    async fn prepare_image_model(
        &self,
        model_source: Option<&str>,
        is_video: bool,
        node_dir: &Path,
        crash_tx: tokio::sync::mpsc::Sender<String>,
    ) -> Result<Engine> {
        let recommended = if is_video { image_models::recommend_video() } else { image_models::recommend() }.source;
        let spec = image_models::Spec::parse(model_source.filter(|s| *s != models::AUTOMATIC).unwrap_or(&recommended))?;
        if spec.video.is_some() != is_video {
            return Err(anyhow!("This model does not fit the type of the node"));
        }
        let (mut bin_path, mut files) = Default::default();
        if !self.mock_mode {
            bin_path = match Self::load_config_file(&self.config_path()).sd_server {
                Some(path) => use_own_program(path).await?,
                None => sd_installer::ensure_installed(&self.work_dir)
                    .await
                    .map_err(|e| anyhow!("Could not install stable-diffusion.cpp: {:#}", e))?,
            };
            files = image_models::download(&spec.files, &self.work_dir, &self.downloader).await?;
        }
        let dir = sd_manager::node_dir(node_dir);
        std::fs::create_dir_all(&dir)?;
        let manager = Arc::new(SdManager::new(dir, bin_path, files, spec, self.mock_mode));
        manager.sidecar.set_crash_sender(crash_tx).await;
        // The program only loads the model for the first image, so this is quick. It remembers the options.
        let options = async {
            manager.start(engine::free_port()?).await?;
            manager.options(false).await
        };
        let result = options.await;
        manager.sidecar.stop().await;
        result?;
        Ok(Engine::Image(manager))
    }

    /// `known` is what an existing node uses, `wanted` what the user asks for now.
    async fn open_storage(
        &self,
        node_id: &str,
        known: Option<StorageOptions>,
        wanted: StorageOptions,
    ) -> Result<(Arc<Storage>, StorageOptions)> {
        let is_new = known.is_none();
        let known = known.unwrap_or_default();
        let wanted_dir = match wanted.dir {
            Some(dir) if !dir.is_absolute() => return Err(anyhow!("Use the full path of the storage folder")),
            Some(dir) if !dir.is_dir() => return Err(anyhow!("The folder {} does not exist", dir.display())),
            Some(dir) => Some(dir.join("yume-storage")),
            None => None,
        };
        if let (Some(old), Some(new)) = (&known.dir, &wanted_dir) {
            if old != new {
                return Err(anyhow!("The files of this node are in {}. They cannot be moved yet.", old.display()));
            }
        }
        let dir = known.dir.or(wanted_dir).unwrap_or_else(|| self.work_dir.join("storage"));
        let existing_parent = dir.parent().unwrap_or(&dir).to_path_buf();
        let node_id = node_id.to_string();
        let limit = wanted.limit_gb.or(known.limit_gb);
        // Counts all files
        tokio::task::spawn_blocking(move || {
            let limit = limit.unwrap_or_else(|| {
                storage::suggested_limit_gb(crate::hardware::free_disk_bytes(&existing_parent).unwrap_or(0))
            });
            let storage = Storage::open(&dir, &node_id, limit.saturating_mul(storage::GB), is_new)?;
            info!("Storing files in {}, up to {} GB.", storage.root().display(), limit);
            Ok((Arc::new(storage), StorageOptions { dir: Some(dir), limit_gb: Some(limit) }))
        })
        .await?
    }

    async fn give_place(&self, engine: Engine, try_out: bool) -> Result<Worker> {
        let place = self.memory.add(engine.program(), &self.work_dir).await;
        if try_out {
            set_step(Some("Loading the model"));
            if let Err(e) = place.try_out().await {
                place.remove().await;
                return Err(e);
            }
        }
        Ok(Worker::Model { engine, place })
    }

    pub async fn resolve_model_path(&self, source: Option<&str>) -> Result<PathBuf> {
        let models_dir = self.work_dir.join("models");
        let _ = std::fs::create_dir_all(&models_dir);

        let src = match source {
            Some(s) if !s.trim().is_empty() => s.trim(),
            _ => return Ok(models_dir.join("default-model.gguf")),
        };

        // 1. Local path: path:/... or existing file path
        if src.starts_with("path:") || src.starts_with('/') || src.starts_with("./") {
            let clean_path = src.strip_prefix("path:").unwrap_or(src);
            let path = PathBuf::from(clean_path);
            if !path.exists() {
                return Err(anyhow!("The model file {} does not exist", path.display()));
            }
            info!("Using local model file at {}", path.display());
            return Ok(path);
        }

        // 2. HuggingFace repo/file or URL
        let (download_url, filename) = if src.starts_with("hf:") || (!src.starts_with("http://") && !src.starts_with("https://")) {
            let clean = src.strip_prefix("hf:").unwrap_or(src);
            let parts: Vec<&str> = clean.split('/').collect();
            if parts.len() >= 3 {
                let owner = parts[0];
                let repo = parts[1];
                let file = parts[2..].join("/");
                let url = format!("https://huggingface.co/{}/{}/resolve/main/{}", owner, repo, file);
                let fname = parts.last().unwrap().to_string();
                (url, fname)
            } else {
                let fname = "custom-model.gguf".to_string();
                (clean.to_string(), fname)
            }
        } else {
            let fname = src.split('/').last().unwrap_or("model.gguf").to_string();
            (src.to_string(), fname)
        };

        let target_file = models_dir.join(&filename);
        // Large models are split into several files, and llama.cpp finds the others next to the first one
        let files = crate::gguf::parts(&target_file);
        if files.len() > 1 {
            // Otherwise a full disk would only be noticed after hours
            let size = |file: &PathBuf| {
                let partial = PathBuf::from(format!("{}.part", file.display()));
                [file, &partial].iter().filter_map(|f| std::fs::metadata(f).ok()).map(|f| f.len()).sum::<u64>()
            };
            let there = files.iter().map(size).sum::<u64>() as f64 / 1e9;
            let free = crate::hardware::free_disk_bytes(&models_dir).map(|bytes| bytes as f64 / 1e9);
            if let (Some(model), Some(free)) = (models::find(src), free) {
                let missing = model.download_gb - there;
                // The size in the list is rounded and includes the file for photos
                if missing > free + 1.0 {
                    return Err(anyhow!("Not enough disk space: {missing:.0} GB are needed, but only {free:.0} GB are free"));
                }
            }
        }
        for file in files {
            if file.exists() {
                continue;
            }
            let name = file.file_name().unwrap_or_default().to_string_lossy();
            let url = match download_url.strip_suffix(&filename) {
                Some(folder) => format!("{folder}{name}"),
                None => download_url.clone(),
            };
            info!("Downloading GGUF model from {} to {}...", url, file.display());
            self.downloader
                .download_file(&url, &file)
                .await
                .map_err(|e| anyhow!("Could not download the model from {}: {}", url, e))?;
        }

        Ok(target_file)
    }

    async fn connect_node_internal(
        &self,
        node_id: String,
        token: String,
        relay_url: String,
        model_source: Option<String>,
        model_name: Option<String>,
        node_type: Option<String>,
        pairing_secret: Option<String>,
        storage: Option<StorageOptions>,
        persist: bool,
    ) -> Result<String> {
        if !is_valid_node_id(&node_id) {
            return Err(anyhow!("Invalid node ID '{}'", node_id));
        }
        if let Some(secret) = &pairing_secret {
            parse_pairing_secret(secret)?;
        }

        if let Some(other) = node_type.as_deref().filter(|t| !matches!(*t, "llm" | "image" | "video" | storage::NODE_TYPE)) {
            return Err(anyhow!("This version of yumed does not support nodes of the type '{}'", other));
        }

        let _changing = self.changing_nodes.lock().await;
        let _step = ClearStep;
        set_step(Some("Preparing"));
        if !persist {
            // It may have been stopped or removed while this waited
            let config = Self::load_config_file(&self.config_path());
            if !config.nodes.iter().any(|n| n.node_id == node_id && n.enabled) {
                return Err(anyhow!("Node '{}' was stopped", node_id));
            }
        }

        // 1. If node is already connected and running, ensure enabled: true in config and return OK
        if let Some(active) = self.active_nodes.lock().await.get(&node_id) {
            if pairing_secret.is_some() {
                active.pairing_tx.send_replace(pairing_secret.clone());
            }
            let new_limit = storage.as_ref().and_then(|s| s.limit_gb);
            if let (Worker::Storage(running), Some(limit)) = (&active.worker, new_limit) {
                running.set_limit(limit.saturating_mul(storage::GB));
            }
            if persist {
                let config_file = self.config_path();
                let mut config = Self::load_config_file(&config_file);
                let mut updated = false;
                for n in &mut config.nodes {
                    if n.node_id == node_id {
                        n.enabled = true;
                        if !token.is_empty() {
                            n.token = token.clone();
                        }
                        if model_source.is_some() {
                            n.model_source = model_source.clone();
                        }
                        if model_name.is_some() {
                            n.model_name = model_name.clone();
                        }
                        if node_type.is_some() {
                            n.node_type = node_type.clone();
                        }
                        if pairing_secret.is_some() {
                            n.pairing_secret = pairing_secret.clone();
                        }
                        if let (Some(saved), Some(_)) = (&mut n.storage, new_limit) {
                            saved.limit_gb = new_limit;
                        }
                        updated = true;
                        break;
                    }
                }
                if updated {
                    let _ = Self::save_config_file(&config_file, &config);
                }
            }

            let msg = format!(
                "Node '{}' is already running and active (ensured enabled in configuration).",
                node_id
            );
            info!("{}", msg);
            return Ok(msg);
        }

        // 2. Merge existing config if model_source/model_name/node_type were omitted in current connect string
        let config_file = self.config_path();
        let existing_node = Self::load_config_file(&config_file)
            .nodes
            .into_iter()
            .find(|n| n.node_id == node_id);

        let final_node_type = node_type
            .or_else(|| existing_node.as_ref().and_then(|n| n.node_type.clone()))
            .or_else(|| Some("llm".to_string()));
        let is_video = final_node_type.as_deref() == Some("video");
        let is_image = is_video || final_node_type.as_deref() == Some("image");

        let known_source = existing_node.as_ref().and_then(|n| n.model_source.clone());
        let mut final_model_source = match model_source {
            // Keeps an earlier choice
            Some(source) if source == models::AUTOMATIC => known_source.or(Some(source)),
            source => source.or(known_source),
        };
        if !self.mock_mode && final_model_source.as_deref() == Some(models::AUTOMATIC) {
            let (name, source) = if is_image {
                let model = if is_video { image_models::recommend_video() } else { image_models::recommend() };
                (model.name, model.source)
            } else {
                let model = models::recommend(&System::detect(&self.work_dir));
                (model.name, model.source)
            };
            info!("Chose {} for this computer.", name);
            final_model_source = Some(source);
        }
        let final_model_name = model_name.or_else(|| existing_node.as_ref().and_then(|n| n.model_name.clone()));
        let final_pairing_secret = pairing_secret
            .or_else(|| existing_node.as_ref().and_then(|n| n.pairing_secret.clone()));

        // Before anything is saved, so that a wrong folder is not remembered
        let mut final_storage = None;
        let mut opened_storage = None;
        if final_node_type.as_deref() == Some(storage::NODE_TYPE) {
            let config = Self::load_config_file(&config_file);
            let is_other = |n: &&ConfiguredNode| n.node_id != node_id && n.node_type.as_deref() == Some(storage::NODE_TYPE);
            if let Some(other) = config.nodes.iter().find(is_other) {
                return Err(anyhow!(
                    "This computer already has a storage node. To replace it, first run: yumed --disconnect {}",
                    other.node_id
                ));
            }
            let known = existing_node.as_ref().and_then(|n| n.storage.clone());
            match self.open_storage(&node_id, known.clone(), storage.unwrap_or_default()).await {
                Ok((storage, options)) => {
                    final_storage = Some(options);
                    opened_storage = Some(Ok(storage));
                }
                Err(e) if existing_node.is_none() => return Err(e),
                Err(e) => {
                    final_storage = known;
                    opened_storage = Some(Err(e));
                }
            }
        }

        info!(
            "Registering and launching compute node: {} (Type: {:?}, Model: {:?}, Relay: {})...",
            node_id,
            final_node_type.as_deref().unwrap_or("llm"),
            final_model_name.as_deref().or(final_model_source.as_deref()).unwrap_or("Default"),
            relay_url
        );

        if persist && existing_node.is_none() {
            // Saved before the download, so that it continues if the computer is turned off meanwhile
            let mut config = Self::load_config_file(&config_file);
            config.nodes.push(ConfiguredNode {
                node_id: node_id.clone(),
                token: token.clone(),
                relay_url: relay_url.clone(),
                model_source: final_model_source.clone(),
                model_name: final_model_name.clone(),
                node_type: final_node_type.clone(),
                pairing_secret: final_pairing_secret.clone(),
                enabled: true,
                last_error: None,
                storage: final_storage.clone(),
            });
            Self::save_config_file(&config_file, &config)?;
        }

        let node_dir = self.work_dir.join("nodes").join(&node_id);
        std::fs::create_dir_all(&node_dir)?;
        let identity = Arc::new(NodeIdentity::load_or_create(&node_dir, &node_id)?);
        info!("Node '{}' key fingerprint: {}", node_id, identity.fingerprint());

        let (crash_tx, mut crash_rx) = tokio::sync::mpsc::channel::<String>(1);
        let has_failed = existing_node.as_ref().is_some_and(|n| n.last_error.is_some());
        let started = match opened_storage {
            Some(storage) => storage.map(Worker::Storage),
            None => {
                let engine = if is_image {
                    self.prepare_image_model(final_model_source.as_deref(), is_video, &node_dir, crash_tx).await
                } else {
                    self.prepare_llama(final_model_source.as_deref(), crash_tx).await
                };
                match engine {
                    // New nodes are tried out, so that the owner sees at once if the model does not work, and
                    // those that failed stay offline until it does. Others stay asleep until someone needs
                    // them, for example when the computer starts.
                    Ok(engine) => self.give_place(engine, persist || has_failed).await,
                    Err(e) => Err(e),
                }
            }
        };
        let worker = match started {
            Ok(worker) => worker,
            Err(e) => {
                warn!("Failed to launch node '{}': {}", node_id, e);
                let mut config = Self::load_config_file(&config_file);
                if let Some(n) = config.nodes.iter_mut().find(|n| n.node_id == node_id) {
                    n.enabled = false;
                    n.last_error = Some(e.to_string());
                } else if persist {
                    config.nodes.push(ConfiguredNode {
                        node_id: node_id.clone(),
                        token: token.clone(),
                        relay_url: relay_url.clone(),
                        model_source: final_model_source.clone(),
                        model_name: final_model_name.clone(),
                        node_type: final_node_type.clone(),
                        pairing_secret: final_pairing_secret.clone(),
                        enabled: false,
                        last_error: Some(e.to_string()),
                        storage: final_storage.clone(),
                    });
                }
                let _ = Self::save_config_file(&config_file, &config);
                return Err(anyhow!("Failed to launch compute node '{}': {:#}", node_id, e));
            }
        };

        // Kept until the node is registered, so that the crash watcher below finds it
        let mut nodes = self.active_nodes.lock().await;

        let effective_relay = if relay_url.is_empty() {
            self.default_relay_url
                .clone()
                .unwrap_or_else(|| crate::DEFAULT_RELAY_URL.to_string())
        } else if relay_url.starts_with("ws://localhost")
            || relay_url.starts_with("ws://127.0.0.1")
            || relay_url.starts_with("http://localhost")
            || relay_url.starts_with("http://127.0.0.1")
        {
            if let Some(ref def) = self.default_relay_url {
                if !def.contains("localhost") && !def.contains("127.0.0.1") {
                    info!(
                        "Rewriting incoming localhost relay URL '{}' to configured daemon relay '{}'",
                        relay_url, def
                    );
                    def.clone()
                } else {
                    relay_url.clone()
                }
            } else {
                relay_url.clone()
            }
        } else {
            relay_url.clone()
        };

        let (cancel_tx, cancel_rx) = oneshot::channel();
        let relay_token = format!("{}:{}", node_id, token);
        let (pairing_tx, pairing_rx) = watch::channel(final_pairing_secret.clone());
        let relay_client = RelayClient::new(
            effective_relay.clone(),
            relay_token,
            worker.clone(),
            Arc::clone(&identity),
            pairing_rx,
        );

        let node_id_clone = node_id.clone();
        tokio::spawn(async move {
            tokio::select! {
                _ = relay_client.run() => {
                    info!("Relay client for node '{}' terminated.", node_id_clone);
                }
                _ = cancel_rx => {
                    info!("Relay client for node '{}' cancelled via daemon manager.", node_id_clone);
                }
            }
        });

        // Spawn runtime crash watcher for this node
        let active_nodes_clone = Arc::clone(&self.active_nodes);
        let config_path_clone = self.config_path();
        let node_id_for_crash = node_id.clone();

        tokio::spawn(async move {
            if let Some(err_msg) = crash_rx.recv().await {
                warn!("Node '{}' engine crashed: {}. Closing node...", node_id_for_crash, err_msg);
                let mut lock = active_nodes_clone.lock().await;
                if let Some(node) = lock.remove(&node_id_for_crash) {
                    let _ = node.cancel_tx.send(());
                    node.worker.stop().await;
                }
                drop(lock);

                let mut cfg = NodeManager::load_config_file(&config_path_clone);
                for n in &mut cfg.nodes {
                    if n.node_id == node_id_for_crash {
                        // Stays enabled, so that it is started again
                        n.last_error = Some(err_msg.clone());
                        break;
                    }
                }
                let _ = NodeManager::save_config_file(&config_path_clone, &cfg);
                tracing::error!("Node '{}' was closed due to an engine crash: {}", node_id_for_crash, err_msg);
            }
        });

        nodes.insert(
            node_id.clone(),
            ActiveNode {
                node_id: node_id.clone(),
                token: token.clone(),
                relay_url: effective_relay.clone(),
                model_source: final_model_source.clone(),
                model_name: final_model_name.clone(),
                node_type: final_node_type.clone(),
                worker,
                cancel_tx,
                identity,
                pairing_tx,
            },
        );

        // 2. Persist to config.json (or update saved relay if rewritten)
        {
            let config_file = self.config_path();
            let mut config = Self::load_config_file(&config_file);
            let mut found = false;
            for n in &mut config.nodes {
                if n.node_id == node_id {
                    n.relay_url = effective_relay.clone();
                    n.last_error = None;
                    n.storage = final_storage.clone();
                    if persist {
                        n.token = token.clone();
                        n.model_source = final_model_source.clone();
                        n.model_name = final_model_name.clone();
                        n.node_type = final_node_type.clone();
                        n.pairing_secret = final_pairing_secret.clone();
                        n.enabled = true;
                    }
                    found = true;
                    break;
                }
            }
            if !found && persist {
                config.nodes.push(ConfiguredNode {
                    node_id: node_id.clone(),
                    token,
                    relay_url: effective_relay,
                    model_source: final_model_source,
                    model_name: final_model_name,
                    node_type: final_node_type,
                    pairing_secret: final_pairing_secret,
                    enabled: true,
                    last_error: None,
                    storage: final_storage,
                });
            }
            let _ = Self::save_config_file(&config_file, &config);
        }

        let success_msg = format!("Node '{}' connected successfully to relay.", node_id);
        info!("{}", success_msg);
        Ok(success_msg)
    }

    /// Stop an active node and mark it as enabled: false in config.json so it doesn't auto-restart.
    pub async fn stop_node(&self, node_id: &str) -> Result<String> {
        let _changing = self.changing_nodes.lock().await;
        let mut nodes = self.active_nodes.lock().await;

        let was_active = if let Some(node) = nodes.remove(node_id) {
            let _ = node.cancel_tx.send(());
            node.worker.stop().await;
            true
        } else {
            false
        };

        // Mark enabled: false in config.json
        let config_file = self.config_path();
        let mut config = Self::load_config_file(&config_file);
        let mut found = false;

        for n in &mut config.nodes {
            if n.node_id == node_id {
                n.enabled = false;
                n.last_error = None;
                found = true;
                break;
            }
        }

        if found {
            Self::save_config_file(&config_file, &config)?;
        }

        if was_active || found {
            let msg = format!(
                "Node '{}' stopped and marked as disabled in configuration.",
                node_id
            );
            info!("{}", msg);
            Ok(msg)
        } else {
            Err(anyhow!(
                "Node '{}' was not found in active nodes or configuration.",
                node_id
            ))
        }
    }

    /// Start a stopped/disabled node from config.json and mark it as enabled: true.
    pub async fn start_node(&self, node_id: &str) -> Result<String> {
        let config_file = self.config_path();
        let mut config = Self::load_config_file(&config_file);

        let target_node = config
            .nodes
            .iter()
            .find(|n| n.node_id == node_id)
            .cloned();

        let node = target_node.ok_or_else(|| {
            anyhow!(
                "Node '{}' not found in configuration. Connect it first using --connect.",
                node_id
            )
        })?;

        // Mark enabled: true in config.json
        for n in &mut config.nodes {
            if n.node_id == node_id {
                n.enabled = true;
                break;
            }
        }
        let _ = Self::save_config_file(&config_file, &config);

        self.connect_node_internal(
            node.node_id.clone(),
            node.token,
            node.relay_url,
            node.model_source,
            node.model_name,
            node.node_type,
            node.pairing_secret,
            None,
            false,
        )
        .await
    }

    /// Disconnect and completely remove a node from config.json (or 'all' for all nodes).
    pub async fn disconnect_node(&self, node_id: &str) -> Result<String> {
        let _changing = self.changing_nodes.lock().await;
        let mut nodes = self.active_nodes.lock().await;

        if node_id.trim().eq_ignore_ascii_case("all") {
            let all_ids: Vec<String> = nodes.keys().cloned().collect();
            for id in all_ids {
                if let Some(node) = nodes.remove(&id) {
                    let _ = node.cancel_tx.send(());
                    node.worker.stop().await;
                }
            }
            let config_file = self.config_path();
            let mut config = Self::load_config_file(&config_file);
            let count = config.nodes.len();
            config.nodes.clear();
            Self::save_config_file(&config_file, &config)?;
            let msg = format!("Disconnected and removed all {} node(s) from configuration.", count);
            info!("{}", msg);
            return Ok(msg);
        }

        let was_active = if let Some(node) = nodes.remove(node_id) {
            let _ = node.cancel_tx.send(());
            node.worker.stop().await;
            true
        } else {
            false
        };

        // Remove from config.json
        let config_file = self.config_path();
        let mut config = Self::load_config_file(&config_file);
        let initial_len = config.nodes.len();
        // Never deleted by yumed itself: this cannot be undone
        let kept_files = config.nodes.iter().find(|n| n.node_id == node_id).and_then(|n| n.storage.as_ref())
            .and_then(|s| s.dir.as_ref())
            .map(|dir| format!(" Its encrypted files are still in {}.", dir.join(node_id).display()));
        config.nodes.retain(|n| n.node_id != node_id);

        if config.nodes.len() != initial_len {
            Self::save_config_file(&config_file, &config)?;
        }

        if was_active || config.nodes.len() != initial_len {
            let msg = format!(
                "Node '{}' disconnected and removed from configuration.{}",
                node_id,
                kept_files.unwrap_or_default()
            );
            info!("{}", msg);
            Ok(msg)
        } else {
            Err(anyhow!(
                "Node '{}' was not found in active nodes or configuration.",
                node_id
            ))
        }
    }

    /// The model of a chat node that runs here, and its place in the memory
    pub async fn chat_model(&self, node_id: &str) -> Option<(Arc<LlamaManager>, Place)> {
        match &self.active_nodes.lock().await.get(node_id)?.worker {
            Worker::Model { engine: Engine::Text(manager), place } => Some((Arc::clone(manager), place.clone())),
            _ => None,
        }
    }

    pub async fn list_nodes(&self) -> Vec<String> {
        let nodes = self.active_nodes.lock().await;
        nodes.keys().cloned().collect()
    }

    /// Key fingerprints of the running nodes, by node ID.
    pub async fn fingerprints(&self) -> HashMap<String, String> {
        let nodes = self.active_nodes.lock().await;
        nodes.iter().map(|(id, n)| (id.clone(), n.identity.fingerprint())).collect()
    }

    pub async fn get_configured_nodes(&self) -> Vec<ConfiguredNode> {
        let config = Self::load_config_file(&self.config_path());
        config.nodes
    }

    pub async fn stop_all(&self) {
        let _changing = self.changing_nodes.lock().await;
        let mut nodes = self.active_nodes.lock().await;
        for (id, node) in nodes.drain() {
            let _ = node.cancel_tx.send(());
            node.worker.stop().await;
            info!("Stopped node '{}'.", id);
        }
    }
}

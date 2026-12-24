use crate::autostart::Autostart;
use crate::downloader::Downloader;
use crate::e2ee::{parse_pairing_secret, write_private_file, NodeIdentity};
use crate::hardware::System;
use crate::llama_installer::LlamaInstaller;
use crate::llama_manager::LlamaManager;
use crate::local_server::ConnectPayload;
use crate::models;
use crate::relay_client::RelayClient;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, Ordering};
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

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
pub struct DaemonConfig {
    pub nodes: Vec<ConfiguredNode>,
    /// Whether the user was asked about starting yumed automatically
    #[serde(default)]
    pub autostart_asked: bool,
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
}

pub struct ActiveNode {
    pub node_id: String,
    pub token: String,
    pub relay_url: String,
    pub model_source: Option<String>,
    pub model_name: Option<String>,
    pub node_type: Option<String>,
    pub llama_manager: Arc<LlamaManager>,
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
    /// Held while a node is started, stopped or removed. Starting can include long downloads, during
    /// which `active_nodes` must stay free so that status requests are answered.
    changing_nodes: Mutex<()>,
    pub downloader: Downloader,
    next_port: AtomicU16,
    /// Asks the main program to exit
    pub shutdown: tokio::sync::Notify,
    pub autostart: Option<Autostart>,
}

/// How long to wait before the first new attempt to start a node, doubled after each failure
pub const RETRY_DELAY: Duration = Duration::from_secs(30);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(600);

impl NodeManager {
    pub fn new(work_dir: PathBuf, mock_mode: bool, local_api_url: Option<String>) -> Self {
        Self {
            work_dir,
            mock_mode,
            local_api_url,
            default_relay_url: None,
            active_nodes: Arc::new(Mutex::new(HashMap::new())),
            changing_nodes: Mutex::new(()),
            downloader: Downloader::new(),
            next_port: AtomicU16::new(49152),
            shutdown: tokio::sync::Notify::new(),
            autostart: None,
        }
    }

    pub fn set_default_relay_url(&mut self, url: Option<String>) {
        self.default_relay_url = url;
    }

    pub fn is_busy(&self) -> bool {
        self.changing_nodes.try_lock().is_err()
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
            true,
        )
        .await
    }

    /// Installs llama.cpp and the model if needed and starts them. There is deliberately no fallback
    /// to mock replies: they would look like a broken model.
    async fn start_llama(
        &self,
        model_source: Option<&str>,
        port: u16,
        crash_tx: tokio::sync::mpsc::Sender<String>,
    ) -> Result<Arc<LlamaManager>> {
        let (mut bin_path, mut model_path) = (None, None);
        if !self.mock_mode && self.local_api_url.is_none() {
            bin_path = Some(
                LlamaInstaller::ensure_installed(&self.work_dir)
                    .await
                    .map_err(|e| anyhow!("Could not install llama.cpp: {}", e))?,
            );
            model_path = Some(self.resolve_model_path(model_source).await?);
        }
        let manager = Arc::new(LlamaManager::new(
            self.work_dir.clone(),
            self.local_api_url.clone(),
            self.mock_mode,
            bin_path,
            model_path,
        ));
        manager.set_crash_sender(crash_tx).await;
        if let Some(model) = model_source.and_then(models::find) {
            *manager.model_args.lock().await = model.args;
            manager.checks_before_search.store(model.checks_before_search, Ordering::SeqCst);
        }
        if let Err(e) = manager.start_llama_server(port).await {
            manager.stop_server().await;
            return Err(e);
        }
        Ok(manager)
    }

    /// Skips ports in use. A server that already answers there would be mistaken for the new one.
    fn free_port(&self) -> Result<u16> {
        (0..1000)
            .map(|_| self.next_port.fetch_add(1, Ordering::SeqCst))
            .find(|&port| port >= 1024 && std::net::TcpListener::bind(("127.0.0.1", port)).is_ok())
            .ok_or_else(|| anyhow!("No free local port was found"))
    }

    async fn resolve_model_path(&self, source: Option<&str>) -> Result<PathBuf> {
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
        if !target_file.exists() {
            info!("Downloading GGUF model from {} to {}...", download_url, target_file.display());
            self.downloader
                .download_file(&download_url, &target_file)
                .await
                .map_err(|e| anyhow!("Could not download the model from {}: {}", download_url, e))?;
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
        persist: bool,
    ) -> Result<String> {
        if !is_valid_node_id(&node_id) {
            return Err(anyhow!("Invalid node ID '{}'", node_id));
        }
        if let Some(secret) = &pairing_secret {
            parse_pairing_secret(secret)?;
        }

        let _changing = self.changing_nodes.lock().await;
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

        let known_source = existing_node.as_ref().and_then(|n| n.model_source.clone());
        let mut final_model_source = match model_source {
            // Keeps an earlier choice
            Some(source) if source == models::AUTOMATIC => known_source.or(Some(source)),
            source => source.or(known_source),
        };
        if !self.mock_mode && final_model_source.as_deref() == Some(models::AUTOMATIC) {
            let model = models::recommend(&System::detect(&self.work_dir));
            info!("Chose {} for this computer.", model.name);
            final_model_source = Some(model.source);
        }
        let final_model_name = model_name.or_else(|| existing_node.as_ref().and_then(|n| n.model_name.clone()));
        let final_node_type = node_type
            .or_else(|| existing_node.as_ref().and_then(|n| n.node_type.clone()))
            .or_else(|| Some("llm".to_string()));
        let final_pairing_secret = pairing_secret
            .or_else(|| existing_node.as_ref().and_then(|n| n.pairing_secret.clone()));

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
            });
            Self::save_config_file(&config_file, &config)?;
        }

        let port = self.free_port()?;
        let node_dir = self.work_dir.join("nodes").join(&node_id);
        std::fs::create_dir_all(&node_dir)?;
        let identity = Arc::new(NodeIdentity::load_or_create(&node_dir, &node_id)?);
        info!("Node '{}' key fingerprint: {}", node_id, identity.fingerprint());

        let (crash_tx, mut crash_rx) = tokio::sync::mpsc::channel::<String>(1);
        let llama_mgr = match self.start_llama(final_model_source.as_deref(), port, crash_tx).await {
            Ok(manager) => manager,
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
            Arc::clone(&llama_mgr),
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
                    node.llama_manager.stop_server().await;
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
                llama_manager: llama_mgr,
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
            node.llama_manager.stop_server().await;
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
                    node.llama_manager.stop_server().await;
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
            node.llama_manager.stop_server().await;
            true
        } else {
            false
        };

        // Remove from config.json
        let config_file = self.config_path();
        let mut config = Self::load_config_file(&config_file);
        let initial_len = config.nodes.len();
        config.nodes.retain(|n| n.node_id != node_id);

        if config.nodes.len() != initial_len {
            Self::save_config_file(&config_file, &config)?;
        }

        if was_active || config.nodes.len() != initial_len {
            let msg = format!("Node '{}' disconnected and removed from configuration.", node_id);
            info!("{}", msg);
            Ok(msg)
        } else {
            Err(anyhow!(
                "Node '{}' was not found in active nodes or configuration.",
                node_id
            ))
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
            node.llama_manager.stop_server().await;
            info!("Stopped node '{}'.", id);
        }
    }
}

//! Starts, watches and stops the programs that run the models.

use anyhow::{anyhow, Context, Result};
use reqwest::RequestBuilder;
use serde_json::Value;
use std::collections::VecDeque;
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{info, warn};

pub const LOAD_TIMEOUT: Duration = Duration::from_secs(300);

pub struct Sidecar {
    name: &'static str,
    /// Ends the watcher of the running program, and the watcher itself
    stop_signal: Mutex<Option<(oneshot::Sender<()>, tokio::task::JoinHandle<()>)>>,
    active_port: Mutex<Option<u16>>,
    recent_logs: Arc<Mutex<VecDeque<String>>>,
    is_intentional_stop: Arc<AtomicBool>,
    crash_sender: Arc<Mutex<Option<mpsc::Sender<String>>>>,
}

impl Sidecar {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            stop_signal: Mutex::new(None),
            active_port: Mutex::new(None),
            recent_logs: Arc::new(Mutex::new(VecDeque::with_capacity(50))),
            is_intentional_stop: Arc::new(AtomicBool::new(false)),
            crash_sender: Arc::new(Mutex::new(None)),
        }
    }

    pub async fn set_crash_sender(&self, tx: mpsc::Sender<String>) {
        *self.crash_sender.lock().await = Some(tx);
    }

    pub async fn active_port(&self) -> Option<u16> {
        *self.active_port.lock().await
    }

    /// Lets a program find the libraries next to it.
    pub fn use_own_libraries(cmd: &mut Command, binary: &Path) {
        if let Some(parent) = binary.parent() {
            let current = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", format!("{}:{}", parent.display(), current));
        }
    }

    /// Returns once the program answers `health` on `port`.
    pub async fn start(
        &self,
        mut cmd: Command,
        port: u16,
        is_verbose: bool,
        load_timeout: Duration,
        health: impl Fn() -> RequestBuilder,
    ) -> Result<()> {
        let name = self.name;
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);

        self.is_intentional_stop.store(false, Ordering::SeqCst);
        let mut child = cmd.spawn().with_context(|| {
            format!("Failed to spawn {name} process at {}", cmd.as_std().get_program().to_string_lossy())
        })?;

        self.recent_logs.lock().await.clear();
        if let Some(stdout) = child.stdout.take() {
            self.keep_logs(stdout, is_verbose);
        }
        if let Some(stderr) = child.stderr.take() {
            self.keep_logs(stderr, is_verbose);
        }

        if let Err(e) = self.wait_until_ready(&mut child, load_timeout, health).await {
            let _ = child.kill().await;
            self.report_failure(e.to_string());
            return Err(e);
        }
        *self.active_port.lock().await = Some(port);
        self.watch(child).await;
        info!("{name} sidecar process started successfully on port {port}.");
        Ok(())
    }

    /// A model that cannot be loaded is as useless as one that crashed. The request that needed it gets its
    /// answer first, since the node goes offline then.
    fn report_failure(&self, message: String) {
        let crash_sender = Arc::clone(&self.crash_sender);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if let Some(tx) = crash_sender.lock().await.as_ref() {
                let _ = tx.send(message).await;
            }
        });
    }

    fn keep_logs(&self, output: impl AsyncRead + Unpin + Send + 'static, is_verbose: bool) {
        let (name, logs) = (self.name, Arc::clone(&self.recent_logs));
        tokio::spawn(async move {
            let mut reader = BufReader::new(output).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                let lower = line.to_lowercase();
                if is_verbose {
                    tracing::info!("[{name}] {line}");
                } else if lower.contains("error") || lower.contains("failed") {
                    tracing::error!("[{name}] {line}");
                } else if lower.contains("warn") {
                    tracing::warn!("[{name}] {line}");
                } else {
                    tracing::debug!("[{name}] {line}");
                }
                let mut logs = logs.lock().await;
                if logs.len() >= 40 {
                    logs.pop_front();
                }
                logs.push_back(line);
            }
        });
    }

    /// Large models can take minutes to load from a slow disk; a crash is noticed right away.
    async fn wait_until_ready(&self, child: &mut Child, load_timeout: Duration, health: impl Fn() -> RequestBuilder) -> Result<()> {
        let started = std::time::Instant::now();
        while started.elapsed() < load_timeout {
            if let Ok(Some(status)) = child.try_wait() {
                tokio::time::sleep(Duration::from_millis(60)).await;
                return Err(anyhow!(
                    "{} process exited immediately with status: {}. {}",
                    self.name,
                    status,
                    error_summary(&self.recent_logs).await
                ));
            }
            if let Ok(response) = health().send().await {
                if response.status().is_success() {
                    // llama-server says "loading model" until it is ready
                    let body = response.json::<Value>().await.unwrap_or_default();
                    if matches!(body["status"].as_str().unwrap_or_default(), "ok" | "") {
                        return Ok(());
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        Err(anyhow!(
            "{} was not ready within {} seconds: {}",
            self.name,
            load_timeout.as_secs(),
            error_summary(&self.recent_logs).await
        ))
    }

    /// Reports it if the program ends without having been stopped.
    async fn watch(&self, mut child: Child) {
        let (stop_tx, stop_rx) = oneshot::channel();
        let name = self.name;
        let intentional = Arc::clone(&self.is_intentional_stop);
        let crash_sender = Arc::clone(&self.crash_sender);
        let logs = Arc::clone(&self.recent_logs);
        let watcher = tokio::spawn(async move {
            tokio::select! {
                status = child.wait() => {
                    if !intentional.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(60)).await;
                        let summary = error_summary(&logs).await;
                        let message = format!("{name} process exited unexpectedly ({status:?}): {summary}");
                        warn!("{}", message);
                        if let Some(tx) = crash_sender.lock().await.as_ref() {
                            let _ = tx.send(message).await;
                        }
                    }
                }
                _ = stop_rx => {
                    info!("Received stop signal for {name} process. Terminating...");
                    let _ = child.kill().await;
                }
            }
        });
        *self.stop_signal.lock().await = Some((stop_tx, watcher));
    }

    pub async fn stop(&self) {
        self.is_intentional_stop.store(true, Ordering::SeqCst);
        *self.active_port.lock().await = None;
        if let Some((tx, watcher)) = self.stop_signal.lock().await.take() {
            let _ = tx.send(());
            // Otherwise yumed could exit first and leave the program running
            let _ = tokio::time::timeout(Duration::from_secs(5), watcher).await;
        }
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.is_intentional_stop.store(true, Ordering::SeqCst);
        if let Some((tx, _)) = self.stop_signal.get_mut().take() {
            let _ = tx.send(());
        }
    }
}

async fn error_summary(logs: &Mutex<VecDeque<String>>) -> String {
    let logs = logs.lock().await;
    let is_error = |line: &&String| {
        let lower = line.to_lowercase();
        ["error", "failed", "unknown", "invalid", "exception"].iter().any(|word| lower.contains(word))
    };
    let mut lines: Vec<&str> = logs.iter().rev().filter(is_error).take(3).map(|l| l.trim()).collect();
    if lines.is_empty() {
        lines = logs.iter().rev().take(2).map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    }
    lines.reverse();
    if lines.is_empty() {
        "Check model format and GPU configuration.".to_string()
    } else {
        lines.join(" | ")
    }
}

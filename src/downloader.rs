use crate::hardware::free_disk_bytes;
use anyhow::{anyhow, Result};
use futures_util::StreamExt;
use reqwest::{header, Client, StatusCode};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;
use tracing::{info, warn};

/// The download that is running. There is only one at a time, because nodes start one by one.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Progress {
    pub file: String,
    pub done: u64,
    pub total: Option<u64>,
}

static PROGRESS: Mutex<Option<Progress>> = Mutex::new(None);

pub fn progress() -> Option<Progress> {
    PROGRESS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

static STEP: Mutex<Option<&'static str>> = Mutex::new(None);

/// What a node that is starting is doing, if it is not downloading
pub fn step() -> Option<&'static str> {
    *STEP.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn set_step(step: Option<&'static str>) {
    *STEP.lock().unwrap_or_else(|e| e.into_inner()) = step;
}

/// Clears the step however the start of a node ends.
pub struct ClearStep;
impl Drop for ClearStep {
    fn drop(&mut self) {
        set_step(None);
    }
}

impl Progress {
    /// For the terminal
    pub fn describe(&self) -> String {
        let what = match self.file.as_str() {
            f if f.starts_with("llama_release") => "llama.cpp",
            f if f.starts_with("sd_release") => "stable-diffusion.cpp",
            f if f.starts_with("cuda-runtime") => "the NVIDIA libraries",
            _ => "the model",
        };
        let gb = |bytes: u64| bytes as f64 / 1e9;
        match self.total.filter(|total| *total > 0) {
            Some(total) => format!(
                "Downloading {what}: {:.1} of {:.1} GB ({}%)", gb(self.done), gb(total), self.done.saturating_mul(100) / total
            ),
            None => format!("Downloading {what}: {:.1} GB", gb(self.done)),
        }
    }
}

fn set_progress(progress: Option<Progress>) {
    *PROGRESS.lock().unwrap_or_else(|e| e.into_inner()) = progress;
}

/// Clears the progress however the download ends.
struct ClearProgress;
impl Drop for ClearProgress {
    fn drop(&mut self) {
        set_progress(None);
    }
}

/// Left free on the disk, so that the computer keeps working
const DISK_RESERVE: u64 = 1024 * 1024 * 1024;
const MAX_ATTEMPTS: u32 = 5;

enum Failure {
    /// Trying again would not help
    Final(anyhow::Error),
    /// The connection broke. `resumed` means that the next attempt can continue from there.
    Interrupted { error: anyhow::Error, resumed: bool },
}

pub struct Downloader {
    client: Client,
    /// Before the second attempt, doubled each time
    pub retry_delay: Duration,
}

impl Downloader {
    pub fn new() -> Self {
        Self {
            client: Client::builder()
                .user_agent(concat!("yumed/", env!("CARGO_PKG_VERSION")))
                .connect_timeout(Duration::from_secs(20))
                .read_timeout(Duration::from_secs(60))
                .build()
                .unwrap_or_default(),
            retry_delay: Duration::from_secs(2),
        }
    }

    /// Downloads to a temporary name first, so that an interrupted download is not mistaken for a
    /// complete file. What is already there is continued, also after a restart.
    pub async fn download_file(&self, url: &str, destination: &Path) -> Result<PathBuf> {
        if let Some(parent) = destination.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        info!("Downloading from {} to {}", url, destination.display());
        let mut partial = destination.as_os_str().to_owned();
        partial.push(".part");
        let partial = PathBuf::from(partial);

        let _clear = ClearProgress;
        let mut attempt = 1;
        loop {
            match self.continue_download(url, destination, &partial).await {
                Ok(()) => break,
                Err(Failure::Final(e)) => return Err(e),
                Err(Failure::Interrupted { error, resumed }) => {
                    if resumed {
                        attempt = 1;
                    }
                    if attempt >= MAX_ATTEMPTS {
                        return Err(error);
                    }
                    warn!("{:#}. Trying again...", error);
                    tokio::time::sleep(self.retry_delay * 2u32.pow(attempt - 1)).await;
                    attempt += 1;
                }
            }
        }
        std::fs::rename(&partial, destination)?;
        info!("Download completed.");
        Ok(destination.to_path_buf())
    }

    async fn continue_download(&self, url: &str, destination: &Path, partial: &Path) -> Result<(), Failure> {
        let stop = |e: std::io::Error| Failure::Final(e.into());
        let existing = std::fs::metadata(partial).map(|m| m.len()).unwrap_or(0);
        let mut request = self.client.get(url);
        if existing > 0 {
            request = request.header(header::RANGE, format!("bytes={existing}-"));
        }
        let res = request
            .send()
            .await
            .map_err(|e| Failure::Interrupted { error: anyhow!("HTTP request failed: {}", e), resumed: false })?;

        let status = res.status();
        if status == StatusCode::RANGE_NOT_SATISFIABLE {
            // The file changed or was already complete. Start over to be sure.
            std::fs::remove_file(partial).map_err(stop)?;
            return Err(Failure::Interrupted { error: anyhow!("The download could not be continued"), resumed: false });
        }
        if !status.is_success() {
            let error = anyhow!("Failed to download file: HTTP status {}", status);
            return Err(if status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS {
                Failure::Interrupted { error, resumed: false }
            } else {
                Failure::Final(error)
            });
        }

        let resumes = status == StatusCode::PARTIAL_CONTENT;
        let mut done = if resumes { existing } else { 0 };
        let remaining = res.content_length();
        let total = remaining.map(|r| r + done);
        if let (Some(remaining), Some(free)) = (remaining, partial.parent().and_then(free_disk_bytes)) {
            if remaining + DISK_RESERVE > free {
                let gb = |bytes: u64| bytes as f64 / 1e9;
                return Err(Failure::Final(anyhow!(
                    "Not enough disk space: {:.1} GB are needed, but only {:.1} GB are free",
                    gb(remaining + DISK_RESERVE),
                    gb(free)
                )));
            }
        }

        let mut file: File = if resumes {
            OpenOptions::new().append(true).open(partial).map_err(stop)?
        } else {
            File::create(partial).map_err(stop)?
        };
        let name = destination.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let mut stream = res.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| Failure::Interrupted {
                error: anyhow!("Error streaming download chunk: {}", e),
                resumed: resumes && done > existing,
            })?;
            file.write_all(&chunk).map_err(stop)?;
            done += chunk.len() as u64;
            set_progress(Some(Progress { file: name.clone(), done, total }));
        }
        if total.is_some_and(|total| done != total) {
            return Err(Failure::Interrupted { error: anyhow!("The download ended early"), resumed: resumes && done > existing });
        }
        file.sync_all().map_err(stop)?;
        Ok(())
    }
}

use anyhow::{anyhow, Result};
use futures_util::StreamExt;
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use tracing::info;

pub struct Downloader {
    client: Client,
}

impl Downloader {
    pub fn new() -> Self {
        Self {
            client: Client::builder()
                .user_agent(concat!("yumed/", env!("CARGO_PKG_VERSION")))
                .build()
                .unwrap_or_default(),
        }
    }

    pub async fn download_file(
        &self,
        url: &str,
        destination: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<PathBuf> {
        if let Some(parent) = destination.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        info!("Downloading from {} to {}", url, destination.display());

        let res = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|e| anyhow!("HTTP request failed: {}", e))?;

        if !res.status().is_success() {
            return Err(anyhow!("Failed to download file: HTTP status {}", res.status()));
        }

        let mut stream = res.bytes_stream();
        // Written to a temporary name first, so that an interrupted download is not mistaken for a
        // complete file on the next start
        let mut partial = destination.as_os_str().to_owned();
        partial.push(".part");
        let partial = PathBuf::from(partial);
        let mut file = File::create(&partial)?;
        let mut hasher = Sha256::new();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| anyhow!("Error streaming download chunk: {}", e))?;
            file.write_all(&chunk)?;
            hasher.update(&chunk);
        }

        let calculated_hash = hex::encode(hasher.finalize());
        info!("Download completed. SHA256: {}", calculated_hash);

        if let Some(expected) = expected_sha256 {
            if calculated_hash.to_lowercase() != expected.to_lowercase() {
                // Delete invalid download
                let _ = std::fs::remove_file(&partial);
                return Err(anyhow!(
                    "SHA256 mismatch! Expected: {}, Calculated: {}",
                    expected,
                    calculated_hash
                ));
            }
            info!("SHA256 verification successful.");
        }

        file.sync_all()?;
        drop(file);
        std::fs::rename(&partial, destination)?;
        Ok(destination.to_path_buf())
    }
}

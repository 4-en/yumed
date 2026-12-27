//! Installs stable-diffusion.cpp. Unlike llama.cpp it is not built from source: that needs
//! large tools for graphics cards which almost nobody has.

use crate::downloader::Downloader;
use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use tracing::{info, warn};

/// Fixed, because its options change between releases.
pub const RELEASE: &str = "master-1307-0a45f1e";
const PROGRAM: &str = if cfg!(windows) { "sd-server.exe" } else { "sd-server" };

/// The file for a system and the hash that GitHub shows for it. Vulkan works with NVIDIA, AMD and
/// Intel, and there is no CUDA build for Linux.
pub fn release_file(os: &str, arch: &str) -> Option<(&'static str, &'static str)> {
    Some(match (os, arch) {
        ("linux", "x86_64") => (
            "sd-master-0a45f1e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
            "1ad5020b26750e9002e33926f6bcf2f9b94e9c5c3c0e83c04da697ddec0c31e8",
        ),
        ("windows", "x86_64") => (
            "sd-master-0a45f1e-bin-win-vulkan-x64.zip",
            "c5243240d92027d2b59e835e8e863d83bfad5494b2ba551707189767ef56b8f8",
        ),
        ("macos", "aarch64") => (
            "sd-master-0a45f1e-bin-Darwin-macOS-26.7.3-arm64.zip",
            "01c76ce533a1b1071a6e9c790de6a48f0cbdf254b19f039948e4b94caa6b3b11",
        ),
        _ => return None,
    })
}

fn run(binary: &Path, argument: &str) -> Option<String> {
    let mut cmd = Command::new(binary);
    if let Some(dir) = binary.parent() {
        cmd.env("LD_LIBRARY_PATH", dir);
    }
    let output = cmd.arg(argument).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Unpacks a downloaded archive into `target`, but only if it is the expected one.
pub fn unpack(archive: &Path, sha256: &str, target: &Path) -> Result<()> {
    let mut file = std::fs::File::open(archive)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    if hex::encode(hash.finalize()) != sha256 {
        bail!("The downloaded stable-diffusion.cpp is not the expected file");
    }
    // Not visible under its final name until it is complete
    let unpacked = target.with_extension("part");
    let _ = std::fs::remove_dir_all(&unpacked);
    zip::ZipArchive::new(std::fs::File::open(archive)?)?.extract(&unpacked)?;
    let _ = std::fs::remove_dir_all(target);
    std::fs::rename(&unpacked, target)?;
    Ok(())
}

/// It gets its own folder, because it comes with other versions of the libraries of llama.cpp.
pub async fn ensure_installed(work_dir: &Path) -> Result<PathBuf> {
    if let Ok(path) = std::env::var("SD_SERVER_PATH") {
        let path = PathBuf::from(path.trim());
        if path.is_file() {
            info!("Using sd-server from SD_SERVER_PATH: {}", path.display());
            return Ok(std::fs::canonicalize(path)?);
        }
        warn!("SD_SERVER_PATH was specified ({}) but the file does not exist.", path.display());
    }

    let dir = work_dir.join("bin").join("sd").join(RELEASE);
    let binary = dir.join(PROGRAM);
    if !binary.is_file() {
        let (file, sha256) = release_file(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(|| {
            anyhow!("There is no ready-made version for this system. Images need Linux or Windows on x86-64, or Apple Silicon")
        })?;
        let url = format!("https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{file}");
        let archive = work_dir.join("bin").join("sd").join("sd_release.zip");
        Downloader::new().download_file(&url, &archive).await?;
        crate::downloader::set_step(Some("Unpacking stable-diffusion.cpp"));
        let (from, to) = (archive.clone(), dir.clone());
        let result = tokio::task::spawn_blocking(move || unpack(&from, sha256, &to)).await?;
        let _ = std::fs::remove_file(&archive);
        result.context("It could not be unpacked")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755))?;
        }
    }
    if run(&binary, "--version").is_none() {
        bail!("The downloaded program does not run on this system. On Linux, it needs a version from 2024 or newer");
    }
    // One device per line, with its name first
    let devices = run(&binary, "--list-devices").unwrap_or_default();
    if !devices.lines().any(|line| line.contains('\t') && !line.starts_with("CPU")) {
        warn!("No graphics card was found that supports Vulkan or Metal. Images will take many minutes.");
    }
    Ok(binary)
}

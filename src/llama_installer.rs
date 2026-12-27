use crate::downloader::Downloader;
use crate::hardware::HardwareBackend;
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use tracing::{info, warn};

pub struct LlamaInstaller;

impl LlamaInstaller {
    pub const DEFAULT_RELEASE_TAG: &'static str = "b13368";
    /// The first one that runs all suggested models (LFM3 is the newest)
    pub const MIN_SUPPORTED_BUILD: u32 = 11960;
    /// Remembers where the CUDA libraries for the installed build can be downloaded
    const CUDA_RUNTIME_FILE: &'static str = "cuda-runtime.url";
    /// Exists if the Vulkan build is installed, and says why
    const VULKAN_FILE: &'static str = "vulkan.txt";
    const NO_NVIDIA: &'static str = "no NVIDIA card";

    /// Ensures that llama.cpp server binary is available.
    /// Resolution strategy:
    /// 1. Check if `work_dir/bin/llama-server` (or `.exe`) already exists and is up to date.
    /// 2. Check if `LLAMA_SERVER_PATH` environment variable points to a valid binary.
    /// 3. Check system PATH for an existing `llama-server` that meets the minimum build version.
    /// 4. Attempt to download a pre-built binary release matching the current OS and hardware.
    /// 5. Build from source using CMake (with fallback to make).
    pub async fn ensure_installed(work_dir: &Path) -> Result<PathBuf> {
        let binary = Self::find_or_install(work_dir).await?;
        let is_chosen = ["LLAMA_SERVER_PATH", "YUME_LLAMA_DOWNLOAD_URL"].iter().any(|name| std::env::var(name).is_ok());
        if !is_chosen && binary.starts_with(work_dir) && !cfg!(target_os = "macos") {
            if let Err(e) = Self::ensure_card_is_used(work_dir, &binary).await {
                warn!("The graphics card could not be set up: {:#}", e);
            }
        }
        Ok(binary)
    }

    /// Prefers CUDA for NVIDIA cards, and uses Vulkan if that does not work or for other cards.
    async fn ensure_card_is_used(work_dir: &Path, binary: &Path) -> Result<()> {
        let bin_dir = work_dir.join("bin");
        let has_nvidia = HardwareBackend::detect() == HardwareBackend::Cuda;
        let vulkan = std::fs::read_to_string(bin_dir.join(Self::VULKAN_FILE)).ok();
        if has_nvidia && vulkan.as_deref() == Some(Self::NO_NVIDIA) {
            info!("There is an NVIDIA card now, so the faster CUDA build is installed.");
            Self::try_download_prebuilt(work_dir, binary, Self::release_urls(HardwareBackend::Cuda)).await?;
        } else if vulkan.is_some() || Self::device(binary).is_some() {
            return Ok(());
        }
        if has_nvidia {
            match Self::ensure_cuda_runtime(work_dir, binary).await {
                Ok(()) if Self::device(binary).is_some() => return Ok(()),
                Ok(()) => {}
                Err(e) => warn!("CUDA does not work, so Vulkan is used: {:#}", e),
            }
        }
        // Remembered, so that this is only tried once
        let urls = Self::release_urls(HardwareBackend::Vulkan);
        if !urls.is_empty() {
            Self::try_download_prebuilt(work_dir, binary, urls).await?;
            let reason = if has_nvidia { "CUDA failed" } else { Self::NO_NVIDIA };
            std::fs::write(bin_dir.join(Self::VULKAN_FILE), reason)?;
        }
        Ok(())
    }

    /// The graphics card that llama.cpp uses, or nothing if models run on the CPU.
    pub fn device(binary: &Path) -> Option<String> {
        let output = Command::new(binary).arg("--list-devices").output().ok()?;
        Self::parse_device(&String::from_utf8_lossy(&output.stdout))
            .or_else(|| Self::parse_device(&String::from_utf8_lossy(&output.stderr)))
    }

    /// From lines like "  Vulkan0: NVIDIA GeForce RTX 3090 (24822 MiB, 24130 MiB free)"
    pub fn parse_device(text: &str) -> Option<String> {
        text.lines().skip_while(|line| !line.starts_with("Available devices")).skip(1).find_map(|line| {
            let (id, card) = line.trim().split_once(": ")?;
            let backend = id.trim_end_matches(|c: char| c.is_ascii_digit());
            let name = card.rsplit_once(" (").map_or(card, |(name, _)| name);
            (!matches!(backend, "CPU" | "BLAS" | "RPC")).then(|| format!("{name} ({backend})"))
        })
    }

    /// The CUDA builds of llama.cpp need libraries that only come with the CUDA toolkit. Without
    /// them it silently uses the CPU, so they are downloaded if the card is not found.
    async fn ensure_cuda_runtime(work_dir: &Path, binary: &Path) -> Result<()> {
        let bin_dir = work_dir.join("bin");
        // Only exists if a CUDA build was downloaded
        let Ok(url) = std::fs::read_to_string(bin_dir.join(Self::CUDA_RUNTIME_FILE)) else {
            return Ok(());
        };
        if Self::device(binary).is_some() {
            return Ok(());
        }

        info!("Downloading the CUDA libraries for your NVIDIA card (about 400 MB)...");
        let unpacked = bin_dir.join("cuda-runtime");
        let _ = std::fs::remove_dir_all(&unpacked);
        std::fs::create_dir_all(&unpacked)?;
        let archive = bin_dir.join(if url.ends_with(".zip") { "cuda-runtime.zip" } else { "cuda-runtime.tar.gz" });
        let result = async {
            Downloader::new().download_file(&url, &archive).await?;
            Self::extract_archive(&archive, &unpacked)?;
            Self::move_files(&unpacked, &bin_dir)
        }
        .await;
        let _ = std::fs::remove_file(&archive);
        let _ = std::fs::remove_dir_all(&unpacked);
        result?;

        if Self::device(binary).is_none() {
            return Err(anyhow!("llama.cpp does not find the card. Updating the NVIDIA driver may help"));
        }
        info!("The NVIDIA card is ready.");
        Ok(())
    }

    /// They need much space and are only used by the CUDA build.
    fn remove_cuda_files(bin_dir: &Path) {
        for entry in std::fs::read_dir(bin_dir).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if ["ggml-cuda", "cublas", "cudart"].iter().any(|part| name.contains(part)) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    /// Moves all files in `from` and its subfolders directly into `to`.
    fn move_files(from: &Path, to: &Path) -> Result<()> {
        for entry in std::fs::read_dir(from)? {
            let path = entry?.path();
            if path.is_dir() {
                Self::move_files(&path, to)?;
            } else if let Some(name) = path.file_name() {
                std::fs::rename(&path, to.join(name))?;
            }
        }
        Ok(())
    }

    /// The address of the CUDA libraries that belong to a CUDA build of llama.cpp.
    pub fn cuda_runtime_url(build_url: &str) -> Option<String> {
        let (folder, file) = build_url.rsplit_once('/')?;
        if !file.contains("-cuda-") {
            return None;
        }
        // The names for Windows do not contain the version of llama.cpp
        Some(match file.find("-bin-win-") {
            Some(i) => format!("{folder}/cudart-llama{}", &file[i..]),
            None => format!("{folder}/cudart-{file}"),
        })
    }

    /// The newest CUDA version that the driver supports, from the output of nvidia-smi.
    pub fn driver_cuda_major(nvidia_smi: &str) -> Option<u32> {
        let after = nvidia_smi.split("CUDA").nth(1)?.split("Version:").nth(1)?;
        after.trim_start().split('.').next()?.parse().ok()
    }

    /// Unknown versions count as current ones.
    #[cfg(all(target_arch = "x86_64", not(target_os = "macos")))]
    fn driver_supports_cuda_13() -> bool {
        Command::new("nvidia-smi")
            .output()
            .ok()
            .and_then(|out| Self::driver_cuda_major(&String::from_utf8_lossy(&out.stdout)))
            .is_none_or(|major| major >= 13)
    }

    async fn find_or_install(work_dir: &Path) -> Result<PathBuf> {
        let bin_dir = work_dir.join("bin");
        std::fs::create_dir_all(&bin_dir)
            .with_context(|| format!("Failed to create directory: {}", bin_dir.display()))?;

        #[cfg(windows)]
        let binary_name = "llama-server.exe";
        #[cfg(not(windows))]
        let binary_name = "llama-server";

        let target_binary = bin_dir.join(binary_name);

        // 1. Check if binary already exists in work_dir/bin and is not outdated
        if target_binary.is_file() {
            if let Some(build) = Self::get_binary_build_number(&target_binary) {
                if build >= Self::MIN_SUPPORTED_BUILD {
                    info!(
                        "Found existing llama-server at: {} (build {})",
                        target_binary.display(),
                        build
                    );
                    Self::ensure_executable(&target_binary)?;
                    return Ok(target_binary);
                } else {
                    info!(
                        "Existing llama-server at {} is outdated (build {} < required minimum {}). Upgrading...",
                        target_binary.display(),
                        build,
                        Self::MIN_SUPPORTED_BUILD
                    );
                }
            } else {
                info!(
                    "Existing llama-server at {} version unknown. Upgrading to release {}...",
                    target_binary.display(),
                    Self::DEFAULT_RELEASE_TAG
                );
            }
        }

        // 2. Check LLAMA_SERVER_PATH env var
        if let Ok(custom_path_str) = std::env::var("LLAMA_SERVER_PATH") {
            let custom_path = PathBuf::from(custom_path_str.trim());
            if custom_path.is_file() {
                info!(
                    "Using custom llama-server from LLAMA_SERVER_PATH: {}",
                    custom_path.display()
                );
                if let Err(e) = std::fs::copy(&custom_path, &target_binary) {
                    warn!(
                        "Failed to copy custom llama-server to {}: {}. Using custom path directly.",
                        target_binary.display(),
                        e
                    );
                    return Ok(custom_path);
                } else {
                    Self::ensure_executable(&target_binary)?;
                    return Ok(target_binary);
                }
            } else {
                warn!(
                    "LLAMA_SERVER_PATH was specified ({}) but file does not exist.",
                    custom_path.display()
                );
            }
        }

        // 3. Check system PATH
        if let Some(system_path) = Self::find_in_path(binary_name) {
            if let Some(build) = Self::get_binary_build_number(&system_path) {
                if build >= Self::MIN_SUPPORTED_BUILD {
                    info!(
                        "Found system llama-server at: {} (build {})",
                        system_path.display(),
                        build
                    );
                    if let Err(e) = std::fs::copy(&system_path, &target_binary) {
                        warn!(
                            "Failed to copy system llama-server to {}: {}. Using system binary directly.",
                            target_binary.display(),
                            e
                        );
                        return Ok(system_path);
                    } else {
                        Self::ensure_executable(&target_binary)?;
                        return Ok(target_binary);
                    }
                } else {
                    warn!(
                        "System llama-server at {} is outdated (build {} < required minimum {}).",
                        system_path.display(),
                        build,
                        Self::MIN_SUPPORTED_BUILD
                    );
                }
            }
        }

        // 4. Try downloading pre-built binary
        match Self::try_download_prebuilt(work_dir, &target_binary, Self::release_urls(HardwareBackend::detect())).await {
            Ok(binary_path) => {
                info!(
                    "Successfully installed pre-built llama-server at: {}",
                    binary_path.display()
                );
                return Ok(binary_path);
            }
            Err(e) => {
                warn!(
                    "Pre-built binary download was not possible or failed ({}). Falling back to source build.",
                    e
                );
            }
        }

        // 5. Build from source using CMake (or fallback to make)
        Self::build_from_source(work_dir, &target_binary).await.context(
            "llama.cpp could not be downloaded for this system or does not run on it, and building it failed. \
             Building needs git, CMake and a C++ compiler",
        )
    }

    pub fn get_binary_build_number(binary_path: &Path) -> Option<u32> {
        let output = Command::new(binary_path).arg("--version").output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = format!(
            "{} {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        if let Some(idx) = text.find("build ") {
            let after = &text[idx + 6..];
            let num_str: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(num) = num_str.parse::<u32>() {
                return Some(num);
            }
        }

        if let Some(idx) = text.find("version: ") {
            let after = &text[idx + 9..];
            let num_str: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(num) = num_str.parse::<u32>() {
                return Some(num);
            }
        }

        for word in text.split_whitespace() {
            let clean = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if let Some(rest) = clean.strip_prefix('b') {
                if let Ok(n) = rest.parse::<u32>() {
                    return Some(n);
                }
            }
        }

        None
    }

    /// The builds to try, best first.
    fn release_urls(hw: HardwareBackend) -> Vec<String> {
        if let Ok(custom_url) = std::env::var("YUME_LLAMA_DOWNLOAD_URL") {
            if !custom_url.trim().is_empty() {
                return vec![custom_url.trim().to_string()];
            }
        }

        let tag = std::env::var("YUME_LLAMA_RELEASE_TAG")
            .unwrap_or_else(|_| Self::DEFAULT_RELEASE_TAG.to_string());

        let mut urls = Vec::new();

        #[cfg(target_os = "linux")]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if hw == HardwareBackend::Cuda {
                    // CUDA 13 needs a recent driver; the CPU build is the fallback
                    if Self::driver_supports_cuda_13() {
                        urls.push(format!(
                            "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-cuda-13.5-x64.tar.gz",
                            tag, tag
                        ));
                    }
                    urls.push(format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                        tag, tag
                    ));
                }
                if matches!(hw, HardwareBackend::Cuda | HardwareBackend::Vulkan) {
                    urls.push(format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-vulkan-x64.tar.gz",
                        tag, tag
                    ));
                }
                urls.push(format!(
                    "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-x64.tar.gz",
                    tag, tag
                ));
            }
            #[cfg(target_arch = "aarch64")]
            {
                if matches!(hw, HardwareBackend::Cuda | HardwareBackend::Vulkan) {
                    urls.push(format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-vulkan-arm64.tar.gz",
                        tag, tag
                    ));
                }
                urls.push(format!(
                    "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-ubuntu-arm64.tar.gz",
                    tag, tag
                ));
            }
        }

        #[cfg(target_os = "macos")]
        {
            #[cfg(target_arch = "aarch64")]
            {
                urls.push(format!(
                    "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-macos-arm64.tar.gz",
                    tag, tag
                ));
            }
            #[cfg(target_arch = "x86_64")]
            {
                urls.push(format!(
                    "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-macos-x64.tar.gz",
                    tag, tag
                ));
            }
        }

        #[cfg(target_os = "windows")]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if hw == HardwareBackend::Cuda {
                    if Self::driver_supports_cuda_13() {
                        urls.push(format!(
                            "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-win-cuda-13.5-x64.zip",
                            tag, tag
                        ));
                    }
                    urls.push(format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-win-cuda-12.4-x64.zip",
                        tag, tag
                    ));
                }
                if matches!(hw, HardwareBackend::Cuda | HardwareBackend::Vulkan) {
                    urls.push(format!(
                        "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-win-vulkan-x64.zip",
                        tag, tag
                    ));
                }
                urls.push(format!(
                    "https://github.com/ggml-org/llama.cpp/releases/download/{}/llama-{}-bin-win-cpu-x64.zip",
                    tag, tag
                ));
            }
        }

        urls
    }

    async fn try_download_prebuilt(work_dir: &Path, target_binary: &Path, urls: Vec<String>) -> Result<PathBuf> {
        if urls.is_empty() {
            return Err(anyhow!("No pre-built binary URLs available for this OS / architecture"));
        }

        let bin_dir = work_dir.join("bin");
        std::fs::create_dir_all(&bin_dir)?;
        let downloader = Downloader::new();

        let mut download_ok = false;
        let mut last_err = None;
        let mut chosen_archive = bin_dir.join("llama_release.tar.gz");
        let mut cuda_runtime = None;
        let mut chosen_url = String::new();

        for url in urls {
            let is_tar = url.ends_with(".tar.gz") || url.ends_with(".tgz");
            chosen_archive = if is_tar {
                bin_dir.join("llama_release.tar.gz")
            } else {
                bin_dir.join("llama_release.zip")
            };

            info!("Attempting to download pre-built llama.cpp archive from: {}", url);
            match downloader.download_file(&url, &chosen_archive).await {
                Ok(_) => {
                    info!("Successfully downloaded archive from {}", url);
                    download_ok = true;
                    cuda_runtime = Self::cuda_runtime_url(&url);
                    chosen_url = url;
                    break;
                }
                Err(e) => {
                    warn!("Failed to download from {}: {}. Trying next candidate...", url, e);
                    last_err = Some(e);
                    let _ = std::fs::remove_file(&chosen_archive);
                }
            }
        }

        if !download_ok {
            return Err(last_err.unwrap_or_else(|| anyhow!("Failed to download any pre-built binary candidate")));
        }

        crate::downloader::set_step(Some("Unpacking llama.cpp"));
        let is_vulkan = chosen_url.contains("-vulkan-");
        if cuda_runtime.is_none() {
            Self::remove_cuda_files(&bin_dir);
        }
        info!(
            "Extracting {} into {}...",
            chosen_archive.display(),
            bin_dir.display()
        );
        let extract_ok = Self::extract_archive(&chosen_archive, &bin_dir)?;
        let _ = std::fs::remove_file(&chosen_archive);

        if !extract_ok {
            return Err(anyhow!("Failed to extract downloaded archive"));
        }

        let runtime_file = bin_dir.join(Self::CUDA_RUNTIME_FILE);
        match cuda_runtime {
            Some(url) => std::fs::write(&runtime_file, url)?,
            None => {
                let _ = std::fs::remove_file(&runtime_file);
            }
        }
        let vulkan_file = bin_dir.join(Self::VULKAN_FILE);
        if is_vulkan {
            std::fs::write(&vulkan_file, Self::NO_NVIDIA)?;
        } else {
            let _ = std::fs::remove_file(&vulkan_file);
        }

        #[cfg(windows)]
        let exe_name = "llama-server.exe";
        #[cfg(not(windows))]
        let exe_name = "llama-server";

        // If files were unpacked into a subdirectory (e.g. llama-b13368/), move all files
        // (including all .so / .dll / .dylib libraries) up into bin_dir, replacing existing binaries
        if let Ok(entries) = std::fs::read_dir(&bin_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let sub_exe = path.join(exe_name);
                    if sub_exe.is_file() {
                        info!(
                            "Moving extracted libraries and binaries from {} to {}...",
                            path.display(),
                            bin_dir.display()
                        );
                        if let Ok(sub_entries) = std::fs::read_dir(&path) {
                            for sub_entry in sub_entries.flatten() {
                                let src = sub_entry.path();
                                if let Some(fname) = src.file_name() {
                                    let dest = bin_dir.join(fname);
                                    // Another model may still use the old file
                                    let _ = std::fs::remove_file(&dest);
                                    let _ = std::fs::copy(&src, &dest);
                                }
                            }
                        }
                        let _ = std::fs::remove_dir_all(&path);
                        break;
                    }
                }
            }
        }

        if target_binary.is_file() {
            Self::ensure_executable(target_binary)?;
            if let Some(build) = Self::get_binary_build_number(target_binary) {
                if build >= Self::MIN_SUPPORTED_BUILD {
                    info!("Verified installed llama-server (build: {})", build);
                    return Ok(target_binary.to_path_buf());
                } else {
                    return Err(anyhow!(
                        "Installed binary build ({}) is below minimum supported ({})",
                        build,
                        Self::MIN_SUPPORTED_BUILD
                    ));
                }
            }
            // For example because the C library of this system is too old. Its libraries must
            // not get mixed with the ones from a source build.
            std::fs::remove_dir_all(&bin_dir)?;
            std::fs::create_dir_all(&bin_dir)?;
            return Err(anyhow!("The downloaded llama.cpp does not run on this system"));
        }

        Err(anyhow!(
            "Archive extracted, but '{}' was not found inside",
            exe_name
        ))
    }

    fn extract_archive(archive_path: &Path, target_dir: &Path) -> Result<bool> {
        let is_tar = archive_path.to_string_lossy().ends_with(".tar.gz")
            || archive_path.to_string_lossy().ends_with(".tgz");

        #[cfg(unix)]
        {
            if is_tar {
                if let Ok(status) = Command::new("tar")
                    .arg("-xf")
                    .arg(archive_path)
                    .arg("-C")
                    .arg(target_dir)
                    .status()
                {
                    if status.success() {
                        return Ok(true);
                    }
                }
            } else {
                if let Ok(status) = Command::new("unzip")
                    .arg("-o")
                    .arg("-q")
                    .arg(archive_path)
                    .arg("-d")
                    .arg(target_dir)
                    .status()
                {
                    if status.success() {
                        return Ok(true);
                    }
                }
                if let Ok(status) = Command::new("tar")
                    .arg("-xf")
                    .arg(archive_path)
                    .arg("-C")
                    .arg(target_dir)
                    .status()
                {
                    if status.success() {
                        return Ok(true);
                    }
                }
            }
        }

        #[cfg(windows)]
        {
            if let Ok(status) = Command::new("tar")
                .arg("-xf")
                .arg(archive_path)
                .arg("-C")
                .arg(target_dir)
                .status()
            {
                if status.success() {
                    return Ok(true);
                }
            }

            let ps_script = format!(
                "Expand-Archive -Force -Path '{}' -DestinationPath '{}'",
                archive_path.display(),
                target_dir.display()
            );
            if let Ok(status) = Command::new("powershell")
                .args(&["-NoProfile", "-Command", &ps_script])
                .status()
            {
                if status.success() {
                    return Ok(true);
                }
            }
        }

        Err(anyhow!(
            "No extraction tool available (unzip / tar / powershell) to extract archive"
        ))
    }

    async fn build_from_source(work_dir: &Path, target_binary: &Path) -> Result<PathBuf> {
        let source_dir = work_dir.join("llama.cpp");

        // 1. Clone repo if needed
        if !source_dir.exists() {
            info!("Cloning llama.cpp repository into {}...", source_dir.display());
            let git_status = Command::new("git")
                .args(&[
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/ggml-org/llama.cpp.git",
                    source_dir.to_str().unwrap_or("llama.cpp"),
                ])
                .status()
                .with_context(|| "Failed to execute 'git clone' for llama.cpp")?;

            if !git_status.success() {
                return Err(anyhow!("'git clone' exited with status: {}", git_status));
            }
            info!("Cloned llama.cpp successfully.");
        } else {
            info!(
                "Found existing llama.cpp repository at {}",
                source_dir.display()
            );
        }

        let hw = match HardwareBackend::detect() {
            // Needs tools that few people have installed
            HardwareBackend::Vulkan if Self::find_in_path("glslc").is_none() => HardwareBackend::Cpu,
            hw => hw,
        };

        // 2. Try CMake build first (modern standard for llama.cpp)
        let cmake_built = Self::try_cmake_build(&source_dir, &hw);

        // 3. Fallback to Make if CMake failed or not installed
        if !cmake_built {
            warn!("CMake build was not successful. Attempting legacy 'make -j llama-server'...");
            Self::try_make_build(&source_dir)?;
        }

        // 4. Locate produced llama-server executable
        #[cfg(windows)]
        let exe_name = "llama-server.exe";
        #[cfg(not(windows))]
        let exe_name = "llama-server";

        let possible_locations = vec![
            source_dir.join("build").join("bin").join(exe_name),
            source_dir
                .join("build")
                .join("bin")
                .join("Release")
                .join(exe_name),
            source_dir.join("build").join(exe_name),
            source_dir.join("build").join("Release").join(exe_name),
            source_dir.join("bin").join(exe_name),
            source_dir.join(exe_name),
        ];

        let mut found_binary: Option<PathBuf> = None;
        for path in possible_locations {
            if path.is_file() {
                found_binary = Some(path);
                break;
            }
        }

        let binary_path = found_binary
            .or_else(|| Self::find_file_recursive(&source_dir.join("build"), exe_name, 4))
            .ok_or_else(|| {
                anyhow!(
                    "Could not find built '{}' binary in {}",
                    exe_name,
                    source_dir.display()
                )
            })?;

        // 5. Copy binary and any sibling shared libraries (.so, .dylib, .dll) to work_dir/bin
        info!(
            "Copying {} to {}",
            binary_path.display(),
            target_binary.display()
        );
        std::fs::copy(&binary_path, target_binary).with_context(|| {
            format!(
                "Failed to copy binary to {}",
                target_binary.display()
            )
        })?;

        if let Some(parent) = binary_path.parent() {
            if let Ok(entries) = std::fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() {
                        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        if name.contains(".so")
                            || name.ends_with(".dylib")
                            || name.ends_with(".dll")
                        {
                            if let Some(target_parent) = target_binary.parent() {
                                let dest = target_parent.join(name);
                                let _ = std::fs::copy(&path, &dest);
                            }
                        }
                    }
                }
            }
        }

        Self::ensure_executable(target_binary)?;
        info!("llama-server is ready at: {}", target_binary.display());
        Ok(target_binary.to_path_buf())
    }

    fn try_cmake_build(source_dir: &Path, hw: &HardwareBackend) -> bool {
        info!(
            "Attempting build with CMake in {} (Hardware: {:?})...",
            source_dir.display(),
            hw
        );
        let mut config_cmd = Command::new("cmake");
        config_cmd
            .arg("-B")
            .arg("build")
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .current_dir(source_dir);

        match hw {
            HardwareBackend::Cuda => {
                config_cmd.arg("-DGGML_CUDA=ON");
            }
            HardwareBackend::Metal => {
                config_cmd.arg("-DGGML_METAL=ON");
            }
            HardwareBackend::Vulkan => {
                config_cmd.arg("-DGGML_VULKAN=ON");
            }
            HardwareBackend::Cpu => {}
        }

        match config_cmd.status() {
            Ok(status) if status.success() => {
                info!("CMake configuration completed. Compiling target 'llama-server'...");
            }
            _ => {
                warn!("CMake configuration failed.");
                return false;
            }
        }

        let build_status = Command::new("cmake")
            .args(&[
                "--build",
                "build",
                "--config",
                "Release",
                "--target",
                "llama-server",
                "-j",
            ])
            .current_dir(source_dir)
            .status();

        match build_status {
            Ok(status) if status.success() => {
                info!("CMake build completed successfully.");
                true
            }
            _ => {
                warn!("CMake build command failed.");
                false
            }
        }
    }

    fn try_make_build(source_dir: &Path) -> Result<()> {
        info!(
            "Compiling llama.cpp via 'make -j llama-server' in {}...",
            source_dir.display()
        );
        let make_status = Command::new("make")
            .arg("-j")
            .arg("llama-server")
            .current_dir(source_dir)
            .status();

        match make_status {
            Ok(status) if status.success() => {
                info!("'make -j llama-server' completed successfully.");
                Ok(())
            }
            _ => {
                warn!("'make -j llama-server' was not successful. Trying general 'make -j'...");
                let general_make = Command::new("make")
                    .arg("-j")
                    .current_dir(source_dir)
                    .status()
                    .with_context(|| "Failed to run 'make' in llama.cpp")?;

                if general_make.success() {
                    Ok(())
                } else {
                    Err(anyhow!("Failed to compile llama.cpp with make"))
                }
            }
        }
    }

    fn ensure_executable(path: &Path) -> Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(metadata) = std::fs::metadata(path) {
                let mut perms = metadata.permissions();
                perms.set_mode(0o755);
                let _ = std::fs::set_permissions(path, perms);
            }
        }
        Ok(())
    }

    fn find_in_path(binary_name: &str) -> Option<PathBuf> {
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let candidate = dir.join(binary_name);
                if candidate.is_file() {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        if let Ok(meta) = candidate.metadata() {
                            if meta.permissions().mode() & 0o111 != 0 {
                                return Some(candidate);
                            }
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    fn find_file_recursive(dir: &Path, target_name: &str, depth_limit: usize) -> Option<PathBuf> {
        if depth_limit == 0 || !dir.is_dir() {
            return None;
        }

        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if name == target_name {
                            return Some(path);
                        }
                    }
                } else if path.is_dir() {
                    if let Some(found) =
                        Self::find_file_recursive(&path, target_name, depth_limit - 1)
                    {
                        return Some(found);
                    }
                }
            }
        }
        None
    }
}

use serde::{Deserialize, Serialize};
use std::path::Path;
use tracing::info;

#[derive(Debug, Clone, PartialEq)]
pub enum HardwareBackend {
    Cuda,
    Vulkan,
    Metal,
    Cpu,
}

impl HardwareBackend {
    pub fn detect() -> Self {
        #[cfg(target_os = "macos")]
        {
            info!("Detected macOS system - using Metal backend.");
            return HardwareBackend::Metal;
        }

        #[cfg(not(target_os = "macos"))]
        {
            // The tool can be there without a working driver
            if nvidia_cards().is_some() {
                info!("Detected NVIDIA GPU (nvidia-smi) - using CUDA backend.");
                return HardwareBackend::Cuda;
            }
            // Works with AMD and Intel. Without any card, it uses the CPU.
            info!("No NVIDIA card found - using Vulkan backend.");
            HardwareBackend::Vulkan
        }
    }
}

/// What matters for choosing a model.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct System {
    /// Only graphics cards that yumed can use
    pub gpu: Option<String>,
    pub gpu_memory_gb: Option<f64>,
    pub ram_gb: f64,
    pub free_disk_gb: Option<f64>,
}

const GB: f64 = 1024.0 * 1024.0 * 1024.0;

/// The names and total memory of all cards, from
/// nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
pub fn parse_nvidia_smi(text: &str) -> Option<(String, f64)> {
    let cards: Vec<(&str, f64)> = text
        .lines()
        .filter_map(|line| line.rsplit_once(','))
        .filter_map(|(name, mib)| Some((name.trim(), mib.trim().parse::<f64>().ok()?)))
        .collect();
    let (first, _) = cards.first()?;
    let name = if cards.len() == 1 { first.to_string() } else { format!("{} x {first}", cards.len()) };
    // llama.cpp spreads a model over all cards
    Some((name, cards.iter().map(|(_, mib)| mib / 1024.0).sum()))
}

/// Nothing without a working driver
fn nvidia_cards() -> Option<(String, f64)> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout))
}

impl System {
    pub fn detect(work_dir: &Path) -> Self {
        let ram_gb = sysinfo::System::new().map_or(0.0, |mut system| {
            system.refresh_memory();
            system.total_memory() as f64 / GB
        });

        let gpu = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            // The memory is shared, and macOS lets the graphics part use about two thirds of it
            Some(("Apple Silicon".to_string(), ram_gb * 0.67))
        } else {
            nvidia_cards()
        };
        let (gpu, gpu_memory_gb) = gpu.unzip();
        Self { gpu, gpu_memory_gb, ram_gb, free_disk_gb: free_disk_bytes(work_dir).map(|b| b as f64 / GB) }
    }
}

/// Memory that no program uses right now, of the graphics cards or of the computer.
pub fn free_memory_gb(of_cards: bool) -> Option<f64> {
    if of_cards && !cfg!(target_os = "macos") {
        let arguments = ["--query-gpu=name,memory.free", "--format=csv,noheader,nounits"];
        let output = std::process::Command::new("nvidia-smi").args(arguments).output().ok()?;
        return parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout)).map(|(_, gb)| gb);
    }
    let mut system = sysinfo::System::new().ok()?;
    system.refresh_memory();
    // Not known on every system
    Some(system.available_memory() as f64 / GB).filter(|gb| *gb > 0.0)
}

/// Free space on the disk that contains `path`.
pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    let path = std::fs::canonicalize(path).ok()?;
    // On Windows, canonical paths start with \\?\
    let text = path.to_string_lossy();
    let path = Path::new(text.strip_prefix(r"\\?\").unwrap_or(&text));
    sysinfo::Disks::new_with_refreshed_list()
        .ok()?
        .iter()
        .filter(|disk| path.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().components().count())
        .map(|disk| disk.available_space())
}

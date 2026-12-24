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
            // Check for NVIDIA CUDA via nvidia-smi command or environment
            if std::process::Command::new("nvidia-smi").output().is_ok() {
                info!("Detected NVIDIA GPU (nvidia-smi) - using CUDA backend.");
                return HardwareBackend::Cuda;
            }

            // Fallback to CPU
            info!("No discrete GPU acceleration found - using CPU backend.");
            HardwareBackend::Cpu
        }
    }
}

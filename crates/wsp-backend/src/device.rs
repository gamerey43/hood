use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Cpu,
    UnifiedGpu,
    DiscreteGpu,
}

impl DeviceKind {
    pub fn label(self) -> &'static str {
        match self {
            DeviceKind::Cpu => "CPU",
            DeviceKind::UnifiedGpu => "Unified GPU",
            DeviceKind::DiscreteGpu => "Discrete GPU",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceCaps {
    pub kind: DeviceKind,
    pub name: String,
    pub cores: usize,
    pub threads: usize,
    pub tile: usize,
    pub l2_bytes: usize,
    pub unified_memory: bool,
    pub simd: bool,
    pub gpu: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    RowMajor,
    /// Same row-major bytes, walked in cache-sized column blocks.
    RowMajorTiled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    CpuThreaded,
    CpuSingleThread,
    GpuOffload,
}

/// Chooses memory layout, tiling and dispatch strategy for the host it finds.
/// Nothing here assumes multi-device sharding: this is a single-device picker.
#[derive(Debug, Clone)]
pub struct DeviceProfile {
    pub caps: DeviceCaps,
    pub layout: Layout,
    pub tile: usize,
    pub threads: usize,
    pub strategy: Strategy,
}

impl DeviceProfile {
    pub fn detect(prefer_gpu: bool) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1);
        let unified_memory =
            cfg!(target_os = "macos") && cfg!(target_arch = "aarch64");
        let gpu_compiled = cfg!(feature = "gpu");
        let gpu = prefer_gpu && gpu_compiled;

        let kind = if gpu {
            if unified_memory {
                DeviceKind::UnifiedGpu
            } else {
                DeviceKind::DiscreteGpu
            }
        } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            // Apple silicon still has a usable GPU even when the GPU backend is
            // not compiled in; report it honestly rather than pretending.
            DeviceKind::Cpu
        } else {
            DeviceKind::Cpu
        };

        // 128 f32 values ≈ one 512-byte block, kept small enough for L1.
        let tile = if cfg!(target_arch = "aarch64") { 128 } else { 64 };
        let l2_bytes = if unified_memory { 4 * 1024 * 1024 } else { 1024 * 1024 };
        let simd = cfg!(target_arch = "aarch64") || cfg!(target_arch = "x86_64");

        let caps = DeviceCaps {
            kind,
            name: describe(kind, gpu_compiled),
            cores: threads,
            threads,
            tile,
            l2_bytes,
            unified_memory,
            simd,
            gpu,
        };

        DeviceProfile {
            caps,
            layout: if threads > 1 {
                Layout::RowMajorTiled
            } else {
                Layout::RowMajor
            },
            tile,
            threads,
            strategy: if gpu {
                Strategy::GpuOffload
            } else if threads > 1 {
                Strategy::CpuThreaded
            } else {
                Strategy::CpuSingleThread
            },
        }
    }

    /// A forced single-thread profile, used by parity tests.
    pub fn single_thread() -> Self {
        let mut profile = Self::detect(false);
        profile.threads = 1;
        profile.layout = Layout::RowMajor;
        profile.strategy = Strategy::CpuSingleThread;
        profile.caps.threads = 1;
        profile
    }

    pub fn summary(&self) -> String {
        format!(
            "{} · {} threads · tile {} · {}",
            self.caps.name,
            self.threads,
            self.tile,
            format!("{:?}", self.layout).to_lowercase()
        )
    }
}

fn describe(kind: DeviceKind, gpu_compiled: bool) -> String {
    match kind {
        DeviceKind::Cpu => {
            let arch = std::env::consts::ARCH;
            if gpu_compiled {
                format!("CPU · {arch} vector units")
            } else {
                format!("CPU · {arch} vector units")
            }
        }
        DeviceKind::UnifiedGpu => "Metal · unified memory".to_string(),
        DeviceKind::DiscreteGpu => "GPU · discrete memory".to_string(),
    }
}

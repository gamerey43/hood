use serde::Serialize;

use wsp_core::{ModelGraph, Op};

use crate::device::{DeviceProfile, Layout, Strategy};

#[derive(Debug, Clone, Serialize)]
pub struct PlannedNode {
    pub id: String,
    pub label: String,
    pub op: String,
    pub kernel: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExecutionPlan {
    pub backend: String,
    pub layout: Layout,
    pub tile: usize,
    pub threads: usize,
    pub unified_memory: bool,
    pub nodes: Vec<PlannedNode>,
    pub notes: Vec<String>,
}

impl ExecutionPlan {
    /// Lowers the graph onto a device profile. Tile/layout choices are recorded
    /// per node so the workbench can show exactly what runs where.
    pub fn lower(profile: &DeviceProfile, graph: &ModelGraph, gpu: bool) -> Self {
        let mut nodes = Vec::with_capacity(graph.nodes.len());
        let mut notes = Vec::new();

        for node in &graph.nodes {
            let (op, kernel, detail) = match &node.op {
                Op::Embed { vocab, dim, .. } => (
                    "embed",
                    "cpu-gather",
                    format!("{vocab}×{dim} lookup, no copy into a cache"),
                ),
                Op::RmsNorm { dim, eps } => (
                    "rms_norm",
                    "cpu-elementwise",
                    format!("width {dim}, eps {eps}"),
                ),
                Op::Linear {
                    in_dim,
                    out_dim,
                    module,
                    ..
                } => (
                    "linear",
                    if gpu { "gpu-matvec" } else { "cpu-tiled-matvec" },
                    format!("{out_dim}×{in_dim} GEMV from {module}, tile {}", profile.tile),
                ),
                Op::Recurrent { dim, module } => (
                    "recurrent",
                    if gpu { "gpu-matvec" } else { "cpu-tiled-matvec" },
                    format!("{dim}-wide state cell in {module}, state kept per session"),
                ),
                Op::Sparse {
                    in_dim,
                    out_dim,
                    experts,
                    top_k,
                    module,
                } => (
                    "sparse",
                    if gpu { "gpu-matvec" } else { "cpu-tiled-matvec" },
                    format!("{top_k}/{experts} experts of {out_dim}×{in_dim} in {module}"),
                ),
                Op::MemoryRead { table, value_dim } => (
                    "memory_read",
                    "cpu-assoc-lookup",
                    format!("{value_dim}-wide entries from table {table}"),
                ),
                Op::Guard { hook, limit } => (
                    "guard",
                    "cpu-guard",
                    format!("hook {hook}, limit ±{limit}"),
                ),
            };
            nodes.push(PlannedNode {
                id: node.id.clone(),
                label: node.title().to_string(),
                op: op.to_string(),
                kernel: kernel.to_string(),
                detail,
            });
        }

        if profile.threads > 1 {
            notes.push(format!(
                "row-parallel GEMV across {} threads",
                profile.threads
            ));
        } else {
            notes.push("single-thread kernel path".to_string());
        }
        notes.push(format!(
            "{} layout, column tile {}",
            match profile.layout {
                Layout::RowMajor => "row-major",
                Layout::RowMajorTiled => "row-major tiled",
            },
            profile.tile
        ));
        if profile.caps.unified_memory {
            notes.push("unified memory: no staged host→device copies".to_string());
        }
        if gpu {
            notes.push("projections offloaded; lookup and guards stay on CPU".to_string());
        }

        let backend = match profile.strategy {
            Strategy::GpuOffload => "wgpu",
            Strategy::CpuThreaded => "cpu",
            Strategy::CpuSingleThread => "cpu",
        };

        ExecutionPlan {
            backend: backend.to_string(),
            layout: profile.layout,
            tile: profile.tile,
            threads: profile.threads,
            unified_memory: profile.caps.unified_memory,
            nodes,
            notes,
        }
    }
}

use serde::{Deserialize, Serialize};
use wsp_backend::ExecutionPlan;
use wsp_core::{EvalReport, SafetyReport};

use crate::telemetry::Telemetry;

#[derive(Debug, Clone, Serialize)]
pub struct WorkbenchState {
    pub model: ModelInfo,
    pub backend: BackendInfo,
    pub plan: ExecutionPlan,
    pub version: u64,
    pub memory_bytes: usize,
    pub tensor_count: usize,
    pub table_count: usize,
    pub active_hooks: usize,
    pub tensors: Vec<TensorInfo>,
    pub tables: Vec<TableInfo>,
    pub hooks: Vec<HookInfo>,
    pub lineage: Vec<LineageEntry>,
    pub probes: Vec<ProbeInfo>,
    pub telemetry: Telemetry,
    pub last_safety: Option<SafetyReport>,
    pub last_eval: Option<EvalReport>,
    pub last_run: Option<RunInfo>,
    pub backend_note: String,
    pub checkpoint_dir: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub seed: u64,
    pub dim: usize,
    pub vocab: usize,
    pub tolerance: f32,
    pub tokens: Vec<TokenInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenInfo {
    pub id: usize,
    pub label: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendInfo {
    pub name: String,
    pub kind: String,
    pub device: String,
    pub cores: usize,
    pub threads: usize,
    pub tile: usize,
    pub unified_memory: bool,
    pub simd: bool,
    pub gpu: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub module: String,
    pub tensor: String,
    pub dims: Vec<usize>,
    pub shape: String,
    pub dtype: String,
    pub version: u64,
    pub numel: usize,
    pub bytes: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub l2: f32,
    pub zeros: usize,
    pub nan: usize,
    pub inf: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TableInfo {
    pub name: String,
    pub key_dim: usize,
    pub value_dim: usize,
    pub version: u64,
    pub entries: Vec<EntryInfo>,
    pub total_entries: usize,
    pub max_norm: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct EntryInfo {
    pub key: String,
    pub norm: f32,
    pub preview: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HookInfo {
    pub id: String,
    pub kind: String,
    pub enabled: bool,
    pub limit: f32,
    pub description: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbeInfo {
    pub id: String,
    pub prompt: Vec<usize>,
    pub prompt_labels: Vec<String>,
    pub tolerance: f32,
    pub baseline_tokens: Vec<usize>,
    pub baseline_labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageEntry {
    pub version: u64,
    pub label: String,
    pub score: f64,
    pub passed: bool,
    pub at: u64,
    pub gate: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunInfo {
    pub prompt: Vec<usize>,
    pub prompt_labels: Vec<String>,
    pub tokens: Vec<usize>,
    pub token_labels: Vec<String>,
    pub logits: Vec<f32>,
    pub latency_ms: f64,
    pub step_ms: f64,
}

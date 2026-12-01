use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use wsp_backend::{
    ComputeBackend, CpuBackend, DeviceProfile, ExecutionPlan, PromptRun, StepRequest, TokenStep,
};
use wsp_core::store::Tensor;
use wsp_core::{
    EngineError, EvalGate, EvalMode, EvalReport, ExecutionSession, GuardPolicy, Hook, ModelGraph,
    ModelManifest, PatchOp, ProbeOutput, ProbeReport, SafetyReport, Shape, StoreDiff, TensorStats,
    WeightStore, WeightTxn, synthetic,
};

use crate::state::{
    BackendInfo, EntryInfo, HookInfo, LineageEntry, ModelInfo, ProbeInfo, RunInfo, TableInfo,
    TensorInfo, TokenInfo, WorkbenchState,
};
use crate::telemetry::Telemetry;

#[derive(Debug, Clone, Copy)]
pub struct BackendChoice {
    pub prefer_gpu: bool,
}

impl BackendChoice {
    pub fn cpu() -> Self {
        BackendChoice { prefer_gpu: false }
    }

    pub fn auto() -> Self {
        BackendChoice {
            prefer_gpu: cfg!(feature = "gpu"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct InferResponse {
    pub prompt: Vec<usize>,
    pub tokens: Vec<usize>,
    pub token_labels: Vec<String>,
    pub logits: Vec<f32>,
    pub latency_ms: f64,
    pub step_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EditOutcome {
    pub committed: bool,
    pub version: u64,
    pub label: String,
    pub gate: String,
    pub safety: SafetyReport,
    pub eval: Option<EvalReport>,
    pub probes: Vec<ProbeReport>,
    pub reason: Option<String>,
    pub latency_ms: f64,
    pub rolled_back: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RollbackOutcome {
    pub version: u64,
    pub restored: String,
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    store: WeightStore,
    baseline: Vec<ProbeOutput>,
    label: String,
}

/// Orchestrates loading, execution, staged weight surgery and lineage. Inference
/// never allocates a KV cache; each request gets a lightweight session whose
/// recurrent state is the only per-run memory.
pub struct Engine {
    manifest: ModelManifest,
    graph: ModelGraph,
    store: WeightStore,
    backend: Box<dyn ComputeBackend>,
    gate: EvalGate,
    history: Vec<HistoryEntry>,
    lineage: Vec<LineageEntry>,
    telemetry: Telemetry,
    last_safety: Option<SafetyReport>,
    last_eval: Option<EvalReport>,
    last_run: Option<RunInfo>,
    policy: GuardPolicy,
    checkpoint_dir: PathBuf,
    backend_note: String,
}

impl Engine {
    pub fn new(manifest: ModelManifest, choice: BackendChoice) -> Result<Self, EngineError> {
        manifest.validate()?;
        let graph = manifest.graph.clone();
        let store = synthetic::build(&manifest)?;
        let (backend, backend_note) = build_backend(&graph, choice.prefer_gpu)?;

        let mut engine = Engine {
            gate: EvalGate::new(manifest.probes.clone()),
            policy: manifest.guard,
            manifest,
            graph,
            store,
            backend,
            history: Vec::new(),
            lineage: Vec::new(),
            telemetry: Telemetry::default(),
            last_safety: None,
            last_eval: None,
            last_run: None,
            checkpoint_dir: PathBuf::from("checkpoints"),
            backend_note,
        };

        engine.telemetry.memory_bytes = engine.store.memory_bytes();
        engine.telemetry.active_hooks = engine.store.active_hooks();
        engine.telemetry.eval_status = "ready".to_string();
        engine.calibrate()?;
        engine.lineage.push(LineageEntry {
            version: engine.store.version(),
            label: format!("load {}", engine.manifest.name),
            score: 1.0,
            passed: true,
            at: now_unix(),
            gate: "calibration".to_string(),
        });
        Ok(engine)
    }

    pub fn kitchen(choice: BackendChoice) -> Result<Self, EngineError> {
        Engine::new(ModelManifest::kitchen()?, choice)
    }

    pub fn set_checkpoint_dir(&mut self, dir: impl Into<PathBuf>) {
        self.checkpoint_dir = dir.into();
    }

    pub fn manifest(&self) -> &ModelManifest {
        &self.manifest
    }

    pub fn store(&self) -> &WeightStore {
        &self.store
    }

    pub fn version(&self) -> u64 {
        self.store.version()
    }

    pub fn lineage(&self) -> &[LineageEntry] {
        &self.lineage
    }

    fn calibrate(&mut self) -> Result<(), EngineError> {
        let store = self.store.clone();
        let mut gate = self.gate.clone();
        gate.calibrate(|prompt| self.probe_output(&store, prompt))?;
        self.gate = gate;
        Ok(())
    }

    fn probe_output(
        &self,
        weights: &WeightStore,
        prompt: &[usize],
    ) -> Result<ProbeOutput, EngineError> {
        let run = self.run_prompt(weights, prompt)?;
        Ok(ProbeOutput {
            tokens: run.tokens,
            logits: run.logits,
        })
    }

    fn run_prompt(&self, weights: &WeightStore, prompt: &[usize]) -> Result<PromptRun, EngineError> {
        self.check_tokens(prompt)?;
        let mut session = ExecutionSession::new();
        self.backend.step(
            StepRequest {
                graph: &self.graph,
                weights,
                session: &mut session,
                tokens: prompt,
            },
            &mut |_: &TokenStep| {},
        )
    }

    fn check_tokens(&self, prompt: &[usize]) -> Result<(), EngineError> {
        if prompt.is_empty() {
            return Err(EngineError::OutOfBounds(
                "prompt must contain at least one token".to_string(),
            ));
        }
        for token in prompt {
            if *token >= self.manifest.vocab {
                return Err(EngineError::OutOfBounds(format!(
                    "token {token} is outside vocab {}",
                    self.manifest.vocab
                )));
            }
        }
        Ok(())
    }

    pub fn infer(&mut self, prompt: &[usize]) -> Result<InferResponse, EngineError> {
        let started = Instant::now();
        let store = self.store.clone();
        let run = self.run_prompt(&store, prompt)?;
        let latency_ms = started.elapsed().as_secs_f64() * 1_000.0;

        self.telemetry
            .note_run(run.step_ms, latency_ms, run.steps as u64);
        self.telemetry.table_hits = run.table_hits;
        self.telemetry.table_misses = run.table_misses;

        let token_labels: Vec<String> = run
            .tokens
            .iter()
            .map(|token| self.manifest.token_label(*token))
            .collect();
        let info = RunInfo {
            prompt: prompt.to_vec(),
            prompt_labels: prompt
                .iter()
                .map(|token| self.manifest.token_label(*token))
                .collect(),
            tokens: run.tokens.clone(),
            token_labels: token_labels.clone(),
            logits: run.logits.clone(),
            latency_ms,
            step_ms: run.step_ms,
        };
        self.last_run = Some(info);

        Ok(InferResponse {
            prompt: prompt.to_vec(),
            tokens: run.tokens,
            token_labels,
            logits: run.logits,
            latency_ms,
            step_ms: run.step_ms,
        })
    }

    /// Streams one token event at a time so the UI can show work as it happens.
    pub fn infer_stream(
        &mut self,
        prompt: &[usize],
        mut on_token: impl FnMut(&TokenStep),
    ) -> Result<InferResponse, EngineError> {
        self.check_tokens(prompt)?;
        let store = self.store.clone();
        let started = Instant::now();
        let mut session = ExecutionSession::new();
        let run = self.backend.step(
            StepRequest {
                graph: &self.graph,
                weights: &store,
                session: &mut session,
                tokens: prompt,
            },
            &mut |step| on_token(step),
        )?;
        let latency_ms = started.elapsed().as_secs_f64() * 1_000.0;
        self.telemetry
            .note_run(run.step_ms, latency_ms, run.steps as u64);
        self.telemetry.table_hits = run.table_hits;
        self.telemetry.table_misses = run.table_misses;
        let token_labels = run
            .tokens
            .iter()
            .map(|token| self.manifest.token_label(*token))
            .collect::<Vec<_>>();
        Ok(InferResponse {
            prompt: prompt.to_vec(),
            tokens: run.tokens,
            token_labels,
            logits: run.logits,
            latency_ms,
            step_ms: run.step_ms,
        })
    }

    /// Applies a patch candidate: stage → safety → probe gate → commit or discard.
    /// The live store is never touched on a rejected edit.
    pub fn apply(&mut self, ops: Vec<PatchOp>) -> Result<EditOutcome, EngineError> {
        if ops.is_empty() {
            return Err(EngineError::InvalidPatch(
                "a patch needs at least one operation".to_string(),
            ));
        }
        let label = ops
            .iter()
            .map(PatchOp::label)
            .collect::<Vec<_>>()
            .join(" + ");
        let mode = if ops
            .iter()
            .any(|op| matches!(op, PatchOp::ToggleHook { .. } | PatchOp::UpsertEntry { .. }))
        {
            EvalMode::Health
        } else {
            EvalMode::Drift
        };

        let mut txn = WeightTxn::begin(&self.store, self.policy);
        for op in &ops {
            txn.apply(op)?;
        }
        let safety = txn.safety();
        self.last_safety = Some(safety.clone());

        if !safety.ok {
            self.telemetry.eval_status = "blocked · safety guard".to_string();
            self.last_eval = None;
            return Ok(EditOutcome {
                committed: false,
                version: self.store.version(),
                label,
                gate: mode.label().to_string(),
                reason: safety.rejection(),
                safety,
                eval: None,
                probes: Vec::new(),
                latency_ms: 0.0,
                rolled_back: true,
            });
        }

        let candidate = txn.view();
        let diff = self.store.diff(&candidate);
        let gate = self.gate.clone();
        let started = Instant::now();
        let run = gate.evaluate_mode(mode, |prompt| self.probe_output(&candidate, prompt))?;
        let latency_ms = started.elapsed().as_secs_f64() * 1_000.0;

        if run.report.passed {
            self.commit(candidate, run.outputs, label.clone(), &run.report, mode);
            self.telemetry.eval_status = format!("committed · v{}", self.store.version());
            let probes = run.report.probes.clone();
            return Ok(EditOutcome {
                committed: true,
                version: self.store.version(),
                label,
                gate: mode.label().to_string(),
                safety,
                eval: Some(run.report),
                probes,
                reason: if diff.is_empty() {
                    Some("no stored value changed".to_string())
                } else {
                    None
                },
                latency_ms,
                rolled_back: false,
            });
        }

        self.telemetry.eval_status = format!(
            "rejected · {} of {} probes",
            run.report.failed, run.report.total
        );
        self.last_eval = Some(run.report.clone());
        Ok(EditOutcome {
            committed: false,
            version: self.store.version(),
            label,
            gate: mode.label().to_string(),
            safety,
            reason: Some(format!(
                "eval gate rejected the edit: {}",
                run.report.regressions.join("; ")
            )),
            eval: Some(run.report),
            probes: Vec::new(),
            latency_ms,
            rolled_back: true,
        })
    }

    fn commit(
        &mut self,
        candidate: WeightStore,
        baseline: Vec<ProbeOutput>,
        label: String,
        report: &EvalReport,
        mode: EvalMode,
    ) {
        self.history.push(HistoryEntry {
            store: self.store.clone(),
            baseline: self.gate.baseline(),
            label: label.clone(),
        });
        self.gate.set_baseline(baseline);
        self.store = candidate;
        self.lineage.push(LineageEntry {
            version: self.store.version(),
            label,
            score: report.score,
            passed: report.passed,
            at: now_unix(),
            gate: mode.label().to_string(),
        });
        self.last_eval = Some(report.clone());
        self.telemetry.memory_bytes = self.store.memory_bytes();
        self.telemetry.active_hooks = self.store.active_hooks();
    }

    pub fn undo(&mut self) -> Result<RollbackOutcome, EngineError> {
        let entry = self.history.pop().ok_or_else(|| {
            EngineError::RollbackFailed("no committed edit is available to roll back".to_string())
        })?;
        self.store = entry.store;
        self.gate.set_baseline(entry.baseline);
        self.lineage.push(LineageEntry {
            version: self.store.version(),
            label: format!("rollback · {}", entry.label),
            score: 1.0,
            passed: true,
            at: now_unix(),
            gate: "rollback".to_string(),
        });
        self.telemetry.memory_bytes = self.store.memory_bytes();
        self.telemetry.active_hooks = self.store.active_hooks();
        self.telemetry.eval_status = format!("rolled back · v{}", self.store.version());
        self.last_eval = None;
        Ok(RollbackOutcome {
            version: self.store.version(),
            restored: entry.label,
        })
    }

    pub fn toggle_hook(&mut self, hook_id: &str, enabled: bool) -> Result<EditOutcome, EngineError> {
        self.apply(vec![PatchOp::ToggleHook {
            hook_id: hook_id.to_string(),
            enabled,
        }])
    }

    pub fn diff_from(&self, other: &WeightStore) -> StoreDiff {
        other.diff(&self.store)
    }

    pub fn tensor_values(
        &self,
        module: &str,
        tensor: &str,
        start: usize,
        end: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let tensor = self.store.require_tensor(module, tensor)?;
        if start > end || end > tensor.numel() {
            return Err(EngineError::OutOfBounds(format!(
                "{start}..{end} does not fit {module}.{tensor_name} ({} values)",
                tensor.numel(),
                tensor_name = tensor.tensor
            )));
        }
        Ok(tensor.data[start..end].to_vec())
    }

    pub fn save_checkpoint(&self) -> Result<PathBuf, EngineError> {
        std::fs::create_dir_all(&self.checkpoint_dir)?;
        let mut bytes: Vec<u8> = Vec::new();
        let mut tensors = Vec::new();
        for ((module, tensor), entry) in self.store.tensors() {
            let offset = bytes.len();
            for value in &entry.data {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            tensors.push(CheckpointTensor {
                module: module.clone(),
                tensor: tensor.clone(),
                shape: entry.shape.dims().to_vec(),
                dtype: entry.dtype,
                version: entry.version,
                offset,
                len: entry.data.len(),
                norm_limit: if entry.norm_limit.is_finite() {
                    Some(entry.norm_limit)
                } else {
                    None
                },
            });
        }
        let tables = self
            .store
            .tables()
            .map(|table| CheckpointTable {
                name: table.name.clone(),
                key_dim: table.key_dim,
                value_dim: table.value_dim,
                version: table.version,
                entries: table
                    .entries
                    .iter()
                    .map(|(key, value)| CheckpointEntry {
                        key: key.clone(),
                        value: value.clone(),
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        let index = CheckpointIndex {
            version: self.store.version(),
            tensors,
            tables,
            hooks: self.store.hooks().cloned().collect(),
            lineage: self.lineage.clone(),
            baseline: self.gate.baseline(),
        };

        std::fs::write(self.checkpoint_dir.join("weights.bin"), &bytes)?;
        std::fs::write(
            self.checkpoint_dir.join("index.json"),
            serde_json::to_vec_pretty(&index)?,
        )?;
        std::fs::write(
            self.checkpoint_dir.join("manifest.json"),
            wsp_core::manifest::manifest_json(&self.manifest)?.into_bytes(),
        )?;
        Ok(self.checkpoint_dir.clone())
    }

    pub fn restore_checkpoint(&mut self, dir: &Path) -> Result<u64, EngineError> {
        let restore = |error: EngineError| EngineError::RollbackFailed(error.to_string());
        let index_bytes = std::fs::read(dir.join("index.json"))
            .map_err(|error| restore(EngineError::Io(error.to_string())))?;
        let index: CheckpointIndex = serde_json::from_slice(&index_bytes).map_err(|error| {
            restore(EngineError::Serialization(error.to_string()))
        })?;
        let bytes = std::fs::read(dir.join("weights.bin"))
            .map_err(|error| restore(EngineError::Io(error.to_string())))?;

        let mut store = WeightStore::empty();
        for spec in &index.tensors {
            let end = spec.offset + spec.len * 4;
            if end > bytes.len() {
                return Err(restore(EngineError::OutOfBounds(format!(
                    "checkpoint tensor {}.{} runs past the blob",
                    spec.module, spec.tensor
                ))));
            }
            let mut data = Vec::with_capacity(spec.len);
            for chunk in bytes[spec.offset..end].chunks_exact(4) {
                data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let mut tensor = Tensor::new(
                spec.module.clone(),
                spec.tensor.clone(),
                Shape::new(spec.shape.clone()),
                data,
            )
            .map_err(restore)?;
            tensor.version = spec.version;
            tensor.norm_limit = spec.norm_limit.unwrap_or(f32::INFINITY);
            store.insert_tensor(tensor);
        }
        for table in &index.tables {
            let mut entries = std::collections::BTreeMap::new();
            for entry in &table.entries {
                entries.insert(entry.key.clone(), entry.value.clone());
            }
            let mut restored = wsp_core::MemoryTable::new(
                table.name.clone(),
                table.key_dim,
                table.value_dim,
                entries,
            )
            .map_err(restore)?;
            restored.version = table.version;
            store.insert_table(restored);
        }
        for hook in &index.hooks {
            store.insert_hook(hook.clone());
        }
        store.set_version(index.version);

        self.history.push(HistoryEntry {
            store: self.store.clone(),
            baseline: self.gate.baseline(),
            label: "before restore".to_string(),
        });
        self.store = store;
        if !index.baseline.is_empty() && index.baseline.len() == self.gate.probes().len() {
            self.gate.set_baseline(index.baseline);
        } else {
            self.calibrate()?;
        }
        self.lineage.push(LineageEntry {
            version: self.store.version(),
            label: format!("restore {}", dir.display()),
            score: 1.0,
            passed: true,
            at: now_unix(),
            gate: "checkpoint".to_string(),
        });
        self.telemetry.memory_bytes = self.store.memory_bytes();
        self.telemetry.active_hooks = self.store.active_hooks();
        self.telemetry.eval_status = "restored".to_string();
        Ok(self.store.version())
    }

    pub fn state(&self) -> WorkbenchState {
        let caps = self.backend.caps();
        let plan: ExecutionPlan = self.backend.plan().clone();

        let tensors = self
            .store
            .tensors()
            .map(|((module, tensor), entry)| {
                let stats = entry.stats();
                TensorInfo {
                    module: module.clone(),
                    tensor: tensor.clone(),
                    dims: entry.shape.dims().to_vec(),
                    shape: entry.shape.to_string(),
                    dtype: entry.dtype.label().to_string(),
                    version: entry.version,
                    numel: entry.numel(),
                    bytes: entry.numel() * 4,
                    min: stats.min,
                    max: stats.max,
                    mean: stats.mean,
                    l2: stats.l2,
                    zeros: stats.zeros,
                    nan: stats.nan,
                    inf: stats.inf,
                }
            })
            .collect();

        let tables = self
            .store
            .tables()
            .map(|table| TableInfo {
                name: table.name.clone(),
                key_dim: table.key_dim,
                value_dim: table.value_dim,
                version: table.version,
                total_entries: table.entries.len(),
                max_norm: table.max_norm(),
                entries: table
                    .entries
                    .iter()
                    .take(24)
                    .map(|(key, value)| EntryInfo {
                        key: key
                            .iter()
                            .map(|byte| format!("{byte:02x}"))
                            .collect::<String>(),
                        norm: wsp_core::safety::l2_norm(value),
                        preview: value.iter().take(6).copied().collect(),
                    })
                    .collect(),
            })
            .collect();

        let baseline = self.gate.baseline();
        let probes = self
            .gate
            .probes()
            .iter()
            .enumerate()
            .map(|(index, probe)| ProbeInfo {
                id: probe.id.clone(),
                prompt: probe.prompt.clone(),
                prompt_labels: probe
                    .prompt
                    .iter()
                    .map(|token| self.manifest.token_label(*token))
                    .collect(),
                tolerance: probe.tolerance,
                baseline_tokens: baseline
                    .get(index)
                    .map(|output| output.tokens.clone())
                    .unwrap_or_default(),
                baseline_labels: baseline
                    .get(index)
                    .map(|output| {
                        output
                            .tokens
                            .iter()
                            .map(|token| self.manifest.token_label(*token))
                            .collect()
                    })
                    .unwrap_or_default(),
            })
            .collect();

        let hooks = self
            .store
            .hooks()
            .map(|hook| HookInfo {
                id: hook.id.clone(),
                kind: format!("{:?}", hook.kind).to_lowercase(),
                enabled: hook.enabled,
                limit: hook.limit,
                description: hook.description.clone(),
            })
            .collect();

        WorkbenchState {
            model: ModelInfo {
                name: self.manifest.name.clone(),
                seed: self.manifest.seed,
                dim: self.manifest.dim,
                vocab: self.manifest.vocab,
                tolerance: self.manifest.tolerance,
                tokens: (0..self.manifest.vocab)
                    .map(|id| TokenInfo {
                        id,
                        label: self.manifest.token_label(id),
                    })
                    .collect(),
            },
            backend: BackendInfo {
                name: self.backend.name().to_string(),
                kind: format!("{:?}", caps.kind).to_lowercase(),
                device: caps.name.clone(),
                cores: caps.cores,
                threads: caps.threads,
                tile: caps.tile,
                unified_memory: caps.unified_memory,
                simd: caps.simd,
                gpu: caps.gpu,
            },
            plan,
            version: self.store.version(),
            memory_bytes: self.store.memory_bytes(),
            tensor_count: self.store.tensors().count(),
            table_count: self.store.tables().count(),
            active_hooks: self.store.active_hooks(),
            tensors,
            tables,
            hooks,
            lineage: self.lineage.clone(),
            probes,
            telemetry: self.telemetry.clone(),
            last_safety: self.last_safety.clone(),
            last_eval: self.last_eval.clone(),
            last_run: self.last_run.clone(),
            backend_note: self.backend_note.clone(),
            checkpoint_dir: self.checkpoint_dir.display().to_string(),
        }
    }

    /// Aggregate stats for one tensor, used by the inspector.
    pub fn tensor_stats(&self, module: &str, tensor: &str) -> Result<TensorStats, EngineError> {
        Ok(self.store.require_tensor(module, tensor)?.stats())
    }
}

fn build_backend(
    graph: &ModelGraph,
    prefer_gpu: bool,
) -> Result<(Box<dyn ComputeBackend>, String), EngineError> {
    if prefer_gpu {
        #[cfg(feature = "gpu")]
        {
            match wsp_backend::gpu::GpuBackend::new(graph, true) {
                Ok(backend) => return Ok((Box::new(backend), "wgpu projections".to_string())),
                Err(error) => {
                    let profile = DeviceProfile::detect(false);
                    return Ok((
                        Box::new(CpuBackend::new(profile, graph)?),
                        format!("GPU unavailable ({error}); running tiled CPU"),
                    ));
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let profile = DeviceProfile::detect(false);
            return Ok((
                Box::new(CpuBackend::new(profile, graph)?),
                "GPU backend not compiled in; running tiled CPU".to_string(),
            ));
        }
    }
    let profile = DeviceProfile::detect(false);
    let summary = profile.summary();
    Ok((
        Box::new(CpuBackend::new(profile, graph)?),
        format!("tiled CPU · {summary}"),
    ))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointIndex {
    version: u64,
    tensors: Vec<CheckpointTensor>,
    tables: Vec<CheckpointTable>,
    hooks: Vec<Hook>,
    lineage: Vec<LineageEntry>,
    baseline: Vec<ProbeOutput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointTensor {
    module: String,
    tensor: String,
    shape: Vec<usize>,
    dtype: wsp_core::DType,
    version: u64,
    offset: usize,
    len: usize,
    norm_limit: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointTable {
    name: String,
    key_dim: usize,
    value_dim: usize,
    version: u64,
    entries: Vec<CheckpointEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointEntry {
    key: Vec<u8>,
    value: Vec<f32>,
}

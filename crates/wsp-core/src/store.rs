use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::safety;
use crate::shape::Shape;
use crate::types::{DType, PatchOp, SafetyReport, WeightAddr};

pub type TensorId = (String, String);

/// A contiguous row-major f32 tensor. Immutable once stored: a patch clones only
/// the tensors it touches and swaps the `Arc`, which makes rollback a pointer
/// restore rather than a copy.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub module: String,
    pub tensor: String,
    pub shape: Shape,
    pub dtype: DType,
    pub data: Vec<f32>,
    pub version: u64,
    pub norm_limit: f32,
}

impl Tensor {
    pub fn new(
        module: impl Into<String>,
        tensor: impl Into<String>,
        shape: Shape,
        data: Vec<f32>,
    ) -> Result<Self, EngineError> {
        if data.len() != shape.numel() {
            return Err(EngineError::ShapeMismatch {
                expected: shape.dims().to_vec(),
                actual: vec![data.len()],
            });
        }
        Ok(Tensor {
            module: module.into(),
            tensor: tensor.into(),
            shape,
            dtype: DType::F32,
            data,
            version: 1,
            norm_limit: f32::INFINITY,
        })
    }

    pub fn with_norm_limit(mut self, limit: f32) -> Self {
        self.norm_limit = limit;
        self
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn row(&self, index: usize) -> Option<&[f32]> {
        let stride = self.shape.row_stride();
        let start = index.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        self.data.get(start..end)
    }

    pub fn stats(&self) -> TensorStats {
        let mut stats = TensorStats::default();
        stats.min = f32::INFINITY;
        stats.max = f32::NEG_INFINITY;
        let mut finite = 0usize;
        let mut sum = 0.0f64;
        let mut squared = 0.0f64;
        for value in &self.data {
            if value.is_nan() {
                stats.nan += 1;
                continue;
            }
            if value.is_infinite() {
                stats.inf += 1;
                continue;
            }
            finite += 1;
            stats.min = stats.min.min(*value);
            stats.max = stats.max.max(*value);
            sum += *value as f64;
            squared += (*value as f64) * (*value as f64);
            if *value == 0.0 {
                stats.zeros += 1;
            }
        }
        if finite == 0 {
            stats.min = 0.0;
            stats.max = 0.0;
        }
        stats.mean = if finite == 0 {
            0.0
        } else {
            (sum / finite as f64) as f32
        };
        stats.l2 = squared.sqrt() as f32;
        stats
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct TensorStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub l2: f32,
    pub zeros: usize,
    pub nan: usize,
    pub inf: usize,
}

/// Token-keyed associative memory. Keys are arbitrary bytes, so an upsert can
/// address an entry no activation has produced yet.
#[derive(Debug, Clone)]
pub struct MemoryTable {
    pub name: String,
    pub key_dim: usize,
    pub value_dim: usize,
    pub entries: BTreeMap<Vec<u8>, Vec<f32>>,
    pub version: u64,
}

impl MemoryTable {
    pub fn new(
        name: impl Into<String>,
        key_dim: usize,
        value_dim: usize,
        entries: BTreeMap<Vec<u8>, Vec<f32>>,
    ) -> Result<Self, EngineError> {
        let name = name.into();
        if value_dim == 0 {
            return Err(EngineError::InvalidPatch(format!(
                "table '{name}' needs a value width"
            )));
        }
        for (key, value) in &entries {
            if key.is_empty() {
                return Err(EngineError::InvalidPatch(format!(
                    "table '{name}' contains an empty key"
                )));
            }
            if value.len() != value_dim {
                return Err(EngineError::ShapeMismatch {
                    expected: vec![value_dim],
                    actual: vec![value.len()],
                });
            }
        }
        Ok(MemoryTable {
            name,
            key_dim,
            value_dim,
            entries,
            version: 1,
        })
    }

    pub fn get(&self, key: &[u8]) -> Option<&Vec<f32>> {
        self.entries.get(key)
    }

    pub fn upsert(&mut self, key: Vec<u8>, value: Vec<f32>) -> Result<(), EngineError> {
        if key.is_empty() {
            return Err(EngineError::InvalidPatch("entry key is empty".to_string()));
        }
        if value.len() != self.value_dim {
            return Err(EngineError::ShapeMismatch {
                expected: vec![self.value_dim],
                actual: vec![value.len()],
            });
        }
        self.entries.insert(key, value);
        self.version += 1;
        Ok(())
    }

    pub fn max_norm(&self) -> f32 {
        self.entries
            .values()
            .map(|value| safety::l2_norm(value))
            .fold(0.0f32, f32::max)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookKind {
    Clamp,
    Normalize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hook {
    pub id: String,
    pub kind: HookKind,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_hook_limit")]
    pub limit: f32,
    #[serde(default)]
    pub description: String,
}

fn default_hook_limit() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GuardPolicy {
    #[serde(default = "default_max_abs")]
    pub max_abs: f32,
    #[serde(default = "default_max_l2")]
    pub max_l2: f32,
    #[serde(default = "default_reject_non_finite")]
    pub reject_non_finite: bool,
}

fn default_max_abs() -> f32 {
    64.0
}

fn default_max_l2() -> f32 {
    512.0
}

fn default_reject_non_finite() -> bool {
    true
}

impl Default for GuardPolicy {
    fn default() -> Self {
        GuardPolicy {
            max_abs: default_max_abs(),
            max_l2: default_max_l2(),
            reject_non_finite: default_reject_non_finite(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WeightStore {
    tensors: BTreeMap<TensorId, Arc<Tensor>>,
    tables: BTreeMap<String, Arc<MemoryTable>>,
    hooks: BTreeMap<String, Hook>,
    version: u64,
}

impl WeightStore {
    pub fn empty() -> Self {
        WeightStore::default()
    }

    pub fn insert_tensor(&mut self, tensor: Tensor) {
        let id = (tensor.module.clone(), tensor.tensor.clone());
        self.tensors.insert(id, Arc::new(tensor));
    }

    pub fn insert_table(&mut self, table: MemoryTable) {
        self.tables.insert(table.name.clone(), Arc::new(table));
    }

    pub fn insert_hook(&mut self, hook: Hook) {
        self.hooks.insert(hook.id.clone(), hook);
    }

    pub fn tensor(&self, module: &str, tensor: &str) -> Option<&Arc<Tensor>> {
        self.tensors
            .get(&(module.to_string(), tensor.to_string()))
    }

    pub fn require_tensor(&self, module: &str, tensor: &str) -> Result<&Arc<Tensor>, EngineError> {
        self.tensor(module, tensor).ok_or_else(|| {
            EngineError::UnknownAddress(format!("tensor {module}.{tensor} is not in the store"))
        })
    }

    pub fn table(&self, name: &str) -> Option<&Arc<MemoryTable>> {
        self.tables.get(name)
    }

    pub fn hook(&self, id: &str) -> Option<&Hook> {
        self.hooks.get(id)
    }

    pub fn hook_enabled(&self, id: &str) -> bool {
        self.hooks.get(id).map(|hook| hook.enabled).unwrap_or(false)
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&TensorId, &Arc<Tensor>)> {
        self.tensors.iter()
    }

    pub fn tables(&self) -> impl Iterator<Item = &Arc<MemoryTable>> {
        self.tables.values()
    }

    pub fn hooks(&self) -> impl Iterator<Item = &Hook> {
        self.hooks.values()
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn set_version(&mut self, version: u64) {
        self.version = version;
    }

    pub fn active_hooks(&self) -> usize {
        self.hooks.values().filter(|hook| hook.enabled).count()
    }

    pub fn memory_bytes(&self) -> usize {
        let tensors: usize = self.tensors.values().map(|tensor| tensor.data.len() * 4).sum();
        let tables: usize = self
            .tables
            .values()
            .map(|table| {
                table
                    .entries
                    .iter()
                    .map(|(key, value)| key.len() + value.len() * 4)
                    .sum::<usize>()
            })
            .sum();
        tensors + tables
    }

    pub fn read(&self, addr: &WeightAddr) -> Result<Vec<f32>, EngineError> {
        let tensor = self.require_tensor(&addr.module, &addr.tensor)?;
        if addr.version != 0 && addr.version != tensor.version {
            return Err(EngineError::VersionConflict {
                expected: addr.version,
                actual: tensor.version,
            });
        }
        let range = addr.slice.resolve(&tensor.shape)?;
        Ok(tensor.data[range].to_vec())
    }

    pub fn diff(&self, next: &WeightStore) -> StoreDiff {
        let ids: BTreeSet<TensorId> = self
            .tensors
            .keys()
            .chain(next.tensors.keys())
            .cloned()
            .collect();
        let mut tensors = Vec::new();
        for id in ids {
            let from = self.tensors.get(&id).map(|tensor| tensor.version).unwrap_or(0);
            let to = next.tensors.get(&id).map(|tensor| tensor.version).unwrap_or(0);
            if from != to {
                tensors.push(TensorChange {
                    module: id.0,
                    tensor: id.1,
                    from_version: from,
                    to_version: to,
                });
            }
        }

        let mut tables = Vec::new();
        let names: BTreeSet<String> = self
            .tables
            .keys()
            .chain(next.tables.keys())
            .cloned()
            .collect();
        for name in names {
            let from = self.tables.get(&name).map(|table| table.version).unwrap_or(0);
            let to = next.tables.get(&name).map(|table| table.version).unwrap_or(0);
            if from != to || self.tables.get(&name).map(|t| t.entries.len()) != next.tables.get(&name).map(|t| t.entries.len()) {
                let entries = next
                    .tables
                    .get(&name)
                    .map(|table| table.entries.len())
                    .unwrap_or(0);
                tables.push(TableChange {
                    table: name,
                    from_version: from,
                    to_version: to,
                    entries,
                });
            }
        }

        let mut hooks = Vec::new();
        let hook_ids: BTreeSet<String> = self
            .hooks
            .keys()
            .chain(next.hooks.keys())
            .cloned()
            .collect();
        for id in hook_ids {
            let from = self.hooks.get(&id).map(|hook| hook.enabled).unwrap_or(false);
            let to = next.hooks.get(&id).map(|hook| hook.enabled).unwrap_or(false);
            if from != to {
                hooks.push(HookChange {
                    hook: id,
                    from,
                    to,
                });
            }
        }

        StoreDiff {
            from: self.version,
            to: next.version,
            tensors,
            tables,
            hooks,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoreDiff {
    pub from: u64,
    pub to: u64,
    pub tensors: Vec<TensorChange>,
    pub tables: Vec<TableChange>,
    pub hooks: Vec<HookChange>,
}

impl StoreDiff {
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty() && self.tables.is_empty() && self.hooks.is_empty()
    }

    pub fn summary(&self) -> String {
        format!(
            "{} tensors, {} tables, {} hooks",
            self.tensors.len(),
            self.tables.len(),
            self.hooks.len()
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorChange {
    pub module: String,
    pub tensor: String,
    pub from_version: u64,
    pub to_version: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableChange {
    pub table: String,
    pub from_version: u64,
    pub to_version: u64,
    pub entries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookChange {
    pub hook: String,
    pub from: bool,
    pub to: bool,
}

/// A validated edit in progress. Nothing here mutates the live store: `view`
/// renders the would-be next store and `into_store` is the single commit point.
#[derive(Debug, Clone)]
pub struct WeightTxn {
    base: WeightStore,
    policy: GuardPolicy,
    tensors: BTreeMap<TensorId, Arc<Tensor>>,
    tables: BTreeMap<String, Arc<MemoryTable>>,
    hooks: BTreeMap<String, Hook>,
    touched: BTreeSet<TensorId>,
    touched_tables: BTreeSet<String>,
    touched_hooks: BTreeSet<String>,
}

impl WeightTxn {
    pub fn begin(base: &WeightStore, policy: GuardPolicy) -> Self {
        WeightTxn {
            base: base.clone(),
            policy,
            tensors: BTreeMap::new(),
            tables: BTreeMap::new(),
            hooks: BTreeMap::new(),
            touched: BTreeSet::new(),
            touched_tables: BTreeSet::new(),
            touched_hooks: BTreeSet::new(),
        }
    }

    pub fn apply(&mut self, op: &PatchOp) -> Result<(), EngineError> {
        match op {
            PatchOp::SetSlice { addr, values } => self.write_slice(addr, values, None),
            PatchOp::AddDelta {
                addr,
                delta,
                scale,
            } => self.write_slice(addr, delta, Some(*scale)),
            PatchOp::UpsertEntry { table, key, value } => {
                self.upsert_entry(table, key, value)
            }
            PatchOp::ToggleHook { hook_id, enabled } => self.toggle_hook(hook_id, *enabled),
        }
    }

    fn current_tensor(&self, module: &str, tensor: &str) -> Result<Arc<Tensor>, EngineError> {
        let id = (module.to_string(), tensor.to_string());
        if let Some(staged) = self.tensors.get(&id) {
            return Ok(staged.clone());
        }
        self.base
            .tensor(module, tensor)
            .cloned()
            .ok_or_else(|| EngineError::UnknownAddress(format!("tensor {module}.{tensor}")))
    }

    fn write_slice(
        &mut self,
        addr: &WeightAddr,
        values: &[f32],
        scale: Option<f32>,
    ) -> Result<(), EngineError> {
        if let Some(scale) = scale
            && !scale.is_finite()
        {
            return Err(EngineError::InvalidPatch(
                "delta scale must be finite".to_string(),
            ));
        }
        let (nan, inf) = safety::count_non_finite(values);
        if nan + inf > 0 {
            return Err(EngineError::NonFiniteValues { nan, inf });
        }
        let tensor = self.current_tensor(&addr.module, &addr.tensor)?;
        if addr.version != 0 && addr.version != tensor.version {
            return Err(EngineError::VersionConflict {
                expected: addr.version,
                actual: tensor.version,
            });
        }
        let range = addr.slice.resolve(&tensor.shape)?;
        if values.len() != range.len() {
            return Err(EngineError::ShapeMismatch {
                expected: vec![range.len()],
                actual: vec![values.len()],
            });
        }

        let mut data = tensor.data.clone();
        for (offset, value) in values.iter().enumerate() {
            let slot = &mut data[range.start + offset];
            *slot = match scale {
                Some(scale) => *slot + value * scale,
                None => *value,
            };
        }
        let (nan, inf) = safety::count_non_finite(&data);
        if nan + inf > 0 {
            return Err(EngineError::NonFiniteValues { nan, inf });
        }

        let mut updated = Tensor::clone(tensor.as_ref());
        updated.data = data;
        updated.version = tensor.version + 1;
        let id = (addr.module.clone(), addr.tensor.clone());
        self.tensors.insert(id.clone(), Arc::new(updated));
        self.touched.insert(id);
        Ok(())
    }

    fn upsert_entry(
        &mut self,
        table: &str,
        key: &[u8],
        value: &[f32],
    ) -> Result<(), EngineError> {
        let (nan, inf) = safety::count_non_finite(value);
        if nan + inf > 0 {
            return Err(EngineError::NonFiniteValues { nan, inf });
        }
        let current = if let Some(staged) = self.tables.get(table) {
            staged.clone()
        } else {
            self.base
                .table(table)
                .cloned()
                .ok_or_else(|| EngineError::UnknownAddress(format!("table {table}")))?
        };
        let mut updated = MemoryTable::clone(current.as_ref());
        updated.upsert(key.to_vec(), value.to_vec())?;
        self.tables.insert(table.to_string(), Arc::new(updated));
        self.touched_tables.insert(table.to_string());
        Ok(())
    }

    fn toggle_hook(&mut self, hook_id: &str, enabled: bool) -> Result<(), EngineError> {
        let mut hook = if let Some(staged) = self.hooks.get(hook_id) {
            staged.clone()
        } else {
            self.base
                .hook(hook_id)
                .cloned()
                .ok_or_else(|| EngineError::UnknownAddress(format!("hook {hook_id}")))?
        };
        hook.enabled = enabled;
        self.hooks.insert(hook_id.to_string(), hook);
        self.touched_hooks.insert(hook_id.to_string());
        Ok(())
    }

    /// The candidate store: base plus every staged change, one version ahead.
    pub fn view(&self) -> WeightStore {
        let mut view = self.base.clone();
        for (id, tensor) in &self.tensors {
            view.tensors.insert(id.clone(), tensor.clone());
        }
        for (name, table) in &self.tables {
            view.tables.insert(name.clone(), table.clone());
        }
        for (id, hook) in &self.hooks {
            view.hooks.insert(id.clone(), hook.clone());
        }
        view.version = self.base.version + 1;
        view
    }

    pub fn into_store(self) -> WeightStore {
        self.view()
    }

    pub fn touched_labels(&self) -> Vec<String> {
        let tensors = self
            .touched
            .iter()
            .map(|(module, tensor)| format!("{module}.{tensor}"));
        let tables = self
            .touched_tables
            .iter()
            .map(|table| format!("table {table}"));
        let hooks = self
            .touched_hooks
            .iter()
            .map(|hook| format!("hook {hook}"));
        tensors.chain(tables).chain(hooks).collect()
    }

    pub fn safety(&self) -> SafetyReport {
        let view = self.view();
        let mut nan = 0usize;
        let mut inf = 0usize;
        let mut max_norm = 0.0f32;
        let mut notes = Vec::new();
        let mut violations = 0usize;

        for id in &self.touched {
            if let Some(tensor) = view.tensors.get(id) {
                let (tensor_nan, tensor_inf) = safety::count_non_finite(&tensor.data);
                nan += tensor_nan;
                inf += tensor_inf;
                let norm = safety::l2_norm(&tensor.data);
                let abs = safety::max_abs(&tensor.data);
                max_norm = max_norm.max(norm);
                let limit = tensor.norm_limit.min(self.policy.max_l2);
                if norm > limit {
                    violations += 1;
                    notes.push(format!(
                        "{}.{} L2 {norm:.1} exceeds guard {limit:.1}",
                        tensor.module, tensor.tensor
                    ));
                }
                if abs > self.policy.max_abs {
                    violations += 1;
                    notes.push(format!(
                        "{}.{} |max| {abs:.1} exceeds guard {:.1}",
                        tensor.module, tensor.tensor, self.policy.max_abs
                    ));
                }
            }
        }

        for name in &self.touched_tables {
            if let Some(table) = view.tables.get(name) {
                let norm = table.max_norm();
                max_norm = max_norm.max(norm);
                let limit = self.policy.max_l2.max(1.0);
                if norm > limit {
                    violations += 1;
                    notes.push(format!(
                        "table {name} entry L2 {norm:.1} exceeds guard {limit:.1}"
                    ));
                }
                notes.push(format!(
                    "table {name} holds {} entries",
                    table.entries.len()
                ));
            }
        }

        for hook in &self.touched_hooks {
            let state = view
                .hooks
                .get(hook)
                .map(|hook| hook.enabled)
                .unwrap_or(false);
            notes.push(format!("hook {hook} enabled={state}"));
        }

        if nan > 0 || inf > 0 {
            violations += 1;
        }

        SafetyReport {
            ok: violations == 0,
            nan_count: nan,
            inf_count: inf,
            max_norm,
            notes,
        }
    }
}

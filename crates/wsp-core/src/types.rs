use serde::{Deserialize, Serialize};

use crate::shape::SliceSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F32,
    F16,
}

impl DType {
    pub fn bytes_per_element(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
        }
    }
}

/// A precise, versioned address inside the weight store.
///
/// `version == 0` means "whatever version is active"; any other value is a
/// compare-and-swap guard, so a stale editor cannot silently overwrite a newer
/// edit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightAddr {
    pub module: String,
    pub tensor: String,
    #[serde(default)]
    pub slice: SliceSpec,
    #[serde(default)]
    pub version: u64,
}

impl WeightAddr {
    pub fn full(module: impl Into<String>, tensor: impl Into<String>) -> Self {
        WeightAddr {
            module: module.into(),
            tensor: tensor.into(),
            slice: SliceSpec::Full,
            version: 0,
        }
    }

    pub fn with_slice(mut self, slice: SliceSpec) -> Self {
        self.slice = slice;
        self
    }

    pub fn pinned(mut self, version: u64) -> Self {
        self.version = version;
        self
    }

    pub fn label(&self) -> String {
        format!("{}.{} {}", self.module, self.tensor, self.slice.label())
    }
}

/// The four supported weight-space edits. Every variant is validated, staged,
/// then either committed or discarded as a whole.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatchOp {
    SetSlice {
        addr: WeightAddr,
        values: Vec<f32>,
    },
    AddDelta {
        addr: WeightAddr,
        delta: Vec<f32>,
        scale: f32,
    },
    UpsertEntry {
        table: String,
        key: Vec<u8>,
        value: Vec<f32>,
    },
    ToggleHook {
        hook_id: String,
        enabled: bool,
    },
}

impl PatchOp {
    pub fn label(&self) -> String {
        match self {
            PatchOp::SetSlice { addr, values } => {
                format!("SetSlice {} ({} values)", addr.label(), values.len())
            }
            PatchOp::AddDelta { addr, scale, .. } => {
                format!("AddDelta {} ×{scale}", addr.label())
            }
            PatchOp::UpsertEntry { table, key, .. } => {
                format!("UpsertEntry {table} key {}", hex(key))
            }
            PatchOp::ToggleHook { hook_id, enabled } => {
                format!("ToggleHook {hook_id} → {enabled}")
            }
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Result of the finite/norm guards over every tensor an edit touched.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SafetyReport {
    pub ok: bool,
    pub nan_count: usize,
    pub inf_count: usize,
    pub max_norm: f32,
    pub notes: Vec<String>,
}

impl SafetyReport {
    pub fn rejection(&self) -> Option<String> {
        if self.ok {
            return None;
        }
        if self.nan_count > 0 {
            return Some(format!("{} NaN values would enter the model", self.nan_count));
        }
        if self.inf_count > 0 {
            return Some(format!("{} Inf values would enter the model", self.inf_count));
        }
        self.notes.first().cloned()
    }
}

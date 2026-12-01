use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::eval::ProbeSpec;
use crate::graph::ModelGraph;
use crate::store::{GuardPolicy, Hook};

/// The demo manifest is the single source of truth: the same JSON ships in the
/// workbench and drives the tests.
pub const KITCHEN_MANIFEST: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/kitchen.json"));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub name: String,
    pub seed: u64,
    pub dim: usize,
    pub vocab: usize,
    #[serde(default)]
    pub token_labels: Vec<String>,
    #[serde(default = "default_tolerance")]
    pub tolerance: f32,
    #[serde(default)]
    pub guard: GuardPolicy,
    #[serde(default)]
    pub hooks: Vec<Hook>,
    #[serde(default)]
    pub probes: Vec<ProbeSpec>,
    pub graph: ModelGraph,
}

fn default_tolerance() -> f32 {
    crate::eval::DEFAULT_TOLERANCE
}

impl ModelManifest {
    pub fn parse(json: &str) -> Result<Self, EngineError> {
        let manifest: ModelManifest = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// The deterministic demo model used by the workbench and every test.
    pub fn kitchen() -> Result<Self, EngineError> {
        Self::parse(KITCHEN_MANIFEST)
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.dim == 0 || self.vocab == 0 {
            return Err(EngineError::InvalidGraph(
                "manifest needs a non-zero dim and vocab".to_string(),
            ));
        }
        if !self.token_labels.is_empty() && self.token_labels.len() != self.vocab {
            return Err(EngineError::InvalidGraph(format!(
                "manifest has {} labels for {} tokens",
                self.token_labels.len(),
                self.vocab
            )));
        }
        for probe in &self.probes {
            if probe.prompt.is_empty() {
                return Err(EngineError::InvalidGraph(format!(
                    "probe '{}' has an empty prompt",
                    probe.id
                )));
            }
            for token in &probe.prompt {
                if *token >= self.vocab {
                    return Err(EngineError::OutOfBounds(format!(
                        "probe '{}' uses token {token} outside vocab {}",
                        probe.id, self.vocab
                    )));
                }
            }
        }
        self.graph.validate()
    }

    pub fn token_label(&self, token: usize) -> String {
        self.token_labels
            .get(token)
            .cloned()
            .unwrap_or_else(|| format!("#{token}"))
    }
}

/// Serializes the manifest back to JSON so checkpoints and the UI can show the
/// exact architecture the engine is running.
pub fn manifest_json(manifest: &ModelManifest) -> Result<String, EngineError> {
    Ok(serde_json::to_string_pretty(manifest)?)
}

use std::collections::BTreeMap;

use crate::error::EngineError;
use crate::graph::Op;
use crate::manifest::ModelManifest;
use crate::safety::SplitMix64;
use crate::shape::Shape;
use crate::store::{MemoryTable, Tensor, WeightStore};

const NORM_LIMIT: f32 = 64.0;

/// Deterministic weight generation derived from the manifest seed and graph.
/// This is a real, executing model — small enough for a laptop, sensitive enough
/// that a patch visibly moves its probes.
pub fn build(manifest: &ModelManifest) -> Result<WeightStore, EngineError> {
    let mut rng = SplitMix64::new(manifest.seed);
    let mut store = WeightStore::empty();

    for hook in &manifest.hooks {
        store.insert_hook(hook.clone());
    }

    for node in &manifest.graph.nodes {
        match &node.op {
            Op::Embed {
                vocab,
                dim,
                module,
                tensor,
            } => {
                let data = vector(&mut rng, vocab * dim, 0.35);
                store.insert_tensor(tensor_of(module, tensor, vec![*vocab, *dim], data)?);
            }
            Op::Linear {
                in_dim,
                out_dim,
                module,
                weight,
                bias,
            } => {
                let scale = 1.0 / (*in_dim as f32).sqrt();
                let data = vector(&mut rng, out_dim * in_dim, scale);
                store.insert_tensor(tensor_of(module, weight, vec![*out_dim, *in_dim], data)?);
                if let Some(bias) = bias {
                    store.insert_tensor(tensor_of(
                        module,
                        bias,
                        vec![*out_dim],
                        vec![0.0; *out_dim],
                    )?);
                }
            }
            Op::Recurrent { dim, module } => {
                store.insert_tensor(tensor_of(module, "decay", vec![*dim], vec![0.82; *dim])?);
                let gate_scale = 0.25;
                store.insert_tensor(tensor_of(
                    module,
                    "gate",
                    vec![*dim, *dim],
                    vector(&mut rng, dim * dim, gate_scale),
                )?);
                let value_scale = 0.6;
                store.insert_tensor(tensor_of(
                    module,
                    "value",
                    vec![*dim, *dim],
                    vector(&mut rng, dim * dim, value_scale),
                )?);
                let out_scale = 1.0 / (*dim as f32).sqrt();
                store.insert_tensor(tensor_of(
                    module,
                    "out",
                    vec![*dim, *dim],
                    vector(&mut rng, dim * dim, out_scale),
                )?);
            }
            Op::Sparse {
                in_dim,
                out_dim,
                experts,
                module,
                ..
            } => {
                store.insert_tensor(tensor_of(
                    module,
                    "gate",
                    vec![*experts, *in_dim],
                    vector(&mut rng, experts * in_dim, 0.5),
                )?);
                let scale = 1.0 / (*in_dim as f32).sqrt();
                for expert in 0..*experts {
                    store.insert_tensor(tensor_of(
                        module,
                        &format!("w{expert}"),
                        vec![*out_dim, *in_dim],
                        vector(&mut rng, out_dim * in_dim, scale),
                    )?);
                }
            }
            Op::MemoryRead { table, value_dim } => {
                if store.table(table).is_none() {
                    let mut entries = BTreeMap::new();
                    for token in 0..manifest.vocab {
                        entries.insert(vec![token as u8], vector(&mut rng, *value_dim, 0.5));
                    }
                    store.insert_table(MemoryTable::new(table, 1, *value_dim, entries)?);
                }
            }
            Op::RmsNorm { .. } | Op::Guard { .. } => {}
        }
    }

    store.set_version(1);
    Ok(store)
}

fn tensor_of(
    module: &str,
    tensor: &str,
    dims: Vec<usize>,
    data: Vec<f32>,
) -> Result<Tensor, EngineError> {
    Tensor::new(module, tensor, Shape::new(dims), data).map(|tensor| tensor.with_norm_limit(NORM_LIMIT))
}

fn vector(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        data.push(rng.next_normal() * scale);
    }
    data
}

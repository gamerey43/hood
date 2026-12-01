use std::collections::HashMap;
use std::time::Instant;

use wsp_core::store::HookKind;
use wsp_core::{EngineError, ExecutionSession, ModelGraph, Node, Op, Tensor, WeightStore, safety};

/// The one kernel every backend must provide. Norms, guards, routing and table
/// lookups stay deterministic shared code so backends cannot drift apart.
pub trait Kernels: Send + Sync {
    fn matvec(&self, weight: &Tensor, input: &[f32], out: &mut [f32]);
}

#[derive(Debug, Clone)]
pub struct TokenStep {
    pub index: usize,
    pub input: usize,
    pub next: usize,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct PromptRun {
    pub tokens: Vec<usize>,
    pub logits: Vec<f32>,
    pub steps: usize,
    pub step_ms: f64,
    pub table_hits: usize,
    pub table_misses: usize,
}

/// Runs `tokens` through the graph in order. The session keeps recurrent state
/// between calls, so a caller can generate one token at a time without replaying
/// the prompt and without any KV cache.
pub fn run_tokens<K: Kernels + ?Sized>(
    graph: &ModelGraph,
    weights: &WeightStore,
    kernels: &K,
    session: &mut ExecutionSession,
    tokens: &[usize],
    on_step: &mut dyn FnMut(&TokenStep),
) -> Result<PromptRun, EngineError> {
    let order = graph.topo_order()?;
    let started = Instant::now();
    let mut run = PromptRun::default();

    for (index, token) in tokens.iter().enumerate() {
        let (logits, next) = eval_token(&order, &graph.output, *token, weights, kernels, session)?;
        run.tokens.push(next);
        run.logits = logits.clone();
        run.steps += 1;
        session.note_step();
        on_step(&TokenStep {
            index,
            input: *token,
            next,
            logits,
        });
    }

    run.step_ms = started.elapsed().as_secs_f64() * 1_000.0;
    run.table_hits = session.table_hits;
    run.table_misses = session.table_misses;
    Ok(run)
}

fn eval_token<K: Kernels + ?Sized>(
    order: &[&Node],
    output: &str,
    token: usize,
    weights: &WeightStore,
    kernels: &K,
    session: &mut ExecutionSession,
) -> Result<(Vec<f32>, usize), EngineError> {
    let mut values: HashMap<String, Vec<f32>> = HashMap::with_capacity(order.len());

    for node in order {
        let input = match node.inputs.first() {
            Some(name) => values.get(name).cloned().ok_or_else(|| {
                EngineError::InvalidGraph(format!(
                    "node '{}' reads '{name}' before it is computed",
                    node.id
                ))
            })?,
            None => Vec::new(),
        };
        let produced = eval_node(node, token, input, weights, kernels, session)?;
        values.insert(node.id.clone(), produced);
    }

    let logits = values.remove(output).ok_or_else(|| {
        EngineError::InvalidGraph(format!("output node '{output}' produced no value"))
    })?;
    let next = argmax(&logits);
    Ok((logits, next))
}

fn eval_node<K: Kernels + ?Sized>(
    node: &Node,
    token: usize,
    input: Vec<f32>,
    weights: &WeightStore,
    kernels: &K,
    session: &mut ExecutionSession,
) -> Result<Vec<f32>, EngineError> {
    match &node.op {
        Op::Embed {
            vocab,
            dim,
            module,
            tensor,
        } => {
            if token >= *vocab {
                return Err(EngineError::OutOfBounds(format!(
                    "token {token} is outside vocab {vocab}"
                )));
            }
            let table = weights.require_tensor(module, tensor)?;
            let row = table.row(token).ok_or_else(|| {
                EngineError::OutOfBounds(format!("embedding row {token} is missing"))
            })?;
            debug_assert_eq!(row.len(), *dim);
            Ok(row.to_vec())
        }
        Op::RmsNorm { eps, .. } => {
            let mut out = input;
            if out.is_empty() {
                return Ok(out);
            }
            let mean_square = out.iter().map(|value| value * value).sum::<f32>() / out.len() as f32;
            let denom = (mean_square + eps).sqrt();
            if denom > 0.0 {
                for value in out.iter_mut() {
                    *value /= denom;
                }
            }
            Ok(out)
        }
        Op::Linear {
            out_dim,
            module,
            weight,
            bias,
            ..
        } => {
            let matrix = weights.require_tensor(module, weight)?;
            let mut out = vec![0.0f32; *out_dim];
            kernels.matvec(matrix, &input, &mut out);
            if let Some(bias) = bias {
                let bias = weights.require_tensor(module, bias)?;
                for (slot, offset) in out.iter_mut().zip(bias.data.iter()) {
                    *slot += *offset;
                }
            }
            Ok(out)
        }
        Op::Recurrent { dim, module } => {
            let decay = weights.require_tensor(module, "decay")?;
            let gate_weight = weights.require_tensor(module, "gate")?;
            let value_weight = weights.require_tensor(module, "value")?;
            let out_weight = weights.require_tensor(module, "out")?;

            let mut gate = vec![0.0f32; *dim];
            let mut value = vec![0.0f32; *dim];
            kernels.matvec(gate_weight, &input, &mut gate);
            kernels.matvec(value_weight, &input, &mut value);

            {
                let state = session.state_mut(&node.id, *dim);
                if state.len() != *dim {
                    state.resize(*dim, 0.0);
                }
                for index in 0..*dim {
                    let decay = decay
                        .data
                        .get(index)
                        .copied()
                        .unwrap_or(0.8)
                        .clamp(0.0, 0.999);
                    let drive = value[index].tanh() * gate[index];
                    state[index] = decay * state[index] + (1.0 - decay) * drive;
                }
            }

            let mut out = vec![0.0f32; *dim];
            if let Some(state) = session.state(&node.id) {
                kernels.matvec(out_weight, state, &mut out);
            }
            for (slot, residual) in out.iter_mut().zip(input.iter()) {
                *slot += *residual;
            }
            Ok(out)
        }
        Op::Sparse {
            out_dim,
            experts,
            top_k,
            module,
            ..
        } => {
            let router = weights.require_tensor(module, "gate")?;
            let mut scores = vec![0.0f32; *experts];
            kernels.matvec(router, &input, &mut scores);

            let mut ranked: Vec<usize> = (0..*experts).collect();
            ranked.sort_by(|left, right| scores[*right].total_cmp(&scores[*left]));
            ranked.truncate(*top_k);

            let max = ranked.first().map(|index| scores[*index]).unwrap_or(0.0);
            let mut partition = 0.0f32;
            let mut gates = Vec::with_capacity(ranked.len());
            for index in &ranked {
                let weight = (scores[*index] - max).exp();
                partition += weight;
                gates.push(weight);
            }

            let mut out = vec![0.0f32; *out_dim];
            for (slot, index) in ranked.iter().enumerate() {
                let expert = weights.require_tensor(module, &format!("w{index}"))?;
                let mut partial = vec![0.0f32; *out_dim];
                kernels.matvec(expert, &input, &mut partial);
                let alpha = if partition > 0.0 {
                    gates[slot] / partition
                } else {
                    0.0
                };
                for (value, contribution) in out.iter_mut().zip(partial.iter()) {
                    *value += alpha * contribution;
                }
            }
            Ok(out)
        }
        Op::MemoryRead { table, value_dim } => {
            let table = weights.table(table).ok_or_else(|| {
                EngineError::UnknownAddress(format!("table {table} is not in the store"))
            })?;
            let key = [token as u8];
            let mut out = input;
            match table.get(&key) {
                Some(value) if value.len() == *value_dim => {
                    session.note_table_hit();
                    for (slot, entry) in out.iter_mut().zip(value.iter()) {
                        *slot += *entry;
                    }
                }
                _ => session.note_table_miss(),
            }
            Ok(out)
        }
        Op::Guard { hook, limit } => {
            let mut out = input;
            let Some(hook) = weights.hook(hook) else {
                return Ok(out);
            };
            if !hook.enabled {
                return Ok(out);
            }
            match hook.kind {
                HookKind::Clamp => {
                    let bound = if hook.limit > 0.0 { hook.limit } else { *limit };
                    for value in out.iter_mut() {
                        *value = value.clamp(-bound, bound);
                    }
                }
                HookKind::Normalize => {
                    let norm = safety::l2_norm(&out);
                    if norm > 1e-6 {
                        for value in out.iter_mut() {
                            *value /= norm;
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}

pub fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if value.is_finite() && *value > best_value {
            best_value = *value;
            best = index;
        }
    }
    best
}

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// Architecture IR: every compute node the runtime can lower. Nothing here
/// assumes a KV cache, tensor parallelism or a training optimizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Embed {
        vocab: usize,
        dim: usize,
        module: String,
        tensor: String,
    },
    RmsNorm {
        dim: usize,
        #[serde(default = "default_eps")]
        eps: f32,
    },
    Linear {
        in_dim: usize,
        out_dim: usize,
        module: String,
        weight: String,
        #[serde(default)]
        bias: Option<String>,
    },
    /// Gated linear recurrence: `state = decay*state + (1-decay)*gate(x)*value(x)`.
    Recurrent {
        dim: usize,
        module: String,
    },
    /// Top-k routed projection: a routing gate plus one matrix per expert.
    Sparse {
        in_dim: usize,
        out_dim: usize,
        experts: usize,
        top_k: usize,
        module: String,
    },
    /// Associative memory keyed by the current token byte.
    MemoryRead {
        table: String,
        value_dim: usize,
    },
    /// Deterministic, toggleable guard hook.
    Guard {
        hook: String,
        limit: f32,
    },
}

fn default_eps() -> f32 {
    1e-5
}

impl Op {
    pub fn kind(&self) -> &'static str {
        match self {
            Op::Embed { .. } => "embed",
            Op::RmsNorm { .. } => "rms_norm",
            Op::Linear { .. } => "linear",
            Op::Recurrent { .. } => "recurrent",
            Op::Sparse { .. } => "sparse",
            Op::MemoryRead { .. } => "memory_read",
            Op::Guard { .. } => "guard",
        }
    }

    /// Weight modules this op reads, for the inspector.
    pub fn module(&self) -> Option<&str> {
        match self {
            Op::Embed { module, .. }
            | Op::Linear { module, .. }
            | Op::Recurrent { module, .. }
            | Op::Sparse { module, .. } => Some(module),
            Op::MemoryRead { table, .. } => Some(table),
            Op::RmsNorm { .. } | Op::Guard { .. } => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    pub op: Op,
}

impl Node {
    pub fn title(&self) -> &str {
        if self.label.is_empty() {
            &self.id
        } else {
            &self.label
        }
    }
}

/// One model architecture. Nodes are chained through `inputs` and evaluated in
/// topological order; `output` names the node that produces logits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraph {
    pub nodes: Vec<Node>,
    pub output: String,
}

impl ModelGraph {
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        self.topo_order()?;
        self.dims()?;
        if self.node(&self.output).is_none() {
            return Err(EngineError::InvalidGraph(format!(
                "output node '{}' does not exist",
                self.output
            )));
        }
        Ok(())
    }

    pub fn topo_order(&self) -> Result<Vec<&Node>, EngineError> {
        let mut seen: HashMap<String, u8> = HashMap::new();
        let mut order: Vec<&Node> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            self.visit(node, &mut seen, &mut order)?;
        }
        Ok(order)
    }

    fn visit<'a>(
        &'a self,
        node: &'a Node,
        seen: &mut HashMap<String, u8>,
        order: &mut Vec<&'a Node>,
    ) -> Result<(), EngineError> {
        match seen.get(&node.id).copied().unwrap_or(0) {
            2 => return Ok(()),
            1 => {
                return Err(EngineError::InvalidGraph(format!(
                    "cycle reaches node '{}'",
                    node.id
                )));
            }
            _ => {}
        }
        seen.insert(node.id.clone(), 1);
        for input in &node.inputs {
            let upstream = self.node(input).ok_or_else(|| {
                EngineError::InvalidGraph(format!(
                    "node '{}' reads unknown input '{input}'",
                    node.id
                ))
            })?;
            self.visit(upstream, seen, order)?;
        }
        seen.insert(node.id.clone(), 2);
        order.push(node);
        Ok(())
    }

    /// Propagates activation width through the graph, rejecting shape errors
    /// before any weight is loaded.
    pub fn dims(&self) -> Result<HashMap<String, usize>, EngineError> {
        let mut dims: HashMap<String, usize> = HashMap::new();
        for node in self.topo_order()? {
            let input_dim = match node.inputs.first() {
                Some(input) => Some(*dims.get(input).ok_or_else(|| {
                    EngineError::InvalidGraph(format!(
                        "node '{}' reads '{input}' before it produces a value",
                        node.id
                    ))
                })?),
                None => None,
            };
            let out_dim = match &node.op {
                Op::Embed { vocab, dim, .. } => {
                    if *vocab == 0 || *dim == 0 {
                        return Err(EngineError::InvalidGraph(format!(
                            "node '{}' has an empty embedding",
                            node.id
                        )));
                    }
                    *dim
                }
                Op::RmsNorm { dim, .. } => {
                    check_width(&node.id, *dim, input_dim)?;
                    *dim
                }
                Op::Linear { in_dim, out_dim, .. } => {
                    check_width(&node.id, *in_dim, input_dim)?;
                    *out_dim
                }
                Op::Recurrent { dim, .. } => {
                    check_width(&node.id, *dim, input_dim)?;
                    *dim
                }
                Op::Sparse {
                    in_dim,
                    out_dim,
                    experts,
                    top_k,
                    ..
                } => {
                    check_width(&node.id, *in_dim, input_dim)?;
                    if *experts == 0 || *top_k == 0 || top_k > experts {
                        return Err(EngineError::InvalidGraph(format!(
                            "node '{}' routes {top_k} of {experts} experts",
                            node.id
                        )));
                    }
                    *out_dim
                }
                Op::MemoryRead { value_dim, .. } => {
                    check_width(&node.id, *value_dim, input_dim)?;
                    *value_dim
                }
                Op::Guard { .. } => input_dim.ok_or_else(|| {
                    EngineError::InvalidGraph(format!(
                        "guard node '{}' needs an input",
                        node.id
                    ))
                })?,
            };
            dims.insert(node.id.clone(), out_dim);
        }
        Ok(dims)
    }
}

fn check_width(node: &str, expected: usize, actual: Option<usize>) -> Result<(), EngineError> {
    match actual {
        Some(width) if width == expected => Ok(()),
        Some(width) => Err(EngineError::InvalidGraph(format!(
            "node '{node}' expects width {expected}, receives {width}"
        ))),
        None => Err(EngineError::InvalidGraph(format!(
            "node '{node}' has no input"
        ))),
    }
}

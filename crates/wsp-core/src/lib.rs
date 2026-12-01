//! Weight-space programming core.
//!
//! The store is an immutable checkpoint graph: tensors and tables live behind
//! `Arc`, edits are copy-on-write transactions, and a version is a pointer swap.
//! Nothing here allocates a KV cache, shards across devices, or keeps training
//! state in the inference path.

pub mod error;
pub mod eval;
pub mod graph;
pub mod manifest;
pub mod safety;
pub mod session;
pub mod shape;
pub mod store;
pub mod synthetic;
pub mod types;

pub use error::EngineError;
pub use eval::{EvalGate, EvalMode, EvalReport, ProbeOutput, ProbeReport, ProbeRun, ProbeSpec};
pub use graph::{ModelGraph, Node, Op};
pub use manifest::ModelManifest;
pub use session::ExecutionSession;
pub use shape::{Shape, SliceSpec};
pub use store::{
    GuardPolicy, Hook, HookChange, HookKind, MemoryTable, StoreDiff, TableChange, Tensor,
    TensorChange, TensorStats, WeightStore, WeightTxn,
};
pub use types::{DType, PatchOp, SafetyReport, WeightAddr};

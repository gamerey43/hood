//! Engine orchestration for HOOD.
//!
//! A single engine owns the active weight store, the backend plan, the eval gate
//! and the edit lineage. Weight surgery is always staged: patch, guard, probe,
//! then commit or discard. Rollback restores a previous store snapshot.

pub mod engine;
pub mod state;
pub mod telemetry;

pub use engine::{
    BackendChoice, EditOutcome, Engine, InferResponse, RollbackOutcome,
};
pub use state::{LineageEntry, WorkbenchState};
pub use telemetry::Telemetry;

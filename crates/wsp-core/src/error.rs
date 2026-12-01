use crate::eval::EvalReport;

/// Everything a core path can fail with. Core code never panics on malformed
/// input: shape, bounds, finite-value and version checks all report here.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("out of bounds: {0}")]
    OutOfBounds(String),

    #[error("non-finite values rejected: {nan} NaN, {inf} Inf")]
    NonFiniteValues { nan: usize, inf: usize },

    #[error("evaluation failed: {0:?}")]
    EvalFailed(EvalReport),

    #[error("backend error: {0}")]
    BackendError(String),

    #[error("rollback failed: {0}")]
    RollbackFailed(String),

    #[error("version conflict: address expects v{expected}, tensor is v{actual}")]
    VersionConflict { expected: u64, actual: u64 },

    #[error("unknown address: {0}")]
    UnknownAddress(String),

    #[error("invalid patch: {0}")]
    InvalidPatch(String),

    #[error("invalid graph: {0}")]
    InvalidGraph(String),

    #[error("io error: {0}")]
    Io(String),

    #[error("serialization error: {0}")]
    Serialization(String),
}

impl From<std::io::Error> for EngineError {
    fn from(error: std::io::Error) -> Self {
        EngineError::Io(error.to_string())
    }
}

impl From<serde_json::Error> for EngineError {
    fn from(error: serde_json::Error) -> Self {
        EngineError::Serialization(error.to_string())
    }
}

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// Row-major tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> Self {
        Shape(dims.into())
    }

    pub fn numel(&self) -> usize {
        self.0.iter().product()
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn rows(&self) -> usize {
        *self.0.first().unwrap_or(&0)
    }

    /// Elements per row (1 for vectors).
    pub fn row_stride(&self) -> usize {
        self.0.iter().skip(1).product::<usize>().max(1)
    }

    pub fn cols(&self) -> usize {
        self.row_stride()
    }
}

impl std::fmt::Display for Shape {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "[")?;
        for (index, dim) in self.0.iter().enumerate() {
            if index > 0 {
                write!(formatter, "×")?;
            }
            write!(formatter, "{dim}")?;
        }
        write!(formatter, "]")
    }
}

/// A resolved, addressable window into one tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SliceSpec {
    /// The whole tensor.
    Full,
    /// A flat element range.
    Range { start: usize, end: usize },
    /// Whole rows of a row-major tensor.
    Rows { start: usize, end: usize },
    /// A single element of a 2-D tensor.
    Cell { row: usize, col: usize },
}

impl Default for SliceSpec {
    fn default() -> Self {
        SliceSpec::Full
    }
}

impl SliceSpec {
    pub fn resolve(&self, shape: &Shape) -> Result<Range<usize>, EngineError> {
        let numel = shape.numel();
        match self {
            SliceSpec::Full => Ok(0..numel),
            SliceSpec::Range { start, end } => {
                if start > end || *end > numel {
                    return Err(EngineError::OutOfBounds(format!(
                        "range {start}..{end} does not fit {shape} ({numel} elements)"
                    )));
                }
                Ok(*start..*end)
            }
            SliceSpec::Rows { start, end } => {
                let rows = shape.rows();
                if start > end || *end > rows {
                    return Err(EngineError::OutOfBounds(format!(
                        "rows {start}..{end} do not fit {shape} ({rows} rows)"
                    )));
                }
                let stride = shape.row_stride();
                Ok(start * stride..end * stride)
            }
            SliceSpec::Cell { row, col } => {
                if shape.dims().len() != 2 {
                    return Err(EngineError::ShapeMismatch {
                        expected: shape.dims().to_vec(),
                        actual: vec![2],
                    });
                }
                let (rows, cols) = (shape.rows(), shape.cols());
                if *row >= rows || *col >= cols {
                    return Err(EngineError::OutOfBounds(format!(
                        "cell ({row},{col}) does not fit {shape}"
                    )));
                }
                let index = row * cols + col;
                Ok(index..index + 1)
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            SliceSpec::Full => "all".to_string(),
            SliceSpec::Range { start, end } => format!("[{start}..{end}]"),
            SliceSpec::Rows { start, end } => format!("rows {start}..{end}"),
            SliceSpec::Cell { row, col } => format!("[{row},{col}]"),
        }
    }
}

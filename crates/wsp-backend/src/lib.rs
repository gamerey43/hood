//! Compute backends. One trait, two implementations: cache-tiled CPU (always
//! available) and wgpu/Metal projections (feature `gpu`). Table lookups, routing
//! and guard hooks stay in shared deterministic code.

pub mod device;
pub mod exec;
pub mod plan;
pub mod reference;

#[cfg(feature = "gpu")]
pub mod gpu;

use rayon::prelude::*;
use wsp_core::{EngineError, ExecutionSession, ModelGraph, Tensor, WeightStore};

pub use device::{DeviceCaps, DeviceKind, DeviceProfile, Layout, Strategy};
pub use exec::{Kernels, PromptRun, TokenStep};
pub use plan::{ExecutionPlan, PlannedNode};

/// Plain scalar kernels: the oracle every parity test compares against.
pub struct ReferenceKernels;

impl Kernels for ReferenceKernels {
    fn matvec(&self, weight: &Tensor, input: &[f32], out: &mut [f32]) {
        reference::reference_matvec(weight, input, out);
    }
}

/// Cache-tiled, optionally row-parallel GEMV.
pub struct CpuKernels {
    tile: usize,
    threads: usize,
}

impl CpuKernels {
    pub fn new(tile: usize, threads: usize) -> Self {
        CpuKernels {
            tile: tile.max(1),
            threads: threads.max(1),
        }
    }

    pub fn from_profile(profile: &DeviceProfile) -> Self {
        CpuKernels::new(profile.tile, profile.threads)
    }
}

impl Kernels for CpuKernels {
    fn matvec(&self, weight: &Tensor, input: &[f32], out: &mut [f32]) {
        let rows = weight.shape.rows();
        let cols = weight.shape.row_stride();
        if rows == 0 || cols == 0 {
            out.fill(0.0);
            return;
        }

        let row = |index: usize| -> f32 {
            let data = &weight.data[index * cols..(index + 1) * cols];
            let mut sum = 0.0f32;
            let mut start = 0usize;
            while start < cols {
                let end = (start + self.tile).min(cols);
                let mut block = 0.0f32;
                for offset in start..end {
                    block += data[offset] * input.get(offset).copied().unwrap_or(0.0);
                }
                sum += block;
                start = end;
            }
            sum
        };

        if self.threads > 1 && rows * cols > 4_096 {
            let rows_out = rows.min(out.len());
            out[..rows_out].par_iter_mut().enumerate().for_each(|(index, slot)| {
                *slot = row(index);
            });
            for slot in out.iter_mut().skip(rows_out) {
                *slot = 0.0;
            }
        } else {
            for (index, slot) in out.iter_mut().enumerate() {
                *slot = if index < rows { row(index) } else { 0.0 };
            }
        }
    }
}

pub struct StepRequest<'a> {
    pub graph: &'a ModelGraph,
    pub weights: &'a WeightStore,
    pub session: &'a mut ExecutionSession,
    pub tokens: &'a [usize],
}

/// Device discovery, plan lowering and kernel dispatch. Deliberately synchronous:
/// the UI owns the async boundary, the engine owns the plan.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &str;
    fn caps(&self) -> &DeviceCaps;
    fn plan(&self) -> &ExecutionPlan;
    fn step(
        &self,
        request: StepRequest<'_>,
        on_step: &mut dyn FnMut(&TokenStep),
    ) -> Result<PromptRun, EngineError>;
}

pub struct CpuBackend {
    profile: DeviceProfile,
    plan: ExecutionPlan,
    kernels: CpuKernels,
}

impl CpuBackend {
    pub fn new(profile: DeviceProfile, graph: &ModelGraph) -> Result<Self, EngineError> {
        graph.validate()?;
        let plan = ExecutionPlan::lower(&profile, graph, false);
        let kernels = CpuKernels::from_profile(&profile);
        Ok(CpuBackend {
            profile,
            plan,
            kernels,
        })
    }

    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn caps(&self) -> &DeviceCaps {
        &self.profile.caps
    }

    fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    fn step(
        &self,
        request: StepRequest<'_>,
        on_step: &mut dyn FnMut(&TokenStep),
    ) -> Result<PromptRun, EngineError> {
        exec::run_tokens(
            request.graph,
            request.weights,
            &self.kernels,
            request.session,
            request.tokens,
            on_step,
        )
    }
}

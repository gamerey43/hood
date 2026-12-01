use wsp_backend::device::DeviceProfile;
use wsp_backend::exec::{run_tokens, Kernels};
use wsp_backend::{
    CpuBackend, CpuKernels, ReferenceKernels, StepRequest, ComputeBackend,
};
use wsp_core::{ExecutionSession, ModelManifest, WeightStore, synthetic};

fn demo() -> (ModelManifest, WeightStore) {
    let manifest = ModelManifest::kitchen().expect("manifest");
    let store = synthetic::build(&manifest).expect("weights");
    (manifest, store)
}

fn run_with(kernels: &dyn Kernels, weights: &WeightStore, manifest: &ModelManifest, prompt: &[usize]) -> wsp_backend::PromptRun {
    let mut session = ExecutionSession::new();
    run_tokens(
        &manifest.graph,
        weights,
        kernels,
        &mut session,
        prompt,
        &mut |_| {},
    )
    .expect("prompt runs")
}

fn assert_close(left: &[f32], right: &[f32], tolerance: f32, label: &str) {
    assert_eq!(left.len(), right.len(), "{label}: length differs");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tolerance,
            "{label}: logit {index} differs by {} ({a} vs {b})",
            (a - b).abs()
        );
    }
}

#[test]
fn single_thread_tiled_matches_reference() {
    let (manifest, weights) = demo();
    let prompt = [1usize, 2, 3, 4];
    let oracle = run_with(&ReferenceKernels, &weights, &manifest, &prompt);
    let tiled = run_with(&CpuKernels::new(8, 1), &weights, &manifest, &prompt);
    assert_eq!(oracle.tokens, tiled.tokens);
    assert_close(&oracle.logits, &tiled.logits, 1e-5, "tiled");
}

#[test]
fn block_size_does_not_change_results() {
    let (manifest, weights) = demo();
    let prompt = [11usize, 0, 4];
    let small = run_with(&CpuKernels::new(3, 1), &weights, &manifest, &prompt);
    let large = run_with(&CpuKernels::new(128, 1), &weights, &manifest, &prompt);
    assert_eq!(small.tokens, large.tokens);
    assert_close(&small.logits, &large.logits, 1e-5, "tile parity");
}

#[test]
fn threaded_execution_matches_single_thread() {
    let (manifest, weights) = demo();
    let prompt = [5usize, 1, 2, 3, 6];
    let single = run_with(&CpuKernels::new(64, 1), &weights, &manifest, &prompt);
    let multi = run_with(&CpuKernels::new(64, 4), &weights, &manifest, &prompt);
    assert_eq!(single.tokens, multi.tokens);
    assert_close(&single.logits, &multi.logits, 1e-4, "thread parity");
}

#[test]
fn cpu_backend_matches_reference_through_the_trait() {
    let (manifest, weights) = demo();
    let profile = DeviceProfile::detect(false);
    let backend = CpuBackend::new(profile, &manifest.graph).expect("cpu backend");
    let mut session = ExecutionSession::new();
    let oracle = run_with(&ReferenceKernels, &weights, &manifest, &[2usize, 7, 8]);
    let run = backend
        .step(
            StepRequest {
                graph: &manifest.graph,
                weights: &weights,
                session: &mut session,
                tokens: &[2, 7, 8],
            },
            &mut |_| {},
        )
        .expect("backend step");
    assert_eq!(oracle.tokens, run.tokens);
    assert_close(&oracle.logits, &run.logits, 1e-4, "backend parity");
    assert!(run.table_hits + run.table_misses > 0);
}

#[test]
fn plan_covers_every_node_and_reports_strategy() {
    let (manifest, _) = demo();
    let profile = DeviceProfile::detect(false);
    let backend = CpuBackend::new(profile, &manifest.graph).expect("cpu backend");
    let plan = backend.plan();
    assert_eq!(plan.nodes.len(), manifest.graph.nodes.len());
    assert_eq!(plan.backend, "cpu");
    assert!(plan.threads >= 1);
    assert!(!plan.notes.is_empty());
    for node in &manifest.graph.nodes {
        assert!(
            plan.nodes.iter().any(|planned| planned.id == node.id),
            "node {} missing from plan",
            node.id
        );
    }
}

#[test]
fn recurrent_state_advances_between_calls() {
    let (manifest, weights) = demo();
    let kernels = CpuKernels::new(64, 1);
    let mut session = ExecutionSession::new();
    let first = run_tokens(
        &manifest.graph,
        &weights,
        &kernels,
        &mut session,
        &[1, 2, 3],
        &mut |_| {},
    )
    .expect("first prompt");
    let state_after_first = session.state_dim("cell").unwrap_or(0);
    let second = run_tokens(
        &manifest.graph,
        &weights,
        &kernels,
        &mut session,
        &[3],
        &mut |_| {},
    )
    .expect("second prompt");
    assert!(state_after_first > 0, "recurrent state must exist");
    assert_eq!(session.steps, first.steps + second.steps);
    assert_ne!(
        first.logits, second.logits,
        "carrying state must change the next logits"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_matches_cpu_when_an_adapter_exists() {
    use wsp_backend::gpu::GpuBackend;

    let (manifest, weights) = demo();
    let cpu_plan = run_with(&CpuKernels::new(64, 1), &weights, &manifest, &[1, 2, 3]);
    match GpuBackend::new(&manifest.graph, true) {
        Ok(backend) => {
            let mut session = ExecutionSession::new();
            let gpu = backend
                .step(
                    StepRequest {
                        graph: &manifest.graph,
                        weights: &weights,
                        session: &mut session,
                        tokens: &[1, 2, 3],
                    },
                    &mut |_| {},
                )
                .expect("gpu step");
            assert_eq!(cpu_plan.tokens, gpu.tokens);
            assert_close(&cpu_plan.logits, &gpu.logits, 1e-4, "gpu parity");
        }
        Err(error) => {
            eprintln!("GPU parity skipped: no usable adapter ({error}). This is not a pass.");
        }
    }
}

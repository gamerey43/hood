use std::time::{SystemTime, UNIX_EPOCH};

use wsp_core::shape::SliceSpec;
use wsp_core::types::{PatchOp, WeightAddr};
use wsp_runtime::{BackendChoice, Engine};

fn engine() -> Engine {
    Engine::kitchen(BackendChoice::cpu()).expect("engine loads")
}

fn bias_delta(values: Vec<f32>) -> PatchOp {
    PatchOp::SetSlice {
        addr: WeightAddr::full("out", "b"),
        values,
    }
}

#[test]
fn load_calibrates_probes_and_reports_state() {
    let engine = engine();
    let state = engine.state();
    assert_eq!(state.model.name, "kitchen-lean");
    assert_eq!(state.version, 1);
    assert_eq!(state.backend.name, "cpu");
    assert!(state.tensor_count >= 10);
    assert_eq!(state.table_count, 1);
    assert_eq!(state.active_hooks, 1);
    assert!(!state.plan.nodes.is_empty());
    assert!(state.last_eval.is_none());
    assert!(!state.lineage.is_empty());
}

#[test]
fn inference_is_deterministic_and_carries_no_kv_cache() {
    let mut engine = engine();
    let first = engine.infer(&[1, 2, 3]).expect("first run");
    let second = engine.infer(&[1, 2, 3]).expect("second run");
    assert_eq!(first.tokens, second.tokens);
    assert_eq!(first.logits, second.logits);
    assert_eq!(first.tokens.len(), 3);
    assert!(first.latency_ms > 0.0);
}

#[test]
fn small_tensor_edit_commits_and_bumps_version() {
    let mut engine = engine();
    let before = engine.version();
    let outcome = engine
        .apply(vec![PatchOp::AddDelta {
            addr: WeightAddr::full("out", "b"),
            delta: vec![0.001; 12],
            scale: 1.0,
        }])
        .expect("apply");
    assert!(outcome.committed, "reason: {:?}", outcome.reason);
    assert_eq!(outcome.gate, "drift");
    assert!(outcome.safety.ok);
    assert_eq!(outcome.version, before + 1);
    assert!(outcome.eval.as_ref().map(|eval| eval.passed).unwrap_or(false));
    assert_eq!(engine.version(), before + 1);
    assert_eq!(engine.lineage().len(), 2);
}

#[test]
fn large_tensor_edit_is_rejected_and_leaves_state_untouched() {
    let mut engine = engine();
    let before = engine.version();
    let outcome = engine
        .apply(vec![bias_delta(vec![4.0; 12])])
        .expect("apply returns an outcome");
    assert!(!outcome.committed);
    assert!(outcome.rolled_back);
    assert!(outcome.safety.ok, "safety passes; the eval gate is what rejects");
    let reason = outcome.reason.expect("rejection reason");
    assert!(reason.contains("eval gate"), "reason: {reason}");
    assert_eq!(engine.version(), before);
    let eval = outcome.eval.expect("eval report present");
    assert!(!eval.regressions.is_empty());
    assert!(eval.probes.iter().any(|probe| !probe.passed));
}

#[test]
fn non_finite_edits_fail_before_evaluation() {
    let mut engine = engine();
    let before = engine.version();
    let error = engine
        .apply(vec![bias_delta(vec![f32::NAN; 12])])
        .expect_err("NaN edit must fail");
    assert!(matches!(
        error,
        wsp_core::EngineError::NonFiniteValues { .. }
    ));
    assert_eq!(engine.version(), before);
}

#[test]
fn runaway_norms_are_blocked_by_the_safety_guard() {
    let mut engine = engine();
    let before = engine.version();
    let outcome = engine
        .apply(vec![PatchOp::SetSlice {
            addr: WeightAddr::full("out", "w"),
            values: vec![60.0; 12 * 16],
        }])
        .expect("apply");
    assert!(!outcome.committed);
    assert!(!outcome.safety.ok);
    assert!(outcome.eval.is_none(), "safety failure short-circuits the gate");
    assert_eq!(engine.version(), before);
}

#[test]
fn hook_toggles_use_the_health_gate_and_can_be_undone() {
    let mut engine = engine();
    let before = engine.state();
    let outcome = engine
        .toggle_hook("normalize-out", true)
        .expect("toggle returns an outcome");
    assert!(outcome.committed, "reason: {:?}", outcome.reason);
    assert_eq!(outcome.gate, "health");
    assert!(outcome.safety.ok);
    let after = engine.state();
    assert_eq!(after.active_hooks, before.active_hooks + 1);
    let drift = outcome.probes.first().map(|probe| probe.max_delta).unwrap_or(0.0);
    assert!(drift > 0.0, "toggling a guard must move the probes");

    let rollback = engine.undo().expect("undo");
    assert_eq!(rollback.version, before.version);
    assert_eq!(engine.state().active_hooks, before.active_hooks);
}

#[test]
fn table_upsert_changes_behaviour_and_is_committed() {
    let mut engine = engine();
    let before = engine.infer(&[3]).expect("baseline run");
    let outcome = engine
        .apply(vec![PatchOp::UpsertEntry {
            table: "recall".to_string(),
            key: vec![3u8],
            value: vec![0.9; 16],
        }])
        .expect("upsert");
    assert!(outcome.committed, "reason: {:?}", outcome.reason);
    assert_eq!(outcome.gate, "health");
    if let Some(probes) = outcome.eval.as_ref().map(|eval| eval.probes.clone()) {
        assert!(probes.iter().any(|probe| probe.max_delta > 0.0));
    }
    let after = engine.infer(&[3]).expect("after run");
    assert_ne!(before.logits, after.logits);
    let state = engine.state();
    let table = state.tables.iter().find(|t| t.name == "recall").unwrap();
    assert!(table.entries.iter().any(|entry| entry.key == "03"));
}

#[test]
fn undo_restores_outputs_and_version() {
    let mut engine = engine();
    let before = engine.infer(&[5, 6]).expect("baseline");
    let version = engine.version();
    engine
        .apply(vec![PatchOp::AddDelta {
            addr: WeightAddr::full("cell", "decay"),
            delta: vec![0.002; 16],
            scale: 1.0,
        }])
        .expect("apply");
    let edited = engine.infer(&[5, 6]).expect("edited");
    assert_ne!(before.logits, edited.logits);

    let rollback = engine.undo().expect("undo");
    assert_eq!(rollback.version, version);
    let restored = engine.infer(&[5, 6]).expect("restored");
    assert_eq!(before.logits, restored.logits);
}

#[test]
fn rollback_without_history_is_a_reported_error() {
    let mut engine = engine();
    let error = engine.undo().expect_err("nothing to undo");
    match error {
        wsp_core::EngineError::RollbackFailed(message) => {
            assert!(message.contains("no committed edit"));
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn tensor_reads_respect_bounds() {
    let engine = engine();
    let values = engine.tensor_values("out", "w", 0, 4).expect("read");
    assert_eq!(values.len(), 4);
    assert!(engine.tensor_values("out", "w", 0, 10_000).is_err());
    assert!(engine.tensor_values("out", "missing", 0, 1).is_err());
}

#[test]
fn checkpoint_round_trip_restores_weights_and_probes() {
    let mut engine = engine();
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("hood-checkpoint-{unique}"));
    engine.set_checkpoint_dir(dir.clone());

    let baseline = engine.infer(&[1, 2, 3]).expect("baseline");
    engine
        .apply(vec![PatchOp::AddDelta {
            addr: WeightAddr::full("out", "b"),
            delta: vec![0.001; 12],
            scale: 1.0,
        }])
        .expect("apply");
    let edited = engine.infer(&[1, 2, 3]).expect("edited");
    assert_ne!(baseline.logits, edited.logits);

    let saved = engine.save_checkpoint().expect("save");
    assert!(saved.join("weights.bin").exists());
    assert!(saved.join("index.json").exists());

    let version = engine.version();
    engine
        .apply(vec![PatchOp::AddDelta {
            addr: WeightAddr::full("out", "b"),
            delta: vec![0.001; 12],
            scale: 1.0,
        }])
        .expect("second apply");

    let restored_version = engine.restore_checkpoint(&saved).expect("restore");
    assert_eq!(restored_version, version);
    let restored = engine.infer(&[1, 2, 3]).expect("restored run");
    assert_eq!(edited.logits, restored.logits);
    assert!(engine.undo().is_ok(), "restore leaves an undo point");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn slice_edit_respects_shape_and_versions() {
    let mut engine = engine();
    let addr = WeightAddr::full("out", "b").with_slice(SliceSpec::Range {
        start: 0,
        end: 2,
    });
    let error = engine
        .apply(vec![PatchOp::SetSlice {
            addr: addr.clone(),
            values: vec![0.0; 5],
        }])
        .expect_err("wrong width");
    assert!(matches!(
        error,
        wsp_core::EngineError::ShapeMismatch { .. }
    ));

    let stale = WeightAddr::full("out", "b").pinned(42);
    let error = engine
        .apply(vec![PatchOp::SetSlice {
            addr: stale,
            values: vec![0.0; 12],
        }])
        .expect_err("stale version");
    assert!(matches!(
        error,
        wsp_core::EngineError::VersionConflict { .. }
    ));
}

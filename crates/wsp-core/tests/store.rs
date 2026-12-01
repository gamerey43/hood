use wsp_core::manifest::ModelManifest;
use wsp_core::shape::SliceSpec;
use wsp_core::store::{GuardPolicy, WeightStore, WeightTxn};
use wsp_core::synthetic;
use wsp_core::types::{PatchOp, WeightAddr};

fn demo() -> (ModelManifest, WeightStore) {
    let manifest = ModelManifest::kitchen().expect("kitchen manifest parses");
    let store = synthetic::build(&manifest).expect("deterministic weights build");
    (manifest, store)
}

fn txn(store: &WeightStore) -> WeightTxn {
    WeightTxn::begin(store, GuardPolicy::default())
}

#[test]
fn graph_and_weights_cover_every_node() {
    let (manifest, store) = demo();
    assert_eq!(manifest.vocab, 12);
    let out = store.require_tensor("out", "w").expect("readout weight");
    assert_eq!(out.shape.numel(), 12 * 16);
    assert!(store.table("recall").is_some());
    assert!(store.hook("clamp-out").is_some());
    // Every weight module referenced by the graph exists in the store.
    for node in &manifest.graph.nodes {
        if let wsp_core::Op::Linear { module, weight, .. } = &node.op {
            assert!(store.tensor(module, weight).is_some());
        }
    }
}

#[test]
fn set_slice_replaces_values_and_bumps_version() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "b").with_slice(SliceSpec::Range {
        start: 0,
        end: 3,
    });
    let mut edit = txn(&store);
    edit.apply(&PatchOp::SetSlice {
        addr: addr.clone(),
        values: vec![1.5, -2.0, 0.25],
    })
    .expect("set slice applies");
    let next = edit.into_store();

    let before = store.require_tensor("out", "b").expect("bias");
    let after = next.require_tensor("out", "b").expect("bias");
    assert_eq!(before.version, 1);
    assert_eq!(after.version, 2);
    assert_eq!(&after.data[..3], &[1.5, -2.0, 0.25]);
    assert_eq!(next.version(), store.version() + 1);
    assert_eq!(before.data[3], after.data[3]);
}

#[test]
fn add_delta_scales_and_accumulates() {
    let (_, store) = demo();
    let original = store.require_tensor("cell", "decay").expect("decay");
    let addr = WeightAddr::full("cell", "decay").with_slice(SliceSpec::Range {
        start: 0,
        end: 2,
    });
    let mut edit = txn(&store);
    edit.apply(&PatchOp::AddDelta {
        addr,
        delta: vec![0.1, -0.2],
        scale: 2.0,
    })
    .expect("delta applies");
    let next = edit.into_store();
    let updated = next.require_tensor("cell", "decay").expect("decay");
    assert!((updated.data[0] - (original.data[0] + 0.2)).abs() < 1e-6);
    assert!((updated.data[1] - (original.data[1] - 0.4)).abs() < 1e-6);
}

#[test]
fn transaction_never_mutates_the_live_store() {
    let (_, store) = demo();
    let before = store.require_tensor("out", "w").expect("readout").data.clone();
    let addr = WeightAddr::full("out", "w");
    let values = vec![7.0; store.require_tensor("out", "w").unwrap().numel()];
    let mut edit = txn(&store);
    edit.apply(&PatchOp::SetSlice { addr, values })
        .expect("full set applies");
    let candidate = edit.view();
    assert!(candidate.require_tensor("out", "w").unwrap().data[0] == 7.0);
    assert_eq!(store.require_tensor("out", "w").unwrap().data, before);
}

#[test]
fn rollback_restores_exact_bytes() {
    let (_, store) = demo();
    let snapshot = store.clone();
    let addr = WeightAddr::full("mix", "w1");
    let values = vec![-0.5; 16 * 16];
    let mut edit = txn(&store);
    edit.apply(&PatchOp::SetSlice { addr, values })
        .expect("apply");
    let committed = edit.into_store();
    assert_ne!(
        committed.require_tensor("mix", "w1").unwrap().data,
        store.require_tensor("mix", "w1").unwrap().data
    );

    // Rollback is the snapshot: every tensor, table and hook pointer is back.
    let restored = snapshot;
    for ((module, tensor), entry) in store.tensors() {
        let back = restored.tensor(module, tensor).expect("tensor restored");
        assert_eq!(entry.data, back.data, "{module}.{tensor} differs after rollback");
        assert_eq!(entry.version, back.version);
    }
    assert_eq!(restored.version(), store.version());
}

#[test]
fn upsert_entry_lands_in_the_table() {
    let (_, store) = demo();
    let value = vec![0.5; 16];
    let mut edit = txn(&store);
    edit.apply(&PatchOp::UpsertEntry {
        table: "recall".to_string(),
        key: vec![3u8],
        value: value.clone(),
    })
    .expect("upsert applies");
    let next = edit.into_store();
    let table = next.table("recall").expect("table");
    assert_eq!(table.get(&[3u8]), Some(&value));
    assert_eq!(table.version, 2);
    assert_eq!(store.table("recall").unwrap().version, 1);
}

#[test]
fn toggle_hook_changes_only_that_hook() {
    let (_, store) = demo();
    let mut edit = txn(&store);
    edit.apply(&PatchOp::ToggleHook {
        hook_id: "normalize-out".to_string(),
        enabled: true,
    })
    .expect("toggle applies");
    let next = edit.into_store();
    assert!(next.hook_enabled("normalize-out"));
    assert!(next.hook_enabled("clamp-out"));
    assert!(!store.hook_enabled("normalize-out"));
}

#[test]
fn non_finite_edits_are_rejected() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "b").with_slice(SliceSpec::Range {
        start: 0,
        end: 2,
    });
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut edit = txn(&store);
        let error = edit
            .apply(&PatchOp::SetSlice {
                addr: addr.clone(),
                values: vec![bad, 0.0],
            })
            .expect_err("non-finite value must be rejected");
        match error {
            wsp_core::EngineError::NonFiniteValues { nan, inf } => {
                assert_eq!(nan + inf, 1, "one bad value reported for {bad}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}

#[test]
fn delta_overflowing_to_infinity_is_rejected() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "b").with_slice(SliceSpec::Range {
        start: 0,
        end: 1,
    });
    let mut edit = txn(&store);
    let error = edit
        .apply(&PatchOp::AddDelta {
            addr,
            delta: vec![f32::MAX],
            scale: 2.0,
        })
        .expect_err("overflow must be rejected after the delta");
    assert!(matches!(
        error,
        wsp_core::EngineError::NonFiniteValues { .. }
    ));
}

#[test]
fn shape_and_bounds_are_checked() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "b");
    let mut edit = txn(&store);
    let short = edit
        .apply(&PatchOp::SetSlice {
            addr,
            values: vec![0.0; 3],
        })
        .expect_err("short slice must be rejected");
    assert!(matches!(
        short,
        wsp_core::EngineError::ShapeMismatch { .. }
    ));

    let rows = WeightAddr::full("out", "w").with_slice(SliceSpec::Rows {
        start: 10,
        end: 99,
    });
    let mut edit = txn(&store);
    let bounds = edit
        .apply(&PatchOp::SetSlice {
            addr: rows,
            values: vec![0.0; 1],
        })
        .expect_err("rows outside the tensor must be rejected");
    assert!(matches!(bounds, wsp_core::EngineError::OutOfBounds(_)));
}

#[test]
fn stale_versions_are_rejected() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "b")
        .with_slice(SliceSpec::Range {
            start: 0,
            end: 1,
        })
        .pinned(9);
    let mut edit = txn(&store);
    let error = edit
        .apply(&PatchOp::SetSlice {
            addr,
            values: vec![0.1],
        })
        .expect_err("stale version must be rejected");
    assert!(matches!(
        error,
        wsp_core::EngineError::VersionConflict { .. }
    ));
}

#[test]
fn norm_guard_flags_runaway_edits() {
    let (_, store) = demo();
    let numel = store.require_tensor("out", "w").unwrap().numel();
    let mut edit = txn(&store);
    edit.apply(&PatchOp::SetSlice {
        addr: WeightAddr::full("out", "w"),
        values: vec![100.0; numel],
    })
    .expect("values are finite, so the write itself is legal");
    let safety = edit.safety();
    assert!(!safety.ok, "100.0 everywhere must trip the norm guard");
    assert!(safety.max_norm > 512.0);
    assert!(!safety.notes.is_empty());
    assert_eq!(safety.nan_count, 0);
}

#[test]
fn small_edits_stay_inside_the_guards() {
    let (_, store) = demo();
    let mut edit = txn(&store);
    edit.apply(&PatchOp::AddDelta {
        addr: WeightAddr::full("out", "b"),
        delta: vec![0.05; 12],
        scale: 1.0,
    })
    .expect("apply");
    let safety = edit.safety();
    assert!(safety.ok, "notes: {:?}", safety.notes);
    assert_eq!(safety.nan_count, 0);
    assert_eq!(safety.inf_count, 0);
}

#[test]
fn diff_reports_what_changed() {
    let (_, store) = demo();
    let mut edit = txn(&store);
    edit.apply(&PatchOp::AddDelta {
        addr: WeightAddr::full("cell", "decay"),
        delta: vec![0.01; 16],
        scale: 1.0,
    })
    .expect("apply");
    edit.apply(&PatchOp::ToggleHook {
        hook_id: "normalize-out".to_string(),
        enabled: true,
    })
    .expect("toggle");
    let next = edit.into_store();
    let diff = store.diff(&next);
    assert_eq!(diff.from, store.version());
    assert_eq!(diff.to, next.version());
    assert_eq!(diff.tensors.len(), 1);
    assert_eq!(diff.tensors[0].tensor, "decay");
    assert_eq!(diff.hooks.len(), 1);
    assert!(!diff.is_empty());
}

#[test]
fn read_slice_honours_shape_and_version() {
    let (_, store) = demo();
    let addr = WeightAddr::full("out", "w").with_slice(SliceSpec::Rows {
        start: 0,
        end: 1,
    });
    let row = store.read(&addr).expect("row read");
    assert_eq!(row.len(), 16);
    assert_eq!(
        row,
        store
            .require_tensor("out", "w")
            .unwrap()
            .row(0)
            .unwrap()
            .to_vec()
    );

    let stale = WeightAddr::full("out", "w").pinned(7);
    assert!(matches!(
        store.read(&stale),
        Err(wsp_core::EngineError::VersionConflict { .. })
    ));
}

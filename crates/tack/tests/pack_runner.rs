mod common;

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use common::*;
use tack::pack_runner::{
    bind_pack, prepare_decide, prepare_pack, read_pack_dir, read_pack_file, run_decide, run_pack,
    strict_controls, BackendIdentity, PackRegistry,
};
use tack_core::{BowlineSignal, DecisionPackV1, DecisionStatus, Request, UncertainReason};

fn identity(model: &str, fit: Option<&str>) -> BackendIdentity {
    BackendIdentity {
        model_identity_sha256: model.into(),
        calibration_fit_sha256: fit.map(Into::into),
        device: "cpu".into(),
        precision: "f32".into(),
    }
}

fn status(outcome: &tack::pack_runner::PackOutcome, id: &str) -> DecisionStatus {
    outcome.decisions[id].status.clone()
}

#[test]
fn reference_pack_file_validates_and_binds_as_uncalibrated() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs");
    let pack = read_pack_file(&root.join("triage-ci-v1.json")).unwrap();
    let loaded = bind_pack(pack, &identity(MODEL, Some(FIT))).unwrap();
    assert_eq!(loaded.pack_sha256().len(), 64);
    assert_eq!(loaded.pack_sha256(), loaded.pack().digest().unwrap());
    // No pinned fit: the pack never claims calibration, even on a fitted backend.
    assert!(!loaded.calibrated());
    let packs = read_pack_dir(&root).unwrap();
    assert!(packs.iter().any(|pack| pack.pack_id == "triage-ci-v1"));
}

#[test]
fn binding_rejects_mismatched_model_and_calibration_digests() {
    let bound = bind_pack(gate_pack(), &identity(MODEL, Some(FIT))).unwrap();
    assert!(bound.calibrated());
    for (backend, expected) in [
        (identity(OTHER, Some(FIT)), "model_identity_sha256"),
        (identity(MODEL, Some(OTHER)), "calibration_fit_sha256"),
        (identity(MODEL, None), "requires a calibration fit"),
    ] {
        let error = bind_pack(gate_pack(), &backend).unwrap_err();
        assert!(error.0.contains(expected), "{}", error.0);
    }
    let error = PackRegistry::bind_all(
        vec![gate_pack(), triage_pack()],
        &identity(OTHER, Some(FIT)),
    )
    .unwrap_err();
    assert!(error.0.starts_with("decision pack gate-v1:"), "{}", error.0);
}

#[test]
fn pack_files_reject_unsafe_projections_unknown_labels_and_fields() {
    let scratch = Scratch::new();
    let base: serde_json::Value = serde_json::from_str(TRIAGE_PACK_JSON).unwrap();
    let mut cases = Vec::new();
    for progress in ["write", "test-passed"] {
        let mut pack = base.clone();
        pack["bowline_signal_map"]["on_uncertain"] = serde_json::json!([progress]);
        cases.push((pack, "progress signals"));
    }
    let mut pack = base.clone();
    pack["bowline_signal_map"]["on_selected"]["flaky"] = serde_json::json!(["test-failed"]);
    cases.push((pack, "unknown question label"));
    let mut pack = base.clone();
    pack["extra"] = serde_json::json!(true);
    cases.push((pack, "invalid decision pack JSON"));
    let mut pack = base.clone();
    pack["model_identity_sha256"] = serde_json::json!("ABC");
    cases.push((pack, "model_identity_sha256"));
    let mut pack = base;
    pack["allow_uncalibrated"] = serde_json::json!(false);
    cases.push((pack, "calibration_fit_sha256"));
    for (index, (pack, expected)) in cases.into_iter().enumerate() {
        let path = scratch.path(&format!("{index}.json"));
        write(&path, &pack.to_string());
        let error = read_pack_file(&path).unwrap_err();
        assert!(error.0.contains(expected), "case {index}: {}", error.0);
    }
    let oversized = scratch.path("big.json");
    write(&oversized, &" ".repeat(tack_core::MAX_PACK_BYTES + 1));
    assert!(read_pack_file(&oversized).is_err());
}

#[test]
fn effective_controls_are_the_strict_maximum_of_fitted_pack_and_caller() {
    let stats = Arc::new(MockStats::default());
    let mut backend = MockBackend::calibrated(stats, controls(0.8, 0.1));
    let loaded = bind_pack(triage_pack(), &backend.identity).unwrap();
    let caller = BTreeMap::from([("cause".to_owned(), controls(0.7, 0.2))]);
    let outcome = run_pack(
        &mut backend,
        &loaded,
        "pick:build@0.9".into(),
        Some(&caller),
    )
    .unwrap();
    assert_eq!(outcome.controls["cause"], controls(0.8, 0.2));
    assert_eq!(
        status(&outcome, "cause"),
        DecisionStatus::Selected {
            label: "build".into()
        }
    );
    assert_eq!(
        outcome.bowline_signals,
        Some(vec![BowlineSignal::TestFailed])
    );
    assert_eq!(outcome.bowline_signal_question_id.as_deref(), Some("cause"));
    // The outcome carries the digest verified on this run.
    assert_eq!(outcome.pack_sha256, triage_pack().digest().unwrap());
    assert_eq!(
        strict_controls(&[&controls(0.1, 0.9), &controls(0.5, 0.2)]),
        controls(0.5, 0.9)
    );
}

#[test]
fn caller_controls_cannot_weaken_pack_defaults() {
    let mut backend = MockBackend::uncalibrated(Arc::new(MockStats::default()));
    let loaded = bind_pack(triage_pack(), &backend.identity).unwrap();
    let weaker = BTreeMap::from([("cause".to_owned(), controls(0.0, 0.0))]);
    let outcome = run_pack(&mut backend, &loaded, "pick:test@0.6".into(), Some(&weaker)).unwrap();
    assert_eq!(outcome.controls["cause"], controls(0.75, 0.15));
    assert_eq!(
        status(&outcome, "cause"),
        DecisionStatus::Uncertain {
            reason: UncertainReason::BelowProbability
        }
    );
    assert!(!outcome.calibrated);
}

#[test]
fn runner_downgrades_a_backend_that_ignores_controls() {
    let mut backend = MockBackend::uncalibrated(Arc::new(MockStats::default()));
    backend.ignore_controls = true;
    let loaded = bind_pack(triage_pack(), &backend.identity).unwrap();
    let outcome = run_pack(&mut backend, &loaded, "pick:build@0.6".into(), None).unwrap();
    assert_eq!(
        status(&outcome, "cause"),
        DecisionStatus::Uncertain {
            reason: UncertainReason::BelowProbability
        }
    );
    assert_eq!(
        outcome.bowline_signals,
        Some(vec![BowlineSignal::NoProgress])
    );
}

#[test]
fn uncertain_results_never_project_progress_signals() {
    let stats = Arc::new(MockStats::default());
    let mut backend = MockBackend::calibrated(stats, controls(0.5, 0.0));
    let triage = bind_pack(triage_pack(), &backend.identity).unwrap();
    let ambiguous = run_pack(&mut backend, &triage, "flaky output".into(), None).unwrap();
    assert!(matches!(
        status(&ambiguous, "cause"),
        DecisionStatus::Uncertain { .. }
    ));
    assert_eq!(
        ambiguous.bowline_signals,
        Some(vec![BowlineSignal::NoProgress])
    );

    // A pack whose confident `yes` maps to `test-passed` emits nothing when uncertain.
    let gate = bind_pack(gate_pack(), &backend.identity).unwrap();
    let confident = run_pack(&mut backend, &gate, "pick:yes@0.95".into(), None).unwrap();
    assert_eq!(
        confident.bowline_signals,
        Some(vec![BowlineSignal::TestPassed])
    );
    assert!(confident.calibrated);
    let unsure = run_pack(&mut backend, &gate, "pick:yes@0.58".into(), None).unwrap();
    assert!(matches!(
        status(&unsure, "passed"),
        DecisionStatus::Uncertain { .. }
    ));
    assert_eq!(unsure.bowline_signals, Some(vec![]));
}

#[test]
fn generic_decisions_need_controls_unless_a_fit_is_loaded() {
    let request: Request = serde_json::from_value(serde_json::json!({
        "version": 1, "state": "pick:yes@0.85",
        "questions": {"q": {"type": "yes_no", "instructions": "Ready?"}}
    }))
    .unwrap();
    let mut uncalibrated = MockBackend::uncalibrated(Arc::new(MockStats::default()));
    let error = run_decide(&mut uncalibrated, request.clone(), None).unwrap_err();
    assert!(error.0.contains("controls are required"));
    let explicit = BTreeMap::from([("q".to_owned(), controls(0.5, 0.1))]);
    let outcome = run_decide(&mut uncalibrated, request.clone(), Some(explicit)).unwrap();
    assert!(!outcome.calibrated);
    assert!(matches!(
        outcome.decisions["q"].status,
        DecisionStatus::Selected { .. }
    ));

    // Calibrated by default: the fitted floor applies without caller controls.
    let mut fitted = MockBackend::calibrated(Arc::new(MockStats::default()), controls(0.9, 0.0));
    let outcome = run_decide(&mut fitted, request, None).unwrap();
    assert!(outcome.calibrated);
    assert_eq!(outcome.controls["q"], controls(0.9, 0.0));
    assert_eq!(
        outcome.decisions["q"].status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::BelowProbability
        }
    );
}

#[test]
fn registry_rejects_duplicate_pack_ids() {
    let error = PackRegistry::bind_all(vec![triage_pack(), triage_pack()], &identity(MODEL, None))
        .unwrap_err();
    assert!(error.0.contains("duplicate"));
    let registry = PackRegistry::bind_all(
        vec![triage_pack(), gate_pack()],
        &identity(MODEL, Some(FIT)),
    )
    .unwrap();
    assert_eq!(
        registry.ids(),
        vec!["gate-v1".to_owned(), "triage-ci-v1".to_owned()]
    );
}

#[test]
fn mock_backend_loads_once_for_repeated_runs() {
    let stats = Arc::new(MockStats::default());
    let mut backend = MockBackend::uncalibrated(stats.clone());
    let loaded = bind_pack(triage_pack(), &backend.identity).unwrap();
    for _ in 0..3 {
        run_pack(&mut backend, &loaded, "pick:build@0.9".into(), None).unwrap();
    }
    assert_eq!(stats.loads.load(Ordering::SeqCst), 1);
    assert_eq!(stats.decides.load(Ordering::SeqCst), 3);
    let _: &DecisionPackV1 = loaded.pack();
}

#[test]
fn invalid_runs_fail_before_the_backend_loads() {
    let stats = Arc::new(MockStats::default());
    let backend = MockBackend::calibrated(stats.clone(), controls(0.5, 0.05));
    let loaded = bind_pack(triage_pack(), &backend.identity).unwrap();
    let unknown = BTreeMap::from([("bogus".to_owned(), controls(0.5, 0.1))]);
    assert!(prepare_pack(&backend, &loaded, "x".into(), Some(&unknown)).is_err());
    let out_of_range = BTreeMap::from([("cause".to_owned(), controls(2.0, 0.1))]);
    assert!(prepare_pack(&backend, &loaded, "x".into(), Some(&out_of_range)).is_err());
    let request: Request = serde_json::from_value(serde_json::json!({
        "version": 1, "state": "x", "questions": {}
    }))
    .unwrap();
    assert!(prepare_decide(&backend, request, None).is_err());
    assert_eq!(stats.loads.load(Ordering::SeqCst), 0);
    assert!(!tack::pack_runner::DecisionBackend::is_loaded(&backend));
}

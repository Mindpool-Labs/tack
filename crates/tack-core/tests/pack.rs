use std::collections::BTreeMap;

use tack_core::{
    BowlineSignal, ConfidenceControls, DecisionPackV1, DecisionResult, DecisionStatus,
    UncertainReason,
};

const TRIAGE_PACK_JSON: &str = include_str!("../../../packs/triage-ci-v1.json");

fn sample_decision(status: DecisionStatus) -> BTreeMap<String, DecisionResult> {
    BTreeMap::from([(
        "cause".to_owned(),
        DecisionResult {
            status,
            probabilities: BTreeMap::from([
                ("build".to_owned(), 0.8),
                ("test".to_owned(), 0.05),
                ("environment".to_owned(), 0.05),
                ("dependency-policy".to_owned(), 0.05),
                ("unclear".to_owned(), 0.05),
            ]),
            top_probability: 0.8,
            margin: 0.75,
            expected_score: None,
        },
    )])
}

#[test]
fn reference_triage_pack_validates_and_projects_fail_closed() {
    let pack =
        DecisionPackV1::from_json_str(TRIAGE_PACK_JSON).expect("reference pack must validate");
    assert_eq!(pack.pack_id, "triage-ci-v1");
    assert_eq!(pack.digest().unwrap().len(), 64);

    let selected = sample_decision(DecisionStatus::Selected {
        label: "dependency-policy".into(),
    });
    assert_eq!(
        pack.project_bowline_signals(&selected).unwrap(),
        Some(vec![BowlineSignal::CriticalError])
    );

    let uncertain = sample_decision(DecisionStatus::Uncertain {
        reason: UncertainReason::BelowMargin,
    });
    assert_eq!(
        pack.project_bowline_signals(&uncertain).unwrap(),
        Some(vec![BowlineSignal::NoProgress])
    );
}

#[test]
fn caller_controls_can_tighten_but_never_weaken_pack_defaults() {
    let pack = DecisionPackV1::from_json_str(TRIAGE_PACK_JSON).unwrap();
    let weaker = BTreeMap::from([(
        "cause".to_owned(),
        ConfidenceControls {
            minimum_top_probability: 0.0,
            minimum_margin: 0.0,
        },
    )]);
    let input = pack
        .build_decision_input(serde_json::json!({"diagnostic": "error"}), Some(&weaker))
        .unwrap();
    assert_eq!(input.controls["cause"].minimum_top_probability, 0.75);
    assert_eq!(input.controls["cause"].minimum_margin, 0.15);

    let stricter = BTreeMap::from([(
        "cause".to_owned(),
        ConfidenceControls {
            minimum_top_probability: 0.92,
            minimum_margin: 0.30,
        },
    )]);
    let input = pack
        .build_decision_input(serde_json::json!({"diagnostic": "error"}), Some(&stricter))
        .unwrap();
    assert_eq!(input.controls["cause"].minimum_top_probability, 0.92);
    assert_eq!(input.controls["cause"].minimum_margin, 0.30);
}

#[test]
fn pack_rejects_uncalibrated_without_explicit_opt_in() {
    let mut pack = DecisionPackV1::from_json_str(TRIAGE_PACK_JSON).unwrap();
    pack.allow_uncalibrated = false;
    pack.calibration_fit_sha256 = None;
    assert!(pack.validate().is_err());

    pack.calibration_fit_sha256 = Some("a".repeat(64));
    assert!(pack.validate().is_ok());
}

#[test]
fn pack_rejects_progress_signals_on_uncertain() {
    let mut pack = DecisionPackV1::from_json_str(TRIAGE_PACK_JSON).unwrap();
    pack.bowline_signal_map.as_mut().unwrap().on_uncertain = vec![BowlineSignal::Write];
    assert!(pack.validate().is_err());

    pack.bowline_signal_map.as_mut().unwrap().on_uncertain = vec![BowlineSignal::TestPassed];
    assert!(pack.validate().is_err());
}

#[test]
fn bowline_signal_serde_matches_bowline_kebab_case() {
    let json = serde_json::to_string(&vec![
        BowlineSignal::Exploration,
        BowlineSignal::Write,
        BowlineSignal::TestPassed,
        BowlineSignal::TestFailed,
        BowlineSignal::ToolError,
        BowlineSignal::NoProgress,
        BowlineSignal::CriticalError,
        BowlineSignal::ContextPressure,
    ])
    .unwrap();
    assert_eq!(
        json,
        r#"["exploration","write","test-passed","test-failed","tool-error","no-progress","critical-error","context-pressure"]"#
    );
}

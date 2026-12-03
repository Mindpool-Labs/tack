use std::collections::BTreeMap;

use tack_core::{
    BowlineSignal, ConfidenceControls, DecisionPackV1, DecisionResult, DecisionStatus,
    UncertainReason,
};

const TRIAGE_PACK_JSON: &str = include_str!("../../../packs/triage-ci-v1.json");
const STAGE_PACK_JSON: &str = include_str!("../../../packs/agent-stage-signals-v1.json");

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

fn stage_decision(
    pack: &DecisionPackV1,
    status: DecisionStatus,
) -> BTreeMap<String, DecisionResult> {
    let labels = pack.questions["stage"].labels();
    let share = 1.0 / labels.len() as f64;
    BTreeMap::from([(
        "stage".to_owned(),
        DecisionResult {
            status,
            probabilities: labels
                .iter()
                .map(|label| (label.to_string(), share))
                .collect(),
            top_probability: share,
            margin: 0.0,
            expected_score: None,
        },
    )])
}

#[test]
fn reference_agent_stage_pack_validates_and_projects_every_signal_fail_closed() {
    let pack =
        DecisionPackV1::from_json_str(STAGE_PACK_JSON).expect("reference pack must validate");
    assert_eq!(pack.pack_id, "agent-stage-signals-v1");
    assert_eq!(pack.digest().unwrap().len(), 64);
    // No model or fit is pinned yet; the pack says so explicitly.
    assert!(pack.allow_uncalibrated);
    assert_eq!(pack.model_identity_sha256, None);
    assert_eq!(pack.calibration_fit_sha256, None);

    let map = pack.bowline_signal_map.as_ref().unwrap();
    assert_eq!(map.question_id, "stage");
    let labels = pack.questions["stage"].labels();
    assert_eq!(
        labels,
        [
            "exploration",
            "write",
            "test-passed",
            "test-failed",
            "tool-error",
            "no-progress",
            "critical-error",
            "context-pressure",
            "unclear"
        ]
    );
    // Every label maps; each stage label projects exactly its own Bowline signal.
    assert_eq!(
        map.on_selected
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        labels.iter().copied().collect()
    );
    let mut reached = std::collections::BTreeSet::new();
    for label in &labels {
        let selected = stage_decision(
            &pack,
            DecisionStatus::Selected {
                label: label.to_string(),
            },
        );
        let signals = pack.project_bowline_signals(&selected).unwrap().unwrap();
        let expected = if *label == "unclear" {
            BowlineSignal::NoProgress
        } else {
            serde_json::from_value(serde_json::json!(label)).unwrap()
        };
        assert_eq!(signals, vec![expected], "{label}");
        reached.extend(signals);
    }
    assert_eq!(reached.len(), 8, "every Bowline signal is reachable");

    // Uncertain outcomes never emit a progress signal, for every reason.
    for reason in [
        UncertainReason::BelowProbability,
        UncertainReason::BelowMargin,
        UncertainReason::CallerAbstained,
        UncertainReason::TiedTopLabels,
    ] {
        let uncertain = stage_decision(&pack, DecisionStatus::Uncertain { reason });
        let signals = pack.project_bowline_signals(&uncertain).unwrap().unwrap();
        assert_eq!(signals, vec![BowlineSignal::NoProgress]);
        assert!(signals.iter().all(|signal| !signal.is_progress_signal()));
    }
}

#[test]
fn agent_stage_pack_gives_security_refusals_only_to_critical_error() {
    let pack: serde_json::Value = serde_json::from_str(STAGE_PACK_JSON).unwrap();
    let description = |id: &str| {
        pack["questions"]["stage"]["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|option| option["id"] == id)
            .unwrap()["description"]
            .as_str()
            .unwrap()
            .to_lowercase()
    };
    let tool_error = description("tool-error");
    let critical_error = description("critical-error");
    for term in ["security", "policy", "permission", "sandbox"] {
        assert!(!tool_error.contains(term), "tool-error mentions {term}");
        assert!(critical_error.contains(term), "critical-error omits {term}");
    }
    for term in ["missing binary", "network", "timeout", "prerequisite"] {
        assert!(tool_error.contains(term), "tool-error omits {term}");
    }
}

#[test]
fn agent_stage_pack_controls_are_floors_and_unsafe_edits_are_rejected() {
    let pack = DecisionPackV1::from_json_str(STAGE_PACK_JSON).unwrap();
    let weaker = BTreeMap::from([("stage".to_owned(), ConfidenceControls::default())]);
    let input = pack
        .build_decision_input(serde_json::json!({"step": "ran cargo test"}), Some(&weaker))
        .unwrap();
    assert_eq!(input.controls["stage"].minimum_top_probability, 0.8);
    assert_eq!(input.controls["stage"].minimum_margin, 0.2);

    for unsafe_signal in [BowlineSignal::Write, BowlineSignal::TestPassed] {
        let mut changed = pack.clone();
        changed.bowline_signal_map.as_mut().unwrap().on_uncertain = vec![unsafe_signal];
        assert!(changed.validate().is_err());
    }
    let mut unknown = pack.clone();
    unknown
        .bowline_signal_map
        .as_mut()
        .unwrap()
        .on_selected
        .insert("deploy".into(), vec![BowlineSignal::Write]);
    assert!(unknown.validate().is_err());
    let mut uncalibrated = pack;
    uncalibrated.allow_uncalibrated = false;
    assert!(uncalibrated.validate().is_err());
}

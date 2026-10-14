use tack_core::{
    decide, development_confidence_support, Answer, Case, ConfidenceControls, DecisionStatus,
    Prediction, Split, ThresholdRequirements,
};

fn fixture(index: usize, probability: f64, public: bool) -> (Case, Prediction) {
    let case: Case = serde_json::from_value(serde_json::json!({
        "id": format!("case-{index}"), "family": format!("family-{index}"),
        "split": "development",
        "source": {"kind": if public {"public"} else {"synthetic"}, "dataset": if public {"public-fixture"} else {"synthetic-fixture"},
            "revision": "v1", "license": "Apache-2.0", "url": "local:fixture"},
        "request": {"version": 1, "state": format!("state {index}"), "questions": {
            "q": {"type": "yes_no", "instructions": "Is it true?"}}},
        "targets": {"q": {"yes": 1.0, "no": 0.0}}
    })).unwrap();
    let prediction = Prediction {
        case_id: case.id.clone(),
        answers: [(
            "q".into(),
            Answer {
                probabilities: [
                    ("yes".into(), probability),
                    ("no".into(), 1.0 - probability),
                ]
                .into(),
                abstained: false,
            },
        )]
        .into(),
    };
    (case, prediction)
}

#[test]
fn development_support_matches_exhaustive_runtime_decisions_and_binds_inputs() {
    let (cases, predictions): (Vec<_>, Vec<_>) = [0.9, 0.8, 0.7, 0.6, 0.49]
        .into_iter()
        .enumerate()
        .map(|(i, p)| fixture(i, p, true))
        .unzip();
    let requirements = ThresholdRequirements::default();
    let result = development_confidence_support(&cases, &predictions, &requirements).unwrap();
    assert!(result.feasible);
    assert!(!result.calibrated && !result.quality_accepted);
    assert_eq!(result.split, Split::Development);
    let group = &result.modes["yes_no"].groups[0];
    assert_eq!((group.selected, group.correct), (Some(4), Some(4)));
    assert_eq!(group.coverage, Some(0.8));
    let mut coordinates = vec![(0.0, 0.0)];
    let mut probabilities = vec![0.0];
    let mut margins = vec![0.0];
    for (case, prediction) in cases.iter().zip(&predictions) {
        let decision = decide(
            &case.request.questions["q"],
            &prediction.answers["q"],
            &ConfidenceControls::default(),
        )
        .unwrap();
        probabilities.push(decision.top_probability);
        margins.push(decision.margin);
    }
    for p in probabilities {
        for m in &margins {
            coordinates.push((p, *m));
        }
    }
    let mut best = 0;
    for (p, m) in coordinates {
        let controls = ConfidenceControls {
            minimum_top_probability: p,
            minimum_margin: m,
        };
        let mut selected = 0;
        let mut correct = 0;
        for (case, prediction) in cases.iter().zip(&predictions) {
            if let DecisionStatus::Selected { label } = decide(
                &case.request.questions["q"],
                &prediction.answers["q"],
                &controls,
            )
            .unwrap()
            .status
            {
                selected += 1;
                correct += usize::from(label == "yes");
            }
        }
        if selected > 0
            && correct as f64 / selected as f64 >= 0.95
            && selected as f64 / cases.len() as f64 >= 0.8
        {
            best = best.max(selected);
        }
    }
    assert_eq!(group.selected, Some(best));
    let before = result.digests.predictions_sha256;
    let mut changed = predictions.clone();
    changed[0].answers.get_mut("q").unwrap().probabilities =
        [("yes".into(), 0.95), ("no".into(), 0.05)].into();
    assert_ne!(
        before,
        development_confidence_support(&cases, &changed, &requirements)
            .unwrap()
            .digests
            .predictions_sha256
    );
}

#[test]
fn ties_abstention_soft_targets_and_source_groups_are_not_hidden() {
    let (mut cases, mut predictions): (Vec<_>, Vec<_>) =
        (0..5).map(|i| fixture(i, 0.9, true)).unzip();
    let (case, prediction) = fixture(5, 0.1, false);
    cases.push(case);
    predictions.push(prediction);
    assert!(
        !development_confidence_support(&cases, &predictions, &ThresholdRequirements::default())
            .unwrap()
            .feasible
    );
    cases.pop();
    predictions.pop();
    predictions[0].answers.get_mut("q").unwrap().probabilities =
        [("yes".into(), 0.5), ("no".into(), 0.5)].into();
    predictions[1].answers.get_mut("q").unwrap().abstained = true;
    let result =
        development_confidence_support(&cases, &predictions, &ThresholdRequirements::default())
            .unwrap();
    assert!(!result.feasible);
    cases[1]
        .targets
        .insert("q".into(), [("yes".into(), 0.6), ("no".into(), 0.4)].into());
    let result = development_confidence_support(
        &cases,
        &predictions,
        &ThresholdRequirements {
            minimum_coverage: 0.75,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result.feasible);
    let group = &result.modes["yes_no"].groups[0];
    assert_eq!(
        (
            group.hard_targets,
            group.soft_targets,
            group.hard_target_families
        ),
        (4, 1, 4)
    );
    assert_eq!(group.selected, Some(3));
}

#[test]
fn rejects_other_splits_empty_inputs_and_invalid_predictions() {
    let (mut case, mut prediction) = fixture(0, 0.9, true);
    for split in [Split::Train, Split::Calibration, Split::Test] {
        case.split = split;
        assert!(development_confidence_support(
            &[case.clone()],
            &[prediction.clone()],
            &ThresholdRequirements::default()
        )
        .is_err());
    }
    case.split = Split::Development;
    prediction
        .answers
        .get_mut("q")
        .unwrap()
        .probabilities
        .remove("yes");
    assert!(development_confidence_support(
        &[case],
        &[prediction],
        &ThresholdRequirements::default()
    )
    .is_err());
    assert!(development_confidence_support(&[], &[], &ThresholdRequirements::default()).is_err());
}

#[test]
fn development_search_keeps_the_existing_work_limit() {
    let (cases, predictions): (Vec<_>, Vec<_>) = (0..2000)
        .map(|i| fixture(i, 0.5 + (i + 1) as f64 / 4002.0, true))
        .unzip();
    let error =
        development_confidence_support(&cases, &predictions, &ThresholdRequirements::default())
            .unwrap_err();
    assert!(error.0.contains("4000000 source/grid cells"));
}

#[test]
fn source_datasets_cannot_pool_errors_and_soft_only_modes_are_infeasible() {
    let (mut cases, predictions): (Vec<_>, Vec<_>) = (0..20)
        .map(|i| fixture(i, if i == 19 { 0.1 } else { 0.9 }, true))
        .unzip();
    assert!(
        development_confidence_support(&cases, &predictions, &ThresholdRequirements::default())
            .unwrap()
            .feasible
    );
    cases[19].source.dataset = "other-public".into();
    assert!(
        !development_confidence_support(&cases, &predictions, &ThresholdRequirements::default())
            .unwrap()
            .feasible
    );
    let (mut case, prediction) = fixture(99, 0.9, true);
    case.targets
        .insert("q".into(), [("yes".into(), 0.6), ("no".into(), 0.4)].into());
    let result =
        development_confidence_support(&[case], &[prediction], &ThresholdRequirements::default())
            .unwrap();
    assert!(!result.feasible);
    assert_eq!(
        result.modes["yes_no"].failure.as_deref(),
        Some("no_hard_targets")
    );
    assert_eq!(result.modes["yes_no"].groups[0].soft_targets, 1);
}

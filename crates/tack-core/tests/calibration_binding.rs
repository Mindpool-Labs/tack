use std::collections::BTreeMap;
use tack_core::{
    fit_calibration, request_digest, CalibrationModel, CalibrationScores, Case, CaseLogScores,
};

fn fixture() -> (Vec<Case>, CalibrationModel, CalibrationScores) {
    let mut cases = Vec::new();
    for split in ["train", "development", "calibration", "test"] {
        let case = serde_json::json!({
            "id": split, "family": split, "split": split,
            "source": {"kind":"synthetic", "dataset":"fixture", "revision":"v1", "license":"Apache-2.0", "url":"local:fixture"},
            "request": {"version":1, "state":split, "questions": {
                "choice":{"type":"choice", "instructions":"Select a label", "options":[{"id":"no","description":"No"},{"id":"yes","description":"Yes"}]},
                "score":{"type":"score", "instructions":"Rate the state", "levels":[{"id":"no","description":"Low","value":0.0},{"id":"yes","description":"High","value":1.0}]},
                "yes_no":{"type":"yes_no", "instructions":"Yes?"}
            }},
            "targets": {"choice":{"no":0.25,"yes":0.75},"score":{"no":0.25,"yes":0.75},"yes_no":{"no":0.25,"yes":0.75}}
        });
        cases.push(serde_json::from_value::<Case>(case).unwrap());
    }
    let model = CalibrationModel {
        model: "fixture".into(),
        revision: "v1".into(),
        weights_sha256: "1".repeat(64),
        tokenizer_sha256: "2".repeat(64),
        template_sha256: "3".repeat(64),
        system_sha256: "4".repeat(64),
        training_manifest_sha256: None,
        input_format: "input-v1".into(),
        score_format: "score-v1".into(),
        tokenizer_version: "fixture".into(),
        runtime: "fixture".into(),
        device: "cpu".into(),
        precision: "f32".into(),
        cpu_backend: "fixture".into(),
    };
    let record = CaseLogScores {
        case_id: "calibration".into(),
        request_sha256: request_digest(&cases[2].request).unwrap(),
        questions: cases[2]
            .request
            .questions
            .keys()
            .map(|id| {
                (
                    id.clone(),
                    BTreeMap::from([("no".into(), 0.0), ("yes".into(), 4.0_f64.ln())]),
                )
            })
            .collect(),
    };
    let scores = CalibrationScores {
        model: model.clone(),
        cases: vec![record],
    };
    (cases, model, scores)
}

#[test]
fn fits_each_mode_on_calibration_only_and_binds_model_data_and_scores() {
    let (mut cases, model, scores) = fixture();
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    assert_eq!(artifact.temperatures.len(), 3);
    assert_eq!(artifact.model, model);
    assert_eq!(artifact.calibration_cases_sha256.len(), 64);
    assert_eq!(artifact.scores_sha256.len(), 64);
    for fit in artifact.temperatures.values() {
        assert_eq!(fit.observations, 1);
        assert!((fit.temperature - 4.0_f64.ln() / 3.0_f64.ln()).abs() < 1e-6);
    }
    cases[0]
        .targets
        .get_mut("yes_no")
        .unwrap()
        .insert("no".into(), 0.75);
    cases[0]
        .targets
        .get_mut("yes_no")
        .unwrap()
        .insert("yes".into(), 0.25);
    let changed = fit_calibration(&cases, &scores, &model).unwrap();
    assert_eq!(
        artifact.calibration_cases_sha256,
        changed.calibration_cases_sha256
    );
    cases[2]
        .targets
        .get_mut("yes_no")
        .unwrap()
        .insert("no".into(), 0.75);
    cases[2]
        .targets
        .get_mut("yes_no")
        .unwrap()
        .insert("yes".into(), 0.25);
    let changed = fit_calibration(&cases, &scores, &model).unwrap();
    assert_ne!(
        artifact.calibration_cases_sha256,
        changed.calibration_cases_sha256
    );
    assert_ne!(
        artifact.temperatures["yes_no"].temperature,
        changed.temperatures["yes_no"].temperature
    );
}

#[test]
fn missing_extra_wrong_split_request_and_model_scores_fail() {
    let (cases, model, scores) = fixture();
    for change in [
        "missing", "extra", "split", "request", "model", "question", "label", "nan",
    ] {
        let mut changed = scores.clone();
        match change {
            "missing" => changed.cases.clear(),
            "extra" => changed.cases.push(changed.cases[0].clone()),
            "split" => changed.cases[0].case_id = "test".into(),
            "request" => changed.cases[0].request_sha256 = "0".repeat(64),
            "model" => changed.model.weights_sha256 = "0".repeat(64),
            "question" => {
                changed.cases[0].questions.remove("choice");
            }
            "label" => {
                changed.cases[0]
                    .questions
                    .get_mut("choice")
                    .unwrap()
                    .remove("no");
            }
            "nan" => {
                changed.cases[0]
                    .questions
                    .get_mut("choice")
                    .unwrap()
                    .insert("no".into(), f64::NAN);
            }
            _ => unreachable!(),
        }
        assert!(
            fit_calibration(&cases, &changed, &model).is_err(),
            "accepted {change}"
        );
    }
    let mut missing_split = cases.clone();
    missing_split.pop();
    assert!(fit_calibration(&missing_split, &scores, &model).is_err());
    let mut invalid = model.clone();
    invalid.system_sha256 = "invalid".into();
    assert!(fit_calibration(&cases, &scores, &invalid).is_err());
}

#[test]
fn all_modes_and_valid_fixed_identity_are_required_before_fitting() {
    let (mut cases, model, mut scores) = fixture();
    cases[2].request.questions.remove("score");
    cases[2].targets.remove("score");
    scores.cases[0].questions.remove("score");
    scores.cases[0].request_sha256 = request_digest(&cases[2].request).unwrap();
    assert!(fit_calibration(&cases, &scores, &model)
        .unwrap_err()
        .0
        .contains("three decision modes"));
    let (cases, model, scores) = fixture();
    for field in [
        "system_sha256",
        "tokenizer_sha256",
        "template_sha256",
        "training_manifest_sha256",
        "input_format",
        "score_format",
        "tokenizer_version",
        "runtime",
        "device",
        "precision",
        "cpu_backend",
        "revision",
        "model",
    ] {
        let mut value = serde_json::to_value(&scores).unwrap();
        value["model"][field] = serde_json::json!(if field.ends_with("sha256") {
            "0".repeat(64)
        } else {
            "changed".into()
        });
        let changed = serde_json::from_value(value).unwrap();
        assert!(
            fit_calibration(&cases, &changed, &model).is_err(),
            "accepted changed {field}"
        );
    }
}

#[test]
fn multiple_cases_keep_source_order_and_question_weights_per_mode() {
    let (mut cases, model, mut scores) = fixture();
    let mut second = cases[2].clone();
    second.id = "calibration-two".into();
    second.family = second.id.clone();
    second.request.state = serde_json::json!("second-calibration-state");
    second.request.questions.retain(|id, _| id == "choice");
    second.targets.retain(|id, _| id == "choice");
    second.targets.insert(
        "choice".into(),
        BTreeMap::from([("no".into(), 0.75), ("yes".into(), 0.25)]),
    );
    scores.cases.push(CaseLogScores {
        case_id: second.id.clone(),
        request_sha256: request_digest(&second.request).unwrap(),
        questions: BTreeMap::from([("choice".into(), scores.cases[0].questions["choice"].clone())]),
    });
    cases.push(second);
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    assert_eq!(artifact.temperatures["choice"].observations, 2);
    assert_eq!(artifact.temperatures["score"].observations, 1);
    assert_eq!(artifact.temperatures["yes_no"].observations, 1);
    assert_eq!(artifact.temperatures["choice"].temperature, 20.0);
    assert!(
        (artifact.temperatures["score"].temperature - 4.0_f64.ln() / 3.0_f64.ln()).abs() < 1e-6
    );
    scores.cases.swap(0, 1);
    assert!(fit_calibration(&cases, &scores, &model)
        .unwrap_err()
        .0
        .contains("order mismatch"));
}

#[test]
fn separable_mode_keeps_identity_temperature_and_upper_bound_is_preserved() {
    let (mut cases, model, mut scores) = fixture();
    // Every yes_no observation is a hard target that the scores already rank first.
    cases[2].targets.insert(
        "yes_no".into(),
        BTreeMap::from([("no".into(), 0.0), ("yes".into(), 1.0)]),
    );
    // The two choice targets average to an even split, but both score sets favor "yes".
    let mut second = cases[2].clone();
    second.id = "calibration-two".into();
    second.family = second.id.clone();
    second.request.state = serde_json::json!("second-calibration-state");
    second.request.questions.retain(|id, _| id == "choice");
    second.targets.retain(|id, _| id == "choice");
    second.targets.insert(
        "choice".into(),
        BTreeMap::from([("no".into(), 0.75), ("yes".into(), 0.25)]),
    );
    scores.cases.push(CaseLogScores {
        case_id: second.id.clone(),
        request_sha256: request_digest(&second.request).unwrap(),
        questions: BTreeMap::from([("choice".into(), scores.cases[0].questions["choice"].clone())]),
    });
    cases.push(second);
    let log_scores = scores.cases[0].questions["yes_no"].clone();
    let unguarded = tack_core::fit_temperature(&[tack_core::CalibrationExample {
        log_scores: log_scores.clone(),
        targets: cases[2].targets["yes_no"].clone(),
    }])
    .unwrap();
    assert_eq!(unguarded.temperature, 0.05);
    assert!(unguarded.at_bound);

    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let separable = &artifact.temperatures["yes_no"];
    assert_eq!(separable.temperature, 1.0);
    assert!(!separable.at_bound);
    assert_eq!(separable.observations, 1);
    assert_eq!(separable.before_nll, unguarded.before_nll);
    assert_eq!(separable.after_nll, separable.before_nll);
    let overconfident = &artifact.temperatures["choice"];
    assert_eq!(overconfident.temperature, 20.0);
    assert!(overconfident.at_bound);
    assert!(overconfident.after_nll < overconfident.before_nll);
    assert!(
        (artifact.temperatures["score"].temperature - 4.0_f64.ln() / 3.0_f64.ln()).abs() < 1e-6
    );

    // The guarded artifact satisfies every saved-artifact invariant.
    let loaded =
        tack_core::load_calibration(&serde_json::to_string(&artifact).unwrap(), &model).unwrap();
    let question = &cases[2].request.questions["yes_no"];
    let probabilities = loaded.probabilities(question, &log_scores, &model).unwrap();
    assert!((probabilities["yes"] - 0.8).abs() < 1e-12);
}

#[test]
fn lower_bound_fit_on_non_separable_data_stays_as_fitted() {
    let (mut cases, model, mut scores) = fixture();
    // A soft target with nearly equal scores: the bounded minimum is the lower bound.
    cases[2].targets.insert(
        "yes_no".into(),
        BTreeMap::from([("no".into(), 0.01), ("yes".into(), 0.99)]),
    );
    scores.cases[0].questions.insert(
        "yes_no".into(),
        BTreeMap::from([("no".into(), 0.0), ("yes".into(), 0.01)]),
    );
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let soft = &artifact.temperatures["yes_no"];
    assert_eq!(soft.temperature, 0.05);
    assert!(soft.at_bound);
    assert!(soft.after_nll < soft.before_nll);
}

#[test]
fn threshold_selection_matches_the_recomputed_fit_on_a_guarded_separable_mode() {
    let (cases, model, mut scores) = threshold_fixture();
    // Make every score rank its hard target first: all three modes are strictly separable.
    for (case, record) in cases
        .iter()
        .filter(|case| case.split == tack_core::Split::Calibration)
        .zip(&mut scores.cases)
    {
        for (id, logs) in &mut record.questions {
            if case.targets[id]["no"] == 1.0 {
                let gap = logs["yes"];
                logs.insert("yes".into(), -gap);
            }
        }
    }
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    for fit in artifact.temperatures.values() {
        assert_eq!(fit.temperature, 1.0);
        assert!(!fit.at_bound);
        assert_eq!(fit.observations, 10);
        assert_eq!(fit.after_nll, fit.before_nll);
    }
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 1.0,
        minimum_coverage: 0.6,
    };
    let selection =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(selection.feasible);
    selection.validate(&artifact, &model).unwrap();
    // Selection recomputes the fit. The recomputed fit equals the guarded artifact bytes.
    let recomputed = fit_calibration(&cases, &scores, &model).unwrap();
    assert_eq!(
        serde_json::to_vec(&recomputed).unwrap(),
        serde_json::to_vec(&artifact).unwrap()
    );
    for result in selection.modes.values() {
        assert!(result.controls.is_some());
        for group in &result.groups {
            assert_eq!(group.hard_targets, 5);
            assert_eq!(group.selected, group.correct);
            assert_eq!(group.selective_accuracy, Some(1.0));
        }
    }

    // The unguarded lower-bound fit of the same inputs is a valid artifact by itself,
    // but it does not match the recomputed fit.
    let mut unguarded = artifact.clone();
    let fit = unguarded.temperatures.get_mut("yes_no").unwrap();
    fit.temperature = 0.05;
    fit.at_bound = true;
    fit.after_nll = 0.0;
    tack_core::load_calibration(&serde_json::to_string(&unguarded).unwrap(), &model).unwrap();
    assert!(tack_core::select_confidence_thresholds(
        &cases,
        &scores,
        &unguarded,
        &model,
        &requirements
    )
    .unwrap_err()
    .0
    .contains("artifact/input mismatch"));
}

#[test]
fn saved_artifact_round_trips_and_applies_the_mode_temperature() {
    let (cases, model, scores) = fixture();
    let fitted = fit_calibration(&cases, &scores, &model).unwrap();
    let text = serde_json::to_string(&fitted).unwrap();
    let loaded = tack_core::load_calibration(&text, &model).unwrap();
    assert_eq!(serde_json::to_string(&loaded).unwrap(), text);
    for (id, question) in &cases[2].request.questions {
        let probabilities = loaded
            .probabilities(question, &scores.cases[0].questions[id], &model)
            .unwrap();
        assert!((probabilities["yes"] - 0.75).abs() < 1e-6);
    }
    let mut wrong = model.clone();
    wrong.weights_sha256 = "0".repeat(64);
    assert!(tack_core::load_calibration(&text, &wrong).is_err());
    assert!(loaded
        .probabilities(
            &cases[2].request.questions["choice"],
            &scores.cases[0].questions["choice"],
            &wrong
        )
        .is_err());
}

#[test]
fn saved_artifact_rejects_invalid_metadata_and_duplicate_keys() {
    let (cases, model, scores) = fixture();
    let fitted = fit_calibration(&cases, &scores, &model).unwrap();
    let original = serde_json::to_value(&fitted).unwrap();
    for (pointer, value) in [
        ("/format", serde_json::json!("unknown")),
        ("/split", serde_json::json!("test")),
        ("/digest_encoding", serde_json::json!("unknown")),
        ("/calibration_cases_sha256", serde_json::json!("bad")),
        ("/scores_sha256", serde_json::json!("A".repeat(64))),
        ("/temperatures/choice/temperature", serde_json::json!(0.0)),
        ("/temperatures/choice/observations", serde_json::json!(0)),
        (
            "/temperatures/choice/observations",
            serde_json::json!(50000),
        ),
        ("/temperatures/choice/before_nll", serde_json::json!(-1.0)),
        ("/temperatures/choice/after_nll", serde_json::json!(100.0)),
        ("/temperatures/choice/at_bound", serde_json::json!(true)),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        assert!(
            tack_core::load_calibration(&changed.to_string(), &model).is_err(),
            "accepted {pointer}"
        );
    }
    let mut extra = original.clone();
    extra["unknown"] = serde_json::json!(true);
    assert!(tack_core::load_calibration(&extra.to_string(), &model).is_err());
    extra = original.clone();
    extra["temperatures"]["choice"]["unknown"] = serde_json::json!(true);
    assert!(tack_core::load_calibration(&extra.to_string(), &model).is_err());
    extra = original.clone();
    extra["temperatures"]
        .as_object_mut()
        .unwrap()
        .remove("score");
    assert!(tack_core::load_calibration(&extra.to_string(), &model).is_err());
    let text = serde_json::to_string(&fitted).unwrap();
    let duplicate = text.replacen("{", "{\"format\":\"tack-calibration-v1\",", 1);
    assert!(tack_core::load_calibration(&duplicate, &model).is_err());
    assert!(tack_core::load_calibration(&" ".repeat(1024 * 1024 + 1), &model).is_err());
}

#[test]
fn application_uses_distinct_mode_fits_and_rechecks_mutated_artifacts() {
    let (cases, model, scores) = fixture();
    let mut artifact = fit_calibration(&cases, &scores, &model).unwrap();
    for (mode, temperature, expected_yes) in [
        ("choice", 2.0, 2.0 / 3.0),
        ("score", 0.5, 16.0 / 17.0),
        ("yes_no", 1.0, 0.8),
    ] {
        artifact.temperatures.get_mut(mode).unwrap().temperature = temperature;
        let probabilities = artifact
            .probabilities(
                &cases[2].request.questions[mode],
                &scores.cases[0].questions[mode],
                &model,
            )
            .unwrap();
        assert!((probabilities["yes"] - expected_yes).abs() < 1e-12);
    }
    let question = &cases[2].request.questions["choice"];
    let mut incomplete = scores.cases[0].questions["choice"].clone();
    incomplete.remove("no");
    assert!(artifact
        .probabilities(question, &incomplete, &model)
        .is_err());
    let mut nonfinite = scores.cases[0].questions["choice"].clone();
    nonfinite.insert("no".into(), f64::INFINITY);
    assert!(artifact
        .probabilities(question, &nonfinite, &model)
        .is_err());
    artifact.temperatures.get_mut("score").unwrap().temperature = f64::NAN;
    assert!(artifact
        .probabilities(question, &scores.cases[0].questions["choice"], &model)
        .is_err());
}

fn threshold_fixture() -> (Vec<Case>, CalibrationModel, CalibrationScores) {
    let (mut cases, model, original) = fixture();
    let template = cases.remove(2);
    let mut scores = CalibrationScores {
        model: model.clone(),
        cases: vec![],
    };
    for source in [
        tack_core::SourceKind::Public,
        tack_core::SourceKind::Synthetic,
    ] {
        for (index, gap) in [0.2, 0.4, 2.0, 3.0, 4.0].into_iter().enumerate() {
            let mut case = template.clone();
            case.id = format!("cal-{source:?}-{index}");
            case.family = case.id.clone();
            case.request.state = serde_json::json!(case.id);
            case.source.kind = source;
            if source == tack_core::SourceKind::Public {
                case.source.dataset = "public-fixture".into();
            }
            let target = if index < 2 { "no" } else { "yes" };
            for distribution in case.targets.values_mut() {
                *distribution = BTreeMap::from([
                    ("no".into(), f64::from(target == "no")),
                    ("yes".into(), f64::from(target == "yes")),
                ]);
            }
            let mut record = original.cases[0].clone();
            record.case_id = case.id.clone();
            record.request_sha256 = request_digest(&case.request).unwrap();
            for logs in record.questions.values_mut() {
                *logs = BTreeMap::from([("no".into(), 0.0), ("yes".into(), gap)]);
            }
            cases.push(case);
            scores.cases.push(record);
        }
    }
    (cases, model, scores)
}

#[test]
fn threshold_selection_keeps_sources_separate_and_reports_infeasible_requirements() {
    let (cases, model, scores) = threshold_fixture();
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 1.0,
        minimum_coverage: 0.6,
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(report.feasible);
    for result in report.modes.values() {
        assert!(result.controls.is_some());
        assert_eq!(result.groups.len(), 2);
        for group in &result.groups {
            assert_eq!(group.hard_targets, 5);
            assert_eq!(group.selected, Some(3));
            assert_eq!(group.correct, Some(3));
            assert_eq!(group.coverage, Some(0.6));
            assert_eq!(group.selective_accuracy, Some(1.0));
        }
    }
    let strict = tack_core::ThresholdRequirements {
        minimum_coverage: 0.8,
        ..requirements
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &strict)
            .unwrap();
    assert!(!report.feasible);
    assert!(report.modes.values().all(|mode| mode.controls.is_none()));
}

#[test]
fn saved_threshold_selection_checks_binding_counts_and_controls() {
    let (cases, model, scores) = threshold_fixture();
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 1.0,
        minimum_coverage: 0.6,
    };
    let selection =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    let text = serde_json::to_string(&selection).unwrap();
    let loaded = tack_core::load_threshold_selection(&text, &artifact, &model).unwrap();
    assert_eq!(serde_json::to_string(&loaded).unwrap(), text);
    let caller = tack_core::ConfidenceControls {
        minimum_top_probability: 0.99,
        minimum_margin: 0.99,
    };
    let controls = loaded
        .effective_controls("choice", &caller, &artifact, &model)
        .unwrap();
    assert_eq!(controls.minimum_top_probability, 0.99);
    assert_eq!(controls.minimum_margin, 0.99);
    let controls = loaded
        .effective_controls("choice", &Default::default(), &artifact, &model)
        .unwrap();
    let fitted = loaded.modes["choice"].controls.as_ref().unwrap();
    assert_eq!(
        controls.minimum_top_probability,
        fitted.minimum_top_probability
    );
    assert_eq!(controls.minimum_margin, fitted.minimum_margin);
    for caller in [
        tack_core::ConfidenceControls {
            minimum_top_probability: 1.0,
            minimum_margin: 0.0,
        },
        tack_core::ConfidenceControls {
            minimum_top_probability: 0.0,
            minimum_margin: 1.0,
        },
    ] {
        let effective = loaded
            .effective_controls("choice", &caller, &artifact, &model)
            .unwrap();
        assert_eq!(
            effective.minimum_top_probability,
            fitted
                .minimum_top_probability
                .max(caller.minimum_top_probability)
        );
        assert_eq!(
            effective.minimum_margin,
            fitted.minimum_margin.max(caller.minimum_margin)
        );
    }
    let original: serde_json::Value = serde_json::from_str(&text).unwrap();
    for (pointer, replacement) in [
        ("/format", serde_json::json!("unknown")),
        ("/split", serde_json::json!("test")),
        ("/model/cpu_backend", serde_json::json!("other")),
        (
            "/calibration_artifact_sha256",
            serde_json::json!("0".repeat(64)),
        ),
        ("/search", serde_json::json!("other")),
        ("/feasible", serde_json::json!(false)),
        ("/requirements/minimum_coverage", serde_json::json!(0.8)),
        (
            "/modes/choice/controls/minimum_margin",
            serde_json::json!(1.1),
        ),
        (
            "/modes/choice/failure",
            serde_json::json!("no_hard_targets"),
        ),
        ("/modes/choice/groups/0/selected", serde_json::json!(6)),
        ("/modes/choice/groups/0/correct", serde_json::json!(4)),
        ("/modes/choice/groups/0/coverage", serde_json::json!(0.7)),
        ("/modes/choice/groups/0/hard_targets", serde_json::json!(6)),
        (
            "/modes/choice/groups/0/hard_target_families",
            serde_json::json!(6),
        ),
        ("/modes/choice/groups/0/dataset", serde_json::json!(" ")),
        (
            "/modes/choice/groups/0/dataset",
            serde_json::json!("not an identifier"),
        ),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            tack_core::load_threshold_selection(&changed.to_string(), &artifact, &model).is_err(),
            "{pointer}"
        );
    }
    let mut changed = original.clone();
    let group = changed["modes"]["choice"]["groups"][0].clone();
    changed["modes"]["choice"]["groups"]
        .as_array_mut()
        .unwrap()
        .push(group);
    assert!(tack_core::load_threshold_selection(&changed.to_string(), &artifact, &model).is_err());
    let duplicate = text.replacen("\"format\":", "\"format\":\"duplicate\",\"format\":", 1);
    assert!(tack_core::load_threshold_selection(&duplicate, &artifact, &model).is_err());
    assert!(
        tack_core::load_threshold_selection(&" ".repeat(1024 * 1024 + 1), &artifact, &model)
            .is_err()
    );
    let mut missing = original.clone();
    missing["modes"].as_object_mut().unwrap().remove("score");
    assert!(tack_core::load_threshold_selection(&missing.to_string(), &artifact, &model).is_err());
    let mut nested = original.clone();
    nested["modes"]["choice"]["groups"][0]["extra"] = serde_json::json!(true);
    assert!(tack_core::load_threshold_selection(&nested.to_string(), &artifact, &model).is_err());
    assert!(loaded
        .effective_controls("unknown", &caller, &artifact, &model)
        .is_err());
    let mut mutated = loaded.clone();
    mutated
        .modes
        .get_mut("choice")
        .unwrap()
        .controls
        .as_mut()
        .unwrap()
        .minimum_margin = f64::NAN;
    assert!(mutated
        .effective_controls("choice", &caller, &artifact, &model)
        .is_err());
    assert!(loaded
        .effective_controls(
            "choice",
            &tack_core::ConfidenceControls {
                minimum_top_probability: f64::INFINITY,
                minimum_margin: 0.0,
            },
            &artifact,
            &model
        )
        .is_err());
    let mut changed = original;
    changed["extra"] = serde_json::json!(true);
    assert!(tack_core::load_threshold_selection(&changed.to_string(), &artifact, &model).is_err());
}

#[test]
fn saved_infeasible_selection_loads_but_cannot_supply_controls() {
    for soft_only in [false, true] {
        let (cases, model, scores) = if soft_only {
            fixture()
        } else {
            threshold_fixture()
        };
        let artifact = fit_calibration(&cases, &scores, &model).unwrap();
        let selection = tack_core::select_confidence_thresholds(
            &cases,
            &scores,
            &artifact,
            &model,
            &Default::default(),
        )
        .unwrap();
        assert!(!selection.feasible);
        let loaded = tack_core::load_threshold_selection(
            &serde_json::to_string(&selection).unwrap(),
            &artifact,
            &model,
        )
        .unwrap();
        assert!(loaded
            .effective_controls("choice", &Default::default(), &artifact, &model)
            .is_err());
    }
}

#[test]
fn threshold_selection_rejects_changed_binding_and_excludes_soft_targets() {
    let (cases, model, scores) = fixture();
    let mut artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements::default();
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(!report.feasible);
    assert!(report
        .modes
        .values()
        .all(|mode| mode.groups[0].hard_targets == 0 && mode.groups[0].soft_targets == 1));
    artifact.temperatures.get_mut("choice").unwrap().temperature = 1.0;
    assert!(tack_core::select_confidence_thresholds(
        &cases,
        &scores,
        &artifact,
        &model,
        &requirements
    )
    .is_err());
}

#[test]
fn threshold_grid_matches_direct_exhaustive_multiclass_decisions() {
    let (mut cases, model, mut scores) = threshold_fixture();
    let selected_indices: Vec<_> = cases
        .iter()
        .enumerate()
        .filter(|(_, case)| case.split == tack_core::Split::Calibration)
        .map(|(i, _)| i)
        .collect();
    for (index, case_index) in selected_indices.iter().enumerate() {
        let case = &mut cases[*case_index];
        if let tack_core::Question::Choice { options, .. } =
            case.request.questions.get_mut("choice").unwrap()
        {
            options.push(tack_core::ChoiceOption {
                id: "other".into(),
                description: "Other".into(),
            });
        }
        if let tack_core::Question::Score { levels, .. } =
            case.request.questions.get_mut("score").unwrap()
        {
            levels.push(tack_core::ScoreLevel {
                id: "other".into(),
                description: "Highest".into(),
                value: 2.0,
            });
        }
        for mode in ["choice", "score"] {
            case.targets
                .get_mut(mode)
                .unwrap()
                .insert("other".into(), 0.0);
            scores.cases[index]
                .questions
                .get_mut(mode)
                .unwrap()
                .insert("other".into(), [-1.0, 1.0, 1.9, -2.0, 3.9][index % 5]);
        }
        scores.cases[index].request_sha256 = request_digest(&case.request).unwrap();
    }
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 0.75,
        minimum_coverage: 0.4,
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    for mode in ["choice", "score", "yes_no"] {
        let mut probabilities = vec![0.0, 1.0];
        let mut margins = vec![0.0, 1.0];
        let mut observations = Vec::new();
        for (case_index, scored) in selected_indices.iter().zip(&scores.cases) {
            let case = &cases[*case_index];
            let question = &case.request.questions[mode];
            let answer = tack_core::Answer {
                probabilities: artifact
                    .probabilities(question, &scored.questions[mode], &model)
                    .unwrap(),
                abstained: false,
            };
            let decision =
                tack_core::decide(question, &answer, &tack_core::ConfidenceControls::default())
                    .unwrap();
            probabilities.push(decision.top_probability);
            margins.push(decision.margin);
            observations.push((case, question, answer));
        }
        probabilities.sort_by(f64::total_cmp);
        probabilities.dedup();
        margins.sort_by(f64::total_cmp);
        margins.dedup();
        let mut best = None;
        for probability in probabilities {
            for margin in &margins {
                let controls = tack_core::ConfidenceControls {
                    minimum_top_probability: probability,
                    minimum_margin: *margin,
                };
                let mut counts: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
                for (case, question, answer) in &observations {
                    let entry = counts.entry(case.source.dataset.clone()).or_default();
                    entry.0 += 1;
                    if let tack_core::DecisionStatus::Selected { label } =
                        tack_core::decide(question, answer, &controls)
                            .unwrap()
                            .status
                    {
                        entry.1 += 1;
                        entry.2 += usize::from(case.targets[mode][&label] == 1.0);
                    }
                }
                let feasible = counts.values().all(|(total, selected, correct)| {
                    *selected > 0
                        && *selected as f64 / *total as f64 >= requirements.minimum_coverage
                        && *correct as f64 / *selected as f64
                            >= requirements.minimum_selective_accuracy
                });
                let selected: usize = counts.values().map(|(_, selected, _)| selected).sum();
                if feasible
                    && best
                        .as_ref()
                        .is_none_or(|(_, _, previous)| selected > *previous)
                {
                    best = Some((probability, *margin, selected));
                }
            }
        }
        match (best, &report.modes[mode].controls) {
            (Some((probability, margin, _)), Some(controls)) => {
                assert_eq!(controls.minimum_top_probability, probability);
                assert_eq!(controls.minimum_margin, margin);
            }
            (None, None) => {}
            _ => panic!("selector differs from direct oracle in {mode}"),
        }
    }
    let repeated =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&repeated).unwrap()
    );
}

#[test]
fn threshold_selection_never_accepts_ties_or_invalid_requirements() {
    let (cases, model, mut scores) = threshold_fixture();
    for record in &mut scores.cases {
        for labels in record.questions.values_mut() {
            for score in labels.values_mut() {
                *score = 0.0;
            }
        }
    }
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 0.0,
        minimum_coverage: 0.0,
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(!report.feasible);
    assert!(report
        .modes
        .values()
        .all(|mode| mode.controls.is_none()
            && mode.failure.as_deref() == Some("no_feasible_thresholds")));
    for value in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        let invalid = tack_core::ThresholdRequirements {
            minimum_selective_accuracy: value,
            ..requirements.clone()
        };
        assert!(tack_core::select_confidence_thresholds(
            &cases, &scores, &artifact, &model, &invalid
        )
        .is_err());
        let invalid = tack_core::ThresholdRequirements {
            minimum_coverage: value,
            ..requirements.clone()
        };
        assert!(tack_core::select_confidence_thresholds(
            &cases, &scores, &artifact, &model, &invalid
        )
        .is_err());
    }
}

#[test]
fn a_large_good_source_cannot_hide_a_failing_source() {
    let (mut cases, model, mut scores) = threshold_fixture();
    let selected: Vec<_> = cases
        .iter()
        .enumerate()
        .filter(|(_, case)| case.split == tack_core::Split::Calibration)
        .map(|(index, _)| index)
        .collect();
    for index in &selected {
        let case = &mut cases[*index];
        let public = case.source.kind == tack_core::SourceKind::Public;
        for targets in case.targets.values_mut() {
            *targets = BTreeMap::from([
                ("no".into(), f64::from(public)),
                ("yes".into(), f64::from(!public)),
            ]);
        }
    }
    let template = cases[*selected.last().unwrap()].clone();
    let record = scores.cases.last().unwrap().clone();
    for index in 0..45 {
        let mut case = template.clone();
        case.id = format!("extra-{index}");
        case.family = case.id.clone();
        case.request.state = serde_json::json!(case.id);
        let mut scored = record.clone();
        scored.case_id = case.id.clone();
        scored.request_sha256 = request_digest(&case.request).unwrap();
        cases.push(case);
        scores.cases.push(scored);
    }
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 0.9,
        minimum_coverage: 0.8,
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(!report.feasible); // Pooled accuracy is 50/55; public accuracy is zero.
    assert!(report.modes.values().all(|mode| mode.controls.is_none()));
    let (mut cases, model, scores) = threshold_fixture();
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let before =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    for distribution in cases[0].targets.values_mut() {
        *distribution = BTreeMap::from([("no".into(), 1.0), ("yes".into(), 0.0)]);
    }
    let after =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert_eq!(
        serde_json::to_string(&before).unwrap(),
        serde_json::to_string(&after).unwrap()
    );
}

#[test]
fn mixed_soft_targets_do_not_enter_confidence_accuracy_or_coverage() {
    let (mut cases, model, scores) = threshold_fixture();
    let public = cases
        .iter_mut()
        .find(|case| {
            case.split == tack_core::Split::Calibration
                && case.source.kind == tack_core::SourceKind::Public
        })
        .unwrap();
    for targets in public.targets.values_mut() {
        *targets = BTreeMap::from([("no".into(), 0.25), ("yes".into(), 0.75)]);
    }
    let artifact = fit_calibration(&cases, &scores, &model).unwrap();
    let requirements = tack_core::ThresholdRequirements {
        minimum_selective_accuracy: 1.0,
        minimum_coverage: 0.6,
    };
    let report =
        tack_core::select_confidence_thresholds(&cases, &scores, &artifact, &model, &requirements)
            .unwrap();
    assert!(report.feasible);
    for mode in report.modes.values() {
        let group = mode
            .groups
            .iter()
            .find(|group| group.source_kind == tack_core::SourceKind::Public)
            .unwrap();
        assert_eq!(
            (
                group.hard_targets,
                group.soft_targets,
                group.hard_target_families
            ),
            (4, 1, 4)
        );
        assert_eq!(
            (
                group.selected,
                group.correct,
                group.coverage,
                group.selective_accuracy
            ),
            (Some(3), Some(3), Some(0.75), Some(1.0))
        );
    }
}

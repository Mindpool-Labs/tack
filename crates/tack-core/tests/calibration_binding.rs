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

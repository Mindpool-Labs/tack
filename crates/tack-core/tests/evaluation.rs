use tack_core::{evaluate, Case, Prediction};

fn fixture() -> Case {
    serde_json::from_value(serde_json::json!({
        "id": "case", "family": "urgency", "split": "test",
        "source": {"kind": "synthetic", "dataset": "test", "revision": "v1", "license": "Apache-2.0", "url": "local:test"},
        "request": {"version": 1, "state": "Due today", "questions": {
            "urgency": {"type": "score", "instructions": "Rate urgency.", "levels": [
                {"id": "low", "description": "No deadline", "value": 0.0},
                {"id": "high", "description": "Due today", "value": 2.0}
            ]}
        }}, "targets": {"urgency": {"low": 0.0, "high": 1.0}}
    })).unwrap()
}

fn prediction(high: f64, abstained: bool) -> Prediction {
    serde_json::from_value(serde_json::json!({"case_id": "case", "answers": {
        "urgency": {"probabilities": {"low": 1.0 - high, "high": high}, "abstained": abstained}
    }}))
    .unwrap()
}

#[test]
fn serialized_predictions_preserve_values_and_digests_when_read_again() {
    let mut seed = 7u64;
    for _ in 0..128 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let high = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        let original = vec![prediction(high, false)];
        let text = serde_json::to_string(&original).unwrap();
        let read_back: Vec<Prediction> = tack_core::parse_json(&text).unwrap();
        for label in ["low", "high"] {
            assert_eq!(
                original[0].answers["urgency"].probabilities[label].to_bits(),
                read_back[0].answers["urgency"].probabilities[label].to_bits(),
                "prediction changed after reading {text}"
            );
        }
        let before = evaluate(&[fixture()], &original).unwrap();
        let after = evaluate(&[fixture()], &read_back).unwrap();
        assert_eq!(
            before.digests.predictions_sha256,
            after.digests.predictions_sha256
        );
        assert_eq!(
            serde_json::to_value(before).unwrap(),
            serde_json::to_value(after).unwrap()
        );
    }
}

#[test]
fn measures_probability_and_ordered_score_error() {
    let report = evaluate(&[fixture()], &[prediction(0.8, false)]).unwrap();
    let metrics = &report.groups["test/synthetic/test/score"];
    assert!((metrics.brier - 0.08).abs() < 1e-10);
    assert!((metrics.log_loss.unwrap() + 0.8_f64.ln()).abs() < 1e-10);
    assert!((metrics.score_mae.unwrap() - 0.4).abs() < 1e-10);
    assert_eq!(metrics.accuracy, Some(1.0));
    assert_eq!(metrics.coverage, 1.0);
}

#[test]
fn zero_probability_is_reported_as_infinite_log_loss() {
    let report = evaluate(&[fixture()], &[prediction(0.0, false)]).unwrap();
    let metrics = &report.groups["test/synthetic/test/score"];
    assert_eq!(metrics.zero_target_probability, 1);
    assert_eq!(metrics.log_loss, None);
}

#[test]
fn abstention_never_inflates_accuracy_or_coverage() {
    let report = evaluate(&[fixture()], &[prediction(0.8, true)]).unwrap();
    let metrics = &report.groups["test/synthetic/test/score"];
    assert_eq!(metrics.accuracy, Some(1.0));
    assert_eq!(metrics.coverage, 0.0);
    assert_eq!(metrics.selective_accuracy, None);
}

#[test]
fn rejects_missing_extra_duplicate_or_malformed_predictions() {
    assert!(evaluate(&[fixture()], &[]).is_err());
    assert!(evaluate(
        &[fixture()],
        &[prediction(0.8, false), prediction(0.8, false)]
    )
    .is_err());
    let mut p = prediction(0.8, false);
    p.case_id = "other".into();
    assert!(evaluate(&[fixture()], &[p]).is_err());
    let mut p = prediction(0.8, false);
    p.answers
        .get_mut("urgency")
        .unwrap()
        .probabilities
        .insert("extra".into(), 0.0);
    assert!(evaluate(&[fixture()], &[p]).is_err());
}

#[test]
fn excludes_soft_targets_from_observed_accuracy() {
    let mut c = fixture();
    c.targets =
        serde_json::from_value(serde_json::json!({"urgency": {"low": 0.3, "high": 0.7}})).unwrap();
    let report = evaluate(&[c], &[prediction(0.8, false)]).unwrap();
    let metrics = &report.groups["test/synthetic/test/score"];
    assert_eq!(metrics.accuracy, None);
    assert_eq!(metrics.hard_targets, 0);
}

fn choice_pair(kind: &str) -> (Vec<Case>, Vec<Prediction>) {
    let mut base = fixture();
    base.request.questions = serde_json::from_value(serde_json::json!({"urgency": {
        "type": "choice", "instructions": "Select the matching category.", "options": [
            {"id": "low", "description": "No deadline"},
            {"id": "high", "description": "Due today"}
        ]
    }}))
    .unwrap();
    let mut variant = base.clone();
    variant.id = "variant".into();
    variant.diagnostic = Some(
        serde_json::from_value(serde_json::json!({
            "kind": kind, "base_case_id": "case", "question_id": "urgency"
        }))
        .unwrap(),
    );
    if kind == "option_order" {
        if let tack_core::Question::Choice { options, .. } =
            variant.request.questions.get_mut("urgency").unwrap()
        {
            options.reverse();
        }
    } else {
        if let tack_core::Question::Choice { options, .. } =
            variant.request.questions.get_mut("urgency").unwrap()
        {
            options[0].description = "Due today".into();
            options[1].description = "No deadline".into();
        }
        variant
            .targets
            .get_mut("urgency")
            .unwrap()
            .insert("low".into(), 1.0);
        variant
            .targets
            .get_mut("urgency")
            .unwrap()
            .insert("high".into(), 0.0);
    }
    let first = prediction(0.8, false);
    let mut second = prediction(if kind == "option_order" { 0.8 } else { 0.2 }, true);
    second.case_id = "variant".into();
    (vec![base, variant], vec![first, second])
}

#[test]
fn measures_paired_option_invariance_and_criteria_response() {
    for kind in ["option_order", "changed_criteria"] {
        let (cases, predictions) = choice_pair(kind);
        let report = evaluate(&cases, &predictions).unwrap();
        let m = &report.diagnostics[&format!("test/synthetic/test/choice/{kind}")];
        assert_eq!(m.pairs, 1);
        assert_eq!(m.hard_target_pairs, 1);
        assert_eq!(m.both_correct, Some(1.0));
        assert_eq!(m.abstention_agreement, 0.0);
        assert_eq!(
            m.top_label_agreement,
            if kind == "option_order" { 1.0 } else { 0.0 }
        );
        assert!(
            (m.mean_total_variation - if kind == "option_order" { 0.0 } else { 0.6 }).abs() < 1e-10
        );
    }
    let (cases, mut predictions) = choice_pair("changed_criteria");
    predictions[1].answers = predictions[0].answers.clone();
    let report = evaluate(&cases, &predictions).unwrap();
    assert_eq!(
        report.diagnostics["test/synthetic/test/choice/changed_criteria"].both_correct,
        Some(0.0)
    );
}

#[test]
fn option_order_ties_follow_each_requests_order() {
    let (cases, mut predictions) = choice_pair("option_order");
    for p in &mut predictions {
        p.answers = prediction(0.5, false).answers;
    }
    let report = evaluate(&cases, &predictions).unwrap();
    let m = &report.diagnostics["test/synthetic/test/choice/option_order"];
    assert_eq!(m.mean_total_variation, 0.0);
    assert_eq!(m.top_label_agreement, 0.0);
    assert_eq!(m.both_correct, Some(0.0));
}

#[test]
fn rejects_invalid_pair_links_and_semantics() {
    let (cases, predictions) = choice_pair("option_order");
    for edit in 0..6 {
        let mut bad = cases.clone();
        match edit {
            0 => bad[1].diagnostic.as_mut().unwrap().base_case_id = "missing".into(),
            1 => bad[1].diagnostic.as_mut().unwrap().base_case_id = "variant".into(),
            2 => bad[1].diagnostic.as_mut().unwrap().question_id = "missing".into(),
            3 => bad[1].request.state = "Other state".into(),
            4 => bad[1].family = "other family".into(),
            _ => bad[1].request.questions = bad[0].request.questions.clone(),
        }
        assert!(evaluate(&bad, &predictions).is_err());
    }
    let (mut cases, predictions) = choice_pair("changed_criteria");
    cases[1].targets = cases[0].targets.clone();
    assert!(evaluate(&cases, &predictions).is_err());
}

#[test]
fn digests_change_with_data_or_predictions_and_development_is_separate() {
    let mut c = fixture();
    c.split = tack_core::Split::Development;
    let p = prediction(0.8, false);
    let report = evaluate(std::slice::from_ref(&c), std::slice::from_ref(&p)).unwrap();
    assert!(report
        .groups
        .contains_key("development/synthetic/test/score"));
    c.request.state = "Different input".into();
    let changed = evaluate(&[c], &[p]).unwrap();
    assert_ne!(report.digests.data_sha256, changed.digests.data_sha256);
    assert_eq!(
        report.digests.predictions_sha256,
        changed.digests.predictions_sha256
    );
    let changed = evaluate(&[fixture()], &[prediction(0.7, false)]).unwrap();
    assert_ne!(
        report.digests.predictions_sha256,
        changed.digests.predictions_sha256
    );
}

#[test]
fn strict_parser_rejects_nested_duplicates_trailing_json_and_excessive_depth() {
    assert!(tack_core::parse_json::<serde_json::Value>(r#"{"x":[{"a":1,"a":2}]}"#).is_err());
    assert!(tack_core::parse_json::<serde_json::Value>("{} {}").is_err());
    let deep = format!("{}0{}", "[".repeat(150), "]".repeat(150));
    assert!(tack_core::parse_json::<serde_json::Value>(&deep).is_err());
    let value = tack_core::parse_json::<serde_json::Value>(
        r#"{"a":[null,true,-2,18446744073709551615,0.5,"text"]}"#,
    )
    .unwrap();
    assert_eq!(value["a"][3].as_u64(), Some(u64::MAX));
}

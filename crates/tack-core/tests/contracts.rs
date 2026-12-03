use tack_core::{validate_dataset, Case, Request};

fn case(id: &str, split: &str, family: &str, state: &str) -> Case {
    serde_json::from_value(serde_json::json!({
        "id": id, "split": split, "family": family,
        "source": {"kind": "synthetic", "dataset": "test", "revision": "v1", "license": "Apache-2.0", "url": "local:test"},
        "request": {"version": 1, "state": state, "questions": {
            "route": {"type": "choice", "instructions": "Select the matching category.",
                "options": [{"id": "a", "description": "Payments"}, {"id": "b", "description": "Technical errors"}]}
        }},
        "targets": {"route": {"a": 1.0, "b": 0.0}}
    })).unwrap()
}

#[test]
fn accepts_caller_defined_options_and_soft_targets() {
    let mut c = case("one", "train", "routing", "Payment failed.");
    c.targets.get_mut("route").unwrap().insert("a".into(), 0.7);
    c.targets.get_mut("route").unwrap().insert("b".into(), 0.3);
    c.validate().unwrap();
}

#[test]
fn rejects_invalid_distribution_and_missing_labels() {
    let mut c = case("one", "train", "routing", "Payment failed.");
    c.targets.get_mut("route").unwrap().insert("b".into(), 0.5);
    assert!(c.validate().is_err());
    c.targets.get_mut("route").unwrap().remove("b");
    assert!(c.validate().is_err());
}

#[test]
fn rejects_duplicate_option_ids_and_unknown_fields() {
    let c = case("one", "train", "routing", "Payment failed.");
    let mut value = serde_json::to_value(c.request).unwrap();
    value["questions"]["route"]["options"][1]["id"] = "a".into();
    let request: Request = serde_json::from_value(value.clone()).unwrap();
    assert!(request.validate().is_err());
    value["questions"]["route"]["typo"] = true.into();
    assert!(serde_json::from_value::<Request>(value).is_err());
}

#[test]
fn rejects_family_and_state_leakage_across_splits() {
    let one = case("one", "train", "routing", "Payment failed.");
    let two = case("two", "test", "routing", "Different payment text.");
    assert!(validate_dataset(&[one.clone(), two]).is_err());
    let two = case("two", "test", "different", "  PAYMENT   failed.  ");
    assert!(validate_dataset(&[one, two]).is_err());
}

#[test]
fn permits_related_variants_within_one_split() {
    let one = case("one", "test", "routing", "Payment failed.");
    let two = case("two", "test", "routing", "Payment failed.");
    assert_eq!(validate_dataset(&[one, two]).unwrap().cases, 2);
}

#[test]
fn validates_yes_no_and_ordered_score_contracts() {
    let mut c = case("one", "train", "routing", "Payment failed.");
    c.request.questions = serde_json::from_value(serde_json::json!({
        "refund": {"type": "yes_no", "instructions": "Does the customer request a refund?"},
        "urgency": {"type": "score", "instructions": "Rate urgency using this scale.", "levels": [
            {"id": "low", "description": "No deadline", "value": 0.0},
            {"id": "high", "description": "Due today", "value": 2.0}
        ]}
    }))
    .unwrap();
    c.targets = serde_json::from_value(serde_json::json!({
        "refund": {"no": 1.0, "yes": 0.0}, "urgency": {"low": 0.0, "high": 1.0}
    }))
    .unwrap();
    c.validate().unwrap();
    let mut value = serde_json::to_value(c.request).unwrap();
    value["questions"]["urgency"]["levels"][1]["value"] = 0.0.into();
    assert!(serde_json::from_value::<Request>(value)
        .unwrap()
        .validate()
        .is_err());
}

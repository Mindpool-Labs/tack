use tack_core::{decide, Answer, ConfidenceControls, DecisionStatus, Question, UncertainReason};

#[test]
fn whole_request_requires_exact_controls_and_answers() {
    let mut input: tack_core::DecisionInput = serde_json::from_value(serde_json::json!({
        "request":{"version":1,"state":"load=8","questions":{
            "first":{"type":"yes_no","instructions":"Is load positive?"},
            "last":{"type":"yes_no","instructions":"Is load negative?"}
        }}, "controls":{
            "first":{"minimum_top_probability":0.8,"minimum_margin":0.1},
            "last":{"minimum_top_probability":0.8,"minimum_margin":0.1}
        }
    }))
    .unwrap();
    let mut answers: std::collections::BTreeMap<String, Answer> = [
        (
            "first".into(),
            Answer {
                probabilities: [("no".into(), 0.1), ("yes".into(), 0.9)].into(),
                abstained: false,
            },
        ),
        (
            "last".into(),
            Answer {
                probabilities: [("no".into(), 0.6), ("yes".into(), 0.4)].into(),
                abstained: false,
            },
        ),
    ]
    .into();
    let results = input.decide(&answers).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(
        results["first"].status,
        DecisionStatus::Selected {
            label: "yes".into()
        }
    );
    assert_eq!(
        results["last"].status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::BelowProbability
        }
    );
    answers
        .get_mut("last")
        .unwrap()
        .probabilities
        .insert("yes".into(), 0.5);
    assert!(input.decide(&answers).is_err());
    answers.remove("last");
    assert!(input.decide(&answers).is_err());
    input
        .controls
        .insert("extra".into(), ConfidenceControls::default());
    assert!(input.validate().is_err());
    input.controls.remove("extra");
    input.controls.get_mut("last").unwrap().minimum_margin = -1.0;
    assert!(input.validate().is_err());
    input.controls.remove("last");
    assert!(input.validate().is_err());
}

fn question() -> Question {
    serde_json::from_value(
        serde_json::json!({"type":"score", "instructions":"Rate load", "levels":[
            {"id":"low","description":"Low load","value":-2.0},
            {"id":"high","description":"High load","value":8.0}
        ]}),
    )
    .unwrap()
}

fn answer(low: f64, high: f64) -> Answer {
    Answer {
        probabilities: [("low".into(), low), ("high".into(), high)].into(),
        abstained: false,
    }
}

#[test]
fn accepts_threshold_equality_and_retains_expected_score() {
    let result = decide(
        &question(),
        &answer(0.25, 0.75),
        &ConfidenceControls {
            minimum_top_probability: 0.75,
            minimum_margin: 0.5,
        },
    )
    .unwrap();
    assert_eq!(
        result.status,
        DecisionStatus::Selected {
            label: "high".into()
        }
    );
    assert_eq!(result.expected_score, Some(5.5));
    assert_eq!(result.top_probability, 0.75);
    assert_eq!(result.margin, 0.5);
    assert_eq!(result.probabilities, answer(0.25, 0.75).probabilities);
}

#[test]
fn uncertain_results_have_reasons_and_keep_distributions() {
    for (probabilities, controls, reason) in [
        (
            answer(0.5, 0.5),
            ConfidenceControls::default(),
            UncertainReason::TiedTopLabels,
        ),
        (
            answer(0.25, 0.75),
            ConfidenceControls {
                minimum_top_probability: 0.8,
                minimum_margin: 0.0,
            },
            UncertainReason::BelowProbability,
        ),
        (
            answer(0.25, 0.75),
            ConfidenceControls {
                minimum_top_probability: 0.0,
                minimum_margin: 0.6,
            },
            UncertainReason::BelowMargin,
        ),
    ] {
        let result = decide(&question(), &probabilities, &controls).unwrap();
        assert_eq!(result.status, DecisionStatus::Uncertain { reason });
        assert_eq!(result.probabilities, probabilities.probabilities);
        assert!(result.expected_score.is_some());
    }
    let mut abstained = answer(0.0, 1.0);
    abstained.abstained = true;
    assert_eq!(
        decide(&question(), &abstained, &ConfidenceControls::default())
            .unwrap()
            .status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::CallerAbstained
        }
    );
}

#[test]
fn rejects_invalid_controls_and_distributions_before_deciding() {
    for invalid in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        for controls in [
            ConfidenceControls {
                minimum_top_probability: invalid,
                minimum_margin: 0.0,
            },
            ConfidenceControls {
                minimum_top_probability: 0.0,
                minimum_margin: invalid,
            },
        ] {
            assert!(decide(&question(), &answer(0.0, 1.0), &controls).is_err());
        }
    }
    assert!(decide(
        &question(),
        &answer(0.4, 0.4),
        &ConfidenceControls::default()
    )
    .is_err());
    let mut missing = answer(0.0, 1.0);
    missing.probabilities.remove("low");
    assert!(decide(&question(), &missing, &ConfidenceControls::default()).is_err());
}

#[test]
fn choice_and_yes_no_results_have_no_score() {
    for question in [
        serde_json::from_value(serde_json::json!({"type":"yes_no","instructions":"Is it ready?"}))
            .unwrap(),
        serde_json::from_value(
            serde_json::json!({"type":"choice","instructions":"Choose", "options":[
            {"id":"no","description":"Not ready"},{"id":"yes","description":"Ready"}]}),
        )
        .unwrap(),
    ] {
        let answer = Answer {
            probabilities: [("no".into(), 0.1), ("yes".into(), 0.9)].into(),
            abstained: false,
        };
        let result = decide(&question, &answer, &ConfidenceControls::default()).unwrap();
        assert_eq!(
            result.status,
            DecisionStatus::Selected {
                label: "yes".into()
            }
        );
        assert_eq!(result.expected_score, None);
    }
}

#[test]
fn margin_uses_runner_up_and_result_is_independent_of_option_order() {
    let mut question: Question = serde_json::from_value(serde_json::json!({
        "type":"choice", "instructions":"Choose the best match", "options":[
            {"id":"tiny","description":"Tiny"}, {"id":"top","description":"Top"},
            {"id":"runner","description":"Runner"}
        ]
    }))
    .unwrap();
    let answer = Answer {
        probabilities: [
            ("tiny".into(), 0.0625),
            ("top".into(), 0.5625),
            ("runner".into(), 0.375),
        ]
        .into(),
        abstained: false,
    };
    for _ in 0..2 {
        let result = decide(&question, &answer, &ConfidenceControls::default()).unwrap();
        assert_eq!(result.margin, 0.1875);
        assert_eq!(
            result.status,
            DecisionStatus::Selected {
                label: "top".into()
            }
        );
        if let Question::Choice { options, .. } = &mut question {
            options.reverse();
        }
    }
}

#[test]
fn rejects_invalid_question_even_when_caller_abstains() {
    let mut question = question();
    if let Question::Score { levels, .. } = &mut question {
        levels[1].value = levels[0].value;
    }
    let mut answer = answer(0.0, 1.0);
    answer.abstained = true;
    assert!(decide(&question, &answer, &ConfidenceControls::default()).is_err());
}

#[test]
fn competing_uncertainty_reasons_have_fixed_priority() {
    let controls = ConfidenceControls {
        minimum_top_probability: 1.0,
        minimum_margin: 1.0,
    };
    let mut probabilities = answer(0.5, 0.5);
    probabilities.abstained = true;
    assert_eq!(
        decide(&question(), &probabilities, &controls)
            .unwrap()
            .status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::CallerAbstained
        }
    );
    probabilities.abstained = false;
    assert_eq!(
        decide(&question(), &probabilities, &controls)
            .unwrap()
            .status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::TiedTopLabels
        }
    );
    assert_eq!(
        decide(&question(), &answer(0.25, 0.75), &controls)
            .unwrap()
            .status,
        DecisionStatus::Uncertain {
            reason: UncertainReason::BelowProbability
        }
    );
}

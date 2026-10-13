use std::collections::BTreeMap;
use tack_core::{fit_temperature, temperature_probabilities, CalibrationExample};

fn scores() -> BTreeMap<String, f64> {
    BTreeMap::from([("no".into(), 0.0), ("yes".into(), 4.0_f64.ln())])
}

#[test]
fn temperature_one_preserves_softmax_and_positive_temperature_preserves_order() {
    let probabilities = temperature_probabilities(&scores(), 1.0).unwrap();
    assert!((probabilities["yes"] - 0.8).abs() < 1e-12);
    let scaled = temperature_probabilities(&scores(), 2.0).unwrap();
    assert!((scaled["yes"] - 2.0 / 3.0).abs() < 1e-12);
    assert!(scaled["yes"] > scaled["no"]);
    assert!((scaled.values().sum::<f64>() - 1.0).abs() < 1e-12);
    let offset: BTreeMap<_, _> = scores()
        .into_iter()
        .map(|(id, score)| (id, score + 1000.0))
        .collect();
    let shifted = temperature_probabilities(&offset, 2.0).unwrap();
    assert!((shifted["yes"] - scaled["yes"]).abs() < 1e-12);
}

#[test]
fn fitted_temperature_matches_binary_frequency_oracle_and_soft_targets() {
    let example = CalibrationExample {
        log_scores: scores(),
        targets: BTreeMap::from([("no".into(), 0.25), ("yes".into(), 0.75)]),
    };
    let fit = fit_temperature(std::slice::from_ref(&example)).unwrap();
    let expected = 4.0_f64.ln() / 3.0_f64.ln();
    assert!((fit.temperature - expected).abs() < 1e-6);
    assert!(fit.after_nll < fit.before_nll);
    assert!(!fit.at_bound);
    let expected_loss = -0.75 * 0.75_f64.ln() - 0.25 * 0.25_f64.ln();
    assert!((fit.after_nll - expected_loss).abs() < 1e-12);
    let hard: Vec<_> = (0..4)
        .map(|i| CalibrationExample {
            log_scores: scores(),
            targets: BTreeMap::from([
                ("no".into(), f64::from(i == 0)),
                ("yes".into(), f64::from(i != 0)),
            ]),
        })
        .collect();
    let hard_fit = fit_temperature(&hard).unwrap();
    assert!((hard_fit.temperature - fit.temperature).abs() < 1e-6);
    assert_eq!(hard_fit.observations, 4);
}

#[test]
fn equal_scores_keep_identity_and_fit_reports_a_bound_for_perfect_targets() {
    let mut example = CalibrationExample {
        log_scores: BTreeMap::from([("no".into(), 0.0), ("yes".into(), 0.0)]),
        targets: BTreeMap::from([("no".into(), 0.0), ("yes".into(), 1.0)]),
    };
    let fit = fit_temperature(std::slice::from_ref(&example)).unwrap();
    assert_eq!(fit.temperature, 1.0);
    assert_eq!(fit.before_nll, fit.after_nll);
    example.log_scores = scores();
    let fit = fit_temperature(&[example]).unwrap();
    assert!(fit.at_bound);
    assert_eq!(fit.temperature, 0.05);
    assert!(fit.after_nll <= fit.before_nll);
}

#[test]
fn invalid_temperatures_scores_targets_and_empty_fit_fail() {
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY, 0.049, 20.1] {
        assert!(temperature_probabilities(&scores(), temperature).is_err());
    }
    assert!(fit_temperature(&[]).is_err());
    let mut invalid = scores();
    invalid.insert("yes".into(), f64::NAN);
    assert!(temperature_probabilities(&invalid, 1.0).is_err());
    assert!(temperature_probabilities(&BTreeMap::new(), 1.0).is_err());
    invalid.insert("yes".into(), f64::MAX);
    invalid.insert("no".into(), -f64::MAX);
    assert!(temperature_probabilities(&invalid, 1.0).is_err());
    for targets in [
        BTreeMap::from([("yes".into(), 1.0)]),
        BTreeMap::from([("no".into(), -0.1), ("yes".into(), 1.1)]),
        BTreeMap::from([("no".into(), 0.1), ("yes".into(), 0.1)]),
    ] {
        assert!(fit_temperature(&[CalibrationExample {
            log_scores: scores(),
            targets
        }])
        .is_err());
    }
}

#[test]
fn multiclass_fit_matches_known_temperature_and_is_deterministic() {
    let example = CalibrationExample {
        log_scores: BTreeMap::from([
            ("one".into(), 0.0),
            ("two".into(), 4.0_f64.ln()),
            ("four".into(), 16.0_f64.ln()),
        ]),
        targets: BTreeMap::from([
            ("one".into(), 1.0 / 7.0),
            ("two".into(), 2.0 / 7.0),
            ("four".into(), 4.0 / 7.0),
        ]),
    };
    let fit = fit_temperature(std::slice::from_ref(&example)).unwrap();
    assert!((fit.temperature - 2.0).abs() < 1e-6);
    let repeated = fit_temperature(std::slice::from_ref(&example)).unwrap();
    assert_eq!(fit.temperature.to_bits(), repeated.temperature.to_bits());
    let probabilities = temperature_probabilities(&example.log_scores, fit.temperature).unwrap();
    for (label, expected) in example.targets {
        assert!((probabilities[&label] - expected).abs() < 1e-7);
    }
}

#[test]
fn complete_label_limit_underflow_and_example_limit_are_explicit() {
    let mut wide: BTreeMap<_, _> = (0..256).map(|i| (format!("label-{i}"), 0.0)).collect();
    let probabilities = temperature_probabilities(&wide, 1.0).unwrap();
    assert_eq!(probabilities.len(), 256);
    assert!(probabilities.values().all(|p| *p == 1.0 / 256.0));
    wide.insert("extra".into(), 0.0);
    assert!(temperature_probabilities(&wide, 1.0).is_err());
    let extreme = BTreeMap::from([("no".into(), -1000.0), ("yes".into(), 0.0)]);
    let probabilities = temperature_probabilities(&extreme, 0.05).unwrap();
    assert_eq!(probabilities["no"], 0.0);
    assert_eq!(probabilities["yes"], 1.0);
    let empty = CalibrationExample {
        log_scores: BTreeMap::new(),
        targets: BTreeMap::new(),
    };
    assert!(fit_temperature(&vec![empty; 50_001])
        .unwrap_err()
        .0
        .contains("50000"));
}

#[test]
fn upper_bound_and_finite_score_loss_do_not_hide_probability_underflow() {
    let example = CalibrationExample {
        log_scores: BTreeMap::from([("no".into(), -100_000.0), ("yes".into(), 0.0)]),
        targets: BTreeMap::from([("no".into(), 1.0), ("yes".into(), 0.0)]),
    };
    let fit = fit_temperature(std::slice::from_ref(&example)).unwrap();
    assert_eq!(fit.temperature, 20.0);
    assert!(fit.at_bound);
    assert_eq!(fit.before_nll, 100_000.0);
    assert_eq!(fit.after_nll, 5_000.0);
    let probabilities = temperature_probabilities(&example.log_scores, fit.temperature).unwrap();
    assert_eq!(probabilities["no"], 0.0);
    assert_eq!(probabilities["yes"], 1.0);
}

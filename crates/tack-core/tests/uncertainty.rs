use tack_core::{family_uncertainty, FamilyCounts};

#[test]
fn related_cases_do_not_create_independent_evidence() {
    let clustered = family_uncertainty(&[FamilyCounts {
        hard_targets: 100,
        selected: 100,
        correct: 100,
    }])
    .unwrap();
    assert_eq!(clustered.effective_families, Some(1.0));
    let interval = clustered.expected_hard_target_coverage.unwrap();
    assert_eq!((interval.lower, interval.upper), (0.0, 1.0));
    let interval = clustered.ratio_of_expected_totals.unwrap();
    assert_eq!((interval.lower, interval.upper), (0.0, 1.0));
    let independent = family_uncertainty(&vec![
        FamilyCounts {
            hard_targets: 1,
            selected: 1,
            correct: 1
        };
        100
    ])
    .unwrap();
    assert_eq!(independent.effective_families, Some(100.0));
    assert!(independent.expected_hard_target_coverage.unwrap().lower > 0.85);
    assert!(independent.ratio_of_expected_totals.unwrap().lower > 0.85);
}

#[test]
fn ratio_bounds_use_both_expected_totals_and_handle_no_selections() {
    let families: Vec<_> = (0..1000)
        .map(|index| FamilyCounts {
            hard_targets: 1,
            selected: usize::from(index < 800),
            correct: usize::from(index < 760),
        })
        .collect();
    let bounds = family_uncertainty(&families).unwrap();
    let radius = (80.0_f64.ln() / 2000.0).sqrt();
    let coverage = bounds.expected_hard_target_coverage.unwrap();
    assert!((coverage.lower - (0.8 - radius)).abs() < 1e-12);
    assert!((coverage.upper - (0.8 + radius)).abs() < 1e-12);
    let accuracy = bounds.ratio_of_expected_totals.unwrap();
    assert!((accuracy.lower - (0.76 - radius) / (0.8 + radius)).abs() < 1e-12);
    assert!((accuracy.upper - ((0.76 + radius) / (0.8 - radius)).min(1.0)).abs() < 1e-12);
    let empty = family_uncertainty(&[]).unwrap();
    assert!(empty.expected_hard_target_coverage.is_none());
    assert_eq!(empty.unavailable_reason, Some("no_hard_targets"));
    let abstained = family_uncertainty(&[FamilyCounts {
        hard_targets: 100,
        selected: 0,
        correct: 0,
    }])
    .unwrap();
    assert!(abstained.expected_hard_target_coverage.is_some());
    assert!(abstained.ratio_of_expected_totals.is_none());
    assert_eq!(
        abstained.unavailable_reason,
        Some("no_selected_hard_targets")
    );
}

#[test]
fn family_bounds_reject_invalid_counts_and_excess_work() {
    for family in [
        FamilyCounts {
            hard_targets: 0,
            selected: 0,
            correct: 0,
        },
        FamilyCounts {
            hard_targets: 1,
            selected: 2,
            correct: 0,
        },
        FamilyCounts {
            hard_targets: 2,
            selected: 1,
            correct: 2,
        },
        FamilyCounts {
            hard_targets: usize::MAX,
            selected: 0,
            correct: 0,
        },
    ] {
        assert!(family_uncertainty(&[family]).is_err());
    }
    assert!(family_uncertainty(&vec![
        FamilyCounts {
            hard_targets: 1,
            selected: 0,
            correct: 0
        };
        50_001
    ])
    .is_err());
    assert!(family_uncertainty(
        &[FamilyCounts {
            hard_targets: 30_000,
            selected: 0,
            correct: 0
        }; 2]
    )
    .is_err());
}

#[test]
fn unequal_sizes_and_exact_independent_family_outcomes_have_conservative_bounds() {
    let unequal = family_uncertainty(&[
        FamilyCounts {
            hard_targets: 99,
            selected: 99,
            correct: 99,
        },
        FamilyCounts {
            hard_targets: 1,
            selected: 1,
            correct: 1,
        },
    ])
    .unwrap();
    assert!((unequal.effective_families.unwrap() - 10_000.0 / 9802.0).abs() < 1e-12);
    assert_eq!(unequal.expected_hard_target_coverage.unwrap().lower, 0.0);
    let mut covered = 0;
    // Eight independent equally likely {abstained, wrong, correct} families.
    // Exact enumeration is a separate oracle for this finite experiment.
    for outcome in 0..3usize.pow(8) {
        let mut remaining = outcome;
        let families: Vec<_> = (0..8)
            .map(|_| {
                let state = remaining % 3;
                remaining /= 3;
                FamilyCounts {
                    hard_targets: 1,
                    selected: usize::from(state > 0),
                    correct: usize::from(state == 2),
                }
            })
            .collect();
        let bounds = family_uncertainty(&families).unwrap();
        let coverage = bounds.expected_hard_target_coverage.unwrap();
        if coverage.lower <= 2.0 / 3.0
            && coverage.upper >= 2.0 / 3.0
            && bounds
                .ratio_of_expected_totals
                .is_some_and(|accuracy| accuracy.lower <= 0.5 && accuracy.upper >= 0.5)
        {
            covered += 1;
        }
    }
    assert!(covered as f64 / 3usize.pow(8) as f64 >= 0.95);
}

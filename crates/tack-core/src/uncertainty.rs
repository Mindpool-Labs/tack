//! Conservative family-level bounds; independence is an assumption, not a data check.
use crate::{require, ValidationError};
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct FamilyCounts {
    pub hard_targets: usize,
    pub selected: usize,
    pub correct: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProbabilityInterval {
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FamilyUncertainty {
    pub method: &'static str,
    pub confidence_level: f64,
    pub confidence_scope: &'static str,
    pub assumptions: &'static str,
    /// N^2 / sum(n_f^2); descriptive, not an independence test.
    pub effective_families: Option<f64>,
    /// E[S] / N with fixed hard-target family sizes.
    pub expected_hard_target_coverage: Option<ProbabilityInterval>,
    /// E[C] / E[S] when E[S] > 0; not E[C/S].
    pub ratio_of_expected_totals: Option<ProbabilityInterval>,
    pub unavailable_reason: Option<&'static str>,
}

/// Each family's selected and correct-selected totals lie in [0, n_f].
/// Hoeffding plus a union bound covers both expected totals with probability
/// at least 0.95 within one group, under the stated assumptions. No guarantee
/// is made simultaneously across source/mode groups or for enterprise data.
pub fn family_uncertainty(families: &[FamilyCounts]) -> Result<FamilyUncertainty, ValidationError> {
    require(
        families.len() <= 50_000,
        "uncertainty exceeds 50000 families",
    )?;
    let mut total = 0usize;
    let mut selected = 0usize;
    let mut correct = 0usize;
    let mut squares = 0.0;
    for family in families {
        require(
            (1..=50_000).contains(&family.hard_targets)
                && family.correct <= family.selected
                && family.selected <= family.hard_targets,
            "invalid uncertainty family counts",
        )?;
        total += family.hard_targets;
        require(total <= 50_000, "uncertainty exceeds 50000 hard targets")?;
        selected += family.selected;
        correct += family.correct;
        let size = family.hard_targets as f64;
        squares += size * size;
    }
    let mut result = FamilyUncertainty {
        method:"family-hoeffding-two-totals-v1", confidence_level:0.95,
        confidence_scope:"within_one_group_not_across_groups",
        assumptions:"independent families; fixed family sizes and group membership; model and fit fixed independently of test outcomes",
        effective_families:None, expected_hard_target_coverage:None,
        ratio_of_expected_totals:None, unavailable_reason:Some("no_hard_targets"),
    };
    if total == 0 {
        return Ok(result);
    }
    let n = total as f64;
    let radius = (0.5 * squares * (4.0_f64 / 0.05).ln()).sqrt();
    let selected_lower = (selected as f64 - radius).max(0.0);
    let selected_upper = (selected as f64 + radius).min(n);
    let correct_lower = (correct as f64 - radius).max(0.0);
    let correct_upper = (correct as f64 + radius).min(n);
    result.effective_families = Some(n * n / squares);
    result.expected_hard_target_coverage = Some(ProbabilityInterval {
        lower: selected_lower / n,
        upper: selected_upper / n,
    });
    if selected == 0 {
        result.unavailable_reason = Some("no_selected_hard_targets");
    } else {
        result.unavailable_reason = None;
        result.ratio_of_expected_totals = Some(if selected_lower == 0.0 {
            ProbabilityInterval {
                lower: 0.0,
                upper: 1.0,
            }
        } else {
            ProbabilityInterval {
                lower: correct_lower / selected_upper,
                upper: (correct_upper / selected_lower).min(1.0),
            }
        });
    }
    Ok(result)
}

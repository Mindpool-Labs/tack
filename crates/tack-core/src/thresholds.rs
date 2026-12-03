//! Source-separated calibration threshold selection and development diagnostics.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    decide, fit_calibration, require, Answer, CalibrationArtifact, CalibrationModel,
    CalibrationScores, Case, ConfidenceControls, DecisionStatus, SourceKind, Split,
    ValidationError,
};

const MAX_CELLS: usize = 4_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThresholdRequirements {
    pub minimum_selective_accuracy: f64,
    pub minimum_coverage: f64,
}

impl ThresholdRequirements {
    pub fn validate(&self) -> Result<(), ValidationError> {
        for value in [self.minimum_selective_accuracy, self.minimum_coverage] {
            require(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "threshold requirements must be finite and in [0, 1]",
            )?;
        }
        Ok(())
    }
}

/// Minimum selective accuracy at which acting on a confident decision breaks even under
/// Bowline economics. With `R = switch_error_cost / efficient_saving`, a correct switch
/// saves `efficient_saving` and a wrong one costs `switch_error_cost`, so the expected value
/// `p * saving - (1 - p) * cost` is positive exactly when `p > p* = R / (1 + R)`.
///
/// Both inputs must be finite and strictly positive, in the same cost unit. The result is
/// strictly inside `(0, 1)`; a ratio so extreme that `p*` rounds to 0 or 1 is rejected.
pub fn break_even_selective_accuracy(
    switch_error_cost: f64,
    efficient_saving: f64,
) -> Result<f64, ValidationError> {
    for value in [switch_error_cost, efficient_saving] {
        require(
            value.is_finite() && value > 0.0,
            "switch error cost and efficient saving must be finite and positive",
        )?;
    }
    let ratio = switch_error_cost / efficient_saving;
    require(
        ratio.is_finite() && ratio > 0.0,
        "cost ratio must be finite and positive",
    )?;
    let accuracy = ratio / (1.0 + ratio);
    require(
        accuracy > 0.0 && accuracy < 1.0,
        "break-even selective accuracy must be strictly between 0 and 1",
    )?;
    Ok(accuracy)
}

impl ThresholdRequirements {
    /// Requirements whose `minimum_selective_accuracy` is the Bowline break-even `p*`.
    pub fn from_bowline_economics(
        switch_error_cost: f64,
        efficient_saving: f64,
        minimum_coverage: f64,
    ) -> Result<Self, ValidationError> {
        let requirements = Self {
            minimum_selective_accuracy: break_even_selective_accuracy(
                switch_error_cost,
                efficient_saving,
            )?,
            minimum_coverage,
        };
        requirements.validate()?;
        Ok(requirements)
    }
}

impl Default for ThresholdRequirements {
    fn default() -> Self {
        Self {
            minimum_selective_accuracy: 0.95,
            minimum_coverage: 0.8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThresholdGroup {
    pub source_kind: SourceKind,
    pub dataset: String,
    pub hard_targets: usize,
    pub soft_targets: usize,
    pub hard_target_families: usize,
    pub selected: Option<usize>,
    pub correct: Option<usize>,
    pub coverage: Option<f64>,
    pub selective_accuracy: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeThresholds {
    pub controls: Option<ConfidenceControls>,
    /// No hard targets, or no pair satisfying all hard-target source groups.
    pub failure: Option<String>,
    pub groups: Vec<ThresholdGroup>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThresholdSelection {
    pub format: String,
    pub split: Split,
    pub model: CalibrationModel,
    pub calibration_artifact_sha256: String,
    pub requirements: ThresholdRequirements,
    pub search: String,
    pub feasible: bool,
    pub modes: BTreeMap<String, ModeThresholds>,
}

/// Development-only support diagnostic. Controls are search results, not a fitted
/// calibration artifact or evidence of accepted quality.
#[derive(Debug, Serialize)]
pub struct DevelopmentConfidenceSupport {
    pub format: &'static str,
    pub split: Split,
    pub calibrated: bool,
    pub quality_accepted: bool,
    pub requirements: ThresholdRequirements,
    pub search: &'static str,
    pub feasible: bool,
    pub modes: BTreeMap<String, ModeThresholds>,
    pub digests: crate::EvaluationDigests,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_sha256: Option<crate::InputDigests>,
}

/// Check whether supplied development probabilities can support the requested
/// accuracy and coverage for every hard-target source group within each mode.
/// No temperature is fitted. Calibration and final-test records are rejected.
pub fn development_confidence_support(
    cases: &[Case],
    predictions: &[crate::Prediction],
    requirements: &ThresholdRequirements,
) -> Result<DevelopmentConfidenceSupport, ValidationError> {
    requirements.validate()?;
    require(!cases.is_empty(), "development confidence needs cases")?;
    require(
        cases.iter().all(|case| case.split == Split::Development),
        "confidence support accepts development cases only",
    )?;
    // Native evaluation checks every case, target, answer, label and probability,
    // and provides the exact typed record/prediction digests.
    let evaluation = crate::evaluate(cases, predictions)?;
    let by_id: BTreeMap<_, _> = predictions
        .iter()
        .map(|p| (p.case_id.as_str(), p))
        .collect();
    let mut modes: BTreeMap<String, BTreeMap<(String, String), Group>> = BTreeMap::new();
    for case in cases {
        let prediction = by_id[case.id.as_str()];
        for (id, question) in &case.request.questions {
            let source = match case.source.kind {
                SourceKind::Public => "public",
                SourceKind::Synthetic => "synthetic",
            };
            let group = modes
                .entry(question.kind().into())
                .or_default()
                .entry((source.into(), case.source.dataset.clone()))
                .or_insert_with(|| Group {
                    result: ThresholdGroup {
                        source_kind: case.source.kind,
                        dataset: case.source.dataset.clone(),
                        hard_targets: 0,
                        soft_targets: 0,
                        hard_target_families: 0,
                        selected: None,
                        correct: None,
                        coverage: None,
                        selective_accuracy: None,
                    },
                    families: BTreeSet::new(),
                    observations: Vec::new(),
                });
            let target = &case.targets[id];
            let gold = target
                .iter()
                .find(|(_, p)| **p == 1.0)
                .map(|(label, _)| label);
            let Some(gold) =
                gold.filter(|gold| target.iter().all(|(label, p)| label == *gold || *p == 0.0))
            else {
                group.result.soft_targets += 1;
                continue;
            };
            group.result.hard_targets += 1;
            group.families.insert(case.family.clone());
            let decision = decide(
                question,
                &prediction.answers[id],
                &ConfidenceControls::default(),
            )?;
            let (selected, correct) = match decision.status {
                DecisionStatus::Selected { label } => (true, label == *gold),
                DecisionStatus::Uncertain { .. } => (false, false),
            };
            group.observations.push(Observation {
                probability: decision.top_probability,
                margin: decision.margin,
                selected,
                correct,
            });
        }
    }
    let mut remaining_cells = MAX_CELLS;
    let modes = modes
        .into_iter()
        .map(|(mode, groups)| {
            Ok((
                mode,
                select_mode(
                    groups.into_values().collect(),
                    requirements,
                    &mut remaining_cells,
                )?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, ValidationError>>()?;
    Ok(DevelopmentConfidenceSupport {
        format: "tack-development-confidence-support-v1",
        split: Split::Development,
        calibrated: false,
        quality_accepted: false,
        requirements: requirements.clone(),
        search: "observed-probability-margin-v1",
        feasible: modes.values().all(|mode| mode.controls.is_some()),
        modes,
        digests: evaluation.digests,
        input_sha256: None,
    })
}

struct Observation {
    probability: f64,
    margin: f64,
    selected: bool,
    correct: bool,
}

/// Read bounded, strict saved selection JSON. The artifact and expected model must
/// come from the caller's trusted configuration. This validates local claims, not
/// the execution, optimality, or held-out quality of a fitting run.
pub fn load_threshold_selection(
    input: &str,
    artifact: &CalibrationArtifact,
    expected: &CalibrationModel,
) -> Result<ThresholdSelection, ValidationError> {
    require(
        input.len() <= 1024 * 1024,
        "threshold selection exceeds 1 MiB",
    )?;
    let selection: ThresholdSelection = crate::parse_json(input)
        .map_err(|error| ValidationError(format!("invalid threshold selection: {error}")))?;
    selection.validate(artifact, expected)?;
    Ok(selection)
}

impl ThresholdSelection {
    pub fn validate(
        &self,
        artifact: &CalibrationArtifact,
        expected: &CalibrationModel,
    ) -> Result<(), ValidationError> {
        artifact.validate(expected)?;
        self.requirements.validate()?;
        require(self.model == *expected, "threshold model identity mismatch")?;
        require(
            self.format == "tack-confidence-selection-v1"
                && self.split == Split::Calibration
                && self.search == "observed-probability-margin-v1",
            "unsupported threshold selection format, split, or search",
        )?;
        let bytes = serde_json::to_vec(artifact)
            .map_err(|_| ValidationError("cannot serialize calibration artifact".into()))?;
        require(
            self.calibration_artifact_sha256 == format!("{:x}", Sha256::digest(bytes)),
            "threshold calibration artifact digest mismatch",
        )?;
        require(
            self.modes.keys().eq(artifact.temperatures.keys()),
            "threshold selection requires exactly three decision modes",
        )?;
        require(
            self.feasible == self.modes.values().all(|mode| mode.controls.is_some()),
            "threshold feasibility marker mismatch",
        )?;
        for (name, mode) in &self.modes {
            require(
                !mode.groups.is_empty(),
                "threshold mode needs source groups",
            )?;
            let mut sources = BTreeSet::new();
            let mut observations = 0usize;
            let mut hard_total = 0usize;
            if let Some(controls) = &mode.controls {
                controls.validate()?;
                require(
                    mode.failure.is_none(),
                    "feasible threshold mode has a failure",
                )?;
            }
            for group in &mode.groups {
                crate::nonempty(&group.dataset, "threshold source dataset")?;
                require(
                    group
                        .dataset
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
                    "threshold dataset name must be an ASCII identifier",
                )?;
                let kind = match group.source_kind {
                    SourceKind::Public => "public",
                    SourceKind::Synthetic => "synthetic",
                };
                require(
                    sources.insert((kind, &group.dataset)),
                    "duplicate threshold source group",
                )?;
                // Bound each value before summing, including malicious usize maxima.
                require(
                    group.hard_targets <= 50_000 && group.soft_targets <= 50_000,
                    "invalid threshold observation count",
                )?;
                let count = group.hard_targets + group.soft_targets;
                require(count > 0, "empty threshold source group")?;
                observations += count;
                require(observations <= 50_000, "threshold exceeds 50000 questions")?;
                hard_total += group.hard_targets;
                require(
                    group.hard_target_families <= group.hard_targets
                        && (group.hard_target_families > 0) == (group.hard_targets > 0),
                    "invalid threshold family count",
                )?;
                if mode.controls.is_some() {
                    let (Some(selected), Some(correct)) = (group.selected, group.correct) else {
                        return Err(ValidationError(
                            "feasible threshold group needs counts".into(),
                        ));
                    };
                    require(
                        correct <= selected && selected <= group.hard_targets,
                        "invalid threshold selected/correct counts",
                    )?;
                    let coverage = (group.hard_targets > 0)
                        .then(|| selected as f64 / group.hard_targets as f64);
                    let accuracy = (selected > 0).then(|| correct as f64 / selected as f64);
                    require(
                        group.coverage == coverage && group.selective_accuracy == accuracy,
                        "threshold ratios do not match counts",
                    )?;
                    if group.hard_targets > 0 {
                        require(
                            selected > 0
                                && coverage.unwrap() >= self.requirements.minimum_coverage
                                && accuracy.unwrap()
                                    >= self.requirements.minimum_selective_accuracy,
                            "threshold source group fails requirements",
                        )?;
                    }
                } else {
                    require(
                        group.selected.is_none()
                            && group.correct.is_none()
                            && group.coverage.is_none()
                            && group.selective_accuracy.is_none(),
                        "infeasible threshold group has selected metrics",
                    )?;
                }
            }
            require(
                observations == artifact.temperatures[name].observations,
                "threshold/calibration observation counts mismatch",
            )?;
            if mode.controls.is_some() {
                require(
                    hard_total > 0,
                    "feasible threshold mode has no hard targets",
                )?;
            } else {
                let failure = if hard_total == 0 {
                    "no_hard_targets"
                } else {
                    "no_feasible_thresholds"
                };
                require(
                    mode.failure.as_deref() == Some(failure),
                    "threshold failure reason mismatch",
                )?;
            }
        }
        Ok(())
    }

    /// Apply only feasible saved controls. Caller controls can make the decision
    /// stricter; neither fitted threshold is reduced. Revalidate mutable metadata.
    pub fn effective_controls(
        &self,
        mode: &str,
        caller: &ConfidenceControls,
        artifact: &CalibrationArtifact,
        expected: &CalibrationModel,
    ) -> Result<ConfidenceControls, ValidationError> {
        self.validate(artifact, expected)?;
        caller.validate()?;
        require(self.feasible, "confidence selection is infeasible")?;
        let fitted = self
            .modes
            .get(mode)
            .and_then(|mode| mode.controls.as_ref())
            .ok_or_else(|| ValidationError("unknown confidence decision mode".into()))?;
        Ok(ConfidenceControls {
            minimum_top_probability: fitted
                .minimum_top_probability
                .max(caller.minimum_top_probability),
            minimum_margin: fitted.minimum_margin.max(caller.minimum_margin),
        })
    }
}

struct Group {
    result: ThresholdGroup,
    families: BTreeSet<String>,
    observations: Vec<Observation>,
}

fn coordinates(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values: Vec<_> = values.chain([0.0, 1.0]).collect();
    values.sort_by(f64::total_cmp);
    values.dedup_by(|a, b| *a == *b);
    values
}

// Complete upper-right suffix counts for inclusive probability and margin thresholds.
fn suffix(cells: &mut [(usize, usize)], rows: usize, columns: usize) {
    for row in (0..rows).rev() {
        for column in (0..columns).rev() {
            let index = row * columns + column;
            let below = if row + 1 < rows {
                cells[index + columns]
            } else {
                (0, 0)
            };
            let right = if column + 1 < columns {
                cells[index + 1]
            } else {
                (0, 0)
            };
            let diagonal = if row + 1 < rows && column + 1 < columns {
                cells[index + columns + 1]
            } else {
                (0, 0)
            };
            cells[index].0 = cells[index].0 + below.0 + right.0 - diagonal.0;
            cells[index].1 = cells[index].1 + below.1 + right.1 - diagonal.1;
        }
    }
}

fn select_mode(
    groups: Vec<Group>,
    requirements: &ThresholdRequirements,
    remaining_cells: &mut usize,
) -> Result<ModeThresholds, ValidationError> {
    if groups.iter().all(|group| group.result.hard_targets == 0) {
        return Ok(ModeThresholds {
            controls: None,
            failure: Some("no_hard_targets".into()),
            groups: groups.into_iter().map(|g| g.result).collect(),
        });
    }
    let probabilities = coordinates(
        groups
            .iter()
            .flat_map(|group| group.observations.iter().map(|o| o.probability)),
    );
    let margins = coordinates(
        groups
            .iter()
            .flat_map(|group| group.observations.iter().map(|o| o.margin)),
    );
    let count = probabilities
        .len()
        .checked_mul(margins.len())
        .ok_or_else(|| ValidationError("threshold search exceeds work limit".into()))?;
    let total = count
        .checked_mul(groups.len())
        .ok_or_else(|| ValidationError("threshold search exceeds work limit".into()))?;
    require(
        total <= *remaining_cells,
        "threshold search exceeds 4000000 source/grid cells",
    )?;
    *remaining_cells -= total;
    let tables: Vec<_> = groups
        .iter()
        .map(|group| {
            let mut cells = vec![(0usize, 0usize); count];
            for observation in &group.observations {
                if !observation.selected {
                    continue;
                } // Exact top ties stay uncertain.
                let row = probabilities
                    .binary_search_by(|p| p.total_cmp(&observation.probability))
                    .expect("observed coordinate");
                let column = margins
                    .binary_search_by(|m| m.total_cmp(&observation.margin))
                    .expect("observed coordinate");
                cells[row * margins.len() + column].0 += 1;
                cells[row * margins.len() + column].1 += usize::from(observation.correct);
            }
            suffix(&mut cells, probabilities.len(), margins.len());
            cells
        })
        .collect();
    let mut best: Option<(usize, usize)> = None;
    for index in 0..count {
        let mut selected_total = 0usize;
        let mut feasible = true;
        for (group, table) in groups.iter().zip(&tables) {
            if group.result.hard_targets == 0 {
                continue;
            }
            let (selected, correct) = table[index];
            selected_total += selected;
            if selected == 0
                || correct as f64 / (selected as f64) < requirements.minimum_selective_accuracy
                || selected as f64 / (group.result.hard_targets as f64)
                    < requirements.minimum_coverage
            {
                feasible = false;
                break;
            }
        }
        // Ascending probability, then margin: keep the first equal-coverage result.
        if feasible && best.is_none_or(|(_, previous)| selected_total > previous) {
            best = Some((index, selected_total));
        }
    }
    let controls = best.map(|(index, _)| ConfidenceControls {
        minimum_top_probability: probabilities[index / margins.len()],
        minimum_margin: margins[index % margins.len()],
    });
    let results = groups
        .into_iter()
        .zip(tables)
        .map(|(mut group, table)| {
            group.result.hard_target_families = group.families.len();
            if let Some((index, _)) = best {
                let (selected, correct) = table[index];
                group.result.selected = Some(selected);
                group.result.correct = Some(correct);
                group.result.coverage = (group.result.hard_targets > 0)
                    .then(|| selected as f64 / group.result.hard_targets as f64);
                group.result.selective_accuracy =
                    (selected > 0).then(|| correct as f64 / selected as f64);
            }
            group.result
        })
        .collect();
    Ok(ModeThresholds {
        failure: controls
            .is_none()
            .then_some("no_feasible_thresholds".into()),
        controls,
        groups: results,
    })
}

/// Recompute the deterministic calibration fit to verify exact artifact/input binding.
/// Search complete observed probability/margin boundaries, with no rounding or dropped cases.
/// These are fitting-set counts, not held-out quality or enterprise reliability evidence.
pub fn select_confidence_thresholds(
    cases: &[Case],
    scores: &CalibrationScores,
    artifact: &CalibrationArtifact,
    expected: &CalibrationModel,
    requirements: &ThresholdRequirements,
) -> Result<ThresholdSelection, ValidationError> {
    requirements.validate()?;
    artifact.validate(expected)?;
    let verified = fit_calibration(cases, scores, expected)?;
    let bytes = serde_json::to_vec(artifact)
        .map_err(|_| ValidationError("cannot serialize calibration artifact".into()))?;
    require(
        bytes
            == serde_json::to_vec(&verified)
                .map_err(|_| ValidationError("cannot serialize calibration artifact".into()))?,
        "threshold calibration artifact/input mismatch",
    )?;
    let mut modes: BTreeMap<String, BTreeMap<(String, String), Group>> = BTreeMap::new();
    for (case, scored) in cases
        .iter()
        .filter(|case| case.split == Split::Calibration)
        .zip(&scores.cases)
    {
        for (id, question) in &case.request.questions {
            let source = match case.source.kind {
                SourceKind::Public => "public",
                SourceKind::Synthetic => "synthetic",
            };
            let group = modes
                .entry(question.kind().into())
                .or_default()
                .entry((source.into(), case.source.dataset.clone()))
                .or_insert_with(|| Group {
                    result: ThresholdGroup {
                        source_kind: case.source.kind,
                        dataset: case.source.dataset.clone(),
                        hard_targets: 0,
                        soft_targets: 0,
                        hard_target_families: 0,
                        selected: None,
                        correct: None,
                        coverage: None,
                        selective_accuracy: None,
                    },
                    families: BTreeSet::new(),
                    observations: Vec::new(),
                });
            let gold = case.targets[id]
                .iter()
                .find(|(_, probability)| **probability == 1.0)
                .map(|(label, _)| label);
            let Some(gold) = gold.filter(|gold| {
                case.targets[id]
                    .iter()
                    .all(|(label, probability)| label == *gold || *probability == 0.0)
            }) else {
                group.result.soft_targets += 1;
                continue;
            };
            group.result.hard_targets += 1;
            group.families.insert(case.family.clone());
            let answer = Answer {
                probabilities: artifact.probabilities(question, &scored.questions[id], expected)?,
                abstained: false,
            };
            let decision = decide(question, &answer, &ConfidenceControls::default())?;
            let (selected, correct) = match decision.status {
                DecisionStatus::Selected { label } => (true, label == *gold),
                DecisionStatus::Uncertain { .. } => (false, false),
            };
            group.observations.push(Observation {
                probability: decision.top_probability,
                margin: decision.margin,
                selected,
                correct,
            });
        }
    }
    let mut remaining_cells = MAX_CELLS;
    let modes = modes
        .into_iter()
        .map(|(mode, groups)| {
            Ok((
                mode,
                select_mode(
                    groups.into_values().collect(),
                    requirements,
                    &mut remaining_cells,
                )?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>, ValidationError>>()?;
    Ok(ThresholdSelection {
        format: "tack-confidence-selection-v1".into(),
        split: Split::Calibration,
        model: expected.clone(),
        calibration_artifact_sha256: format!("{:x}", Sha256::digest(bytes)),
        requirements: requirements.clone(),
        search: "observed-probability-margin-v1".into(),
        feasible: modes.values().all(|mode| mode.controls.is_some()),
        modes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn break_even_accuracy_is_the_closed_form_cost_ratio() {
        // R = 19 gives the default 0.95 gate; R = 1 gives a coin flip.
        assert!((break_even_selective_accuracy(19.0, 1.0).unwrap() - 0.95).abs() < 1e-15);
        assert_eq!(break_even_selective_accuracy(1.0, 1.0).unwrap(), 0.5);
        assert_eq!(break_even_selective_accuracy(3.0, 1.0).unwrap(), 0.75);
        assert_eq!(break_even_selective_accuracy(1.0, 3.0).unwrap(), 0.25);
        // Only the ratio matters, not the cost unit.
        assert_eq!(
            break_even_selective_accuracy(0.0375, 0.0125).unwrap(),
            break_even_selective_accuracy(3.0, 1.0).unwrap()
        );
        let mut last = 0.0;
        for ratio in [1e-6, 0.01, 0.5, 1.0, 2.0, 99.0, 1e6] {
            let p = break_even_selective_accuracy(ratio, 1.0).unwrap();
            assert!(p > last && p < 1.0);
            // At p*, expected saving and expected error cost are equal.
            assert!((p * 1.0 - (1.0 - p) * ratio).abs() <= 1e-9 * ratio.max(1.0));
            last = p;
        }
    }

    #[test]
    fn break_even_accuracy_rejects_invalid_or_degenerate_inputs() {
        for (cost, saving) in [
            (0.0, 1.0),
            (1.0, 0.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::INFINITY, 1.0),
            (1.0, f64::INFINITY),
            (-0.0, 1.0),
            // The ratio overflows or underflows, or p* rounds to exactly 0 or 1.
            (f64::MAX, f64::MIN_POSITIVE),
            (f64::MIN_POSITIVE, f64::MAX),
            (1e17, 1.0),
        ] {
            assert!(
                break_even_selective_accuracy(cost, saving).is_err(),
                "{cost} / {saving}"
            );
        }
        let requirements = ThresholdRequirements::from_bowline_economics(19.0, 1.0, 0.8).unwrap();
        assert!((requirements.minimum_selective_accuracy - 0.95).abs() < 1e-15);
        assert_eq!(requirements.minimum_coverage, 0.8);
        assert!(ThresholdRequirements::from_bowline_economics(19.0, 1.0, 1.5).is_err());
        assert!(ThresholdRequirements::from_bowline_economics(0.0, 1.0, 0.8).is_err());
    }

    #[test]
    fn dense_search_refuses_excess_work_without_rounding_or_dropping_observations() {
        let group = Group {
            result: ThresholdGroup {
                source_kind: SourceKind::Synthetic,
                dataset: "fixture".into(),
                hard_targets: 2000,
                soft_targets: 0,
                hard_target_families: 0,
                selected: None,
                correct: None,
                coverage: None,
                selective_accuracy: None,
            },
            families: BTreeSet::new(),
            observations: (0..2000)
                .map(|index| Observation {
                    probability: 0.5 + (index + 1) as f64 / 4002.0,
                    margin: (index + 1) as f64 / 4002.0,
                    selected: true,
                    correct: true,
                })
                .collect(),
        };
        let mut remaining = MAX_CELLS;
        assert!(select_mode(
            vec![group],
            &ThresholdRequirements::default(),
            &mut remaining
        )
        .unwrap_err()
        .0
        .contains("4000000"));
    }
    #[test]
    fn successive_mode_searches_share_the_remaining_cell_budget() {
        let group = || Group {
            result: ThresholdGroup {
                source_kind: SourceKind::Synthetic,
                dataset: "fixture".into(),
                hard_targets: 2,
                soft_targets: 0,
                hard_target_families: 0,
                selected: None,
                correct: None,
                coverage: None,
                selective_accuracy: None,
            },
            families: BTreeSet::new(),
            observations: [(0.7, 0.2), (0.8, 0.3)]
                .into_iter()
                .map(|(probability, margin)| Observation {
                    probability,
                    margin,
                    selected: true,
                    correct: true,
                })
                .collect(),
        };
        let mut remaining = 16;
        assert!(select_mode(
            vec![group()],
            &ThresholdRequirements::default(),
            &mut remaining
        )
        .unwrap()
        .controls
        .is_some());
        assert_eq!(remaining, 0);
        assert!(select_mode(
            vec![group()],
            &ThresholdRequirements::default(),
            &mut remaining
        )
        .unwrap_err()
        .0
        .contains("4000000"));
    }
}

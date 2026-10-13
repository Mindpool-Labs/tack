//! Calibration-only, source-separated confidence threshold selection.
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

impl Default for ThresholdRequirements {
    fn default() -> Self {
        Self {
            minimum_selective_accuracy: 0.95,
            minimum_coverage: 0.8,
        }
    }
}

#[derive(Debug, Serialize)]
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

#[derive(Debug, Serialize)]
pub struct ModeThresholds {
    pub controls: Option<ConfidenceControls>,
    /// No hard targets, or no pair satisfying all hard-target source groups.
    pub failure: Option<&'static str>,
    pub groups: Vec<ThresholdGroup>,
}

#[derive(Debug, Serialize)]
pub struct ThresholdSelection {
    pub format: &'static str,
    pub split: Split,
    pub model: CalibrationModel,
    pub calibration_artifact_sha256: String,
    pub requirements: ThresholdRequirements,
    pub search: &'static str,
    pub feasible: bool,
    pub modes: BTreeMap<String, ModeThresholds>,
}

struct Observation {
    probability: f64,
    margin: f64,
    selected: bool,
    correct: bool,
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
            failure: Some("no_hard_targets"),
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
        failure: controls.is_none().then_some("no_feasible_thresholds"),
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
        format: "tack-confidence-selection-v1",
        split: Split::Calibration,
        model: expected.clone(),
        calibration_artifact_sha256: format!("{:x}", Sha256::digest(bytes)),
        requirements: requirements.clone(),
        search: "observed-probability-margin-v1",
        feasible: modes.values().all(|mode| mode.controls.is_some()),
        modes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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

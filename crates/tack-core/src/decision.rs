use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{contract::validate_distribution, require, Answer, Question, ValidationError};

/// Caller thresholds on the supplied distribution. They do not establish calibration.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceControls {
    pub minimum_top_probability: f64,
    pub minimum_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionStatus {
    Selected { label: String },
    Uncertain { reason: UncertainReason },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncertainReason {
    CallerAbstained,
    TiedTopLabels,
    BelowProbability,
    BelowMargin,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionResult {
    pub status: DecisionStatus,
    pub probabilities: BTreeMap<String, f64>,
    pub top_probability: f64,
    /// Difference between the highest and second-highest probabilities.
    pub margin: f64,
    /// Distribution expectation on the caller's scale, also retained when uncertain.
    pub expected_score: Option<f64>,
}

/// Apply caller controls to an existing answer. No inference, fitting, or authority grant.
/// Equality passes thresholds; exact top ties remain uncertain even with zero thresholds.
/// Reason precedence is caller abstention, tie, probability threshold, margin threshold.
pub fn decide(
    question: &Question,
    answer: &Answer,
    controls: &ConfidenceControls,
) -> Result<DecisionResult, ValidationError> {
    question.validate()?;
    for threshold in [controls.minimum_top_probability, controls.minimum_margin] {
        require(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "confidence thresholds must be finite and in [0, 1]",
        )?;
    }
    let labels = question.labels();
    validate_distribution(&labels, &answer.probabilities)?;
    let mut ranked = labels;
    ranked.sort_by(|left, right| {
        answer.probabilities[*right].total_cmp(&answer.probabilities[*left])
    });
    let top_probability = answer.probabilities[ranked[0]];
    let margin = top_probability - answer.probabilities[ranked[1]];
    let reason = if answer.abstained {
        Some(UncertainReason::CallerAbstained)
    } else if margin == 0.0 {
        Some(UncertainReason::TiedTopLabels)
    } else if top_probability < controls.minimum_top_probability {
        Some(UncertainReason::BelowProbability)
    } else if margin < controls.minimum_margin {
        Some(UncertainReason::BelowMargin)
    } else {
        None
    };
    let status = match reason {
        Some(reason) => DecisionStatus::Uncertain { reason },
        None => DecisionStatus::Selected {
            label: ranked[0].into(),
        },
    };
    let expected_score = match question {
        Question::Score { levels, .. } => Some(
            levels
                .iter()
                .map(|level| level.value * answer.probabilities[&level.id])
                .sum(),
        ),
        _ => None,
    };
    Ok(DecisionResult {
        status,
        probabilities: answer.probabilities.clone(),
        top_probability,
        margin,
        expected_score,
    })
}

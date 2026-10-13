//! Scalar temperature math. Dataset roles and model identity must be checked by callers.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{contract::validate_distribution, nonempty, require, ValidationError};

const MIN_TEMPERATURE: f64 = 0.05;
const MAX_TEMPERATURE: f64 = 20.0;
const MAX_EXAMPLES: usize = 50_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationExample {
    /// Complete finite sequence log scores, before label softmax.
    pub log_scores: BTreeMap<String, f64>,
    pub targets: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemperatureFit {
    pub temperature: f64,
    pub observations: usize,
    /// Mean target-weighted log-score NLL on these fitting examples only.
    pub before_nll: f64,
    pub after_nll: f64,
    pub at_bound: bool,
}

fn shifted(scores: &BTreeMap<String, f64>) -> Result<Vec<f64>, ValidationError> {
    require(
        (2..=256).contains(&scores.len()),
        "calibration needs 2..256 labels",
    )?;
    for (id, score) in scores {
        nonempty(id, "calibration label id")?;
        require(score.is_finite(), "calibration log scores must be finite")?;
    }
    let maximum = scores.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let values: Vec<_> = scores.values().map(|score| score - maximum).collect();
    // Bound arithmetic across all optimizer evaluations without clipping input scores.
    let limit = f64::MAX / (MAX_EXAMPLES as f64 * 20.0 * 256.0);
    require(
        values
            .iter()
            .all(|value| value.is_finite() && value.abs() <= limit),
        "calibration score range exceeds finite arithmetic capacity",
    )?;
    Ok(values)
}

/// Positive temperature preserves mathematical rankings and ties. Extreme values can
/// underflow small probabilities to zero; no probability floor or label truncation is used.
pub fn temperature_probabilities(
    log_scores: &BTreeMap<String, f64>,
    temperature: f64,
) -> Result<BTreeMap<String, f64>, ValidationError> {
    require(
        temperature.is_finite() && (MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&temperature),
        "temperature must be finite and in [0.05, 20]",
    )?;
    let weights: Vec<_> = shifted(log_scores)?
        .iter()
        .map(|score| (score / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let probabilities = log_scores
        .keys()
        .cloned()
        .zip(weights.into_iter().map(|weight| weight / total))
        .collect();
    validate_distribution(
        &log_scores.keys().map(String::as_str).collect::<Vec<_>>(),
        &probabilities,
    )?;
    Ok(probabilities)
}

struct Observation {
    scores: Vec<f64>,
    target_score: f64,
    target_mass: f64,
}

fn loss(examples: &[Observation], inverse_temperature: f64) -> Result<f64, ValidationError> {
    let total: f64 = examples
        .iter()
        .map(|example| {
            let log_normalizer = example
                .scores
                .iter()
                .map(|score| (score * inverse_temperature).exp())
                .sum::<f64>()
                .ln();
            example.target_mass * log_normalizer - inverse_temperature * example.target_score
        })
        .sum();
    let mean = total / examples.len() as f64;
    require(
        mean.is_finite() && mean >= 0.0,
        "calibration objective is not finite",
    )?;
    Ok(mean)
}

/// Minimize mean target-weighted NLL in bounded inverse-temperature space. This
/// objective is convex; 96 golden-section iterations give a deterministic scalar fit.
/// Include identity and both bounds explicitly. Keep identity when loss does not improve.
/// This function does not select populations, fit thresholds, or attest held-out quality.
pub fn fit_temperature(examples: &[CalibrationExample]) -> Result<TemperatureFit, ValidationError> {
    require(
        (1..=MAX_EXAMPLES).contains(&examples.len()),
        "calibration needs 1..50000 examples",
    )?;
    let observations: Vec<_> = examples
        .iter()
        .map(|example| {
            let scores = shifted(&example.log_scores)?;
            validate_distribution(
                &example
                    .log_scores
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                &example.targets,
            )?;
            let target_score = scores
                .iter()
                .zip(example.targets.values())
                .map(|(score, target)| score * target)
                .sum();
            Ok(Observation {
                scores,
                target_score,
                target_mass: example.targets.values().sum(),
            })
        })
        .collect::<Result<_, ValidationError>>()?;
    let before_nll = loss(&observations, 1.0)?;
    let mut best = (1.0, before_nll);
    let mut consider = |beta: f64| -> Result<f64, ValidationError> {
        let value = loss(&observations, beta)?;
        if value < best.1 {
            best = (beta, value);
        }
        Ok(value)
    };
    let mut lower = 1.0 / MAX_TEMPERATURE;
    let mut upper = 1.0 / MIN_TEMPERATURE;
    consider(lower)?;
    consider(upper)?;
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut left = upper - ratio * (upper - lower);
    let mut right = lower + ratio * (upper - lower);
    let mut left_loss = consider(left)?;
    let mut right_loss = consider(right)?;
    for _ in 0..96 {
        if left_loss <= right_loss {
            upper = right;
            right = left;
            right_loss = left_loss;
            left = upper - ratio * (upper - lower);
            left_loss = consider(left)?;
        } else {
            lower = left;
            left = right;
            left_loss = right_loss;
            right = lower + ratio * (upper - lower);
            right_loss = consider(right)?;
        }
    }
    Ok(TemperatureFit {
        temperature: 1.0 / best.0,
        observations: observations.len(),
        before_nll,
        after_nll: best.1,
        at_bound: best.0 == 1.0 / MAX_TEMPERATURE || best.0 == 1.0 / MIN_TEMPERATURE,
    })
}

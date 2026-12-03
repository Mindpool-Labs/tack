use super::{error, MAX_INPUT_TOKENS};
use tack_core::ValidationError;

pub const MAX_ANSWER_TOKENS: usize = 256;
pub const SCORE_FORMAT: &str = "tack-answer-sequence-logsum-v1";
/// Caller labels are shown and scored as single-token neutral markers.
pub const MARKER_SCORE_FORMAT: &str = "tack-marker-choice-v1";
/// Upper bound on markers, equal to the contract's per-question label limit.
pub const MAX_MARKERS: usize = 256;

/// Explicit label scoring protocol. Calibration binds the format name, so a fit made
/// under one protocol cannot validate under the other.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScoreFormat {
    /// Full JSON label sequence log-probability, one suffix pass per label token.
    #[default]
    SequenceLogsum,
    /// One marker token log-probability per label, all read from the last prompt logits.
    MarkerChoice,
}

impl ScoreFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::SequenceLogsum => SCORE_FORMAT,
            Self::MarkerChoice => MARKER_SCORE_FORMAT,
        }
    }

    pub fn parse(value: &str) -> Result<Self, ValidationError> {
        match value {
            SCORE_FORMAT => Ok(Self::SequenceLogsum),
            MARKER_SCORE_FORMAT => Ok(Self::MarkerChoice),
            _ => Err(error("unsupported score format")),
        }
    }
}

/// Fixed candidate order: `A`..`Z`, then `AA`..`ZZ`. The tokenizer decides which
/// candidates are single tokens; see `LocalTokenizer::with_score_format`.
pub fn marker_candidates() -> impl Iterator<Item = String> {
    let letters = || (b'A'..=b'Z').map(char::from);
    letters()
        .map(String::from)
        .chain(letters().flat_map(move |a| letters().map(move |b| format!("{a}{b}"))))
}

pub fn answer_text(id: &str) -> Result<String, ValidationError> {
    serde_json::to_string(id)
        .map(|text| text.replace('<', "\\u003c").replace('>', "\\u003e"))
        .map_err(|_| error("label cannot be serialized"))
}

pub fn validate_sequence_budget(
    prompt: usize,
    answer: usize,
    context: usize,
) -> Result<(), ValidationError> {
    if !(1..=MAX_INPUT_TOKENS).contains(&prompt)
        || !(1..=MAX_ANSWER_TOKENS).contains(&answer)
        || prompt
            .checked_add(answer)
            .is_none_or(|total| total > context)
    {
        return Err(error("prompt and answer exceed the scoring token budgets"));
    }
    Ok(())
}

pub fn token_log_probability(logits: &[f32], target: u32) -> Result<f64, ValidationError> {
    Ok(token_log_probabilities(logits, &[target])?[0])
}

/// Full-vocabulary log-probabilities of several targets from one logits row.
/// The log-sum-exp is computed once, so each target costs one lookup.
pub fn token_log_probabilities(
    logits: &[f32],
    targets: &[u32],
) -> Result<Vec<f64>, ValidationError> {
    if logits.is_empty()
        || targets.is_empty()
        || targets
            .iter()
            .any(|target| *target as usize >= logits.len())
        || logits.iter().any(|x| !x.is_finite())
    {
        return Err(error("invalid vocabulary logits or target token"));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|x| (*x as f64 - max).exp()).sum();
    let log_sum = sum.ln();
    Ok(targets
        .iter()
        .map(|target| logits[*target as usize] as f64 - max - log_sum)
        .collect())
}

pub fn normalize_scores(scores: &[f64]) -> Result<Vec<f64>, ValidationError> {
    if scores.is_empty() || scores.iter().any(|x| !x.is_finite()) {
        return Err(error("answer sequence scores must be nonempty and finite"));
    }
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    Ok(weights.iter().map(|x| x / sum).collect())
}

use super::{error, MAX_INPUT_TOKENS};
use tack_core::ValidationError;

pub const MAX_ANSWER_TOKENS: usize = 256;
pub const SCORE_FORMAT: &str = "tack-answer-sequence-logsum-v1";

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
    if logits.is_empty() || target as usize >= logits.len() || logits.iter().any(|x| !x.is_finite())
    {
        return Err(error("invalid vocabulary logits or target token"));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|x| (*x as f64 - max).exp()).sum();
    Ok(logits[target as usize] as f64 - max - sum.ln())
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

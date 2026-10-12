use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    contract::validate_distribution, require, validate_dataset, Case, DiagnosticKind, Question,
    SourceKind, Split, ValidationError,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub probabilities: BTreeMap<String, f64>,
    /// Records the caller's decision to abstain. The evaluator does not grant authority.
    pub abstained: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    pub case_id: String,
    pub answers: BTreeMap<String, Answer>,
}

#[derive(Debug, Serialize)]
pub struct EvaluationReport {
    pub version: u32,
    /// Groups never pool splits, source datasets, or decision modes.
    pub groups: BTreeMap<String, Metrics>,
    pub diagnostics: BTreeMap<String, PairMetrics>,
    pub digests: EvaluationDigests,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_sha256: Option<InputDigests>,
}

#[derive(Debug, Serialize)]
pub struct EvaluationDigests {
    pub encoding: &'static str,
    pub data_sha256: String,
    pub predictions_sha256: String,
}

#[derive(Debug, Serialize)]
pub struct InputDigests {
    pub data: String,
    /// None for generated uniform predictions, which have no input file.
    pub predictions: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PairMetrics {
    pub pairs: usize,
    pub mean_total_variation: f64,
    pub top_label_agreement: f64,
    pub abstention_agreement: f64,
    pub hard_target_pairs: usize,
    pub both_correct: Option<f64>,
}

#[derive(Default)]
struct PairAccumulator {
    pairs: usize,
    variation: f64,
    top_agreed: usize,
    abstention_agreed: usize,
    hard: usize,
    both_correct: usize,
}

impl PairAccumulator {
    fn finish(self) -> PairMetrics {
        PairMetrics {
            pairs: self.pairs,
            mean_total_variation: self.variation / self.pairs as f64,
            top_label_agreement: self.top_agreed as f64 / self.pairs as f64,
            abstention_agreement: self.abstention_agreed as f64 / self.pairs as f64,
            hard_target_pairs: self.hard,
            both_correct: (self.hard > 0).then(|| self.both_correct as f64 / self.hard as f64),
        }
    }
}

fn top_label<'a>(question: &'a Question, answer: &Answer) -> &'a str {
    let labels = question.labels();
    let mut top = labels[0];
    for label in labels {
        if answer.probabilities[label] > answer.probabilities[top] {
            top = label;
        }
    }
    top
}

fn hard_target(target: &BTreeMap<String, f64>) -> bool {
    target.values().all(|&p| p == 0.0 || p == 1.0)
        && target.values().filter(|&&p| p == 1.0).count() == 1
}

fn group_key(case: &Case, question: &Question) -> String {
    let split = match case.split {
        Split::Train => "train",
        Split::Development => "development",
        Split::Calibration => "calibration",
        Split::Test => "test",
    };
    let kind = match case.source.kind {
        SourceKind::Public => "public",
        SourceKind::Synthetic => "synthetic",
    };
    format!("{split}/{kind}/{}/{}", case.source.dataset, question.kind())
}

fn records_digest<T: Serialize>(records: &[T]) -> Result<String, ValidationError> {
    let bytes = serde_json::to_vec(records)
        .map_err(|_| ValidationError("records cannot be serialized".into()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

#[derive(Debug, Serialize)]
pub struct Metrics {
    pub questions: usize,
    pub hard_targets: usize,
    pub accuracy: Option<f64>,
    pub brier: f64,
    /// None means infinite loss; zero_target_probability states how many answers caused it.
    pub log_loss: Option<f64>,
    pub zero_target_probability: usize,
    pub score_mae: Option<f64>,
    pub coverage: f64,
    pub selective_accuracy: Option<f64>,
}

#[derive(Default)]
struct Accumulator {
    questions: usize,
    hard_targets: usize,
    correct: usize,
    brier: f64,
    log_loss: f64,
    infinite: usize,
    score_error: f64,
    scores: usize,
    accepted: usize,
    accepted_hard: usize,
    accepted_correct: usize,
}

impl Accumulator {
    fn finish(self) -> Metrics {
        Metrics {
            questions: self.questions,
            hard_targets: self.hard_targets,
            accuracy: (self.hard_targets > 0)
                .then(|| self.correct as f64 / self.hard_targets as f64),
            brier: self.brier / self.questions as f64,
            log_loss: (self.infinite == 0).then(|| self.log_loss / self.questions as f64),
            zero_target_probability: self.infinite,
            score_mae: (self.scores > 0).then(|| self.score_error / self.scores as f64),
            coverage: self.accepted as f64 / self.questions as f64,
            selective_accuracy: (self.accepted_hard > 0)
                .then(|| self.accepted_correct as f64 / self.accepted_hard as f64),
        }
    }
}

pub fn evaluate(
    cases: &[Case],
    predictions: &[Prediction],
) -> Result<EvaluationReport, ValidationError> {
    validate_dataset(cases)?;
    require(
        cases.len() == predictions.len(),
        "need exactly one prediction per case",
    )?;
    let mut by_id = BTreeMap::new();
    for prediction in predictions {
        require(
            by_id
                .insert(prediction.case_id.as_str(), prediction)
                .is_none(),
            "duplicate prediction case id",
        )?;
    }
    let mut groups = BTreeMap::<String, Accumulator>::new();
    for case in cases {
        let prediction = by_id
            .get(case.id.as_str())
            .ok_or_else(|| ValidationError("missing case prediction".into()))?;
        require(
            prediction.answers.len() == case.request.questions.len(),
            "prediction must cover every question",
        )?;
        for (id, question) in &case.request.questions {
            let answer = prediction
                .answers
                .get(id)
                .ok_or_else(|| ValidationError("missing question prediction".into()))?;
            let labels = question.labels();
            validate_distribution(&labels, &answer.probabilities)?;
            let target = &case.targets[id];
            let key = group_key(case, question);
            let totals = groups.entry(key).or_default();
            totals.questions += 1;
            totals.accepted += usize::from(!answer.abstained);
            let mut top = labels[0];
            let mut infinite = false;
            for label in &labels {
                let p = answer.probabilities[*label];
                let t = target[*label];
                totals.brier += (p - t).powi(2);
                if t > 0.0 {
                    if p == 0.0 {
                        infinite = true;
                    } else {
                        totals.log_loss -= t * p.ln();
                    }
                }
                // Ties use the caller's label order, never map iteration order.
                if p > answer.probabilities[top] {
                    top = label;
                }
            }
            totals.infinite += usize::from(infinite);
            if hard_target(target) {
                let correct = target[top] == 1.0;
                totals.hard_targets += 1;
                totals.correct += usize::from(correct);
                if !answer.abstained {
                    totals.accepted_hard += 1;
                    totals.accepted_correct += usize::from(correct);
                }
            }
            if let Question::Score { levels, .. } = question {
                let predicted: f64 = levels
                    .iter()
                    .map(|level| level.value * answer.probabilities[&level.id])
                    .sum();
                let expected: f64 = levels
                    .iter()
                    .map(|level| level.value * target[&level.id])
                    .sum();
                totals.score_error += (predicted - expected).abs();
                totals.scores += 1;
            }
        }
    }
    let cases_by_id: BTreeMap<_, _> = cases.iter().map(|case| (case.id.as_str(), case)).collect();
    let mut diagnostics = BTreeMap::<String, PairAccumulator>::new();
    for case in cases {
        let Some(pair) = &case.diagnostic else {
            continue;
        };
        let base = cases_by_id[pair.base_case_id.as_str()];
        let question = &case.request.questions[&pair.question_id];
        let original = &base.request.questions[&pair.question_id];
        let answer = &by_id[case.id.as_str()].answers[&pair.question_id];
        let base_answer = &by_id[base.id.as_str()].answers[&pair.question_id];
        let kind = match pair.kind {
            DiagnosticKind::OptionOrder => "option_order",
            DiagnosticKind::ChangedCriteria => "changed_criteria",
        };
        let totals = diagnostics
            .entry(format!("{}/{kind}", group_key(case, question)))
            .or_default();
        totals.pairs += 1;
        totals.variation += question
            .labels()
            .iter()
            .map(|label| (answer.probabilities[*label] - base_answer.probabilities[*label]).abs())
            .sum::<f64>()
            / 2.0;
        let top = top_label(question, answer);
        let base_top = top_label(original, base_answer);
        totals.top_agreed += usize::from(top == base_top);
        totals.abstention_agreed += usize::from(answer.abstained == base_answer.abstained);
        let target = &case.targets[&pair.question_id];
        let base_target = &base.targets[&pair.question_id];
        if hard_target(target) && hard_target(base_target) {
            totals.hard += 1;
            totals.both_correct += usize::from(target[top] == 1.0 && base_target[base_top] == 1.0);
        }
    }
    Ok(EvaluationReport {
        version: 2,
        digests: EvaluationDigests {
            encoding: "tack-serde-json-array-v1",
            data_sha256: records_digest(cases)?,
            predictions_sha256: records_digest(predictions)?,
        },
        input_sha256: None,
        diagnostics: diagnostics
            .into_iter()
            .map(|(key, value)| (key, value.finish()))
            .collect(),
        groups: groups
            .into_iter()
            .map(|(key, value)| (key, value.finish()))
            .collect(),
    })
}

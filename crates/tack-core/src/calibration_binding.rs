//! Calibration-only fitting contracts. Expected model identity must come from a trusted loader.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    fit_temperature, nonempty, require, temperature_probabilities, validate_dataset,
    CalibrationExample, Case, Request, Split, TemperatureFit, ValidationError,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationModel {
    pub model: String,
    pub revision: String,
    pub weights_sha256: String,
    pub tokenizer_sha256: String,
    pub template_sha256: String,
    pub system_sha256: String,
    pub training_manifest_sha256: Option<String>,
    pub input_format: String,
    pub score_format: String,
    pub tokenizer_version: String,
    pub runtime: String,
    pub device: String,
    pub precision: String,
    pub cpu_backend: String,
}

impl CalibrationModel {
    pub fn validate(&self) -> Result<(), ValidationError> {
        for text in [
            &self.model,
            &self.revision,
            &self.input_format,
            &self.score_format,
            &self.tokenizer_version,
            &self.runtime,
            &self.device,
            &self.precision,
            &self.cpu_backend,
        ] {
            nonempty(text, "calibration model identity")?;
        }
        for digest in [
            &self.weights_sha256,
            &self.tokenizer_sha256,
            &self.template_sha256,
            &self.system_sha256,
        ]
        .into_iter()
        .chain(self.training_manifest_sha256.as_ref())
        {
            require(
                digest.len() == 64
                    && digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "calibration identity needs lowercase SHA-256 digests",
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseLogScores {
    pub case_id: String,
    /// SHA-256 of the validated typed request serialized by serde_json.
    pub request_sha256: String,
    pub questions: BTreeMap<String, BTreeMap<String, f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationScores {
    pub model: CalibrationModel,
    /// Must match every calibration case in source order. No other split is admitted.
    pub cases: Vec<CaseLogScores>,
}

#[derive(Debug, Serialize)]
pub struct CalibrationArtifact {
    pub format: &'static str,
    pub split: Split,
    pub model: CalibrationModel,
    pub digest_encoding: &'static str,
    pub calibration_cases_sha256: String,
    pub scores_sha256: String,
    /// One equal-question-weight fit per decision mode, pooling its calibration sources.
    pub temperatures: BTreeMap<String, TemperatureFit>,
}

fn hash<T: Serialize + ?Sized>(value: &T) -> Result<String, ValidationError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|_| ValidationError("cannot hash calibration input".into()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

pub fn request_digest(request: &Request) -> Result<String, ValidationError> {
    request.validate()?;
    hash(request)
}

/// Validate all splits for isolation, then fit only complete calibration inputs.
/// This binds supplied scores to requests and a caller-verified fixed model identity.
/// It does not prove how supplied scores were produced or grant model quality acceptance.
pub fn fit_calibration(
    cases: &[Case],
    scores: &CalibrationScores,
    expected: &CalibrationModel,
) -> Result<CalibrationArtifact, ValidationError> {
    let summary = validate_dataset(cases)?;
    require(
        summary.splits.len() == 4
            && [
                Split::Train,
                Split::Development,
                Split::Calibration,
                Split::Test,
            ]
            .iter()
            .all(|split| summary.splits.contains_key(split)),
        "calibration needs all four dataset splits",
    )?;
    expected.validate()?;
    scores.model.validate()?;
    require(
        scores.model == *expected,
        "calibration model identity mismatch",
    )?;
    let selected: Vec<_> = cases
        .iter()
        .filter(|case| case.split == Split::Calibration)
        .collect();
    require(
        scores.cases.len() == selected.len(),
        "calibration score case count mismatch",
    )?;
    let mut populations: BTreeMap<String, Vec<CalibrationExample>> = BTreeMap::new();
    let mut questions = 0usize;
    for (case, scored) in selected.iter().zip(&scores.cases) {
        require(
            case.id == scored.case_id,
            "calibration score case ID or order mismatch",
        )?;
        require(
            request_digest(&case.request)? == scored.request_sha256,
            "calibration request digest mismatch",
        )?;
        require(
            case.request.questions.keys().eq(scored.questions.keys()),
            "calibration question IDs mismatch",
        )?;
        for (id, question) in &case.request.questions {
            questions += 1;
            require(
                questions <= 50_000,
                "calibration exceeds 50000 total questions",
            )?;
            let log_scores = &scored.questions[id];
            let labels = question.labels();
            require(
                log_scores.len() == labels.len()
                    && labels.iter().all(|label| log_scores.contains_key(*label)),
                "calibration score labels mismatch",
            )?;
            // Complete input admission precedes any fitting, including numeric limits.
            temperature_probabilities(log_scores, 1.0)?;
            populations
                .entry(question.kind().into())
                .or_default()
                .push(CalibrationExample {
                    log_scores: log_scores.clone(),
                    targets: case.targets[id].clone(),
                });
        }
    }
    require(
        populations.len() == 3
            && ["choice", "score", "yes_no"]
                .iter()
                .all(|kind| populations.contains_key(*kind)),
        "calibration requires all three decision modes",
    )?;
    let temperatures = populations
        .into_iter()
        .map(|(kind, examples)| Ok((kind, fit_temperature(&examples)?)))
        .collect::<Result<_, ValidationError>>()?;
    Ok(CalibrationArtifact {
        format: "tack-calibration-v1",
        split: Split::Calibration,
        model: expected.clone(),
        digest_encoding: "tack-serde-json-v1",
        calibration_cases_sha256: hash(&selected)?,
        scores_sha256: hash(scores)?,
        temperatures,
    })
}

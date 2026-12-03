use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{contract::validate_distribution, nonempty, require, Request, ValidationError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Development,
    Calibration,
    Test,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    Public,
    Synthetic,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub kind: SourceKind,
    pub dataset: String,
    pub revision: String,
    pub license: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    /// All source-record variants and synthetic task-family variants share this key.
    pub family: String,
    pub split: Split,
    pub source: Provenance,
    pub request: Request,
    pub targets: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<DiagnosticPair>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticKind {
    OptionOrder,
    ChangedCriteria,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticPair {
    pub kind: DiagnosticKind,
    pub base_case_id: String,
    pub question_id: String,
}

#[derive(Debug, Serialize)]
pub struct DatasetSummary {
    pub cases: usize,
    pub splits: BTreeMap<Split, usize>,
    pub questions: BTreeMap<String, usize>,
    pub sources: BTreeMap<String, usize>,
}

impl Case {
    pub fn validate(&self) -> Result<(), ValidationError> {
        nonempty(&self.id, "case id")?;
        nonempty(&self.family, "family")?;
        for (field, value) in [
            ("dataset", &self.source.dataset),
            ("revision", &self.source.revision),
            ("license", &self.source.license),
            ("source URL", &self.source.url),
        ] {
            nonempty(value, field)?;
        }
        require(
            self.source
                .dataset
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
            "dataset name must be an ASCII identifier",
        )?;
        self.request.validate()?;
        require(
            self.targets.len() == self.request.questions.len(),
            "targets must cover every question",
        )?;
        for (id, question) in &self.request.questions {
            let target = self
                .targets
                .get(id)
                .ok_or_else(|| ValidationError("missing question target".into()))?;
            validate_distribution(&question.labels(), target)?;
        }
        Ok(())
    }
}

fn normalized(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(text) => text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
            .into(),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(normalized).collect())
        }
        serde_json::Value::Object(fields) => serde_json::Value::Object(
            fields
                .iter()
                .map(|(k, v)| (k.clone(), normalized(v)))
                .collect(),
        ),
        value => value.clone(),
    }
}

pub fn validate_dataset(cases: &[Case]) -> Result<DatasetSummary, ValidationError> {
    require(!cases.is_empty(), "dataset must not be empty")?;
    let mut ids = std::collections::BTreeSet::new();
    let mut families = BTreeMap::new();
    let mut states = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let mut summary = DatasetSummary {
        cases: cases.len(),
        splits: BTreeMap::new(),
        questions: BTreeMap::new(),
        sources: BTreeMap::new(),
    };
    for case in cases {
        case.validate()
            .map_err(|error| ValidationError(format!("invalid case {}: {error}", case.id)))?;
        if let Some(previous) = sources.insert(&case.source.dataset, &case.source) {
            require(
                previous == &case.source,
                "dataset source metadata must be consistent",
            )?;
        }
        require(ids.insert(&case.id), "duplicate case id")?;
        if let Some(previous) = families.insert(&case.family, case.split) {
            require(
                previous == case.split,
                "family appears in more than one split",
            )?;
        }
        let state = serde_json::to_vec(&normalized(&case.request.state))
            .map_err(|_| ValidationError("state cannot be serialized".into()))?;
        let fingerprint = Sha256::digest(state);
        if let Some(previous) = states.insert(fingerprint.to_vec(), case.split) {
            require(
                previous == case.split,
                "normalized state appears in more than one split",
            )?;
        }
        *summary.splits.entry(case.split).or_default() += 1;
        *summary
            .sources
            .entry(case.source.dataset.clone())
            .or_default() += 1;
        for question in case.request.questions.values() {
            *summary.questions.entry(question.kind().into()).or_default() += 1;
        }
    }
    let by_id: BTreeMap<_, _> = cases.iter().map(|case| (case.id.as_str(), case)).collect();
    for case in cases {
        if let Some(pair) = &case.diagnostic {
            let base = by_id
                .get(pair.base_case_id.as_str())
                .ok_or_else(|| ValidationError("diagnostic base case is missing".into()))?;
            validate_pair(base, case, pair)?;
        }
    }
    Ok(summary)
}

fn validate_pair(
    base: &Case,
    variant: &Case,
    pair: &DiagnosticPair,
) -> Result<(), ValidationError> {
    require(
        base.id != variant.id && base.diagnostic.is_none(),
        "diagnostic must link to a distinct base case",
    )?;
    require(
        base.family == variant.family
            && base.split == variant.split
            && base.source == variant.source,
        "diagnostic pair must share family, split, and source",
    )?;
    require(
        base.request.state == variant.request.state
            && base.request.version == variant.request.version,
        "diagnostic pair must share state and request version",
    )?;
    let original = base
        .request
        .questions
        .get(&pair.question_id)
        .ok_or_else(|| ValidationError("diagnostic question is missing".into()))?;
    let changed = variant
        .request
        .questions
        .get(&pair.question_id)
        .ok_or_else(|| ValidationError("diagnostic question is missing".into()))?;
    let mut restored = variant.request.clone();
    restored
        .questions
        .insert(pair.question_id.clone(), original.clone());
    require(
        restored == base.request,
        "diagnostic may change only its named question",
    )?;
    for (id, target) in &base.targets {
        if id != &pair.question_id {
            require(
                variant.targets.get(id) == Some(target),
                "diagnostic may change only its named target",
            )?;
        }
    }
    match pair.kind {
        DiagnosticKind::OptionOrder => {
            let (
                crate::Question::Choice {
                    instructions: a,
                    options: x,
                },
                crate::Question::Choice {
                    instructions: b,
                    options: y,
                },
            ) = (original, changed)
            else {
                return Err(ValidationError(
                    "option-order diagnostic requires choice questions".into(),
                ));
            };
            let mut x_sorted = x.clone();
            let mut y_sorted = y.clone();
            x_sorted.sort_by(|a, b| a.id.cmp(&b.id));
            y_sorted.sort_by(|a, b| a.id.cmp(&b.id));
            require(
                a == b && x != y && x_sorted == y_sorted && base.targets == variant.targets,
                "option-order pair must change only option order",
            )?;
        }
        DiagnosticKind::ChangedCriteria => {
            let x: std::collections::BTreeSet<_> = original.labels().into_iter().collect();
            let y: std::collections::BTreeSet<_> = changed.labels().into_iter().collect();
            require(original.kind() == changed.kind() && x == y && original != changed
                && base.targets[&pair.question_id] != variant.targets[&pair.question_id],
                "changed-criteria pair needs changed question and target with the same mode and labels")?;
        }
    }
    Ok(())
}

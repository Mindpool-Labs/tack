use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{nonempty, require, ValidationError};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: u32,
    pub state: serde_json::Value,
    pub questions: BTreeMap<String, Question>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Question {
    Choice {
        instructions: String,
        options: Vec<ChoiceOption>,
    },
    Score {
        instructions: String,
        levels: Vec<ScoreLevel>,
    },
    YesNo {
        instructions: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceOption {
    pub id: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreLevel {
    pub id: String,
    pub description: String,
    pub value: f64,
}

impl Request {
    pub fn validate(&self) -> Result<(), ValidationError> {
        require(self.version == 1, "unsupported request version")?;
        require(
            !self.questions.is_empty() && self.questions.len() <= 32,
            "request needs 1..32 questions",
        )?;
        let valid_state = match &self.state {
            serde_json::Value::String(text) => !text.trim().is_empty(),
            serde_json::Value::Object(fields) => !fields.is_empty(),
            serde_json::Value::Array(items) => !items.is_empty(),
            _ => false,
        };
        require(valid_state, "state must be nonempty text, object, or array")?;
        // A byte limit bounds contract processing; a tokenizer must enforce model token limits later.
        let bytes = serde_json::to_vec(self)
            .map_err(|_| ValidationError("request cannot be serialized".into()))?;
        require(bytes.len() <= 131_072, "request exceeds 128 KiB")?;
        for (id, question) in &self.questions {
            nonempty(id, "question id")?;
            question.validate()?;
        }
        Ok(())
    }
}

impl Question {
    pub fn labels(&self) -> Vec<&str> {
        match self {
            Self::Choice { options, .. } => options.iter().map(|o| o.id.as_str()).collect(),
            Self::Score { levels, .. } => levels.iter().map(|l| l.id.as_str()).collect(),
            Self::YesNo { .. } => vec!["no", "yes"],
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Choice { .. } => "choice",
            Self::Score { .. } => "score",
            Self::YesNo { .. } => "yes_no",
        }
    }

    pub fn validate(&self) -> Result<(), ValidationError> {
        let instructions = match self {
            Self::Choice {
                instructions,
                options,
            } => {
                for option in options {
                    nonempty(&option.description, "option description")?;
                }
                instructions
            }
            Self::Score {
                instructions,
                levels,
            } => {
                for level in levels {
                    nonempty(&level.description, "level description")?;
                    require(
                        level.value.is_finite() && level.value.abs() <= 1_000_000.0,
                        "score values must be finite and within [-1000000, 1000000]",
                    )?;
                }
                require(
                    levels.windows(2).all(|pair| pair[0].value < pair[1].value),
                    "score values must be strictly increasing",
                )?;
                instructions
            }
            Self::YesNo { instructions } => instructions,
        };
        nonempty(instructions, "instructions")?;
        let labels = self.labels();
        require(
            (2..=256).contains(&labels.len()),
            "question needs 2..256 labels",
        )?;
        let mut ids = BTreeSet::new();
        for id in labels {
            nonempty(id, "label id")?;
            require(ids.insert(id), "duplicate label id")?;
        }
        Ok(())
    }
}

pub(crate) fn validate_distribution(
    labels: &[&str],
    distribution: &BTreeMap<String, f64>,
) -> Result<(), ValidationError> {
    require(
        distribution.len() == labels.len()
            && labels.iter().all(|label| distribution.contains_key(*label)),
        "distribution labels must exactly match the question",
    )?;
    require(
        distribution
            .values()
            .all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
        "probabilities must be finite and in [0, 1]",
    )?;
    require(
        (distribution.values().sum::<f64>() - 1.0).abs() <= 1e-6,
        "probabilities must sum to 1",
    )
}

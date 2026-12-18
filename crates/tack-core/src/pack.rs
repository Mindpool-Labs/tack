//! Versioned Decision Pack (`DecisionPackV1`) and fail-closed `bowline-tack-signals-v1` projection.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    nonempty, parse_json, require, ConfidenceControls, DecisionInput, DecisionResult,
    DecisionStatus, Question, Request, ValidationError,
};

pub const PACK_SCHEMA_VERSION: u32 = 1;
pub const SIGNAL_MAP_SCHEMA_VERSION: u32 = 1;
pub const MAX_PACK_BYTES: usize = 131_072;
pub const MAX_SIGNALS_PER_PROJECTION: usize = 8;

/// Exact 8-value content-free signal vocabulary shared with `bowline_core::routing::RoutingSignal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BowlineSignal {
    Exploration,
    Write,
    TestPassed,
    TestFailed,
    ToolError,
    NoProgress,
    CriticalError,
    ContextPressure,
}

impl BowlineSignal {
    /// Progress signals can unlock `efficient` routing in Bowline and must never be emitted
    /// from an `Uncertain` Tack result.
    pub fn is_progress_signal(self) -> bool {
        matches!(self, Self::Write | Self::TestPassed)
    }
}

/// Deterministic, fail-closed mapping from a Tack question's typed result to Bowline signals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BowlineSignalMapV1 {
    pub schema_version: u32,
    pub question_id: String,
    pub on_selected: BTreeMap<String, Vec<BowlineSignal>>,
    pub on_uncertain: Vec<BowlineSignal>,
}

impl BowlineSignalMapV1 {
    pub fn validate(&self, questions: &BTreeMap<String, Question>) -> Result<(), ValidationError> {
        require(
            self.schema_version == SIGNAL_MAP_SCHEMA_VERSION,
            "unsupported bowline signal map schema_version",
        )?;
        let question = questions.get(&self.question_id).ok_or_else(|| {
            ValidationError("bowline signal map references unknown question_id".into())
        })?;
        let valid_labels: BTreeSet<&str> = question.labels().into_iter().collect();
        require(
            !self.on_selected.is_empty(),
            "bowline signal map on_selected must not be empty",
        )?;
        for (label, signals) in &self.on_selected {
            require(
                valid_labels.contains(label.as_str()),
                "bowline signal map references unknown question label",
            )?;
            validate_signal_list(signals)?;
        }
        validate_signal_list(&self.on_uncertain)?;
        require(
            self.on_uncertain
                .iter()
                .all(|signal| !signal.is_progress_signal()),
            "bowline signal map on_uncertain must not emit progress signals (write or test-passed)",
        )?;
        Ok(())
    }

    /// Project a validated Tack decision map into canonical Bowline signals.
    /// Unknown labels or `Uncertain` outcomes always fail closed via `on_uncertain`.
    pub fn project(
        &self,
        decisions: &BTreeMap<String, DecisionResult>,
    ) -> Result<Vec<BowlineSignal>, ValidationError> {
        let decision = decisions.get(&self.question_id).ok_or_else(|| {
            ValidationError("decision missing question required by bowline signal map".into())
        })?;
        let raw = match &decision.status {
            DecisionStatus::Selected { label } => {
                self.on_selected.get(label).unwrap_or(&self.on_uncertain)
            }
            DecisionStatus::Uncertain { .. } => &self.on_uncertain,
        };
        Ok(dedupe_signals(raw))
    }
}

/// Versioned, hash-pinnable developer preset bundling typed questions, calibration bounds,
/// and optional `bowline-tack-signals-v1` projection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionPackV1 {
    pub schema_version: u32,
    pub pack_id: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authority: Option<crate::PackAuthority>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_identity_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_fit_sha256: Option<String>,
    #[serde(default)]
    pub allow_uncalibrated: bool,
    pub default_controls: BTreeMap<String, ConfidenceControls>,
    pub questions: BTreeMap<String, Question>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bowline_signal_map: Option<BowlineSignalMapV1>,
}

impl DecisionPackV1 {
    pub fn from_json_str(raw: &str) -> Result<Self, ValidationError> {
        require(raw.len() <= MAX_PACK_BYTES, "decision pack exceeds 128 KiB")?;
        let pack: Self = parse_json(raw).map_err(|err| {
            ValidationError(format!("invalid decision pack JSON ({:?})", err.classify()))
        })?;
        pack.validate()?;
        Ok(pack)
    }

    pub fn validate(&self) -> Result<(), ValidationError> {
        require(
            self.schema_version == PACK_SCHEMA_VERSION,
            "unsupported decision pack schema_version",
        )?;
        require(
            is_valid_pack_id(&self.pack_id),
            "pack_id must be 1..=64 lowercase ASCII letters, digits, '.', '_', or '-'",
        )?;
        nonempty(&self.description, "description")?;
        require(
            self.description.len() <= 1024,
            "description must not exceed 1024 bytes",
        )?;
        if let Some(digest) = &self.model_identity_sha256 {
            validate_sha256_hex(digest, "model_identity_sha256")?;
        }
        if let Some(digest) = &self.calibration_fit_sha256 {
            validate_sha256_hex(digest, "calibration_fit_sha256")?;
        }
        require(
            self.allow_uncalibrated || self.calibration_fit_sha256.is_some(),
            "decision pack requires calibration_fit_sha256 unless allow_uncalibrated is explicitly true",
        )?;
        require(
            !self.questions.is_empty() && self.questions.len() <= 32,
            "decision pack needs 1..32 questions",
        )?;
        for (id, question) in &self.questions {
            nonempty(id, "question id")?;
            question.validate()?;
        }
        require(
            self.default_controls.keys().eq(self.questions.keys()),
            "default_controls must exactly match question IDs",
        )?;
        for controls in self.default_controls.values() {
            controls.validate()?;
        }
        self.validate_advisory_manifest()?;
        if let Some(map) = &self.bowline_signal_map {
            map.validate(&self.questions)?;
        }
        let encoded = serde_json::to_vec(self)
            .map_err(|_| ValidationError("decision pack cannot be serialized".into()))?;
        require(
            encoded.len() <= MAX_PACK_BYTES,
            "decision pack exceeds 128 KiB",
        )?;
        Ok(())
    }

    /// Build a validated `DecisionInput` for runtime state. Caller-supplied controls can tighten
    /// pack defaults via `max(default, caller)`, but can never weaken them.
    pub fn build_decision_input(
        &self,
        state: serde_json::Value,
        caller_controls: Option<&BTreeMap<String, ConfidenceControls>>,
    ) -> Result<DecisionInput, ValidationError> {
        self.validate()?;
        self.validate_advisory_state(&state)?;
        let mut controls = self.default_controls.clone();
        if let Some(overrides) = caller_controls {
            for (id, caller) in overrides {
                caller.validate()?;
                let entry = controls.get_mut(id).ok_or_else(|| {
                    ValidationError("caller controls reference unknown question id".into())
                })?;
                entry.minimum_top_probability = entry
                    .minimum_top_probability
                    .max(caller.minimum_top_probability);
                entry.minimum_margin = entry.minimum_margin.max(caller.minimum_margin);
            }
        }
        let input = DecisionInput {
            request: Request {
                version: 1,
                state,
                questions: self.questions.clone(),
            },
            controls,
        };
        input.validate()?;
        Ok(input)
    }

    /// Project a pack's decision results to Bowline signals if the pack declares a mapping.
    pub fn project_bowline_signals(
        &self,
        decisions: &BTreeMap<String, DecisionResult>,
    ) -> Result<Option<Vec<BowlineSignal>>, ValidationError> {
        self.validate_advisory_manifest()?;
        match &self.bowline_signal_map {
            Some(map) => map.project(decisions).map(Some),
            None => Ok(None),
        }
    }

    /// Canonical SHA-256 digest over the validated pack JSON excluding the digest itself.
    pub fn digest(&self) -> Result<String, ValidationError> {
        self.validate()?;
        self.manifest_digest()
    }

    pub(crate) fn manifest_digest(&self) -> Result<String, ValidationError> {
        let mut manifest = self.clone();
        manifest.manifest_sha256 = None;
        let bytes = serde_json::to_vec(&manifest)
            .map_err(|_| ValidationError("decision pack cannot be serialized".into()))?;
        let mut hasher = Sha256::new();
        hasher.update(b"tack.decision.pack.v1\0");
        hasher.update(&bytes);
        Ok(format!("{:x}", hasher.finalize()))
    }
}

fn validate_signal_list(signals: &[BowlineSignal]) -> Result<(), ValidationError> {
    require(
        signals.len() <= MAX_SIGNALS_PER_PROJECTION,
        "bowline signal projection exceeds maximum signal count",
    )?;
    let mut seen = BTreeSet::new();
    for signal in signals {
        require(
            seen.insert(*signal),
            "bowline signal projection must not contain duplicate signals",
        )?;
    }
    Ok(())
}

fn dedupe_signals(signals: &[BowlineSignal]) -> Vec<BowlineSignal> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(signals.len());
    for signal in signals {
        if seen.insert(*signal) {
            out.push(*signal);
        }
    }
    out
}

fn is_valid_pack_id(value: &str) -> bool {
    (1..=64).contains(&value.len())
        && value.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
        && value
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

fn validate_sha256_hex(value: &str, field: &str) -> Result<(), ValidationError> {
    let valid = value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    require(
        valid,
        &format!("{field} must be 64 lowercase hexadecimal characters"),
    )
}

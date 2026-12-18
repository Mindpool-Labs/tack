//! Draft decision contracts and evaluation data checks. No inference backend yet.

mod advisory;
pub use advisory::PackAuthority;
mod calibration;
mod calibration_binding;
mod contract;
mod dataset;
mod decision;
mod evaluation;
mod json;
mod pack;
mod thresholds;
mod uncertainty;

pub use calibration::{
    fit_temperature, temperature_probabilities, CalibrationExample, TemperatureFit,
};
pub use calibration_binding::{
    fit_calibration, load_calibration, request_digest, CalibrationArtifact, CalibrationModel,
    CalibrationScores, CaseLogScores,
};
pub use contract::{ChoiceOption, Question, Request, ScoreLevel};
pub use dataset::{
    validate_dataset, Case, DatasetSummary, DiagnosticKind, DiagnosticPair, Provenance, SourceKind,
    Split,
};
pub use decision::{
    decide, ConfidenceControls, DecisionInput, DecisionResult, DecisionStatus, UncertainReason,
};
pub use evaluation::{
    evaluate, Answer, EvaluationDigests, EvaluationReport, InputDigests, Metrics, PairMetrics,
    Prediction,
};
pub use json::parse_json;
pub use pack::{
    BowlineSignal, BowlineSignalMapV1, DecisionPackV1, MAX_PACK_BYTES, MAX_SIGNALS_PER_PROJECTION,
    PACK_SCHEMA_VERSION, SIGNAL_MAP_SCHEMA_VERSION,
};
pub use thresholds::{
    break_even_selective_accuracy, development_confidence_support, load_threshold_selection,
    select_confidence_thresholds, DevelopmentConfidenceSupport, ModeThresholds, ThresholdGroup,
    ThresholdRequirements, ThresholdSelection,
};
pub use uncertainty::{family_uncertainty, FamilyCounts, FamilyUncertainty, ProbabilityInterval};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ValidationError(pub String);

pub(crate) fn require(condition: bool, message: &str) -> Result<(), ValidationError> {
    if condition {
        Ok(())
    } else {
        Err(ValidationError(message.into()))
    }
}

pub(crate) fn nonempty(value: &str, field: &str) -> Result<(), ValidationError> {
    require(
        !value.trim().is_empty(),
        &format!("{field} must not be empty"),
    )
}

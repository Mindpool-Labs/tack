//! Decision Pack loading, model/calibration binding, strict confidence controls, and
//! fail-closed `bowline-tack-signals-v1` projection.
//!
//! The runner is backend-neutral. A [`DecisionBackend`] scores a validated
//! [`DecisionInput`]; the runner then recomputes every decision against the strict
//! effective controls, so a backend can make a decision less certain but never more.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};
use tack_core::{
    Answer, BowlineSignal, CalibrationModel, ConfidenceControls, DecisionInput, DecisionPackV1,
    DecisionResult, DecisionStatus, Question, Request, UncertainReason, ValidationError,
    MAX_PACK_BYTES,
};

/// Reference pack that backs the `triage_failed_check` convenience tool.
pub const TRIAGE_PACK_ID: &str = "triage-ci-v1";
/// Question in the triage pack that carries the root-cause category.
pub const TRIAGE_QUESTION_ID: &str = "cause";
/// Category reported when the triage decision is `Uncertain`.
pub const TRIAGE_UNCLEAR_LABEL: &str = "unclear";
/// Upper bound on packs that one daemon registers.
pub const MAX_LOADED_PACKS: usize = 256;

fn invalid(message: impl Into<String>) -> ValidationError {
    ValidationError(message.into())
}

fn sha256_json<T: Serialize + ?Sized>(value: &T) -> Result<String, ValidationError> {
    let bytes = serde_json::to_vec(value).map_err(|_| invalid("cannot serialize digest input"))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

/// `model_identity_sha256` of a scoring pipeline: SHA-256 of the `serde_json` encoding of
/// its [`CalibrationModel`] (the `tack-serde-json-v1` digest encoding used by calibration).
pub fn model_identity_sha256(model: &CalibrationModel) -> Result<String, ValidationError> {
    model.validate()?;
    sha256_json(model)
}

/// `calibration_fit_sha256` of a confidence fit. Equals the runtime's
/// `AppliedConfidence::fit_sha256` for the same fit.
#[cfg(feature = "checkpoint")]
pub fn confidence_fit_sha256(fit: &tack_runtime::ConfidenceFit) -> Result<String, ValidationError> {
    sha256_json(fit)
}

/// Cheap identity of a backend. Available without loading model weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BackendIdentity {
    pub model_identity_sha256: String,
    /// Digest of the confidence fit the backend applies, if any.
    pub calibration_fit_sha256: Option<String>,
    pub device: String,
    pub precision: String,
    /// Proof of a verified release acceptance. Only `tack_runtime` creates the proof, from
    /// an acceptance that verified against the loaded release and the exact bytes of a
    /// feasible confidence fit. A manifest, a fit, or a backend cannot create one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acceptance: Option<tack_runtime::VerifiedReleaseAcceptance>,
}

impl BackendIdentity {
    /// True only while the identity holds a verified release acceptance proof.
    pub fn quality_accepted(&self) -> bool {
        self.acceptance.is_some()
    }

    /// SHA-256 of the verified release acceptance bytes. Present exactly when
    /// `quality_accepted` is true.
    pub fn acceptance_sha256(&self) -> Option<&str> {
        self.acceptance
            .as_ref()
            .map(tack_runtime::VerifiedReleaseAcceptance::acceptance_sha256)
    }
}

/// A local scoring backend. The daemon owns exactly one instance on one worker thread.
///
/// Implementations must apply their own calibration (if any) before returning decisions.
/// The runner re-applies the strict effective controls to the returned probabilities.
pub trait DecisionBackend {
    fn identity(&self) -> &BackendIdentity;
    /// Fitted control floor for `question`, or `None` when no fit is loaded.
    fn fitted_controls(
        &self,
        question: &Question,
    ) -> Result<Option<ConfidenceControls>, ValidationError>;
    fn is_loaded(&self) -> bool;
    /// Load weights. Must be idempotent.
    fn load(&mut self) -> Result<(), ValidationError>;
    /// Release weights. The next [`DecisionBackend::decide`] reloads them.
    fn unload(&mut self);
    fn decide(
        &mut self,
        input: &DecisionInput,
    ) -> Result<BTreeMap<String, DecisionResult>, ValidationError>;
}

/// A validated pack bound to one backend identity. Fields are read-only after binding.
#[derive(Debug, Clone, Serialize)]
pub struct LoadedPack {
    pack: DecisionPackV1,
    pack_sha256: String,
}

impl LoadedPack {
    pub fn pack(&self) -> &DecisionPackV1 {
        &self.pack
    }

    /// Digest computed when the pack was bound.
    pub fn pack_sha256(&self) -> &str {
        &self.pack_sha256
    }

    /// `true` only when the pack pins a calibration fit and that fit is the one in use.
    /// A pack without a pinned fit always reports `false`, even if the backend applies one.
    pub fn calibrated(&self) -> bool {
        self.pack.calibration_fit_sha256.is_some()
    }
}

/// Read and validate one pack file with a bounded read.
pub fn read_pack_file(path: &Path) -> Result<DecisionPackV1, ValidationError> {
    let file = std::fs::File::open(path).map_err(|_| invalid("cannot open decision pack"))?;
    let mut text = String::new();
    file.take(MAX_PACK_BYTES as u64 + 1)
        .read_to_string(&mut text)
        .map_err(|_| invalid("cannot read decision pack as UTF-8"))?;
    DecisionPackV1::from_json_str(&text)
}

/// Verify that a pack's pinned model and calibration digests match the backend.
/// Unpinned calibration is admitted only when the pack declares `allow_uncalibrated`.
pub fn bind_pack(
    pack: DecisionPackV1,
    identity: &BackendIdentity,
) -> Result<LoadedPack, ValidationError> {
    pack.validate()?;
    if let Some(model) = &pack.model_identity_sha256 {
        if model != &identity.model_identity_sha256 {
            return Err(invalid(
                "decision pack model_identity_sha256 does not match the loaded model",
            ));
        }
    }
    match (
        &pack.calibration_fit_sha256,
        &identity.calibration_fit_sha256,
    ) {
        (Some(pinned), Some(loaded)) if pinned == loaded => {}
        (Some(_), Some(_)) => {
            return Err(invalid(
                "decision pack calibration_fit_sha256 does not match the loaded confidence fit",
            ))
        }
        (Some(_), None) => {
            return Err(invalid(
                "decision pack requires a calibration fit but the backend has none",
            ))
        }
        (None, _) if pack.allow_uncalibrated => {}
        (None, _) => {
            return Err(invalid(
                "decision pack requires calibration_fit_sha256 unless allow_uncalibrated is true",
            ))
        }
    }
    let pack_sha256 = pack.digest()?;
    Ok(LoadedPack { pack, pack_sha256 })
}

/// Packs registered with one backend, keyed by unique `pack_id`.
#[derive(Debug, Clone, Default)]
pub struct PackRegistry {
    packs: BTreeMap<String, LoadedPack>,
}

impl PackRegistry {
    /// Bind every pack to `identity`. Any failure rejects the whole set.
    pub fn bind_all(
        packs: Vec<DecisionPackV1>,
        identity: &BackendIdentity,
    ) -> Result<Self, ValidationError> {
        if packs.len() > MAX_LOADED_PACKS {
            return Err(invalid("too many decision packs"));
        }
        let mut registry = Self::default();
        for pack in packs {
            let id = pack.pack_id.clone();
            let loaded = bind_pack(pack, identity)
                .map_err(|error| invalid(format!("decision pack {id}: {error}")))?;
            if registry.packs.insert(id.clone(), loaded).is_some() {
                return Err(invalid(format!("duplicate decision pack_id {id}")));
            }
        }
        Ok(registry)
    }

    pub fn get(&self, pack_id: &str) -> Option<&LoadedPack> {
        self.packs.get(pack_id)
    }

    pub fn ids(&self) -> Vec<String> {
        self.packs.keys().cloned().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.packs.is_empty()
    }
}

/// Read every `*.json` file in `dir` (sorted, non-recursive) as a decision pack.
pub fn read_pack_dir(dir: &Path) -> Result<Vec<DecisionPackV1>, ValidationError> {
    let entries = std::fs::read_dir(dir).map_err(|_| invalid("cannot read decision pack dir"))?;
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|_| invalid("cannot read decision pack dir"))?
            .path();
        if path.extension().is_some_and(|ext| ext == "json") && path.is_file() {
            paths.push(path);
        }
        if paths.len() > MAX_LOADED_PACKS {
            return Err(invalid("too many decision packs"));
        }
    }
    paths.sort();
    paths
        .iter()
        .map(|path| {
            read_pack_file(path).map_err(|error| {
                invalid(format!(
                    "decision pack {}: {error}",
                    path.file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default()
                ))
            })
        })
        .collect()
}

/// Component-wise maximum. Each argument is a floor; none can lower another.
pub fn strict_controls(floors: &[&ConfidenceControls]) -> ConfidenceControls {
    floors
        .iter()
        .fold(ConfidenceControls::default(), |acc, floor| {
            ConfidenceControls {
                minimum_top_probability: acc
                    .minimum_top_probability
                    .max(floor.minimum_top_probability),
                minimum_margin: acc.minimum_margin.max(floor.minimum_margin),
            }
        })
}

/// Raise every question's controls to the backend's fitted floor.
fn apply_fitted_floor(
    backend: &dyn DecisionBackend,
    input: &mut DecisionInput,
) -> Result<(), ValidationError> {
    for (id, question) in &input.request.questions {
        if let Some(fitted) = backend.fitted_controls(question)? {
            fitted.validate()?;
            let entry = input
                .controls
                .get_mut(id)
                .ok_or_else(|| invalid("confidence controls must exactly match question IDs"))?;
            *entry = strict_controls(&[entry, &fitted]);
        }
    }
    input.validate()
}

/// Recompute each backend decision under the effective controls. A backend `Uncertain`
/// stays `Uncertain`; a backend `Selected` that fails the controls becomes `Uncertain`.
fn enforce_controls(
    input: &DecisionInput,
    raw: BTreeMap<String, DecisionResult>,
) -> Result<BTreeMap<String, DecisionResult>, ValidationError> {
    if !raw.keys().eq(input.request.questions.keys()) {
        return Err(invalid("backend decisions must exactly match question IDs"));
    }
    raw.into_iter()
        .map(|(id, result)| {
            let abstained = matches!(
                result.status,
                DecisionStatus::Uncertain {
                    reason: UncertainReason::CallerAbstained
                }
            );
            let answer = Answer {
                probabilities: result.probabilities.clone(),
                abstained,
            };
            let checked =
                tack_core::decide(&input.request.questions[&id], &answer, &input.controls[&id])?;
            let enforced = match (&result.status, &checked.status) {
                (DecisionStatus::Uncertain { .. }, _) => DecisionResult {
                    status: result.status.clone(),
                    ..checked
                },
                (DecisionStatus::Selected { label }, DecisionStatus::Selected { label: top })
                    if label != top =>
                {
                    return Err(invalid(
                        "backend selected a label that is not the top probability",
                    ))
                }
                _ => checked,
            };
            Ok((id, enforced))
        })
        .collect()
}

/// Result of a pack run. Contains typed decisions only, never the request state.
#[derive(Debug, Clone, Serialize)]
pub struct PackOutcome {
    pub pack_id: String,
    pub pack_sha256: String,
    pub calibrated: bool,
    pub model_identity_sha256: String,
    pub controls: BTreeMap<String, ConfidenceControls>,
    pub decisions: BTreeMap<String, DecisionResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bowline_signals: Option<Vec<BowlineSignal>>,
    /// Question that `bowline_signals` were projected from. Set exactly when they are.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bowline_signal_question_id: Option<String>,
}

/// Result of a generic decision. Contains typed decisions only, never the request state.
#[derive(Debug, Clone, Serialize)]
pub struct DecideOutcome {
    pub calibrated: bool,
    pub model_identity_sha256: String,
    pub controls: BTreeMap<String, ConfidenceControls>,
    pub decisions: BTreeMap<String, DecisionResult>,
}

fn same_backend(prepared: &str, backend: &dyn DecisionBackend) -> Result<(), ValidationError> {
    if backend.identity().model_identity_sha256 != prepared {
        return Err(invalid("backend changed between validation and inference"));
    }
    Ok(())
}

/// A pack run whose binding, input, and controls are validated. Running it is the only step
/// that needs model weights.
#[derive(Debug)]
pub struct PreparedPack<'a> {
    loaded: &'a LoadedPack,
    pack_sha256: String,
    model_identity_sha256: String,
    input: DecisionInput,
}

impl PreparedPack<'_> {
    pub fn run(self, backend: &mut dyn DecisionBackend) -> Result<PackOutcome, ValidationError> {
        same_backend(&self.model_identity_sha256, backend)?;
        let pack = &self.loaded.pack;
        let raw = backend.decide(&self.input)?;
        let decisions = enforce_controls(&self.input, raw)?;
        let bowline_signals = pack.project_bowline_signals(&decisions)?;
        let bowline_signal_question_id = match (&bowline_signals, &pack.bowline_signal_map) {
            (Some(signals), Some(map)) => {
                let uncertain = decisions
                    .get(&map.question_id)
                    .is_some_and(|d| matches!(d.status, DecisionStatus::Uncertain { .. }));
                if uncertain && signals.iter().any(|signal| signal.is_progress_signal()) {
                    return Err(invalid("uncertain decision projected a progress signal"));
                }
                Some(map.question_id.clone())
            }
            (None, None) => None,
            _ => return Err(invalid("bowline signals do not match the pack signal map")),
        };
        Ok(PackOutcome {
            pack_id: pack.pack_id.clone(),
            pack_sha256: self.pack_sha256,
            calibrated: self.loaded.calibrated(),
            model_identity_sha256: self.model_identity_sha256,
            controls: self.input.controls,
            decisions,
            bowline_signals,
            bowline_signal_question_id,
        })
    }
}

/// Validate one pack run without touching model weights. Effective controls are
/// `max(fitted, pack_default, caller)`.
pub fn prepare_pack<'a>(
    backend: &dyn DecisionBackend,
    loaded: &'a LoadedPack,
    state: serde_json::Value,
    caller: Option<&BTreeMap<String, ConfidenceControls>>,
) -> Result<PreparedPack<'a>, ValidationError> {
    let identity = backend.identity();
    // Re-check the binding on every run; the backend identity is the only authority.
    let rebound = bind_pack(loaded.pack.clone(), identity)?;
    // tack-core applies max(pack_default, caller); the fitted floor is applied on top.
    let mut input = loaded.pack.build_decision_input(state, caller)?;
    apply_fitted_floor(backend, &mut input)?;
    Ok(PreparedPack {
        loaded,
        pack_sha256: rebound.pack_sha256,
        model_identity_sha256: identity.model_identity_sha256.clone(),
        input,
    })
}

/// Run one bound pack. Effective controls are `max(fitted, pack_default, caller)`.
/// The reported `pack_sha256` is the digest verified on this run.
pub fn run_pack(
    backend: &mut dyn DecisionBackend,
    loaded: &LoadedPack,
    state: serde_json::Value,
    caller: Option<&BTreeMap<String, ConfidenceControls>>,
) -> Result<PackOutcome, ValidationError> {
    prepare_pack(&*backend, loaded, state, caller)?.run(backend)
}

/// A generic decision whose request and controls are validated.
#[derive(Debug)]
pub struct PreparedDecide {
    calibrated: bool,
    model_identity_sha256: String,
    input: DecisionInput,
}

impl PreparedDecide {
    pub fn run(self, backend: &mut dyn DecisionBackend) -> Result<DecideOutcome, ValidationError> {
        same_backend(&self.model_identity_sha256, backend)?;
        let raw = backend.decide(&self.input)?;
        let decisions = enforce_controls(&self.input, raw)?;
        Ok(DecideOutcome {
            calibrated: self.calibrated,
            model_identity_sha256: self.model_identity_sha256,
            controls: self.input.controls,
            decisions,
        })
    }
}

/// Validate caller-defined questions without touching model weights. Caller controls are
/// optional only when the backend has a fit; the effective controls are `max(fitted, caller)`.
pub fn prepare_decide(
    backend: &dyn DecisionBackend,
    request: Request,
    caller: Option<BTreeMap<String, ConfidenceControls>>,
) -> Result<PreparedDecide, ValidationError> {
    request.validate()?;
    let calibrated = backend.identity().calibration_fit_sha256.is_some();
    let controls = match caller {
        Some(controls) => controls,
        None if calibrated => request
            .questions
            .keys()
            .map(|id| (id.clone(), ConfidenceControls::default()))
            .collect(),
        None => {
            return Err(invalid(
                "confidence controls are required when no calibration fit is loaded",
            ))
        }
    };
    let mut input = DecisionInput { request, controls };
    input.validate()?;
    apply_fitted_floor(backend, &mut input)?;
    Ok(PreparedDecide {
        calibrated,
        model_identity_sha256: backend.identity().model_identity_sha256.clone(),
        input,
    })
}

/// Run caller-defined questions. Caller controls are optional only when the backend has a
/// fit; the effective controls are `max(fitted, caller)`.
pub fn run_decide(
    backend: &mut dyn DecisionBackend,
    request: Request,
    caller: Option<BTreeMap<String, ConfidenceControls>>,
) -> Result<DecideOutcome, ValidationError> {
    prepare_decide(&*backend, request, caller)?.run(backend)
}

/// Verify a quantized release directory: the manifest, every pinned metadata file, and the
/// exact `model.gguf` bytes. Loads no tensors. The result is identity evidence only; a
/// release never claims accepted quality.
///
/// With `manifest_sha256`, the `release.json` bytes must match that caller-held digest
/// before they are parsed. Without it, `release.json` vouches for its own GGUF hash and
/// lineage fields. The output names exactly what was checked.
pub fn verify_release(
    dir: &Path,
    manifest_sha256: Option<&str>,
) -> Result<serde_json::Value, ValidationError> {
    let local = load_release(dir, manifest_sha256)?;
    release_report(&local, manifest_sha256.is_some())
}

fn load_release(
    dir: &Path,
    manifest_sha256: Option<&str>,
) -> Result<tack_runtime::LocalTokenizer, ValidationError> {
    match manifest_sha256 {
        Some(pin) => tack_runtime::LocalTokenizer::load_release_pinned(dir, pin),
        None => tack_runtime::LocalTokenizer::load_release(dir),
    }
}

fn release_report(
    local: &tack_runtime::LocalTokenizer,
    externally_pinned: bool,
) -> Result<serde_json::Value, ValidationError> {
    let release = local.verify_release_weights()?;
    if release.quality_accepted {
        return Err(invalid("a release must not claim accepted quality"));
    }
    let mut checks = Vec::new();
    if externally_pinned {
        checks.push("release-manifest-sha256-matches-external-pin");
    }
    checks.extend([
        "release-manifest-matches-builtin-base-pins",
        "metadata-file-size-and-sha256",
        "no-unpinned-weight-files",
        "model-gguf-size-and-sha256",
    ]);
    serde_json::to_value(serde_json::json!({
        "format": "tack-release-verification-v1",
        "verified": true,
        "checks": checks,
        "release_manifest_externally_pinned": externally_pinned,
        "model": local.model(),
        "revision": local.revision(),
        "release": release,
    }))
    .map_err(|_| invalid("cannot serialize release verification"))
}

/// As [`verify_release`], and also verify a release acceptance for the release and the
/// confidence fit at `fit`. The report then states `quality_accepted: true` with the
/// digests of the acceptance and the fit bytes. Without a verified acceptance this
/// function returns an error and no report.
///
/// The nested `release` object still states `quality_accepted: false`: the manifest
/// makes no quality claim. The acceptance artifact is the only source of the claim.
#[cfg(feature = "checkpoint")]
pub fn verify_release_accepted(
    dir: &Path,
    manifest_sha256: Option<&str>,
    fit: &Path,
    acceptance: &Path,
) -> Result<serde_json::Value, ValidationError> {
    let fit_bytes = read_accepted_fit(fit)?;
    let local = load_release(dir, manifest_sha256)?;
    let mut report = release_report(&local, manifest_sha256.is_some())?;
    let (_, accepted) = accept_release(local, &fit_bytes, acceptance)?;
    let fields = report
        .as_object_mut()
        .ok_or_else(|| invalid("cannot serialize release verification"))?;
    if let Some(serde_json::Value::Array(checks)) = fields.get_mut("checks") {
        checks.extend(
            [
                "confidence-fit-matches-release-identity",
                "release-acceptance-names-manifest-weights-and-fit-bytes",
                "release-acceptance-track-a-thresholds",
            ]
            .map(serde_json::Value::from),
        );
    }
    fields.insert("quality_accepted".into(), true.into());
    fields.insert(
        "acceptance_sha256".into(),
        accepted.acceptance().acceptance_sha256().into(),
    );
    fields.insert("fit_sha256".into(), accepted.fit_sha256().into());
    fields.insert(
        "acceptance".into(),
        serde_json::to_value(accepted.acceptance().acceptance())
            .map_err(|_| invalid("cannot serialize release verification"))?,
    );
    Ok(report)
}

/// Read the confidence fit bytes that a release acceptance names. The path must be a
/// regular file, not a symlink or a FIFO, of at most 1 MiB.
#[cfg(feature = "checkpoint")]
pub fn read_accepted_fit(path: &Path) -> Result<Vec<u8>, ValidationError> {
    use tack_runtime::RegularFileError;
    tack_runtime::read_regular_file(path, tack_runtime::MAX_ACCEPTED_FIT_BYTES).map_err(|kind| {
        invalid(match kind {
            RegularFileError::NotRegularFile => "cannot open confidence fit as a regular file",
            RegularFileError::TooLarge => "confidence fit exceeds 1 MiB",
            RegularFileError::Read => "cannot read confidence fit",
        })
    })
}

/// Configure a loaded quantized release for the fit in `fit_bytes`, then verify the
/// release acceptance against the release identity and the SHA-256 of `fit_bytes`.
/// Loads no tensors. Any mismatch or failed gate returns an error.
#[cfg(feature = "checkpoint")]
pub fn accept_release(
    local: tack_runtime::LocalTokenizer,
    fit_bytes: &[u8],
    acceptance: &Path,
) -> Result<(tack_runtime::LocalTokenizer, tack_runtime::AcceptedFit), ValidationError> {
    if fit_bytes.len() > tack_runtime::MAX_ACCEPTED_FIT_BYTES {
        return Err(invalid("confidence fit exceeds 1 MiB"));
    }
    let fit: tack_runtime::ConfidenceFit = std::str::from_utf8(fit_bytes)
        .ok()
        .and_then(|text| tack_core::parse_json(text).ok())
        .ok_or_else(|| invalid("invalid confidence fit JSON"))?;
    let local = configure_release_for_fit(local, &fit)?;
    // `accept_release_fit` refuses an infeasible fit, so every `AcceptedFit` is feasible.
    let accepted = local.accept_release_fit(fit_bytes, acceptance)?;
    Ok((local, accepted))
}

/// The score protocol a release daemon uses for `fit`. Release daemons always use v2
/// prompts, so their static prefixes are cached; a fit made for another prompt layout
/// or an unknown score protocol is rejected before any asset is read.
pub fn release_score_format(
    fit_model: &CalibrationModel,
) -> Result<tack_runtime::ScoreFormat, ValidationError> {
    if fit_model.input_format != tack_runtime::INPUT_FORMAT_V2 {
        return Err(invalid(format!(
            "a release daemon needs a confidence fit bound to {}",
            tack_runtime::INPUT_FORMAT_V2
        )));
    }
    tack_runtime::ScoreFormat::parse(&fit_model.score_format)
}

/// Load a quantized release for a daemon with v2 prompts and the score protocol of `fit`.
/// The fit must then match the full release identity. Loads no tensors.
#[cfg(feature = "checkpoint")]
pub fn load_release_for_fit(
    dir: &Path,
    fit: &tack_runtime::ConfidenceFit,
) -> Result<tack_runtime::LocalTokenizer, ValidationError> {
    // The fit names its score protocol; check it before any asset is read.
    release_score_format(&fit.calibration.model)?;
    configure_release_for_fit(tack_runtime::LocalTokenizer::load_release(dir)?, fit)
}

#[cfg(feature = "checkpoint")]
fn configure_release_for_fit(
    local: tack_runtime::LocalTokenizer,
    fit: &tack_runtime::ConfidenceFit,
) -> Result<tack_runtime::LocalTokenizer, ValidationError> {
    let score_format = release_score_format(&fit.calibration.model)?;
    let local = local
        .with_input_format(tack_runtime::InputFormat::V2)?
        .with_score_format(score_format)?;
    fit.validate(&local.calibration_model()?)?;
    Ok(local)
}

/// Backend over the pinned local runtime with one fixed confidence fit.
#[cfg(feature = "checkpoint")]
pub struct RuntimeBackend {
    local: &'static tack_runtime::LocalTokenizer,
    fit: tack_runtime::ConfidenceFit,
    model: CalibrationModel,
    identity: BackendIdentity,
    session: Option<tack_runtime::LocalSession<'static>>,
}

#[cfg(feature = "checkpoint")]
impl RuntimeBackend {
    /// Validate the fit against the tokenizer's identity. Loads no tensors.
    /// The tokenizer is intentionally leaked: one backend lives for the whole process.
    pub fn new(
        local: tack_runtime::LocalTokenizer,
        fit: tack_runtime::ConfidenceFit,
    ) -> Result<Self, ValidationError> {
        let model = local.calibration_model()?;
        fit.validate(&model)?;
        if !fit.selection.feasible {
            return Err(invalid("confidence fit is infeasible"));
        }
        let identity = BackendIdentity {
            model_identity_sha256: model_identity_sha256(&model)?,
            calibration_fit_sha256: Some(confidence_fit_sha256(&fit)?),
            device: model.device.clone(),
            precision: model.precision.clone(),
            acceptance: None,
        };
        Ok(Self {
            local: Box::leak(Box::new(local)),
            fit,
            model,
            identity,
            session: None,
        })
    }

    /// As [`RuntimeBackend::new`] for an accepted release fit. The acceptance is checked
    /// again against the release identity of `local`; only then does the backend
    /// identity state `quality_accepted: true`.
    pub fn accepted(
        local: tack_runtime::LocalTokenizer,
        accepted: &tack_runtime::AcceptedFit,
    ) -> Result<Self, ValidationError> {
        let release = local
            .release_identity()
            .ok_or_else(|| invalid("release acceptance requires a quantized release"))?;
        accepted.verify(release)?;
        let proof = accepted.verified_proof();
        let mut backend = Self::new(local, accepted.fit().clone())?;
        backend.identity.acceptance = Some(proof);
        Ok(backend)
    }
}

#[cfg(feature = "checkpoint")]
impl DecisionBackend for RuntimeBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn fitted_controls(
        &self,
        question: &Question,
    ) -> Result<Option<ConfidenceControls>, ValidationError> {
        self.fit
            .selection
            .effective_controls(
                question.kind(),
                &ConfidenceControls::default(),
                &self.fit.calibration,
                &self.model,
            )
            .map(Some)
    }

    fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    fn load(&mut self) -> Result<(), ValidationError> {
        if self.session.is_none() {
            self.session = Some(self.local.session(&self.fit)?);
        }
        Ok(())
    }

    fn unload(&mut self) {
        self.session = None;
    }

    fn decide(
        &mut self,
        input: &DecisionInput,
    ) -> Result<BTreeMap<String, DecisionResult>, ValidationError> {
        self.load()?;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| invalid("inference session is not loaded"))?;
        Ok(session.decide(input)?.decisions)
    }
}

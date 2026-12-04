use super::quantized_gemma4::{model::Gemma4Model, Gemma4Shape};
use super::{
    answer_text, checked_file, error, normalize_scores, prefix_token_ids_sha256,
    token_log_probabilities, token_log_probability, validate_sequence_budget, DeviceSelection,
    LocalTokenizer, PrefixCache, PrefixCacheLimits, PrefixCacheStats, PrefixKey, PreparedInput,
    PreparedQuestion, ScoreFormat,
};
use candle_core::{safetensors::BufferedSafetensors, DType, Device, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init, VarBuilder};
use candle_transformers::models::{llama, quantized_llama, quantized_qwen3, qwen3};
use serde::Deserialize;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use tack_core::{
    validate_dataset, Answer, CalibrationArtifact, CalibrationModel, Case, ConfidenceControls,
    DecisionInput, DecisionResult, Request, Split, ValidationError,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardIndex {
    metadata: ShardMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardMetadata {
    total_size: u64,
}

struct OwnedShardedBackend {
    shards: Vec<BufferedSafetensors>,
    routing: BTreeMap<String, usize>,
    adapter: Option<(BufferedSafetensors, f64)>,
}

fn validate_safetensors_header(bytes: &[u8]) -> Result<(), ValidationError> {
    if bytes.len() < 8 {
        return Err(error("invalid safetensors shard header"));
    }
    let header_size = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if header_size == 0 || header_size > 16_000_000 || header_size > (bytes.len() - 8) as u64 {
        return Err(error("invalid safetensors shard header size"));
    }
    let raw = &bytes[8..8 + header_size as usize];
    let header_text =
        std::str::from_utf8(raw).map_err(|_| error("invalid safetensors header encoding"))?;
    let _: serde_json::Value = tack_core::parse_json(header_text)
        .map_err(|_| error("invalid or duplicate safetensors header key"))?;
    Ok(())
}

impl OwnedShardedBackend {
    fn load_tensor(
        &self,
        name: &str,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let index = *self.routing.get(name).ok_or_else(|| {
            candle_core::Error::CannotFindTensor {
                path: name.to_owned(),
            }
            .bt()
        })?;
        let mut tensor = self.shards[index].load(name, device)?.to_dtype(dtype)?;
        if let Some((adapter, scale)) = &self.adapter {
            if name.ends_with(".self_attn.q_proj.weight")
                || name.ends_with(".self_attn.v_proj.weight")
            {
                if dtype != DType::F32 {
                    candle_core::bail!("adapted checkpoints require f32");
                }
                let prefix = name.strip_suffix(".weight").unwrap();
                let a = adapter.load(&format!("{prefix}.lora_A"), device)?;
                let b = adapter.load(&format!("{prefix}.lora_B"), device)?;
                tensor = (tensor + b.matmul(&a)?.affine(*scale, 0.0)?)?;
                if tensor
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .any(|value| !value.is_finite())
                {
                    candle_core::bail!("adapter produced nonfinite merged weights");
                }
            }
        }
        Ok(tensor)
    }
}

impl SimpleBackend for OwnedShardedBackend {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let tensor = self.load_tensor(name, dtype, device)?;
        if tensor.shape() != &shape {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: shape,
                got: tensor.shape().clone(),
            }
            .bt());
        }
        Ok(tensor)
    }

    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        self.load_tensor(name, dtype, device)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.routing.contains_key(name)
    }
}

fn sharded_builder(
    pin: &super::ModelPin,
    folder: &std::path::Path,
    device: &Device,
) -> Result<VarBuilder<'static>, ValidationError> {
    pin.validate_weight_layout()?;
    let mut names: Vec<_> = pin
        .files
        .iter()
        .filter(|(_, file)| file.role == "weights")
        .map(|(name, _)| name.clone())
        .collect();
    names.sort();
    let single = names == ["model.safetensors"];
    let count = names.len();
    for (offset, name) in names.iter().enumerate() {
        let expected = if single {
            "model.safetensors".into()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", offset + 1, count)
        };
        if name != &expected || pin.files[name].size > 4_000_000_000 {
            return Err(error("invalid sharded checkpoint filename or size"));
        }
    }
    if names.iter().map(|name| pin.files[name].size).sum::<u64>() > 12_000_000_000 {
        return Err(error("sharded checkpoint exceeds 12 GB"));
    }
    let index = if single {
        None
    } else {
        let index_pin = pin
            .files
            .get("model.safetensors.index.json")
            .ok_or_else(|| error("missing safetensors index pin"))?;
        if index_pin.role != "metadata" || index_pin.size == 0 || index_pin.size > 1_048_576 {
            return Err(error("invalid safetensors index pin size"));
        }
        let index_bytes = checked_file(folder, "model.safetensors.index.json", index_pin)?;
        let index_text = std::str::from_utf8(&index_bytes)
            .map_err(|_| error("invalid safetensors index encoding"))?;
        let index: ShardIndex =
            tack_core::parse_json(index_text).map_err(|_| error("invalid safetensors index"))?;
        if let Some(payload) = &pin.shard_payload {
            if index.metadata.total_size != payload.index_total_size {
                return Err(error("pinned index total_size mismatch"));
            }
        }
        if index.metadata.total_size == 0
            || index.weight_map.is_empty()
            || index.weight_map.values().any(|name| !names.contains(name))
            || names
                .iter()
                .any(|name| !index.weight_map.values().any(|entry| entry == name))
        {
            return Err(error("invalid safetensors weight map"));
        }
        Some(index)
    };
    let mut buffers = Vec::with_capacity(names.len());
    let mut routing = BTreeMap::new();
    let mut observed = BTreeMap::new();
    let mut payload_size = 0u64;
    for name in &names {
        let bytes = checked_file(folder, name, &pin.files[name])?;
        validate_safetensors_header(&bytes)?;
        let shard =
            BufferedSafetensors::new(bytes).map_err(|_| error("invalid safetensors shard"))?;
        let index_number = buffers.len();
        for (tensor_name, view) in shard.tensors() {
            if routing.insert(tensor_name.clone(), index_number).is_some() {
                return Err(error("duplicate tensor across safetensors shards"));
            }
            observed.insert(tensor_name, name.clone());
            payload_size = payload_size
                .checked_add(view.data().len() as u64)
                .ok_or_else(|| error("safetensors payload size overflow"))?;
        }
        buffers.push(shard);
    }
    if let Some(index) = index {
        let expected_payload = pin
            .shard_payload
            .as_ref()
            .map_or(index.metadata.total_size, |payload| {
                payload.tensor_payload_size
            });
        if payload_size != expected_payload || observed != index.weight_map {
            return Err(error("safetensors index differs from shard headers"));
        }
    }
    let adapter = if let Some(adapter_pin) = &pin.adapter {
        let bytes = checked_file(folder, super::adapter::ADAPTER_FILE, &adapter_pin.file)?;
        let config = checked_file(folder, "config.json", &pin.files["config.json"])?;
        super::adapter::verify_bytes(&bytes, &config, &adapter_pin.config)?;
        let buffer =
            BufferedSafetensors::new(bytes).map_err(|_| error("invalid adapter safetensors"))?;
        Some((
            buffer,
            adapter_pin.config.alpha / adapter_pin.config.rank as f64,
        ))
    } else {
        None
    };
    Ok(VarBuilder::from_backend(
        Box::new(OwnedShardedBackend {
            shards: buffers,
            routing,
            adapter,
        }),
        DType::F32,
        device.clone(),
    ))
}

#[derive(Debug, Serialize)]
pub struct CheckpointSummary {
    pub model: String,
    pub revision: String,
    pub runtime: &'static str,
    pub device: &'static str,
    pub precision: String,
    pub cpu_backend: &'static str,
    /// How the device was chosen, including any reported fallback from a Metal default.
    pub device_report: super::DeviceReport,
    pub checkpoint_loaded: bool,
    pub forward_tested: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trained: Option<super::TrainedIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<super::ReleaseIdentity>,
}

#[derive(Debug, Serialize)]
pub struct ScoredBatch {
    pub format: &'static str,
    pub runtime: &'static str,
    pub device: &'static str,
    pub precision: String,
    pub cpu_backend: &'static str,
    pub weights_sha256: String,
    pub calibrated: bool,
    pub prefix_cache_reused: bool,
    pub inputs: Vec<ScoredRequest>,
}
#[derive(Debug, Serialize)]
pub struct ScoredRequest {
    pub prepared: PreparedInput,
    pub questions: Vec<ScoredQuestion>,
}
#[derive(Debug, Serialize)]
pub struct ScoredQuestion {
    pub question_id: String,
    pub labels: Vec<LabelScore>,
    pub top_label: String,
}
#[derive(Debug, Serialize)]
pub struct LabelScore {
    pub label_id: String,
    pub answer_text: String,
    pub token_ids: Vec<u32>,
    pub target_logits: Vec<f32>,
    pub token_log_probabilities: Vec<f64>,
    pub log_score: f64,
    pub probability: f64,
}

#[derive(Debug, Serialize)]
pub struct OfflineDecision {
    pub format: &'static str,
    pub prepared: PreparedInput,
    pub controls: BTreeMap<String, ConfidenceControls>,
    pub score_format: &'static str,
    pub runtime: &'static str,
    pub device: &'static str,
    pub precision: String,
    pub cpu_backend: &'static str,
    pub weights_sha256: String,
    pub calibrated: bool,
    pub prefix_cache_reused: bool,
    pub decisions: BTreeMap<String, DecisionResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<AppliedCalibration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<AppliedConfidence>,
}

/// Identifies the exact typed artifact applied. These are local calibration claims,
/// not a quality acceptance or a proof that scores were produced by the named model.
#[derive(Debug, Serialize)]
pub struct AppliedCalibration {
    pub artifact_sha256: String,
    pub artifact: CalibrationArtifact,
}

#[derive(Debug, Serialize)]
pub struct AppliedConfidence {
    pub fit_sha256: String,
    pub fit: ConfidenceFit,
    pub caller_controls: BTreeMap<String, ConfidenceControls>,
}

#[derive(Debug, Serialize)]
pub struct HeldoutGroup {
    pub hard_targets: usize,
    pub hard_target_families: usize,
    pub soft_targets: usize,
    pub selected: usize,
    pub correct: usize,
    pub hard_target_coverage: Option<f64>,
    pub selective_accuracy: Option<f64>,
    pub pilot_passed: Option<bool>,
    pub uncertainty: tack_core::FamilyUncertainty,
}

#[derive(Debug, Serialize)]
pub struct HeldoutEvaluation {
    pub format: &'static str,
    pub split: Split,
    pub quality_accepted: bool,
    pub model: CalibrationModel,
    pub fit_sha256: String,
    pub fit: ConfidenceFit,
    pub minimum_selective_accuracy: f64,
    pub minimum_hard_target_coverage: f64,
    pub point_estimate_pilot_passed: bool,
    pub uncertainty_evaluated: bool,
    pub groups: BTreeMap<String, HeldoutGroup>,
    pub report: tack_core::EvaluationReport,
    pub predictions: Vec<tack_core::Prediction>,
}

fn heldout_groups(
    cases: &[Case],
    predictions: &[tack_core::Prediction],
) -> Result<BTreeMap<String, HeldoutGroup>, ValidationError> {
    let mut groups = BTreeMap::<String, HeldoutGroup>::new();
    let mut families = BTreeMap::<String, BTreeMap<&str, tack_core::FamilyCounts>>::new();
    for (case, prediction) in cases.iter().zip(predictions) {
        for (id, question) in &case.request.questions {
            let kind = match case.source.kind {
                tack_core::SourceKind::Public => "public",
                tack_core::SourceKind::Synthetic => "synthetic",
            };
            let key = format!("test/{kind}/{}/{}", case.source.dataset, question.kind());
            let group = groups.entry(key.clone()).or_insert(HeldoutGroup {
                hard_targets: 0,
                hard_target_families: 0,
                soft_targets: 0,
                selected: 0,
                correct: 0,
                hard_target_coverage: None,
                selective_accuracy: None,
                pilot_passed: None,
                uncertainty: tack_core::family_uncertainty(&[])?,
            });
            let target = &case.targets[id];
            if !target.values().any(|p| *p == 1.0)
                || !target.values().all(|p| *p == 0.0 || *p == 1.0)
            {
                group.soft_targets += 1;
                continue;
            }
            group.hard_targets += 1;
            let family = families
                .entry(key)
                .or_default()
                .entry(&case.family)
                .or_insert(tack_core::FamilyCounts {
                    hard_targets: 0,
                    selected: 0,
                    correct: 0,
                });
            family.hard_targets += 1;
            let answer = &prediction.answers[id];
            if !answer.abstained {
                group.selected += 1;
                family.selected += 1;
                let labels = question.labels();
                let mut top = labels[0];
                for label in labels {
                    if answer.probabilities[label] > answer.probabilities[top] {
                        top = label;
                    }
                }
                let correct = usize::from(target[top] == 1.0);
                group.correct += correct;
                family.correct += correct;
            }
        }
    }
    for (key, group) in &mut groups {
        let counts: Vec<_> = families
            .get(key)
            .map(|families| families.values().copied().collect())
            .unwrap_or_default();
        group.hard_target_families = counts.len();
        group.uncertainty = tack_core::family_uncertainty(&counts)?;
        if group.hard_targets > 0 {
            let coverage = group.selected as f64 / group.hard_targets as f64;
            group.hard_target_coverage = Some(coverage);
            group.selective_accuracy =
                (group.selected > 0).then(|| group.correct as f64 / group.selected as f64);
            group.pilot_passed = Some(
                coverage >= 0.8
                    && group
                        .selective_accuracy
                        .is_some_and(|accuracy| accuracy >= 0.95),
            );
        }
    }
    Ok(groups)
}

fn decision_answers(
    input: &DecisionInput,
    questions: &[ScoredQuestion],
    calibration: Option<(&CalibrationArtifact, &CalibrationModel)>,
) -> Result<BTreeMap<String, Answer>, ValidationError> {
    let mut answers = BTreeMap::new();
    for scored in questions {
        let question = input
            .request
            .questions
            .get(&scored.question_id)
            .ok_or_else(|| error("scored decision question ID mismatch"))?;
        let probabilities = if let Some((artifact, model)) = calibration {
            let mut log_scores = BTreeMap::new();
            for label in &scored.labels {
                if log_scores
                    .insert(label.label_id.clone(), label.log_score)
                    .is_some()
                {
                    return Err(error("duplicate scored decision label"));
                }
            }
            artifact.probabilities(question, &log_scores, model)?
        } else {
            let mut probabilities = BTreeMap::new();
            for label in &scored.labels {
                if probabilities
                    .insert(label.label_id.clone(), label.probability)
                    .is_some()
                {
                    return Err(error("duplicate scored decision label"));
                }
            }
            probabilities
        };
        if answers
            .insert(
                scored.question_id.clone(),
                Answer {
                    probabilities,
                    abstained: false,
                },
            )
            .is_some()
        {
            return Err(error("duplicate scored decision question"));
        }
    }
    Ok(answers)
}

/// A fixed-model calibration fit and its source-separated threshold selection.
/// Feasibility is a fitting-set result; quality acceptance remains a separate gate.
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceFit {
    pub format: String,
    pub quality_accepted: bool,
    pub calibration: CalibrationArtifact,
    pub selection: tack_core::ThresholdSelection,
}

/// Validate a bounded saved fit against the scoring loader's expected identity.
/// The metadata describes fitting-set claims; it is not quality acceptance.
pub fn load_confidence_fit(
    input: &str,
    expected: &CalibrationModel,
) -> Result<ConfidenceFit, ValidationError> {
    if input.len() > 2 * 1024 * 1024 {
        return Err(error("confidence fit exceeds 2 MiB"));
    }
    let fit: ConfidenceFit =
        tack_core::parse_json(input).map_err(|_| error("invalid confidence fit JSON"))?;
    fit.validate(expected)?;
    Ok(fit)
}

pub const MAX_ACCEPTED_FIT_BYTES: usize = 1_048_576;

/// A feasible confidence fit and the operator-supplied acceptance that names its exact
/// bytes and the loaded release. The fit itself still states `quality_accepted: false`.
/// Only [`LocalTokenizer::accept_release_fit`] constructs this value.
#[derive(Debug, Clone)]
pub struct AcceptedFit {
    fit: ConfidenceFit,
    fit_sha256: String,
    acceptance: crate::VerifiedAcceptance,
}

impl AcceptedFit {
    pub fn fit(&self) -> &ConfidenceFit {
        &self.fit
    }

    /// SHA-256 of the exact confidence fit file bytes.
    pub fn fit_sha256(&self) -> &str {
        &self.fit_sha256
    }

    pub fn acceptance(&self) -> &crate::VerifiedAcceptance {
        &self.acceptance
    }

    /// The opaque proof that a backend identity needs to state accepted quality.
    pub fn verified_proof(&self) -> crate::VerifiedReleaseAcceptance {
        crate::VerifiedReleaseAcceptance::from_verified(&self.acceptance)
    }

    /// Check again that the acceptance names `release` and this fit.
    pub fn verify(&self, release: &crate::ReleaseIdentity) -> Result<(), ValidationError> {
        self.acceptance.verify(&crate::AcceptanceBinding {
            release,
            fit_weights_sha256: &self.fit.calibration.model.weights_sha256,
            fit_sha256: &self.fit_sha256,
        })
    }
}

impl LocalTokenizer {
    /// Verify a release acceptance for this quantized release and `fit_bytes`.
    ///
    /// The fit must validate against this loader's scoring identity and be feasible, so
    /// no accepted fit exists without controls for every mode. The acceptance at
    /// `acceptance` must then name this release manifest, this weight identity, and the
    /// SHA-256 of `fit_bytes`, and pass every Track A threshold. Loads no tensors. Any
    /// failure returns an error; no partial acceptance exists.
    pub fn accept_release_fit(
        &self,
        fit_bytes: &[u8],
        acceptance: &std::path::Path,
    ) -> Result<AcceptedFit, ValidationError> {
        let release = self
            .release_identity()
            .ok_or_else(|| error("release acceptance requires a quantized release"))?;
        if fit_bytes.len() > MAX_ACCEPTED_FIT_BYTES {
            return Err(error("confidence fit exceeds 1 MiB"));
        }
        let text =
            std::str::from_utf8(fit_bytes).map_err(|_| error("invalid confidence fit JSON"))?;
        let fit = load_confidence_fit(text, &self.calibration_model()?)?;
        if !fit.selection.feasible {
            return Err(error("confidence fit is infeasible"));
        }
        let fit_sha256 = crate::digest(fit_bytes);
        let acceptance = crate::load_release_acceptance(
            acceptance,
            &crate::AcceptanceBinding {
                release,
                fit_weights_sha256: &fit.calibration.model.weights_sha256,
                fit_sha256: &fit_sha256,
            },
        )?;
        Ok(AcceptedFit {
            fit,
            fit_sha256,
            acceptance,
        })
    }
}

impl ConfidenceFit {
    pub fn validate(&self, expected: &CalibrationModel) -> Result<(), ValidationError> {
        if self.format != "tack-confidence-fit-v1" || self.quality_accepted {
            return Err(error("unsupported confidence fit format or quality claim"));
        }
        self.selection.validate(&self.calibration, expected)
    }

    fn effective_input(
        &self,
        input: &DecisionInput,
        expected: &CalibrationModel,
    ) -> Result<DecisionInput, ValidationError> {
        input.validate()?;
        self.validate(expected)?;
        let controls = input
            .request
            .questions
            .iter()
            .map(|(id, question)| {
                Ok((
                    id.clone(),
                    self.selection.effective_controls(
                        question.kind(),
                        &input.controls[id],
                        &self.calibration,
                        expected,
                    )?,
                ))
            })
            .collect::<Result<_, ValidationError>>()?;
        Ok(DecisionInput {
            request: input.request.clone(),
            controls,
        })
    }
}

/// Bytes retained by one model snapshot that holds `tokens` cached positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvLayout {
    pub(crate) bytes_per_token: u64,
    /// Per-snapshot buffers that a clone copies whatever the cached length.
    pub(crate) fixed_bytes: u64,
    /// Bytes per squared cached position, for a model that keeps its square causal mask.
    pub(crate) mask_bytes: u64,
}

impl KvLayout {
    /// F32 key and value bytes per cached position, in u64 so 32-bit targets cannot wrap.
    pub(crate) fn per_token(layers: usize, kv_heads: usize, head_dim: usize) -> u64 {
        [layers, kv_heads, 2, head_dim, 4]
            .into_iter()
            .fold(1u64, |total, factor| total.saturating_mul(factor as u64))
    }

    fn f32_concat(layers: usize, kv_heads: usize, head_dim: usize) -> Self {
        Self {
            bytes_per_token: Self::per_token(layers, kv_heads, head_dim),
            fixed_bytes: 0,
            mask_bytes: 0,
        }
    }

    fn snapshot_bytes(self, tokens: usize) -> u64 {
        let tokens = tokens as u64;
        self.fixed_bytes
            .saturating_add(self.bytes_per_token.saturating_mul(tokens))
            .saturating_add(
                self.mask_bytes
                    .saturating_mul(tokens.saturating_mul(tokens)),
            )
    }
}

#[cfg(test)]
thread_local! {
    /// Model forward passes on this thread, so tests can count scoring work.
    pub(crate) static FORWARD_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Pinned Qwen ConcatKvCache, quantized Interleaved caches, and Llama Cache append by
// allocating new tensors. Clones share immutable weights and prefix tensors; each branch
// replaces its own cache. The quantized CPU raw cache is a Vec that a clone copies.
// The quantized Llama model also caches one causal mask per prefill shape, so a reset
// restores the second, never-run copy, which shares the weights and holds no mask.
#[derive(Clone)]
enum Model {
    Qwen(Box<qwen3::ModelForCausalLM>, Device, KvLayout),
    Quantized(Box<quantized_qwen3::ModelWeights>, Device, KvLayout),
    QuantizedLlama(
        Box<quantized_llama::ModelWeights>,
        Box<quantized_llama::ModelWeights>,
        Device,
        KvLayout,
    ),
    Llama(
        Box<llama::Llama>,
        Box<llama::Cache>,
        Box<llama::Cache>,
        Device,
    ),
    /// F32 or quantized Gemma 4 weights with the same decoder and cache.
    Gemma4(Box<Gemma4Model>, Device, KvLayout),
}
impl Model {
    fn from_quantized(
        weights: super::quantized::backend::Weights,
        device: Device,
        layout: KvLayout,
    ) -> Self {
        use super::quantized::backend::Weights;
        match weights {
            Weights::Qwen3(model) => Self::Quantized(model, device, layout),
            Weights::Llama(model) => Self::QuantizedLlama(model.clone(), model, device, layout),
            Weights::Gemma4(model) => Self::Gemma4(model, device, layout),
        }
    }
    fn reset(&mut self) {
        match self {
            Self::Qwen(model, _, _) => model.clear_kv_cache(),
            Self::Quantized(model, _, _) => model.clear_kv_cache(),
            Self::QuantizedLlama(model, empty, _, _) => *model = empty.clone(),
            Self::Llama(_, cache, empty, _) => *cache = empty.clone(),
            Self::Gemma4(model, _, _) => model.reset(),
        }
    }
    /// Only models whose attention masks honor an offset can prefill in two segments.
    fn kv_layout(&self) -> Option<KvLayout> {
        match self {
            Self::Qwen(_, _, layout)
            | Self::Quantized(_, _, layout)
            | Self::QuantizedLlama(_, _, _, layout)
            | Self::Gemma4(_, _, layout) => Some(*layout),
            Self::Llama(..) => None,
        }
    }
    fn forward(&mut self, ids: &[u32], offset: usize) -> Result<Vec<f32>, ValidationError> {
        #[cfg(test)]
        FORWARD_CALLS.with(|calls| calls.set(calls.get() + 1));
        let device = match self {
            Self::Qwen(_, device, _)
            | Self::Quantized(_, device, _)
            | Self::QuantizedLlama(_, _, device, _)
            | Self::Llama(_, _, _, device)
            | Self::Gemma4(_, device, _) => device.clone(),
        };
        let input = Tensor::from_slice(ids, (1, ids.len()), &device)
            .map_err(|_| error("cannot create model input"))?;
        let logits = match self {
            Self::Qwen(model, _, _) => model.forward(&input, offset),
            Self::Quantized(model, _, _) => model.forward(&input, offset),
            Self::QuantizedLlama(model, _, _, _) => model.forward(&input, offset),
            Self::Llama(model, cache, _, _) => model.forward(&input, offset, cache),
            Self::Gemma4(model, _, _) => model.forward(&input, offset),
        }
        .map_err(|_| error("model forward failed"))?;
        logits
            .flatten_all()
            .and_then(|x| x.to_dtype(DType::F32))
            .and_then(|x| x.to_vec1::<f32>())
            .map_err(|_| error("cannot read model logits"))
    }
}

/// A sequential offline session with one loaded checkpoint and a fixed confidence fit.
/// Each decision uses an independent working cache. Exclusive access prevents overlapping
/// requests. V2 inputs also reuse bounded immutable snapshots of prefilled static prefixes.
pub struct LocalSession<'a> {
    local: &'a LocalTokenizer,
    fit: ConfidenceFit,
    model: Model,
    prefix_cache: PrefixCache<Model>,
}

impl LocalSession<'_> {
    pub fn decide(&mut self, input: &DecisionInput) -> Result<OfflineDecision, ValidationError> {
        self.local.decide_fitted_using_model(
            input,
            &self.fit,
            Some((&mut self.model, &mut self.prefix_cache)),
        )
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats()
    }

    pub fn prefix_cache_limits(&self) -> PrefixCacheLimits {
        self.prefix_cache.limits()
    }
}

impl LocalTokenizer {
    /// Validate a feasible fit before loading weights once for repeated decisions.
    pub fn session(&self, fit: &ConfidenceFit) -> Result<LocalSession<'_>, ValidationError> {
        self.session_with_prefix_cache(fit, PrefixCacheLimits::default())
    }

    /// As `session`, with explicit static-prefix cache limits.
    pub fn session_with_prefix_cache(
        &self,
        fit: &ConfidenceFit,
        limits: PrefixCacheLimits,
    ) -> Result<LocalSession<'_>, ValidationError> {
        fit.validate(&self.calibration_model()?)?;
        if !fit.selection.feasible {
            return Err(error("confidence fit is infeasible"));
        }
        let prefix_cache = PrefixCache::new(limits)?;
        Ok(LocalSession {
            local: self,
            fit: fit.clone(),
            model: self.load_checkpoint()?,
            prefix_cache,
        })
    }

    fn load_checkpoint(&self) -> Result<Model, ValidationError> {
        let config = checked_file(&self.folder, "config.json", &self.pin.files["config.json"])?;
        let device = match self.device {
            DeviceSelection::Cpu => Device::Cpu,
            DeviceSelection::Metal => {
                #[cfg(feature = "metal")]
                {
                    Device::new_metal(0).map_err(|_| error("Metal device unavailable"))?
                }
                #[cfg(not(feature = "metal"))]
                {
                    return Err(error("Metal device support is not enabled"));
                }
            }
        };
        if let Some(release) = &self.release {
            let (weights, layout) = super::quantized::backend::load(self, release, &device)?;
            return Ok(Model::from_quantized(weights, device, layout));
        }
        let builder =
            if self.pin.files.contains_key("model.safetensors") && self.pin.adapter.is_none() {
                let weights = checked_file(
                    &self.folder,
                    "model.safetensors",
                    &self.pin.files["model.safetensors"],
                )?;
                VarBuilder::from_buffered_safetensors(weights, DType::F32, &device)
                    .map_err(|_| error("cannot read pinned safetensors checkpoint"))?
            } else {
                sharded_builder(&self.pin, &self.folder, &device)?
            };
        match self.pin.model_type.as_str() {
            "qwen3" => {
                let cfg: qwen3::Config = serde_json::from_slice(&config)
                    .map_err(|_| error("invalid Qwen3 configuration"))?;
                Ok(Model::Qwen(
                    Box::new(
                        qwen3::ModelForCausalLM::new(&cfg, builder)
                            .map_err(|_| error("Qwen3 checkpoint tensor loading failed"))?,
                    ),
                    device,
                    KvLayout::f32_concat(
                        cfg.num_hidden_layers,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                    ),
                ))
            }
            "llama" => {
                let cfg: llama::LlamaConfig = serde_json::from_slice(&config)
                    .map_err(|_| error("invalid Llama configuration"))?;
                let cfg = cfg.into_config(false);
                let cache = llama::Cache::new(true, DType::F32, &cfg, &device)
                    .map_err(|_| error("cannot initialize Llama cache"))?;
                Ok(Model::Llama(
                    Box::new(
                        llama::Llama::load(builder, &cfg)
                            .map_err(|_| error("Llama checkpoint tensor loading failed"))?,
                    ),
                    Box::new(cache.clone()),
                    Box::new(cache),
                    device,
                ))
            }
            crate::quantized_gemma4::MODEL_TYPE => {
                let shape = Gemma4Shape::from_config(&config)?;
                let model = Gemma4Model::from_varbuilder(&shape, builder, &device)?;
                let layout = model.kv_layout();
                Ok(Model::Gemma4(Box::new(model), device, layout))
            }
            _ => Err(error("unsupported checkpoint model")),
        }
    }

    /// Loads all expected parameter tensors on the selected device. No forward pass.
    pub fn check_checkpoint(&self) -> Result<CheckpointSummary, ValidationError> {
        let _model = self.load_checkpoint()?;
        Ok(CheckpointSummary {
            model: self.key.clone(),
            revision: self.pin.revision.clone(),
            runtime: "candle-0.11.0",
            device: self.device.name(),
            precision: self.precision().to_owned(),
            checkpoint_loaded: true,
            cpu_backend: self.device.backend(),
            device_report: self.device_report.clone(),
            forward_tested: false,
            trained: self.trained.clone(),
            release: self.release.clone(),
        })
    }

    fn scoring_inputs(&self, requests: &[Request]) -> Result<Vec<ScoredRequest>, ValidationError> {
        if requests.is_empty() || requests.len() > 16 {
            return Err(error("forward check needs 1..16 requests"));
        }
        self.admit_scoring_inputs(requests, 16, 64)
    }

    fn admit_scoring_inputs(
        &self,
        requests: &[Request],
        max_requests: usize,
        max_answers: usize,
    ) -> Result<Vec<ScoredRequest>, ValidationError> {
        if requests.is_empty() || requests.len() > max_requests {
            return Err(error("scoring request count exceeds its limit"));
        }
        let config = checked_file(&self.folder, "config.json", &self.pin.files["config.json"])?;
        let config: serde_json::Value =
            serde_json::from_slice(&config).map_err(|_| error("invalid model configuration"))?;
        // A Gemma 4 root config keeps the text limits in text_config and lists every EOS.
        let gemma4 = self.pin.model_type == crate::quantized_gemma4::MODEL_TYPE;
        let limits = if gemma4 {
            &config["text_config"]
        } else {
            &config
        };
        let context = limits["max_position_embeddings"]
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| error("invalid model context limit"))?;
        let end = self
            .tokenizer
            .token_to_id(crate::end_turn_token(&self.pin.model_type))
            .ok_or_else(|| error("missing end-turn token"))?;
        let eos = &config["eos_token_id"];
        let eos_matches = eos.as_u64() == Some(end as u64)
            || (gemma4
                && eos
                    .as_array()
                    .is_some_and(|ids| ids.iter().any(|id| id.as_u64() == Some(end as u64))));
        if !eos_matches {
            return Err(error("end-turn token differs from pinned model EOS"));
        }
        let special: BTreeSet<_> = self
            .tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect();
        if !special.contains(&end) {
            return Err(error("end-turn token must be special"));
        }
        let mut result = Vec::new();
        let mut answers = 0;
        let mut token_work = 0usize;
        for request in requests {
            let prepared = self.prepare(request)?;
            let mut questions = Vec::new();
            for input in &prepared.questions {
                if self.score_format == ScoreFormat::MarkerChoice {
                    let markers = input
                        .markers
                        .as_ref()
                        .ok_or_else(|| error("marker scoring needs prepared markers"))?;
                    let labels = request.questions[&input.question_id].labels();
                    answers += labels.len();
                    if answers > max_answers {
                        return Err(error(format!(
                            "scoring supports at most {max_answers} answer sequences"
                        )));
                    }
                    if markers.len() != labels.len()
                        || labels
                            .iter()
                            .zip(markers)
                            .any(|(label, marker)| *label != marker.label_id)
                    {
                        return Err(error("prepared markers differ from question labels"));
                    }
                    // One marker token follows the prompt; one prefill serves every label.
                    validate_sequence_budget(input.token_count, 1, context)?;
                    token_work += input.token_count + 1;
                    if token_work > 100_000_000 {
                        return Err(error("scoring exceeds the 100 million token-work limit"));
                    }
                    let mut unique = BTreeSet::new();
                    if markers.iter().any(|marker| {
                        special.contains(&marker.token_id) || !unique.insert(marker.token_id)
                    }) {
                        return Err(error("markers must be distinct non-special tokens"));
                    }
                    questions.push(ScoredQuestion {
                        question_id: input.question_id.clone(),
                        labels: markers
                            .iter()
                            .map(|marker| LabelScore {
                                label_id: marker.label_id.clone(),
                                answer_text: marker.marker.clone(),
                                token_ids: vec![marker.token_id],
                                target_logits: Vec::new(),
                                token_log_probabilities: Vec::new(),
                                log_score: 0.0,
                                probability: 0.0,
                            })
                            .collect(),
                        top_label: String::new(),
                    });
                    continue;
                }
                let mut labels = Vec::new();
                let mut unique = BTreeSet::new();
                for id in request.questions[&input.question_id].labels() {
                    answers += 1;
                    if answers > max_answers {
                        return Err(error(format!(
                            "scoring supports at most {max_answers} answer sequences"
                        )));
                    }
                    let text = answer_text(id)?;
                    let encoding = self
                        .tokenizer
                        .encode(text.as_str(), false)
                        .map_err(|_| error("cannot encode label"))?;
                    let mut ids = encoding.get_ids().to_vec();
                    if ids.is_empty() || ids.iter().any(|id| special.contains(id)) {
                        return Err(error(
                            "label encoding must be nonempty and contain no special tokens",
                        ));
                    }
                    ids.push(end);
                    validate_sequence_budget(input.token_count, ids.len(), context)?;
                    // Conservative work bound includes one full prefix per label.
                    token_work += input.token_count + ids.len();
                    if token_work > 100_000_000 {
                        return Err(error("scoring exceeds the 100 million token-work limit"));
                    }
                    if !unique.insert(ids.clone()) {
                        return Err(error(
                            "distinct labels have identical answer token sequences",
                        ));
                    }
                    labels.push(LabelScore {
                        label_id: id.into(),
                        answer_text: text,
                        token_ids: ids,
                        target_logits: Vec::new(),
                        token_log_probabilities: Vec::new(),
                        log_score: 0.0,
                        probability: 0.0,
                    });
                }
                questions.push(ScoredQuestion {
                    question_id: input.question_id.clone(),
                    labels,
                    top_label: String::new(),
                });
            }
            result.push(ScoredRequest {
                prepared,
                questions,
            });
        }
        Ok(result)
    }

    /// Diagnostic distribution over complete supplied answer sequences, not calibrated confidence.
    pub fn check_forward(&self, requests: &[Request]) -> Result<ScoredBatch, ValidationError> {
        // Admission of the whole batch precedes weight loading or forward execution.
        let inputs = self.scoring_inputs(requests)?;
        self.score_inputs(inputs, false, None)
    }

    /// Diagnostic for prefix-cache parity; the reference command remains unchanged.
    pub fn check_forward_cached(
        &self,
        requests: &[Request],
    ) -> Result<ScoredBatch, ValidationError> {
        let inputs = self.admit_scoring_inputs(requests, 16, 128)?;
        self.score_inputs(inputs, true, None)
    }

    /// Identity of the configured scoring pipeline. Scoring verifies checkpoint bytes
    /// before loading tensors; this accessor alone does not run or accept the model.
    pub fn calibration_model(&self) -> Result<tack_core::CalibrationModel, ValidationError> {
        let identity = tack_core::CalibrationModel {
            model: self.key.clone(),
            revision: self.pin.revision.clone(),
            weights_sha256: self.weights_identity()?,
            tokenizer_sha256: self.pin.files["tokenizer.json"].sha256.clone(),
            template_sha256: self.template_sha256.clone(),
            system_sha256: super::digest(self.system().as_bytes()),
            training_manifest_sha256: self
                .trained
                .as_ref()
                .map(|trained| trained.training_manifest_sha256.clone())
                .or_else(|| {
                    self.release
                        .as_ref()
                        .and_then(|release| release.training_manifest_sha256.clone())
                }),
            input_format: self.input_format.name().into(),
            score_format: self.score_format.name().into(),
            tokenizer_version: super::TOKENIZER_VERSION.into(),
            runtime: "candle-0.11.0".into(),
            device: self.device.name().into(),
            precision: self.precision().into(),
            cpu_backend: self.device.backend().into(),
        };
        identity.validate()?;
        Ok(identity)
    }

    /// Scores every development case after validating split isolation for the full dataset.
    /// No training, calibration, or test request reaches token preparation or inference.
    pub fn score_development(&self, cases: &[Case]) -> Result<ScoredBatch, ValidationError> {
        let inputs = self.admit_development(cases)?;
        self.score_inputs(inputs, true, Some(Split::Development))
    }

    /// Explicit final-test scoring for a fixed fit. No fitting or model selection.
    /// Validate all split isolation and selected inputs before loading tensors.
    pub fn score_test_fitted(
        &self,
        cases: &[Case],
        fit: &ConfidenceFit,
    ) -> Result<HeldoutEvaluation, ValidationError> {
        let model = self.calibration_model()?;
        fit.validate(&model)?;
        if !fit.selection.feasible {
            return Err(error("confidence fit is infeasible"));
        }
        let inputs = self.admit_test(cases)?;
        let calibration_cases: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Calibration)
            .collect();
        let calibration_digest = super::digest(
            &serde_json::to_vec(&calibration_cases)
                .map_err(|_| error("cannot serialize calibration cases"))?,
        );
        if calibration_digest != fit.calibration.calibration_cases_sha256 {
            return Err(error("held-out dataset/calibration binding mismatch"));
        }
        let selected: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Test)
            .cloned()
            .collect();
        let scored = self.score_inputs(inputs, true, Some(Split::Test))?;
        if scored.inputs.len() != selected.len() {
            return Err(error("test scoring returned an invalid case count"));
        }
        let predictions = selected
            .iter()
            .zip(&scored.inputs)
            .map(|(case, scored)| {
                let input = DecisionInput {
                    request: case.request.clone(),
                    controls: case
                        .request
                        .questions
                        .keys()
                        .map(|id| (id.clone(), ConfidenceControls::default()))
                        .collect(),
                };
                let effective = fit.effective_input(&input, &model)?;
                let answers =
                    decision_answers(&input, &scored.questions, Some((&fit.calibration, &model)))?;
                let decisions = effective.decide(&answers)?;
                Ok(tack_core::Prediction {
                    case_id: case.id.clone(),
                    answers: decisions
                        .into_iter()
                        .map(|(id, decision)| {
                            (
                                id,
                                Answer {
                                    probabilities: decision.probabilities,
                                    abstained: matches!(
                                        decision.status,
                                        tack_core::DecisionStatus::Uncertain { .. }
                                    ),
                                },
                            )
                        })
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, ValidationError>>()?;
        let report = tack_core::evaluate(&selected, &predictions)?;
        let groups = heldout_groups(&selected, &predictions)?;
        let point_estimate_pilot_passed = groups.values().any(|group| group.hard_targets > 0)
            && groups
                .values()
                .filter_map(|group| group.pilot_passed)
                .all(|passed| passed);
        Ok(HeldoutEvaluation {
            format: "tack-heldout-scoring-v1",
            split: Split::Test,
            quality_accepted: false,
            model,
            fit_sha256: super::digest(
                &serde_json::to_vec(fit).map_err(|_| error("cannot serialize confidence fit"))?,
            ),
            fit: fit.clone(),
            minimum_selective_accuracy: 0.95,
            minimum_hard_target_coverage: 0.8,
            point_estimate_pilot_passed,
            uncertainty_evaluated: true,
            groups,
            report,
            predictions,
        })
    }

    /// Score and fit calibration records only for this fixed local model.
    /// All dataset splits are validated; no other split reaches tokenization or inference.
    pub fn fit_calibration(&self, cases: &[Case]) -> Result<CalibrationArtifact, ValidationError> {
        let scores = self.calibration_scores(cases)?;
        let artifact = tack_core::fit_calibration(cases, &scores, &scores.model)?;
        artifact.validate(&scores.model)?;
        Ok(artifact)
    }

    /// One calibration-only inference pass supplies both the temperature fit and thresholds.
    pub fn fit_confidence(
        &self,
        cases: &[Case],
        requirements: &tack_core::ThresholdRequirements,
    ) -> Result<ConfidenceFit, ValidationError> {
        requirements.validate()?;
        let scores = self.calibration_scores(cases)?;
        let calibration = tack_core::fit_calibration(cases, &scores, &scores.model)?;
        let selection = tack_core::select_confidence_thresholds(
            cases,
            &scores,
            &calibration,
            &scores.model,
            requirements,
        )?;
        Ok(ConfidenceFit {
            format: "tack-confidence-fit-v1".into(),
            quality_accepted: false,
            calibration,
            selection,
        })
    }

    fn calibration_scores(
        &self,
        cases: &[Case],
    ) -> Result<tack_core::CalibrationScores, ValidationError> {
        let expected = self.calibration_model()?;
        let inputs = self.admit_calibration(cases)?;
        let scored = self.score_inputs(inputs, true, Some(Split::Calibration))?;
        let selected: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Calibration)
            .collect();
        if scored.inputs.len() != selected.len() {
            return Err(error("calibration scored case count mismatch"));
        }
        let records = selected
            .iter()
            .zip(&scored.inputs)
            .map(|(case, input)| {
                let mut questions = BTreeMap::new();
                for question in &input.questions {
                    let mut labels = BTreeMap::new();
                    for label in &question.labels {
                        if labels
                            .insert(label.label_id.clone(), label.log_score)
                            .is_some()
                        {
                            return Err(error("duplicate calibration score label"));
                        }
                    }
                    if questions
                        .insert(question.question_id.clone(), labels)
                        .is_some()
                    {
                        return Err(error("duplicate calibration score question"));
                    }
                }
                Ok(tack_core::CaseLogScores {
                    case_id: case.id.clone(),
                    request_sha256: tack_core::request_digest(&case.request)?,
                    questions,
                })
            })
            .collect::<Result<_, ValidationError>>()?;
        Ok(tack_core::CalibrationScores {
            model: expected,
            cases: records,
        })
    }

    fn admit_calibration(&self, cases: &[Case]) -> Result<Vec<ScoredRequest>, ValidationError> {
        let summary = validate_dataset(cases)?;
        if ![
            Split::Train,
            Split::Development,
            Split::Calibration,
            Split::Test,
        ]
        .iter()
        .all(|split| summary.splits.contains_key(split))
        {
            return Err(error("calibration needs all four dataset splits"));
        }
        let requests: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Calibration)
            .map(|case| case.request.clone())
            .collect();
        let modes: BTreeSet<_> = requests
            .iter()
            .flat_map(|request| request.questions.values().map(|q| q.kind()))
            .collect();
        if modes != BTreeSet::from(["choice", "score", "yes_no"]) {
            return Err(error("calibration requires all three decision modes"));
        }
        self.admit_scoring_inputs(&requests, 1_000, 50_000)
    }

    fn admit_decision(&self, input: &DecisionInput) -> Result<Vec<ScoredRequest>, ValidationError> {
        input.validate()?;
        // The draft contract allows 32 questions with up to 256 labels each.
        self.admit_scoring_inputs(std::slice::from_ref(&input.request), 1, 32 * 256)
    }

    /// Offline, uncalibrated decisions. Admit the full request before loading weights.
    pub fn decide(&self, input: &DecisionInput) -> Result<OfflineDecision, ValidationError> {
        self.decide_with_calibration(input, None)
    }

    /// Apply a fixed-model calibration artifact before caller confidence controls.
    /// Validate the artifact and full request before loading model tensors.
    pub fn decide_calibrated(
        &self,
        input: &DecisionInput,
        calibration: &CalibrationArtifact,
    ) -> Result<OfflineDecision, ValidationError> {
        self.decide_with_calibration(input, Some(calibration))
    }

    /// Apply a feasible fit and retain stricter caller controls. All validation
    /// happens before tensor loading; metadata is rechecked on every use.
    pub fn decide_fitted(
        &self,
        input: &DecisionInput,
        fit: &ConfidenceFit,
    ) -> Result<OfflineDecision, ValidationError> {
        self.decide_fitted_using_model(input, fit, None)
    }

    fn decide_fitted_using_model(
        &self,
        input: &DecisionInput,
        fit: &ConfidenceFit,
        model: Option<(&mut Model, &mut PrefixCache<Model>)>,
    ) -> Result<OfflineDecision, ValidationError> {
        input.validate()?;
        let effective = fit.effective_input(input, &self.calibration_model()?)?;
        let bytes =
            serde_json::to_vec(fit).map_err(|_| error("cannot serialize confidence fit"))?;
        let mut output = self.decide_using_model(&effective, Some(&fit.calibration), model)?;
        output.confidence = Some(AppliedConfidence {
            fit_sha256: super::digest(&bytes),
            fit: fit.clone(),
            caller_controls: input.controls.clone(),
        });
        Ok(output)
    }

    fn decide_with_calibration(
        &self,
        input: &DecisionInput,
        calibration: Option<&CalibrationArtifact>,
    ) -> Result<OfflineDecision, ValidationError> {
        self.decide_using_model(input, calibration, None)
    }

    fn decide_using_model(
        &self,
        input: &DecisionInput,
        calibration: Option<&CalibrationArtifact>,
        loaded: Option<(&mut Model, &mut PrefixCache<Model>)>,
    ) -> Result<OfflineDecision, ValidationError> {
        input.validate()?;
        let model = calibration.map(|_| self.calibration_model()).transpose()?;
        let applied = if let Some(artifact) = calibration {
            artifact.validate(
                model
                    .as_ref()
                    .ok_or_else(|| error("missing calibration model identity"))?,
            )?;
            let bytes = serde_json::to_vec(artifact)
                .map_err(|_| error("cannot serialize calibration artifact"))?;
            Some(AppliedCalibration {
                artifact_sha256: super::digest(&bytes),
                artifact: artifact.clone(),
            })
        } else {
            None
        };
        let admitted = self.admit_decision(input)?;
        let mut scores = match loaded {
            Some((model, cache)) => {
                self.score_inputs_with_model(model, admitted, true, None, Some(cache))?
            }
            None => self.score_inputs(admitted, true, None)?,
        };
        if scores.inputs.len() != 1 {
            return Err(error("decision scoring returned an invalid request count"));
        }
        let scored = scores.inputs.remove(0);
        let binding = calibration.zip(model.as_ref());
        let answers = decision_answers(input, &scored.questions, binding)?;
        let decisions = input.decide(&answers)?;
        Ok(OfflineDecision {
            format: "tack-offline-decision-v1",
            prepared: scored.prepared,
            controls: input.controls.clone(),
            score_format: scores.format,
            runtime: scores.runtime,
            device: scores.device,
            precision: scores.precision,
            cpu_backend: scores.cpu_backend,
            weights_sha256: scores.weights_sha256,
            calibrated: applied.is_some(),
            prefix_cache_reused: scores.prefix_cache_reused,
            decisions,
            calibration: applied,
            confidence: None,
        })
    }

    fn admit_development(&self, cases: &[Case]) -> Result<Vec<ScoredRequest>, ValidationError> {
        validate_dataset(cases)?;
        let requests: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Development)
            .map(|case| case.request.clone())
            .collect();
        self.admit_scoring_inputs(&requests, 1_000, 50_000)
    }

    fn admit_test(&self, cases: &[Case]) -> Result<Vec<ScoredRequest>, ValidationError> {
        validate_dataset(cases)?;
        if [
            Split::Train,
            Split::Development,
            Split::Calibration,
            Split::Test,
        ]
        .iter()
        .any(|split| !cases.iter().any(|case| case.split == *split))
        {
            return Err(error("held-out scoring requires all four dataset splits"));
        }
        let requests: Vec<_> = cases
            .iter()
            .filter(|case| case.split == Split::Test)
            .map(|case| case.request.clone())
            .collect();
        let modes: BTreeSet<_> = requests
            .iter()
            .flat_map(|request| request.questions.values().map(|q| q.kind()))
            .collect();
        if !["choice", "score", "yes_no"]
            .iter()
            .all(|mode| modes.contains(mode))
        {
            return Err(error("held-out scoring requires three decision modes"));
        }
        self.admit_scoring_inputs(&requests, 1000, 50_000)
    }

    fn score_inputs(
        &self,
        inputs: Vec<ScoredRequest>,
        reuse_prefix: bool,
        progress: Option<Split>,
    ) -> Result<ScoredBatch, ValidationError> {
        let total = inputs.len();
        let role = match progress {
            Some(Split::Calibration) => "calibration",
            Some(Split::Test) => "test",
            _ => "development",
        };
        if progress.is_some() {
            eprintln!(
                "tack: loading {} for {total} {role} cases ({})",
                self.key,
                self.device.backend()
            );
        }
        let mut model = self.load_checkpoint()?;
        self.score_inputs_with_model(&mut model, inputs, reuse_prefix, progress, None)
    }

    fn model_identity(&self) -> Result<String, ValidationError> {
        Ok(super::digest(
            &serde_json::to_vec(&self.calibration_model()?)
                .map_err(|_| error("cannot serialize model identity"))?,
        ))
    }

    /// Prefill one prompt and return the logits after its last token. V2 prompts always
    /// prefill the static prefix and the dynamic suffix as two segments, so a cache hit
    /// replays exactly the tensors a miss computes.
    fn prefill(
        &self,
        model: &mut Model,
        prepared: &PreparedQuestion,
        cache: Option<(&mut PrefixCache<Model>, &str)>,
    ) -> Result<Vec<f32>, ValidationError> {
        let Some(count) = prepared.prefix_token_count else {
            model.reset();
            return model.forward(&prepared.token_ids, 0);
        };
        let layout = model
            .kv_layout()
            .ok_or_else(|| error("this model cannot prefill a v2 prompt in segments"))?;
        if count == 0 || count >= prepared.token_ids.len() {
            return Err(error("v2 prefix must leave a nonempty suffix"));
        }
        let (prefix, suffix) = prepared.token_ids.split_at(count);
        match cache {
            Some((cache, identity)) => {
                let key = PrefixKey {
                    model_identity: identity.to_owned(),
                    input_format: self.input_format.name().to_owned(),
                    prefix_token_ids_sha256: prefix_token_ids_sha256(prefix),
                };
                if let Some(snapshot) = cache.get(&key) {
                    *model = snapshot.clone();
                } else {
                    model.reset();
                    model.forward(prefix, 0)?;
                    // Admission and eviction run before the snapshot clone allocates.
                    let snapshot = &*model;
                    cache.insert_with(key, layout.snapshot_bytes(count), || snapshot.clone());
                }
            }
            None => {
                model.reset();
                model.forward(prefix, 0)?;
            }
        }
        model.forward(suffix, count)
    }

    fn score_inputs_with_model(
        &self,
        model: &mut Model,
        mut inputs: Vec<ScoredRequest>,
        reuse_prefix: bool,
        progress: Option<Split>,
        mut cache: Option<&mut PrefixCache<Model>>,
    ) -> Result<ScoredBatch, ValidationError> {
        let identity = match cache {
            Some(_) => self.model_identity()?,
            None => String::new(),
        };
        let total = inputs.len();
        let role = match progress {
            Some(Split::Calibration) => "calibration",
            Some(Split::Test) => "test",
            _ => "development",
        };
        model.reset();
        let result = (|| {
            for (case_index, input) in inputs.iter_mut().enumerate() {
                for (prepared, question) in
                    input.prepared.questions.iter().zip(&mut input.questions)
                {
                    if self.score_format == ScoreFormat::MarkerChoice {
                        let logits = if reuse_prefix {
                            let shared =
                                cache.as_deref_mut().map(|cache| (cache, identity.as_str()));
                            self.prefill(model, prepared, shared)?
                        } else {
                            model.reset();
                            model.forward(&prepared.token_ids, 0)?
                        };
                        Self::score_markers(&logits, question)?;
                        continue;
                    }
                    let prefix = if reuse_prefix {
                        let shared = cache.as_deref_mut().map(|cache| (cache, identity.as_str()));
                        let logits = self.prefill(model, prepared, shared)?;
                        Some((model.clone(), logits))
                    } else {
                        None
                    };
                    for label in &mut question.labels {
                        let mut logits = if let Some((snapshot, logits)) = &prefix {
                            *model = snapshot.clone();
                            logits.clone()
                        } else {
                            model.reset();
                            model.forward(&prepared.token_ids, 0)?
                        };
                        for (index, target) in label.token_ids.iter().enumerate() {
                            let lp = token_log_probability(&logits, *target)?;
                            label.target_logits.push(logits[*target as usize]);
                            label.token_log_probabilities.push(lp);
                            if index + 1 < label.token_ids.len() {
                                // Logits after this token predict the next answer token.
                                logits = model.forward(&[*target], prepared.token_count + index)?;
                            }
                        }
                        label.log_score = label.token_log_probabilities.iter().sum();
                    }
                    Self::normalize_question(question)?;
                }
                if progress.is_some() && ((case_index + 1) % 10 == 0 || case_index + 1 == total) {
                    eprintln!(
                        "tack: {} {role} cases complete: {}/{total}",
                        self.key,
                        case_index + 1
                    );
                }
            }
            Ok(ScoredBatch {
                format: self.score_format.name(),
                runtime: "candle-0.11.0",
                device: self.device.name(),
                precision: self.precision().to_owned(),
                weights_sha256: self.weights_identity()?,
                calibrated: false,
                cpu_backend: self.device.backend(),
                prefix_cache_reused: reuse_prefix,
                inputs,
            })
        })();
        model.reset();
        result
    }

    /// Every marker log-probability comes from the one logits row after the last prompt
    /// token. No label runs a suffix forward pass.
    fn score_markers(logits: &[f32], question: &mut ScoredQuestion) -> Result<(), ValidationError> {
        let targets = question
            .labels
            .iter()
            .map(|label| match label.token_ids.as_slice() {
                [id] => Ok(*id),
                _ => Err(error("a marker label needs exactly one token")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let log_probabilities = token_log_probabilities(logits, &targets)?;
        for ((label, target), lp) in question
            .labels
            .iter_mut()
            .zip(targets)
            .zip(log_probabilities)
        {
            label.target_logits.push(logits[target as usize]);
            label.token_log_probabilities.push(lp);
            label.log_score = lp;
        }
        Self::normalize_question(question)
    }

    fn normalize_question(question: &mut ScoredQuestion) -> Result<(), ValidationError> {
        let scores: Vec<_> = question
            .labels
            .iter()
            .map(|label| label.log_score)
            .collect();
        let probabilities = normalize_scores(&scores)?;
        let mut top = 0;
        for (index, (label, probability)) in
            question.labels.iter_mut().zip(probabilities).enumerate()
        {
            label.probability = probability;
            if scores[index] > scores[top] {
                top = index;
            }
        }
        question.top_label = question.labels[top].label_id.clone();
        Ok(())
    }
}

#[cfg(test)]
mod gemma4_tests;
#[cfg(test)]
mod llama_tests;
#[cfg(test)]
mod marker_tests;
#[cfg(test)]
mod prefix_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{digest, FilePin, ModelPin};
    use std::collections::BTreeMap;
    use tokenizers::{models::wordlevel::WordLevel, AddedToken, Tokenizer};

    #[test]
    fn owned_adapter_builder_merges_exact_delta_and_rejects_changes_or_overflow() {
        let folder = std::env::temp_dir().join(format!(
            "tack-adapter-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&folder).unwrap();
        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for projection in ["q_proj", "v_proj"] {
            let start = payload.len();
            for value in [1.0f32, 2.0, 3.0, 4.0] {
                payload.extend(value.to_le_bytes());
            }
            header.insert(format!("model.layers.0.self_attn.{projection}.weight"),serde_json::json!({"dtype":"F32","shape":[2,2],"data_offsets":[start,payload.len()]}));
        }
        let start = payload.len();
        payload.extend(5.0f32.to_le_bytes());
        header.insert(
            "other".into(),
            serde_json::json!({"dtype":"F32","shape":[1],"data_offsets":[start,payload.len()]}),
        );
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut base = (header.len() as u64).to_le_bytes().to_vec();
        base.extend(header);
        base.extend(payload);
        let config = crate::adapter::tests::CONFIG;
        let bytes = crate::adapter::tests::fixture();
        let mut files = BTreeMap::new();
        for (name, content, role) in [
            ("model.safetensors", base.as_slice(), "weights"),
            ("config.json", config, "metadata"),
        ] {
            std::fs::write(folder.join(name), content).unwrap();
            files.insert(
                name.into(),
                FilePin {
                    size: content.len() as u64,
                    sha256: digest(content),
                    role: role.into(),
                },
            );
        }
        std::fs::write(folder.join(crate::adapter::ADAPTER_FILE), &bytes).unwrap();
        let mut pin = ModelPin {
            revision: "fixture".into(),
            model_type: "qwen3".into(),
            chat_profile: None,
            shard_payload: None,
            adapter: Some(crate::AdapterPin {
                config: crate::adapter::tests::config(),
                file: FilePin {
                    size: bytes.len() as u64,
                    sha256: digest(&bytes),
                    role: "adapter".into(),
                },
            }),
            files,
        };
        let builder = sharded_builder(&pin, &folder, &candle_core::Device::Cpu).unwrap();
        for projection in ["q_proj", "v_proj"] {
            assert_eq!(
                builder
                    .get(
                        (2, 2),
                        &format!("model.layers.0.self_attn.{projection}.weight")
                    )
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap(),
                vec![vec![1.125, 2.125], vec![3.125, 4.125]]
            );
        }
        assert_eq!(
            builder
                .get_unchecked("other")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![5.0]
        );
        std::fs::write(folder.join(crate::adapter::ADAPTER_FILE), b"changed").unwrap();
        assert_eq!(
            builder
                .get((2, 2), "model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .to_vec2::<f32>()
                .unwrap()[0][0],
            1.125
        );
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu).is_err());
        let mut overflow = bytes;
        let n = u64::from_le_bytes(overflow[..8].try_into().unwrap()) as usize;
        for chunk in overflow[8 + n..].as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&f32::MAX.to_le_bytes());
        }
        std::fs::write(folder.join(crate::adapter::ADAPTER_FILE), &overflow).unwrap();
        pin.adapter.as_mut().unwrap().file.sha256 = digest(&overflow);
        let builder = sharded_builder(&pin, &folder, &candle_core::Device::Cpu).unwrap();
        assert!(builder
            .get((2, 2), "model.layers.0.self_attn.q_proj.weight")
            .is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn owned_sharded_backend_routes_tensors_and_checks_pinned_index() {
        let folder = std::env::temp_dir().join(format!(
            "tack-shards-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&folder).unwrap();
        let mut files = BTreeMap::new();
        for (filename, tensor, value) in [
            ("model-00001-of-00002.safetensors", "left", 1.25f32),
            ("model-00002-of-00002.safetensors", "right", -2.5f32),
        ] {
            let mut header =
                format!(r#"{{"{tensor}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#)
                    .into_bytes();
            while header.len() % 8 != 0 {
                header.push(b' ');
            }
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(value.to_le_bytes());
            std::fs::write(folder.join(filename), &bytes).unwrap();
            files.insert(
                filename.into(),
                FilePin {
                    size: bytes.len() as u64,
                    sha256: digest(&bytes),
                    role: "weights".into(),
                },
            );
        }
        let index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":8},
            "weight_map":{"left":"model-00001-of-00002.safetensors", "right":"model-00002-of-00002.safetensors"}
        })).unwrap();
        std::fs::write(folder.join("model.safetensors.index.json"), &index).unwrap();
        files.insert(
            "model.safetensors.index.json".into(),
            FilePin {
                size: index.len() as u64,
                sha256: digest(&index),
                role: "metadata".into(),
            },
        );
        let mut pin = ModelPin {
            revision: "fixture".into(),
            model_type: "qwen3".into(),
            chat_profile: None,
            shard_payload: None,
            adapter: None,
            files,
        };
        let builder = sharded_builder(&pin, &folder, &candle_core::Device::Cpu).unwrap();
        assert_eq!(
            builder
                .get_unchecked("left")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![1.25]
        );
        assert_eq!(
            builder
                .get_unchecked("right")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![-2.5]
        );
        assert!(builder
            .get(candle_core::Shape::from(vec![2]), "left")
            .is_err());
        let mut legacy_index: serde_json::Value = serde_json::from_slice(&index).unwrap();
        legacy_index["metadata"]["total_size"] = serde_json::json!(9);
        let legacy_bytes = serde_json::to_vec(&legacy_index).unwrap();
        std::fs::write(folder.join("model.safetensors.index.json"), &legacy_bytes).unwrap();
        let index_pin = pin.files.get_mut("model.safetensors.index.json").unwrap();
        index_pin.size = legacy_bytes.len() as u64;
        index_pin.sha256 = digest(&legacy_bytes);
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu).is_err());
        pin.shard_payload = Some(super::super::ShardPayloadPin {
            index_total_size: 9,
            tensor_payload_size: 8,
        });
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu).is_ok());
        pin.shard_payload.as_mut().unwrap().index_total_size = 10;
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu).is_err());
        pin.shard_payload.as_mut().unwrap().index_total_size = 9;
        pin.shard_payload.as_mut().unwrap().tensor_payload_size = 9;
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu).is_err());
        pin.shard_payload.as_mut().unwrap().tensor_payload_size = 0;
        assert!(pin.validate_weight_layout().is_err());
        pin.shard_payload.as_mut().unwrap().tensor_payload_size = 12_000_000_001;
        assert!(pin.validate_weight_layout().is_err());
        pin.shard_payload = None;
        std::fs::write(folder.join("model.safetensors.index.json"), &index).unwrap();
        let index_pin = pin.files.get_mut("model.safetensors.index.json").unwrap();
        index_pin.size = index.len() as u64;
        index_pin.sha256 = digest(&index);
        let bad_index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":8},
            "weight_map":{"left":"model-00002-of-00002.safetensors", "right":"model-00001-of-00002.safetensors"}
        })).unwrap();
        std::fs::write(folder.join("model.safetensors.index.json"), &bad_index).unwrap();
        let index_pin = pin.files.get_mut("model.safetensors.index.json").unwrap();
        index_pin.size = bad_index.len() as u64;
        index_pin.sha256 = digest(&bad_index);
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu)
            .err()
            .unwrap()
            .0
            .contains("index differs"));
        let missing_index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":8},
            "weight_map":{"left":"model-00001-of-00002.safetensors"}
        }))
        .unwrap();
        std::fs::write(folder.join("model.safetensors.index.json"), &missing_index).unwrap();
        let index_pin = pin.files.get_mut("model.safetensors.index.json").unwrap();
        index_pin.size = missing_index.len() as u64;
        index_pin.sha256 = digest(&missing_index);
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu)
            .err()
            .unwrap()
            .0
            .contains("weight map"));
        let mut duplicate_json_header = br#"{"same":{},"same":{}}"#.to_vec();
        while !duplicate_json_header.len().is_multiple_of(8) {
            duplicate_json_header.push(b' ');
        }
        let mut duplicate_json_bytes = (duplicate_json_header.len() as u64).to_le_bytes().to_vec();
        duplicate_json_bytes.extend(duplicate_json_header);
        assert!(validate_safetensors_header(&duplicate_json_bytes)
            .unwrap_err()
            .0
            .contains("duplicate"));
        let duplicate_header = br#"{"left":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut duplicate_header = duplicate_header.to_vec();
        while !duplicate_header.len().is_multiple_of(8) {
            duplicate_header.push(b' ');
        }
        let mut duplicate_bytes = (duplicate_header.len() as u64).to_le_bytes().to_vec();
        duplicate_bytes.extend(duplicate_header);
        duplicate_bytes.extend((-3.0f32).to_le_bytes());
        let shard_name = "model-00002-of-00002.safetensors";
        std::fs::write(folder.join(shard_name), &duplicate_bytes).unwrap();
        let shard_pin = pin.files.get_mut(shard_name).unwrap();
        shard_pin.size = duplicate_bytes.len() as u64;
        shard_pin.sha256 = digest(&duplicate_bytes);
        let duplicate_index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":8},
            "weight_map":{"left":"model-00001-of-00002.safetensors", "right":"model-00002-of-00002.safetensors"}
        })).unwrap();
        std::fs::write(
            folder.join("model.safetensors.index.json"),
            &duplicate_index,
        )
        .unwrap();
        let index_pin = pin.files.get_mut("model.safetensors.index.json").unwrap();
        index_pin.size = duplicate_index.len() as u64;
        index_pin.sha256 = digest(&duplicate_index);
        assert!(sharded_builder(&pin, &folder, &candle_core::Device::Cpu)
            .err()
            .unwrap()
            .0
            .contains("duplicate tensor"));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn heldout_counts_keep_sources_hard_targets_and_families_separate() {
        let mut cases = Vec::new();
        let mut predictions = Vec::new();
        for index in 0..9 {
            let synthetic = index >= 4;
            let soft = index == 3;
            let case: Case = serde_json::from_value(serde_json::json!({
                "id":format!("case{index}"), "family":if index < 2 { "paired".into() } else { format!("family{index}") },
                "split":"test", "source":{"kind":if synthetic { "synthetic" } else { "public" },
                    "dataset":if synthetic { "synthetic_fixture" } else { "public_fixture" },
                    "revision":"v1", "license":"Apache-2.0","url":"local:authored"},
                "request":{"version":1,"state":format!("case{index}"),"questions":{"q":{"type":"yes_no","instructions":"Yes?"}}},
                "targets":{"q": if soft { serde_json::json!({"no":0.25,"yes":0.75}) } else { serde_json::json!({"no":0.0,"yes":1.0}) }}
            })).unwrap();
            predictions.push(tack_core::Prediction {
                case_id: case.id.clone(),
                answers: BTreeMap::from([(
                    "q".into(),
                    Answer {
                        probabilities: if index == 1 {
                            BTreeMap::from([("no".into(), 0.9), ("yes".into(), 0.1)])
                        } else {
                            BTreeMap::from([("no".into(), 0.1), ("yes".into(), 0.9)])
                        },
                        abstained: index == 2,
                    },
                )]),
            });
            cases.push(case);
        }
        let report = tack_core::evaluate(&cases, &predictions).unwrap();
        let groups = heldout_groups(&cases, &predictions).unwrap();
        let public = &groups["test/public/public_fixture/yes_no"];
        assert_eq!(
            (
                public.hard_targets,
                public.hard_target_families,
                public.soft_targets,
                public.selected,
                public.correct
            ),
            (3, 2, 1, 2, 1)
        );
        assert_eq!(public.hard_target_coverage, Some(2.0 / 3.0));
        assert_eq!(public.selective_accuracy, Some(0.5));
        assert_eq!(public.pilot_passed, Some(false));
        assert_eq!(public.uncertainty.effective_families, Some(1.8));
        assert_eq!(
            report.groups["test/public/public_fixture/yes_no"].coverage,
            0.75
        );
        let synthetic = &groups["test/synthetic/synthetic_fixture/yes_no"];
        assert_eq!(
            (
                synthetic.hard_targets,
                synthetic.selected,
                synthetic.correct
            ),
            (5, 5, 5)
        );
        assert_eq!(synthetic.pilot_passed, Some(true));
        assert_eq!(synthetic.uncertainty.effective_families, Some(5.0));
        let serialized = serde_json::to_value(&groups).unwrap();
        assert_eq!(
            serialized["test/public/public_fixture/yes_no"]["uncertainty"]["method"],
            "family-hoeffding-two-totals-v1"
        );
        let mut boundary_cases = Vec::new();
        let mut boundary_predictions = Vec::new();
        for index in 0..20 {
            let mut case = cases[4].clone();
            case.id = format!("boundary{index}");
            case.request.state = serde_json::json!(case.id);
            let mut prediction = predictions[4].clone();
            prediction.case_id = case.id.clone();
            if index == 0 {
                prediction.answers.get_mut("q").unwrap().probabilities =
                    predictions[1].answers["q"].probabilities.clone();
            }
            boundary_cases.push(case);
            boundary_predictions.push(prediction);
        }
        let key = "test/synthetic/synthetic_fixture/yes_no";
        assert_eq!(
            heldout_groups(&boundary_cases, &boundary_predictions).unwrap()[key].selective_accuracy,
            Some(0.95)
        );
        assert_eq!(
            heldout_groups(&boundary_cases, &boundary_predictions).unwrap()[key].pilot_passed,
            Some(true)
        );
        boundary_predictions[0]
            .answers
            .get_mut("q")
            .unwrap()
            .probabilities = predictions[4].answers["q"].probabilities.clone();
        for prediction in &mut boundary_predictions[16..] {
            prediction.answers.get_mut("q").unwrap().abstained = true;
        }
        assert_eq!(
            heldout_groups(&boundary_cases, &boundary_predictions).unwrap()[key]
                .hard_target_coverage,
            Some(0.8)
        );
        assert_eq!(
            heldout_groups(&boundary_cases, &boundary_predictions).unwrap()[key].pilot_passed,
            Some(true)
        );
        boundary_predictions[15]
            .answers
            .get_mut("q")
            .unwrap()
            .abstained = true;
        assert_eq!(
            heldout_groups(&boundary_cases, &boundary_predictions).unwrap()[key].pilot_passed,
            Some(false)
        );
        for case in &mut boundary_cases {
            case.targets.insert(
                "q".into(),
                BTreeMap::from([("no".into(), 0.5), ("yes".into(), 0.5)]),
            );
        }
        let soft = heldout_groups(&boundary_cases, &boundary_predictions).unwrap();
        assert_eq!(soft[key].pilot_passed, None);
        assert_eq!(soft[key].hard_target_coverage, None);
        assert_eq!(
            soft[key].uncertainty.unavailable_reason,
            Some("no_hard_targets")
        );
        assert!(soft[key].uncertainty.ratio_of_expected_totals.is_none());
    }

    pub(super) fn authored_fit(artifact: &CalibrationArtifact) -> ConfidenceFit {
        let selection = tack_core::parse_json(&serde_json::json!({
            "format":"tack-confidence-selection-v1", "split":"calibration",
            "model":artifact.model,
            "calibration_artifact_sha256": digest(&serde_json::to_vec(artifact).unwrap()),
            "requirements":{"minimum_selective_accuracy":0.95,"minimum_coverage":0.8},
            "search":"observed-probability-margin-v1", "feasible":true,
            "modes": (["choice", "score", "yes_no"].into_iter().map(|mode| (mode.to_string(), serde_json::json!({
                "controls":{"minimum_top_probability":0.7,"minimum_margin":0.4}, "failure":null,
                "groups":[{"source_kind":"synthetic","dataset":"fixture","hard_targets":1,
                    "soft_targets":0,"hard_target_families":1,"selected":1,"correct":1,
                    "coverage":1.0,"selective_accuracy":1.0}]
            }))).collect::<BTreeMap<_, _>>())
        }).to_string()).unwrap();
        ConfidenceFit {
            format: "tack-confidence-fit-v1".into(),
            quality_accepted: false,
            calibration: artifact.clone(),
            selection,
        }
    }

    // Explicit opt-in: this test needs local pinned weights; it never downloads them.
    #[test]
    fn loaded_session_matches_one_shot_and_survives_rejected_requests() {
        let Some(root) = std::env::var_os("TACK_SESSION_MODELS") else {
            return;
        };
        for key in ["smollm2-360m-instruct", "qwen3-0.6b"] {
            let local = LocalTokenizer::load(std::path::Path::new(&root), key).unwrap();
            let artifact = CalibrationArtifact {
                format: "tack-calibration-v1".into(),
                split: Split::Calibration,
                model: local.calibration_model().unwrap(),
                digest_encoding: "tack-serde-json-v1".into(),
                calibration_cases_sha256: "5".repeat(64),
                scores_sha256: "6".repeat(64),
                temperatures: ["choice", "score", "yes_no"]
                    .into_iter()
                    .map(|mode| {
                        (
                            mode.into(),
                            tack_core::TemperatureFit {
                                temperature: 2.0,
                                observations: 1,
                                before_nll: 1.0,
                                after_nll: 0.9,
                                at_bound: false,
                            },
                        )
                    })
                    .collect(),
            };
            let fit = authored_fit(&artifact);
            let input: DecisionInput = tack_core::parse_json(r#"{"request":{"version":1,"state":"temperature is 12","questions":{"q":{"type":"yes_no","instructions":"Is the temperature at least 10?"}}},"controls":{"q":{"minimum_top_probability":0,"minimum_margin":0}}}"#).unwrap();
            let expected =
                serde_json::to_value(local.decide_fitted(&input, &fit).unwrap()).unwrap();
            let temporary = std::env::temp_dir().join(format!(
                "tack-session-{}-{}-{}",
                std::process::id(),
                key,
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            struct Cleanup(std::path::PathBuf);
            impl Drop for Cleanup {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            std::fs::create_dir(&temporary).unwrap();
            let _cleanup = Cleanup(temporary.clone());
            let folder = temporary.join(key).join(&local.pin.revision);
            std::fs::create_dir_all(&folder).unwrap();
            for name in local.pin.files.keys() {
                std::fs::hard_link(local.folder.join(name), folder.join(name)).unwrap();
            }
            let loaded = LocalTokenizer::load(&temporary, key).unwrap();
            let mut session = loaded.session(&fit).unwrap();
            // Removing only this temporary hard link proves requests do not reload weights.
            std::fs::remove_file(folder.join("model.safetensors")).unwrap();
            assert!(loaded.decide_fitted(&input, &fit).is_err());
            assert_eq!(
                serde_json::to_value(session.decide(&input).unwrap()).unwrap(),
                expected
            );
            let mut changed = input.clone();
            changed.request.state = serde_json::json!("temperature is 2");
            let changed_expected =
                serde_json::to_value(local.decide_fitted(&changed, &fit).unwrap()).unwrap();
            assert_eq!(
                serde_json::to_value(session.decide(&changed).unwrap()).unwrap(),
                changed_expected
            );
            let mut invalid = input.clone();
            invalid.controls.get_mut("q").unwrap().minimum_margin = -1.0;
            assert!(session.decide(&invalid).is_err());
            assert_eq!(
                serde_json::to_value(session.decide(&input).unwrap()).unwrap(),
                expected
            );
            // A forward error after prefill must also clear all cached tensors.
            let mut admitted = local.admit_decision(&input).unwrap();
            admitted[0].questions[0].labels[0].token_ids[0] = u32::MAX;
            assert!(local
                .score_inputs_with_model(&mut session.model, admitted, true, None, None)
                .is_err());
            assert_eq!(
                serde_json::to_value(session.decide(&input).unwrap()).unwrap(),
                expected
            );
            // The session owns its fit, so subsequent caller mutations cannot change it.
            let mut changed_fit = fit;
            changed_fit.quality_accepted = true;
            assert!(changed_fit
                .validate(&local.calibration_model().unwrap())
                .is_err());
            assert_eq!(
                serde_json::to_value(session.decide(&input).unwrap()).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn calibrated_answers_use_raw_scores_before_confidence_controls() {
        let input: DecisionInput = tack_core::parse_json(r#"{"request":{"version":1,"state":"authored","questions":{"choice":{"type":"choice","instructions":"Choose","options":[{"id":"no","description":"No"},{"id":"yes","description":"Yes"}]},"score":{"type":"score","instructions":"Rate","levels":[{"id":"no","description":"Low","value":0},{"id":"yes","description":"High","value":10}]},"yes_no":{"type":"yes_no","instructions":"Yes?"}}},"controls":{"choice":{"minimum_top_probability":0.75,"minimum_margin":0},"score":{"minimum_top_probability":0.75,"minimum_margin":0},"yes_no":{"minimum_top_probability":0.75,"minimum_margin":0}}}"#).unwrap();
        let model: CalibrationModel = serde_json::from_value(serde_json::json!({
            "model":"fixture", "revision":"v1", "weights_sha256":"1".repeat(64),
            "tokenizer_sha256":"2".repeat(64), "template_sha256":"3".repeat(64),
            "system_sha256":"4".repeat(64), "training_manifest_sha256":null,
            "input_format":"fixture", "score_format":"fixture", "tokenizer_version":"fixture",
            "runtime":"fixture", "device":"cpu", "precision":"f32", "cpu_backend":"fixture"
        }))
        .unwrap();
        let artifact = CalibrationArtifact {
            format: "tack-calibration-v1".into(),
            split: Split::Calibration,
            model: model.clone(),
            digest_encoding: "tack-serde-json-v1".into(),
            calibration_cases_sha256: "5".repeat(64),
            scores_sha256: "6".repeat(64),
            temperatures: ["choice", "score", "yes_no"]
                .into_iter()
                .map(|mode| {
                    (
                        mode.into(),
                        tack_core::TemperatureFit {
                            temperature: 2.0,
                            observations: 1,
                            before_nll: 1.0,
                            after_nll: 0.9,
                            at_bound: false,
                        },
                    )
                })
                .collect(),
        };
        let mut questions: Vec<_> = input
            .request
            .questions
            .keys()
            .map(|id| ScoredQuestion {
                question_id: id.clone(),
                top_label: "yes".into(),
                labels: [("no", 0.0, 0.2), ("yes", 4.0_f64.ln(), 0.8)]
                    .into_iter()
                    .map(|(id, log_score, probability)| LabelScore {
                        label_id: id.into(),
                        answer_text: id.into(),
                        token_ids: vec![],
                        target_logits: vec![],
                        token_log_probabilities: vec![],
                        log_score,
                        probability,
                    })
                    .collect(),
            })
            .collect();
        let raw = decision_answers(&input, &questions, None).unwrap();
        let raw_decisions = input.decide(&raw).unwrap();
        let calibrated = decision_answers(&input, &questions, Some((&artifact, &model))).unwrap();
        let decisions = input.decide(&calibrated).unwrap();
        for id in input.request.questions.keys() {
            assert!((calibrated[id].probabilities["yes"] - 2.0 / 3.0).abs() < 1e-12);
            assert!(matches!(
                raw_decisions[id].status,
                tack_core::DecisionStatus::Selected { .. }
            ));
            assert!(matches!(
                decisions[id].status,
                tack_core::DecisionStatus::Uncertain {
                    reason: tack_core::UncertainReason::BelowProbability
                }
            ));
        }
        assert!((decisions["score"].expected_score.unwrap() - 20.0 / 3.0).abs() < 1e-12);
        let fit = authored_fit(&artifact);
        let text = serde_json::to_string(&fit).unwrap();
        let loaded = load_confidence_fit(&text, &model).unwrap();
        assert_eq!(serde_json::to_string(&loaded).unwrap(), text);
        let effective = loaded.effective_input(&input, &model).unwrap();
        for controls in effective.controls.values() {
            assert_eq!(controls.minimum_top_probability, 0.75);
            assert_eq!(controls.minimum_margin, 0.4);
        }
        assert!(effective
            .decide(&calibrated)
            .unwrap()
            .values()
            .all(|decision| matches!(
                decision.status,
                tack_core::DecisionStatus::Uncertain { .. }
            )));
        for text in [
            text.replacen("\"quality_accepted\":false", "\"quality_accepted\":true", 1),
            text.replacen("\"format\":", "\"extra\":true,\"format\":", 1),
            text.replacen("\"format\":", "\"format\":\"duplicate\",\"format\":", 1),
            " ".repeat(2 * 1024 * 1024 + 1),
        ] {
            assert!(load_confidence_fit(&text, &model).is_err());
        }
        let mut changed = loaded;
        changed
            .calibration
            .temperatures
            .get_mut("choice")
            .unwrap()
            .temperature = 3.0;
        assert!(changed.effective_input(&input, &model).is_err());
        questions[0].labels.push(LabelScore {
            label_id: "no".into(),
            answer_text: "no".into(),
            token_ids: vec![],
            target_logits: vec![],
            token_log_probabilities: vec![],
            log_score: 0.0,
            probability: 0.2,
        });
        assert!(
            decision_answers(&input, &questions, Some((&artifact, &model)))
                .unwrap_err()
                .0
                .contains("duplicate")
        );
    }

    #[test]
    fn preflight_rejects_colliding_answers_and_context_overflow_without_weights() {
        let folder = std::env::temp_dir().join(format!("tack-scoring-{}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        let build = |context, distinguish| {
            let content = format!(r#"{{"max_position_embeddings":{context},"eos_token_id":1}}"#);
            std::fs::write(folder.join("config.json"), &content).unwrap();
            let mut vocab = vec![("[UNK]".into(), 0), ("<|im_end|>".into(), 1)];
            if distinguish {
                vocab.extend([("\"no\"".into(), 2), ("\"yes\"".into(), 3)]);
                vocab.extend((0..256).map(|i| (format!("\"label{i}\""), i + 4)));
            }
            let model = WordLevel::builder()
                .vocab(vocab.into_iter().collect())
                .unk_token("[UNK]".into())
                .build()
                .unwrap();
            let mut tokenizer = Tokenizer::new(model);
            tokenizer
                .add_special_tokens([AddedToken::from("<|im_end|>", true)])
                .unwrap();
            LocalTokenizer {
                key: "fixture".into(),
                pin: ModelPin {
                    revision: "fixture".into(),
                    model_type: "llama".into(),
                    chat_profile: None,
                    shard_payload: None,
                    adapter: None,
                    files: BTreeMap::from([
                        (
                            "config.json".into(),
                            FilePin {
                                size: content.len() as u64,
                                sha256: digest(content.as_bytes()),
                                role: "metadata".into(),
                            },
                        ),
                        (
                            "tokenizer.json".into(),
                            FilePin {
                                size: 1,
                                sha256: "2".repeat(64),
                                role: "metadata".into(),
                            },
                        ),
                        (
                            "model.safetensors".into(),
                            FilePin {
                                size: 1,
                                sha256: "1".repeat(64),
                                role: "weights".into(),
                            },
                        ),
                    ]),
                },
                folder: folder.clone(),
                tokenizer,
                template_sha256: "3".repeat(64),
                trained: None,
                release: None,
                input_format: crate::InputFormat::V1,
                score_format: ScoreFormat::SequenceLogsum,
                markers: Vec::new(),
                device: DeviceSelection::Cpu,
                device_report: DeviceSelection::Cpu.explicit_report(),
            }
        };
        let request: Request = tack_core::parse_json(r#"{"version":1,"state":"state","questions":{"q":{"type":"yes_no","instructions":"Is this eligible?"}}}"#).unwrap();
        let mut local = build(8192, false);
        let cpu_model = local.calibration_model().unwrap();
        let artifact = CalibrationArtifact {
            format: "tack-calibration-v1".into(),
            split: Split::Calibration,
            model: cpu_model.clone(),
            digest_encoding: "tack-serde-json-v1".into(),
            calibration_cases_sha256: "5".repeat(64),
            scores_sha256: "6".repeat(64),
            temperatures: ["choice", "score", "yes_no"]
                .into_iter()
                .map(|mode| {
                    (
                        mode.into(),
                        tack_core::TemperatureFit {
                            temperature: 1.0,
                            observations: 1,
                            before_nll: 1.0,
                            after_nll: 1.0,
                            at_bound: false,
                        },
                    )
                })
                .collect(),
        };
        let fit = authored_fit(&artifact);
        local.device = DeviceSelection::Metal;
        let metal_model = local.calibration_model().unwrap();
        assert_eq!(metal_model.device, "metal");
        assert_eq!(metal_model.cpu_backend, "metal");
        assert_ne!(cpu_model, metal_model);
        assert!(fit.validate(&metal_model).is_err());
        local.device = DeviceSelection::Cpu;
        assert!(local.check_forward(&[]).unwrap_err().0.contains("1..16"));
        assert!(local
            .check_forward(&vec![request.clone(); 17])
            .unwrap_err()
            .0
            .contains("1..16"));
        assert!(local
            .check_forward(std::slice::from_ref(&request))
            .unwrap_err()
            .0
            .contains("identical answer"));
        local
            .tokenizer
            .add_special_tokens([AddedToken::from("[UNK]", true)])
            .unwrap();
        assert!(local
            .check_forward(std::slice::from_ref(&request))
            .unwrap_err()
            .0
            .contains("special tokens"));
        let local = build(1, false);
        assert!(local
            .check_forward(std::slice::from_ref(&request))
            .unwrap_err()
            .0
            .contains("budgets"));
        let local = build(8192, true);
        let wide: Request = serde_json::from_value(serde_json::json!({
            "version": 1, "state": "state", "questions": {"q": {
                "type": "choice", "instructions": "Choose a label", "options":
                (0..77).map(|i| serde_json::json!({"id": format!("label{i}"), "description": format!("Label {i}")})).collect::<Vec<_>>()
            }}
        })).unwrap();
        assert!(local.scoring_inputs(std::slice::from_ref(&wide)).is_err());
        let admitted = local
            .admit_scoring_inputs(std::slice::from_ref(&wide), 1_000, 50_000)
            .unwrap();
        assert_eq!(admitted[0].questions[0].labels.len(), 77);
        let mut decision = DecisionInput {
            request: wide.clone(),
            controls: [("q".into(), ConfidenceControls::default())].into(),
        };
        assert_eq!(
            local.admit_decision(&decision).unwrap()[0].questions[0]
                .labels
                .len(),
            77
        );
        if let tack_core::Question::Choice { options, .. } =
            decision.request.questions.get_mut("q").unwrap()
        {
            *options = (0..256)
                .map(|i| tack_core::ChoiceOption {
                    id: format!("label{i}"),
                    description: format!("Label {i}"),
                })
                .collect();
        }
        assert_eq!(
            local.admit_decision(&decision).unwrap()[0].questions[0]
                .labels
                .len(),
            256
        );
        decision.controls.get_mut("q").unwrap().minimum_margin = -1.0;
        assert!(local
            .decide(&decision)
            .unwrap_err()
            .0
            .contains("confidence thresholds"));
        decision.controls.get_mut("q").unwrap().minimum_margin = 0.0;
        let mut artifact = CalibrationArtifact {
            format: "tack-calibration-v1".into(),
            split: Split::Calibration,
            model: local.calibration_model().unwrap(),
            digest_encoding: "tack-serde-json-v1".into(),
            calibration_cases_sha256: "5".repeat(64),
            scores_sha256: "6".repeat(64),
            temperatures: ["choice", "score", "yes_no"]
                .into_iter()
                .map(|mode| {
                    (
                        mode.into(),
                        tack_core::TemperatureFit {
                            temperature: 1.0,
                            observations: 1,
                            before_nll: 1.0,
                            after_nll: 1.0,
                            at_bound: false,
                        },
                    )
                })
                .collect(),
        };
        // No weight file exists. Identity rejection must occur before any load attempt.
        artifact.model.weights_sha256 = "0".repeat(64);
        assert!(local
            .decide_calibrated(&decision, &artifact)
            .unwrap_err()
            .0
            .contains("identity mismatch"));
        artifact.model = local.calibration_model().unwrap();
        let fit = authored_fit(&artifact);
        let mut invalid_fit = fit.clone();
        invalid_fit.selection.model.cpu_backend = "other".into();
        assert!(local
            .decide_fitted(&decision, &invalid_fit)
            .unwrap_err()
            .0
            .contains("identity mismatch"));
        assert!(local
            .session(&invalid_fit)
            .err()
            .unwrap()
            .0
            .contains("identity mismatch"));
        let mut infeasible = fit;
        infeasible.selection.feasible = false;
        for mode in infeasible.selection.modes.values_mut() {
            mode.controls = None;
            mode.failure = Some("no_feasible_thresholds".into());
            for group in &mut mode.groups {
                group.selected = None;
                group.correct = None;
                group.coverage = None;
                group.selective_accuracy = None;
            }
        }
        infeasible
            .validate(&local.calibration_model().unwrap())
            .unwrap();
        assert!(local
            .decide_fitted(&decision, &infeasible)
            .unwrap_err()
            .0
            .contains("infeasible"));
        assert!(local
            .session(&infeasible)
            .err()
            .unwrap()
            .0
            .contains("infeasible"));
        artifact.temperatures.get_mut("choice").unwrap().temperature = 0.0;
        assert!(local
            .decide_calibrated(&decision, &artifact)
            .unwrap_err()
            .0
            .contains("temperature"));
        let mut bad = request.questions["q"].clone();
        if let tack_core::Question::YesNo { instructions } = &mut bad {
            *instructions = " ".into();
        }
        decision.request.questions.insert("z-invalid".into(), bad);
        decision
            .controls
            .insert("z-invalid".into(), ConfidenceControls::default());
        assert!(local
            .decide(&decision)
            .unwrap_err()
            .0
            .contains("instructions"));
        let case = |id: &str, split, mut request: Request| {
            request.state = serde_json::json!(id);
            Case {
                id: id.into(),
                family: id.into(),
                split,
                source: tack_core::Provenance {
                    kind: tack_core::SourceKind::Synthetic,
                    dataset: "fixture".into(),
                    revision: "fixture".into(),
                    license: "Apache-2.0".into(),
                    url: "fixture".into(),
                },
                targets: request
                    .questions
                    .iter()
                    .map(|(id, q)| {
                        (
                            id.clone(),
                            q.labels()
                                .into_iter()
                                .enumerate()
                                .map(|(i, label)| (label.into(), f64::from(i == 0)))
                                .collect(),
                        )
                    })
                    .collect(),
                request,
                diagnostic: None,
            }
        };
        // Non-development labels collide under the fixture tokenizer. Their inclusion
        // in scoring would fail, although their dataset contracts are valid.
        let mut excluded = wide.clone();
        if let tack_core::Question::Choice { options, .. } =
            &mut excluded.questions.get_mut("q").unwrap()
        {
            for option in options {
                option.id = format!("unencoded-{}", option.id);
            }
        }
        let cases = vec![
            case("dev", Split::Development, wide),
            case("test", Split::Test, excluded.clone()),
            case("cal", Split::Calibration, excluded.clone()),
            case("train", Split::Train, excluded),
        ];
        let selected = local.admit_development(&cases).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].questions[0].labels.len(), 77);
        assert!(local.admit_development(&cases[1..]).is_err());
        let invalid_requirements = tack_core::ThresholdRequirements {
            minimum_selective_accuracy: 1.1,
            minimum_coverage: 0.8,
        };
        assert!(local
            .fit_confidence(&[], &invalid_requirements)
            .unwrap_err()
            .0
            .contains("threshold requirements"));
        let mut calibration_cases = cases.clone();
        assert!(local
            .fit_calibration(&calibration_cases)
            .unwrap_err()
            .0
            .contains("three decision modes"));
        // Other splits deliberately contain unencodable labels. They must never be prepared.
        calibration_cases[0] = case("dev", Split::Development, cases[1].request.clone());
        let mut calibration_request = request.clone();
        calibration_request.questions.insert(
            "choice".into(),
            tack_core::Question::Choice {
                instructions: "Choose".into(),
                options: vec![
                    tack_core::ChoiceOption {
                        id: "label0".into(),
                        description: "Zero".into(),
                    },
                    tack_core::ChoiceOption {
                        id: "label1".into(),
                        description: "One".into(),
                    },
                ],
            },
        );
        calibration_request.questions.insert(
            "score".into(),
            tack_core::Question::Score {
                instructions: "Rate".into(),
                levels: vec![
                    tack_core::ScoreLevel {
                        id: "label0".into(),
                        description: "Low".into(),
                        value: 0.0,
                    },
                    tack_core::ScoreLevel {
                        id: "label1".into(),
                        description: "High".into(),
                        value: 1.0,
                    },
                ],
            },
        );
        calibration_cases[2] = case("cal", Split::Calibration, calibration_request);
        calibration_cases.push(case(
            "cal-two",
            Split::Calibration,
            calibration_cases[2].request.clone(),
        ));
        let admitted = local.admit_calibration(&calibration_cases).unwrap();
        assert_eq!(admitted.len(), 2);
        assert_eq!(admitted[0].questions.len(), 3);
        assert!(!admitted[0].prepared.questions[0].prompt.contains("cal-two"));
        assert!(admitted[1].prepared.questions[0].prompt.contains("cal-two"));
        let mut test_cases = calibration_cases.clone();
        test_cases[1] = case("test", Split::Test, calibration_cases[2].request.clone());
        test_cases[2] = case("cal", Split::Calibration, cases[1].request.clone());
        test_cases[4] = case("cal-two", Split::Calibration, cases[1].request.clone());
        let admitted = local.admit_test(&test_cases).unwrap();
        assert_eq!(admitted.len(), 1);
        assert_eq!(admitted[0].questions.len(), 3);
        assert!(admitted[0].prepared.questions[0].prompt.contains("test"));
        assert!(local
            .admit_test(&test_cases[1..])
            .unwrap_err()
            .0
            .contains("four dataset splits"));
        let mut heldout_artifact = artifact.clone();
        heldout_artifact
            .temperatures
            .get_mut("choice")
            .unwrap()
            .temperature = 1.0;
        let heldout_fit = authored_fit(&heldout_artifact);
        assert!(local
            .score_test_fitted(&test_cases, &heldout_fit)
            .unwrap_err()
            .0
            .contains("calibration binding mismatch"));
        let mut later_test = case("test-two", Split::Test, test_cases[1].request.clone());
        if let tack_core::Question::Choice { options, .. } =
            later_test.request.questions.get_mut("choice").unwrap()
        {
            options[0].id = "unencoded-a".into();
            options[1].id = "unencoded-b".into();
        }
        later_test.targets.insert(
            "choice".into(),
            BTreeMap::from([("unencoded-a".into(), 1.0), ("unencoded-b".into(), 0.0)]),
        );
        test_cases.push(later_test);
        assert!(local
            .score_test_fitted(&test_cases, &heldout_fit)
            .unwrap_err()
            .0
            .contains("identical answer token sequences"));
        assert!(local
            .fit_calibration(&calibration_cases[1..])
            .unwrap_err()
            .0
            .contains("four dataset splits"));
        // Even an invalid later case fails admission before the missing weight file.
        let later = calibration_cases.last_mut().unwrap();
        if let tack_core::Question::Choice { options, .. } =
            later.request.questions.get_mut("choice").unwrap()
        {
            options[0].id = "unencoded-a".into();
            options[1].id = "unencoded-b".into();
        }
        later.targets.insert(
            "choice".into(),
            BTreeMap::from([("unencoded-a".into(), 1.0), ("unencoded-b".into(), 0.0)]),
        );
        assert!(local
            .fit_calibration(&calibration_cases)
            .unwrap_err()
            .0
            .contains("identical answer"));

        assert!(local
            .admit_scoring_inputs(&vec![request.clone(); 1_001], 1_000, 50_000)
            .is_err());
        assert!(local
            .admit_scoring_inputs(&[cases[0].request.clone()], 1_000, 76)
            .unwrap_err()
            .0
            .contains("at most 76"));
        let mut invalid_development = cases.clone();
        invalid_development[1].split = Split::Development;
        assert!(local
            .score_development(&invalid_development)
            .unwrap_err()
            .0
            .contains("identical answer"));
        let mut many = request.clone();
        many.questions = (0..32)
            .map(|i| (format!("q{i}"), request.questions["q"].clone()))
            .collect();
        assert!(local.scoring_inputs(std::slice::from_ref(&many)).is_ok());
        assert!(local
            .check_forward(&[many, request])
            .unwrap_err()
            .0
            .contains("at most 64"));
        std::fs::remove_dir_all(folder).unwrap();
    }
}

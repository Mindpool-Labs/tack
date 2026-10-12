use super::{
    answer_text, checked_file, error, normalize_scores, token_log_probability,
    validate_sequence_budget, LocalTokenizer, PreparedInput, SCORE_FORMAT,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{llama, qwen3};
use serde::Serialize;
use std::collections::BTreeSet;
use tack_core::{Request, ValidationError};

#[derive(Debug, Serialize)]
pub struct CheckpointSummary {
    pub model: String,
    pub revision: String,
    pub runtime: &'static str,
    pub device: &'static str,
    pub precision: &'static str,
    pub checkpoint_loaded: bool,
    pub forward_tested: bool,
}

#[derive(Debug, Serialize)]
pub struct ScoredBatch {
    pub format: &'static str,
    pub runtime: &'static str,
    pub device: &'static str,
    pub precision: &'static str,
    pub weights_sha256: String,
    pub calibrated: bool,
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

// Models keep different cache types; each label starts from an empty cache.
enum Model {
    Qwen(Box<qwen3::ModelForCausalLM>),
    Llama(Box<llama::Llama>, Box<llama::Cache>, Box<llama::Cache>),
}
impl Model {
    fn reset(&mut self) {
        match self {
            Self::Qwen(model) => model.clear_kv_cache(),
            Self::Llama(_, cache, empty) => *cache = empty.clone(),
        }
    }
    fn forward(&mut self, ids: &[u32], offset: usize) -> Result<Vec<f32>, ValidationError> {
        let input = Tensor::from_slice(ids, (1, ids.len()), &Device::Cpu)
            .map_err(|_| error("cannot create model input"))?;
        let logits = match self {
            Self::Qwen(model) => model.forward(&input, offset),
            Self::Llama(model, cache, _) => model.forward(&input, offset, cache),
        }
        .map_err(|_| error("CPU model forward failed"))?;
        logits
            .flatten_all()
            .and_then(|x| x.to_vec1::<f32>())
            .map_err(|_| error("cannot read CPU model logits"))
    }
}

impl LocalTokenizer {
    fn load_checkpoint(&self) -> Result<Model, ValidationError> {
        let config = checked_file(&self.folder, "config.json", &self.pin.files["config.json"])?;
        let weights = checked_file(
            &self.folder,
            "model.safetensors",
            &self.pin.files["model.safetensors"],
        )?;
        let device = Device::Cpu;
        let builder = VarBuilder::from_buffered_safetensors(weights, DType::F32, &device)
            .map_err(|_| error("cannot read pinned safetensors checkpoint"))?;
        match self.pin.model_type.as_str() {
            "qwen3" => {
                let cfg: qwen3::Config = serde_json::from_slice(&config)
                    .map_err(|_| error("invalid Qwen3 configuration"))?;
                Ok(Model::Qwen(Box::new(
                    qwen3::ModelForCausalLM::new(&cfg, builder)
                        .map_err(|_| error("Qwen3 checkpoint tensor loading failed"))?,
                )))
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
                ))
            }
            _ => Err(error("unsupported checkpoint model")),
        }
    }

    /// Loads all expected parameter tensors on CPU. No generation or probability scoring.
    pub fn check_checkpoint(&self) -> Result<CheckpointSummary, ValidationError> {
        let _model = self.load_checkpoint()?;
        Ok(CheckpointSummary {
            model: self.key.clone(),
            revision: self.pin.revision.clone(),
            runtime: "candle-0.11.0",
            device: "cpu",
            precision: "f32",
            checkpoint_loaded: true,
            forward_tested: false,
        })
    }

    fn scoring_inputs(&self, requests: &[Request]) -> Result<Vec<ScoredRequest>, ValidationError> {
        if requests.is_empty() || requests.len() > 16 {
            return Err(error("forward check needs 1..16 requests"));
        }
        let config = checked_file(&self.folder, "config.json", &self.pin.files["config.json"])?;
        let config: serde_json::Value =
            serde_json::from_slice(&config).map_err(|_| error("invalid model configuration"))?;
        let context = config["max_position_embeddings"]
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| error("invalid model context limit"))?;
        let end = self
            .tokenizer
            .token_to_id("<|im_end|>")
            .ok_or_else(|| error("missing end-turn token"))?;
        if config["eos_token_id"].as_u64() != Some(end as u64) {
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
        for request in requests {
            let prepared = self.prepare(request)?;
            let mut questions = Vec::new();
            for input in &prepared.questions {
                let mut labels = Vec::new();
                let mut unique = BTreeSet::new();
                for id in request.questions[&input.question_id].labels() {
                    answers += 1;
                    if answers > 64 {
                        return Err(error("forward check supports at most 64 answer sequences"));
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
        let mut inputs = self.scoring_inputs(requests)?;
        let mut model = self.load_checkpoint()?;
        for input in &mut inputs {
            for (prepared, question) in input.prepared.questions.iter().zip(&mut input.questions) {
                for label in &mut question.labels {
                    model.reset();
                    let mut logits = model.forward(&prepared.token_ids, 0)?;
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
            }
        }
        Ok(ScoredBatch {
            format: SCORE_FORMAT,
            runtime: "candle-0.11.0",
            device: "cpu",
            precision: "f32",
            weights_sha256: self.pin.files["model.safetensors"].sha256.clone(),
            calibrated: false,
            inputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{digest, FilePin, ModelPin};
    use std::collections::BTreeMap;
    use tokenizers::{models::wordlevel::WordLevel, AddedToken, Tokenizer};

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
                                sha256: "fixture".into(),
                                role: "metadata".into(),
                            },
                        ),
                    ]),
                },
                folder: folder.clone(),
                tokenizer,
                template_sha256: "fixture".into(),
            }
        };
        let request: Request = tack_core::parse_json(r#"{"version":1,"state":"state","questions":{"q":{"type":"yes_no","instructions":"Is this eligible?"}}}"#).unwrap();
        let mut local = build(8192, false);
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

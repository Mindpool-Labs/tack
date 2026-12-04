//! Integrity checks for local training exports. These checks do not attest training or quality.
use super::{
    adapter, checked_file, digest, error, AdapterConfig, AdapterPin, FilePin, LocalTokenizer,
    Manifest, ModelPin, INPUT_FORMAT, INPUT_FORMAT_V2,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::Read, path::Path};
use tack_core::{Provenance, Split, ValidationError};

#[derive(Debug, Clone, Serialize)]
pub struct TrainedIdentity {
    pub base_model: String,
    pub base_revision: String,
    pub base_weights_sha256: String,
    pub weights_sha256: String,
    pub training_manifest_sha256: String,
    pub data_sha256: String,
    pub training_records_sha256: String,
    pub training_tool_sha256: String,
    pub quality_accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportFile {
    size: u64,
    sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Optimizer {
    name: String,
    betas: [f64; 2],
    eps: f64,
    weight_decay: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingSchedule {
    version: String,
    unique_question_count: usize,
    public_count: usize,
    prepared_view_count: usize,
    updates: usize,
    prepared_sha256: String,
    schedule_sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainingRecord {
    format: String,
    #[serde(default)]
    adapter: Option<AdapterConfig>,
    #[serde(default)]
    training_code_sha256: Option<BTreeMap<String, String>>,
    #[serde(default)]
    gradient_checkpointing: Option<bool>,
    #[serde(default)]
    training_schedule: Option<TrainingSchedule>,
    base_model: String,
    base_revision: String,
    base_weights_sha256: String,
    data_sha256: String,
    split: Split,
    training_cases: usize,
    training_questions: usize,
    training_sources: Vec<Provenance>,
    training_records_sha256: String,
    record_digest_encoding: String,
    objective: String,
    runtime_versions: BTreeMap<String, String>,
    device: String,
    precision: String,
    input_format: String,
    optimizer: Optimizer,
    gradient_norm_limit: f64,
    torch_threads: usize,
    torch_interop_threads: usize,
    deterministic_algorithms: bool,
    training_tool_sha256: String,
    learning_rate: f64,
    seed: u32,
    max_seconds: u32,
    calibrated: bool,
    quality_accepted: bool,
    steps: usize,
    first_step_nll: f64,
    last_step_nll: f64,
    files: BTreeMap<String, ExportFile>,
}

/// Marker-choice training reads one marker token per label from v2 prompts.
const MARKER_CHOICE_OBJECTIVE: &str = "marker-choice-distribution-nll-v1";

fn require(condition: bool, message: &str) -> Result<(), ValidationError> {
    if condition {
        Ok(())
    } else {
        Err(error(message))
    }
}

fn sha(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_record(folder: &Path) -> Result<(TrainingRecord, String), ValidationError> {
    require(
        !folder.is_symlink() && folder.is_dir(),
        "training export must be a regular directory",
    )?;
    let path = folder.join("training.json");
    require(
        !path.is_symlink() && path.is_file(),
        "missing or symlink training completion marker",
    )?;
    let mut bytes = Vec::new();
    super::open_regular_file(&path)?
        .take(1_048_577)
        .read_to_end(&mut bytes)
        .map_err(|_| error("cannot read training completion marker"))?;
    require(
        bytes.len() <= 1_048_576,
        "training completion marker exceeds 1 MiB",
    )?;
    let text = std::str::from_utf8(&bytes).map_err(|_| error("invalid training metadata UTF-8"))?;
    let record =
        tack_core::parse_json(text).map_err(|_| error("invalid training metadata JSON"))?;
    Ok((record, digest(&bytes)))
}

fn validate_record(record: &TrainingRecord, base: &ModelPin) -> Result<(), ValidationError> {
    let adapted = match (record.format.as_str(), &record.adapter) {
        ("tack-training-v1", None) => {
            require(
                record.training_code_sha256.is_none()
                    && record.gradient_checkpointing.is_none()
                    && record.training_schedule.is_none(),
                "adapter settings cannot appear in full-weight exports",
            )?;
            require(
                base.files.contains_key("model.safetensors"),
                "training exports from sharded base models are not supported",
            )?;
            false
        }
        ("tack-lora-training-v1", Some(config)) => {
            config.validate()?;
            let helpers = record
                .training_code_sha256
                .as_ref()
                .ok_or_else(|| error("missing adapter training code hashes"))?;
            let mut expected_helpers = vec![
                "check_development_admission.py",
                "check_forward_parity.py",
                "lora.py",
                "model_assets.py",
                "train_local.py",
            ];
            if record.training_schedule.is_some() {
                expected_helpers.insert(4, "public_order_epochs.py");
            }
            require(
                helpers.keys().map(String::as_str).eq(expected_helpers)
                    && helpers.values().all(|value| sha(value))
                    && record.gradient_checkpointing.is_some(),
                "invalid adapter training code hashes or checkpoint setting",
            )?;
            require(
                crate::is_decoder_family(&base.model_type),
                "adapters require a pinned Qwen3, Llama, or Gemma4 base",
            )?;
            true
        }
        _ => return Err(error("unsupported training export format")),
    };
    require(
        record.base_revision == base.revision
            && record.base_weights_sha256 == base.weights_sha256()?,
        "training base identity mismatch",
    )?;
    require(
        record.split == Split::Train && !record.calibrated && !record.quality_accepted,
        "only uncalibrated, unaccepted train-only pilot exports are supported",
    )?;
    let training_limit = if adapted { 3500 } else { 2500 };
    require(
        (1..=training_limit).contains(&record.training_cases)
            && (record.training_cases..=training_limit).contains(&record.training_questions)
            && record.training_questions <= record.training_cases * 32
            && (1..=10000).contains(&record.steps)
            && (1..=86400).contains(&record.max_seconds),
        "invalid training counts or limits",
    )?;
    if let Some(schedule) = &record.training_schedule {
        require(
            adapted
                && record.objective == "public-answer-synthetic-candidate-nll-v1"
                && schedule.version == "tack-public-order-two-epoch-v1"
                && schedule.unique_question_count == record.training_questions
                && (1..=record.training_questions).contains(&schedule.public_count)
                && schedule.prepared_view_count
                    == record.training_questions + schedule.public_count
                && schedule.updates == record.steps
                && schedule.updates == 2 * record.training_questions
                && sha(&schedule.prepared_sha256)
                && sha(&schedule.schedule_sha256)
                && record
                    .training_sources
                    .iter()
                    .any(|source| source.kind == tack_core::SourceKind::Public),
            "invalid public order training schedule",
        )?;
    }
    // Each objective is bound to the one prompt layout that its training used.
    let expected_input_format = match record.objective.as_str() {
        MARKER_CHOICE_OBJECTIVE => Some(INPUT_FORMAT_V2),
        "complete-answer-token-nll-sum-v1" | "complete-candidate-distribution-nll-v1" => {
            Some(INPUT_FORMAT)
        }
        "public-answer-synthetic-candidate-nll-v1" if adapted => Some(INPUT_FORMAT),
        _ => None,
    };
    require(
        expected_input_format == Some(record.input_format.as_str())
            && record.record_digest_encoding == "python-json-sort-keys-array-v1"
            && (matches!(record.device.as_str(), "cpu" | "mps")
                || (adapted && record.device == "cuda"))
            && record.precision == "f32",
        "unsupported training format or objective",
    )?;
    require(
        record.learning_rate.is_finite()
            && record.learning_rate > 0.0
            && record.learning_rate <= 0.1
            && record.first_step_nll.is_finite()
            && record.first_step_nll >= 0.0
            && record.last_step_nll.is_finite()
            && record.last_step_nll >= 0.0,
        "invalid training rate or losses",
    )?;
    require(
        record.optimizer.name == "adamw"
            && record.optimizer.betas == [0.9, 0.999]
            && record.optimizer.eps == 1e-8
            && record.optimizer.weight_decay == 0.01
            && record.gradient_norm_limit == 1.0
            && record.torch_threads == 4
            && record.torch_interop_threads == 1
            && record.deterministic_algorithms,
        "unsupported training settings",
    )?;
    let versions: BTreeMap<_, _> = [
        ("torch", "2.14.1"),
        ("transformers", "5.19.0"),
        ("tokenizers", "0.23.2"),
        ("Jinja2", "3.1.6"),
        ("safetensors", "0.8.0"),
        ("numpy", "2.5.4"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value.to_string()))
    .collect();
    require(
        record.runtime_versions == versions,
        "unsupported training library versions",
    )?;
    require(
        [
            &record.data_sha256,
            &record.training_records_sha256,
            &record.training_tool_sha256,
        ]
        .into_iter()
        .all(|value| sha(value)),
        "invalid training digest",
    )?;
    require(
        !record.training_sources.is_empty()
            && record.training_sources.len() <= record.training_cases,
        "invalid training source counts",
    )?;
    for source in &record.training_sources {
        require(
            [
                &source.dataset,
                &source.revision,
                &source.license,
                &source.url,
            ]
            .into_iter()
            .all(|value| !value.trim().is_empty())
                && source
                    .dataset
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
            "invalid training source attribution",
        )?;
    }
    // The seed is typed as u32 to enforce the runner's range.
    let _ = record.seed;
    let mut expected: std::collections::BTreeSet<_> =
        base.files.keys().map(String::as_str).collect();
    if adapted {
        expected.insert(adapter::ADAPTER_FILE);
    }
    require(
        record.files.keys().map(String::as_str).eq(expected),
        "training export filenames differ from pinned base",
    )?;
    for (name, file) in &record.files {
        require(
            sha(&file.sha256) && file.size > 0,
            "invalid export file pin",
        )?;
        if adapted && name == adapter::ADAPTER_FILE {
            require(
                file.size <= adapter::MAX_ADAPTER_BYTES,
                "adapter checkpoint exceeds 128 MB",
            )?;
        } else if !adapted && name == "model.safetensors" {
            // Qwen's full f32 export is larger than its original bfloat16 checkpoint.
            require(
                file.size <= 4_000_000_000,
                "trained checkpoint exceeds 4 GB",
            )?;
        } else {
            require(
                file.size == base.files[name].size && file.sha256 == base.files[name].sha256,
                "training changed pinned base metadata",
            )?;
        }
    }
    Ok(())
}

fn load_export(
    folder: &Path,
    record: TrainingRecord,
    manifest_hash: String,
    mut pin: ModelPin,
) -> Result<LocalTokenizer, ValidationError> {
    validate_record(&record, &pin)?;
    if let Some(config) = &record.adapter {
        let file = &record.files[adapter::ADAPTER_FILE];
        pin.adapter = Some(AdapterPin {
            config: config.clone(),
            file: FilePin {
                size: file.size,
                sha256: file.sha256.clone(),
                role: "adapter".into(),
            },
        });
        // Every base file remains pinned, including all weight shards.
        for (name, file) in &pin.files {
            let _ = checked_file(folder, name, file)?;
        }
        let config_bytes = checked_file(folder, "config.json", &pin.files["config.json"])?;
        let bytes = checked_file(
            folder,
            adapter::ADAPTER_FILE,
            &pin.adapter.as_ref().unwrap().file,
        )?;
        adapter::verify_bytes(&bytes, &config_bytes, config)?;
    } else {
        let weights = &record.files["model.safetensors"];
        pin.files.insert(
            "model.safetensors".into(),
            FilePin {
                size: weights.size,
                sha256: weights.sha256.clone(),
                role: "weights".into(),
            },
        );
        let _ = checked_file(folder, "model.safetensors", &pin.files["model.safetensors"])?;
    }
    let identity = TrainedIdentity {
        base_model: record.base_model.clone(),
        base_revision: record.base_revision,
        base_weights_sha256: record.base_weights_sha256,
        weights_sha256: pin.weights_sha256()?,
        training_manifest_sha256: manifest_hash,
        data_sha256: record.data_sha256,
        training_records_sha256: record.training_records_sha256,
        training_tool_sha256: record.training_tool_sha256,
        quality_accepted: false,
        adapter: record.adapter,
    };
    LocalTokenizer::from_folder(&record.base_model, pin, folder.into(), Some(identity))
}

impl LocalTokenizer {
    pub fn load_trained(folder: &Path) -> Result<Self, ValidationError> {
        let (record, manifest_hash) = read_record(folder)?;
        let manifest: Manifest = tack_core::parse_json(include_str!("../../../tools/models.json"))
            .map_err(|_| error("invalid built-in model manifest"))?;
        require(manifest.version == 1, "unsupported model manifest")?;
        let pin = manifest
            .models
            .get(&record.base_model)
            .ok_or_else(|| error("unknown training base model"))?
            .clone();
        load_export(folder, record, manifest_hash, pin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Fixture {
        folder: std::path::PathBuf,
        pin: ModelPin,
        record: Value,
    }
    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let folder = std::env::temp_dir().join(format!(
                "tack-trained-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&folder).unwrap();
            let tokenizer = tokenizers::Tokenizer::new(
                tokenizers::models::wordlevel::WordLevel::builder()
                    .vocab(
                        std::collections::HashMap::from([("[UNK]".into(), 0)])
                            .into_iter()
                            .collect(),
                    )
                    .unk_token("[UNK]".into())
                    .build()
                    .unwrap(),
            );
            let assets = [
                (
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().into_bytes(),
                ),
                ("tokenizer_config.json", b"{}".to_vec()),
                ("model.safetensors", b"trained bytes".to_vec()),
            ];
            let mut files = BTreeMap::new();
            let mut pins = BTreeMap::new();
            for (name, bytes) in assets {
                std::fs::write(folder.join(name), &bytes).unwrap();
                files.insert(
                    name.to_string(),
                    json!({"size": bytes.len(), "sha256": digest(&bytes)}),
                );
                pins.insert(
                    name.to_string(),
                    FilePin {
                        size: bytes.len() as u64,
                        sha256: digest(&bytes),
                        role: if name == "model.safetensors" {
                            "weights"
                        } else {
                            "metadata"
                        }
                        .into(),
                    },
                );
            }
            pins.get_mut("model.safetensors").unwrap().sha256 = digest(b"base bytes");
            let pin = ModelPin {
                revision: "base-revision".into(),
                model_type: "llama".into(),
                chat_profile: None,
                shard_payload: None,
                adapter: None,
                files: pins,
            };
            let record = json!({
                "format": "tack-training-v1", "base_model": "fixture", "base_revision": pin.revision,
                "base_weights_sha256": pin.files["model.safetensors"].sha256,
                "data_sha256": digest(b"dataset"), "split": "train", "training_cases": 1, "training_questions": 1,
                "training_sources": [{"kind":"synthetic", "dataset":"synthetic", "revision":"revision", "license":"Apache-2.0", "url":"https://example.com"}],
                "training_records_sha256": digest(b"train"), "record_digest_encoding":"python-json-sort-keys-array-v1",
                "objective":"complete-answer-token-nll-sum-v1",
                "runtime_versions": {"torch":"2.14.1", "transformers":"5.19.0", "tokenizers":"0.23.2", "Jinja2":"3.1.6", "safetensors":"0.8.0", "numpy":"2.5.4"},
                "device":"cpu", "precision":"f32", "input_format": INPUT_FORMAT,
                "optimizer":{"name":"adamw", "betas":[0.9,0.999], "eps":1e-8, "weight_decay":0.01},
                "gradient_norm_limit":1.0, "torch_threads":4, "torch_interop_threads":1, "deterministic_algorithms":true,
                "training_tool_sha256":digest(b"tool"), "learning_rate":1e-5, "seed":17, "max_seconds":60,
                "calibrated":false, "quality_accepted":false, "steps":1, "first_step_nll":2.0, "last_step_nll":1.0, "files":files
            });
            Self {
                folder,
                pin,
                record,
            }
        }
        fn write(&self) {
            std::fs::write(
                self.folder.join("training.json"),
                serde_json::to_vec(&self.record).unwrap(),
            )
            .unwrap();
        }
        fn load(&self) -> Result<LocalTokenizer, ValidationError> {
            let (record, hash) = read_record(&self.folder)?;
            load_export(&self.folder, record, hash, self.pin.clone())
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.folder).unwrap();
        }
    }

    #[test]
    fn public_order_schedule_metadata_is_strict_and_count_bound() {
        let mut f = Fixture::new();
        f.pin.model_type = "qwen3".into();
        f.record["format"] = json!("tack-lora-training-v1");
        f.record["adapter"] = json!({"format":"tack-qwen3-lora-v1","rank":1,"alpha":2.0,"targets":["q_proj","v_proj"]});
        f.record["gradient_checkpointing"] = json!(true);
        f.record["training_code_sha256"] = json!({"check_development_admission.py":"a".repeat(64),"check_forward_parity.py":"b".repeat(64),"lora.py":"c".repeat(64),"model_assets.py":"d".repeat(64),"public_order_epochs.py":"e".repeat(64),"train_local.py":"f".repeat(64)});
        f.record["training_sources"][0]["kind"] = json!("public");
        f.record["objective"] = json!("public-answer-synthetic-candidate-nll-v1");
        f.record["steps"] = json!(2);
        f.record["files"]["adapter.safetensors"] = json!({"size":1,"sha256":"c".repeat(64)});
        f.record["files"]["model.safetensors"]["sha256"] =
            json!(f.pin.files["model.safetensors"].sha256);
        f.record["training_schedule"] = json!({"version":"tack-public-order-two-epoch-v1","unique_question_count":1,"public_count":1,"prepared_view_count":2,"updates":2,"prepared_sha256":"a".repeat(64),"schedule_sha256":"b".repeat(64)});
        f.write();
        let (record, _) = read_record(&f.folder).unwrap();
        validate_record(&record, &f.pin).unwrap();
        let original = f.record.clone();
        for (key, value) in [
            ("unique_question_count", json!(2)),
            ("public_count", json!(0)),
            ("prepared_view_count", json!(3)),
            ("updates", json!(3)),
            ("prepared_sha256", json!("invalid")),
            ("version", json!("unknown")),
        ] {
            f.record = original.clone();
            f.record["training_schedule"][key] = value;
            f.write();
            let (record, _) = read_record(&f.folder).unwrap();
            assert!(validate_record(&record, &f.pin).is_err(), "accepted {key}");
        }
        f.record = original;
        f.record["training_schedule"]["unknown"] = json!(true);
        f.write();
        assert!(read_record(&f.folder).is_err());
    }

    #[test]
    fn adapter_export_keeps_pinned_base_identity_after_relocation() {
        let mut f = Fixture::new();
        f.pin.model_type = "qwen3".into();
        let config = br#"{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2}"#;
        std::fs::write(f.folder.join("config.json"), config).unwrap();
        f.pin.files.insert(
            "config.json".into(),
            FilePin {
                size: config.len() as u64,
                sha256: digest(config),
                role: "metadata".into(),
            },
        );
        let base = b"base bytes";
        std::fs::write(f.folder.join("model.safetensors"), base).unwrap();
        f.pin.files.get_mut("model.safetensors").unwrap().size = base.len() as u64;
        let mut header = BTreeMap::new();
        for (index, name) in [
            "q_proj.lora_A",
            "q_proj.lora_B",
            "v_proj.lora_A",
            "v_proj.lora_B",
        ]
        .iter()
        .enumerate()
        {
            header.insert(
                format!("model.layers.0.self_attn.{name}"),
                json!({
                    "dtype":"F32", "shape":if name.ends_with('A') {vec![1,2]} else {vec![2,1]},
                    "data_offsets":[index*8,index*8+8],
                }),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        for _ in 0..8 {
            bytes.extend(0.25f32.to_le_bytes());
        }
        std::fs::write(f.folder.join("adapter.safetensors"), &bytes).unwrap();
        let mut files = serde_json::Map::new();
        for (name, pin) in &f.pin.files {
            files.insert(name.clone(), json!({"size":pin.size,"sha256":pin.sha256}));
        }
        files.insert(
            "adapter.safetensors".into(),
            json!({"size":bytes.len(),"sha256":digest(&bytes)}),
        );
        f.record["format"] = json!("tack-lora-training-v1");
        f.record["gradient_checkpointing"] = json!(true);
        f.record["training_code_sha256"] = json!({"check_development_admission.py":"a".repeat(64),"check_forward_parity.py":"b".repeat(64),"lora.py":"c".repeat(64),"model_assets.py":"d".repeat(64),"train_local.py":"e".repeat(64)});
        f.record["adapter"] = json!({"format":"tack-qwen3-lora-v1","rank":1,"alpha":2.0,"targets":["q_proj","v_proj"]});
        f.record["files"] = json!(files);
        f.write();
        let local = f.load().unwrap();
        let identity = serde_json::to_value(local.trained_identity().unwrap()).unwrap();
        assert_eq!(identity["adapter"], f.record["adapter"]);
        assert_eq!(identity["base_weights_sha256"], digest(base));
        assert_ne!(identity["weights_sha256"], digest(&bytes));
        assert_ne!(identity["weights_sha256"], digest(base));
        assert_eq!(identity["quality_accepted"], false);
        let original_path = f.folder.clone();
        let relocated_path = original_path.with_extension("relocated");
        std::fs::rename(&original_path, &relocated_path).unwrap();
        assert!(!original_path.exists());
        f.folder = relocated_path;
        let relocated = f.load().unwrap();
        assert_eq!(
            serde_json::to_value(relocated.trained_identity().unwrap()).unwrap(),
            identity
        );
        assert_eq!(
            relocated.pin.files["model.safetensors"].sha256,
            digest(base)
        );
        assert_eq!(
            relocated.pin.adapter.as_ref().unwrap().file.sha256,
            digest(&bytes)
        );
        let original = f.record.clone();
        for count in [2500, 3500] {
            f.record["training_cases"] = json!(count);
            f.record["training_questions"] = json!(count);
            f.write();
            assert!(f.load().is_ok(), "rejected adapter training count {count}");
        }
        for (cases, questions) in [(3501, 3501), (3500, 3501), (3501, 3500)] {
            f.record["training_cases"] = json!(cases);
            f.record["training_questions"] = json!(questions);
            f.write();
            assert!(
                f.load().is_err(),
                "accepted adapter counts {cases}/{questions}"
            );
        }
        f.record = original.clone();
        for device in ["cpu", "mps", "cuda"] {
            f.record["device"] = json!(device);
            f.write();
            let loaded = f.load().unwrap_or_else(|error| {
                panic!("adapter training device {device} rejected: {}", error.0)
            });
            let trained = loaded.trained_identity().unwrap();
            assert_eq!(
                trained.weights_sha256,
                local.trained_identity().unwrap().weights_sha256
            );
        }
        for (device, precision) in [("unknown", "f32"), ("cuda", "f16"), ("cuda:0", "f32")] {
            f.record["device"] = json!(device);
            f.record["precision"] = json!(precision);
            f.write();
            assert!(f.load().is_err(), "accepted adapter {device}/{precision}");
        }
        f.record = original.clone();
        for objective in [
            "complete-answer-token-nll-sum-v1",
            "complete-candidate-distribution-nll-v1",
            "public-answer-synthetic-candidate-nll-v1",
        ] {
            f.record["objective"] = json!(objective);
            f.write();
            let loaded = f.load().unwrap_or_else(|error| {
                panic!("adapter objective {objective} rejected: {}", error.0)
            });
            let changed = serde_json::to_value(loaded.trained_identity().unwrap()).unwrap();
            assert_eq!(changed["weights_sha256"], identity["weights_sha256"]);
            if objective != "complete-answer-token-nll-sum-v1" {
                assert_ne!(
                    changed["training_manifest_sha256"],
                    identity["training_manifest_sha256"]
                );
            }
        }
        f.record["objective"] = json!("unknown-objective");
        f.write();
        assert!(f.load().is_err());
        for (field, value) in [
            ("format", json!("tack-training-v1")),
            ("adapter", serde_json::Value::Null),
        ] {
            f.record = original.clone();
            f.record[field] = value;
            f.write();
            assert!(f.load().is_err());
        }
        f.record = original.clone();
        f.record["files"]["model.safetensors"]["sha256"] = json!("0".repeat(64));
        f.write();
        assert!(f.load().is_err());
        f.record = original.clone();
        f.record["files"]["adapter.safetensors"]["size"] = json!(128_000_001);
        f.write();
        assert!(f.load().is_err());
        f.record = original;
        f.write();
        std::fs::write(f.folder.join("adapter.safetensors"), b"changed").unwrap();
        assert!(f.load().is_err());
    }

    #[test]
    #[cfg(unix)]
    fn completion_marker_replacement_cannot_follow_symlink() {
        let f = Fixture::new();
        f.write();
        let marker = f.folder.join("training.json");
        let replacement = f.folder.join("other-marker.json");
        std::fs::write(&replacement, serde_json::to_vec(&f.record).unwrap()).unwrap();
        super::super::BEFORE_OPEN.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                std::fs::remove_file(&marker).unwrap();
                std::os::unix::fs::symlink(replacement, marker).unwrap();
            }))
        });
        assert!(
            f.load().is_err(),
            "completion reader followed a symlink inserted after its path check"
        );
    }

    #[test]
    fn full_weight_training_device_admits_cpu_and_mps_f32_only() {
        let f = Fixture::new();
        let mut record: TrainingRecord = serde_json::from_value(f.record.clone()).unwrap();
        assert!(validate_record(&record, &f.pin).is_ok());

        record.device = "mps".into();
        assert!(validate_record(&record, &f.pin).is_ok());

        for device in ["cuda", "unknown"] {
            record.device = device.into();
            assert!(
                validate_record(&record, &f.pin).is_err(),
                "accepted device {device}"
            );
        }
        record.device = "mps".into();
        record.precision = "f16".into();
        assert!(
            validate_record(&record, &f.pin).is_err(),
            "accepted MPS/f16 training"
        );
    }

    #[test]
    fn training_objective_accepts_known_versions_and_rejects_unknown() {
        let f = Fixture::new();
        let mut record: TrainingRecord = serde_json::from_value(f.record.clone()).unwrap();
        for objective in [
            "complete-answer-token-nll-sum-v1",
            "complete-candidate-distribution-nll-v1",
        ] {
            record.objective = objective.into();
            assert!(
                validate_record(&record, &f.pin).is_ok(),
                "rejected {objective}"
            );
        }
        record.objective = "public-answer-synthetic-candidate-nll-v1".into();
        assert!(
            validate_record(&record, &f.pin).is_err(),
            "mixed source objective must remain adapter-only"
        );
        record.objective = "unknown-objective".into();
        assert!(validate_record(&record, &f.pin).is_err());
    }

    #[test]
    fn marker_choice_objective_requires_v2_and_legacy_objectives_require_v1() {
        let f = Fixture::new();
        let mut record: TrainingRecord = serde_json::from_value(f.record.clone()).unwrap();
        record.objective = MARKER_CHOICE_OBJECTIVE.into();
        record.input_format = INPUT_FORMAT_V2.into();
        assert!(
            validate_record(&record, &f.pin).is_ok(),
            "rejected marker-choice with v2"
        );
        record.input_format = INPUT_FORMAT.into();
        assert!(
            validate_record(&record, &f.pin)
                .unwrap_err()
                .0
                .contains("unsupported training format or objective"),
            "accepted marker-choice with v1"
        );
        for objective in [
            "complete-answer-token-nll-sum-v1",
            "complete-candidate-distribution-nll-v1",
        ] {
            record.objective = objective.into();
            record.input_format = INPUT_FORMAT_V2.into();
            assert!(
                validate_record(&record, &f.pin).is_err(),
                "accepted {objective} with v2"
            );
            record.input_format = INPUT_FORMAT.into();
            assert!(
                validate_record(&record, &f.pin).is_ok(),
                "rejected {objective} with v1"
            );
        }
        record.objective = MARKER_CHOICE_OBJECTIVE.into();
        record.input_format = "tack-single-question-json-label-v3".into();
        assert!(validate_record(&record, &f.pin).is_err());
    }

    #[test]
    fn marker_choice_adapter_record_requires_v2_and_rejects_a_schedule() {
        let mut f = Fixture::new();
        f.pin.model_type = "qwen3".into();
        f.record["format"] = json!("tack-lora-training-v1");
        f.record["adapter"] = json!({"format":"tack-qwen3-lora-v1","rank":1,"alpha":2.0,"targets":["q_proj","v_proj"]});
        f.record["gradient_checkpointing"] = json!(true);
        f.record["training_code_sha256"] = json!({"check_development_admission.py":"a".repeat(64),"check_forward_parity.py":"b".repeat(64),"lora.py":"c".repeat(64),"model_assets.py":"d".repeat(64),"train_local.py":"e".repeat(64)});
        f.record["files"]["adapter.safetensors"] = json!({"size":1,"sha256":"c".repeat(64)});
        f.record["files"]["model.safetensors"]["sha256"] =
            json!(f.pin.files["model.safetensors"].sha256);
        let mut check = |objective: &str, input_format: &str, accepted: bool| {
            f.record["objective"] = json!(objective);
            f.record["input_format"] = json!(input_format);
            f.write();
            let (record, _) = read_record(&f.folder).unwrap();
            assert_eq!(
                validate_record(&record, &f.pin).is_ok(),
                accepted,
                "{objective} with {input_format}"
            );
        };
        check(MARKER_CHOICE_OBJECTIVE, INPUT_FORMAT_V2, true);
        check(MARKER_CHOICE_OBJECTIVE, INPUT_FORMAT, false);
        check(
            "public-answer-synthetic-candidate-nll-v1",
            INPUT_FORMAT,
            true,
        );
        check(
            "public-answer-synthetic-candidate-nll-v1",
            INPUT_FORMAT_V2,
            false,
        );
        check("complete-candidate-distribution-nll-v1", INPUT_FORMAT, true);
        check(
            "complete-candidate-distribution-nll-v1",
            INPUT_FORMAT_V2,
            false,
        );

        f.record["objective"] = json!(MARKER_CHOICE_OBJECTIVE);
        f.record["input_format"] = json!(INPUT_FORMAT_V2);
        f.record["training_sources"][0]["kind"] = json!("public");
        f.record["steps"] = json!(2);
        f.record["training_code_sha256"] = json!({"check_development_admission.py":"a".repeat(64),"check_forward_parity.py":"b".repeat(64),"lora.py":"c".repeat(64),"model_assets.py":"d".repeat(64),"public_order_epochs.py":"e".repeat(64),"train_local.py":"f".repeat(64)});
        f.record["training_schedule"] = json!({"version":"tack-public-order-two-epoch-v1","unique_question_count":1,"public_count":1,"prepared_view_count":2,"updates":2,"prepared_sha256":"a".repeat(64),"schedule_sha256":"b".repeat(64)});
        f.write();
        let (record, _) = read_record(&f.folder).unwrap();
        assert!(validate_record(&record, &f.pin)
            .unwrap_err()
            .0
            .contains("public order training schedule"));
    }

    #[test]
    fn export_requires_completion_and_binds_trained_identity() {
        let f = Fixture::new();
        assert!(f.load().err().unwrap().0.contains("completion marker"));
        f.write();
        let local = f.load().unwrap();
        let request = tack_core::parse_json(r#"{"version":1,"state":"ready","questions":{"one":{"type":"yes_no","instructions":"Ready?"}}}"#).unwrap();
        let output = serde_json::to_value(local.prepare(&request).unwrap()).unwrap();
        assert_eq!(
            output["trained"]["weights_sha256"],
            digest(b"trained bytes")
        );
        assert_eq!(
            output["trained"]["base_weights_sha256"],
            digest(b"base bytes")
        );
        assert_eq!(output["model"], "fixture");
        assert_eq!(output["revision"], "base-revision");
        let base =
            LocalTokenizer::from_folder("fixture", f.pin.clone(), f.folder.clone(), None).unwrap();
        let base_output = serde_json::to_value(base.prepare(&request).unwrap()).unwrap();
        assert!(base_output.get("trained").is_none());
        #[cfg(feature = "checkpoint")]
        {
            let configured = local.calibration_model().unwrap();
            assert_eq!(configured.weights_sha256, digest(b"trained bytes"));
            assert_eq!(
                configured.system_sha256,
                digest(super::super::SYSTEM.as_bytes())
            );
            assert_eq!(
                configured.training_manifest_sha256,
                Some(
                    local
                        .trained
                        .as_ref()
                        .unwrap()
                        .training_manifest_sha256
                        .clone()
                )
            );
            assert_eq!(
                base.calibration_model().unwrap().training_manifest_sha256,
                None
            );
        }
        let identity = local.trained.unwrap();
        assert_eq!(identity.weights_sha256, digest(b"trained bytes"));
        assert_eq!(identity.base_weights_sha256, digest(b"base bytes"));
        assert_eq!(
            identity.training_manifest_sha256,
            digest(&std::fs::read(f.folder.join("training.json")).unwrap())
        );
        assert!(!identity.quality_accepted);
        assert!(LocalTokenizer::load_trained(&f.folder)
            .err()
            .unwrap()
            .0
            .contains("unknown training base"));
    }

    #[test]
    fn trained_exports_reject_sharded_base_before_single_weight_lookup() {
        let mut fixture = Fixture::new();
        let record: TrainingRecord = serde_json::from_value(fixture.record.clone()).unwrap();
        fixture.pin.files.remove("model.safetensors");
        fixture.pin.files.insert(
            "model-00001-of-00002.safetensors".into(),
            FilePin {
                size: 1,
                sha256: "a".repeat(64),
                role: "weights".into(),
            },
        );
        fixture.pin.files.insert(
            "model-00002-of-00002.safetensors".into(),
            FilePin {
                size: 1,
                sha256: "b".repeat(64),
                role: "weights".into(),
            },
        );
        fixture.pin.files.insert(
            "model.safetensors.index.json".into(),
            FilePin {
                size: 1,
                sha256: "c".repeat(64),
                role: "metadata".into(),
            },
        );
        assert!(validate_record(&record, &fixture.pin)
            .unwrap_err()
            .0
            .contains("sharded base models are not supported"));
    }

    #[test]
    fn export_rejects_changed_weights_metadata_and_symlinks() {
        let f = Fixture::new();
        f.write();
        std::fs::write(f.folder.join("model.safetensors"), b"changed bytes").unwrap();
        assert!(f.load().err().unwrap().0.contains("checksum"));
        std::fs::write(f.folder.join("model.safetensors"), b"trained bytes").unwrap();
        std::fs::write(f.folder.join("tokenizer_config.json"), b"[]").unwrap();
        assert!(f.load().err().unwrap().0.contains("checksum"));
        std::fs::write(f.folder.join("tokenizer_config.json"), b"{}").unwrap();
        #[cfg(unix)]
        {
            std::fs::remove_file(f.folder.join("model.safetensors")).unwrap();
            std::os::unix::fs::symlink(
                f.folder.join("tokenizer.json"),
                f.folder.join("model.safetensors"),
            )
            .unwrap();
            assert!(f.load().err().unwrap().0.contains("symlink"));
        }
    }

    #[test]
    fn export_rejects_untrusted_metadata_and_invalid_limits() {
        let mut f = Fixture::new();
        let original = f.record.clone();
        for (field, value) in [
            ("split", json!("test")),
            ("quality_accepted", json!(true)),
            ("calibrated", json!(true)),
            ("base_revision", json!("other")),
            ("training_questions", json!(0)),
            ("training_cases", json!(2001)),
            ("steps", json!(0)),
            ("max_seconds", json!(86401)),
            ("learning_rate", json!(0.0)),
            ("training_tool_sha256", json!("invalid")),
            ("runtime_versions", json!({})),
            ("unexpected", json!(true)),
        ] {
            f.record = original.clone();
            f.record[field] = value;
            f.write();
            assert!(f.load().is_err(), "accepted invalid field {field}");
        }
        f.record = original.clone();
        f.record["files"]["model.safetensors"]["size"] = json!(4_000_000_001u64);
        f.write();
        assert!(f.load().err().unwrap().0.contains("4 GB"));
        f.record = original;
        f.record["files"]["../escape"] = json!({"size":1, "sha256":digest(b"x")});
        f.write();
        assert!(f.load().err().unwrap().0.contains("filenames"));
        std::fs::write(
            f.folder.join("training.json"),
            "{\"format\":\"x\",\"format\":\"y\"}",
        )
        .unwrap();
        assert!(read_record(&f.folder).unwrap_err().0.contains("JSON"));
        std::fs::write(f.folder.join("training.json"), vec![b' '; 1_048_577]).unwrap();
        assert!(read_record(&f.folder).unwrap_err().0.contains("1 MiB"));
    }

    #[test]
    fn export_accepts_2500_training_questions_and_rejects_2501() {
        let mut f = Fixture::new();
        f.record["training_cases"] = json!(2500);
        f.record["training_questions"] = json!(2500);
        f.write();
        assert!(f.load().is_ok(), "rejected 2500 training questions");

        f.record["training_cases"] = json!(2501);
        f.record["training_questions"] = json!(2501);
        f.write();
        assert!(f.load().is_err(), "accepted 2501 training questions");
    }
}

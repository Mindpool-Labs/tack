//! Static-prefix cache parity on tiny deterministic F32 and Q8_0 Qwen3 models, and
//! quantized release identity binding. No model download is needed.
use super::*;
use crate::test_support::{self, CONFIG};
use crate::{
    digest, InputFormat, ModelPin, ReleaseAdapter, ReleaseFile, ReleaseManifestV1,
    DEFAULT_MAX_PREFIX_BYTES, RELEASE_FORMAT, RELEASE_MANIFEST_FILE,
};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use std::collections::HashMap;

const LAYERS: usize = 2;
const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 16;
const INTERMEDIATE: usize = 64;
const VOCAB: usize = 64;

/// Deterministic weights as (safetensors name, GGUF name, shape, values).
fn weights() -> Vec<(String, String, Vec<usize>, Vec<f32>)> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut values = |count: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    };
    let ones = |count: usize| vec![1.0f32; count];
    let mut out = Vec::new();
    let mut push = |hf: String, gguf: String, shape: Vec<usize>, data: Vec<f32>| {
        out.push((hf, gguf, shape, data));
    };
    push(
        "model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        vec![VOCAB, HIDDEN],
        values(VOCAB * HIDDEN, 2.0),
    );
    for layer in 0..LAYERS {
        let hf = format!("model.layers.{layer}");
        let gg = format!("blk.{layer}");
        for (name, gguf, rows, cols) in [
            ("self_attn.q_proj", "attn_q", HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.k_proj", "attn_k", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.v_proj", "attn_v", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.o_proj", "attn_output", HIDDEN, HEADS * HEAD_DIM),
            ("mlp.gate_proj", "ffn_gate", INTERMEDIATE, HIDDEN),
            ("mlp.up_proj", "ffn_up", INTERMEDIATE, HIDDEN),
            ("mlp.down_proj", "ffn_down", HIDDEN, INTERMEDIATE),
        ] {
            push(
                format!("{hf}.{name}.weight"),
                format!("{gg}.{gguf}.weight"),
                vec![rows, cols],
                values(rows * cols, 2.0 / (cols as f32).sqrt()),
            );
        }
        for (name, gguf, size) in [
            ("self_attn.q_norm", "attn_q_norm", HEAD_DIM),
            ("self_attn.k_norm", "attn_k_norm", HEAD_DIM),
            ("input_layernorm", "attn_norm", HIDDEN),
            ("post_attention_layernorm", "ffn_norm", HIDDEN),
        ] {
            push(
                format!("{hf}.{name}.weight"),
                format!("{gg}.{gguf}.weight"),
                vec![size],
                ones(size),
            );
        }
    }
    push(
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        vec![HIDDEN],
        ones(HIDDEN),
    );
    push(
        "lm_head.weight".into(),
        "output.weight".into(),
        vec![VOCAB, HIDDEN],
        values(VOCAB * HIDDEN, 4.0 / (HIDDEN as f32).sqrt()),
    );
    out
}

pub(super) fn f32_model() -> Model {
    let cfg: qwen3::Config = serde_json::from_str(CONFIG).unwrap();
    let tensors: HashMap<_, _> = weights()
        .into_iter()
        .map(|(name, _, shape, data)| (name, Tensor::from_vec(data, shape, &Device::Cpu).unwrap()))
        .collect();
    let builder = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    Model::Qwen(
        Box::new(qwen3::ModelForCausalLM::new(&cfg, builder).unwrap()),
        Device::Cpu,
        KvLayout::f32_concat(LAYERS, KV_HEADS, HEAD_DIM),
    )
}

fn gguf_metadata(file_type: u32) -> Vec<(&'static str, gguf_file::Value)> {
    use gguf_file::Value;
    vec![
        ("general.architecture", Value::String("qwen3".into())),
        ("general.file_type", Value::U32(file_type)),
        ("general.dtype", Value::U32(0)),
        ("qwen3.block_count", Value::U32(LAYERS as u32)),
        ("qwen3.embedding_length", Value::U32(HIDDEN as u32)),
        ("qwen3.feed_forward_length", Value::U32(INTERMEDIATE as u32)),
        ("qwen3.attention.head_count", Value::U32(HEADS as u32)),
        ("qwen3.attention.head_count_kv", Value::U32(KV_HEADS as u32)),
        ("qwen3.attention.key_length", Value::U32(HEAD_DIM as u32)),
        ("qwen3.context_length", Value::U32(4096)),
        ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        ("qwen3.rope.freq_base", Value::F32(10000.0)),
    ]
}

fn q8_gguf() -> Vec<u8> {
    let tensors: Vec<(String, QTensor)> = weights()
        .into_iter()
        .map(|(_, name, shape, data)| {
            let dtype = if shape.len() == 1 {
                GgmlDType::F32
            } else {
                GgmlDType::Q8_0
            };
            let tensor = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
            (name, QTensor::quantize(&tensor, dtype).unwrap())
        })
        .collect();
    let metadata = gguf_metadata(7);
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut cursor = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut cursor, &metadata, &tensors).unwrap();
    cursor.into_inner()
}

pub(super) fn q8_model() -> Model {
    let (model, layout) = crate::quantized::backend::load_bytes(
        q8_gguf(),
        CONFIG.as_bytes(),
        "gguf-q8_0-v1",
        &Device::Cpu,
    )
    .unwrap();
    Model::from_quantized(model, Device::Cpu, layout)
}

pub(super) fn requests() -> Vec<Request> {
    vec![
        test_support::request("temperature is 12", test_support::yes_no()),
        test_support::request("temperature is 2", test_support::yes_no()),
        test_support::request("temperature is 12 warm", test_support::with_choice()),
    ]
}

pub(super) fn score(
    local: &LocalTokenizer,
    model: &mut Model,
    request: &Request,
    reuse: bool,
    cache: Option<&mut PrefixCache<Model>>,
) -> Vec<ScoredQuestion> {
    let admitted = local
        .admit_scoring_inputs(std::slice::from_ref(request), 1, 64)
        .unwrap();
    let mut batch = local
        .score_inputs_with_model(model, admitted, reuse, None, cache)
        .unwrap();
    batch.inputs.remove(0).questions
}

pub(super) fn bits(questions: &[ScoredQuestion]) -> Vec<(String, Vec<u64>, Vec<u64>)> {
    questions
        .iter()
        .map(|question| {
            (
                question.top_label.clone(),
                question
                    .labels
                    .iter()
                    .map(|label| label.log_score.to_bits())
                    .collect(),
                question
                    .labels
                    .iter()
                    .map(|label| label.probability.to_bits())
                    .collect(),
            )
        })
        .collect()
}

pub(super) fn max_probability_delta(a: &[ScoredQuestion], b: &[ScoredQuestion]) -> f64 {
    let mut worst = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.question_id, y.question_id);
        assert_eq!(x.top_label, y.top_label);
        for (p, q) in x.labels.iter().zip(&y.labels) {
            assert_eq!(p.label_id, q.label_id);
            worst = worst.max((p.probability - q.probability).abs());
        }
    }
    worst
}

/// Reference: one-shot prefill of the full prompt for every label. Cached: segmented
/// prefill with snapshot reuse, in an interleaved order that revisits each prefix.
pub(super) fn assert_prefix_parity(mut model: Model, model_type: &str, tolerance: f64) {
    let (local, _guard) = test_support::local(model_type);
    let local = local.with_input_format(InputFormat::V2).unwrap();
    let requests = requests();
    let reference: Vec<_> = requests
        .iter()
        .map(|request| score(&local, &mut model, request, false, None))
        .collect();
    let uncached: Vec<_> = requests
        .iter()
        .map(|request| bits(&score(&local, &mut model, request, true, None)))
        .collect();
    let mut cache = PrefixCache::new(PrefixCacheLimits::default()).unwrap();
    for &index in &[0, 1, 0, 2, 1, 2, 0] {
        let cached = score(&local, &mut model, &requests[index], true, Some(&mut cache));
        assert_eq!(
            bits(&cached),
            uncached[index],
            "cache hit must replay a miss exactly"
        );
        let delta = max_probability_delta(&cached, &reference[index]);
        assert!(delta <= tolerance, "segmented prefill delta {delta}");
    }
    // Two distinct prefixes ("c" and "q") across nine prefix lookups.
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.insertions, stats.entries),
        (2, 7, 2, 2)
    );
    let layout = model.kv_layout().unwrap();
    assert!(stats.bytes > 2 * layout.fixed_bytes);

    // One retained entry forces eviction on every prefix change; results stay exact.
    let mut small = PrefixCache::new(PrefixCacheLimits {
        max_entries: 1,
        max_bytes: DEFAULT_MAX_PREFIX_BYTES,
    })
    .unwrap();
    for &index in &[2, 0, 2, 0] {
        let cached = score(&local, &mut model, &requests[index], true, Some(&mut small));
        assert_eq!(bits(&cached), uncached[index]);
    }
    assert_eq!(small.stats().entries, 1);
    assert!(small.stats().evictions >= 3);

    // A byte cap below one snapshot retains nothing and changes nothing.
    let mut tiny = PrefixCache::new(PrefixCacheLimits {
        max_entries: 8,
        max_bytes: layout.snapshot_bytes(1),
    })
    .unwrap();
    for request in [&requests[0], &requests[0]] {
        let cached = score(&local, &mut model, request, true, Some(&mut tiny));
        assert_eq!(bits(&cached), uncached[0]);
    }
    let stats = tiny.stats();
    assert_eq!(
        (stats.entries, stats.bytes, stats.hits, stats.rejected),
        (0, 0, 0, 2)
    );
}

#[test]
fn f32_prefix_cache_is_exact_bounded_and_deterministic() {
    assert_prefix_parity(f32_model(), "qwen3", 1e-5);
}

#[test]
fn q8_prefix_cache_is_exact_bounded_and_deterministic() {
    assert_prefix_parity(q8_model(), "qwen3", 1e-4);
}

#[test]
fn v1_scoring_never_touches_the_prefix_cache() {
    let (local, _guard) = test_support::local("qwen3");
    let mut model = f32_model();
    let mut cache = PrefixCache::new(PrefixCacheLimits::default()).unwrap();
    let request = &requests()[0];
    let reference = bits(&score(&local, &mut model, request, false, None));
    let cached = bits(&score(&local, &mut model, request, true, Some(&mut cache)));
    assert_eq!(cached, reference);
    assert_eq!(cache.stats(), PrefixCacheStats::default());
}

fn validate_gguf(
    content: &gguf_file::Content,
    file_len: usize,
    config: &str,
    format: &str,
) -> Result<KvLayout, ValidationError> {
    crate::quantized::backend::validate_content(
        content,
        file_len as u64,
        config.as_bytes(),
        format,
        &Device::Cpu,
    )
}

fn config_with(changes: serde_json::Value) -> String {
    let mut config: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    for (key, value) in changes.as_object().unwrap() {
        config[key] = value.clone();
    }
    config.to_string()
}

#[test]
fn gguf_validation_binds_layout_and_quantization_format() {
    let bytes = q8_gguf();
    let read = || gguf_file::Content::read(&mut std::io::Cursor::new(bytes.clone())).unwrap();
    let validate = |content: &gguf_file::Content, format: &str| {
        validate_gguf(content, bytes.len(), CONFIG, format)
    };
    let layout = validate(&read(), "gguf-q8_0-v1").unwrap();
    assert_eq!(
        layout.bytes_per_token,
        (LAYERS * KV_HEADS * 2 * HEAD_DIM * 4) as u64
    );
    assert_eq!(layout.fixed_bytes, layout.bytes_per_token * 4096);
    let failure =
        |content: gguf_file::Content, format: &str| validate(&content, format).unwrap_err().0;
    assert!(failure(read(), "gguf-q4_k_m-v1").contains("file type"));
    let mut content = read();
    content
        .metadata
        .insert("general.file_type".into(), gguf_file::Value::U32(15));
    assert!(failure(content, "gguf-q4_k_m-v1").contains("dtype differs"));
    let mut content = read();
    content.metadata.insert(
        "general.architecture".into(),
        gguf_file::Value::String("llama".into()),
    );
    assert!(failure(content, "gguf-q8_0-v1").contains("architecture"));
    let mut content = read();
    content.metadata.remove("general.dtype");
    assert!(failure(content, "gguf-q8_0-v1").contains("F32 compute"));
    let mut content = read();
    content
        .metadata
        .insert("qwen3.block_count".into(), gguf_file::Value::U32(3));
    assert!(failure(content, "gguf-q8_0-v1").contains("block_count"));
    let mut content = read();
    content.tensor_infos.insert(
        "blk.9.attn_q.weight".into(),
        gguf_file::TensorInfo {
            ggml_dtype: GgmlDType::Q8_0,
            shape: (HIDDEN, HIDDEN).into(),
            offset: 0,
        },
    );
    assert!(failure(content, "gguf-q8_0-v1").contains("tensor names"));
    let mut content = read();
    content.tensor_infos.remove("blk.1.ffn_down.weight");
    assert!(failure(content, "gguf-q8_0-v1").contains("tensor names"));
    let mut content = read();
    content
        .tensor_infos
        .get_mut("output_norm.weight")
        .unwrap()
        .ggml_dtype = GgmlDType::F16;
    assert!(failure(content, "gguf-q8_0-v1").contains("dtype differs"));
    let mut content = read();
    content
        .tensor_infos
        .get_mut("blk.0.attn_q.weight")
        .unwrap()
        .ggml_dtype = GgmlDType::F32;
    assert!(failure(content, "gguf-q8_0-v1").contains("dtype differs"));
    let mut content = read();
    for info in content.tensor_infos.values_mut() {
        if info.ggml_dtype == GgmlDType::Q8_0 {
            info.ggml_dtype = GgmlDType::Q6K;
        }
    }
    content
        .metadata
        .insert("general.file_type".into(), gguf_file::Value::U32(15));
    assert!(failure(content, "gguf-q4_k_m-v1").contains("primary"));
    assert!(crate::quantized::backend::load_bytes(
        bytes[..bytes.len() / 2].to_vec(),
        CONFIG.as_bytes(),
        "gguf-q8_0-v1",
        &Device::Cpu
    )
    .is_err());
}

#[test]
fn gguf_tensor_shapes_and_hyperparameters_match_config_exactly() {
    let bytes = q8_gguf();
    let read = || gguf_file::Content::read(&mut std::io::Cursor::new(bytes.clone())).unwrap();
    let failure = |content: &gguf_file::Content, config: &str| {
        validate_gguf(content, bytes.len(), config, "gguf-q8_0-v1")
            .unwrap_err()
            .0
    };
    // config.json values that the GGUF header contradicts.
    for (changes, message) in [
        (
            serde_json::json!({"intermediate_size": 128}),
            "feed_forward_length",
        ),
        (
            serde_json::json!({"rope_theta": 1_000_000.0}),
            "rope.freq_base",
        ),
        (
            serde_json::json!({"rms_norm_eps": 1e-5}),
            "layer_norm_rms_epsilon",
        ),
        (
            serde_json::json!({"vocab_size": 128}),
            "shape differs from config.json",
        ),
        (
            serde_json::json!({"tie_word_embeddings": true}),
            "tensor names",
        ),
        (
            serde_json::json!({"tie_word_embeddings": null}),
            "tie_word_embeddings",
        ),
        (serde_json::json!({"rope_theta": -1.0}), "rope_theta"),
    ] {
        let config = config_with(changes.clone());
        let message_found = failure(&read(), &config);
        assert!(
            message_found.contains(message),
            "{changes}: {message_found}"
        );
    }
    // GGUF hyperparameters that contradict config.json.
    for (key, value, message) in [
        (
            "qwen3.rope.freq_base",
            gguf_file::Value::F32(10001.0),
            "rope.freq_base",
        ),
        (
            "qwen3.attention.layer_norm_rms_epsilon",
            gguf_file::Value::F32(1e-5),
            "layer_norm_rms_epsilon",
        ),
        (
            "qwen3.rope.freq_base",
            gguf_file::Value::F64(10000.0),
            "rope.freq_base",
        ),
        (
            "qwen3.feed_forward_length",
            gguf_file::Value::U32(128),
            "feed_forward_length",
        ),
    ] {
        let mut content = read();
        content.metadata.insert(key.into(), value);
        assert!(failure(&content, CONFIG).contains(message), "{key}");
    }
    // A tensor whose shape differs from config.json, with consistent metadata.
    for (name, shape) in [
        ("blk.0.ffn_up.weight", vec![2 * INTERMEDIATE, HIDDEN]),
        ("blk.1.ffn_down.weight", vec![INTERMEDIATE, HIDDEN * 2]),
        ("blk.0.attn_k.weight", vec![HEADS * HEAD_DIM, HIDDEN]),
        ("blk.1.attn_q_norm.weight", vec![HIDDEN]),
        ("output.weight", vec![VOCAB / 2, HIDDEN]),
    ] {
        let mut content = read();
        content.tensor_infos.get_mut(name).unwrap().shape = shape.into();
        assert!(
            failure(&content, CONFIG).contains(&format!("{name} shape differs")),
            "{name}"
        );
    }
    // An untied config requires output.weight; a tied config forbids it.
    let mut content = read();
    content.tensor_infos.remove("output.weight");
    assert!(failure(&content, CONFIG).contains("tensor names"));
    let tied = config_with(serde_json::json!({"tie_word_embeddings": true}));
    validate_gguf(&content, bytes.len(), &tied, "gguf-q8_0-v1").unwrap();
}

#[test]
fn gguf_tensor_byte_spans_must_lie_inside_the_file_and_apart() {
    let bytes = q8_gguf();
    let read = || gguf_file::Content::read(&mut std::io::Cursor::new(bytes.clone())).unwrap();
    let failure = |content: &gguf_file::Content, file_len: usize| {
        validate_gguf(content, file_len, CONFIG, "gguf-q8_0-v1")
            .unwrap_err()
            .0
    };
    validate_gguf(&read(), bytes.len(), CONFIG, "gguf-q8_0-v1").unwrap();
    // The last tensor ends at the end of the file; one byte less leaves it outside.
    assert!(failure(&read(), bytes.len() - 1).contains("outside the file"));
    let mut content = read();
    content
        .tensor_infos
        .get_mut("output.weight")
        .unwrap()
        .offset = bytes.len() as u64;
    assert!(failure(&content, bytes.len()).contains("outside the file"));
    let mut content = read();
    content
        .tensor_infos
        .get_mut("output.weight")
        .unwrap()
        .offset = u64::MAX - 1;
    assert!(failure(&content, bytes.len()).contains("overflows"));
    let mut content = read();
    content.tensor_data_offset = bytes.len() as u64 + 1;
    assert!(failure(&content, bytes.len()).contains("starts outside"));
    let mut content = read();
    let first = content.tensor_infos["token_embd.weight"].offset;
    content
        .tensor_infos
        .get_mut("output.weight")
        .unwrap()
        .offset = first;
    assert!(failure(&content, bytes.len()).contains("overlap"));
    // The loader rejects a truncated GGUF from its spans before reading any tensor.
    let truncated = bytes[..bytes.len() - 1].to_vec();
    let failure = crate::quantized::backend::load_bytes(
        truncated,
        CONFIG.as_bytes(),
        "gguf-q8_0-v1",
        &Device::Cpu,
    )
    .err()
    .unwrap()
    .0;
    assert!(failure.contains("outside the file"), "{failure}");
}

pub(super) struct Release {
    pub(super) folder: test_support::Folder,
    pub(super) base: ModelPin,
    pub(super) manifest: ReleaseManifestV1,
}

pub(super) fn release() -> Release {
    release_with("qwen3", CONFIG, q8_gguf())
}

pub(super) fn release_with(model_type: &str, config: &str, gguf: Vec<u8>) -> Release {
    let folder = test_support::folder("release");
    let tokenizer = test_support::tokenizer_for(model_type)
        .to_string(false)
        .unwrap();
    let mut files = BTreeMap::new();
    for (name, bytes) in [
        ("config.json", config.as_bytes()),
        ("tokenizer.json", tokenizer.as_bytes()),
        ("tokenizer_config.json", b"{}".as_slice()),
    ] {
        std::fs::write(folder.0.join(name), bytes).unwrap();
        files.insert(name.to_string(), test_support::pin(bytes, "metadata"));
    }
    std::fs::write(folder.0.join(crate::RELEASE_WEIGHTS_FILE), &gguf).unwrap();
    let mut base_files = files.clone();
    base_files.insert(
        "model.safetensors".into(),
        test_support::pin(b"f32 weights", "weights"),
    );
    let base = ModelPin {
        revision: "fixture".into(),
        model_type: model_type.into(),
        chat_profile: None,
        shard_payload: None,
        adapter: None,
        files: base_files,
    };
    let manifest = ReleaseManifestV1 {
        format: RELEASE_FORMAT.into(),
        base_model: "fixture".into(),
        base_revision: "fixture".into(),
        base_weights_sha256: base.base_weights_sha256().unwrap(),
        adapter: None,
        quantization_format: "gguf-q8_0-v1".into(),
        weights: ReleaseFile {
            size: gguf.len() as u64,
            sha256: digest(&gguf),
        },
        metadata: files
            .iter()
            .map(|(name, pin)| {
                (
                    name.clone(),
                    ReleaseFile {
                        size: pin.size,
                        sha256: pin.sha256.clone(),
                    },
                )
            })
            .collect(),
        quality_accepted: false,
    };
    Release {
        folder,
        base,
        manifest,
    }
}

pub(super) fn artifact(model: CalibrationModel) -> CalibrationArtifact {
    CalibrationArtifact {
        format: "tack-calibration-v1".into(),
        split: Split::Calibration,
        model,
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
    }
}

#[test]
fn quantized_release_binds_identity_and_reuses_prefixes_in_a_session() {
    let fixture = release();
    let local = LocalTokenizer::from_release(
        &fixture.manifest,
        &fixture.base,
        &fixture.folder.0,
        "8".repeat(64),
    )
    .unwrap()
    .with_input_format(InputFormat::V2)
    .unwrap();
    let identity = local.release_identity().unwrap().clone();
    assert_eq!(
        identity.weights_file_sha256,
        fixture.manifest.weights.sha256
    );
    let model = local.calibration_model().unwrap();
    assert_eq!(model.precision, "gguf-q8_0-v1");
    assert_eq!(model.weights_sha256, identity.weights_sha256);
    assert_eq!(model.input_format, crate::INPUT_FORMAT_V2);

    // An F32 fit for the same base cannot bind to the quantized weights, in either field.
    let mut f32_identity = model.clone();
    f32_identity.precision = "f32".into();
    f32_identity.weights_sha256 = fixture.base.weights_sha256().unwrap();
    for changed in [
        f32_identity.clone(),
        CalibrationModel {
            precision: model.precision.clone(),
            ..f32_identity.clone()
        },
        CalibrationModel {
            weights_sha256: model.weights_sha256.clone(),
            ..f32_identity
        },
    ] {
        let fit = super::tests::authored_fit(&artifact(changed));
        assert!(local
            .session(&fit)
            .err()
            .unwrap()
            .0
            .contains("identity mismatch"));
    }
    // A v1 fit for the same quantized weights cannot bind to v2 prompts.
    let v1_fit = super::tests::authored_fit(&artifact(CalibrationModel {
        input_format: crate::INPUT_FORMAT.into(),
        ..model.clone()
    }));
    assert!(local
        .session(&v1_fit)
        .err()
        .unwrap()
        .0
        .contains("identity mismatch"));

    let summary = local.check_checkpoint().unwrap();
    assert_eq!(summary.precision, "gguf-q8_0-v1");
    assert_eq!(summary.release.as_ref(), Some(&identity));
    let fit = super::tests::authored_fit(&artifact(model));
    let input = |state: &str| -> DecisionInput {
        serde_json::from_value(serde_json::json!({
            "request": test_support::request(state, test_support::yes_no()),
            "controls": {"q": {"minimum_top_probability": 0, "minimum_margin": 0}}
        }))
        .unwrap()
    };
    let expected: Vec<_> = ["temperature is 12", "temperature is 2"]
        .iter()
        .map(|state| {
            serde_json::to_value(local.decide_fitted(&input(state), &fit).unwrap()).unwrap()
        })
        .collect();
    assert_eq!(expected[0]["precision"], "gguf-q8_0-v1");
    assert_eq!(
        expected[0]["weights_sha256"],
        identity.weights_sha256.as_str()
    );
    let mut session = local.session(&fit).unwrap();
    assert_eq!(session.prefix_cache_limits(), PrefixCacheLimits::default());
    for (index, state) in ["temperature is 12", "temperature is 2", "temperature is 12"]
        .iter()
        .enumerate()
    {
        let decision = serde_json::to_value(session.decide(&input(state)).unwrap()).unwrap();
        assert_eq!(decision, expected[index % 2]);
    }
    let stats = session.prefix_cache_stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (1, 2, 1));

    std::fs::write(fixture.folder.0.join("model.gguf"), b"changed").unwrap();
    assert!(local
        .check_checkpoint()
        .unwrap_err()
        .0
        .contains("model.gguf"));
    let fixture = release();
    std::fs::write(fixture.folder.0.join("other.gguf"), b"x").unwrap();
    assert!(LocalTokenizer::from_release(
        &fixture.manifest,
        &fixture.base,
        &fixture.folder.0,
        "8".repeat(64)
    )
    .err()
    .unwrap()
    .0
    .contains("unverified weight file"));
}

#[test]
fn session_rejects_invalid_prefix_cache_limits_before_loading_weights() {
    let fixture = release();
    let local = LocalTokenizer::from_release(
        &fixture.manifest,
        &fixture.base,
        &fixture.folder.0,
        "8".repeat(64),
    )
    .unwrap();
    std::fs::remove_file(fixture.folder.0.join("model.gguf")).unwrap();
    let fit = super::tests::authored_fit(&artifact(local.calibration_model().unwrap()));
    assert!(local
        .session_with_prefix_cache(
            &fit,
            PrefixCacheLimits {
                max_entries: 65,
                max_bytes: 1,
            },
        )
        .err()
        .unwrap()
        .0
        .contains("prefix cache"));
    assert!(local.session(&fit).is_err());
}

fn fixture_models(base: &ModelPin) -> crate::Manifest {
    crate::Manifest {
        version: 1,
        models: BTreeMap::from([("fixture".to_string(), base.clone())]),
    }
}

fn write_release(folder: &std::path::Path, manifest: &ReleaseManifestV1) -> String {
    let text = serde_json::to_string_pretty(manifest).unwrap();
    std::fs::write(folder.join(RELEASE_MANIFEST_FILE), &text).unwrap();
    digest(text.as_bytes())
}

fn copy_release(from: &std::path::Path, label: &str) -> test_support::Folder {
    let to = test_support::folder(label);
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), to.0.join(entry.file_name())).unwrap();
    }
    to
}

fn yes_no_input(state: &str) -> DecisionInput {
    serde_json::from_value(serde_json::json!({
        "request": test_support::request(state, test_support::yes_no()),
        "controls": {"q": {"minimum_top_probability": 0, "minimum_margin": 0}}
    }))
    .unwrap()
}

#[test]
fn release_directory_loads_from_disk_relocates_and_binds_merge_lineage() {
    let mut fixture = release();
    fixture.manifest.adapter = Some(ReleaseAdapter {
        config: crate::adapter::tests::config(),
        size: 10,
        sha256: "a".repeat(64),
        training_manifest_sha256: "b".repeat(64),
        merged_manifest_sha256: "c".repeat(64),
    });
    let manifest_sha256 = write_release(&fixture.folder.0, &fixture.manifest);
    let models = fixture_models(&fixture.base);
    let local = LocalTokenizer::load_release_from(&fixture.folder.0, &models, None).unwrap();
    let identity = local.release_identity().unwrap().clone();
    assert_eq!(identity.release_manifest_sha256, manifest_sha256);
    assert_eq!(
        identity.merged_manifest_sha256.as_deref(),
        Some("c".repeat(64).as_str())
    );
    let model = local.calibration_model().unwrap();
    assert_eq!(model.weights_sha256, identity.weights_sha256);
    assert_eq!(
        model.training_manifest_sha256.as_deref(),
        Some("b".repeat(64).as_str())
    );
    let fit = super::tests::authored_fit(&artifact(model.clone()));
    let decision = serde_json::to_value(
        local
            .session(&fit)
            .unwrap()
            .decide(&yes_no_input("temperature is 12"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(decision["weights_sha256"], identity.weights_sha256.as_str());

    // An external pin admits only the exact manifest bytes.
    LocalTokenizer::load_release_from(&fixture.folder.0, &models, Some(&manifest_sha256)).unwrap();
    assert!(
        LocalTokenizer::load_release_from(&fixture.folder.0, &models, Some(&"0".repeat(64)))
            .err()
            .unwrap()
            .0
            .contains("external pin")
    );

    // A relocated copy needs no reference to the original directory.
    let moved = copy_release(&fixture.folder.0, "relocated");
    std::fs::remove_dir_all(&fixture.folder.0).unwrap();
    let relocated =
        LocalTokenizer::load_release_from(&moved.0, &models, Some(&manifest_sha256)).unwrap();
    assert_eq!(relocated.directory(), moved.0.as_path());
    assert_eq!(relocated.calibration_model().unwrap(), model);
    let replay = relocated
        .session(&fit)
        .unwrap()
        .decide(&yes_no_input("temperature is 12"))
        .unwrap();
    assert_eq!(serde_json::to_value(replay).unwrap(), decision);

    // Changed merge evidence changes the identity, so the existing fit cannot bind.
    let mut changed = fixture.manifest.clone();
    changed.adapter.as_mut().unwrap().merged_manifest_sha256 = "d".repeat(64);
    let other = copy_release(&moved.0, "lineage");
    write_release(&other.0, &changed);
    let lineage = LocalTokenizer::load_release_from(&other.0, &models, None).unwrap();
    assert_ne!(
        lineage.calibration_model().unwrap().weights_sha256,
        model.weights_sha256
    );
    assert!(lineage
        .session(&fit)
        .err()
        .unwrap()
        .0
        .contains("identity mismatch"));

    // Same-size GGUF tampering fails the streamed hash before any tensor loads.
    let path = moved.0.join(crate::RELEASE_WEIGHTS_FILE);
    let mut gguf = std::fs::read(&path).unwrap();
    *gguf.last_mut().unwrap() ^= 1;
    std::fs::write(&path, gguf).unwrap();
    assert!(relocated
        .check_checkpoint()
        .unwrap_err()
        .0
        .contains("checksum mismatch: model.gguf"));
}

#[test]
fn public_release_loaders_read_the_manifest_from_disk_and_enforce_the_pin() {
    let fixture = release();
    let manifest_sha256 = write_release(&fixture.folder.0, &fixture.manifest);
    let error = |result: Result<LocalTokenizer, ValidationError>| result.err().unwrap().0;
    // The built-in manifest has no fixture base, so parsing reaches the base lookup.
    assert!(error(LocalTokenizer::load_release(&fixture.folder.0)).contains("unknown release base"));
    assert!(error(LocalTokenizer::load_release_pinned(
        &fixture.folder.0,
        &manifest_sha256
    ))
    .contains("unknown release base"));
    assert!(error(LocalTokenizer::load_release_pinned(
        &fixture.folder.0,
        &"0".repeat(64)
    ))
    .contains("external pin"));
    assert!(error(LocalTokenizer::load_release_pinned(
        &fixture.folder.0,
        &manifest_sha256.to_uppercase()
    ))
    .contains("lowercase SHA-256"));
    std::fs::write(fixture.folder.0.join(RELEASE_MANIFEST_FILE), "{").unwrap();
    assert!(error(LocalTokenizer::load_release(&fixture.folder.0)).contains("JSON"));
    #[cfg(unix)]
    {
        let target = fixture.folder.0.join("elsewhere.json");
        std::fs::rename(fixture.folder.0.join(RELEASE_MANIFEST_FILE), &target).unwrap();
        std::os::unix::fs::symlink(&target, fixture.folder.0.join(RELEASE_MANIFEST_FILE)).unwrap();
        assert!(error(LocalTokenizer::load_release(&fixture.folder.0)).contains("symlink"));
    }
}

#[test]
fn release_acceptance_binds_the_loaded_release_and_the_exact_fit_bytes() {
    let fixture = release();
    let load = |manifest: &ReleaseManifestV1, manifest_sha256: String| {
        LocalTokenizer::from_release(manifest, &fixture.base, &fixture.folder.0, manifest_sha256)
            .unwrap()
            .with_input_format(InputFormat::V2)
            .unwrap()
    };
    let local = load(&fixture.manifest, "8".repeat(64));
    let identity = local.release_identity().unwrap().clone();
    let model = local.calibration_model().unwrap();
    let fit = super::tests::authored_fit(&artifact(model.clone()));
    let fit_bytes = serde_json::to_vec(&fit).unwrap();
    let fit_sha256 = digest(&fit_bytes);
    let path = fixture.folder.0.join("acceptance.json");
    let document = crate::acceptance::tests::document(&identity, &fit_sha256);
    std::fs::write(&path, document.to_string()).unwrap();

    let accepted = local.accept_release_fit(&fit_bytes, &path).unwrap();
    assert_eq!(accepted.fit_sha256(), fit_sha256);
    assert_eq!(
        accepted.acceptance().acceptance_sha256(),
        digest(document.to_string().as_bytes())
    );
    let proof = accepted.verified_proof();
    assert_eq!(
        proof.acceptance_sha256(),
        accepted.acceptance().acceptance_sha256()
    );
    assert_eq!(
        serde_json::to_value(&proof).unwrap(),
        serde_json::json!({"acceptance_sha256": proof.acceptance_sha256()})
    );
    // Acceptance is external evidence. Neither the fit nor the release claims quality.
    assert!(!accepted.fit().quality_accepted);
    accepted.verify(&identity).unwrap();
    assert!(accepted
        .verify(&crate::ReleaseIdentity {
            release_manifest_sha256: "7".repeat(64),
            ..identity.clone()
        })
        .is_err());
    assert!(!identity.quality_accepted);

    let failure = |local: &LocalTokenizer, bytes: &[u8]| {
        local.accept_release_fit(bytes, &path).err().unwrap().0
    };
    // The same fit with other bytes has another digest.
    let mut spaced = fit_bytes.clone();
    spaced.push(b'\n');
    assert!(failure(&local, &spaced).contains("fit_sha256 does not match"));
    // A fit for other weights fails before the acceptance is read.
    let mut other_model = model.clone();
    other_model.weights_sha256 = "9".repeat(64);
    let other_fit =
        serde_json::to_vec(&super::tests::authored_fit(&artifact(other_model))).unwrap();
    assert!(failure(&local, &other_fit).contains("identity mismatch"));
    // A fit that claims quality itself is refused.
    let claimed = String::from_utf8(fit_bytes.clone()).unwrap().replacen(
        "\"quality_accepted\":false",
        "\"quality_accepted\":true",
        1,
    );
    assert!(failure(&local, claimed.as_bytes()).contains("quality claim"));
    // An infeasible fit validates as a fit, but no acceptance can name it. The check
    // precedes the acceptance read, so even a matching acceptance gives nothing.
    let mut infeasible = serde_json::to_value(&fit).unwrap();
    infeasible["selection"]["feasible"] = serde_json::json!(false);
    let mode = &mut infeasible["selection"]["modes"]["yes_no"];
    mode["controls"] = serde_json::Value::Null;
    mode["failure"] = serde_json::json!("no_feasible_thresholds");
    for field in ["selected", "correct", "coverage", "selective_accuracy"] {
        mode["groups"][0][field] = serde_json::Value::Null;
    }
    let infeasible = infeasible.to_string();
    crate::load_confidence_fit(&infeasible, &model).unwrap();
    std::fs::write(
        &path,
        crate::acceptance::tests::document(&identity, &digest(infeasible.as_bytes())).to_string(),
    )
    .unwrap();
    assert!(failure(&local, infeasible.as_bytes()).contains("confidence fit is infeasible"));
    std::fs::write(&path, document.to_string()).unwrap();
    assert!(failure(&local, &vec![b' '; crate::MAX_ACCEPTED_FIT_BYTES + 1]).contains("1 MiB"));
    assert!(failure(&local, b"\xff").contains("invalid confidence fit JSON"));

    // The same release directory under another manifest digest is another release.
    let repinned = load(&fixture.manifest, "7".repeat(64));
    assert!(failure(&repinned, &fit_bytes).contains("release_manifest_sha256 does not match"));
    // Other weight bytes change the weight identity, so the old fit no longer validates
    // and a fit for the new weights does not match the old acceptance.
    let mut manifest = fixture.manifest.clone();
    manifest.weights.sha256 = "6".repeat(64);
    let reweighted = load(&manifest, "8".repeat(64));
    assert!(failure(&reweighted, &fit_bytes).contains("identity mismatch"));
    let new_fit = serde_json::to_vec(&super::tests::authored_fit(&artifact(
        reweighted.calibration_model().unwrap(),
    )))
    .unwrap();
    std::fs::write(
        &path,
        crate::acceptance::tests::document(&identity, &digest(&new_fit)).to_string(),
    )
    .unwrap();
    assert!(failure(&reweighted, &new_fit).contains("weights_sha256 does not match"));

    // A failed gate or a missing artifact gives no acceptance.
    let mut failed = document.clone();
    failed["track_a_summary"]["critical_error_false_confident"] = serde_json::json!(1);
    std::fs::write(&path, failed.to_string()).unwrap();
    assert!(failure(&local, &fit_bytes).contains("false-confident"));
    std::fs::remove_file(&path).unwrap();
    assert!(failure(&local, &fit_bytes).contains("regular file"));
}

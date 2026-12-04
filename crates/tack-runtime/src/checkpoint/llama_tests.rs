//! Quantized Llama-family releases on tiny deterministic models: header and tensor
//! validation, F32 parity, static-prefix reuse, marker scoring, and release loading.
//! No model download is needed.
use super::prefix_tests::{
    artifact, assert_prefix_parity, bits, max_probability_delta, release_with, requests, score,
};
use super::*;
use crate::test_support;
use crate::InputFormat;
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use std::collections::HashMap;

const LAYERS: usize = 2;
const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
// One whole K-quant block, so ffn_down rows keep a K type in a Q4_K_M file.
const INTERMEDIATE: usize = 256;
const VOCAB: usize = 64;
const Q8: &str = "gguf-q8_0-v1";
const Q4: &str = "gguf-q4_k_m-v1";

/// A tied Llama configuration without `head_dim`, as SmolLM2 ships it.
const CONFIG: &str = r#"{"model_type":"llama","vocab_size":64,"hidden_size":64,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"max_position_embeddings":4096,"tie_word_embeddings":true,"rope_theta":10000.0,"rms_norm_eps":1e-5,"hidden_act":"silu","attention_bias":false,"mlp_bias":false,"rope_scaling":null,"bos_token_id":0,"eos_token_id":1}"#;

/// Deterministic weights as (safetensors name, GGUF name, shape, values).
fn weights() -> Vec<(String, String, Vec<usize>, Vec<f32>)> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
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
    let mut out = vec![(
        "model.embed_tokens.weight".to_string(),
        "token_embd.weight".to_string(),
        vec![VOCAB, HIDDEN],
        values(VOCAB * HIDDEN, 2.0),
    )];
    for layer in 0..LAYERS {
        for (name, gguf, rows, cols) in [
            ("self_attn.q_proj", "attn_q", HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.k_proj", "attn_k", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.v_proj", "attn_v", KV_HEADS * HEAD_DIM, HIDDEN),
            ("self_attn.o_proj", "attn_output", HIDDEN, HEADS * HEAD_DIM),
            ("mlp.gate_proj", "ffn_gate", INTERMEDIATE, HIDDEN),
            ("mlp.up_proj", "ffn_up", INTERMEDIATE, HIDDEN),
            ("mlp.down_proj", "ffn_down", HIDDEN, INTERMEDIATE),
        ] {
            out.push((
                format!("model.layers.{layer}.{name}.weight"),
                format!("blk.{layer}.{gguf}.weight"),
                vec![rows, cols],
                values(rows * cols, 2.0 / (cols as f32).sqrt()),
            ));
        }
        for (name, gguf) in [
            ("input_layernorm", "attn_norm"),
            ("post_attention_layernorm", "ffn_norm"),
        ] {
            out.push((
                format!("model.layers.{layer}.{name}.weight"),
                format!("blk.{layer}.{gguf}.weight"),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ));
        }
    }
    out.push((
        "model.norm.weight".into(),
        "output_norm.weight".into(),
        vec![HIDDEN],
        vec![1.0; HIDDEN],
    ));
    out
}

/// The row order llama.cpp gives Llama query and key projections: within each head, the
/// two RoPE halves interleave, so row 2i is old row i and row 2i + 1 is old row d/2 + i.
fn interleave_rope_rows(data: &[f32], heads: usize, cols: usize) -> Vec<f32> {
    let half = HEAD_DIM / 2;
    let mut out = Vec::with_capacity(data.len());
    for head in 0..heads {
        for pair in 0..half {
            for row in [pair, half + pair] {
                let start = (head * HEAD_DIM + row) * cols;
                out.extend_from_slice(&data[start..start + cols]);
            }
        }
    }
    out
}

fn f32_model() -> Model {
    let cfg: llama::LlamaConfig = serde_json::from_str(CONFIG).unwrap();
    let cfg = cfg.into_config(false);
    let tensors: HashMap<_, _> = weights()
        .into_iter()
        .map(|(name, _, shape, data)| (name, Tensor::from_vec(data, shape, &Device::Cpu).unwrap()))
        .collect();
    let builder = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
    let cache = llama::Cache::new(true, DType::F32, &cfg, &Device::Cpu).unwrap();
    Model::Llama(
        Box::new(llama::Llama::load(builder, &cfg).unwrap()),
        Box::new(cache.clone()),
        Box::new(cache),
        Device::Cpu,
    )
}

fn metadata(file_type: u32) -> Vec<(&'static str, gguf_file::Value)> {
    use gguf_file::Value;
    vec![
        ("general.architecture", Value::String("llama".into())),
        ("general.file_type", Value::U32(file_type)),
        ("llama.block_count", Value::U32(LAYERS as u32)),
        ("llama.embedding_length", Value::U32(HIDDEN as u32)),
        ("llama.feed_forward_length", Value::U32(INTERMEDIATE as u32)),
        ("llama.attention.head_count", Value::U32(HEADS as u32)),
        ("llama.attention.head_count_kv", Value::U32(KV_HEADS as u32)),
        ("llama.rope.dimension_count", Value::U32(HEAD_DIM as u32)),
        ("llama.context_length", Value::U32(4096)),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("llama.rope.freq_base", Value::F32(10000.0)),
    ]
}

fn write_gguf(
    file_type: u32,
    interleave: bool,
    dtype: impl Fn(&str, usize) -> GgmlDType,
) -> Vec<u8> {
    let tensors: Vec<(String, QTensor)> = weights()
        .into_iter()
        .map(|(_, name, shape, data)| {
            let data = match (interleave, name.rsplit('.').nth(1)) {
                (true, Some("attn_q")) => interleave_rope_rows(&data, HEADS, HIDDEN),
                (true, Some("attn_k")) => interleave_rope_rows(&data, KV_HEADS, HIDDEN),
                _ => data,
            };
            let kind = match shape.as_slice() {
                [_, cols] => dtype(&name, *cols),
                _ => GgmlDType::F32,
            };
            let tensor = Tensor::from_vec(data, shape, &Device::Cpu).unwrap();
            (name, QTensor::quantize(&tensor, kind).unwrap())
        })
        .collect();
    let metadata = metadata(file_type);
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut cursor = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut cursor, &metadata, &tensors).unwrap();
    cursor.into_inner()
}

fn q8_gguf() -> Vec<u8> {
    write_gguf(7, true, |_, _| GgmlDType::Q8_0)
}

/// The types llama-quantize writes for Q4_K_M: a K type for rows of whole 256-value
/// blocks, and otherwise the fallback of the K type it wanted.
fn q4_k_m_gguf() -> Vec<u8> {
    write_gguf(15, true, |name, cols| {
        let more_bits = name == "token_embd.weight" || name.ends_with("attn_v.weight");
        match (cols.is_multiple_of(256), more_bits) {
            (true, true) => GgmlDType::Q6K,
            (true, false) => GgmlDType::Q4K,
            (false, true) => GgmlDType::Q8_0,
            (false, false) => GgmlDType::Q5_0,
        }
    })
}

fn quantized(bytes: Vec<u8>, format: &str) -> Model {
    let (weights, layout) =
        crate::quantized::backend::load_bytes(bytes, CONFIG.as_bytes(), format, &Device::Cpu)
            .unwrap();
    assert!(matches!(
        weights,
        crate::quantized::backend::Weights::Llama(_)
    ));
    Model::from_quantized(weights, Device::Cpu, layout)
}

fn read(bytes: &[u8]) -> gguf_file::Content {
    gguf_file::Content::read(&mut std::io::Cursor::new(bytes)).unwrap()
}

fn validate(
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

fn worst_delta(a: &[ScoredQuestion], b: &[ScoredQuestion]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.labels.iter().zip(&y.labels))
        .map(|(p, q)| (p.probability - q.probability).abs())
        .fold(0.0, f64::max)
}

#[test]
fn llama_gguf_metadata_and_layout_bind_to_config() {
    let bytes = q8_gguf();
    let layout = validate(&read(&bytes), bytes.len(), CONFIG, Q8).unwrap();
    // head_dim is derived as hidden / heads; the Llama cache keeps no fixed buffer.
    assert_eq!(
        layout.bytes_per_token,
        (LAYERS * KV_HEADS * 2 * HEAD_DIM * 4) as u64
    );
    assert_eq!((layout.fixed_bytes, layout.mask_bytes), (0, 1));
    assert_eq!(layout.snapshot_bytes(10), 10 * layout.bytes_per_token + 100);
    let content = read(&bytes);
    assert_eq!(content.tensor_infos.len(), 2 + 9 * LAYERS);
    assert!(content
        .tensor_infos
        .keys()
        .all(|name| !name.contains("attn_q_norm") && !name.contains("attn_k_norm")));
    assert!(!content.metadata.contains_key("general.dtype"));

    use gguf_file::Value;
    let failure = |edit: &dyn Fn(&mut gguf_file::Content)| {
        let mut content = read(&bytes);
        edit(&mut content);
        validate(&content, bytes.len(), CONFIG, Q8).unwrap_err().0
    };
    let set = |key: &'static str, value: Value| {
        move |content: &mut gguf_file::Content| {
            content.metadata.insert(key.into(), value.clone());
        }
    };
    for (key, value, message) in [
        (
            "general.architecture",
            Value::String("qwen3".into()),
            "architecture must be llama",
        ),
        ("general.file_type", Value::U32(15), "file type"),
        ("llama.block_count", Value::U32(3), "llama.block_count"),
        (
            "llama.embedding_length",
            Value::U32(128),
            "llama.embedding_length",
        ),
        (
            "llama.feed_forward_length",
            Value::U32(64),
            "llama.feed_forward_length",
        ),
        (
            "llama.attention.head_count",
            Value::U32(8),
            "llama.attention.head_count ",
        ),
        (
            "llama.attention.head_count_kv",
            Value::U32(4),
            "llama.attention.head_count_kv",
        ),
        (
            "llama.context_length",
            Value::U32(2048),
            "llama.context_length",
        ),
        (
            "llama.context_length",
            Value::U64(4096),
            "llama.context_length",
        ),
        (
            "llama.rope.dimension_count",
            Value::U32(32),
            "llama.rope.dimension_count",
        ),
        (
            "llama.rope.freq_base",
            Value::F32(100000.0),
            "llama.rope.freq_base",
        ),
        (
            "llama.rope.freq_base",
            Value::F64(10000.0),
            "llama.rope.freq_base",
        ),
        (
            "llama.attention.layer_norm_rms_epsilon",
            Value::F32(1e-6),
            "layer_norm_rms_epsilon",
        ),
        // Optional keys must agree with config.json when present.
        (
            "llama.attention.key_length",
            Value::U32(32),
            "llama.attention.key_length",
        ),
        (
            "llama.attention.value_length",
            Value::U32(8),
            "llama.attention.value_length",
        ),
        ("llama.vocab_size", Value::U32(128), "llama.vocab_size"),
        ("llama.expert_count", Value::U32(2), "llama.expert_count"),
        (
            "llama.expert_used_count",
            Value::U32(1),
            "llama.expert_used_count",
        ),
    ] {
        let found = failure(&set(key, value));
        assert!(found.contains(message), "{key}: {found}");
    }
    for key in [
        "general.architecture",
        "general.file_type",
        "llama.block_count",
        "llama.embedding_length",
        "llama.feed_forward_length",
        "llama.attention.head_count",
        "llama.attention.head_count_kv",
        "llama.context_length",
        "llama.rope.dimension_count",
        "llama.rope.freq_base",
        "llama.attention.layer_norm_rms_epsilon",
    ] {
        let found = failure(&|content| {
            content.metadata.remove(key);
        });
        assert!(
            found.contains(key.trim_start_matches("general.")) || found.contains("file type"),
            "{key}: {found}"
        );
    }
    // Qwen3 hyperparameter keys never satisfy a Llama header.
    let found = failure(&|content| {
        for (key, value) in content.metadata.clone() {
            if let Some(suffix) = key.strip_prefix("llama.") {
                content.metadata.remove(&key);
                content.metadata.insert(format!("qwen3.{suffix}"), value);
            }
        }
    });
    assert!(found.contains("llama."), "{found}");
    // Correct optional keys are accepted.
    let mut content = read(&bytes);
    for (key, value) in [
        ("llama.attention.key_length", HEAD_DIM),
        ("llama.attention.value_length", HEAD_DIM),
        ("llama.vocab_size", VOCAB),
        ("llama.expert_count", 0),
    ] {
        content
            .metadata
            .insert(key.into(), Value::U32(value as u32));
    }
    validate(&content, bytes.len(), CONFIG, Q8).unwrap();
}

#[test]
fn llama_gguf_tensors_and_config_fail_closed() {
    let bytes = q8_gguf();
    let failure = |edit: &dyn Fn(&mut gguf_file::Content), config: &str| {
        let mut content = read(&bytes);
        edit(&mut content);
        validate(&content, bytes.len(), config, Q8).unwrap_err().0
    };
    // Qwen3 per-head norms, an output tensor for a tied model, and an extra layer.
    for (name, dtype, shape) in [
        ("blk.0.attn_q_norm.weight", GgmlDType::F32, vec![HEAD_DIM]),
        ("output.weight", GgmlDType::Q8_0, vec![VOCAB, HIDDEN]),
        ("blk.2.attn_q.weight", GgmlDType::Q8_0, vec![HIDDEN, HIDDEN]),
    ] {
        let found = failure(
            &|content| {
                content.tensor_infos.insert(
                    name.into(),
                    gguf_file::TensorInfo {
                        ggml_dtype: dtype,
                        shape: shape.clone().into(),
                        offset: 0,
                    },
                );
            },
            CONFIG,
        );
        assert!(found.contains("differ from the Llama layout"), "{name}");
    }
    assert!(failure(
        &|content| {
            content.tensor_infos.remove("blk.1.ffn_down.weight");
        },
        CONFIG
    )
    .contains("tensor names"));
    for (name, shape) in [
        ("blk.0.attn_q.weight", vec![HIDDEN, HIDDEN / 2]),
        ("blk.1.attn_k.weight", vec![HEADS * HEAD_DIM, HIDDEN]),
        ("blk.0.ffn_down.weight", vec![INTERMEDIATE, HIDDEN]),
        ("token_embd.weight", vec![VOCAB * 2, HIDDEN]),
        ("output_norm.weight", vec![HIDDEN, 1]),
    ] {
        let found = failure(
            &|content| content.tensor_infos.get_mut(name).unwrap().shape = shape.clone().into(),
            CONFIG,
        );
        assert!(found.contains(&format!("{name} shape differs")), "{name}");
    }
    for (name, dtype) in [
        ("output_norm.weight", GgmlDType::F16),
        ("blk.0.attn_v.weight", GgmlDType::F32),
        ("blk.1.ffn_up.weight", GgmlDType::Q5_0),
    ] {
        let found = failure(
            &|content| content.tensor_infos.get_mut(name).unwrap().ggml_dtype = dtype,
            CONFIG,
        );
        assert!(found.contains("dtype differs"), "{name}: {found}");
    }
    assert!(validate(&read(&bytes), bytes.len() - 1, CONFIG, Q8)
        .unwrap_err()
        .0
        .contains("outside the file"));
    assert!(crate::quantized::backend::load_bytes(
        bytes[..bytes.len() - 1].to_vec(),
        CONFIG.as_bytes(),
        Q8,
        &Device::Cpu
    )
    .is_err());

    // config.json values that the header contradicts or the loader cannot honor.
    for (changes, message) in [
        (
            serde_json::json!({"model_type": "gpt2"}),
            "Qwen3, Llama, or Gemma4",
        ),
        (serde_json::json!({"model_type": "qwen3"}), "head_dim"),
        (
            serde_json::json!({"num_hidden_layers": 3}),
            "llama.block_count",
        ),
        (
            serde_json::json!({"intermediate_size": 128}),
            "llama.feed_forward_length",
        ),
        (
            serde_json::json!({"max_position_embeddings": 8192}),
            "llama.context_length",
        ),
        (
            serde_json::json!({"rope_theta": 100000}),
            "llama.rope.freq_base",
        ),
        (
            serde_json::json!({"rms_norm_eps": 1e-6}),
            "layer_norm_rms_epsilon",
        ),
        (serde_json::json!({"vocab_size": 128}), "shape differs"),
        (
            serde_json::json!({"tie_word_embeddings": false}),
            "tensor names",
        ),
        (
            serde_json::json!({"tie_word_embeddings": null}),
            "tie_word_embeddings",
        ),
        // 64 / 3 is not whole, 64 / 32 = 2 is whole but 64 / 64 = 1 is odd.
        (serde_json::json!({"num_attention_heads": 3}), "hidden_size"),
        (
            serde_json::json!({"num_attention_heads": 64, "num_key_value_heads": 64}),
            "hidden_size",
        ),
        (
            serde_json::json!({"num_key_value_heads": 3}),
            "num_key_value_heads",
        ),
        (serde_json::json!({"head_dim": 32}), "head_dim"),
        (
            serde_json::json!({"rope_scaling": {"rope_type": "yarn"}}),
            "rope_scaling",
        ),
        (
            serde_json::json!({"attention_bias": true}),
            "attention_bias",
        ),
        (serde_json::json!({"mlp_bias": true}), "mlp_bias"),
        (serde_json::json!({"hidden_act": "gelu"}), "hidden_act"),
        (serde_json::json!({"hidden_size": 0}), "hidden_size"),
        (serde_json::json!({"rms_norm_eps": -1.0}), "rms_norm_eps"),
    ] {
        let found = failure(&|_| (), &config_with(changes.clone()));
        assert!(found.contains(message), "{changes}: {found}");
    }
    // A stated head_dim equal to hidden / heads is accepted.
    let stated = config_with(serde_json::json!({"head_dim": HEAD_DIM}));
    validate(&read(&bytes), bytes.len(), &stated, Q8).unwrap();
    assert!(validate(&read(&bytes), bytes.len(), "{", Q8).is_err());
}

#[test]
fn llama_q4_k_m_admits_only_the_quantizer_fallback_for_short_rows() {
    let bytes = q4_k_m_gguf();
    validate(&read(&bytes), bytes.len(), CONFIG, Q4).unwrap();
    let failure = |name: &str, dtype: GgmlDType| {
        let mut content = read(&bytes);
        content.tensor_infos.get_mut(name).unwrap().ggml_dtype = dtype;
        validate(&content, bytes.len(), CONFIG, Q4).unwrap_err().0
    };
    // A 64-value row cannot hold a K type; a 256-value row cannot hold a fallback type.
    for (name, dtype) in [
        ("blk.0.attn_q.weight", GgmlDType::Q4K),
        ("token_embd.weight", GgmlDType::Q6K),
        ("blk.0.attn_q.weight", GgmlDType::Q4_0),
        ("blk.1.ffn_down.weight", GgmlDType::Q5_0),
        ("blk.1.ffn_down.weight", GgmlDType::Q8_0),
        ("blk.0.ffn_gate.weight", GgmlDType::F32),
    ] {
        let found = failure(name, dtype);
        assert!(found.contains("dtype differs"), "{name}: {found}");
    }
    // Without any Q4_K tensor the file is not a Q4_K_M release.
    let mut content = read(&bytes);
    for info in content.tensor_infos.values_mut() {
        if info.ggml_dtype == GgmlDType::Q4K {
            info.ggml_dtype = GgmlDType::Q6K;
        }
    }
    assert!(validate(&content, bytes.len(), CONFIG, Q4)
        .unwrap_err()
        .0
        .contains("primary"));
    // A Q8_0 release takes no fallback type, and the formats do not cross.
    assert!(validate(&read(&bytes), bytes.len(), CONFIG, Q8)
        .unwrap_err()
        .0
        .contains("file type"));

    // The mixed file loads and scores close to the Q8_0 file.
    let (local, _guard) = test_support::local("llama");
    let mut mixed = quantized(bytes, Q4);
    let mut q8 = quantized(q8_gguf(), Q8);
    for request in &requests() {
        let a = score(&local, &mut mixed, request, false, None);
        let b = score(&local, &mut q8, request, false, None);
        assert!(worst_delta(&a, &b) < 0.1);
    }
}

#[test]
fn quantized_llama_matches_f32_only_with_interleaved_rope_rows() {
    let (local, _guard) = test_support::local("llama");
    let mut reference = f32_model();
    let mut permuted = quantized(q8_gguf(), Q8);
    // The same weights in safetensors row order rotate the wrong pairs in this loader.
    let mut plain = quantized(write_gguf(7, false, |_, _| GgmlDType::Q8_0), Q8);
    let (mut close, mut far) = (0.0f64, 0.0f64);
    for request in &requests() {
        let expected = score(&local, &mut reference, request, false, None);
        let actual = score(&local, &mut permuted, request, false, None);
        close = close.max(max_probability_delta(&actual, &expected));
        let wrong = score(&local, &mut plain, request, false, None);
        far = far.max(worst_delta(&wrong, &expected));
    }
    assert!(close < 0.01, "interleaved rows differ from F32 by {close}");
    assert!(far > 10.0 * close, "row order has no effect: {far} {close}");
}

#[test]
fn quantized_llama_prefix_cache_is_exact_bounded_and_deterministic() {
    assert_prefix_parity(quantized(q8_gguf(), Q8), "llama", 1e-4);
}

#[test]
fn f32_llama_prepares_v2_prompts_but_cannot_score_them_in_segments() {
    let (local, _guard) = test_support::local("llama");
    let local = local.with_input_format(InputFormat::V2).unwrap();
    let admitted = local.admit_scoring_inputs(&requests()[..1], 1, 64).unwrap();
    assert!(admitted[0].prepared.questions[0]
        .prefix_token_count
        .is_some());
    let failure = local
        .score_inputs_with_model(&mut f32_model(), admitted, true, None, None)
        .err()
        .unwrap()
        .0;
    assert!(failure.contains("cannot prefill a v2 prompt in segments"));
}

#[test]
fn quantized_llama_marker_scoring_reuses_prefixes_exactly() {
    let (local, _guard) = test_support::local("llama");
    let local = local
        .with_input_format(InputFormat::V2)
        .unwrap()
        .with_score_format(ScoreFormat::MarkerChoice)
        .unwrap();
    let mut model = quantized(q8_gguf(), Q8);
    let request = test_support::request("temperature is 12", test_support::with_choice());
    let admitted = local
        .admit_scoring_inputs(std::slice::from_ref(&request), 1, 64)
        .unwrap();
    // Every label score is the log-probability of its marker token in one logits row.
    let one_shot = score(&local, &mut model, &request, false, None);
    for (prepared, question) in admitted[0].prepared.questions.iter().zip(&one_shot) {
        model.reset();
        let logits = model.forward(&prepared.token_ids, 0).unwrap();
        let markers = prepared.markers.as_ref().unwrap();
        assert_eq!(markers.len(), question.labels.len());
        for (label, marker) in question.labels.iter().zip(markers) {
            assert_eq!(label.token_ids, vec![marker.token_id]);
            let expected = crate::token_log_probability(&logits, marker.token_id).unwrap();
            assert_eq!(label.log_score.to_bits(), expected.to_bits());
        }
    }
    let mut cache = PrefixCache::new(PrefixCacheLimits::default()).unwrap();
    let before = FORWARD_CALLS.with(|calls| calls.get());
    let miss = score(&local, &mut model, &request, true, Some(&mut cache));
    // Two questions: a prefix and a suffix forward each, and no forward per label.
    assert_eq!(FORWARD_CALLS.with(|calls| calls.get()) - before, 4);
    let before = FORWARD_CALLS.with(|calls| calls.get());
    let hit = score(&local, &mut model, &request, true, Some(&mut cache));
    assert_eq!(FORWARD_CALLS.with(|calls| calls.get()) - before, 2);
    assert_eq!(bits(&hit), bits(&miss));
    assert!(max_probability_delta(&miss, &one_shot) <= 1e-4);
    let stats = cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (2, 2, 2));
}

#[test]
fn llama_release_directory_loads_verifies_and_serves_a_session() {
    let fixture = release_with("llama", CONFIG, q8_gguf());
    let load = |base: &crate::ModelPin| {
        LocalTokenizer::from_release(&fixture.manifest, base, &fixture.folder.0, "8".repeat(64))
    };
    let local = load(&fixture.base)
        .unwrap()
        .with_input_format(InputFormat::V2)
        .unwrap();
    local.verify_release_weights().unwrap();
    let summary = local.check_checkpoint().unwrap();
    assert_eq!(summary.precision, Q8);
    let model = local.calibration_model().unwrap();
    assert_eq!(
        model.weights_sha256,
        local.release_identity().unwrap().weights_sha256
    );
    let fit = super::tests::authored_fit(&artifact(model));
    let input = |state: &str| -> DecisionInput {
        serde_json::from_value(serde_json::json!({
            "request": test_support::request(state, test_support::yes_no()),
            "controls": {"q": {"minimum_top_probability": 0, "minimum_margin": 0}}
        }))
        .unwrap()
    };
    let states = ["temperature is 12", "temperature is 2", "temperature is 12"];
    let expected: Vec<_> = states
        .iter()
        .map(|state| {
            serde_json::to_value(local.decide_fitted(&input(state), &fit).unwrap()).unwrap()
        })
        .collect();
    assert_eq!(expected[0]["precision"], Q8);
    let mut session = local.session(&fit).unwrap();
    for (state, expected) in states.iter().zip(&expected) {
        let decision = serde_json::to_value(session.decide(&input(state)).unwrap()).unwrap();
        assert_eq!(&decision, expected);
    }
    let stats = session.prefix_cache_stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (1, 2, 1));

    // The pinned base type must agree with config.json before any tensor loads.
    let mut qwen = fixture.base.clone();
    qwen.model_type = "qwen3".into();
    assert!(load(&qwen)
        .unwrap()
        .check_checkpoint()
        .unwrap_err()
        .0
        .contains("pinned base type"));
    let mut unknown = fixture.base.clone();
    unknown.model_type = "gpt2".into();
    assert!(load(&unknown)
        .err()
        .unwrap()
        .0
        .contains("Qwen3, Llama, or Gemma4"));
}

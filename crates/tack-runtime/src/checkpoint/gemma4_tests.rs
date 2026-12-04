//! Gemma 4 text decoder on a tiny deterministic model: an independent reference forward
//! pass, F32 and quantized parity, sliding and global attention, key-value sharing, PLE,
//! softcapping, static-prefix reuse, release loading, and fail-closed header, tensor, and
//! config checks. No model download is needed.
use super::prefix_tests::{
    artifact, assert_prefix_parity, bits, max_probability_delta, release_with, requests, score,
};
use super::*;
use crate::quantized_gemma4::{self as gemma4, model::Gemma4Model, LayerPart, Part};
use crate::test_support::{self, GEMMA4_CONFIG as CONFIG};
use crate::InputFormat;
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use std::collections::HashMap;

const Q8: &str = "gguf-q8_0-v1";
const Q4: &str = "gguf-q4_k_m-v1";

/// Tensors of the multimodal checkpoint that the text decoder must never read.
const TOWERS: [&str; 4] = [
    "model.vision_tower.encoder.layers.0.weight",
    "model.audio_tower.encoder.layers.0.weight",
    "model.embed_vision.embedding_projection.weight",
    "model.embed_audio.embedding_projection.weight",
];

type Weights = Vec<(Part, Vec<f32>)>;

fn shape_of(config: &str) -> Gemma4Shape {
    Gemma4Shape::from_config(config.as_bytes()).unwrap()
}

/// Deterministic text weights. Norm weights vary around one so that every norm matters,
/// and each layer has its own output scale.
fn weights(shape: &Gemma4Shape) -> Weights {
    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut values = |count: usize, scale: f32, center: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                center + ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    };
    gemma4::parts(shape)
        .into_iter()
        .map(|part| {
            let dims = part.dims(shape);
            let count: usize = dims.iter().product();
            let data = match (part, dims.as_slice()) {
                (Part::Layer(_, LayerPart::Scale), _) => values(1, 0.5, 0.75),
                (_, [_]) => values(count, 0.5, 1.0),
                (Part::Embed | Part::PleEmbed, _) => values(count, 2.0, 0.0),
                (_, [_, cols]) => values(count, 2.0 / (*cols as f32).sqrt(), 0.0),
                _ => unreachable!("Gemma4 tensors have one or two dimensions"),
            };
            (part, data)
        })
        .collect()
}

fn tensor_map(shape: &Gemma4Shape, weights: &Weights) -> HashMap<String, Tensor> {
    let mut tensors: HashMap<_, _> = weights
        .iter()
        .map(|(part, data)| {
            let tensor = Tensor::from_vec(data.clone(), part.dims(shape), &Device::Cpu).unwrap();
            (part.hf_name(), tensor)
        })
        .collect();
    for name in TOWERS {
        tensors.insert(
            name.into(),
            Tensor::ones((3, 5), DType::F32, &Device::Cpu).unwrap(),
        );
    }
    tensors
}

fn f32_decoder(config: &str, weights: &Weights) -> Gemma4Model {
    let shape = shape_of(config);
    let builder = VarBuilder::from_tensors(tensor_map(&shape, weights), DType::F32, &Device::Cpu);
    Gemma4Model::from_varbuilder(&shape, builder, &Device::Cpu).unwrap()
}

fn f32_model() -> Model {
    let decoder = f32_decoder(CONFIG, &weights(&shape_of(CONFIG)));
    let layout = decoder.kv_layout();
    Model::Gemma4(Box::new(decoder), Device::Cpu, layout)
}

fn metadata(shape: &Gemma4Shape, file_type: u32) -> Vec<(String, gguf_file::Value)> {
    use gguf_file::Value;
    let u = |value: usize| Value::U32(value as u32);
    let mut out = vec![
        (
            "general.architecture".to_string(),
            Value::String("gemma4".into()),
        ),
        ("general.file_type".into(), Value::U32(file_type)),
    ];
    for (key, value) in [
        ("block_count", u(shape.layers)),
        ("context_length", u(shape.context)),
        ("embedding_length", u(shape.hidden)),
        (
            "feed_forward_length",
            Value::Array(
                (0..shape.layers)
                    .map(|layer| Value::I32(shape.intermediate_at(layer) as i32))
                    .collect(),
            ),
        ),
        ("attention.head_count", u(shape.heads)),
        ("attention.head_count_kv", u(shape.kv_heads)),
        ("attention.key_length", u(shape.global_head_dim)),
        ("attention.value_length", u(shape.global_head_dim)),
        ("attention.key_length_swa", u(shape.head_dim)),
        ("attention.value_length_swa", u(shape.head_dim)),
        ("rope.dimension_count", u(shape.global_head_dim)),
        ("rope.dimension_count_swa", u(shape.head_dim)),
        ("rope.freq_base", Value::F32(shape.rope_theta as f32)),
        (
            "rope.freq_base_swa",
            Value::F32(shape.rope_local_theta as f32),
        ),
        (
            "attention.layer_norm_rms_epsilon",
            Value::F32(shape.rms_norm_eps as f32),
        ),
        ("attention.sliding_window", u(shape.sliding_window)),
        (
            "attention.sliding_window_pattern",
            Value::Array(shape.sliding.iter().map(|s| Value::Bool(*s)).collect()),
        ),
        ("attention.shared_kv_layers", u(shape.kv_shared)),
        ("embedding_length_per_layer_input", u(shape.ple_dim)),
        ("final_logit_softcapping", Value::F32(shape.softcap as f32)),
    ] {
        out.push((format!("gemma4.{key}"), value));
    }
    out
}

/// A GGUF of the weights. `dtype` picks the type of each matrix by name and row length;
/// vectors stay F32, and `per_layer_model_proj` stays F32 as llama-quantize leaves it.
fn write_gguf(
    weights: &Weights,
    file_type: u32,
    freqs: Vec<f32>,
    dtype: impl Fn(&str, usize) -> GgmlDType,
) -> Vec<u8> {
    let shape = shape_of(CONFIG);
    let mut tensors: Vec<(String, QTensor)> = weights
        .iter()
        .map(|(part, data)| {
            let name = part.gguf_name();
            let dims = part.dims(&shape);
            let kind = match dims.as_slice() {
                [_, _] if *part == Part::PleProj => GgmlDType::F32,
                [_, cols] => dtype(&name, *cols),
                _ => GgmlDType::F32,
            };
            let tensor = Tensor::from_vec(data.clone(), dims, &Device::Cpu).unwrap();
            (name, QTensor::quantize(&tensor, kind).unwrap())
        })
        .collect();
    let count = freqs.len();
    let freqs = Tensor::from_vec(freqs, count, &Device::Cpu).unwrap();
    tensors.push((
        gemma4::ROPE_FREQS.into(),
        QTensor::quantize(&freqs, GgmlDType::F32).unwrap(),
    ));
    let metadata = metadata(&shape, file_type);
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut cursor = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut cursor, &metadata, &tensors).unwrap();
    cursor.into_inner()
}

fn q8_gguf() -> Vec<u8> {
    let shape = shape_of(CONFIG);
    write_gguf(&weights(&shape), 7, gemma4::rope_freqs(&shape), |_, _| {
        GgmlDType::Q8_0
    })
}

/// The types llama-quantize writes for Q4_K_M: a K type for rows of whole 256-value
/// blocks, and otherwise the fallback of the K type it wanted.
fn q4_k_m_gguf() -> Vec<u8> {
    let shape = shape_of(CONFIG);
    write_gguf(
        &weights(&shape),
        15,
        gemma4::rope_freqs(&shape),
        |name, cols| {
            let more_bits = name == "token_embd.weight" || name.ends_with("attn_v.weight");
            match (cols.is_multiple_of(256), more_bits) {
                (true, true) => GgmlDType::Q6K,
                (true, false) => GgmlDType::Q4K,
                (false, true) => GgmlDType::Q8_0,
                (false, false) => GgmlDType::Q5_0,
            }
        },
    )
}

fn load(bytes: Vec<u8>, format: &str) -> Result<Gemma4Model, String> {
    let (weights, _) =
        crate::quantized::backend::load_bytes(bytes, CONFIG.as_bytes(), format, &Device::Cpu)
            .map_err(|failure| failure.0)?;
    match weights {
        crate::quantized::backend::Weights::Gemma4(model) => Ok(*model),
        _ => Err("not a Gemma4 model".into()),
    }
}

fn quantized(bytes: Vec<u8>, format: &str) -> Model {
    let (weights, layout) =
        crate::quantized::backend::load_bytes(bytes, CONFIG.as_bytes(), format, &Device::Cpu)
            .unwrap();
    assert!(matches!(
        weights,
        crate::quantized::backend::Weights::Gemma4(_)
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

/// The fixture config with root and text_config keys replaced; a null removes the key.
fn config_with(root: serde_json::Value, text: serde_json::Value) -> String {
    let mut config: serde_json::Value = serde_json::from_str(CONFIG).unwrap();
    let edit = |target: &mut serde_json::Value, changes: &serde_json::Value| {
        let target = target.as_object_mut().unwrap();
        for (key, value) in changes.as_object().unwrap() {
            if value.is_null() {
                target.remove(key);
            } else {
                target.insert(key.clone(), value.clone());
            }
        }
    };
    edit(&mut config["text_config"], &text);
    edit(&mut config, &root);
    config.to_string()
}

fn text_with(text: serde_json::Value) -> String {
    config_with(serde_json::json!({}), text)
}

// ---------------------------------------------------------------------------------------
// An independent reference: one position at a time, plain loops in f64 accumulation.
// ---------------------------------------------------------------------------------------

/// Deliberate departures from the Gemma 4 forward pass. Each must change the logits.
#[derive(Clone, Copy)]
struct Variant {
    window: Option<usize>,
    shared_sliding_source: Option<usize>,
    ple_rows: bool,
    global_rotated: Option<usize>,
    softcap: bool,
}

const EXACT: Variant = Variant {
    window: None,
    shared_sliding_source: None,
    ple_rows: true,
    global_rotated: None,
    softcap: true,
};

fn ref_rms(x: &[f32], weight: Option<&[f32]>, eps: f64) -> Vec<f32> {
    let mean = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
    let inverse = 1.0 / (mean + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (*v as f64 * inverse * weight.map_or(1.0, |w| w[i] as f64)) as f32)
        .collect()
}

fn ref_matvec(matrix: &[f32], rows: usize, x: &[f32]) -> Vec<f32> {
    let cols = x.len();
    assert_eq!(matrix.len(), rows * cols);
    (0..rows)
        .map(|row| {
            matrix[row * cols..(row + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32
        })
        .collect()
}

fn ref_gelu(x: f32) -> f32 {
    let x = x as f64;
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3));
    (0.5 * x * (1.0 + inner.tanh())) as f32
}

/// NeoX rotation of the first `rotated` pairs (i, i + dim/2); other pairs keep their values.
fn ref_rope(x: &mut [f32], position: usize, theta: f64, rotated: usize) {
    let half = x.len() / 2;
    for pair in 0..rotated {
        let angle = position as f64 * theta.powf(-2.0 * pair as f64 / x.len() as f64);
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (x[pair] as f64, x[pair + half] as f64);
        x[pair] = (a * cos - b * sin) as f32;
        x[pair + half] = (a * sin + b * cos) as f32;
    }
}

type Heads = Vec<Vec<f32>>;

fn reference(shape: &Gemma4Shape, weights: &Weights, ids: &[u32], variant: Variant) -> Vec<f32> {
    let w = |part: Part| -> &[f32] { &weights.iter().find(|(p, _)| *p == part).unwrap().1 };
    let (hidden, ple, layers) = (shape.hidden, shape.ple_dim, shape.layers);
    let eps = shape.rms_norm_eps;
    let window = variant.window.unwrap_or(shape.sliding_window);
    // Per owning layer and position: (keys by head, values by head).
    let mut cache: Vec<Vec<(Heads, Heads)>> = vec![Vec::new(); layers];
    let mut logits = Vec::new();
    for (position, &id) in ids.iter().enumerate() {
        let id = id as usize;
        let mut x: Vec<f32> = w(Part::Embed)[id * hidden..(id + 1) * hidden]
            .iter()
            .map(|v| v * (hidden as f32).sqrt())
            .collect();
        let all = layers * ple;
        let rows = &w(Part::PleEmbed)[id * all..(id + 1) * all];
        let projected = ref_matvec(w(Part::PleProj), all, &x);
        let per_layer: Vec<Vec<f32>> = (0..layers)
            .map(|layer| {
                let slice: Vec<f32> = projected[layer * ple..(layer + 1) * ple]
                    .iter()
                    .map(|v| v / (hidden as f32).sqrt())
                    .collect();
                let normed = ref_rms(&slice, Some(w(Part::PleNorm)), eps);
                normed
                    .iter()
                    .zip(&rows[layer * ple..(layer + 1) * ple])
                    .map(|(a, r)| {
                        let row = if variant.ple_rows {
                            r * (ple as f32).sqrt()
                        } else {
                            0.0
                        };
                        (a + row) * std::f32::consts::FRAC_1_SQRT_2
                    })
                    .collect()
            })
            .collect();
        for layer in 0..layers {
            let part = |p: LayerPart| w(Part::Layer(layer, p));
            let dim = shape.head_dim_at(layer);
            let sliding = shape.sliding[layer];
            let (theta, rotated) = if sliding {
                (shape.rope_local_theta, dim / 2)
            } else {
                (
                    shape.rope_theta,
                    variant.global_rotated.unwrap_or(shape.rotated_pairs()),
                )
            };
            let heads_of = |flat: &[f32], count: usize, norm: Option<&[f32]>, rope: bool| {
                (0..count)
                    .map(|head| {
                        let mut v = ref_rms(&flat[head * dim..(head + 1) * dim], norm, eps);
                        if rope {
                            ref_rope(&mut v, position, theta, rotated);
                        }
                        v
                    })
                    .collect::<Heads>()
            };
            let h = ref_rms(&x, Some(part(LayerPart::AttnNorm)), eps);
            let q = heads_of(
                &ref_matvec(part(LayerPart::Q), shape.heads * dim, &h),
                shape.heads,
                Some(part(LayerPart::QNorm)),
                true,
            );
            if shape.has_kv(layer) {
                let k = heads_of(
                    &ref_matvec(part(LayerPart::K), shape.kv_heads * dim, &h),
                    shape.kv_heads,
                    Some(part(LayerPart::KNorm)),
                    true,
                );
                let v = heads_of(
                    &ref_matvec(part(LayerPart::V), shape.kv_heads * dim, &h),
                    shape.kv_heads,
                    None,
                    false,
                );
                cache[layer].push((k, v));
            }
            let source = match variant.shared_sliding_source {
                Some(source) if sliding && !shape.has_kv(layer) => source,
                _ => shape.kv_source(layer),
            };
            let groups = shape.heads / shape.kv_heads;
            let mut attended = Vec::with_capacity(shape.heads * dim);
            for (head, query) in q.iter().enumerate() {
                let kv = head / groups;
                let scores: Vec<f64> = (0..=position)
                    .map(|key| {
                        if sliding && position - key >= window {
                            f64::NEG_INFINITY
                        } else {
                            query
                                .iter()
                                .zip(&cache[source][key].0[kv])
                                .map(|(a, b)| *a as f64 * *b as f64)
                                .sum()
                        }
                    })
                    .collect();
                let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exp: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = exp.iter().sum();
                for d in 0..dim {
                    let value: f64 = exp
                        .iter()
                        .enumerate()
                        .map(|(key, e)| e / total * cache[source][key].1[kv][d] as f64)
                        .sum();
                    attended.push(value as f32);
                }
            }
            let out = ref_matvec(part(LayerPart::O), hidden, &attended);
            let out = ref_rms(&out, Some(part(LayerPart::PostAttnNorm)), eps);
            x.iter_mut().zip(&out).for_each(|(a, b)| *a += b);

            let h = ref_rms(&x, Some(part(LayerPart::FfnNorm)), eps);
            let inter = shape.intermediate_at(layer);
            let gate = ref_matvec(part(LayerPart::Gate), inter, &h);
            let up = ref_matvec(part(LayerPart::Up), inter, &h);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| ref_gelu(*g) * u)
                .collect();
            let down = ref_matvec(part(LayerPart::Down), hidden, &act);
            let down = ref_rms(&down, Some(part(LayerPart::PostFfwNorm)), eps);
            x.iter_mut().zip(&down).for_each(|(a, b)| *a += b);

            let gate = ref_matvec(part(LayerPart::InpGate), ple, &x);
            let gated: Vec<f32> = gate
                .iter()
                .zip(&per_layer[layer])
                .map(|(g, p)| ref_gelu(*g) * p)
                .collect();
            let embedded = ref_matvec(part(LayerPart::Proj), hidden, &gated);
            let embedded = ref_rms(&embedded, Some(part(LayerPart::PostNorm)), eps);
            let scale = part(LayerPart::Scale)[0];
            x.iter_mut()
                .zip(&embedded)
                .for_each(|(a, b)| *a = (*a + b) * scale);
        }
        if position + 1 == ids.len() {
            let normed = ref_rms(&x, Some(w(Part::Norm)), eps);
            let cap = shape.softcap;
            logits = ref_matvec(w(Part::Embed), shape.vocab, &normed)
                .into_iter()
                .map(|l| {
                    if variant.softcap {
                        ((l as f64 / cap).tanh() * cap) as f32
                    } else {
                        l
                    }
                })
                .collect();
        }
    }
    logits
}

fn run(model: &mut Gemma4Model, ids: &[u32], offset: usize) -> Vec<f32> {
    let input = Tensor::from_slice(ids, (1, ids.len()), &Device::Cpu).unwrap();
    model
        .forward(&input, offset)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Twenty tokens: longer than the eight-token window, inside the 56-token vocabulary.
fn ids() -> Vec<u32> {
    (0..20u32).map(|i| (i * 7 + 3) % 56).collect()
}

fn worst_delta(a: &[ScoredQuestion], b: &[ScoredQuestion]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.labels.iter().zip(&y.labels))
        .map(|(p, q)| (p.probability - q.probability).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------------------

#[test]
fn gemma4_shape_follows_the_layer_types_and_sharing_rule() {
    let shape = shape_of(CONFIG);
    assert_eq!(shape.first_shared(), 3);
    assert_eq!(
        (0..5).map(|l| shape.kv_source(l)).collect::<Vec<_>>(),
        vec![0, 1, 2, 1, 2]
    );
    assert_eq!(
        (0..5).map(|l| shape.head_dim_at(l)).collect::<Vec<_>>(),
        vec![16, 16, 32, 16, 32]
    );
    assert_eq!(
        (0..5).map(|l| shape.intermediate_at(l)).collect::<Vec<_>>(),
        vec![256, 256, 256, 512, 512]
    );
    assert_eq!(shape.rotated_pairs(), 4);
    assert_eq!(
        gemma4::rope_freqs(&shape),
        [vec![1.0; 4], vec![gemma4::UNROTATED_FREQ_FACTOR; 12]].concat()
    );
    // Two sliding and one global owning layer: 2 kv heads x (k + v) x dim x 4 bytes.
    assert_eq!(shape.kv_bytes_per_token(), 256 + 256 + 512);
    // Shared layers carry no key, value, or key-norm tensor.
    let names: Vec<_> = gemma4::parts(&shape)
        .into_iter()
        .map(|p| p.gguf_name())
        .collect();
    assert_eq!(names.len(), 5 + 17 * 3 + 14 * 2);
    for layer in 3..5 {
        for suffix in ["attn_k", "attn_v", "attn_k_norm"] {
            assert!(!names.contains(&format!("blk.{layer}.{suffix}.weight")));
        }
    }
    assert!(names.contains(&"blk.2.attn_k_norm.weight".to_string()));
    assert_eq!(
        Part::Layer(4, LayerPart::Scale).hf_name(),
        "model.language_model.layers.4.layer_scalar"
    );
    // Without sharing every layer owns a cache and the MLP keeps its width.
    let plain = shape_of(&text_with(
        serde_json::json!({"num_kv_shared_layers": 0, "use_double_wide_mlp": false}),
    ));
    assert_eq!(
        (0..5).map(|l| plain.kv_source(l)).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    assert!((0..5).all(|l| plain.intermediate_at(l) == 256));
}

#[test]
fn f32_gemma4_matches_an_independent_reference_forward_pass() {
    let shape = shape_of(CONFIG);
    let weights = weights(&shape);
    let ids = ids();
    let expected = reference(&shape, &weights, &ids, EXACT);
    let mut model = f32_decoder(CONFIG, &weights);
    let one_shot = run(&mut model, &ids, 0);
    let close = max_diff(&one_shot, &expected);
    let spread = expected.iter().cloned().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(spread > 1.0, "logits are degenerate: {spread}");
    assert!(close < 1e-3, "candle differs from the reference by {close}");

    // Segmented prefill, with a chunk boundary inside and across the window, agrees.
    for cuts in [vec![11], vec![3, 15], vec![1, 2, 9, 10, 19]] {
        model.reset();
        let mut start = 0;
        let mut last = Vec::new();
        for end in cuts.iter().copied().chain([ids.len()]) {
            last = run(&mut model, &ids[start..end], start);
            start = end;
        }
        let delta = max_diff(&last, &one_shot);
        assert!(delta < 1e-4, "segments {cuts:?} differ by {delta}");
    }
    // The offset must equal the cached length.
    model.reset();
    let input = Tensor::from_slice(&ids[..4], (1, 4), &Device::Cpu).unwrap();
    assert!(model.forward(&input, 1).is_err());
    let empty = Tensor::from_slice(&[0u32; 0], (1, 0), &Device::Cpu).unwrap();
    assert!(model.forward(&empty, 0).is_err());

    // A clone shares weights and cache, but appending to one never changes the other.
    model.reset();
    run(&mut model, &ids[..10], 0);
    let mut branch = model.clone();
    let left = run(&mut model, &ids[10..], 10);
    let right = run(&mut branch, &ids[10..], 10);
    assert_eq!(left, right);

    // Each Gemma 4 feature is live: departing from it moves the logits well past the
    // candle-to-reference error, so the decoder follows the exact rule.
    for (label, variant) in [
        (
            "sliding window",
            Variant {
                window: Some(64),
                ..EXACT
            },
        ),
        (
            "shared sliding cache source",
            Variant {
                shared_sliding_source: Some(0),
                ..EXACT
            },
        ),
        (
            "per-layer token rows",
            Variant {
                ple_rows: false,
                ..EXACT
            },
        ),
        (
            "proportional RoPE",
            Variant {
                global_rotated: Some(shape.global_head_dim / 2),
                ..EXACT
            },
        ),
        (
            "final softcap",
            Variant {
                softcap: false,
                ..EXACT
            },
        ),
    ] {
        let departed = max_diff(&reference(&shape, &weights, &ids, variant), &expected);
        assert!(
            departed > 1e-2 && departed > 20.0 * close,
            "{label} has no effect: {departed} vs {close}"
        );
    }

    // Layer scales multiply the residual stream.
    let mut scaled = weights.clone();
    for (part, data) in &mut scaled {
        if *part == Part::Layer(1, LayerPart::Scale) {
            data[0] *= 2.0;
        }
    }
    let moved = run(&mut f32_decoder(CONFIG, &scaled), &ids, 0);
    assert!(max_diff(&moved, &one_shot) > 1e-2);
    assert!(max_diff(&moved, &reference(&shape, &scaled, &ids, EXACT)) < 1e-3);
}

#[test]
fn gemma4_softcap_bounds_logits_and_matches_the_reference() {
    let tight = text_with(serde_json::json!({"final_logit_softcapping": 2.0}));
    let shape = shape_of(&tight);
    let weights = weights(&shape);
    let ids = ids();
    let capped = run(&mut f32_decoder(&tight, &weights), &ids, 0);
    assert!(capped.iter().all(|l| l.abs() <= 2.0));
    assert!(max_diff(&capped, &reference(&shape, &weights, &ids, EXACT)) < 1e-4);
    let loose = run(&mut f32_decoder(CONFIG, &weights), &ids, 0);
    assert!(loose.iter().any(|l| l.abs() > 4.0));
}

#[test]
fn gemma4_gguf_metadata_and_layout_bind_to_config() {
    let bytes = q8_gguf();
    let layout = validate(&read(&bytes), bytes.len(), CONFIG, Q8).unwrap();
    assert_eq!(layout.bytes_per_token, 1024);
    assert_eq!((layout.fixed_bytes, layout.mask_bytes), (0, 0));
    let content = read(&bytes);
    assert_eq!(content.tensor_infos.len(), 5 + 17 * 3 + 14 * 2 + 1);
    assert_eq!(
        content.tensor_infos["per_layer_model_proj.weight"].ggml_dtype,
        GgmlDType::F32
    );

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
    let bools = |values: &[bool]| Value::Array(values.iter().map(|v| Value::Bool(*v)).collect());
    let ints = |values: &[i32]| Value::Array(values.iter().map(|v| Value::I32(*v)).collect());
    for (key, value, message) in [
        (
            "general.architecture",
            Value::String("gemma3".into()),
            "architecture must be gemma4",
        ),
        (
            "general.architecture",
            Value::String("llama".into()),
            "architecture must be gemma4",
        ),
        ("general.file_type", Value::U32(15), "file type"),
        ("gemma4.block_count", Value::U32(4), "gemma4.block_count"),
        ("gemma4.block_count", Value::U64(5), "gemma4.block_count"),
        (
            "gemma4.context_length",
            Value::U32(2048),
            "gemma4.context_length",
        ),
        (
            "gemma4.embedding_length",
            Value::U32(128),
            "gemma4.embedding_length",
        ),
        (
            "gemma4.attention.head_count",
            Value::U32(8),
            "gemma4.attention.head_count ",
        ),
        (
            "gemma4.attention.head_count_kv",
            Value::U32(4),
            "head_count_kv",
        ),
        (
            "gemma4.attention.key_length",
            Value::U32(16),
            "gemma4.attention.key_length ",
        ),
        (
            "gemma4.attention.value_length",
            Value::U32(16),
            "gemma4.attention.value_length ",
        ),
        (
            "gemma4.attention.key_length_swa",
            Value::U32(32),
            "key_length_swa",
        ),
        (
            "gemma4.attention.value_length_swa",
            Value::U32(32),
            "value_length_swa",
        ),
        (
            "gemma4.rope.dimension_count",
            Value::U32(8),
            "gemma4.rope.dimension_count ",
        ),
        (
            "gemma4.rope.dimension_count_swa",
            Value::U32(32),
            "dimension_count_swa",
        ),
        (
            "gemma4.attention.sliding_window",
            Value::U32(512),
            "sliding_window ",
        ),
        (
            "gemma4.attention.shared_kv_layers",
            Value::U32(0),
            "shared_kv_layers",
        ),
        (
            "gemma4.embedding_length_per_layer_input",
            Value::U32(256),
            "per_layer_input",
        ),
        (
            "gemma4.rope.freq_base",
            Value::F32(10000.0),
            "gemma4.rope.freq_base ",
        ),
        (
            "gemma4.rope.freq_base",
            Value::F64(1e6),
            "gemma4.rope.freq_base ",
        ),
        (
            "gemma4.rope.freq_base_swa",
            Value::F32(1e6),
            "freq_base_swa",
        ),
        (
            "gemma4.attention.layer_norm_rms_epsilon",
            Value::F32(1e-5),
            "epsilon",
        ),
        (
            "gemma4.final_logit_softcapping",
            Value::F32(50.0),
            "softcapping",
        ),
        // The feed-forward width doubles in the shared layers.
        (
            "gemma4.feed_forward_length",
            Value::U32(256),
            "feed_forward_length",
        ),
        (
            "gemma4.feed_forward_length",
            ints(&[256, 256, 256, 256, 256]),
            "feed_forward_length",
        ),
        (
            "gemma4.feed_forward_length",
            ints(&[256, 256, 256, 512]),
            "feed_forward_length",
        ),
        (
            "gemma4.feed_forward_length",
            ints(&[256, 256, 256, 512, -1]),
            "feed_forward_length",
        ),
        (
            "gemma4.attention.sliding_window_pattern",
            bools(&[true, true, true, true, false]),
            "sliding_window_pattern",
        ),
        (
            "gemma4.attention.sliding_window_pattern",
            ints(&[1, 1, 0, 1, 0]),
            "sliding_window_pattern",
        ),
        ("gemma4.vocab_size", Value::U32(128), "gemma4.vocab_size"),
        ("gemma4.expert_count", Value::U32(2), "gemma4.expert_count"),
        (
            "gemma4.expert_used_count",
            Value::U32(1),
            "gemma4.expert_used_count",
        ),
        (
            "gemma4.rope.scaling.type",
            Value::String("yarn".into()),
            "rope.scaling",
        ),
    ] {
        let found = failure(&set(key, value));
        assert!(found.contains(message), "{key}: {found}");
    }
    for key in [
        "general.architecture",
        "general.file_type",
        "gemma4.block_count",
        "gemma4.context_length",
        "gemma4.embedding_length",
        "gemma4.feed_forward_length",
        "gemma4.attention.head_count",
        "gemma4.attention.head_count_kv",
        "gemma4.attention.key_length",
        "gemma4.attention.value_length",
        "gemma4.attention.key_length_swa",
        "gemma4.attention.value_length_swa",
        "gemma4.rope.dimension_count",
        "gemma4.rope.dimension_count_swa",
        "gemma4.rope.freq_base",
        "gemma4.rope.freq_base_swa",
        "gemma4.attention.layer_norm_rms_epsilon",
        "gemma4.attention.sliding_window",
        "gemma4.attention.sliding_window_pattern",
        "gemma4.attention.shared_kv_layers",
        "gemma4.embedding_length_per_layer_input",
        "gemma4.final_logit_softcapping",
    ] {
        let found = failure(&|content| {
            content.metadata.remove(key);
        });
        assert!(
            found.contains(key.trim_start_matches("general.")) || found.contains("file type"),
            "{key}: {found}"
        );
    }
    // Correct optional keys and a U32 width array are accepted.
    let mut content = read(&bytes);
    for (key, value) in [
        ("gemma4.vocab_size", Value::U32(64)),
        ("gemma4.expert_count", Value::U32(0)),
        ("gemma4.expert_used_count", Value::U32(0)),
        (
            "gemma4.feed_forward_length",
            Value::Array([256u32, 256, 256, 512, 512].map(Value::U32).to_vec()),
        ),
    ] {
        content.metadata.insert(key.into(), value);
    }
    validate(&content, bytes.len(), CONFIG, Q8).unwrap();
    // One scalar width is accepted when every layer agrees.
    let narrow = text_with(serde_json::json!({"use_double_wide_mlp": false}));
    let mut content = read(&bytes);
    content
        .metadata
        .insert("gemma4.feed_forward_length".into(), Value::U32(256));
    let found = validate(&content, bytes.len(), &narrow, Q8).unwrap_err().0;
    // The width is accepted; the tensor shapes of the double-wide file then differ.
    assert!(found.contains("shape differs"), "{found}");
}

#[test]
fn gemma4_gguf_tensors_fail_closed() {
    let bytes = q8_gguf();
    let failure = |edit: &dyn Fn(&mut gguf_file::Content)| {
        let mut content = read(&bytes);
        edit(&mut content);
        validate(&content, bytes.len(), CONFIG, Q8).unwrap_err().0
    };
    // Keys and values of a shared layer, an output head for a tied model, a vision
    // tensor, and an extra layer are all outside the layout llama.cpp loads.
    for (name, dtype, shape) in [
        ("blk.3.attn_k.weight", GgmlDType::Q8_0, vec![32, 64]),
        ("blk.4.attn_v.weight", GgmlDType::Q8_0, vec![64, 64]),
        ("blk.3.attn_k_norm.weight", GgmlDType::F32, vec![16]),
        ("output.weight", GgmlDType::Q8_0, vec![64, 64]),
        ("v.patch_embd.weight", GgmlDType::Q8_0, vec![64, 64]),
        ("blk.5.attn_q.weight", GgmlDType::Q8_0, vec![64, 64]),
    ] {
        let found = failure(&|content| {
            content.tensor_infos.insert(
                name.into(),
                gguf_file::TensorInfo {
                    ggml_dtype: dtype,
                    shape: shape.clone().into(),
                    offset: 0,
                },
            );
        });
        assert!(
            found.contains("differ from the Gemma4 layout"),
            "{name}: {found}"
        );
    }
    for name in [
        "rope_freqs.weight",
        "blk.2.attn_k_norm.weight",
        "blk.4.layer_output_scale.weight",
        "per_layer_token_embd.weight",
    ] {
        let found = failure(&|content| {
            content.tensor_infos.remove(name);
        });
        assert!(found.contains("tensor names"), "{name}: {found}");
    }
    for (name, shape) in [
        ("blk.2.attn_q.weight", vec![64, 64]),
        ("blk.0.attn_q.weight", vec![128, 64]),
        ("blk.4.ffn_up.weight", vec![256, 64]),
        ("blk.1.ffn_down.weight", vec![64, 512]),
        ("blk.2.attn_k_norm.weight", vec![16]),
        ("per_layer_token_embd.weight", vec![64, 64]),
        ("per_layer_model_proj.weight", vec![64, 320]),
        ("rope_freqs.weight", vec![8]),
        ("blk.0.layer_output_scale.weight", vec![1, 1]),
    ] {
        let found = failure(&|content| {
            content.tensor_infos.get_mut(name).unwrap().shape = shape.clone().into()
        });
        assert!(
            found.contains(&format!("{name} shape differs")),
            "{name}: {found}"
        );
    }
    for (name, dtype) in [
        ("per_layer_model_proj.weight", GgmlDType::Q8_0),
        ("blk.0.layer_output_scale.weight", GgmlDType::F16),
        ("rope_freqs.weight", GgmlDType::F16),
        ("blk.0.attn_q.weight", GgmlDType::F32),
        ("per_layer_token_embd.weight", GgmlDType::Q5_0),
    ] {
        let found =
            failure(&|content| content.tensor_infos.get_mut(name).unwrap().ggml_dtype = dtype);
        assert!(found.contains("dtype differs"), "{name}: {found}");
    }
    assert!(validate(&read(&bytes), bytes.len() - 1, CONFIG, Q8)
        .unwrap_err()
        .0
        .contains("outside the file"));
    assert!(load(bytes[..bytes.len() - 1].to_vec(), Q8).is_err());

    // Tensor values the header cannot express are checked when the tensors load.
    let shape = shape_of(CONFIG);
    let base = weights(&shape);
    let q8 = |_: &str, _: usize| GgmlDType::Q8_0;
    let mut freqs = gemma4::rope_freqs(&shape);
    freqs[4] = 1.0;
    let found = load(write_gguf(&base, 7, freqs, q8), Q8).err().unwrap();
    assert!(found.contains("rope_freqs.weight differs"), "{found}");
    let found = load(write_gguf(&base, 7, vec![1.0; 16], q8), Q8)
        .err()
        .unwrap();
    assert!(found.contains("rope_freqs.weight differs"), "{found}");
    for bad in [f32::NAN, f32::INFINITY] {
        let mut broken = base.clone();
        for (part, data) in &mut broken {
            if *part == Part::Layer(3, LayerPart::Scale) {
                data[0] = bad;
            }
        }
        let found = load(write_gguf(&broken, 7, gemma4::rope_freqs(&shape), q8), Q8)
            .err()
            .unwrap();
        assert!(found.contains("layer scale is not finite"), "{found}");
    }
    load(q8_gguf(), Q8).unwrap();
}

#[test]
fn gemma4_config_fails_closed() {
    let bytes = q8_gguf();
    let failure = |config: &str| {
        validate(&read(&bytes), bytes.len(), config, Q8)
            .unwrap_err()
            .0
    };
    use serde_json::json;
    for (root, text, message) in [
        (
            json!({"model_type": "gemma3"}),
            json!({}),
            "Qwen3, Llama, or Gemma4",
        ),
        (json!({"text_config": "none"}), json!({}), "text_config"),
        (
            json!({}),
            json!({"model_type": "gemma4"}),
            "text_config.model_type",
        ),
        (
            json!({"tie_word_embeddings": false}),
            json!({}),
            "tie_word_embeddings",
        ),
        (
            json!({}),
            json!({"tie_word_embeddings": false}),
            "tie_word_embeddings",
        ),
        (
            json!({}),
            json!({"tie_word_embeddings": null}),
            "tie_word_embeddings",
        ),
        (json!({}), json!({"num_hidden_layers": 4}), "layer_types"),
        (
            json!({}),
            json!({"num_hidden_layers": 0}),
            "num_hidden_layers",
        ),
        (
            json!({}),
            json!({"num_hidden_layers": 129}),
            "num_hidden_layers",
        ),
        (json!({}), json!({"hidden_size": 0}), "hidden_size"),
        (json!({}), json!({"hidden_size": 64.5}), "hidden_size"),
        (
            json!({}),
            json!({"intermediate_size": null}),
            "intermediate_size",
        ),
        (
            json!({}),
            json!({"num_key_value_heads": 3}),
            "num_key_value_heads",
        ),
        (json!({}), json!({"head_dim": 15}), "head_dim"),
        (json!({}), json!({"head_dim": 1024}), "head_dim"),
        (json!({}), json!({"global_head_dim": 33}), "global_head_dim"),
        (
            json!({}),
            json!({"global_head_dim": null}),
            "global_head_dim",
        ),
        (
            json!({}),
            json!({"hidden_size_per_layer_input": 0}),
            "hidden_size_per_layer_input",
        ),
        (
            json!({}),
            json!({"vocab_size_per_layer_input": 32}),
            "vocab_size_per_layer_input",
        ),
        (
            json!({}),
            json!({"vocab_size_per_layer_input": null}),
            "vocab_size_per_layer_input",
        ),
        (json!({}), json!({"sliding_window": 8192}), "sliding_window"),
        (json!({}), json!({"sliding_window": 0}), "sliding_window"),
        (
            json!({}),
            json!({"max_position_embeddings": null}),
            "max_position_embeddings",
        ),
        (
            json!({}),
            json!({"num_kv_shared_layers": 4}),
            "num_kv_shared_layers",
        ),
        (
            json!({}),
            json!({"num_kv_shared_layers": -1}),
            "num_kv_shared_layers",
        ),
        (
            json!({}),
            json!({"num_kv_shared_layers": null}),
            "num_kv_shared_layers",
        ),
        // llama.cpp and Hugging Face pick different shared sources for this order.
        (
            json!({}),
            json!({"layer_types": ["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"]}),
            "layer_types",
        ),
        (
            json!({}),
            json!({"layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "chunked_attention"]}),
            "layer_types",
        ),
        (
            json!({}),
            json!({"rope_parameters": null}),
            "rope_parameters",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}}}),
            "rope_parameters",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.25}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "rope_parameters.full_attention",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "rope_parameters.full_attention",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.2}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "partial_rotary_factor",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 1.5}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "partial_rotary_factor",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25, "factor": 8}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "rope_parameters.full_attention",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": -1, "partial_rotary_factor": 0.25}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}}),
            "rope_theta",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}, "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5}}}),
            "rope_parameters.sliding_attention.partial_rotary_factor",
        ),
        (
            json!({}),
            json!({"rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 0.25}, "sliding_attention": {"rope_type": "linear", "rope_theta": 1e4}}}),
            "rope_parameters.sliding_attention",
        ),
        (
            json!({}),
            json!({"hidden_activation": "gelu"}),
            "hidden_activation",
        ),
        (
            json!({}),
            json!({"use_double_wide_mlp": "yes"}),
            "use_double_wide_mlp",
        ),
        (json!({}), json!({"attention_bias": true}), "attention_bias"),
        (
            json!({}),
            json!({"attention_k_eq_v": true}),
            "attention_k_eq_v",
        ),
        (
            json!({}),
            json!({"enable_moe_block": true}),
            "enable_moe_block",
        ),
        (json!({}), json!({"num_experts": 8}), "num_experts"),
        (json!({}), json!({"top_k_experts": 2}), "top_k_experts"),
        (
            json!({}),
            json!({"expert_intermediate_size": 64}),
            "expert_intermediate_size",
        ),
        (
            json!({}),
            json!({"num_global_key_value_heads": 1}),
            "num_global_key_value_heads",
        ),
        (
            json!({}),
            json!({"use_bidirectional_attention": "vision"}),
            "use_bidirectional_attention",
        ),
        (
            json!({}),
            json!({"attn_logit_softcapping": 50.0}),
            "attn_logit_softcapping",
        ),
        (
            json!({}),
            json!({"rope_scaling": {"rope_type": "yarn"}}),
            "rope_scaling",
        ),
        (json!({}), json!({"rope_theta": 10000.0}), "rope_theta"),
        (
            json!({}),
            json!({"query_pre_attn_scalar": 256}),
            "query_pre_attn_scalar",
        ),
        (json!({}), json!({"rms_norm_eps": -1.0}), "rms_norm_eps"),
        (json!({}), json!({"rms_norm_eps": null}), "rms_norm_eps"),
        (
            json!({}),
            json!({"final_logit_softcapping": null}),
            "final_logit_softcapping",
        ),
        (
            json!({}),
            json!({"final_logit_softcapping": 0.0}),
            "final_logit_softcapping",
        ),
        // Values that parse but contradict the GGUF header or tensor shapes.
        (
            json!({}),
            json!({"max_position_embeddings": 8192}),
            "gemma4.context_length",
        ),
        (
            json!({}),
            json!({"sliding_window": 16}),
            "gemma4.attention.sliding_window",
        ),
        (
            json!({}),
            json!({"use_double_wide_mlp": false}),
            "feed_forward_length",
        ),
        (json!({}), json!({"rms_norm_eps": 1e-5}), "epsilon"),
        (
            json!({}),
            json!({"vocab_size": 128, "vocab_size_per_layer_input": 128}),
            "shape differs",
        ),
    ] {
        let config = config_with(root.clone(), text.clone());
        let found = failure(&config);
        assert!(found.contains(message), "{root} {text}: {found}");
    }
    // A duplicate key is ambiguous and never resolves to either value.
    let duplicate = CONFIG.replacen("\"head_dim\":16,", "\"head_dim\":16,\"head_dim\":8,", 1);
    assert_ne!(duplicate, CONFIG);
    assert!(failure(&duplicate).contains("invalid Gemma4 configuration"));
    assert!(validate(&read(&bytes), bytes.len(), "{", Q8).is_err());
    // A config without the optional keys and without the towers is accepted.
    let minimal = config_with(
        json!({"vision_config": null, "audio_config": null, "tie_word_embeddings": null, "architectures": null}),
        json!({"attention_bias": null, "attention_k_eq_v": null, "enable_moe_block": null, "num_global_key_value_heads": null, "use_bidirectional_attention": null}),
    );
    validate(&read(&bytes), bytes.len(), &minimal, Q8).unwrap();
}

#[test]
fn gemma4_q4_k_m_admits_only_the_quantizer_fallback_for_short_rows() {
    let bytes = q4_k_m_gguf();
    validate(&read(&bytes), bytes.len(), CONFIG, Q4).unwrap();
    let content = read(&bytes);
    let dtype = |name: &str| content.tensor_infos[name].ggml_dtype;
    assert_eq!(dtype("blk.0.ffn_down.weight"), GgmlDType::Q4K);
    assert_eq!(dtype("blk.4.ffn_down.weight"), GgmlDType::Q4K);
    assert_eq!(dtype("blk.0.attn_q.weight"), GgmlDType::Q5_0);
    assert_eq!(dtype("token_embd.weight"), GgmlDType::Q8_0);
    assert_eq!(dtype("per_layer_model_proj.weight"), GgmlDType::F32);
    let failure = |name: &str, dtype: GgmlDType| {
        let mut content = read(&bytes);
        content.tensor_infos.get_mut(name).unwrap().ggml_dtype = dtype;
        validate(&content, bytes.len(), CONFIG, Q4).unwrap_err().0
    };
    for (name, dtype) in [
        ("blk.0.attn_q.weight", GgmlDType::Q4K),
        ("token_embd.weight", GgmlDType::Q6K),
        ("blk.0.attn_q.weight", GgmlDType::Q4_0),
        ("blk.3.ffn_down.weight", GgmlDType::Q5_0),
        ("blk.1.ffn_down.weight", GgmlDType::Q8_0),
        ("blk.0.ffn_gate.weight", GgmlDType::F32),
        ("per_layer_model_proj.weight", GgmlDType::Q5_0),
    ] {
        let found = failure(name, dtype);
        assert!(found.contains("dtype differs"), "{name}: {found}");
    }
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
    assert!(validate(&read(&bytes), bytes.len(), CONFIG, Q8)
        .unwrap_err()
        .0
        .contains("file type"));

    let (local, _guard) = test_support::local("gemma4");
    let mut mixed = quantized(bytes, Q4);
    let mut q8 = quantized(q8_gguf(), Q8);
    for request in &requests() {
        let a = score(&local, &mut mixed, request, false, None);
        let b = score(&local, &mut q8, request, false, None);
        assert!(worst_delta(&a, &b) < 0.1);
    }
}

#[test]
fn quantized_gemma4_matches_f32_and_the_reference() {
    let shape = shape_of(CONFIG);
    let weights = weights(&shape);
    let ids = ids();
    let expected = reference(&shape, &weights, &ids, EXACT);
    let mut q8 = load(q8_gguf(), Q8).unwrap();
    let delta = max_diff(&run(&mut q8, &ids, 0), &expected);
    assert!(
        delta < 0.25,
        "Q8_0 logits differ from the reference by {delta}"
    );

    let (local, _guard) = test_support::local("gemma4");
    let mut reference_model = f32_model();
    let mut quantized_model = quantized(q8_gguf(), Q8);
    let mut close = 0.0f64;
    for request in &requests() {
        let a = score(&local, &mut reference_model, request, false, None);
        let b = score(&local, &mut quantized_model, request, false, None);
        close = close.max(max_probability_delta(&b, &a));
    }
    assert!(
        close < 0.01,
        "Q8_0 probabilities differ from F32 by {close}"
    );
}

#[test]
fn f32_gemma4_prefix_cache_is_exact_bounded_and_deterministic() {
    assert_prefix_parity(f32_model(), "gemma4", 1e-5);
}

#[test]
fn quantized_gemma4_prefix_cache_is_exact_bounded_and_deterministic() {
    assert_prefix_parity(quantized(q8_gguf(), Q8), "gemma4", 1e-4);
}

#[test]
fn gemma4_prompts_use_the_turn_markup_and_its_end_token() {
    let (mut local, _guard) = test_support::local("gemma4");
    assert_eq!(local.tokenizer.token_to_id("<turn|>"), Some(53));
    assert_eq!(crate::end_turn_token("gemma4"), "<turn|>");
    let request = test_support::request("temperature is 12", test_support::yes_no());
    for format in [InputFormat::V1, InputFormat::V2] {
        let (fresh, _guard) = test_support::local("gemma4");
        let local = fresh.with_input_format(format).unwrap();
        let prepared = local.prepare(&request).unwrap();
        let question = &prepared.questions[0];
        assert!(
            question.prompt.starts_with("<bos><|turn>system\n"),
            "{}",
            question.prompt
        );
        assert!(question
            .prompt
            .ends_with("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"));
        assert!(!question.prompt.contains("<|im_start|>"));
        assert!(!question.prompt.contains("<|im_end|>"));
        assert_eq!(question.token_ids[0], 51, "the prompt opens with <bos>");
        if format == InputFormat::V2 {
            let prefix = question.prefix_token_count.unwrap();
            assert!(prefix > 0 && prefix < question.token_ids.len());
        }
    }
    local
        .admit_scoring_inputs(std::slice::from_ref(&request), 1, 64)
        .unwrap();

    // The pinned EOS must name <turn|>, as a number or inside the Gemma 4 EOS list.
    for (eos, admitted) in [
        (serde_json::json!(53), true),
        (serde_json::json!([53]), true),
        (serde_json::json!([1, 106]), false),
        (serde_json::json!(1), false),
    ] {
        let config = config_with(
            serde_json::json!({"eos_token_id": eos}),
            serde_json::json!({}),
        );
        std::fs::write(local.folder.join("config.json"), &config).unwrap();
        local.pin.files.insert(
            "config.json".into(),
            test_support::pin(config.as_bytes(), "metadata"),
        );
        let result = local.admit_scoring_inputs(std::slice::from_ref(&request), 1, 64);
        assert_eq!(result.is_ok(), admitted, "{eos}");
        if !admitted {
            assert!(result.err().unwrap().0.contains("end-turn token differs"));
        }
    }
}

#[test]
fn quantized_gemma4_marker_scoring_reuses_prefixes_exactly() {
    let (local, _guard) = test_support::local("gemma4");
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
    assert_eq!(FORWARD_CALLS.with(|calls| calls.get()) - before, 4);
    let before = FORWARD_CALLS.with(|calls| calls.get());
    let hit = score(&local, &mut model, &request, true, Some(&mut cache));
    assert_eq!(FORWARD_CALLS.with(|calls| calls.get()) - before, 2);
    assert_eq!(bits(&hit), bits(&miss));
    assert!(max_probability_delta(&miss, &one_shot) <= 1e-4);
}

#[test]
fn f32_gemma4_checkpoint_loads_text_tensors_and_ignores_the_towers() {
    let (mut local, _guard) = test_support::local("gemma4");
    let shape = shape_of(CONFIG);
    let weights = weights(&shape);
    let path = local.folder.join("model.safetensors");
    candle_core::safetensors::save(&tensor_map(&shape, &weights), &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    local.pin.files.insert(
        "model.safetensors".into(),
        test_support::pin(&bytes, "weights"),
    );
    let summary = local.check_checkpoint().unwrap();
    assert!(summary.checkpoint_loaded);
    let mut loaded = local.load_checkpoint().unwrap();
    assert_eq!(loaded.kv_layout().unwrap().bytes_per_token, 1024);
    let mut direct = f32_model();
    for request in &requests() {
        let a = score(&local, &mut loaded, request, false, None);
        let b = score(&local, &mut direct, request, false, None);
        assert_eq!(bits(&a), bits(&b));
    }

    // A missing text tensor fails closed; a missing tower tensor does not matter.
    let mut tensors = tensor_map(&shape, &weights);
    tensors.remove(&Part::Layer(4, LayerPart::Proj).hf_name());
    candle_core::safetensors::save(&tensors, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    local.pin.files.insert(
        "model.safetensors".into(),
        test_support::pin(&bytes, "weights"),
    );
    assert!(local
        .check_checkpoint()
        .unwrap_err()
        .0
        .contains("Gemma4 checkpoint tensor loading failed"));
}

#[test]
fn gemma4_release_directory_loads_verifies_and_serves_a_session() {
    let fixture = release_with("gemma4", CONFIG, q8_gguf());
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
    let mut session = local.session(&fit).unwrap();
    for (state, expected) in states.iter().zip(&expected) {
        let decision = serde_json::to_value(session.decide(&input(state)).unwrap()).unwrap();
        assert_eq!(&decision, expected);
    }
    let stats = session.prefix_cache_stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (1, 2, 1));

    let mut llama = fixture.base.clone();
    llama.model_type = "llama".into();
    assert!(load(&llama)
        .unwrap()
        .check_checkpoint()
        .unwrap_err()
        .0
        .contains("pinned base type"));
}

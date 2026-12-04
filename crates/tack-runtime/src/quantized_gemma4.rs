//! Gemma 4 text-only decoder for pinned F32 safetensors and quantized GGUF releases.
//!
//! The layout follows the llama.cpp `gemma4` architecture: interleaved sliding-window and
//! global attention with a wider global head, Per-Layer Embeddings (PLE), key-value
//! sharing in the last layers, a double-wide MLP in those layers, unit-offset-free RMS
//! norms, and final logit softcapping. Attention uses a unit query scale. The vision and
//! audio towers of the multimodal checkpoint are never read.
use super::error;
use serde_json::Value;
use tack_core::ValidationError;

pub(crate) const MODEL_TYPE: &str = "gemma4";
const TEXT_MODEL_TYPE: &str = "gemma4_text";
const SLIDING: &str = "sliding_attention";
const FULL: &str = "full_attention";
/// Prefix of every text decoder tensor in the multimodal Hugging Face checkpoint.
pub(crate) const TEXT_PREFIX: &str = "model.language_model";
/// The unrotated pairs of a proportional RoPE head, as llama.cpp `rope_freqs` divides them.
pub(crate) const UNROTATED_FREQ_FACTOR: f32 = 1e30;

/// The validated text decoder shape of a `gemma4` config.json.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Gemma4Shape {
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) intermediate: usize,
    pub(crate) double_wide: bool,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    /// Head size of the sliding-window layers.
    pub(crate) head_dim: usize,
    /// Head size of the global layers.
    pub(crate) global_head_dim: usize,
    pub(crate) kv_shared: usize,
    pub(crate) ple_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) context: usize,
    pub(crate) sliding_window: usize,
    pub(crate) sliding: Vec<bool>,
    pub(crate) rope_theta: f64,
    pub(crate) rope_local_theta: f64,
    pub(crate) partial_rotary_factor: f64,
    pub(crate) rms_norm_eps: f64,
    pub(crate) softcap: f64,
}

fn invalid(name: &str) -> ValidationError {
    error(format!("invalid Gemma4 configuration {name}"))
}

/// A key that is absent, null, or exactly `allowed`.
fn absent_or(object: &Value, name: &str, allowed: &Value) -> Result<(), ValidationError> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(()),
        Some(value) if value == allowed => Ok(()),
        Some(_) => Err(invalid(name)),
    }
}

fn positive_real(object: &Value, name: &str) -> Result<f64, ValidationError> {
    object[name]
        .as_f64()
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| invalid(name))
}

fn rope_layer(
    object: &Value,
    name: &str,
    rope_type: &str,
) -> Result<(f64, Option<f64>), ValidationError> {
    let label = format!("rope_parameters.{name}");
    let layer = object
        .get(name)
        .and_then(Value::as_object)
        .ok_or_else(|| invalid(&label))?;
    if layer.keys().any(|key| {
        !matches!(
            key.as_str(),
            "rope_type" | "rope_theta" | "partial_rotary_factor"
        )
    }) || layer.get("rope_type").and_then(Value::as_str) != Some(rope_type)
    {
        return Err(invalid(&label));
    }
    let theta = layer
        .get("rope_theta")
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| invalid(&format!("{label}.rope_theta")))?;
    let partial = match layer.get("partial_rotary_factor") {
        None => None,
        Some(value) => Some(
            value
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
                .ok_or_else(|| invalid(&format!("{label}.partial_rotary_factor")))?,
        ),
    };
    Ok((theta, partial))
}

impl Gemma4Shape {
    /// Parse the root `gemma4` config.json. Every field the decoder and the GGUF layout
    /// depend on must be present and supported; features neither carries must be off.
    pub(crate) fn from_config(config: &[u8]) -> Result<Self, ValidationError> {
        let text =
            std::str::from_utf8(config).map_err(|_| error("invalid Gemma4 configuration"))?;
        let root: Value =
            tack_core::parse_json(text).map_err(|_| error("invalid Gemma4 configuration"))?;
        if root["model_type"] != MODEL_TYPE {
            return Err(invalid("model_type"));
        }
        let text = root
            .get("text_config")
            .filter(|value| value.is_object())
            .ok_or_else(|| invalid("text_config"))?;
        if text["model_type"] != TEXT_MODEL_TYPE {
            return Err(invalid("text_config.model_type"));
        }
        let count = |name: &str, maximum: usize| {
            text[name]
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|x| (1..=maximum).contains(x))
                .ok_or_else(|| invalid(name))
        };
        let layers = count("num_hidden_layers", 128)?;
        let hidden = count("hidden_size", 16_384)?;
        let intermediate = count("intermediate_size", 65_536)?;
        let heads = count("num_attention_heads", 256)?;
        let kv_heads = count("num_key_value_heads", 256)?;
        let head_dim = count("head_dim", 512)?;
        let global_head_dim = count("global_head_dim", 512)?;
        let ple_dim = count("hidden_size_per_layer_input", 4096)?;
        let vocab = count("vocab_size", 1 << 20)?;
        let context = count("max_position_embeddings", 1 << 24)?;
        let sliding_window = count("sliding_window", context)?;
        if !heads.is_multiple_of(kv_heads) {
            return Err(invalid("num_key_value_heads"));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(invalid("head_dim"));
        }
        if !global_head_dim.is_multiple_of(2) {
            return Err(invalid("global_head_dim"));
        }
        if text["vocab_size_per_layer_input"].as_u64() != Some(vocab as u64) {
            return Err(invalid("vocab_size_per_layer_input"));
        }
        let kv_shared = text["num_kv_shared_layers"]
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|x| x.checked_add(2).is_some_and(|n| n <= layers))
            .ok_or_else(|| invalid("num_kv_shared_layers"))?;
        let sliding = text["layer_types"]
            .as_array()
            .filter(|types| types.len() == layers)
            .and_then(|types| {
                types
                    .iter()
                    .map(|kind| match kind.as_str() {
                        Some(SLIDING) => Some(true),
                        Some(FULL) => Some(false),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| invalid("layer_types"))?;
        // llama.cpp reads a shared global layer from the last owned layer and a shared
        // sliding layer from the one before it. Hugging Face reads the last owned layer of
        // the same type. Both agree only for this order.
        let first_shared = layers - kv_shared;
        if kv_shared > 0 && (sliding[first_shared - 1] || !sliding[first_shared - 2]) {
            return Err(invalid("layer_types"));
        }
        let rope = text
            .get("rope_parameters")
            .and_then(Value::as_object)
            .filter(|rope| {
                rope.len() == 2 && rope.contains_key("full_attention") && rope.contains_key(SLIDING)
            })
            .ok_or_else(|| invalid("rope_parameters"))?;
        let rope = Value::Object(rope.clone());
        let (rope_theta, partial) = rope_layer(&rope, "full_attention", "proportional")?;
        let partial_rotary_factor =
            partial.ok_or_else(|| invalid("rope_parameters.full_attention"))?;
        let rotated = partial_rotary_factor * global_head_dim as f64 / 2.0;
        if rotated < 1.0 || rotated.fract() != 0.0 {
            return Err(invalid(
                "rope_parameters.full_attention.partial_rotary_factor",
            ));
        }
        let (rope_local_theta, local_partial) = rope_layer(&rope, SLIDING, "default")?;
        if local_partial.is_some_and(|factor| factor != 1.0) {
            return Err(invalid(
                "rope_parameters.sliding_attention.partial_rotary_factor",
            ));
        }
        if text["hidden_activation"] != "gelu_pytorch_tanh" {
            return Err(invalid("hidden_activation"));
        }
        if text["tie_word_embeddings"] != true {
            return Err(invalid("tie_word_embeddings"));
        }
        absent_or(&root, "tie_word_embeddings", &Value::Bool(true))?;
        let double_wide = match text.get("use_double_wide_mlp") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err(invalid("use_double_wide_mlp")),
        };
        // Features neither the GGUF layout nor this decoder carries.
        for name in ["attention_bias", "attention_k_eq_v", "enable_moe_block"] {
            absent_or(text, name, &Value::Bool(false))?;
        }
        for name in [
            "num_experts",
            "top_k_experts",
            "expert_intermediate_size",
            "num_global_key_value_heads",
            "use_bidirectional_attention",
            "attn_logit_softcapping",
            "rope_scaling",
            "rope_theta",
            "per_layer_config",
            "query_pre_attn_scalar",
        ] {
            absent_or(text, name, &Value::Null)?;
        }
        Ok(Self {
            layers,
            hidden,
            intermediate,
            double_wide,
            heads,
            kv_heads,
            head_dim,
            global_head_dim,
            kv_shared,
            ple_dim,
            vocab,
            context,
            sliding_window,
            sliding,
            rope_theta,
            rope_local_theta,
            partial_rotary_factor,
            rms_norm_eps: positive_real(text, "rms_norm_eps")?,
            softcap: positive_real(text, "final_logit_softcapping")?,
        })
    }

    pub(crate) fn first_shared(&self) -> usize {
        self.layers - self.kv_shared
    }

    /// Layers before the first shared layer compute and cache their own keys and values.
    pub(crate) fn has_kv(&self, layer: usize) -> bool {
        layer < self.first_shared()
    }

    /// The layer whose cached keys and values this layer attends to.
    pub(crate) fn kv_source(&self, layer: usize) -> usize {
        if self.has_kv(layer) {
            layer
        } else {
            self.first_shared() - if self.sliding[layer] { 2 } else { 1 }
        }
    }

    pub(crate) fn head_dim_at(&self, layer: usize) -> usize {
        if self.sliding[layer] {
            self.head_dim
        } else {
            self.global_head_dim
        }
    }

    pub(crate) fn intermediate_at(&self, layer: usize) -> usize {
        if self.double_wide && !self.has_kv(layer) {
            2 * self.intermediate
        } else {
            self.intermediate
        }
    }

    /// Rotated pairs of a global head; the remaining pairs keep their values.
    pub(crate) fn rotated_pairs(&self) -> usize {
        (self.partial_rotary_factor * self.global_head_dim as f64 / 2.0) as usize
    }

    /// F32 key and value bytes cached per position, summed over the layers that own a cache.
    pub(crate) fn kv_bytes_per_token(&self) -> u64 {
        (0..self.first_shared())
            .map(|layer| (self.kv_heads * 2 * self.head_dim_at(layer) * 4) as u64)
            .sum()
    }

    /// LoRA targets: q_proj in every layer and v_proj in each layer that owns its values.
    /// Returns (tensor prefix, output rows).
    pub(crate) fn adapter_targets(&self) -> Vec<(String, usize)> {
        let mut targets = Vec::new();
        for layer in 0..self.layers {
            let head_dim = self.head_dim_at(layer);
            targets.push((
                format!("{TEXT_PREFIX}.layers.{layer}.self_attn.q_proj"),
                self.heads * head_dim,
            ));
            if self.has_kv(layer) {
                targets.push((
                    format!("{TEXT_PREFIX}.layers.{layer}.self_attn.v_proj"),
                    self.kv_heads * head_dim,
                ));
            }
        }
        targets
    }
}

/// One text decoder tensor, named independently of the checkpoint format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Embed,
    PleEmbed,
    PleProj,
    PleNorm,
    Norm,
    Layer(usize, LayerPart),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayerPart {
    AttnNorm,
    Q,
    K,
    V,
    O,
    QNorm,
    KNorm,
    PostAttnNorm,
    FfnNorm,
    Gate,
    Up,
    Down,
    PostFfwNorm,
    InpGate,
    Proj,
    PostNorm,
    Scale,
}

const LAYER_PARTS: [LayerPart; 17] = [
    LayerPart::AttnNorm,
    LayerPart::Q,
    LayerPart::K,
    LayerPart::V,
    LayerPart::O,
    LayerPart::QNorm,
    LayerPart::KNorm,
    LayerPart::PostAttnNorm,
    LayerPart::FfnNorm,
    LayerPart::Gate,
    LayerPart::Up,
    LayerPart::Down,
    LayerPart::PostFfwNorm,
    LayerPart::InpGate,
    LayerPart::Proj,
    LayerPart::PostNorm,
    LayerPart::Scale,
];

impl LayerPart {
    /// (Hugging Face suffix, GGUF suffix).
    fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::AttnNorm => ("input_layernorm.weight", "attn_norm.weight"),
            Self::Q => ("self_attn.q_proj.weight", "attn_q.weight"),
            Self::K => ("self_attn.k_proj.weight", "attn_k.weight"),
            Self::V => ("self_attn.v_proj.weight", "attn_v.weight"),
            Self::O => ("self_attn.o_proj.weight", "attn_output.weight"),
            Self::QNorm => ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            Self::KNorm => ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            Self::PostAttnNorm => (
                "post_attention_layernorm.weight",
                "post_attention_norm.weight",
            ),
            Self::FfnNorm => ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            Self::Gate => ("mlp.gate_proj.weight", "ffn_gate.weight"),
            Self::Up => ("mlp.up_proj.weight", "ffn_up.weight"),
            Self::Down => ("mlp.down_proj.weight", "ffn_down.weight"),
            Self::PostFfwNorm => ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
            Self::InpGate => ("per_layer_input_gate.weight", "inp_gate.weight"),
            Self::Proj => ("per_layer_projection.weight", "proj.weight"),
            Self::PostNorm => ("post_per_layer_input_norm.weight", "post_norm.weight"),
            Self::Scale => ("layer_scalar", "layer_output_scale.weight"),
        }
    }

    /// Keys, values, and the key norm exist only in a layer that owns its cache.
    fn owns_kv(self) -> bool {
        matches!(self, Self::K | Self::V | Self::KNorm)
    }
}

impl Part {
    pub(crate) fn hf_name(self) -> String {
        match self {
            Self::Embed => format!("{TEXT_PREFIX}.embed_tokens.weight"),
            Self::PleEmbed => format!("{TEXT_PREFIX}.embed_tokens_per_layer.weight"),
            Self::PleProj => format!("{TEXT_PREFIX}.per_layer_model_projection.weight"),
            Self::PleNorm => format!("{TEXT_PREFIX}.per_layer_projection_norm.weight"),
            Self::Norm => format!("{TEXT_PREFIX}.norm.weight"),
            Self::Layer(layer, part) => format!("{TEXT_PREFIX}.layers.{layer}.{}", part.names().0),
        }
    }

    pub(crate) fn gguf_name(self) -> String {
        match self {
            Self::Embed => "token_embd.weight".into(),
            Self::PleEmbed => "per_layer_token_embd.weight".into(),
            Self::PleProj => "per_layer_model_proj.weight".into(),
            Self::PleNorm => "per_layer_proj_norm.weight".into(),
            Self::Norm => "output_norm.weight".into(),
            Self::Layer(layer, part) => format!("blk.{layer}.{}", part.names().1),
        }
    }

    /// Row-major dimensions, as candle and Hugging Face order them.
    pub(crate) fn dims(self, shape: &Gemma4Shape) -> Vec<usize> {
        let (hidden, ple) = (shape.hidden, shape.ple_dim);
        let all_ple = shape.layers * ple;
        match self {
            Self::Embed => vec![shape.vocab, hidden],
            Self::PleEmbed => vec![shape.vocab, all_ple],
            Self::PleProj => vec![all_ple, hidden],
            Self::PleNorm => vec![ple],
            Self::Norm => vec![hidden],
            Self::Layer(layer, part) => {
                let head_dim = shape.head_dim_at(layer);
                let (q, kv) = (shape.heads * head_dim, shape.kv_heads * head_dim);
                let inter = shape.intermediate_at(layer);
                match part {
                    LayerPart::AttnNorm
                    | LayerPart::PostAttnNorm
                    | LayerPart::FfnNorm
                    | LayerPart::PostFfwNorm
                    | LayerPart::PostNorm => vec![hidden],
                    LayerPart::Q => vec![q, hidden],
                    LayerPart::K | LayerPart::V => vec![kv, hidden],
                    LayerPart::O => vec![hidden, q],
                    LayerPart::QNorm | LayerPart::KNorm => vec![head_dim],
                    LayerPart::Gate | LayerPart::Up => vec![inter, hidden],
                    LayerPart::Down => vec![hidden, inter],
                    LayerPart::InpGate => vec![ple, hidden],
                    LayerPart::Proj => vec![hidden, ple],
                    LayerPart::Scale => vec![1],
                }
            }
        }
    }
}

/// Every text decoder tensor of the shape, in a fixed order.
pub(crate) fn parts(shape: &Gemma4Shape) -> Vec<Part> {
    let mut parts = vec![
        Part::Embed,
        Part::PleEmbed,
        Part::PleProj,
        Part::PleNorm,
        Part::Norm,
    ];
    for layer in 0..shape.layers {
        for part in LAYER_PARTS {
            if shape.has_kv(layer) || !part.owns_kv() {
                parts.push(Part::Layer(layer, part));
            }
        }
    }
    parts
}

/// The llama.cpp proportional RoPE divisors: 1 for each rotated pair, 1e30 otherwise.
pub(crate) fn rope_freqs(shape: &Gemma4Shape) -> Vec<f32> {
    let half = shape.global_head_dim / 2;
    (0..half)
        .map(|pair| {
            if pair < shape.rotated_pairs() {
                1.0
            } else {
                UNROTATED_FREQ_FACTOR
            }
        })
        .collect()
}

pub(crate) const ROPE_FREQS: &str = "rope_freqs.weight";

#[cfg(feature = "checkpoint")]
pub(crate) mod model {
    use super::{parts, rope_freqs, Gemma4Shape, LayerPart, Part, ROPE_FREQS};
    use crate::{checkpoint::KvLayout, error};
    use candle_core::{
        quantized::{gguf_file, QMatMul},
        Device, Module, Result as CResult, Tensor, D,
    };
    use candle_nn::VarBuilder;
    use std::{
        collections::BTreeMap,
        io::{Read, Seek},
        sync::Arc,
    };
    use tack_core::ValidationError;

    struct Kv {
        k: QMatMul,
        v: QMatMul,
        k_norm: Tensor,
    }

    struct Layer {
        attn_norm: Tensor,
        q: QMatMul,
        q_norm: Tensor,
        kv: Option<Kv>,
        o: QMatMul,
        post_attn_norm: Tensor,
        ffn_norm: Tensor,
        gate: QMatMul,
        up: QMatMul,
        down: QMatMul,
        post_ffw_norm: Tensor,
        inp_gate: QMatMul,
        proj: QMatMul,
        post_norm: Tensor,
        scale: Tensor,
    }

    struct Weights {
        /// Token embedding and tied output projection.
        embed: QMatMul,
        /// The PLE lookup table stays on the CPU; only the gathered rows move.
        ple_embed: QMatMul,
        ple_proj: QMatMul,
        ple_norm: Tensor,
        norm: Tensor,
        layers: Vec<Layer>,
    }

    /// A Gemma 4 text decoder with its own key-value cache. A clone shares the weights and
    /// the cached tensors; appending allocates new tensors, so branches stay independent.
    #[derive(Clone)]
    pub(crate) struct Gemma4Model {
        shape: Arc<Gemma4Shape>,
        weights: Arc<Weights>,
        device: Device,
        cache: Vec<Option<(Tensor, Tensor)>>,
        cached: usize,
    }

    enum Loaded {
        Matrix(QMatMul),
        Vector(Tensor),
    }

    fn rms(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> CResult<Tensor> {
        let normed = x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?)?;
        match weight {
            Some(weight) => normed.broadcast_mul(weight),
            None => Ok(normed),
        }
    }

    fn failed() -> ValidationError {
        error("quantized Gemma4 tensor loading failed")
    }

    impl Gemma4Model {
        fn build(
            shape: &Gemma4Shape,
            device: &Device,
            mut load: impl FnMut(Part) -> Result<Loaded, ValidationError>,
        ) -> Result<Self, ValidationError> {
            let mut tensors: BTreeMap<String, Loaded> = BTreeMap::new();
            for part in parts(shape) {
                tensors.insert(part.gguf_name(), load(part)?);
            }
            let mut matrix = |part: Part| match tensors.remove(&part.gguf_name()) {
                Some(Loaded::Matrix(value)) => Ok(value),
                _ => Err(failed()),
            };
            let embed = matrix(Part::Embed)?;
            let ple_embed = matrix(Part::PleEmbed)?;
            let ple_proj = matrix(Part::PleProj)?;
            let mut matrices = BTreeMap::new();
            for layer in 0..shape.layers {
                for part in [
                    LayerPart::Q,
                    LayerPart::K,
                    LayerPart::V,
                    LayerPart::O,
                    LayerPart::Gate,
                    LayerPart::Up,
                    LayerPart::Down,
                    LayerPart::InpGate,
                    LayerPart::Proj,
                ] {
                    if shape.has_kv(layer) || !matches!(part, LayerPart::K | LayerPart::V) {
                        let value = matrix(Part::Layer(layer, part))?;
                        matrices.insert((layer, part as usize), value);
                    }
                }
            }
            let mut vector = |part: Part| match tensors.remove(&part.gguf_name()) {
                Some(Loaded::Vector(value)) => Ok(value),
                _ => Err(failed()),
            };
            let ple_norm = vector(Part::PleNorm)?;
            let norm = vector(Part::Norm)?;
            let mut layers = Vec::with_capacity(shape.layers);
            for layer in 0..shape.layers {
                let mut take =
                    |part: LayerPart| matrices.remove(&(layer, part as usize)).ok_or_else(failed);
                let kv = if shape.has_kv(layer) {
                    Some(Kv {
                        k: take(LayerPart::K)?,
                        v: take(LayerPart::V)?,
                        k_norm: vector(Part::Layer(layer, LayerPart::KNorm))?,
                    })
                } else {
                    None
                };
                layers.push(Layer {
                    q: take(LayerPart::Q)?,
                    o: take(LayerPart::O)?,
                    gate: take(LayerPart::Gate)?,
                    up: take(LayerPart::Up)?,
                    down: take(LayerPart::Down)?,
                    inp_gate: take(LayerPart::InpGate)?,
                    proj: take(LayerPart::Proj)?,
                    kv,
                    attn_norm: vector(Part::Layer(layer, LayerPart::AttnNorm))?,
                    q_norm: vector(Part::Layer(layer, LayerPart::QNorm))?,
                    post_attn_norm: vector(Part::Layer(layer, LayerPart::PostAttnNorm))?,
                    ffn_norm: vector(Part::Layer(layer, LayerPart::FfnNorm))?,
                    post_ffw_norm: vector(Part::Layer(layer, LayerPart::PostFfwNorm))?,
                    post_norm: vector(Part::Layer(layer, LayerPart::PostNorm))?,
                    scale: vector(Part::Layer(layer, LayerPart::Scale))?,
                });
            }
            if !tensors.is_empty() || !matrices.is_empty() {
                return Err(failed());
            }
            Ok(Self {
                shape: Arc::new(shape.clone()),
                weights: Arc::new(Weights {
                    embed,
                    ple_embed,
                    ple_proj,
                    ple_norm,
                    norm,
                    layers,
                }),
                device: device.clone(),
                cache: vec![None; shape.layers],
                cached: 0,
            })
        }

        /// Load the text decoder from a multimodal F32 checkpoint. Only text tensors are
        /// requested, so the vision and audio towers are never read.
        pub(crate) fn from_varbuilder(
            shape: &Gemma4Shape,
            vb: VarBuilder,
            device: &Device,
        ) -> Result<Self, ValidationError> {
            let failed = || error("Gemma4 checkpoint tensor loading failed");
            Self::build(shape, device, |part| {
                let dims = part.dims(shape);
                let tensor = vb
                    .get(dims.as_slice(), &part.hf_name())
                    .map_err(|_| failed())?;
                if dims.len() == 1 {
                    if matches!(part, Part::Layer(_, LayerPart::Scale)) {
                        check_finite(&tensor)?;
                    }
                    return Ok(Loaded::Vector(tensor));
                }
                let tensor = if part == Part::PleEmbed {
                    tensor.to_device(&Device::Cpu).map_err(|_| failed())?
                } else {
                    tensor
                };
                Ok(Loaded::Matrix(QMatMul::Tensor(tensor)))
            })
        }

        /// Load a validated GGUF. Each tensor is read once through the verified reader.
        pub(crate) fn from_gguf<R: Read + Seek>(
            shape: &Gemma4Shape,
            content: &gguf_file::Content,
            reader: &mut R,
            device: &Device,
        ) -> Result<Self, ValidationError> {
            let freqs = content
                .tensor(reader, ROPE_FREQS, &Device::Cpu)
                .and_then(|tensor| tensor.dequantize(&Device::Cpu))
                .and_then(|tensor| tensor.to_vec1::<f32>())
                .map_err(|_| failed())?;
            let expected = rope_freqs(shape);
            if freqs.len() != expected.len()
                || freqs
                    .iter()
                    .zip(&expected)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(error(
                    "GGUF rope_freqs.weight differs from the proportional RoPE of config.json",
                ));
            }
            Self::build(shape, device, |part| {
                let target = if part == Part::PleEmbed {
                    Device::Cpu
                } else {
                    device.clone()
                };
                let tensor = content
                    .tensor(reader, &part.gguf_name(), &target)
                    .map_err(|_| failed())?;
                if part.dims(shape).len() == 1 {
                    let tensor = tensor.dequantize(device).map_err(|_| failed())?;
                    if matches!(part, Part::Layer(_, LayerPart::Scale)) {
                        check_finite(&tensor)?;
                    }
                    return Ok(Loaded::Vector(tensor));
                }
                QMatMul::from_arc(Arc::new(tensor))
                    .map(Loaded::Matrix)
                    .map_err(|_| failed())
            })
        }

        pub(crate) fn kv_layout(&self) -> KvLayout {
            KvLayout {
                bytes_per_token: self.shape.kv_bytes_per_token(),
                fixed_bytes: 0,
                mask_bytes: 0,
            }
        }

        pub(crate) fn reset(&mut self) {
            self.cache = vec![None; self.shape.layers];
            self.cached = 0;
        }

        /// Masks for queries at offset..offset+len over keys 0..offset+len: the global
        /// mask is causal; the sliding mask also drops keys a window or more behind.
        fn masks(&self, offset: usize, len: usize) -> CResult<(Tensor, Tensor)> {
            let total = offset + len;
            let window = self.shape.sliding_window;
            let mut global = Vec::with_capacity(len * total);
            let mut local = Vec::with_capacity(len * total);
            for query in offset..total {
                for key in 0..total {
                    let causal = key <= query;
                    global.push(if causal { 0.0 } else { f32::NEG_INFINITY });
                    local.push(if causal && query - key < window {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    });
                }
            }
            Ok((
                Tensor::from_vec(global, (1, 1, len, total), &self.device)?,
                Tensor::from_vec(local, (1, 1, len, total), &self.device)?,
            ))
        }

        /// NeoX RoPE tables for the positions; pairs past `rotated` keep their values.
        fn rope_tables(
            &self,
            offset: usize,
            len: usize,
            head_dim: usize,
            theta: f64,
            rotated: usize,
        ) -> CResult<(Tensor, Tensor)> {
            let half = head_dim / 2;
            let inverse: Vec<f32> = (0..half)
                .map(|pair| {
                    if pair < rotated {
                        (1.0 / theta.powf(2.0 * pair as f64 / head_dim as f64)) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut cos = Vec::with_capacity(len * half);
            let mut sin = Vec::with_capacity(len * half);
            for position in offset..offset + len {
                for frequency in &inverse {
                    let angle = position as f32 * frequency;
                    cos.push(angle.cos());
                    sin.push(angle.sin());
                }
            }
            Ok((
                Tensor::from_vec(cos, (len, half), &self.device)?,
                Tensor::from_vec(sin, (len, half), &self.device)?,
            ))
        }

        /// Run `ids` (shape 1 x len) at `offset`, which must equal the cached length, and
        /// return the softcapped logits of the last position.
        pub(crate) fn forward(&mut self, ids: &Tensor, offset: usize) -> CResult<Tensor> {
            if offset != self.cached {
                candle_core::bail!("Gemma4 offset differs from the cached length");
            }
            let shape = self.shape.clone();
            let weights = self.weights.clone();
            let (batch, len) = ids.dims2()?;
            if batch != 1 || len == 0 {
                candle_core::bail!("Gemma4 forward takes one nonempty sequence");
            }
            let end = offset
                .checked_add(len)
                .ok_or_else(|| candle_core::Error::Msg("Gemma4 position overflow".into()))?;
            if end > shape.context {
                candle_core::bail!("Gemma4 sequence exceeds configured context length");
            }
            let eps = shape.rms_norm_eps;
            let x = (weights.embed.embedding(ids)? * (shape.hidden as f64).sqrt())?;
            let rows = weights.ple_embed.embedding(ids)?.to_device(&self.device)?;
            let rows = (rows * (shape.ple_dim as f64).sqrt())?.reshape((
                1,
                len,
                shape.layers,
                shape.ple_dim,
            ))?;
            let projected = (weights.ple_proj.forward(&x)? * (1.0 / (shape.hidden as f64).sqrt()))?
                .reshape((1, len, shape.layers, shape.ple_dim))?;
            let projected = rms(&projected, Some(&weights.ple_norm), eps)?;
            let per_layer = ((projected + rows)? * std::f64::consts::FRAC_1_SQRT_2)?;

            let (global_mask, local_mask) = self.masks(offset, len)?;
            let local_rope = self.rope_tables(
                offset,
                len,
                shape.head_dim,
                shape.rope_local_theta,
                shape.head_dim / 2,
            )?;
            let global_rope = self.rope_tables(
                offset,
                len,
                shape.global_head_dim,
                shape.rope_theta,
                shape.rotated_pairs(),
            )?;
            let mut x = x;
            let mut next_cache = self.cache.clone();
            for (index, layer) in weights.layers.iter().enumerate() {
                let sliding = shape.sliding[index];
                let head_dim = shape.head_dim_at(index);
                let (cos, sin) = if sliding { &local_rope } else { &global_rope };
                let mask = if sliding { &local_mask } else { &global_mask };

                let h = rms(&x, Some(&layer.attn_norm), eps)?;
                let q = layer
                    .q
                    .forward(&h)?
                    .reshape((1, len, shape.heads, head_dim))?;
                let q = rms(&q, Some(&layer.q_norm), eps)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let q = candle_nn::rotary_emb::rope(&q, cos, sin)?;
                let (k, v) = match &layer.kv {
                    Some(kv) => {
                        let k =
                            kv.k.forward(&h)?
                                .reshape((1, len, shape.kv_heads, head_dim))?;
                        let k = rms(&k, Some(&kv.k_norm), eps)?
                            .transpose(1, 2)?
                            .contiguous()?;
                        let k = candle_nn::rotary_emb::rope(&k, cos, sin)?;
                        let v =
                            kv.v.forward(&h)?
                                .reshape((1, len, shape.kv_heads, head_dim))?;
                        let v = rms(&v, None, eps)?.transpose(1, 2)?.contiguous()?;
                        let (k, v) = match &next_cache[index] {
                            Some((old_k, old_v)) => {
                                (Tensor::cat(&[old_k, &k], 2)?, Tensor::cat(&[old_v, &v], 2)?)
                            }
                            None => (k, v),
                        };
                        next_cache[index] = Some((k.clone(), v.clone()));
                        (k, v)
                    }
                    None => match &next_cache[shape.kv_source(index)] {
                        Some(pair) => pair.clone(),
                        None => candle_core::bail!("Gemma4 shared layer has no source cache"),
                    },
                };
                let groups = shape.heads / shape.kv_heads;
                let k = candle_transformers::utils::repeat_kv(k, groups)?.contiguous()?;
                let v = candle_transformers::utils::repeat_kv(v, groups)?.contiguous()?;
                // Gemma 4 normalizes queries and keys and scales attention by one.
                let scores = q.matmul(&k.t()?)?.broadcast_add(mask)?;
                let probabilities = candle_nn::ops::softmax_last_dim(&scores)?;
                let attended = probabilities.matmul(&v)?.transpose(1, 2)?.reshape((
                    1,
                    len,
                    shape.heads * head_dim,
                ))?;
                let attended = layer.o.forward(&attended)?;
                let attended = rms(&attended, Some(&layer.post_attn_norm), eps)?;
                x = (attended + &x)?;

                let h = rms(&x, Some(&layer.ffn_norm), eps)?;
                let gated = (layer.gate.forward(&h)?.gelu()? * layer.up.forward(&h)?)?;
                let mlp = layer.down.forward(&gated)?;
                let mlp = rms(&mlp, Some(&layer.post_ffw_norm), eps)?;
                x = (&x + mlp)?;

                let input = per_layer.narrow(2, index, 1)?.squeeze(2)?;
                let gated = (layer.inp_gate.forward(&x)?.gelu()? * input)?;
                let embedded = layer.proj.forward(&gated)?;
                let embedded = rms(&embedded, Some(&layer.post_norm), eps)?;
                x = (&x + embedded)?.broadcast_mul(&layer.scale)?;
            }
            let last = x.narrow(1, len - 1, 1)?.contiguous()?;
            let last = rms(&last, Some(&weights.norm), eps)?;
            let logits = weights.embed.forward(&last)?;
            let output = ((logits / shape.softcap)?.tanh()? * shape.softcap)?;
            self.cache = next_cache;
            self.cached = end;
            Ok(output)
        }
    }

    fn check_finite(tensor: &Tensor) -> Result<(), ValidationError> {
        let values = tensor
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|_| failed())?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(error("Gemma4 layer scale is not finite"));
        }
        Ok(())
    }

    /// Matrices llama-quantize never quantizes keep the F32 type of the source GGUF.
    pub(crate) fn unquantized_matrix(name: &str) -> bool {
        name == Part::PleProj.gguf_name()
    }
}

/// Exact `gemma4.*` GGUF metadata and tensor checks; every one passes before any tensor
/// is read. Returns the cache layout.
#[cfg(feature = "checkpoint")]
pub(crate) mod gguf {
    use super::{parts, Gemma4Shape, ROPE_FREQS};
    use crate::{checkpoint::KvLayout, error, quantized::backend as shared};
    use candle_core::quantized::{gguf_file, GgmlDType};
    use std::collections::BTreeMap;
    use tack_core::ValidationError;

    /// Tensor names and row-major shapes, derived from config.json only.
    pub(crate) fn expected_tensors(shape: &Gemma4Shape) -> BTreeMap<String, Vec<usize>> {
        let mut tensors: BTreeMap<_, _> = parts(shape)
            .into_iter()
            .map(|part| (part.gguf_name(), part.dims(shape)))
            .collect();
        tensors.insert(ROPE_FREQS.into(), vec![shape.global_head_dim / 2]);
        tensors
    }

    pub(crate) fn validate(
        content: &gguf_file::Content,
        file_len: u64,
        shape: &Gemma4Shape,
        quantization_format: &str,
    ) -> Result<KvLayout, ValidationError> {
        let (file_type, primary) = shared::expected_file_type(quantization_format)?;
        let metadata = &content.metadata;
        let differs = |key: &str| error(format!("GGUF {key} differs from config.json"));
        let number = |key: &str| metadata.get(key).and_then(|value| value.to_u32().ok());
        if metadata
            .get("general.architecture")
            .and_then(|value| value.to_string().ok())
            .map(String::as_str)
            != Some(super::MODEL_TYPE)
        {
            return Err(error("GGUF architecture must be gemma4"));
        }
        if number("general.file_type") != Some(file_type) {
            return Err(error(
                "GGUF file type differs from the release quantization",
            ));
        }
        if metadata
            .keys()
            .any(|key| key.starts_with("gemma4.rope.scaling."))
        {
            return Err(error("GGUF gemma4.rope.scaling.* is unsupported"));
        }
        let as_u32 = |value: usize| u32::try_from(value).ok();
        let required = [
            ("block_count", shape.layers),
            ("context_length", shape.context),
            ("embedding_length", shape.hidden),
            ("attention.head_count", shape.heads),
            ("attention.head_count_kv", shape.kv_heads),
            ("attention.key_length", shape.global_head_dim),
            ("attention.value_length", shape.global_head_dim),
            ("attention.key_length_swa", shape.head_dim),
            ("attention.value_length_swa", shape.head_dim),
            ("rope.dimension_count", shape.global_head_dim),
            ("rope.dimension_count_swa", shape.head_dim),
            ("attention.sliding_window", shape.sliding_window),
            ("attention.shared_kv_layers", shape.kv_shared),
            ("embedding_length_per_layer_input", shape.ple_dim),
        ];
        for (suffix, expected) in required {
            let key = format!("gemma4.{suffix}");
            if number(&key) != as_u32(expected) {
                return Err(differs(&key));
            }
        }
        // Keys this loader does not need. A present key must still agree with config.json.
        for (suffix, expected) in [
            ("vocab_size", shape.vocab),
            ("expert_count", 0),
            ("expert_used_count", 0),
        ] {
            let key = format!("gemma4.{suffix}");
            if metadata.contains_key(&key) && number(&key) != as_u32(expected) {
                return Err(differs(&key));
            }
        }
        // One feed-forward length per layer, or one value when every layer agrees.
        let key = "gemma4.feed_forward_length";
        let widths: Vec<usize> = (0..shape.layers)
            .map(|l| shape.intermediate_at(l))
            .collect();
        let ok = match metadata.get(key) {
            Some(gguf_file::Value::U32(value)) => widths.iter().all(|w| Some(*value) == as_u32(*w)),
            Some(gguf_file::Value::Array(items)) => {
                items.len() == widths.len()
                    && items.iter().zip(&widths).all(|(item, width)| {
                        let value = match item {
                            gguf_file::Value::U32(v) => Some(*v),
                            gguf_file::Value::I32(v) => u32::try_from(*v).ok(),
                            _ => None,
                        };
                        value.is_some() && value == as_u32(*width)
                    })
            }
            _ => false,
        };
        if !ok {
            return Err(differs(key));
        }
        let key = "gemma4.attention.sliding_window_pattern";
        let pattern = metadata
            .get(key)
            .and_then(|value| value.to_vec().ok())
            .map(|items| {
                items
                    .iter()
                    .map(|item| item.to_bool().ok())
                    .collect::<Option<Vec<_>>>()
            });
        if pattern != Some(Some(shape.sliding.clone())) {
            return Err(differs(key));
        }
        // The loader reads these as F32, so compare against the F32 rounding of config.json.
        for (suffix, expected) in [
            ("rope.freq_base", shape.rope_theta),
            ("rope.freq_base_swa", shape.rope_local_theta),
            ("attention.layer_norm_rms_epsilon", shape.rms_norm_eps),
            ("final_logit_softcapping", shape.softcap),
        ] {
            let key = format!("gemma4.{suffix}");
            let value = metadata.get(&key).and_then(|value| value.to_f32().ok());
            if value.map(f32::to_bits) != Some((expected as f32).to_bits()) {
                return Err(differs(&key));
            }
        }
        let expected = expected_tensors(shape);
        if content.tensor_infos.len() != expected.len()
            || !expected
                .keys()
                .all(|name| content.tensor_infos.contains_key(name))
        {
            return Err(error("GGUF tensor names differ from the Gemma4 layout"));
        }
        let mut primary_seen = false;
        for (name, info) in &content.tensor_infos {
            let dims = info.shape.dims();
            if dims != expected[name].as_slice() {
                return Err(error(format!(
                    "GGUF tensor {name} shape differs from config.json"
                )));
            }
            let valid = match dims {
                [_] => info.ggml_dtype == GgmlDType::F32,
                [_, _] if super::model::unquantized_matrix(name) => {
                    info.ggml_dtype == GgmlDType::F32
                }
                [_, columns] => shared::allowed_matrix_dtype(
                    shared::Family::Gemma4,
                    quantization_format,
                    info.ggml_dtype,
                    *columns,
                ),
                _ => false,
            };
            if !valid {
                return Err(error(format!(
                    "GGUF tensor {name} dtype differs from {quantization_format}"
                )));
            }
            primary_seen |= info.ggml_dtype == primary;
        }
        if !primary_seen {
            return Err(error("GGUF lacks its primary quantized tensor type"));
        }
        shared::validate_spans(content, file_len)?;
        Ok(KvLayout {
            bytes_per_token: shape.kv_bytes_per_token(),
            fixed_bytes: 0,
            mask_bytes: 0,
        })
    }
}

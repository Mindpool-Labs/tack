//! Strict adapter bytes and identities; no model or Python execution is needed.
use super::{digest, error};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use tack_core::ValidationError;

pub(crate) const ADAPTER_FILE: &str = "adapter.safetensors";
pub(crate) const MAX_ADAPTER_BYTES: u64 = 128_000_000;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterConfig {
    pub format: String,
    pub rank: usize,
    #[serde(deserialize_with = "float_alpha")]
    pub alpha: f64,
    pub targets: Vec<String>,
}

fn float_alpha<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let value = serde_json::Number::deserialize(deserializer)?;
    if !value.is_f64() {
        return Err(serde::de::Error::custom("adapter alpha must be a float"));
    }
    value
        .as_f64()
        .ok_or_else(|| serde::de::Error::custom("invalid adapter alpha"))
}

impl AdapterConfig {
    pub(crate) fn validate(&self) -> Result<(), ValidationError> {
        if self.format != "tack-qwen3-lora-v1"
            || !(1..=32).contains(&self.rank)
            || !self.alpha.is_finite()
            || self.alpha <= 0.0
            || self.alpha > 64.0
            || self.targets != ["q_proj", "v_proj"]
        {
            return Err(error("invalid Qwen3 adapter config"));
        }
        Ok(())
    }

    pub(crate) fn weights_identity(
        &self,
        base: &str,
        adapter: &str,
    ) -> Result<String, ValidationError> {
        self.validate()?;
        if [base, adapter].iter().any(|value| {
            value.len() != 64
                || !value
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        }) {
            return Err(error("invalid adapter weight identity input"));
        }
        Ok(digest(format!("tack-lora-weight-set-v1\nbase\t{base}\nadapter\t{adapter}\nrank\t{}\nalpha_f64_bits\t{:016x}\ntargets\tq_proj,v_proj\n", self.rank, self.alpha.to_bits()).as_bytes()))
    }
}

#[derive(Deserialize)]
struct ModelShape {
    model_type: String,
    #[serde(default)]
    num_hidden_layers: usize,
    #[serde(default)]
    hidden_size: usize,
    #[serde(default)]
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
}

/// Gemma 4 targets every q_proj and the v_proj of each layer that owns its values. A
/// global layer projects to the wider global head.
fn gemma4_shapes(
    config: &[u8],
    adapter: &AdapterConfig,
) -> Result<BTreeMap<String, [usize; 2]>, ValidationError> {
    let shape = crate::quantized_gemma4::Gemma4Shape::from_config(config)?;
    let mut shapes = BTreeMap::new();
    let mut total = 0u64;
    for (prefix, output) in shape.adapter_targets() {
        if adapter.rank > shape.hidden.min(output) {
            return Err(error("adapter rank exceeds base dimensions"));
        }
        shapes.insert(format!("{prefix}.lora_A"), [adapter.rank, shape.hidden]);
        shapes.insert(format!("{prefix}.lora_B"), [output, adapter.rank]);
        total += (adapter.rank * (shape.hidden + output) * 4) as u64;
    }
    if total > MAX_ADAPTER_BYTES {
        return Err(error("adapter tensor payload exceeds 128 MB"));
    }
    Ok(shapes)
}

impl ModelShape {
    /// Qwen3 states head_dim. Llama derives it as hidden_size / num_attention_heads.
    fn head_dim(&self) -> Option<usize> {
        match self.model_type.as_str() {
            "qwen3" => self.head_dim,
            "llama" if self.num_attention_heads > 0 => {
                let derived = self.hidden_size / self.num_attention_heads;
                (self.hidden_size.is_multiple_of(self.num_attention_heads)
                    && self.head_dim.is_none_or(|stated| stated == derived))
                .then_some(derived)
            }
            _ => None,
        }
    }
}

pub(crate) fn expected_shapes(
    config: &[u8],
    adapter: &AdapterConfig,
) -> Result<BTreeMap<String, [usize; 2]>, ValidationError> {
    adapter.validate()?;
    let text = std::str::from_utf8(config).map_err(|_| error("invalid adapter base config"))?;
    let model: ModelShape =
        tack_core::parse_json(text).map_err(|_| error("invalid adapter base config"))?;
    if model.model_type == crate::quantized_gemma4::MODEL_TYPE {
        return gemma4_shapes(config, adapter);
    }
    let head_dim = model.head_dim().unwrap_or(0);
    if !(1..=128).contains(&model.num_hidden_layers)
        || !(1..=16_384).contains(&model.hidden_size)
        || !(1..=256).contains(&model.num_attention_heads)
        || !(1..=256).contains(&model.num_key_value_heads)
        || model.num_key_value_heads > model.num_attention_heads
        || !model
            .num_attention_heads
            .is_multiple_of(model.num_key_value_heads)
        || !(1..=512).contains(&head_dim)
    {
        return Err(error("unsupported adapter base dimensions"));
    }
    let mut shapes = BTreeMap::new();
    let mut total = 0u64;
    for layer in 0..model.num_hidden_layers {
        for (projection, heads) in [
            ("q_proj", model.num_attention_heads),
            ("v_proj", model.num_key_value_heads),
        ] {
            let output = heads * head_dim;
            if adapter.rank > model.hidden_size.min(output) {
                return Err(error("adapter rank exceeds base dimensions"));
            }
            let prefix = format!("model.layers.{layer}.self_attn.{projection}");
            shapes.insert(
                format!("{prefix}.lora_A"),
                [adapter.rank, model.hidden_size],
            );
            shapes.insert(format!("{prefix}.lora_B"), [output, adapter.rank]);
            total += (adapter.rank * (model.hidden_size + output) * 4) as u64;
        }
    }
    if total > MAX_ADAPTER_BYTES {
        return Err(error("adapter tensor payload exceeds 128 MB"));
    }
    Ok(shapes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorHeader {
    dtype: String,
    shape: [usize; 2],
    data_offsets: [usize; 2],
}

pub(crate) fn verify_bytes(
    bytes: &[u8],
    model_config: &[u8],
    adapter: &AdapterConfig,
) -> Result<(), ValidationError> {
    if bytes.len() < 8 || bytes.len() as u64 > MAX_ADAPTER_BYTES {
        return Err(error("invalid adapter file size"));
    }
    let size = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if size == 0 || size > 16_000_000 || size > (bytes.len() - 8) as u64 {
        return Err(error("invalid adapter header size"));
    }
    let offset = 8 + size as usize;
    let text = std::str::from_utf8(&bytes[8..offset])
        .map_err(|_| error("invalid adapter header encoding"))?;
    let header: BTreeMap<String, TensorHeader> = tack_core::parse_json(text)
        .map_err(|_| error("invalid or duplicate adapter tensor header"))?;
    let shapes = expected_shapes(model_config, adapter)?;
    if !header.keys().eq(shapes.keys()) {
        return Err(error("adapter tensor names differ from exact target set"));
    }
    let payload = &bytes[offset..];
    let mut ranges = Vec::new();
    for (name, entry) in &header {
        let shape = shapes[name];
        let [start, end] = entry.data_offsets;
        if entry.dtype != "F32"
            || entry.shape != shape
            || start > end
            || end > payload.len()
            || end - start != shape[0] * shape[1] * 4
        {
            return Err(error("adapter tensor dtype, shape, or offsets differ"));
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    let mut position = 0;
    for (start, end) in ranges {
        if start != position {
            return Err(error("adapter tensor offsets have gaps or overlap"));
        }
        position = end;
    }
    if position != payload.len() {
        return Err(error("adapter tensor payload has trailing bytes"));
    }
    if payload
        .as_chunks::<4>()
        .0
        .iter()
        .any(|chunk| !f32::from_le_bytes(*chunk).is_finite())
    {
        return Err(error("adapter contains nonfinite tensor values"));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    pub(crate) const CONFIG: &[u8] = br#"{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2}"#;
    pub(crate) fn config() -> AdapterConfig {
        AdapterConfig {
            format: "tack-qwen3-lora-v1".into(),
            rank: 1,
            alpha: 2.0,
            targets: vec!["q_proj".into(), "v_proj".into()],
        }
    }
    pub(crate) fn fixture() -> Vec<u8> {
        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, shape) in expected_shapes(CONFIG, &config()).unwrap() {
            let start = payload.len();
            for _ in 0..shape[0] * shape[1] {
                payload.extend(0.25f32.to_le_bytes());
            }
            header.insert(
                name,
                json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
            );
        }
        encode(json!(header), &payload)
    }
    fn encode(header: serde_json::Value, payload: &[u8]) -> Vec<u8> {
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut result = (header.len() as u64).to_le_bytes().to_vec();
        result.extend(header);
        result.extend(payload);
        result
    }
    #[test]
    fn adapter_identity_matches_python_and_rejects_invalid_config() {
        let mut cfg = config();
        cfg.rank = 8;
        cfg.alpha = 16.0;
        assert_eq!(
            cfg.weights_identity(&"a".repeat(64), &"b".repeat(64))
                .unwrap(),
            "cd0565b2ea248470590de6c1214ce1f94ff1320c3a4e7249b9cfd35986c232ff"
        );
        // Shared with tools/tests/test_merge_adapter.py GOLDEN_IDENTITY.
        cfg.rank = 2;
        cfg.alpha = 4.0;
        assert_eq!(
            cfg.weights_identity(&"1".repeat(64), &"2".repeat(64))
                .unwrap(),
            "baddfaa5a61ab60de85ce607ff00e92f38531b58ff3a480051e45ec64af40917"
        );
        assert!(cfg.weights_identity("bad", &"b".repeat(64)).is_err());
        for rank in [0, 33] {
            cfg.rank = rank;
            assert!(cfg.validate().is_err());
        }
        cfg.rank = 1;
        for alpha in [0.0, f64::NAN, f64::INFINITY, 65.0] {
            cfg.alpha = alpha;
            assert!(cfg.validate().is_err());
        }
        assert!(tack_core::parse_json::<AdapterConfig>(
            r#"{"format":"tack-qwen3-lora-v1","rank":1,"alpha":2,"targets":["q_proj","v_proj"]}"#
        )
        .is_err());
    }
    #[test]
    fn llama_base_derives_head_dim_and_other_families_fail() {
        let shapes = |text: &str| expected_shapes(text.as_bytes(), &config());
        let llama = |extra: &str| {
            format!(
                r#"{{"model_type":"llama","num_hidden_layers":1,"hidden_size":4,"num_attention_heads":2,"num_key_value_heads":1{extra}}}"#
            )
        };
        let derived = shapes(&llama("")).unwrap();
        assert_eq!(derived["model.layers.0.self_attn.q_proj.lora_B"], [4, 1]);
        assert_eq!(derived["model.layers.0.self_attn.v_proj.lora_B"], [2, 1]);
        assert_eq!(shapes(&llama(r#","head_dim":2"#)).unwrap(), derived);
        // A stated head_dim must equal hidden / heads, and hidden must divide.
        assert!(shapes(&llama(r#","head_dim":4"#)).is_err());
        assert!(shapes(&llama("").replace(r#""hidden_size":4"#, r#""hidden_size":5"#)).is_err());
        assert!(shapes(&llama("").replace("llama", "gpt2")).is_err());
        // Qwen3 must state head_dim.
        let qwen = std::str::from_utf8(CONFIG).unwrap();
        assert!(shapes(qwen).is_ok());
        assert!(shapes(&qwen.replace(r#","head_dim":2"#, "")).is_err());
    }
    #[test]
    fn gemma4_targets_follow_layer_heads_and_skip_shared_values() {
        let config = crate::test_support::GEMMA4_CONFIG;
        let shapes = expected_shapes(config.as_bytes(), &config_with_rank(2)).unwrap();
        // Golden vector shared with tools/tests/test_merge_adapter.py.
        let names: Vec<_> = shapes
            .iter()
            .map(|(name, shape)| format!("{name}={}x{}", shape[0], shape[1]))
            .collect();
        let prefix = "model.language_model.layers";
        let mut expected = Vec::new();
        for (layer, q, v) in [
            (0, 64, Some(32)),
            (1, 64, Some(32)),
            (2, 128, Some(64)),
            (3, 64, None),
            (4, 128, None),
        ] {
            expected.push(format!("{prefix}.{layer}.self_attn.q_proj.lora_A=2x64"));
            expected.push(format!("{prefix}.{layer}.self_attn.q_proj.lora_B={q}x2"));
            if let Some(v) = v {
                expected.push(format!("{prefix}.{layer}.self_attn.v_proj.lora_A=2x64"));
                expected.push(format!("{prefix}.{layer}.self_attn.v_proj.lora_B={v}x2"));
            }
        }
        expected.sort();
        assert_eq!(names, expected);
        // An invalid Gemma 4 text config fails before any shape exists.
        for (from, to) in [
            (r#""num_kv_shared_layers":2"#, r#""num_kv_shared_layers":4"#),
            (
                r#""model_type":"gemma4_text""#,
                r#""model_type":"gemma3_text""#,
            ),
            (r#""global_head_dim":32"#, r#""global_head_dim":31"#),
        ] {
            let changed = config.replace(from, to);
            assert_ne!(changed, config);
            assert!(expected_shapes(changed.as_bytes(), &config_with_rank(2)).is_err());
        }
        // Rank cannot exceed the smallest target, the 32-row sliding v_proj.
        assert!(expected_shapes(config.as_bytes(), &config_with_rank(32)).is_ok());
        let narrow = config.replace(r#""head_dim":16"#, r#""head_dim":8"#);
        assert!(expected_shapes(narrow.as_bytes(), &config_with_rank(32))
            .unwrap_err()
            .0
            .contains("rank exceeds"));
    }

    fn config_with_rank(rank: usize) -> AdapterConfig {
        AdapterConfig { rank, ..config() }
    }

    #[test]
    fn adapter_bytes_reject_wrong_names_shapes_offsets_types_and_nonfinite_values() {
        let good = fixture();
        assert!(verify_bytes(&good, CONFIG, &config()).is_ok());
        let n = u64::from_le_bytes(good[..8].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&good[8..8 + n]).unwrap();
        let payload = &good[8 + n..];
        for field in ["dtype", "shape", "data_offsets"] {
            let mut bad = header.clone();
            let first = bad.as_object_mut().unwrap().values_mut().next().unwrap();
            first[field] = match field {
                "dtype" => json!("F64"),
                "shape" => json!([1, 3]),
                _ => json!([1, 9]),
            };
            assert!(verify_bytes(&encode(bad, payload), CONFIG, &config()).is_err());
        }
        let mut missing = header.clone();
        let first = missing.as_object().unwrap().keys().next().unwrap().clone();
        missing.as_object_mut().unwrap().remove(&first);
        assert!(verify_bytes(&encode(missing, payload), CONFIG, &config()).is_err());
        let mut nan = good.clone();
        nan[8 + n..12 + n].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(verify_bytes(&nan, CONFIG, &config()).is_err());
        let mut duplicate = br#"{"same":{},"same":{}}"#.to_vec();
        let mut raw = (duplicate.len() as u64).to_le_bytes().to_vec();
        raw.append(&mut duplicate);
        assert!(verify_bytes(&raw, CONFIG, &config()).is_err());
        assert!(verify_bytes(&16_000_001u64.to_le_bytes(), CONFIG, &config()).is_err());
    }
}

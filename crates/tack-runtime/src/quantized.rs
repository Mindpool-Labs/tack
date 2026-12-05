//! Quantized GGUF release bundles. The manifest binds the GGUF bytes, the quantization
//! format, and the source weight lineage into one weight identity, so a calibration fit
//! for F32 weights cannot validate against quantized weights, or the reverse.
use super::{
    adapter, digest, error, open_regular_file, AdapterConfig, FilePin, LocalTokenizer, Manifest,
    ModelPin,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use tack_core::ValidationError;

pub const RELEASE_FORMAT: &str = "tack-release-v1";
pub const RELEASE_MANIFEST_FILE: &str = "release.json";
pub const RELEASE_WEIGHTS_FILE: &str = "model.gguf";
pub const QUANTIZATION_FORMATS: [&str; 2] = ["gguf-q4_k_m-v1", "gguf-q8_0-v1"];
const MAX_RELEASE_WEIGHTS_BYTES: u64 = 10_000_000_000;
const MAX_RELEASE_MANIFEST_BYTES: u64 = 1_048_576;
const INDEX_FILE: &str = "model.safetensors.index.json";
pub(crate) const HASH_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseFile {
    pub size: u64,
    pub sha256: String,
}

/// Provenance of an adapter folded into the release weights before quantization.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseAdapter {
    pub config: AdapterConfig,
    pub size: u64,
    pub sha256: String,
    pub training_manifest_sha256: String,
    pub merged_manifest_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseManifestV1 {
    pub format: String,
    pub base_model: String,
    pub base_revision: String,
    pub base_weights_sha256: String,
    pub adapter: Option<ReleaseAdapter>,
    pub quantization_format: String,
    pub weights: ReleaseFile,
    /// Must equal every pinned base metadata file except the safetensors index.
    pub metadata: BTreeMap<String, ReleaseFile>,
    pub quality_accepted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReleaseIdentity {
    pub format: &'static str,
    pub release_manifest_sha256: String,
    pub quantization_format: String,
    pub weights_file_size: u64,
    pub weights_file_sha256: String,
    /// Base weights, or the base plus adapter identity, before merging and quantization.
    pub source_weights_sha256: String,
    /// The identity bound into calibration.
    pub weights_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_manifest_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merged_manifest_sha256: Option<String>,
    pub quality_accepted: bool,
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Releases with an adapter also bind its exact byte size and the merge evidence, so two
/// releases that disagree on merge lineage never share a calibration identity.
pub(crate) fn quantized_weights_identity(
    quantization_format: &str,
    weights: &ReleaseFile,
    source_weights_sha256: &str,
    adapter: Option<&ReleaseAdapter>,
) -> String {
    let mut content = format!(
        "tack-quantized-weight-set-v1\nquantization_format\t{quantization_format}\nweights\t{RELEASE_WEIGHTS_FILE}\t{}\t{}\nsource\t{source_weights_sha256}\n",
        weights.size, weights.sha256
    );
    if let Some(adapter) = adapter {
        content.push_str(&format!(
            "adapter\t{}\t{}\ntraining_manifest\t{}\nmerged_manifest\t{}\n",
            adapter.size,
            adapter.sha256,
            adapter.training_manifest_sha256,
            adapter.merged_manifest_sha256
        ));
    }
    digest(content.as_bytes())
}

impl ReleaseManifestV1 {
    pub(crate) fn validate(
        &self,
        base: &ModelPin,
        manifest_sha256: String,
    ) -> Result<ReleaseIdentity, ValidationError> {
        if self.format != RELEASE_FORMAT || self.quality_accepted {
            return Err(error("unsupported release format or quality claim"));
        }
        if !crate::is_decoder_family(&base.model_type) {
            return Err(error(
                "quantized releases require a pinned Qwen3, Llama, or Gemma4 base",
            ));
        }
        if self.base_revision != base.revision
            || self.base_weights_sha256 != base.base_weights_sha256()?
        {
            return Err(error("release base identity mismatch"));
        }
        if !QUANTIZATION_FORMATS.contains(&self.quantization_format.as_str()) {
            return Err(error("unsupported quantization format"));
        }
        if !(1..=MAX_RELEASE_WEIGHTS_BYTES).contains(&self.weights.size)
            || !is_sha256(&self.weights.sha256)
        {
            return Err(error("invalid release weights pin"));
        }
        let expected: BTreeMap<_, _> = base
            .files
            .iter()
            .filter(|(name, pin)| pin.role == "metadata" && name.as_str() != INDEX_FILE)
            .map(|(name, pin)| {
                (
                    name.clone(),
                    ReleaseFile {
                        size: pin.size,
                        sha256: pin.sha256.clone(),
                    },
                )
            })
            .collect();
        if self.metadata != expected {
            return Err(error("release metadata differs from pinned base metadata"));
        }
        let source = match &self.adapter {
            None => self.base_weights_sha256.clone(),
            Some(release_adapter) => {
                if !(1..=adapter::MAX_ADAPTER_BYTES).contains(&release_adapter.size)
                    || ![
                        &release_adapter.sha256,
                        &release_adapter.training_manifest_sha256,
                        &release_adapter.merged_manifest_sha256,
                    ]
                    .iter()
                    .all(|value| is_sha256(value))
                {
                    return Err(error("invalid release adapter provenance"));
                }
                release_adapter
                    .config
                    .weights_identity(&self.base_weights_sha256, &release_adapter.sha256)?
            }
        };
        Ok(ReleaseIdentity {
            format: RELEASE_FORMAT,
            release_manifest_sha256: manifest_sha256,
            quantization_format: self.quantization_format.clone(),
            weights_file_size: self.weights.size,
            weights_file_sha256: self.weights.sha256.clone(),
            weights_sha256: quantized_weights_identity(
                &self.quantization_format,
                &self.weights,
                &source,
                self.adapter.as_ref(),
            ),
            source_weights_sha256: source,
            training_manifest_sha256: self
                .adapter
                .as_ref()
                .map(|item| item.training_manifest_sha256.clone()),
            merged_manifest_sha256: self
                .adapter
                .as_ref()
                .map(|item| item.merged_manifest_sha256.clone()),
            quality_accepted: false,
        })
    }
}

fn builtin_models() -> Result<Manifest, ValidationError> {
    let models: Manifest = tack_core::parse_json(include_str!("../../../tools/models.json"))
        .map_err(|_| error("invalid built-in model manifest"))?;
    if models.version != 1 {
        return Err(error("unsupported model manifest"));
    }
    Ok(models)
}

impl LocalTokenizer {
    /// Load a relocatable quantized release directory. Weight bytes are verified against
    /// the manifest when the checkpoint loads, as for the other loaders.
    ///
    /// Without an external pin, `release.json` describes its own GGUF hash: anyone who can
    /// write the directory can replace both the GGUF and the manifest. The release identity
    /// still binds the exact GGUF bytes, quantization format, and merge lineage, so a
    /// `CalibrationArtifact` or `ConfidenceFit` for other bytes or lineage fails to validate.
    /// Use `load_release_pinned` when the caller holds the expected manifest digest.
    pub fn load_release(folder: &Path) -> Result<Self, ValidationError> {
        Self::load_release_from(folder, &builtin_models()?, None)
    }

    /// As `load_release`, but the SHA-256 of the `release.json` bytes must equal
    /// `expected_release_manifest_sha256` before the manifest is parsed.
    pub fn load_release_pinned(
        folder: &Path,
        expected_release_manifest_sha256: &str,
    ) -> Result<Self, ValidationError> {
        if !is_sha256(expected_release_manifest_sha256) {
            return Err(error(
                "release manifest pin must be a lowercase SHA-256 value",
            ));
        }
        Self::load_release_from(
            folder,
            &builtin_models()?,
            Some(expected_release_manifest_sha256),
        )
    }

    pub(crate) fn load_release_from(
        folder: &Path,
        models: &Manifest,
        expected_manifest_sha256: Option<&str>,
    ) -> Result<Self, ValidationError> {
        if folder.is_symlink() || !folder.is_dir() {
            return Err(error("release must be a regular directory"));
        }
        let path = folder.join(RELEASE_MANIFEST_FILE);
        if path.is_symlink() || !path.is_file() {
            return Err(error("missing or symlink release manifest"));
        }
        let mut bytes = Vec::new();
        open_regular_file(&path)?
            .take(MAX_RELEASE_MANIFEST_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| error("cannot read release manifest"))?;
        if bytes.len() as u64 > MAX_RELEASE_MANIFEST_BYTES {
            return Err(error("release manifest exceeds 1 MiB"));
        }
        let manifest_sha256 = digest(&bytes);
        if expected_manifest_sha256.is_some_and(|expected| expected != manifest_sha256) {
            return Err(error("release manifest differs from its external pin"));
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| error("invalid release UTF-8"))?;
        let release: ReleaseManifestV1 =
            tack_core::parse_json(text).map_err(|_| error("invalid release manifest JSON"))?;
        let base = models
            .models
            .get(&release.base_model)
            .ok_or_else(|| error("unknown release base model"))?;
        Self::from_release(&release, base, folder, manifest_sha256)
    }

    pub(crate) fn from_release(
        release: &ReleaseManifestV1,
        base: &ModelPin,
        folder: &Path,
        manifest_sha256: String,
    ) -> Result<Self, ValidationError> {
        let identity = release.validate(base, manifest_sha256)?;
        let files = release
            .metadata
            .iter()
            .map(|(name, file)| {
                (
                    name.clone(),
                    FilePin {
                        size: file.size,
                        sha256: file.sha256.clone(),
                        role: "metadata".into(),
                    },
                )
            })
            .collect();
        let pin = ModelPin {
            revision: base.revision.clone(),
            model_type: base.model_type.clone(),
            chat_profile: base.chat_profile.clone(),
            shard_payload: None,
            adapter: None,
            files,
        };
        Self::from_verified_folder(
            &release.base_model,
            pin,
            folder.into(),
            None,
            Some(identity),
        )
    }
}

/// Identity of one open file: any write or replacement through another path changes it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct FileState {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    inode: (u64, u64, i64, i64),
}

pub(crate) fn file_state(file: &File) -> Result<FileState, ValidationError> {
    let metadata = file
        .metadata()
        .map_err(|_| error("cannot inspect model.gguf"))?;
    if !metadata.is_file() {
        return Err(error("model.gguf must be a regular file"));
    }
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Ok(FileState {
        len: metadata.len(),
        modified: metadata.modified().ok(),
        #[cfg(unix)]
        inode: (
            metadata.dev(),
            metadata.ino(),
            metadata.ctime(),
            metadata.ctime_nsec(),
        ),
    })
}

/// Stream the open file once in fixed chunks. Only the exact pinned bytes pass, and
/// the file is rewound for parsing through the same descriptor.
pub(crate) fn verify_open_file(
    file: &mut File,
    size: u64,
    sha256: &str,
) -> Result<FileState, ValidationError> {
    let state = file_state(file)?;
    if state.len != size {
        return Err(error("model file size mismatch: model.gguf"));
    }
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; HASH_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|_| error("cannot read model file"))?;
        if count == 0 {
            break;
        }
        total += count as u64;
        if total > size {
            return Err(error("model file size mismatch: model.gguf"));
        }
        hasher.update(&buffer[..count]);
    }
    if total != size || format!("{:x}", hasher.finalize()) != sha256 {
        return Err(error("model file checksum mismatch: model.gguf"));
    }
    if file_state(file)? != state {
        return Err(error("model.gguf changed while it was verified"));
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|_| error("cannot rewind model.gguf"))?;
    Ok(state)
}

impl LocalTokenizer {
    /// Stream `model.gguf` once and check the pinned size and SHA-256 from the release
    /// manifest. The GGUF is not parsed; checkpoint loading still verifies it again.
    pub fn verify_release_weights(&self) -> Result<&ReleaseIdentity, ValidationError> {
        let release = self
            .release
            .as_ref()
            .ok_or_else(|| error("not a quantized release"))?;
        let path = self.folder.join(RELEASE_WEIGHTS_FILE);
        if path.is_symlink() || !path.is_file() {
            return Err(error("missing or symlink model file: model.gguf"));
        }
        let mut file = open_regular_file(&path)?;
        verify_open_file(
            &mut file,
            release.weights_file_size,
            &release.weights_file_sha256,
        )?;
        Ok(release)
    }
}

#[cfg(feature = "checkpoint")]
pub(crate) mod backend {
    use super::{
        file_state, verify_open_file, ReleaseIdentity, HASH_CHUNK_BYTES, RELEASE_WEIGHTS_FILE,
    };
    use crate::{
        checked_file,
        checkpoint::KvLayout,
        error, open_regular_file,
        quantized_gemma4::{self as gemma4, model::Gemma4Model, Gemma4Shape},
        LocalTokenizer,
    };
    use candle_core::{
        quantized::{gguf_file, GgmlDType},
        Device,
    };
    use candle_transformers::models::{quantized_llama, quantized_qwen3};
    use std::{
        collections::BTreeMap,
        io::{BufReader, Read, Seek},
    };
    use tack_core::ValidationError;

    // RawInterleavedKvCache preallocates this many positions per layer on CPU.
    const CPU_RAW_CACHE_POSITIONS: u64 = 4096;
    // llama-quantize stores a matrix as a K-quant only when its row length is whole blocks.
    const K_QUANT_BLOCK: usize = 256;

    /// The GGUF layouts this loader accepts. The name is the config.json `model_type`,
    /// the GGUF `general.architecture`, and the prefix of every hyperparameter key.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Family {
        Qwen3,
        Llama,
        Gemma4,
    }

    impl Family {
        fn parse(model_type: &str) -> Option<Self> {
            match model_type {
                "qwen3" => Some(Self::Qwen3),
                "llama" => Some(Self::Llama),
                gemma4::MODEL_TYPE => Some(Self::Gemma4),
                _ => None,
            }
        }

        fn architecture(self) -> &'static str {
            match self {
                Self::Qwen3 => "qwen3",
                Self::Llama => "llama",
                Self::Gemma4 => gemma4::MODEL_TYPE,
            }
        }

        fn label(self) -> &'static str {
            match self {
                Self::Qwen3 => "Qwen3",
                Self::Llama => "Llama",
                Self::Gemma4 => "Gemma4",
            }
        }
    }

    pub(crate) enum Weights {
        Qwen3(Box<quantized_qwen3::ModelWeights>),
        Llama(Box<quantized_llama::ModelWeights>),
        Gemma4(Box<Gemma4Model>),
    }

    fn config_family(config: &[u8]) -> Result<Family, ValidationError> {
        let value: serde_json::Value =
            serde_json::from_slice(config).map_err(|_| error("invalid release config.json"))?;
        value["model_type"]
            .as_str()
            .and_then(Family::parse)
            .ok_or_else(|| {
                error("quantized releases require a Qwen3, Llama, or Gemma4 configuration")
            })
    }

    pub(crate) fn load(
        local: &LocalTokenizer,
        release: &ReleaseIdentity,
        device: &Device,
    ) -> Result<(Weights, KvLayout), ValidationError> {
        let config = checked_file(
            &local.folder,
            "config.json",
            &local.pin.files["config.json"],
        )?;
        if config_family(&config)?.architecture() != local.pin.model_type {
            return Err(error(
                "release config.json differs from the pinned base type",
            ));
        }
        let path = local.folder.join(RELEASE_WEIGHTS_FILE);
        if path.is_symlink() || !path.is_file() {
            return Err(error("missing or symlink model file: model.gguf"));
        }
        // One descriptor is hashed, parsed, and loaded; the GGUF is never held in memory.
        let mut file = open_regular_file(&path)?;
        let state = verify_open_file(
            &mut file,
            release.weights_file_size,
            &release.weights_file_sha256,
        )?;
        let witness = file
            .try_clone()
            .map_err(|_| error("cannot inspect model.gguf"))?;
        let unchanged = || {
            if file_state(&witness)? != state {
                return Err(error("model.gguf changed after verification"));
            }
            Ok(())
        };
        let mut reader = BufReader::with_capacity(HASH_CHUNK_BYTES, &mut file);
        load_reader(
            &mut reader,
            state.len,
            &config,
            &release.quantization_format,
            device,
            &unchanged,
        )
    }

    #[cfg(test)]
    pub(crate) fn load_bytes(
        bytes: Vec<u8>,
        config: &[u8],
        quantization_format: &str,
        device: &Device,
    ) -> Result<(Weights, KvLayout), ValidationError> {
        let len = bytes.len() as u64;
        let mut reader = std::io::Cursor::new(bytes);
        load_reader(
            &mut reader,
            len,
            config,
            quantization_format,
            device,
            &|| Ok(()),
        )
    }

    /// Every header, shape, and byte-span check passes before any tensor is read.
    fn load_reader<R: Read + Seek>(
        reader: &mut R,
        file_len: u64,
        config: &[u8],
        quantization_format: &str,
        device: &Device,
        unchanged: &dyn Fn() -> Result<(), ValidationError>,
    ) -> Result<(Weights, KvLayout), ValidationError> {
        let content = gguf_file::Content::read(reader).map_err(|_| error("invalid GGUF header"))?;
        if config_family(config)? == Family::Gemma4 {
            let shape = Gemma4Shape::from_config(config)?;
            let layout = gemma4::gguf::validate(&content, file_len, &shape, quantization_format)?;
            unchanged()?;
            let model = Gemma4Model::from_gguf(&shape, &content, reader, device)?;
            unchanged()?;
            return Ok((Weights::Gemma4(Box::new(model)), layout));
        }
        let (family, layout) = validate(&content, file_len, config, quantization_format, device)?;
        unchanged()?;
        let model = match family {
            Family::Qwen3 => quantized_qwen3::ModelWeights::from_gguf(content, reader, device)
                .map(|model| Weights::Qwen3(Box::new(model))),
            Family::Llama => quantized_llama::ModelWeights::from_gguf(content, reader, device)
                .map(|model| Weights::Llama(Box::new(model))),
            Family::Gemma4 => unreachable!("Gemma4 releases return above"),
        }
        .map_err(|_| {
            error(format!(
                "quantized {} tensor loading failed",
                family.label()
            ))
        })?;
        unchanged()?;
        Ok((model, layout))
    }

    struct Shape {
        family: Family,
        layers: usize,
        hidden: usize,
        intermediate: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        context: usize,
        vocab: usize,
        tied: bool,
        rope_theta: f64,
        rms_norm_eps: f64,
    }

    fn config_shape(config: &[u8]) -> Result<Shape, ValidationError> {
        let value: serde_json::Value =
            serde_json::from_slice(config).map_err(|_| error("invalid release config.json"))?;
        let family = config_family(config)?;
        if family == Family::Gemma4 {
            return Err(error("Gemma4 releases use their own layout"));
        }
        let label = family.label();
        let invalid = |name: &str| error(format!("invalid {label} configuration {name}"));
        let field = |name: &str| {
            value[name]
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|x| *x > 0)
                .ok_or_else(|| invalid(name))
        };
        let real = |name: &str| {
            value[name]
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| invalid(name))
        };
        let (hidden, heads, kv_heads) = (
            field("hidden_size")?,
            field("num_attention_heads")?,
            field("num_key_value_heads")?,
        );
        let head_dim = match family {
            Family::Gemma4 => unreachable!("config_shape rejects Gemma4 above"),
            Family::Qwen3 => field("head_dim")?,
            Family::Llama => {
                // The Llama loader takes head_dim as hidden / heads, rotates it in pairs,
                // and repeats each key-value head heads / kv_heads times.
                let derived = hidden / heads;
                if !hidden.is_multiple_of(heads) || !derived.is_multiple_of(2) {
                    return Err(invalid("hidden_size"));
                }
                if !heads.is_multiple_of(kv_heads) {
                    return Err(invalid("num_key_value_heads"));
                }
                if !value["head_dim"].is_null() && field("head_dim")? != derived {
                    return Err(invalid("head_dim"));
                }
                // Features the GGUF layout and the loader do not carry.
                if !value["rope_scaling"].is_null() {
                    return Err(invalid("rope_scaling"));
                }
                for name in ["attention_bias", "mlp_bias"] {
                    if !value[name].is_null() && value[name] != false {
                        return Err(invalid(name));
                    }
                }
                if !value["hidden_act"].is_null() && value["hidden_act"] != "silu" {
                    return Err(invalid("hidden_act"));
                }
                derived
            }
        };
        Ok(Shape {
            family,
            layers: field("num_hidden_layers")?,
            hidden,
            intermediate: field("intermediate_size")?,
            heads,
            kv_heads,
            head_dim,
            context: field("max_position_embeddings")?,
            vocab: field("vocab_size")?,
            tied: value["tie_word_embeddings"]
                .as_bool()
                .ok_or_else(|| invalid("tie_word_embeddings"))?,
            rope_theta: real("rope_theta")?,
            rms_norm_eps: real("rms_norm_eps")?,
        })
    }

    /// Exact tensor shapes in candle's row-major order, derived from config.json only.
    fn expected_tensors(shape: &Shape) -> Result<BTreeMap<String, Vec<usize>>, ValidationError> {
        let label = shape.family.label();
        let product = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| error(format!("{label} configuration dimensions overflow")))
        };
        let q = product(shape.heads, shape.head_dim)?;
        let kv = product(shape.kv_heads, shape.head_dim)?;
        let (hidden, inter) = (shape.hidden, shape.intermediate);
        let mut tensors = BTreeMap::from([
            ("token_embd.weight".to_string(), vec![shape.vocab, hidden]),
            ("output_norm.weight".to_string(), vec![hidden]),
        ]);
        if !shape.tied {
            tensors.insert("output.weight".into(), vec![shape.vocab, hidden]);
        }
        let mut parts = vec![
            ("attn_norm", vec![hidden]),
            ("ffn_norm", vec![hidden]),
            ("attn_q", vec![q, hidden]),
            ("attn_k", vec![kv, hidden]),
            ("attn_v", vec![kv, hidden]),
            ("attn_output", vec![hidden, q]),
            ("ffn_gate", vec![inter, hidden]),
            ("ffn_up", vec![inter, hidden]),
            ("ffn_down", vec![hidden, inter]),
        ];
        // Only Qwen3 normalizes each query and key head.
        if shape.family == Family::Qwen3 {
            parts.push(("attn_q_norm", vec![shape.head_dim]));
            parts.push(("attn_k_norm", vec![shape.head_dim]));
        }
        for layer in 0..shape.layers {
            for (part, dims) in &parts {
                tensors.insert(format!("blk.{layer}.{part}.weight"), dims.clone());
            }
        }
        Ok(tensors)
    }

    pub(crate) fn expected_file_type(
        quantization_format: &str,
    ) -> Result<(u32, GgmlDType), ValidationError> {
        // llama.cpp LLAMA_FTYPE_MOSTLY_* values.
        match quantization_format {
            "gguf-q4_k_m-v1" => Ok((15, GgmlDType::Q4K)),
            "gguf-q8_0-v1" => Ok((7, GgmlDType::Q8_0)),
            _ => Err(error("unsupported quantization format")),
        }
    }

    /// `columns` is the row length of the matrix. For a Llama or Gemma4 Q4_K_M release, a
    /// row that is not whole K-quant blocks must hold the llama-quantize fallback of its K
    /// type: Q4_K -> Q5_0, Q5_K -> Q5_1, Q6_K -> Q8_0. Qwen3 rows never take a fallback.
    pub(crate) fn allowed_matrix_dtype(
        family: Family,
        quantization_format: &str,
        dtype: GgmlDType,
        columns: usize,
    ) -> bool {
        match quantization_format {
            "gguf-q4_k_m-v1" => {
                if family != Family::Qwen3 && !columns.is_multiple_of(K_QUANT_BLOCK) {
                    matches!(dtype, GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0)
                } else {
                    matches!(dtype, GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K)
                }
            }
            "gguf-q8_0-v1" => dtype == GgmlDType::Q8_0,
            _ => false,
        }
    }

    /// Every tensor's encoded bytes must lie inside the file, after the header, and apart
    /// from every other tensor.
    pub(crate) fn validate_spans(
        content: &gguf_file::Content,
        file_len: u64,
    ) -> Result<(), ValidationError> {
        let start = content.tensor_data_offset;
        let payload = file_len
            .checked_sub(start)
            .ok_or_else(|| error("GGUF tensor data starts outside the file"))?;
        let mut spans = Vec::with_capacity(content.tensor_infos.len());
        let mut total = 0u64;
        for (name, info) in &content.tensor_infos {
            let elements = info.shape.elem_count();
            let block = info.ggml_dtype.block_size();
            if elements == 0 || !elements.is_multiple_of(block) {
                return Err(error(format!(
                    "GGUF tensor {name} is not whole quantization blocks"
                )));
            }
            let bytes = ((elements / block) as u64)
                .checked_mul(info.ggml_dtype.type_size() as u64)
                .ok_or_else(|| error(format!("GGUF tensor {name} size overflows")))?;
            let begin = start
                .checked_add(info.offset)
                .ok_or_else(|| error(format!("GGUF tensor {name} offset overflows")))?;
            let end = begin
                .checked_add(bytes)
                .filter(|end| *end <= file_len)
                .ok_or_else(|| error(format!("GGUF tensor {name} bytes lie outside the file")))?;
            total = total
                .checked_add(bytes)
                .filter(|total| *total <= payload)
                .ok_or_else(|| error("GGUF tensor bytes exceed the file payload"))?;
            spans.push((begin, end, name));
        }
        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(error(format!(
                    "GGUF tensors {} and {} overlap",
                    pair[0].2, pair[1].2
                )));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn validate_content(
        content: &gguf_file::Content,
        file_len: u64,
        config: &[u8],
        quantization_format: &str,
        device: &Device,
    ) -> Result<KvLayout, ValidationError> {
        if config_family(config)? == Family::Gemma4 {
            let shape = Gemma4Shape::from_config(config)?;
            return gemma4::gguf::validate(content, file_len, &shape, quantization_format);
        }
        validate(content, file_len, config, quantization_format, device).map(|(_, layout)| layout)
    }

    fn validate(
        content: &gguf_file::Content,
        file_len: u64,
        config: &[u8],
        quantization_format: &str,
        device: &Device,
    ) -> Result<(Family, KvLayout), ValidationError> {
        let shape = config_shape(config)?;
        let family = shape.family;
        let architecture = family.architecture();
        let (file_type, primary) = expected_file_type(quantization_format)?;
        let metadata = &content.metadata;
        let text = |key: &str| metadata.get(key).and_then(|value| value.to_string().ok());
        let number = |key: &str| {
            metadata
                .get(key)
                .and_then(|value| value.to_u32().ok())
                .map(|value| value as usize)
        };
        if text("general.architecture").map(String::as_str) != Some(architecture) {
            return Err(error(format!("GGUF architecture must be {architecture}")));
        }
        if number("general.file_type") != Some(file_type as usize) {
            return Err(error(
                "GGUF file type differs from the release quantization",
            ));
        }
        // Without general.dtype = 0 the pinned Qwen3 loader computes RoPE tables in F16.
        // The Llama loader always computes them in F32.
        if family == Family::Qwen3 && number("general.dtype") != Some(0) {
            return Err(error("GGUF must declare F32 compute (general.dtype = 0)"));
        }
        let mut required = vec![
            ("block_count", shape.layers),
            ("embedding_length", shape.hidden),
            ("feed_forward_length", shape.intermediate),
            ("attention.head_count", shape.heads),
            ("attention.head_count_kv", shape.kv_heads),
            ("context_length", shape.context),
        ];
        // Keys the loader does not need. A present key must still agree with config.json.
        let mut optional = Vec::new();
        match family {
            Family::Gemma4 => unreachable!("config_shape rejects Gemma4"),
            Family::Qwen3 => {
                required.push(("attention.key_length", shape.head_dim));
                optional.push(("attention.value_length", shape.head_dim));
            }
            Family::Llama => {
                // Reject any RoPE scaling metadata; pinned Llama checkpoints are unscaled.
                if metadata
                    .keys()
                    .any(|key| key.starts_with("llama.rope.scaling."))
                {
                    return Err(error("GGUF llama.rope.scaling.* is unsupported"));
                }
                // The Llama loader sizes its RoPE tables from this key.
                required.push(("rope.dimension_count", shape.head_dim));
                optional.extend([
                    ("attention.key_length", shape.head_dim),
                    ("attention.value_length", shape.head_dim),
                    ("vocab_size", shape.vocab),
                    // A nonzero expert count selects a mixture-of-experts layout.
                    ("expert_count", 0),
                    ("expert_used_count", 0),
                ]);
            }
        }
        for (suffix, expected, needed) in required
            .into_iter()
            .map(|(suffix, expected)| (suffix, expected, true))
            .chain(optional.into_iter().map(|(s, e)| (s, e, false)))
        {
            let key = format!("{architecture}.{suffix}");
            if (needed || metadata.contains_key(&key)) && number(&key) != Some(expected) {
                return Err(error(format!("GGUF {key} differs from config.json")));
            }
        }
        // The loader reads these as F32, so compare against the F32 rounding of config.json.
        for (suffix, expected) in [
            ("rope.freq_base", shape.rope_theta),
            ("attention.layer_norm_rms_epsilon", shape.rms_norm_eps),
        ] {
            let key = format!("{architecture}.{suffix}");
            let value = metadata.get(&key).and_then(|value| value.to_f32().ok());
            if value.map(f32::to_bits) != Some((expected as f32).to_bits()) {
                return Err(error(format!("GGUF {key} differs from config.json")));
            }
        }
        let expected = expected_tensors(&shape)?;
        if content.tensor_infos.len() != expected.len()
            || !expected
                .keys()
                .all(|name| content.tensor_infos.contains_key(name))
        {
            return Err(error(format!(
                "GGUF tensor names differ from the {} layout",
                family.label()
            )));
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
                [_, columns] => {
                    allowed_matrix_dtype(family, quantization_format, info.ggml_dtype, *columns)
                }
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
        validate_spans(content, file_len)?;
        let per_value = KvLayout::per_token(shape.layers, shape.kv_heads, shape.head_dim);
        let layout = match family {
            Family::Gemma4 => unreachable!("config_shape rejects Gemma4"),
            Family::Qwen3 => KvLayout {
                bytes_per_token: per_value,
                fixed_bytes: if device.is_cpu() {
                    per_value.saturating_mul(CPU_RAW_CACHE_POSITIONS)
                } else {
                    0
                },
                mask_bytes: 0,
            },
            // The Llama loader appends key and value tensors and keeps one U8 causal mask
            // of positions x positions for a multi-token prefill.
            Family::Llama => KvLayout {
                bytes_per_token: per_value,
                fixed_bytes: 0,
                mask_bytes: 1,
            },
        };
        Ok((family, layout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn base_pin() -> ModelPin {
        let manifest: Manifest =
            tack_core::parse_json(include_str!("../../../tools/models.json")).unwrap();
        manifest.models["qwen3-4b-instruct-2507"].clone()
    }

    pub(crate) fn manifest(base: &ModelPin) -> ReleaseManifestV1 {
        ReleaseManifestV1 {
            format: RELEASE_FORMAT.into(),
            base_model: "qwen3-4b-instruct-2507".into(),
            base_revision: base.revision.clone(),
            base_weights_sha256: base.base_weights_sha256().unwrap(),
            adapter: None,
            quantization_format: "gguf-q4_k_m-v1".into(),
            weights: ReleaseFile {
                size: 2_500_000_000,
                sha256: "7".repeat(64),
            },
            metadata: base
                .files
                .iter()
                .filter(|(name, pin)| pin.role == "metadata" && name.as_str() != INDEX_FILE)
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
        }
    }

    #[test]
    fn release_identity_binds_quantization_bytes_and_lineage() {
        let base = base_pin();
        let release = manifest(&base);
        let identity = release.validate(&base, "8".repeat(64)).unwrap();
        assert_eq!(
            identity.source_weights_sha256,
            base.weights_sha256().unwrap()
        );
        assert_ne!(identity.weights_sha256, base.weights_sha256().unwrap());
        assert_eq!(
            identity.weights_sha256,
            "867e5f2af9d583939d019e58cd93f985a8483f0d52245b80811128980e5277d6"
        );
        let mut changed = release.clone();
        changed.quantization_format = "gguf-q8_0-v1".into();
        let q8 = changed.validate(&base, "8".repeat(64)).unwrap();
        assert_ne!(q8.weights_sha256, identity.weights_sha256);
        let mut changed = release.clone();
        changed.weights.sha256 = "9".repeat(64);
        assert_ne!(
            changed
                .validate(&base, "8".repeat(64))
                .unwrap()
                .weights_sha256,
            identity.weights_sha256
        );
        let mut adapted = release.clone();
        adapted.adapter = Some(ReleaseAdapter {
            config: crate::adapter::tests::config(),
            size: 10,
            sha256: "a".repeat(64),
            training_manifest_sha256: "b".repeat(64),
            merged_manifest_sha256: "c".repeat(64),
        });
        let adapted_identity = adapted.validate(&base, "8".repeat(64)).unwrap();
        assert_eq!(
            adapted_identity.source_weights_sha256,
            crate::adapter::tests::config()
                .weights_identity(&release.base_weights_sha256, &"a".repeat(64))
                .unwrap()
        );
        assert_ne!(adapted_identity.weights_sha256, identity.weights_sha256);
        assert_eq!(
            adapted_identity.training_manifest_sha256.as_deref(),
            Some("b".repeat(64).as_str())
        );
        // Recomputed independently from the documented line format.
        assert_eq!(
            adapted_identity.weights_sha256,
            "26946d344700ee65049e4be7659bef2560f20237d29f2a81d6e894a8b22c0e7e"
        );
        // Merge evidence and adapter byte size are part of the calibration identity.
        let lineage = |change: fn(&mut ReleaseAdapter)| {
            let mut item = adapted.clone();
            change(item.adapter.as_mut().unwrap());
            item.validate(&base, "8".repeat(64)).unwrap()
        };
        for changed in [
            lineage(|item| item.merged_manifest_sha256 = "d".repeat(64)),
            lineage(|item| item.size = 11),
            lineage(|item| item.training_manifest_sha256 = "e".repeat(64)),
        ] {
            assert_eq!(
                changed.source_weights_sha256,
                adapted_identity.source_weights_sha256
            );
            assert_ne!(changed.weights_sha256, adapted_identity.weights_sha256);
        }
    }

    /// A fixture release whose `model.gguf` holds arbitrary bytes. Byte verification never
    /// parses the GGUF, so this works without the `checkpoint` feature.
    fn byte_release(weights: &[u8]) -> (LocalTokenizer, crate::test_support::Folder) {
        use crate::test_support;
        let folder = test_support::folder("verify-release");
        let tokenizer = test_support::tokenizer().to_string(false).unwrap();
        let mut metadata = BTreeMap::new();
        let mut files = BTreeMap::new();
        for (name, bytes) in [
            ("config.json", test_support::CONFIG.as_bytes()),
            ("tokenizer.json", tokenizer.as_bytes()),
            ("tokenizer_config.json", b"{}".as_slice()),
        ] {
            std::fs::write(folder.0.join(name), bytes).unwrap();
            let pin = test_support::pin(bytes, "metadata");
            metadata.insert(
                name.to_string(),
                ReleaseFile {
                    size: pin.size,
                    sha256: pin.sha256.clone(),
                },
            );
            files.insert(name.to_string(), pin);
        }
        files.insert(
            "model.safetensors".into(),
            test_support::pin(b"f32 weights", "weights"),
        );
        std::fs::write(folder.0.join(RELEASE_WEIGHTS_FILE), weights).unwrap();
        let base = ModelPin {
            revision: "fixture".into(),
            model_type: "qwen3".into(),
            chat_profile: None,
            shard_payload: None,
            adapter: None,
            files,
        };
        let manifest = ReleaseManifestV1 {
            format: RELEASE_FORMAT.into(),
            base_model: "fixture".into(),
            base_revision: "fixture".into(),
            base_weights_sha256: base.base_weights_sha256().unwrap(),
            adapter: None,
            quantization_format: "gguf-q8_0-v1".into(),
            weights: ReleaseFile {
                size: weights.len() as u64,
                sha256: digest(weights),
            },
            metadata,
            quality_accepted: false,
        };
        let local =
            LocalTokenizer::from_release(&manifest, &base, &folder.0, "8".repeat(64)).unwrap();
        (local, folder)
    }

    #[test]
    fn release_weight_bytes_are_verified_without_parsing() {
        let weights = vec![7u8; 3 * HASH_CHUNK_BYTES + 5];
        let (local, folder) = byte_release(&weights);
        let identity = local.verify_release_weights().unwrap();
        assert_eq!(identity.weights_file_sha256, digest(&weights));
        assert_eq!(identity.weights_file_size, weights.len() as u64);
        assert!(!identity.quality_accepted);
        let path = folder.0.join(RELEASE_WEIGHTS_FILE);
        let mut changed = weights.clone();
        changed[HASH_CHUNK_BYTES] ^= 1;
        std::fs::write(&path, &changed).unwrap();
        assert!(local
            .verify_release_weights()
            .unwrap_err()
            .0
            .contains("checksum mismatch"));
        std::fs::write(&path, &weights[1..]).unwrap();
        assert!(local
            .verify_release_weights()
            .unwrap_err()
            .0
            .contains("size mismatch"));
        std::fs::remove_file(&path).unwrap();
        assert!(local.verify_release_weights().is_err());
        #[cfg(unix)]
        {
            let other = folder.0.join("elsewhere");
            std::fs::write(&other, &weights).unwrap();
            std::os::unix::fs::symlink(&other, &path).unwrap();
            assert!(local
                .verify_release_weights()
                .unwrap_err()
                .0
                .contains("symlink"));
        }
        let (plain, _guard) = crate::test_support::local("qwen3");
        assert!(plain
            .verify_release_weights()
            .unwrap_err()
            .0
            .contains("not a quantized release"));
    }

    #[test]
    fn release_validation_fails_closed() {
        let base = base_pin();
        let release = manifest(&base);
        let mut cases: Vec<(ReleaseManifestV1, &str)> = Vec::new();
        let mut item = release.clone();
        item.format = "tack-release-v2".into();
        cases.push((item, "format"));
        let mut item = release.clone();
        item.quality_accepted = true;
        cases.push((item, "quality"));
        let mut item = release.clone();
        item.base_revision = "0".repeat(40);
        cases.push((item, "base identity"));
        let mut item = release.clone();
        item.base_weights_sha256 = "0".repeat(64);
        cases.push((item, "base identity"));
        let mut item = release.clone();
        item.quantization_format = "f32".into();
        cases.push((item, "quantization format"));
        let mut item = release.clone();
        item.weights.size = MAX_RELEASE_WEIGHTS_BYTES + 1;
        cases.push((item, "weights pin"));
        let mut item = release.clone();
        item.weights.sha256 = "A".repeat(64);
        cases.push((item, "weights pin"));
        let mut item = release.clone();
        item.metadata.get_mut("tokenizer.json").unwrap().sha256 = "0".repeat(64);
        cases.push((item, "metadata"));
        let mut item = release.clone();
        item.metadata.remove("tokenizer_config.json");
        cases.push((item, "metadata"));
        let mut item = release.clone();
        item.metadata.insert(
            INDEX_FILE.into(),
            ReleaseFile {
                size: 1,
                sha256: "0".repeat(64),
            },
        );
        cases.push((item, "metadata"));
        let mut item = release.clone();
        item.adapter = Some(ReleaseAdapter {
            config: crate::adapter::tests::config(),
            size: 0,
            sha256: "a".repeat(64),
            training_manifest_sha256: "b".repeat(64),
            merged_manifest_sha256: "c".repeat(64),
        });
        cases.push((item, "adapter provenance"));
        for (item, message) in cases {
            let failure = item.validate(&base, "8".repeat(64)).unwrap_err().0;
            assert!(failure.contains(message), "{failure} lacks {message}");
        }
        let models: Manifest =
            tack_core::parse_json(include_str!("../../../tools/models.json")).unwrap();
        // A pinned Llama base is a valid release base; its identity binds its own weights.
        let llama = &models.models["smollm2-360m-instruct"];
        assert!(manifest(llama)
            .validate(&base, "8".repeat(64))
            .unwrap_err()
            .0
            .contains("base identity"));
        let llama_identity = manifest(llama).validate(llama, "8".repeat(64)).unwrap();
        assert_eq!(
            llama_identity.source_weights_sha256,
            llama.base_weights_sha256().unwrap()
        );
        let mut other = llama.clone();
        other.model_type = "gpt2".into();
        assert!(manifest(llama)
            .validate(&other, "8".repeat(64))
            .unwrap_err()
            .0
            .contains("Qwen3, Llama, or Gemma4"));
        let text = serde_json::to_string(&release).unwrap();
        for changed in [
            text.replacen("\"format\":", "\"extra\":1,\"format\":", 1),
            text.replacen("\"format\":", "\"format\":\"x\",\"format\":", 1),
        ] {
            assert!(tack_core::parse_json::<ReleaseManifestV1>(&changed).is_err());
        }
    }
}

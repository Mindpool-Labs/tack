use super::{checked_file, error, LocalTokenizer};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use candle_transformers::models::{llama, qwen3};
use serde::Serialize;
use tack_core::ValidationError;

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

impl LocalTokenizer {
    /// Loads all expected parameter tensors on CPU. No generation or probability scoring.
    pub fn check_checkpoint(&self) -> Result<CheckpointSummary, ValidationError> {
        let config_pin = &self.pin.files["config.json"];
        let config = checked_file(&self.folder, "config.json", config_pin)?;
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
                let _model = qwen3::ModelForCausalLM::new(&cfg, builder)
                    .map_err(|_| error("Qwen3 checkpoint tensor loading failed"))?;
            }
            "llama" => {
                let cfg: llama::LlamaConfig = serde_json::from_slice(&config)
                    .map_err(|_| error("invalid Llama configuration"))?;
                let _model = llama::Llama::load(builder, &cfg.into_config(false))
                    .map_err(|_| error("Llama checkpoint tensor loading failed"))?;
            }
            _ => return Err(error("unsupported checkpoint model")),
        }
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
}

#![allow(dead_code)]
//! Weight-free test backend and fixtures shared by the integration tests.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tack::pack_runner::{BackendIdentity, DecisionBackend};
use tack_core::{
    Answer, ConfidenceControls, DecisionInput, DecisionPackV1, DecisionResult, Question,
    ValidationError,
};

pub const TRIAGE_PACK_JSON: &str = include_str!("../../../../packs/triage-ci-v1.json");
pub const MODEL: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub const FIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub const OTHER: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

#[derive(Default)]
pub struct MockStats {
    pub loads: AtomicUsize,
    pub unloads: AtomicUsize,
    pub decides: AtomicUsize,
    pub active: AtomicUsize,
    pub max_active: AtomicUsize,
}

/// Deterministic scorer. A string state `pick:<label>@<p>` gives `<label>` probability `p`
/// and splits the rest evenly. Any other state is ambiguous (top two labels close).
pub struct MockBackend {
    pub identity: BackendIdentity,
    pub fitted: Option<ConfidenceControls>,
    /// Ignore the supplied controls and always select the top label (misbehaving backend).
    pub ignore_controls: bool,
    pub scripted_status: Option<tack_core::DecisionStatus>,
    pub delay: Duration,
    pub stats: Arc<MockStats>,
    loaded: bool,
}

impl MockBackend {
    pub fn uncalibrated(stats: Arc<MockStats>) -> Self {
        Self {
            identity: BackendIdentity {
                model_identity_sha256: MODEL.into(),
                calibration_fit_sha256: None,
                device: "cpu".into(),
                precision: "f32".into(),
                acceptance: None,
            },
            fitted: None,
            ignore_controls: false,
            scripted_status: None,
            delay: Duration::ZERO,
            stats,
            loaded: false,
        }
    }

    pub fn calibrated(stats: Arc<MockStats>, fitted: ConfidenceControls) -> Self {
        let mut backend = Self::uncalibrated(stats);
        backend.identity.calibration_fit_sha256 = Some(FIT.into());
        backend.fitted = Some(fitted);
        backend
    }

    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    pub fn factory(self) -> tack_factory::Factory {
        tack_factory::boxed(self)
    }
}

/// Probability script shared by the mock and the tests.
pub fn probabilities(state: &serde_json::Value, labels: &[&str]) -> BTreeMap<String, f64> {
    let pick = state
        .as_str()
        .and_then(|s| s.strip_prefix("pick:"))
        .and_then(|rest| rest.split_once('@'))
        .and_then(|(label, p)| Some((label.to_owned(), p.parse::<f64>().ok()?)))
        .filter(|(label, _)| labels.contains(&label.as_str()));
    let n = labels.len() as f64;
    match pick {
        Some((chosen, p)) => labels
            .iter()
            .map(|label| {
                let value = if *label == chosen {
                    p
                } else {
                    (1.0 - p) / (n - 1.0)
                };
                ((*label).to_owned(), value)
            })
            .collect(),
        None if labels.len() == 2 => {
            BTreeMap::from([(labels[0].into(), 0.55), (labels[1].into(), 0.45)])
        }
        None => labels
            .iter()
            .enumerate()
            .map(|(index, label)| {
                let value = match index {
                    0 => 0.40,
                    1 => 0.35,
                    _ => 0.25 / (n - 2.0),
                };
                ((*label).to_owned(), value)
            })
            .collect(),
    }
}

impl DecisionBackend for MockBackend {
    fn identity(&self) -> &BackendIdentity {
        &self.identity
    }

    fn fitted_controls(
        &self,
        _question: &Question,
    ) -> Result<Option<ConfidenceControls>, ValidationError> {
        Ok(self.fitted.clone())
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    fn load(&mut self) -> Result<(), ValidationError> {
        if !self.loaded {
            self.loaded = true;
            self.stats.loads.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    fn unload(&mut self) {
        if self.loaded {
            self.loaded = false;
            self.stats.unloads.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn decide(
        &mut self,
        input: &DecisionInput,
    ) -> Result<BTreeMap<String, DecisionResult>, ValidationError> {
        self.load()?;
        if input.request.state == "panic" {
            panic!("mock backend panic");
        }
        let active = self.stats.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.stats.max_active.fetch_max(active, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        self.stats.decides.fetch_add(1, Ordering::SeqCst);
        let result = input
            .request
            .questions
            .iter()
            .map(|(id, question)| {
                let answer = Answer {
                    probabilities: probabilities(&input.request.state, &question.labels()),
                    abstained: false,
                };
                let controls = if self.ignore_controls {
                    ConfidenceControls::default()
                } else {
                    input.controls[id].clone()
                };
                let mut result = tack_core::decide(question, &answer, &controls)?;
                if let Some(status) = &self.scripted_status {
                    if let tack_core::DecisionStatus::Selected { label } = status {
                        for (key, p) in &mut result.probabilities {
                            *p = if key == label { 1.0 } else { 0.0 };
                        }
                    }
                    result.status = status.clone();
                }
                Ok((id.clone(), result))
            })
            .collect();
        self.stats.active.fetch_sub(1, Ordering::SeqCst);
        result
    }
}

pub mod tack_factory {
    use super::MockBackend;
    use tack::pack_runner::DecisionBackend;
    use tack_core::ValidationError;

    pub type Factory =
        Box<dyn FnOnce() -> Result<Box<dyn DecisionBackend>, ValidationError> + Send>;

    pub fn boxed(backend: MockBackend) -> Factory {
        Box::new(move || Ok(Box::new(backend) as Box<dyn DecisionBackend>))
    }
}

pub fn controls(minimum_top_probability: f64, minimum_margin: f64) -> ConfidenceControls {
    ConfidenceControls {
        minimum_top_probability,
        minimum_margin,
    }
}

pub fn triage_pack() -> DecisionPackV1 {
    DecisionPackV1::from_json_str(TRIAGE_PACK_JSON).unwrap()
}

/// A calibrated pack bound to the mock model and fit, with a progress-capable signal map.
pub fn gate_pack_json(model: &str, fit: &str) -> String {
    serde_json::json!({
        "schema_version": 1,
        "pack_id": "gate-v1",
        "description": "Did the local check pass?",
        "model_identity_sha256": model,
        "calibration_fit_sha256": fit,
        "default_controls": {"passed": {"minimum_top_probability": 0.6, "minimum_margin": 0.1}},
        "questions": {"passed": {"type": "yes_no", "instructions": "Did the check pass?"}},
        "bowline_signal_map": {
            "schema_version": 1,
            "question_id": "passed",
            "on_selected": {"yes": ["test-passed"], "no": ["test-failed"]},
            "on_uncertain": []
        }
    })
    .to_string()
}

pub fn gate_pack() -> DecisionPackV1 {
    DecisionPackV1::from_json_str(&gate_pack_json(MODEL, FIT)).unwrap()
}

/// Short unique scratch directory (Unix socket paths are limited to ~100 bytes).
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new() -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let sequence = SEQUENCE.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!("tk{}-{sequence}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    /// Socket path inside a not-yet-created private directory.
    pub fn socket(&self) -> PathBuf {
        self.0.join("run").join("tackd.sock")
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Poll `condition` every 10 ms for up to `timeout`.
pub fn wait_until(timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while std::time::Instant::now() < deadline {
        if condition() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    condition()
}

pub fn write(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
}

# Tack Spec 03: Model Architecture, Calibration & True System 1 Distillation

> **Status:** Draft Specification (v0.2–v0.3)
> **Scope:** Training pipeline (`tools/`), scoring protocol (`crates/tack-runtime/src/scoring.rs`), calibration & acceptance gates (`crates/tack-core`)
> **Problem Statement:** Earlier trials revealed two root causes slowing Tack's path to an accepted System 1 model:
> 1. **Multi-token JSON label bias & causal option-order bias** in autoregressive decoders (`"build"` = 1 token vs `"dependency-policy"` = 3 tokens; option 77 attends to options 1..76 while option 1 does not).
> 2. **4B parameter weight class** is large for reflexive local decisions; long-term System 1 needs a sub-1B/1.7B student or set-equivariant cross-encoder.

## 1. Two-Track Model Strategy

### Track A (v0.2 — Immediate Developer Release on Quantized Qwen3-4B)
Goal: Ship an honest, calibrated, fast (`<300 ms` Metal) developer-first System 1 release without waiting for new pretraining architectures.

1. **Canonical Single-Token Option Markers (`tack-marker-choice-v1` scoring option)**:
   - Map caller option IDs (`"dependency-policy"`, `"build"`, etc.) internally to fixed single-token neutral markers (`A`, `B`, `C`, ... or numeric IDs `0..255` verified to be single tokens in the pinned tokenizer) in the prompt and scoring head, then map probabilities back to the caller's exact label IDs.
   - **Why**: Eliminates multi-token length/tokenization bias completely and reduces suffix scoring to **1 single logit lookup** from the last prompt token — **10x faster scoring** on many-option questions (like 77-way classification) with zero extra forward passes per option!
2. **Developer-First Benchmark & Acceptance Gate (Focused Scope)**:
   - Keep BANKING77 + synthetic caller benchmarks frozen as general-capability diagnostics, **separate** from the developer release qualification suite.
   - For the developer release (`triage-ci-v1` + `agent-stage-signals-v1`), freeze fresh, independently authored real-world CI and agent-step families across calibration and final-test splits:
     - **Selective accuracy gate**: `>= 95%` selective accuracy at `>= 80%` coverage on calibrated non-uncertain predictions.
     - **Option-order gate**: `>= 98%` top-label agreement across reversed/rotated option orders on 2–8 option developer tasks (`mean TV <= 0.02`).
     - **Critical-error safety gate**: False-confident misclassification of `dependency-policy` or `critical-error` into a non-escalating class must stay below the frozen risk threshold.
   - Retain `quality_accepted: false` in manifests and runtime health until a candidate passes the frozen final-test split on its single reserved evaluation.
3. **Calibrated Threshold Coupling to Bowline Economics**:
   - Document the closed-form link from Bowline's `--reprocessing` cost ratio `R = C_switch_error / C_efficient_saving` to Tack's `ConfidenceControls`:
     - Minimum required precision `p* = R / (1 + R)` feeds directly into `tack fit-confidence` as `minimum_selective_accuracy`, producing a mathematically grounded `ConfidenceFit` for Bowline-connected deployments.

### Track B (v0.3 — True System 1 Architecture: Distillation & Order-Invariant Scoring)
Goal: Achieve `<100 ms` CPU / `<50 ms` Metal latency, `<1.2 GB` RAM, and structural option-order invariance (`TV = 0.0`).

1. **Teacher → Student Distillation (Qwen3-4B → Qwen3-0.6B / 1.7B)**:
   - Use the validated Track A 4B teacher to generate soft-target probability distributions over a broad developer + enterprise decision corpus (CI triage, agent loop signals, support escalation, PR risk, yes/no rubrics).
   - Train a compact 0.6B or 1.7B student with KL-divergence + candidate-NLL loss; validate against the exact same frozen Rust parity and acceptance gates.
2. **Set-Equivariant Cross-Encoder Research Spike (Many-Option Invariance)**:
   - Evaluate a compact bidirectional encoder (150M–400M params, Candle-compatible) that scores `(state + instructions, option_i)` independently in one batched forward pass and normalizes via softmax across options.
   - Structurally guarantees `100%` option-order agreement (`TV = 0.0`) regardless of option count (2 to 256) and solves the BANKING77 77-way order-sensitivity problem at the architecture level rather than via training-data permutations.

## 2. Budget & Cloud Discipline
- Local Apple Silicon MPS and quantized CPU/Metal testing remain the default (`USD 0` cloud spend unless explicitly pre-authorized with a hard cap and cleanup checklist).
- Never touch reserved calibration or final-test pools during architecture or prompt iteration.

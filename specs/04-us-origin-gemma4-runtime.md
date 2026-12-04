# Tack Spec 04: US-Origin Apache-2.0 Runtime Backends (`v1.2`)

> **Status:** Draft Specification (`v1.2`)
> **Scope:** Quantized runtime loaders (`crates/tack-runtime`), offline GGUF release builder (`tools/build_release.py`), cross-family distillation (`tools/distill_teacher_targets.py`), and untouched qualification (`qual-v6`)
> **Motivation:** Regulated enterprises and US public-sector / defense environments frequently require **US-origin, pure Apache-2.0** base weights to pass software supply-chain and country-of-origin procurement gates. Tack's decision-pack, calibration, and OIPS `system1-engine` contracts are model-agnostic; this specification defines the runtime and release pipeline extensions needed to ship US-origin Apache-2.0 reference weights alongside the existing Qwen3 family.

---

## 1. Candidate Base Families (US-Origin, Pure Apache-2.0)

| Track | Base Model | Origin | License | Architecture | Quantized Footprint (`Q4_K_M`, text-only) | Role |
| --- | --- | --- | --- | --- | --- | --- |
| **v1.2-A (Fast Path)** | `HuggingFaceTB/SmolLM3-3B` (and/or `SmolLM2-1.7B-Instruct`) | US (Hugging Face) | **Apache-2.0** | Standard Llama-family GQA (pure text) | `~1.05 GiB` (`1.7B`) / `~1.85 GiB` (`3B`) | Smallest pure-text US-origin runtime with minimal loader delta |
| **v1.2-B (Flagship)** | `google/gemma-4-E2B-it` (and optional `E4B-it`) | US (Google DeepMind) | **Apache-2.0** | Gemma 4 (hybrid sliding/global attention, Per-Layer Embeddings, KV sharing; vision/audio towers stripped for text-only `tackd`) | Text-only stripped target `< 2.5 GiB` (or PLE CPU-offloaded `< 1.5 GiB` GPU VRAM) | Highest-recognition US-origin Apache-2.0 flagship; future multimodal/128K path |

---

## 2. Tokenizer-Independent Cross-Family Distillation

`tools/distill_teacher_targets.py` outputs **label-level** soft probability distributions `P(label_id)` over each question's canonical answer IDs (order-averaged across option-order permutation groups so `TV = 0.0` across permutations).

Because distillation targets are defined in **label space** rather than vocabulary token space:
- An accepted teacher release (such as `tack-4b-v1`) can distill directly into any student family (`SmolLM3`, `SmolLM2`, `Gemma 4`) with **zero tokenizer remapping**.
- Each student's `marker-choice-v1` scoring head maps caller option IDs to single-token neutral markers (`A`, `B`, `C`, ...) verified against that student's own pinned `tokenizer.json`.
- **Clean-Room Option:** If an organization requires zero cross-origin teacher supervision even in offline label-space distillation, the exact same `suite-v6-train` hard+smoothed targets train any US-origin base model from scratch with zero teacher dependency.

---

## 3. Runtime & GGUF Builder Requirements

### 3.1 Phase v1.2-A: Standard Llama-Family Quantized Loader (`SmolLM2` / `SmolLM3`)
1. **Rust Quantized Loader (`crates/tack-runtime/src/quantized.rs`):**
   - Dispatch on GGUF `general.architecture` (`"qwen3"` vs `"llama"`).
   - Load standard Llama GQA weights (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`, `attn_norm`, `ffn_norm`, no `q_norm`/`k_norm`).
   - Preserve static-prefix KV caching and `tack-marker-choice-v1` single-token logit scoring.
2. **Offline GGUF Builder (`tools/build_release.py`):**
   - Emit `general.architecture = "llama"` + full `tokenizer.ggml.*` metadata so every `model.gguf` passes both `tack verify` and `llama.cpp` / Ollama.
   - Verify LoRA merge arithmetic (`tools/merge_adapter.py`) and PyTorch ↔ Candle forward parity (`max |Δprob| <= 1e-4` in F32 before quantization).

### 3.2 Phase v1.2-B: Gemma 4 Text-Only Quantized Loader (`Gemma 4 E2B` / `E4B`)
1. **Text-Only Tower Stripping (Release Build Time):**
   - Strip unused vision and audio encoder weights when exporting `tack-release-v1` text-only GGUF bundles, keeping `tackd` memory footprint minimal and strictly text-only.
2. **Rust Quantized Loader (`crates/tack-runtime/src/quantized_gemma4.rs`):**
   - Implement Gemma 4 text transformer blocks in Candle:
     - Interleaved local sliding-window + global attention layers (`attention_pattern` from GGUF metadata).
     - Gemma RMSNorm (`x * (1 + weight)`).
     - Per-Layer Embeddings (PLE) with optional CPU-resident lookup table to keep Metal GPU working set compact.
     - KV-layer sharing across designated layers and exact static-prefix KV-cache invalidation/reuse respecting sliding-window bounds.
   - Verify bit-exact PyTorch ↔ Candle F32 forward parity (`max |Δprob| <= 1e-4`) on all 3 decision modes (`choice`, `score`, `yes_no`) before quantization.
3. **Dual-Compatible GGUF v3 Export (`tools/build_release.py`):**
   - Emit standard `llama.cpp`-compatible `gemma4` GGUF v3 metadata and tensors; verify loading and inference with both `tack verify` and `llama-cli`.

---

## 4. Non-Negotiable Qualification, Calibration & OIPS Gates

Every `v1.2` US-origin release MUST pass the exact same unmodified gates as `v1.0` / `v1.1`:
1. **Fresh Untouched Qualification Pool (`qual-v6`):**
   - Zero overlap in ecosystems, case IDs, prompts, or component names with `developer-suite`, `qual-v1..v5`.
   - Single reserved final-test run; never tune on a spent test split.
2. **Unmodified Track A Acceptance Floors:**
   - Selective accuracy `>= 95%` at coverage `>= 80%`.
   - Option-order agreement `>= 98%` with `mean_TV <= 0.02`.
   - Critical-error rate `<= 2%`.
3. **Cryptographic Release Binding & OIPS Conformance:**
   - Verified `ReleaseAcceptanceV1` bound to exact `release.json` and `quantized_weights_identity`.
   - `tackd` / `tack verify --acceptance --fit` returns `quality_accepted: true` only after passing `qual-v6`.
   - Passes OIPS `v1` `system1-engine` conformance (with lowercase `selected` / `uncertain` status alignment landed in `v1.1`/`v1.2`).

---

## 5. Execution Order
1. Complete `v1.1` (`Qwen3-1.7B` / `0.6B` Track B distillation & `qual-v5` qualification).
2. Land `v1.2-A` (`llama` quantized loader + `SmolLM3-3B` / `SmolLM2-1.7B` clean-room & distilled qualification on `qual-v6`) for immediate US-origin Apache-2.0 coverage.
3. Land `v1.2-B` (`gemma4` quantized loader + text-stripped `Gemma 4 E2B` qualification on `qual-v6`) as the flagship US-origin Apache-2.0 release on Hugging Face (`Mindpool-Labs/tack-gemma4-e2b-v1`).

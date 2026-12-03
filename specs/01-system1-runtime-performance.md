# Tack Spec 01: System 1 Runtime Performance (Quantization, Metal Default & Prefix KV Cache)

> **Status:** Draft Specification (v0.2)
> **Scope:** `crates/tack-runtime`, `crates/tack`, `tools/` export/merge scripts
> **Problem Statement:** Current Qwen3-4B LoRA inference loads unquantized `F32` tensors (~16 GB in-memory expansion from 8 GB bf16 shards), merges LoRA dynamically on startup, and re-prefills the entire system prompt + question rubric on every request — yielding ~36–37s cold load, ~9.3 GB peak RSS, and 2.8–4.7s warm CPU latency (1.74s on Metal). That violates System 1 ergonomics for developer workflows and prevents multi-client local adoption.

## 1. Performance & Footprint Budgets

Target budgets on baseline Apple Silicon (M-series, 16+ GB unified memory) for a verified 4B quantized release artifact:

| Metric | Current Baseline (f32 CPU / Metal) | v0.2 Target (4B Quantized + Metal + Prefix Cache) | v0.3 Target (0.6B–1.7B Student) |
| --- | --- | --- | --- |
| Disk artifact size | ~8.06 GB (bf16 base + f32 adapter) | `<= 2.8 GB` (`Q4_K_M`) / `<= 4.5 GB` (`Q8_0`) | `<= 1.0 GB` |
| Cold load to ready | ~36–37.5 s | `<= 3.0 s` | `<= 1.0 s` |
| Peak process RSS | ~9.3 GB | `<= 3.2 GB` (`Q4_K_M`) / `<= 5.0 GB` (`Q8_0`) | `<= 1.2 GB` |
| Warm single-question decision (p50) | 2,800–4,600 ms (CPU) / 1,740 ms (Metal) | `<= 300 ms` (Metal) / `<= 900 ms` (CPU) | `<= 80 ms` (Metal) / `<= 250 ms` (CPU) |
| Warm p95 (with prefix cache hit) | 3,044–4,731 ms | `<= 450 ms` (Metal) | `<= 150 ms` |

## 2. Architectural Changes

### 2.1 Offline LoRA Merge & Quantized Release Format
1. **Remove runtime LoRA-merge tax on the release path**:
   - Add an offline deterministic merge + verification tool (`tools/merge_adapter.py`) that folds verified `tack-qwen3-lora-v1` weights (`W_merged = W_base + (alpha / rank) * B @ A`) into a merged checkpoint, verifies zero non-finite values, and checks exact `F32` forward parity against the dynamic adapter path (`max_abs_prob_diff <= 1e-4`).
   - Produce a quantized GGUF artifact (`Q4_K_M` and/or `Q8_0`) bound by a strict release manifest (`release.json`) containing SHA-256 hashes, byte sizes, quantization kind, base revision, adapter provenance, and tokenizer pins.
2. **Quantized + BF16/F16 Candle Runtime Path (`crates/tack-runtime`)**:
   - Extend `tack-runtime` with a `QuantizedModel` backend (`candle_transformers::models::quantized_qwen3`) alongside the existing exact `F32` reference backend (`checkpoint.rs`).
   - Keep `F32` intact for training parity checks (`check-forward-*`).
   - Allow explicit device selection with **Metal default on macOS when compiled with `--features metal`**, falling back cleanly to CPU/Accelerate only when `--device cpu` is requested or Metal is unavailable (explicitly reported in startup/health metadata — never silent fallback).
3. **Artifact Identity Binding**:
   - `CalibrationArtifact` and `ConfidenceFit` MUST bind to the exact quantized artifact's `weights_sha256` and `quantization_format` (e.g., `gguf-q4_k_m-v1`), never reusing an `F32` calibration fit silently on a quantized artifact.

### 2.2 Static-Prefix KV Cache (`LocalSession`)
For developer packs (like CI triage or Bowline stage signals), 60–85% of the prompt tokens (`SYSTEM` + question `instructions` + option/level definitions) are identical across every call; only the `state` payload varies.

1. **Prompt Layout Change (`tack-single-question-json-label-v2`)**:
   - Reorder the user message deterministically so the **invariant prefix** (`question_type`, `instructions`, `options`/`levels`) appears *before* the **dynamic suffix** (`state`).
   - Keep `tack-single-question-json-label-v1` supported for legacy exports; version the format string explicitly so calibration fits cannot cross-bind.
2. **KV Prefix Caching in `LocalSession`**:
   - Key the cache by `(model_identity, input_format, prefix_token_ids_sha256)` with a strict compiled capacity bound (default: 8 cached prefixes, explicit byte cap).
   - On a cache hit, clone the prefilled KV state for the prefix and evaluate only the dynamic `state` tokens + answer label suffix tokens.
   - Prefix cache MUST be mathematically exact: cached vs uncached probability difference `<= 1e-5` on `F32` and `<= 1e-4` on `F16`/`Q4_K_M` (verified by automated parity test).

### 2.3 Parallel Candidate Label Scoring
- Preserve exact candidate sequence log-prob scoring (`scoring.rs`), using shared prompt KV state across all candidate labels so each label suffix only computes `len(label_tokens)` steps rather than re-running the prompt.

## 3. Verification & Acceptance Gates
1. **Parity gate**: Merged `F32` matches unmerged dynamic LoRA within `<= 1e-4` max probability delta across all fixtures.
2. **Quantization quality gate**: Quantized (`Q4_K_M` / `Q8_0`) artifact must pass a dedicated calibration fit and stay within `<= 1.0%` accuracy / `<= 0.02` Brier regression vs `F32` on frozen dev suites before any developer release.
3. **Prefix-cache invariance test**: Cached and uncached sessions produce identical top labels and probabilities within tolerance on every test fixture (including multi-call interleaved requests).
4. **Offline & relocation check**: Verified release bundle runs with network disabled from a relocated directory with zero checkout or Hugging Face cache.
5. **Measured hardware report**: Record chip, RAM, OS, backend, cold load, warm p50/p95, and peak RSS.

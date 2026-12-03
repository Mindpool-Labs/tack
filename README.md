# Tack

**A local, calibrated System 1 typed decision engine for developers and AI workflows.**

Tack runs locally on your machine with zero cloud spend and zero data egress. Given JSON state, caller-defined questions, and explicit confidence controls, it computes exact probability distributions over typed **`choice`**, ordered **`score`**, and **`yes_no`** outcomes — returning either a verified selection or an explicit calibrated **`uncertain`** abstention.

Tack is built **developer-first** (standalone CLI, shared local `tackd` daemon, versioned Decision Packs, and thin `tack-mcp` server for coding agents) and integrates optionally with **[Bowline](https://github.com/Mindpool-Labs/bowline)** as a content-free observe-only signal producer and offline canary pre-judge.

## Release `v1.0.0` (`Mindpool-Labs/tack-4b-v1`)

Pre-trained, cryptographically bound dual-compatible GGUF v3 weights (`Q4_K_M` at `2.38 GiB` and `Q8_0` at `4.08 GiB`) are published on Hugging Face at **`Mindpool-Labs/tack-4b-v1`**. The same `model.gguf` runs natively on `tack` (Candle Metal GPU / CPU) and directly on `llama.cpp` / Ollama.

| Track A Gate (`qual-v4`, 230 untouched cases, 9 unseen ecosystems) | Threshold | `Q4_K_M` (`2.38 GiB`) | `Q8_0` (`4.08 GiB`) |
|---|---|---|---|
| `cause/choice` (`triage-ci-v1`) | `≥95%` @ `≥80%` cov | **`100.0%` (`80/80`)** | **`100.0%` (`80/80`)** |
| `stage/choice` (`agent-stage-signals-v1`) | `≥95%` @ `≥80%` cov | **`97.78%` (`88/90`)** | **`97.78%` (`88/90`)** |
| `risk/score` (5-level production risk) | `≥95%` @ `≥80%` cov | **`100.0%` (`30/30`)** | **`96.67%` (`29/30`)** |
| `verdict/yes_no` (5 bidirectional topics) | `≥95%` @ `≥80%` cov | **`100.0%` (`30/30`)** | **`100.0%` (`30/30`)** |
| Option-order agreement (`85` pairs) | `≥98%` / `≤0.02` TV | **`100.0%`** / `0.0081–0.0121` | **`100.0%`** / `0.00022–0.0042` |
| `critical_error_safety` (`26` cases) | `0` false-confident | **`0 / 26`** | **`0 / 26`** |
| **Warm Apple Silicon Metal p50 (`tackd`)** | `<300 ms` | **`99.3 ms`** | — |

## Quickstart

Build with Apple Silicon Metal + daemon/HTTP support (or `--features checkpoint,server` on CPU):

```sh
cargo build --release -p tack --features "metal,server"
```

Verify a downloaded release bundle, calibration fit, and Track A acceptance record before loading weights:

```sh
./target/release/tack verify ./release-q4km \
  --fit ./artifacts/q4km-confidence-fit.json \
  --acceptance ./artifacts/q4km-acceptance.json
```

Start the shared local daemon (`tackd`) and run a calibrated CI triage decision:

```sh
export TACK_SERVER_TOKEN="$(openssl rand -hex 32)"

./target/release/tack daemon start \
  --release ./release-q4km \
  --fit ./artifacts/q4km-confidence-fit.json \
  --acceptance ./artifacts/q4km-acceptance.json \
  --pack-dir ./packs \
  --http 127.0.0.1:18442

./target/release/tack triage --diagnostic "error[rejected]: license AGPL-3.0 of crate foo v1.0.0 is not in allow list"
```

## Architecture & Specifications

- [`specs/00-unified-architecture.md`](specs/00-unified-architecture.md) — Unified Tack (System 1) + Bowline (Control Plane) architecture, trust boundaries, and `bowline-tack-signals-v1` wire contract.
- [`specs/01-system1-runtime-performance.md`](specs/01-system1-runtime-performance.md) — Offline LoRA merge, quantized (`Q4_K_M`/`Q8_0`) + Metal runtime, static-prefix KV caching, latency/RAM budgets.
- [`specs/02-tackd-daemon-and-decision-packs.md`](specs/02-tackd-daemon-and-decision-packs.md) — Shared local `tackd` daemon, `DecisionPackV1` manifests, `ReleaseAcceptanceV1`, and calibrated thin `tack-mcp` & CLI.
- [`specs/03-model-architecture-and-distillation.md`](specs/03-model-architecture-and-distillation.md) — Single-token option markers, Track A developer qualification gates, and distillation roadmap.

## Workspace Layout

- `crates/tack-core` — Pure typed request/decision contracts, dataset validation, evaluation metrics, scalar temperature calibration (with separable collapse guard), and threshold selection.
- `crates/tack-runtime` — Pinned local tokenizer, Candle quantized/adapter/Metal forward scoring, prefix KV cache, calibration binding, and fail-closed `ReleaseAcceptanceV1` verification.
- `crates/tack` — CLI (`tack`), shared local daemon (`tack daemon`), authenticated loopback HTTP server (`--features server`), and thin MCP server (`tack-mcp`).
- `packs/` — Versioned `DecisionPackV1` manifests (`triage-ci-v1.json`, `agent-stage-signals-v1.json`).
- `tools/` — Deterministic offline LoRA training, dual-compatible GGUF release exporter (`build_release.py`), zero-leakage qualification pool generators, parity harnesses, and unit tests.

## Build and Test

Requires Rust 1.95+ and Python 3.10+. Run from the repository root:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --features "checkpoint,server" -- -D warnings
cargo test --workspace --features "checkpoint,server"
python3 -m unittest discover -s tools/tests -v
```

Optional Cargo features on `crates/tack`:
- `--features checkpoint` — enables Candle model loading, scoring, and calibration fitting.
- `--features accelerate` — Apple Accelerate CPU backend on macOS.
- `--features metal` — Apple Silicon Metal GPU backend on macOS.
- `--features server` — enables `tack daemon` and authenticated loopback HTTP (`POST /v1/decide`, `GET /health`).

## Core Invariants & Trust Boundaries

- **Exact candidate probability scoring:** Probabilities are computed directly from model logits over valid label markers/sequences, never parsed from free-form generated text.
- **Explicit abstention:** Callers supply `ConfidenceControls` (`minimum_top_probability`, `minimum_margin`); calibrated fits enforce `max(fitted, caller)` so callers cannot weaken confidence gates.
- **Fail-closed quality acceptance:** `release.json` always sets `quality_accepted: false`. Runtime `"quality_accepted": true` requires an unforgeable `VerifiedReleaseAcceptance` proof bound by SHA-256 to the exact loaded release manifest, weights, and calibration fit bytes.
- **Observe-only advisory boundary:** Tack never holds execution authority, billing credentials, or Bowline kill-switch state.

## License

Licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE); external dataset attributions remain separate in [`tools/sources.json`](tools/sources.json)).

# Tack

**A local, calibrated System 1 typed decision engine for developers and AI workflows.**

Tack runs locally on your machine with zero cloud spend and zero data egress. Given JSON state, caller-defined questions, and explicit confidence controls, it computes exact probability distributions over typed **`choice`**, ordered **`score`**, and **`yes_no`** outcomes — returning either a verified selection or an explicit calibrated **`uncertain`** abstention.

Tack is built **developer-first** (standalone CLI, local daemon, and MCP server for coding agents such as Claude Code and Codex) and integrates optionally with **[Bowline](../bowline)** as a content-free upstream signal producer, observe-only challenger, and offline canary pre-judge.

## Status

`v0.1.0` (private development — **no accepted production model yet; `quality_accepted: false`**).

- **Shipped today (`crates/`):** Deterministic `tack-core` typed decision contract, calibration math (scalar temperature scaling + selective accuracy/coverage threshold selection), `tack-runtime` Candle CPU/Accelerate/Metal forward scoring with Python↔Rust parity verification, `tack` CLI, and an optional loopback HTTP server (`POST /v1/decide`, `GET /health`).
- **Target v0.2+ architecture (`specs/`):** Quantized/Metal System 1 runtime with static-prefix KV caching (`<300 ms` warm, `<2.5 GB` RAM), shared local `tackd` daemon, versioned calibrated Decision Packs (`DecisionPackV1`), thin `tack-mcp` client, and the `bowline-tack-signals-v1` bridge.

> Historical October 2026 data-construction and model-trial logs have been archived verbatim at [`docs/archive/experiment-log-2026-10.md`](docs/archive/experiment-log-2026-10.md) to keep this README concise and conflict-free.

## Architecture & Specifications

- [`specs/00-unified-architecture.md`](specs/00-unified-architecture.md) — Unified Tack (System 1) + Bowline (Control Plane) architecture, trust boundaries, and `bowline-tack-signals-v1` wire contract.
- [`specs/01-system1-runtime-performance.md`](specs/01-system1-runtime-performance.md) — Offline LoRA merge, quantized (`Q4_K_M`/`Q8_0`) + Metal runtime, static-prefix KV caching, latency/RAM budgets.
- [`specs/02-tackd-daemon-and-decision-packs.md`](specs/02-tackd-daemon-and-decision-packs.md) — Shared local `tackd` daemon, `DecisionPackV1` manifests, calibrated thin `tack-mcp` & CLI.
- [`specs/03-model-architecture-and-distillation.md`](specs/03-model-architecture-and-distillation.md) — Single-token option markers, developer qualification gates, 4B→0.6B/1.7B distillation & order-invariant encoder track.

## Workspace Layout

- `crates/tack-core` — Pure typed request/decision contracts, dataset validation, evaluation metrics, scalar temperature calibration, and threshold selection.
- `crates/tack-runtime` — Pinned local tokenizer, Candle checkpoint/adapter loading, candidate log-prob scoring, and calibration binding.
- `crates/tack` — CLI entrypoint and optional authenticated loopback HTTP server (`--features server`).
- `tools/` — Offline dataset builders, Python/PyTorch LoRA training & parity harnesses, and unit tests.
- `data/` — Local ignored directory for datasets, downloaded model weights, exports, and fits (never committed to Git).

## Build and Check

Requires Rust 1.95+ and Python 3.10+. Run from the repository root:

```sh
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 -m unittest discover -s tools/tests -v
```

Optional features on `crates/tack`:
- `--features checkpoint` — enables Candle model loading and scoring.
- `--features accelerate` — Apple Accelerate CPU backend on macOS.
- `--features metal` — Apple Silicon Metal backend on macOS.
- `--features server` — enables loopback HTTP interface (`tack serve`, `tack serve-trained`).

## Core Invariants & Non-Claims

- **Exact candidate probability scoring:** Probabilities are computed directly from model logits over valid label sequences, never parsed from free-form generated text.
- **Explicit abstention:** Callers supply `ConfidenceControls` (`minimum_top_probability`, `minimum_margin`); calibrated fits enforce `max(fitted, caller)` so callers cannot weaken confidence gates.
- **Strict split & provenance discipline:** All weights, tokenizers, datasets, and fits are SHA-256 pinned. Reserved calibration and final-test pools are never used for training or prompt tuning.
- **Advisory only:** Tack never holds execution authority, billing credentials, or Bowline kill-switch state.
- **Cloud spending cap:** `USD 0` by default unless explicitly pre-authorized with a hard cap and cleanup procedure.

## Release Boundary

Development remains private until GA. Public release history will exclude internal development commits. License: Apache-2.0 (see `LICENSE`; public dataset attributions remain separate in `tools/sources.json`).

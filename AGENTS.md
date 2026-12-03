# Tack — Contributor & Agent Guide

## Mission & Dual Role
Tack is a **developer-first, local, calibrated System 1 typed decision engine** (`Choice` / ordered `Score` / `YesNo` with explicit `Uncertain` abstention) that integrates optionally with **[Bowline](https://github.com/Mindpool-Labs/bowline)** as a content-free upstream signal producer, observe-only challenger, and offline canary pre-judge.

## Canonical Specifications (`specs/`)
Read these before changing runtime, daemon, MCP, or training architecture:
- `specs/00-unified-architecture.md` — Shared Tack + Bowline architecture and `bowline-tack-signals-v1` contract.
- `specs/01-system1-runtime-performance.md` — Offline LoRA merge, quantized GGUF + Metal runtime, static-prefix KV caching.
- `specs/02-tackd-daemon-and-decision-packs.md` — Shared local `tackd` daemon, `DecisionPackV1`, `ReleaseAcceptanceV1`, thin calibrated `tack-mcp` + CLI.
- `specs/03-model-architecture-and-distillation.md` — Canonical option markers, Track A developer qualification gates, distillation & order-invariant track.

## Hard Invariants
- Never claim `quality_accepted: true` until a candidate passes a single reserved final-test run under frozen Track A gates and verifies via `ReleaseAcceptanceV1`.
- Never silently drop calibration or `ConfidenceControls` on user-facing paths (`tack-mcp` / `tackd` must enforce calibrated thresholds by default).
- Never emit `write` or `test-passed` Bowline signals on `DecisionStatus::Uncertain` (must fail closed).
- Never commit datasets or model weights (`data/` stays ignored).
- Sign off all commits with DCO (`git commit -s`).

## Verification Gates
```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --features "checkpoint,server" -- -D warnings
cargo test --workspace --features "checkpoint,server"
python3 -m unittest discover -s tools/tests -v
```

# Tack — Agent & Session Guide

## Mission & Dual Role
Tack is a **developer-first, local, calibrated System 1 typed decision engine** (`Choice` / ordered `Score` / `YesNo` with explicit `Uncertain` abstention) that also ties cleanly into **Bowline** (`/Users/rajum/Development/Org/MindpoolLabs/Opensource/bowline`) as a content-free upstream signal producer, observe-only challenger, and offline canary pre-judge.

## Canonical Specifications (`specs/`)
Read these before changing runtime, MCP, or training architecture:
- `specs/00-unified-architecture.md` — Shared Tack + Bowline architecture and `bowline-tack-signals-v1` contract.
- `specs/01-system1-runtime-performance.md` — Offline LoRA merge, quantized GGUF + Metal runtime, static-prefix KV caching.
- `specs/02-tackd-daemon-and-decision-packs.md` — Shared local `tackd` daemon, `DecisionPackV1`, thin calibrated `tack-mcp` + CLI.
- `specs/03-model-architecture-and-distillation.md` — Canonical option markers, developer qualification gates, distillation & order-invariant track.

Historical October 2026 trial logs live in `docs/archive/experiment-log-2026-10.md` — do not treat archived trial numbers as current acceptance claims.

## Hard Invariants
- Never claim `quality_accepted: true` until a candidate passes a single reserved final-test run under frozen gates.
- Never silently drop calibration or `ConfidenceControls` on user-facing paths (`tack-mcp` / `tackd` must enforce calibrated thresholds by default).
- Never emit `write` or `test-passed` Bowline signals on `DecisionStatus::Uncertain` (must fail closed).
- Never commit datasets or model weights (`data/` stays ignored).
- Default cloud spend cap is `USD 0` unless explicitly pre-authorized by the user.

## Verification Gates
```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 -m unittest discover -s tools/tests -v
```

# Tack Progress & Wave Tracker

## Architecture & Specification Baseline
- [x] `specs/00-unified-architecture.md` — Unified Tack + Bowline architecture & `bowline-tack-signals-v1` contract
- [x] `specs/01-system1-runtime-performance.md` — Quantized/Metal runtime, offline LoRA merge, prefix KV cache
- [x] `specs/02-tackd-daemon-and-decision-packs.md` — `tackd` daemon, `DecisionPackV1`, calibrated thin `tack-mcp` & CLI
- [x] `specs/03-model-architecture-and-distillation.md` — Canonical option markers, qualification gates, distillation track
- [x] Archived Oct 2026 lab notebook (`docs/archive/experiment-log-2026-10.md`) & cleaned `README.md`

## Pending Branch & Worktree Hygiene (Pre-Wave 1)
- [x] Deleted obsolete `codex/development-confidence-support` (`d8ef815`) and `codex/caller-state-training`
- [x] Salvaged `developer-offline-768` + Nov 26–27 CI triage benchmarks to `data/salvaged-2026-11/` and removed `.worktrees/decision-evaluation`

## Planned Parallel Development Waves (v0.2)
- **Wave 0 (Serial — Lead):** [x] Landed `specs/`, `AGENTS.md`, `PROGRESS.md`, cleaned `README.md`, and `DecisionPackV1` + `bowline-tack-signals-v1` in `tack-core`.
- **Wave 1 (Parallel Worktrees):**
  - [x] `wt-tack-quantized-runtime`: Spec 01 (`tools/merge_adapter.py`, quantized GGUF + Metal backend, prefix KV cache in `tack-runtime`) — audited by Codex Astra 6.2, remediated, and integrated.
  - [x] `wt-tack-daemon-packs`: Spec 02 (`tackd` Unix-socket/loopback daemon, `DecisionPackV1` loader/validator, calibrated thin `tack-mcp` + CLI) — audited by Codex Astra 6.2, remediated, and integrated.
  - [x] `wt-tack-markers-cal`: Spec 03 Track A (`tack-marker-choice-v1` single-token markers, Bowline break-even precision helper, `tack verify [--manifest-sha256]` + `tack fit-confidence-release` + `tack daemon start --release`, `packs/agent-stage-signals-v1.json`) — audited, remediated, and integrated.
- **Wave 2:**
  - End-to-end integration test: `tackd` + `tack-mcp` emitting `bowline-tack-signals-v1` → Bowline `advisory_observe` (`tack-v1`) & offline `bowline canary` pre-judge.
  - Spec 03 Track B: 4B→0.6B/1.7B student distillation & order-invariant encoder spike.

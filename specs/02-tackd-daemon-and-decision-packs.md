# Tack Spec 02: Shared Local Daemon (`tackd`), Versioned Decision Packs & Thin MCP/CLI

> **Status:** Draft Specification (v0.2)
> **Scope:** `crates/tack-core`, `crates/tack-runtime`, `crates/tack` (`tackd`, `tack`, `tack-mcp`)
> **Problem Statement:** Currently, `tack-mcp` compiles `triage_request.json` into the binary, spawns an independent 8–9 GB model process per IDE/agent client, disables calibration and `ConfidenceControls` (`0.0`/`0.0`), and exposes only one hardcoded tool. Meanwhile, the `tack` CLI mixes 25+ research commands with developer inference.

## 1. Component Topology

```text
Claude Code (stdio) ─► thin tack-mcp ─┐
Codex CLI   (stdio) ─► thin tack-mcp ─┼─► Local Unix Socket / Loopback HTTP ─► tackd (1 loaded model, prefix cache, fits)
Developer   (shell) ─► thin tack CLI ─┘
Bowline     (obs)   ─► HTTP client   ─┘
```

### 1.1 `tackd` — Shared Local Decision Daemon
- **Single model instance per machine/user**: Owns one verified release model, its prefix KV cache, and registered Decision Packs. Eliminates duplicate multi-GB RAM usage when Claude Code, Codex, and CLI tools run concurrently.
- **Transport & Security**:
  - Primary developer transport: private Unix domain socket under `$XDG_RUNTIME_DIR/tack/tackd.sock` or `~/.cache/tack/tackd.sock` inside a mode-`0700` user-owned directory, mode-`0600` socket (peer UID verified).
  - Optional loopback HTTP transport (`127.0.0.1:<port>`, `TACK_SERVER_TOKEN` 64-hex bearer, exact `Host`, no CORS/browser headers — preserving existing `server.rs` hardening) for Bowline `advisory_observe` and local HTTP SDKs.
- **Lifecycle**:
  - Auto-spawnable by thin clients (`tack` / `tack-mcp`) with a single-instance flock so concurrent first calls never spawn two daemons.
  - Configurable `--idle-timeout-secs` (default `900`, `0` = stay resident) to automatically release memory when the developer stops working.
  - Graceful `SIGINT`/`SIGTERM` drain; `GET /health` reports `ready`, `model_identity`, `device`, `quantization`, `loaded_packs`, `quality_accepted`, and bounded queue stats.
- **Bounded Concurrency**:
  - Explicit request queue (default depth `8`, configurable `1..=32`) instead of rejecting immediately at slot 1 while still bounding tail latency and memory.

### 1.2 `DecisionPackV1` — Versioned, Hash-Pinned Developer Presets
Replace compile-time `include_str!("triage_request.json")` with external, schema-validated `DecisionPackV1` JSON files:

```json
{
  "schema_version": 1,
  "pack_id": "triage-ci-v1",
  "description": "Classify a failed coding or CI check by likely root cause.",
  "model_identity_sha256": "<required exact model/export identity>",
  "calibration_fit_sha256": "<optional exact bound ConfidenceFit digest>",
  "default_controls": {
    "cause": {
      "minimum_top_probability": 0.75,
      "minimum_margin": 0.15
    }
  },
  "questions": {
    "cause": {
      "type": "choice",
      "instructions": "...",
      "options": [
        { "id": "build", "description": "..." },
        { "id": "test", "description": "..." },
        { "id": "environment", "description": "..." },
        { "id": "dependency-policy", "description": "..." },
        { "id": "unclear", "description": "..." }
      ]
    }
  },
  "bowline_signal_map": {
    "schema_version": 1,
    "question_id": "cause",
    "on_selected": {
      "build": ["test-failed"],
      "test": ["test-failed"],
      "environment": ["tool-error"],
      "dependency-policy": ["critical-error"],
      "unclear": ["no-progress"]
    },
    "on_uncertain": ["no-progress"]
  }
}
```

**Invariants**:
- Unknown fields rejected (`#[serde(deny_unknown_fields)]`).
- Every label in `on_selected` must exist in the pack's question; every emitted signal must be a valid Bowline `RoutingSignal`; `on_uncertain` MUST NOT emit `write` or `test-passed` (fail-closed enforcement in `tack-core` validation!).
- **Calibration & ConfidenceControls are ON by default**: A pack bound to a `ConfidenceFit` always applies fitted temperature scaling and `max(fitted_threshold, caller_threshold)` so callers cannot silently weaken confidence gates. Uncalibrated packs must explicitly declare `"allow_uncalibrated": true` and return `"calibrated": false` in every response.

### 1.3 Thin `tack-mcp` (Stdio MCP Client to `tackd`)
- Instant startup (<15 ms), minimal RAM (<20 MB).
- Exposes **three MCP tools** (all `read_only_hint = true`, `open_world_hint = false`):
  1. `tack_decide`: Generic typed System 1 primitive accepting `{state, questions, controls?}` against the loaded model.
  2. `tack_run_pack`: Executes any installed `DecisionPackV1` by `pack_id` + `state` (returning `{decisions, calibrated, pack_id, bowline_signals?}`).
  3. `triage_failed_check`: Convenience alias backed by the installed `triage-ci-v1` pack (returns `{category, confidence, margin, uncertain_reason?, bowline_signals?}`).
- Never silently turns an `Uncertain` result into a confident wrong label: `Uncertain` maps to `unclear` with explicit `uncertain_reason` and `top_probability`/`margin` exposed so the calling agent knows when to escalate to System 2 reasoning.

### 1.4 Clean Developer CLI vs Research Lab Separation
- **Shippable developer commands (`tack`)**:
  - `tack verify <release-dir> [--manifest-sha256 <sha256>] [--acceptance <file> --fit <file>]`
  - `tack daemon start|stop|status` (`start --release <release-dir> --fit <fit> [--acceptance <file>]`)
  - `quality_accepted` is `true` only while a `tack-release-acceptance-v1` artifact verifies against the loaded release manifest digest, the weight identity, and the SHA-256 of the exact confidence fit bytes, and passes every Track A threshold. `release.json` and the confidence fit always state `quality_accepted: false`. The artifact is digest-bound and unsigned; the operator must obtain it from a trusted source.
  - `tack decide --pack <id>|--input <file>`
  - `tack triage --diagnostic <text|file>`
  - `tack pack validate <pack.json>`
- **Research & evaluation commands (`tack-eval` subcommand or separate binary)**:
  - `validate`, `uniform`, `evaluate`, `confidence-support-development`, `score-development*`, `fit-calibration*`, `fit-confidence*`, `score-test-fitted*`, `check-forward*`.
- **Training laboratory (`lab/` or `tools/`)**:
  - Exploratory Python training, Modal, curriculum, and diagnostic scripts live cleanly outside the shipped developer release surface, with explicit provenance hashes retained only for scripts referenced by pinned training manifests.

## 2. Verification & Acceptance Gates
1. Two concurrent `tack-mcp` clients share one `tackd` daemon (verified via PID/RSS check — total model RAM counted once).
2. `DecisionPackV1` validation rejects unsafe `on_uncertain` projections (`write`, `test-passed`), unknown labels, and mismatched `model_identity_sha256` / `calibration_fit_sha256`.
3. `triage_failed_check` with calibrated `ConfidenceControls` converts prior high-error ambiguous failures into `unclear` (`Uncertain`) rather than confident misclassifications, verified on regression fixtures.
4. Daemon idle-timeout cleanly unloads weights and transparently reloads on the next client call.

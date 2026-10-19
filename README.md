# Tack

Tack is being built as a standalone typed decision model for enterprise applications.
It will accept state, caller-defined questions, and criteria, then return choices,
ordered scores, and yes/no probabilities. Bowline will be an optional integration
and will retain its policy, placement, and execution authority checks.

**Current status: offline runtime and local model trials.** Rust decisions, diagnostic
scoring, calibration tools, confidence controls, and a draft loopback server are
available. CPU is the default; Apple Metal inference and Python MPS training are
explicit options. The expanded-public 4B adapter completed 6,550 training steps
and passed export integrity, Python/Rust/Metal parity, caller probes, development
checks, and calibration. Its single final test failed public selective accuracy
and synthetic choice coverage. There is no accepted model. That test is now
regression data and cannot support a fresh acceptance claim.

The fitted Mac CLI and loopback server passed the three decision modes, confidence
controls, authentication checks, and offline network checks. Fresh calibration and
final-test pools passed admission review against the audited data history. They
remain reserved under the frozen protocol. Development now includes a fixed public
option-order check. Production
packaging, Linux CPU and NVIDIA checks, and the Bowline adapter remain pending.
The request and prediction formats remain draft internal contracts. Packages are
not published.

## Development direction

1. Validate public and synthetic data, split isolation, and evaluation metrics.
2. Compare model candidates on unseen questions, changed criteria, and options.
3. Train in Python; check prediction parity with the Rust runtime.
4. Measure Apple Silicon, Linux CPU, and NVIDIA performance and offline operation.
5. Integrate with Bowline in observation mode before considering placement effects.
6. After all implementation and verification work is complete, preserve needed
   ignored data and model files, remove integrated linked worktrees, and delete
   integrated local feature branches. Retain `dev` and `main`.

The current scope is English text and JSON state. The proposed initial model-input
budget is 2,048 input tokens per independently prepared question, including the
state, options, chat wrappers, and assistant prefix. Over-budget inputs fail without
truncation. Answer tokens need a separate context budget before inference. No GA accuracy, latency, language, or hardware claim is made.

## Build and check

Rust 1.95 or later; Python 3.10 or later for the data tools. The Python tools use
only the standard library, except the optional tokenizer reference check below.
Rust dependencies must be available before an offline
build. Run from the repository root:

```sh
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
python3 -m unittest discover -s tools/tests -v
```

## Data

Data files and model weights belong outside Git. The ignored `data/` directory is
one local option. Use the network step explicitly to obtain public data:

```sh
python3 tools/fetch_banking77.py data/sources/banking77
python3 tools/build_dataset.py --output data/cases.jsonl --banking77-dir data/sources/banking77
cargo run -p tack -- validate data/cases.jsonl
cargo run -p tack -- uniform data/cases.jsonl
```

For a synthetic-only build, omit `--banking77-dir`. The builder refuses to overwrite
an existing output. It is deterministic for a fixed source revision, generator,
and arguments. Its summary prints the resulting SHA-256 digest and split counts.

### Public source attribution

[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) is provided by
PolyAI under **CC BY 4.0**, separately from Tack's Apache-2.0 code licence.
Citation: Casanueva, Temcinas, Gerz, Henderson and Vulic (2020),
[*Efficient Intent Detection with Dual Sentence Encoders*](https://arxiv.org/abs/2003.04807).
The source revision and file hashes are pinned in `tools/sources.json`. The fetch
tool also obtains the full upstream licence.

The importer converts intent names to option descriptions by replacing underscores
with spaces, converts labels to one-hot targets, removes normalized duplicates,
and samples at most eight records per intent per split by default. It preserves
official test membership, reserves a deterministic portion of the official training
data for calibration and a separate development split, and retains test rows when a duplicate occurs across the
official splits. Conflicting labels fail the import. This is an **in-domain intent
benchmark**, not proof of general question-following ability.

### Synthetic source

The authored generator produces twelve task families, three per split. Each split
covers choice, score, and yes/no decisions. Choice cases include reordered options;
all modes include cases whose criteria change the correct answer for the same state.
Related variants stay in one family and one split. The generator file's SHA-256 is
recorded as the source revision.

These are simple rule-based diagnostic examples, not customer data or an enterprise
quality benchmark. An independent content check covered all 336 synthetic training
and development records, including a manual read of 42 examples. Answers derived
from request content matched every gold target in that scope. The test oracle uses
descriptions and numeric criteria, not record numbers or the generator's target
formula. Those 336 dataset records match the checked generator. Calibration and
test results were not part of this content check.

This check does not establish training quality. Wording repeats, record numbers
predict repeated phrases, and all numeric yes cases are exactly at the threshold.
Numeric no cases are one unit below it. Option reversal leaves the middle label
in place; changed descriptions test label mapping rather than new decision rules.
Before broader training claims, add varied wording, unrelated IDs, more option
permutations, and numeric cases above and farther below thresholds, then review
their content. Keep the current calibration and final test data fixed.
The validator detects shared family keys and normalized exact states across splits;
it does not prove the absence of semantic similarity or pretrained-model exposure.

The separate training-extension builder appends 156 training-only examples to a
new file. It includes 72 choice cases with four task phrasings per category and
all six option orders, 30 yes/no cases with two criterion phrasings and margins
below, at, and above thresholds, and 54 ordered-score cases with explicit numeric
ranges. Choice and score label IDs are neutral hash strings. It does not change
the original generator, existing records, development selection, calibration,
or final test data. It does not start training or establish model quality.

```sh
cargo build -p tack --offline
python3 tools/build_training_extension.py target/debug/tack data/cases-development.jsonl \
  --output data/cases-training-extension.jsonl
```

The builder validates the full input and combined data with Rust before publishing
the new file. It preserves the original byte prefix, including record order and
line endings, and adds a delimiter if the input lacks its final newline. Publishing
refuses to replace an existing path. Temporary files are removed. Its stdout
summary contains source and output digests, source attribution, added counts, and
split counts. The local extension is now available at the ignored path
`data/cases-training-extension.jsonl`, with 940 training, 779 development,
783 calibration, and 784 test records. Rust validation passed. All original
3,130 records and their byte prefix are unchanged; only training records were
added. Its SHA-256 is
`443f16b200d080478cd210bc8303751eaa18baf128a2d6d5106ad407d7c7520d`,
matching the prior byte-identical repeated trial. The completed comparison used the
original dataset. No model was selected or trained by creating this extension.
An independent content check read 30 examples and checked all 156 labels from
their request content. No label defects were found for these rules. The 72 choice
records still contain only 12 distinct requests, and numeric wording remains
regular. Content correctness supports limited training use; it does not establish
training benefit or enterprise quality. Input limits, timeouts, missing splits,
duplicate extension, and overwrite refusal have focused tests.

### Additional public training records

The public extension now adds at most twenty more BANKING77 training cases per
category, with a maximum of 1,540 additions and 2,500 total training questions. It verifies all
pinned source hashes, including the licence. It reads training labels only from
`train.csv`. Official test text is normalized and hashed solely to exclude duplicate
identities; test labels do not affect selection. Existing case IDs and families
are also excluded. The original hash-based training assignment remains in use.
Conflicting training labels fail instead of being guessed.

```sh
.venv/bin/python tools/build_public_training_extension.py target/debug/tack \
  data/cases-training-extension.jsonl --banking77-dir data/sources/banking77 \
  --output data/cases-training-public-extension.jsonl
```

The tool preserves the existing byte prefix, record order, and held-out records.
It validates the complete result with Rust and refuses repeat extension or output
overwrite. The previous local output used the earlier eight-per-category bound
and contains 616 added choice cases:
1,556 training, 779 development, 783 calibration, and 784 test records. Its SHA-256
is `ff86ddc87c6c41a0b6740531b48b9732eb322abe7d506139afbecec8466701cf`.
Rust validation and a byte-identical repeated build passed. This is licensed public
training data, not new held-out evidence. The fourth GPU trial used this file.
The next trial will rebuild from the original training extension, add up to twenty
public cases per category, and use development confidence support for selection.

Adapter training permits at most 3,500 prepared questions and training cases.
Full-weight training retains its 2,500-question limit. The internal preparation
helper defaults to 2,500; only the adapter caller supplies the larger bounded
limit. A separate adapter-data builder combines the public extension with caller
cases under a 3,500-question limit. The original caller generator stays byte-for-byte
unchanged, so its self-hashed source revision still matches frozen development
records. The public-data builder retains its 2,500-question intermediate limit and
its 20-per-category bound. Input-token, step, elapsed-time, and model-quality limits
stay unchanged. This separates the data budget from acceptance requirements.

```sh
.venv/bin/python tools/build_adapter_training_dataset.py target/debug/tack \
  data/cases-training-extension.jsonl --banking77-dir data/sources/banking77 \
  --output data/cases-adapter-public20-v1.jsonl
```

The local output has 3,275 training cases: 2,147 public and 1,128 synthetic.
It retains all 2,360 previous training records exactly and adds 915 licensed public
training records. All 2,346 non-training lines, including order and bytes, match
the previous dataset. Development, calibration, and test counts remain 779, 783,
and 784. Both builders reproduced the same bytes. Joint Rust validation with the
unchanged 804-case caller development file passed. Dataset SHA-256 is
`c7f74a093e696250117ba012cf8da903c9e7d053db4f02c160bed43db3a52d16`.
The joint validation input SHA-256 is
`39d4e45cf965c1061ab9c6468983a02dbc1dfc4a29a296f1ff3ff9ddfe1e6c00`.
The original caller generator revision remains
`0641cb4824b332d6c6ac2e516b84df70ba41b583a93fbc5d995d99bf0d58f178`.

Independent review found no blocking issue in the final change. All 118 Rust tests
and 195 of 198 Python tests passed, including actual MPS and native checks. The
three NVIDIA-only tests remain unrun. Formatting, Clippy, and the Metal release
build passed. These checks accept the bounded data path; they do not establish
model quality or authorize a cloud upload.

## Evaluate supplied predictions

```sh
cargo run -p tack -- evaluate data/cases.jsonl data/predictions.jsonl
```

Each prediction line has this shape (labels must match the corresponding question):

```json
{"case_id":"CASE_ID","answers":{"decision":{"probabilities":{"no":0.2,"yes":0.8},"abstained":false}}}
```

Reports separate each split, source dataset, and question type. They include
multiclass Brier score (sum over labels), natural-log loss, hard-target top-one
accuracy, coverage, selective accuracy, and expected-score absolute error. Missing,
extra, duplicate, or invalid predictions fail evaluation. Prediction ties select
the first label in the request. Soft targets contribute probability metrics but
are excluded from accuracy. A positive target with zero predicted probability
produces infinite log loss, represented by `null` plus a nonzero
`zero_target_probability` count. Abstentions still contribute to overall metrics.

`uniform` assigns equal probabilities to every label. It checks the evaluation
path and is explicitly reported as a baseline with no model. It does not measure
Tack accuracy or establish confidence calibration. Score expectation error alone
does not measure distribution quality; Brier and log loss are reported alongside it.

## Temperature scaling foundation

The draft core library has `temperature_probabilities(log_scores, temperature)`
and `fit_temperature(examples)` for scalar calibration math. They use complete
finite label scores before softmax. Temperatures are restricted to `[0.05, 20]`.
Positive temperature preserves mathematical rankings and ties. Very small floating
point probabilities can underflow to zero; the method does not add a probability
floor or drop labels.

The fitter accepts 1 to 50,000 examples with 2 to 256 labels each, exact target-label
coverage, and valid hard or soft target distributions. It minimizes mean target-
weighted negative log likelihood in inverse-temperature space with 96 deterministic
golden-section iterations. Identity and both bounds are candidates. Identity is
retained if no tested candidate lowers the loss. The result contains the temperature,
example count, before/after fitting loss, and whether the selected value is a bound.
These losses use log scores directly, not rounded output probabilities.

Analytic binary and multiclass tests check known fitted temperatures. Other tests
check identity, score offsets, bounds, deterministic fitting, and invalid inputs.
The low-level math functions do not select data roles. The draft
`fit_calibration(cases, scores, expected_model)` wrapper validates all four dataset
splits for isolation, then selects calibration cases only. It requires every
calibration case in source order, every question and label, a typed request digest,
and an exact match with the fixed model identity. It checks all scores before
fitting. Missing modes fail; all three decision modes are required.

The wrapper fits one temperature per mode, with equal weight for each question in
that mode. It pools calibration sources within the mode. Public and synthetic
quality measurements must still be reported separately. Its result binds the
selected calibration records and supplied scores with SHA-256 digests, using
`tack-serde-json-v1` typed JSON serialization. The record digest includes targets
and source attribution. It does not include other splits. These digests do not
attest how supplied scores were produced.

`LocalTokenizer::calibration_model()` provides the configured runtime identity:
model/revision, weights, tokenizer, template, system prompt, optional training
manifest, input and score formats, tokenizer version, runtime, device, precision,
and CPU backend. This accessor does not run or accept a model. The fitter's expected
identity must come from a trusted loader, not from the score file itself.
`load_calibration(json, expected_model)` reads up to 1 MiB of strict JSON and
rejects duplicate keys, unknown fields, unsupported formats, other splits,
malformed digests, or a different model identity. It requires exactly the three
mode fits, finite temperatures in `[0.05, 20]`, positive observation counts with
at most 50,000 total questions, finite nonnegative fitting losses that do not
increase, and matching bound markers. Artifact fields are local claims; their
validation does not prove how the model scores or fits were produced.

`CalibrationArtifact::probabilities(question, log_scores, expected_model)` checks
the artifact again on each use, validates the question and exact label coverage,
and applies that mode's temperature. The expected identity must come from the
runtime loader used for scoring. Saved JSON round trips preserve the f64 values.
Tests check known fitted probabilities, model mismatches, malformed metadata,
duplicate keys, and input size. Offline inference can apply a saved artifact as
described below. Calibration fitting commands and a library confidence threshold
selector are available. Combined fitting commands return selected thresholds;
saved fit loading and offline inference application are available. A real fit for the fourth GPU trial completed, but choice confidence
selection was infeasible. No model is accepted. The model must be fixed before
each calibration run. Fitting loss does not establish held-out
accuracy or enterprise reliability.

### Fit a fixed local model on calibration records

With the checkpoint feature, the following commands return a saved artifact on stdout:

```sh
target/debug/tack fit-calibration data/models MODEL DATASET
target/debug/tack fit-calibration-trained EXPORT DATASET
```

Fix the model, prompt, scoring method, and development selection before running
this command on real calibration data. The command does not prove that model
selection or quality acceptance has occurred. It validates the entire dataset for
split isolation and requires all four splits. It selects only calibration cases
in source order and requires all three decision modes. Other splits do not reach
token preparation or inference.

Every selected input and complete answer passes admission before tensor loading.
Limits are 1,000 calibration cases, 50,000 answer sequences, and 100 million
estimated tokens of work, plus existing request, token, and context limits. The
model loads once. Complete raw log scores enter the bound core fitter, which fits
one equal-question-weight temperature per mode and checks all case, request,
question, label, and model identities. Source populations are pooled within each
mode; later public and synthetic quality results must remain separate.

The artifact includes the exact configured model identity, the selected calibration
record digest (including targets and attribution), the complete score-record
digest, and the mode fitting results. Digests use Rust typed JSON serialization.
The full artifact is validated before output. Failure produces no partial stdout.
Progress counts go to stderr and identify calibration rather than development.
The command does not write files, fit confidence thresholds, read final test inputs
into the model, or establish held-out quality. The fourth GPU trial used the combined fitting command below.

A temporary authored four-split smoke check used one calibration record with
three questions and soft targets. The fitted mode temperatures matched bounded
analytic binary optima, and before/after fitting losses matched a separate
calculation within `1e-12`. Progress identified calibration only. The returned
artifact was then read by calibrated inference and produced all three decisions.
The fixture was removed. No real calibration or final test records were used;
these observations check pipeline operation rather than model quality.

### Select confidence thresholds on calibration records

The draft core library has
`select_confidence_thresholds(cases, scores, artifact, expected_model, requirements)`.
It validates the same four-split dataset and fixed model identity, recomputes the
deterministic fit, and requires the complete saved artifact to match the supplied
calibration records and scores. Other splits do not enter threshold selection.
This checks fitting consistency; it does not attest that a caller produced the
scores with the named model.

The default requirements are 95% selective accuracy and 80% coverage in every
hard-target source dataset and decision mode. Caller requirements must be finite
and in `[0, 1]`. Soft targets do not enter accuracy or coverage denominators.
Exact top ties remain uncertain. An empty selected set cannot pass accuracy,
even when both requested limits are zero.

The selector searches all observed hard-target calibrated top-probability and margin values,
plus zero and one, with inclusive threshold comparisons. It uses two-dimensional
suffix counts; it does not round probabilities or drop observations. One shared
threshold pair per mode must satisfy every hard-target source group. Among feasible
pairs, it maximizes the total number of selected hard-target questions. Ties use
the lower probability threshold, then the lower margin threshold. Public and
synthetic data remain separate, as do different source datasets.

The search admits at most four million source/grid cells across all modes. Inputs
that exceed this work limit fail explicitly. A valid search with no feasible pair
returns no controls for that mode, with a failure reason. No hard targets also
returns no controls. The result binds the model and complete typed calibration
artifact digest, reports requirements, hard/soft counts, family counts, selected
counts, correct counts, coverage, and selective accuracy. Selection metrics are
null when no controls were found. Family counts are not uncertainty intervals.

Authored tests compare the optimized result with direct exhaustive multiclass
decisions, verify deterministic ties and exact threshold equality, reject changed
artifacts and invalid requirements, exclude soft targets, and prevent a large good
source from hiding a failing source. A bounded-work test rejects excess cells.
These are library fitting-set results; they do not establish final test quality.
Combined local fitting commands return both the calibration artifact and selection:

```sh
target/debug/tack fit-confidence data/models MODEL DATASET REQUIREMENTS
target/debug/tack fit-confidence-trained EXPORT DATASET REQUIREMENTS
```

`REQUIREMENTS` is a strict JSON file of at most 16 KiB, with both
`minimum_selective_accuracy` and `minimum_coverage`. For the fixed pilot goals:

```json
{"minimum_selective_accuracy":0.95,"minimum_coverage":0.8}
```

Requirements pass validation before dataset reading and model asset loading.
The runtime admits all calibration inputs before tensors and uses one calibration-only
scoring pass for both results. The selector recomputes the scalar fit from those
same scores to check its exact binding; it does not run inference again.

Output format `tack-confidence-fit-v1` contains `calibration` and `selection` and
states `quality_accepted: false`. Exit 0 means all modes found feasible controls;
exit 2 means a complete valid fitting result has an infeasible selection. Exit 1
means invalid input or a failed run, with no partial stdout. Neither feasibility
nor exit 0 establishes held-out quality. The commands do not write files. They
work with base candidates or verified trained exports, but no real trained export
has passed all modes in the combined fitting command yet. The fourth trial
returned valid but infeasible choice selection; score and yes/no controls were
feasible. Saved fitted controls can be applied explicitly in offline inference.

An authored local Smol check used one calibration case with all three modes.
Hard targets with explicit zero accuracy and coverage requirements returned exit 0;
soft-only targets with the pilot requirements returned exit 2 and no selected
controls. Both outputs bound the same model and calibration artifact, reported
`quality_accepted: false`, and used one inference pass. Temporary fixtures were
removed. These checks used no real calibration or final test records and do not
show that a candidate meets the pilot requirements.

`load_threshold_selection(json, calibration, expected_model)` reads a saved
selection of at most 1 MiB. It rejects duplicate keys and unknown fields, checks
the model and typed calibration digest, and requires all three modes. Source
groups must be unique and nonempty. Counts must match calibration observations;
family counts, selected/correct counts, ratios, requirements, failure reasons,
and feasibility markers must agree. These checks validate saved claims. They
do not prove inference execution, the best possible thresholds, or held-out quality.

`ThresholdSelection::effective_controls(mode, caller, calibration, expected_model)`
checks the selection again and rejects an infeasible result. It uses the greater
of each fitted and caller threshold, so a caller cannot weaken fitted controls.
Round-trip and changed-metadata tests cover this library path.

### Local HTTP interface

Build the optional server with `cargo build -p tack --features server --offline`.
On Apple Silicon, use `--features server,accelerate` for the local Accelerate path.
Set `TACK_SERVER_TOKEN` to a private random token with 64 hexadecimal characters.
Use the same token in the client `Authorization: Bearer ...` header. The token is
not a CLI argument and is not printed by Tack. The server requires the variable.

```sh
target/debug/tack serve data/models MODEL FIT 127.0.0.1:9000
target/debug/tack serve-trained EXPORT FIT 127.0.0.1:9000
```

Addresses must be numeric loopback addresses, such as `127.0.0.1` or `[::1]`.
Port zero selects a free port; the selected address is printed to stderr after
weights load. Every request needs an exact `Host` header for this address and the
bearer token. Browser `Origin` or `Sec-Fetch-Site` headers are rejected. This
interface is for local application clients. No CORS or remote binding is provided.

`GET /health` returns `ready` and `quality_accepted: false`. Readiness means the
worker channel is available; it does not accept model quality. `POST /v1/decide`
requires `Content-Type: application/json` and the existing decision input with
explicit controls. It returns the same decision JSON as `decide-fitted`, including
uncertain results, probabilities, ordered-score expectations, and fit identity.
The fit is fixed at startup. Changing models or fits requires a server restart.

The server loads weights once. One decision can read and process a body at a time;
additional decisions return 503. The worker retains its slot if a client disconnects
while inference runs. Bodies are limited to 128 KiB and strict JSON rejects duplicate
keys and unknown fields. HTTP headers are limited to 16 KiB. Header and body reads
have five-second limits. At most 16 TCP connections are served at once. Connections
close after one response and have a 300-second network limit. A network timeout
can close the response without cancelling active model computation.

Errors contain fixed codes and do not echo input or token contents. Status 400
means invalid input, 401 or 403 means denied access, 413 means a rejected body,
415 means an unsupported body format, 422 means a failed admission or decision,
and 503 means busy or unavailable. Responses use `Cache-Control: no-store`.
Ctrl-C stops new connections, drains open responses, then waits for active worker
computation before exit. These limits and the local interface do not establish
product latency, operational security acceptance, or model quality.

An authored local Smol check compared all three HTTP decision modes with the same
CLI request and fit. Complete JSON output matched, including a repeated request.
Access checks, duplicate-key rejection, health readiness, and Ctrl-C exit passed.
Temporary inputs were removed. The fit was authored for interface verification;
no reserved calibration or final test records were read. This check does not
accept trained exports or establish model quality.

A later operation check used the actual expanded-public 4B trained export and
its saved Metal confidence fit, after that candidate failed final-test quality.
A separate `server,metal` release binary returned all three modes through the
fitted CLI. First and repeated HTTP decisions matched the complete parsed CLI
result. Caller controls could not weaken the fitted thresholds; stricter choice
controls returned `uncertain`. Missing authorization returned 401, wrong Host
and Origin returned 403, and duplicate JSON keys returned 400. Health retained
`quality_accepted: false`. Ctrl-C exited zero and the listener closed. The
original scoring binary, model manifest, fit, and authored input stayed unchanged.

The two CLI observations, including model loading, took 37.542 and 30.542
seconds. Server readiness took 28.628 seconds. A separate measurement session
became ready in 29.211 seconds. Three identical requests, each containing choice,
score, and yes/no questions, took 1.768, 1.738, and 1.740 seconds. All returned
identical responses. macOS reported child-process peak RSS of 9,302,065,152
bytes. A snapshot near readiness showed 572,384 kB RSS. Neither measurement is
GPU memory or total unified-memory use. These are small authored-request
observations, not a general latency or memory bound.

The CLI ran with network access denied. The server sandbox allowed loopback
requests under a deny-all-network rule with localhost exceptions. A separate
socket probe under the same profile allowed loopback binding and rejected a
non-loopback connection with `EPERM`. No final-test requests were used for these
operation checks. This verifies the interface with an unaccepted model, not model
quality or a performance target.

### Apply a saved confidence fit offline

```sh
target/debug/tack decide-fitted data/models MODEL INPUT FIT
target/debug/tack decide-fitted-trained EXPORT INPUT FIT
```

These commands use the existing decision input with explicit controls for every
question. `FIT` is the complete output from `fit-confidence`, limited to 2 MiB.
Strict JSON rejects duplicate keys and unknown fields. The commands check the
bundle's internal binding and reject infeasible selections before model assets.
The runtime then checks the fit against its actual model identity and admits the
whole request before loading tensors. Library callers can use
`load_confidence_fit(json, expected_model)` and `LocalTokenizer::decide_fitted`.
The loader permits a valid infeasible fit for inspection; decisions reject it.

Library callers can use `LocalTokenizer::session(&fit)` to load weights once, then
call `LocalSession::decide(&input)` for each request. Session creation checks the
model identity and rejects an infeasible fit before loading tensors. The session
owns a fixed copy of the fit. Each request passes the existing full admission
checks before scoring and returns the same output as `decide_fitted`. Decisions
require exclusive access to the session. Cached tensors are cleared after scoring,
including scoring errors. This is a sequential library interface. The local HTTP
server uses it; product latency measurements remain pending.

The local-weight session check runs only when its asset path is supplied:

```sh
TACK_SESSION_MODELS="$PWD/data/models" RAYON_NUM_THREADS=4 cargo test -p tack-runtime \
  --features accelerate --offline --lib loaded_session_matches
```

On other CPU targets, use `--features checkpoint`. The check uses authored requests
and fits, and does not read calibration or final test records. It checks repeated
requests, changed state, rejected inputs, recovery from a scoring error, and exact
one-shot output equality for both pinned models. Temporary hard links let it check
that decisions continue after the session's temporary weight path is removed.
The original model files are preserved. This does not establish model quality.

The runtime applies the saved mode temperature to complete label scores, then
uses the greater of each fitted and caller threshold. Output `controls` contains
these effective controls. Optional `confidence` records the complete fit, its
typed JSON SHA-256, and the original caller controls. Existing calibration
metadata remains present. The bundle must state `quality_accepted: false`;
applying a fit does not accept a model or establish held-out quality. Invalid
inputs and failed runs return exit 1 with no partial stdout. The commands write
no files. Real calibration fitting and trained-model acceptance remain pending.

An authored local Smol check fitted one calibration case with all three modes
and explicit zero fitting requirements, then applied the saved bundle. Decisions
matched the calibrated command under the same effective controls. Output retained
the exact fit and original caller controls; the older command omitted confidence
metadata. Both fitted commands rejected a valid infeasible bundle before missing
assets. Temporary fixtures were removed. No real calibration or final test data
was used; this check does not establish pilot quality or trained-export acceptance.

### Score a fixed fit on final test data

```sh
target/debug/tack score-test-fitted data/models MODEL DATASET FIT
target/debug/tack score-test-fitted-trained EXPORT DATASET FIT
```

Run these commands only after the model, input format, scoring method, and fit are
fixed. They do not fit weights, temperatures, or controls. All four dataset splits
must pass isolation validation. Calibration records must match the fit's record
digest. Only test requests reach token preparation and inference, with all three
modes required. The whole batch passes existing case, answer, token, and context
limits before tensors load. Scores use one weight load and prefix caching.

The complete stdout result binds the model, fit and typed fit digest, test records,
predictions, and full input file bytes. Evaluation keeps every source and mode
separate and retains probability metrics and paired diagnostics. Additional groups
report hard targets, hard-target families, soft targets, selected/correct counts,
hard-target coverage, and selective accuracy. Soft targets never raise hard-target
coverage. Point estimates must meet the fixed 95% selective accuracy and 80%
hard-target coverage goals in every hard-target group, regardless of weaker fitting
requirements. Groups without hard targets have null pilot status. An all-soft test
set cannot pass. Exact threshold equality passes.

Exit 0 means the point-estimate pilot gates pass; exit 2 returns complete valid
results that fail those gates; exit 1 means invalid input or a failed run with no
partial stdout. `quality_accepted` remains false. No real final test data has been scored.

Each group's `uncertainty` uses method `family-hoeffding-two-totals-v1`.
It permits dependence within a family and assumes independent families, fixed
family sizes and group membership, and a model and fit fixed independently of
test outcomes. Grouping alone does not establish independence. The intervals
describe expected hard-target coverage `E[S]/N` and the ratio of expected totals
`E[C]/E[S]` when the expected selected count is positive. The accuracy interval
does not describe `E[C/S]`. Here `N` counts hard targets, `S` counts selected hard
targets, and `C` counts correctly selected hard targets. Soft targets are excluded.

For hard-target family sizes `n_f`, the count radius is
`sqrt(0.5 * sum(n_f^2) * ln(4/0.05))`. Hoeffding bounds and a union bound cover both
expected totals with at least 95% probability under those assumptions, within one
group. This is not a simultaneous guarantee across all source/mode groups. See
[Hoeffding (1963), Theorem 2](https://doi.org/10.1080/01621459.1963.10500830).
Clipped selected-count bounds give coverage bounds; correct-count and selected-count
bounds give conservative ratio bounds. If the selected lower bound is zero,
the ratio interval is `[0, 1]`. If no hard targets were selected, the ratio is
unavailable, not zero accuracy. With no hard targets both intervals are null.
Method and assumptions remain present in either case. A single family can give
the full `[0, 1]` range even with perfect observed results.

`effective_families = N^2 / sum(n_f^2)` describes the effect of unequal family
sizes; it does not test independence. `uncertainty_evaluated: true` means the
calculations ran, not that the assumptions or model quality were verified. The
intervals do not change the point-estimate gates. Authored and public data cannot
establish enterprise reliability. Tests cover unequal sizes, empty and unselected
groups, count limits, ratio bounds, and an exact finite independent-family experiment.
An authored native Smol check verified method and assumptions in all three output
groups, full-width single-family bounds, the exact fit digest, unchanged pilot exit
behavior, and false quality acceptance. Temporary fixtures were removed; real
final test records were not used.

An authored local Smol check exercised all three modes with a temporary four-split
dataset. Constructed test targets produced both exit 0 and exit 2. The complete
outputs matched independent native evaluation digests and exact data and fit
hashes. Each call used one test-only scoring pass. Changed calibration content
returned exit 1 before tensors. Fixtures were removed. These constructed targets
test report and gate behavior; they provide no model-quality evidence.

## Split roles and diagnostic pairs

The draft Rust library also has `decide(question, answer, controls)` for supplied
probabilities. `ConfidenceControls` sets a minimum top probability and a minimum
margin between the highest and second-highest probabilities, each in `[0, 1]`.
Threshold equality passes. The default thresholds are zero; exact top ties still
return an uncertain result. Reasons have fixed priority: caller abstention, tied
top labels, probability below threshold, then margin below threshold. Invalid
questions, distributions, or thresholds fail before a result is returned.

A selected result contains the caller's label ID. An uncertain result contains
its reason and no selected label. Both retain the full distribution, top
probability, and margin. Score questions also retain the expected value on the
caller's ordered scale. Choice and yes/no questions have no expected score.
These controls neither fit calibration nor establish measured accuracy. There
is no grant of execution authority. A separately fitted confidence bundle can
supply thresholds. This library step is connected to offline model inference
and the optional local HTTP interface.

### Draft offline decisions

With the optional checkpoint feature, `decide` runs one caller request against a
local pinned candidate and returns results for every question:

```sh
cargo build -p tack --features checkpoint --offline
target/debug/tack decide data/models smollm2-360m-instruct INPUT
```

`INPUT` is a JSON object with a draft `request` and a `controls` map. The map must
contain exactly the request's question IDs; every entry must specify both
thresholds. For example:

```json
{"request":{"version":1,"state":{"amount":2},"questions":{"eligible":{"type":"yes_no","instructions":"Is the amount at least two?"}}},"controls":{"eligible":{"minimum_top_probability":0.8,"minimum_margin":0.1}}}
```

The full input file is limited to 256 KiB, and its request still has the 128 KiB
contract limit. All questions, controls, prompts, and answer sequences pass
admission before weight loading. The command supports the contract's 1..32
questions and 2..256 labels per question, within the existing token and context
limits. It rejects invalid input without a partial stdout result. Each prompt
is prepared independently; answer branches use isolated prefix caches. Model
loading and scoring use only local pinned files.

Output format `tack-offline-decision-v1` includes model and tokenizer revisions,
weight and prompt hashes, runtime, device, precision, scoring format, the supplied
controls, and the decisions. It states `calibrated: false`. Selected results
contain a label; uncertain results contain a reason. Probabilities remain available
in both cases; score questions also retain their expected score. This is a draft candidate-model interface,
not a trained Tack model or a measured reliability claim. Calibration fitting on real data,
threshold fitting on real data, trained-model acceptance, and Bowline integration
remain pending. The local HTTP server uses a fixed confidence fit.

The separate calibrated commands apply a saved artifact to a base or trained model:

```sh
target/debug/tack decide-calibrated data/models MODEL INPUT CALIBRATION
target/debug/tack decide-calibrated-trained EXPORT INPUT CALIBRATION
```

They validate the decision input and read at most 1 MiB of strict calibration JSON
before opening model assets. The runtime checks the artifact against its full
configured model identity, then admits the full request before loading tensors.
Every label's complete raw sequence log score enters the saved temperature for
that question's mode. Caller confidence controls apply to the resulting calibrated
probabilities. Score expectations use those probabilities as well.

The output retains format `tack-offline-decision-v1` and adds `calibration`, with
the complete applied artifact and its `artifact_sha256`. This digest hashes compact
Rust typed JSON serialization, not the original file bytes. `calibrated: true`
means the saved temperature was applied. It does not mean the model or fitting
claims passed quality acceptance. The original commands remain uncalibrated and
omit `calibration`. No artifact grants policy or execution authority.

A temporary authored smoke check used SmolLM2 and a hand-set temperature of two
for each mode. All three distributions matched the complete raw-score temperature
calculation within `1e-12`; controls returned uncertain results and output included
the applied artifact identity. A weight-identity mismatch failed with empty stdout.
This verifies command operation, not calibration quality. The temporary fixture
was removed; no calibration or final test records were used. A real trained export
has not yet passed this command.

A temporary local smoke check ran both pinned candidates on one authored request
with choice, score, and yes/no questions. Both returned all three results with
valid distributions, checked metadata, supplied controls, and the expected score.
The choice used zero thresholds; score and yes/no used a top-probability threshold
of one and returned uncertain results. For the choice asking which description
matched `amount=2`, SmolLM2 selected `one` incorrectly and Qwen selected `two`.
This checks interface operation, not decision quality. The debug runs shared the
machine with the active development comparison; they are not a speed benchmark.
The authored fixture was temporary and was removed. Reserved dataset splits were
not used by this check.

Use `train` for fitting weights, `development` for model and prompt selection,
`calibration` for probability fitting and confidence thresholds, and `test` for
one final check after all settings are fixed. Do not use final test results to
select a model or change its settings. The builder preserves official public test
membership. It keeps the existing calibration hash bucket and takes development
from a different hash bucket of official training data. Synthetic development
uses three new families. The validator rejects family or normalized state overlap
between any two splits.

Existing data files are not changed in place. Rebuild into a new path with the
builder when needed; old three-split files still validate but cannot support
separate development selection. Generator changes update synthetic source hashes.
The original test and calibration case inputs and targets are preserved.

Synthetic variants now have an optional `diagnostic` object:

```json
{"kind":"option_order","base_case_id":"BASE_ID","question_id":"decision"}
```

`kind` can be `option_order` or `changed_criteria`. A variant must refer to a distinct
base without a diagnostic link, in the same split, family, and source. Only the
named question can change. Option-order pairs must retain the same descriptions,
labels, instructions, and targets, with a different option order. Changed-criteria
pairs must retain state, mode, and label IDs while changing the question and target.
Pair links are explicit; the evaluator does not infer them from case names.

Reports include pair counts, mean total variation between label probabilities,
top-label agreement, abstention agreement, and the fraction of hard-target pairs
where both predictions are correct. Total variation is half the sum of absolute
probability differences, aligned by label ID. For option-order pairs, low variation
and high agreement are desired. For changed criteria, both-correct accuracy checks
whether the answer follows each criterion; a response change alone proves nothing.
Ties follow each request's label order and can reduce agreement even when the
probability distributions match. Abstention does not remove pairs from these metrics.
Soft targets are excluded from both-correct accuracy. Groups remain separate by
split, public or synthetic source, dataset, mode, and diagnostic kind.

## Report hashes and JSON input

Report version 2 has `digests.data_sha256` and `digests.predictions_sha256`.
The encoding `tack-serde-json-array-v1` hashes compact UTF-8 JSON arrays serialized
from Tack's typed records, in supplied record order. Map keys are sorted; option
order is retained. These hashes identify parsed records, rather than original file
bytes. They are not a general cross-language canonical JSON format.

CLI reports also have `input_sha256` with hashes of the exact data and prediction
file bytes read in the same pass as parsing. A newline change alters the file hash.
Uniform predictions have no input file, so their file hash is `null`; their record
hash is still present. Library evaluation has no input-file hashes.

Use `tack_core::parse_json` for text input. It rejects duplicate decoded object keys
at every depth, including keys written with JSON escapes. The CLI uses this parser
for both files. JSON float parsing also preserves serialized f64 values exactly,
so reading generated predictions again retains their values and record digest.
Direct `serde_json` deserialization of draft types does not reject duplicate keys.
CLI limits remain 1 MiB per line, 128 MiB per file, and 50,000 records.
The optional loopback HTTP server uses the same strict parser. Its request body
limit is 128 KiB. The contracts remain draft; no public API stability is claimed.

## Model candidates and pilot acceptance

Both pinned candidates now have complete development measurements. Neither passes
all fixed pilot gates. Qwen is selected only for the first local training trial;
model quality remains unaccepted. The shortlist was checked on 2026-10-12:

| Candidate | Licence and size | Rust path | Main check still needed |
| --- | --- | --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE); 0.6B class | Candle has a [Qwen3 implementation](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/qwen3.rs) | Base development gates fail; first trained trial failed yes/no gates; second trial pending |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Apache-2.0; 360M class | Its [config uses Llama](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/main/config.json); Candle has a [Llama implementation](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/llama.rs) | Base development gates fail; retain as the smaller baseline |

The complete comparison used all 779 development cases: 611 public BANKING77
and 168 synthetic cases, with CPU f32 and Apple Accelerate. Both complete reports
passed the evidence checker; both failed quality gates. The native uniform report
was also recomputed independently and matched both baselines exactly.

| Base candidate | Public intent accuracy | Synthetic choice accuracy | Synthetic score accuracy | Synthetic yes/no accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 30.28% | 95.83% | 66.67% | 50.00% |
| SmolLM2-360M-Instruct | 4.26% | 31.94% | 37.50% | 50.00% |

Qwen passes the choice-mode accuracy and changed-criteria gates, but fails option-order
agreement (87.5%, required 95%) and mean total variation (0.1641, limit 0.02).
Its score and yes/no accuracy fail. Public probability metrics and synthetic
score log loss and yes/no probability metrics fail to beat uniform. Smol fails
all pilot checks. These results do not establish general decision quality.

The training-trial selection rule was fixed before Qwen completed: prefer a
candidate that passes all pilot gates; otherwise compare the lowest synthetic
accuracy across the three modes, then mean changed-criteria pair accuracy, then
public accuracy. An exact tie favors the smaller model. Qwen wins the first
comparison, 50% versus 31.94%. This selects a training experiment only.

The dataset digest is `dbac4acb34d4453d49aaef571c272fe07fd1056fb5dc484c57817ba134fb3ed7`.
Both selected-record digests are `5b23ce92de93429c94c792c8ea7e9679ff2186da471c58e6186e0ef523e688ba`.
Prediction digests are `9c92f2afa5d5dfcb6e9ec674cf84d79760ad3f7cd5ba410fdf8c5157a8fec9db`
for Qwen and `831911c21ab3212a7f91ba60f69e35628384c39d6bff73220c1ab6ef62bc7188`
for Smol. The scoring binary digest is
`5a0c6a5710dfb60ab984008a559055a4b653730d0e48f5b44d4a75629b3bbf2b`.

The first Qwen trial used the training extension, 940 steps for its 940 questions,
seed 17, learning rate 0.00001, CPU f32, and a 21,600-second worker limit.
The run completed all 940 steps and saved an export. Trained parity passed the
seven authored fixtures below. It then scored all 779 development cases: 611 public
and 168 synthetic. The evidence checker exited 2 because the result failed quality
gates. Synthetic choice and score accuracy were both 100%; yes/no accuracy was 50%.
None of the 24 changed-criteria yes/no pairs had both answers correct. Public
accuracy was 60.72%; public Brier score was 0.65395 and log loss was 3.00053. The
yes/no Brier score was 0.77235 and log loss was 1.13048, so all four yes/no gates
failed. The scoring output digest is
`2aead069258b8914d2518bf62e25c4341d8ac01f8478131071392ca844d96214`; the prediction
digest is `6ccb8115c419986a9d61a1d2bc481744049c369fe9a8545054de67cbd1a4a9d9`.
The dataset digest remains
`dbac4acb34d4453d49aaef571c272fe07fd1056fb5dc484c57817ba134fb3ed7`. These results
do not establish broad decision quality. A separate cached-forward diagnostic on
16 development yes/no questions from the first eight paired states selected “yes”
for all 16 and got 8 correct. On a balanced 16-question training diagnostic (eight
refund and eight extension cases), it got 9 correct; seven of eight “no” targets
were incorrect. These small samples do not give the top-label count across all 48
development yes/no questions. No model is accepted. Calibration and final test data
remain reserved.

The second trial completed with the same 940 training questions, three epochs
(2,820 steps), seed 17, and learning rate 0.00001. Its ignored export path is
`data/training/qwen3-pilot-v2-three-epochs`. It passed parity but failed three of four
checks on all 48 development yes/no questions, as detailed below. Calibration and
final test data remain reserved. No paid job is authorized.

SmolLM2 is the smaller memory candidate; Qwen3 is the larger comparison candidate.
Parameter count alone does not show speed or decision quality.
[Candle](https://github.com/huggingface/candle) is a possible Rust runtime with CPU
and CUDA support. Apple Silicon support and performance still need local
checks before runtime selection. CPU tensor loading passes for both pinned checkpoints. Linux CPU and NVIDIA checks will follow later.
Pin model, tokenizer, runtime revisions, file hashes, and licences before a trial.
Offline inference must load only local files and make no network requests.

Before fitting weights, run the same fixed input format and probability method
on development data for both candidates. Score all labels from model outputs;
do not treat probabilities written in generated text as calibrated confidence.
Check multi-token label handling and option-length bias. Keep the final test split
out of selection runs. The following are internal pilot gates, not GA claims:

- Every output must pass the draft contract and distribution checks. Record failure
  counts; no dropped cases or silent fallback.
- Brier score and log loss must both beat uniform on each development source and
  mode. Report hard-target accuracy and score error separately.
- Synthetic development accuracy must reach 95% in each mode. Option-order pairs
  must reach 95% top-label agreement with mean total variation at most 0.02.
  Changed-criteria pairs must reach 90% both-correct accuracy in each mode.
- Fix the model, prompt, probability method, and pilot gates before calibration.
  Fit calibration and choose confidence thresholds only on calibration data.
  The final test target is at least 95% selective accuracy at at least 80% coverage
  in each hard-target source and mode. Report counts and family-aware uncertainty;
  this small dataset cannot establish enterprise reliability.
- Before using Rust model outputs for selection, compare them with Python on identical local
  inputs. Require identical token IDs and top labels, with maximum absolute
  probability difference at most 0.0001 in the chosen precision. Quantization
  needs a separate quality check.
- Measure load time, median and p95 decision latency, peak memory, and model-file
  size on the named Apple Silicon machine. Set product speed and memory limits
  before any performance claim. Exercise the 2,048-token input boundary once
  a tokenizer is installed; reject over-budget requests.

These numerical gates are initial engineering choices and require measured evidence.
If a candidate fails, report the failure; do not change gates after seeing final test
results. Public intent scores and synthetic diagnostics remain separate. Neither
source proves general enterprise decision quality.

The current cloud spending cap is **USD 0**. No paid training, inference, storage,
or cloud job is authorized. A future paid run needs an approved total cap, runtime
limit, and stop control before it starts.

## Local model metadata checks

### Local training runner

`tools/train_local.py` supports a bounded CPU or Apple MPS f32 full-weight training
pilot for either pinned candidate. It uses the libraries in `tools/requirements-forward.txt`.
Choose a model and step limit explicitly after the development comparison; the
tool does not select a candidate or start a paid job.

```sh
.venv/bin/python tools/train_local.py target/debug/tack data/cases-training-extension.jsonl data/models \
  --model smollm2-360m-instruct --steps 940 --max-seconds 3600 \
  --output data/training/smollm2-pilot
```

This command is an example, not an accepted training schedule. The runner validates
the complete four-split dataset with Rust, then prepares only training cases.
Every training prompt must match Rust token IDs and pinned metadata. It checks
all label encodings and context budgets before the worker loads weights. A pilot
supports at most 2,500 training questions and 10,000 optimizer steps. Reserved
development, calibration, and final test questions never reach training preparation
or the optimizer.

The default `answer-token` objective is the target-weighted sum of next-token
negative log likelihood for each complete JSON label and its end token. Prompt
predictions carry no loss. Positive soft targets contribute their weights. This
teacher-forced objective is not probability calibration and is not normalized over
the supplied choices.

The opt-in `--objective candidate-distribution` objective scores every supplied
label, including labels with zero target weight. For candidate `i`, it uses the
negative sum of token log probabilities for the complete JSON label and end token,
then minimizes `-sum(target_i * log_softmax(-NLL)_i)`. It does not divide by answer
length. The trainer checks that each question has 2..256 unique nonempty labels,
finite target weights in `[0, 1]`, and target weight sum within `1e-8` of one. It
does not renormalize targets.

Candidate-distribution training sets the model to evaluation mode so dropout is
off. It first scores candidates without gradients, computes stable probabilities
from detached CPU f64 scalars, then replays one candidate graph at a time with the
exact loss gradient. It checks replay scores before each update. This bounds graph
memory to one candidate, but needs two forwards per candidate and CPU scalar copies.
The candidate loss is the categorical objective value, not the signed replay
surrogate. Neither objective establishes model quality.

Each optimizer step uses one question; questions shuffle with a fixed seed each
epoch. AdamW updates full model weights with gradient clipping. Learning rate,
step count, and seed are explicit or recorded defaults. CPU is the default. The
runner records the selected objective as `complete-answer-token-nll-sum-v1` or
`complete-candidate-distribution-nll-v1`; older task files without an objective
continue to use answer-token training.

The decoder processes the full prompt and complete answer. For an answer of A
tokens, including the end token, the trainer asks Qwen3 or Llama to project only
the last A+1 hidden rows into vocabulary logits. The first A rows score the same
answer positions as the full output path. Tiny CPU and MPS tests compare weighted
losses and every parameter gradient with the full path, at absolute tolerance
0.00001 and relative tolerance 0.0001. They cover single-token edges, longer answers,
and soft targets. This reduces unused output rows; full-model speed and peak-memory
effects have not been measured.

Use `--device mps` for Apple GPU training. Explicit MPS requires an available
PyTorch MPS backend and rejects `PYTORCH_ENABLE_MPS_FALLBACK=1` before model or
dataset access. The worker checks these conditions again. Weights and input tensors
use the selected device; weights move to CPU before safetensors export. Metadata
records the training device. This is separate from the Rust inference device.

The CPU training tests and tiny MPS tests pass on this Mac. The GPU worker test
checks actual model and input placement, finite training values, weight changes,
and CPU reload of the f32 safetensors export. These checks do not prove model quality
or determinism across full GPU runs.

The full Qwen runner also completed one MPS training step with the existing
four-split dataset. It prepared all 940 training questions, used no reserved split
for training, and exported one f32 checkpoint. Rust verified the completed export;
all 310 stored tensors reloaded on CPU as finite f32 values. The export passed the
seven-question Python/Rust/Metal parity fixture, including 77 labels and 566 answer
tokens, and a CPU/Metal comparison using the same Rust binary with explicit device
selection. Cached and separate Rust scores matched exactly. Maximum probability,
logit, and token log-probability differences against Python were
3.5140442300324315e-6, 0.00013366040039386462, and 6.998718926798375e-5.
Top labels and repeated requests matched. Fixed parity limits were unchanged.
This verifies one full-model training/export step; it does not establish quality,
speed, or determinism across complete training runs.

`--max-seconds` is a hard subprocess limit for model loading, training, and saving.
Dataset validation, token preparation, export checks, and publication occur outside
that limit. A timeout kills the worker and removes temporary files without a
published checkpoint. Publication refuses any existing output path. The completion
marker `training.json` is linked last; readers must require this marker before using
an export. A failure removes files linked by the publisher. This does not promise
durability across a machine or filesystem failure.

The worker writes progress to stderr after step 1, every 25 steps, and the final
step. Elapsed time starts when the training loop starts, after model loading. The
remaining-time estimate covers training steps only; it excludes model loading and
export. These values are operational estimates, not quality metrics. The worker
keeps its final JSON result on stdout.

The export retains pinned configuration, tokenizer, model-card and available licence
files, and adds one trained safetensors checkpoint. Training metadata binds the base
weights, raw dataset bytes, selected training records, source attribution, versions,
settings, loss values, and output file hashes. It states `calibrated: false` and
`quality_accepted: false`. Loss values describe training steps, not held-out quality.
Rust can now load these pilot exports through `LocalTokenizer::load_trained`.
The loader requires the completion marker, checks its strict JSON schema and pilot
limits, and verifies the trained weight size and hash. All other files must match
the embedded base-model pins. Trained weights may contain up to 4 GB, to allow a
full f32 Qwen export. Inference checks the weight bytes again before loading tensors.
These are file integrity checks. Metadata is supplied locally; it does not prove
that training occurred, that source claims are true, or that a model meets quality
requirements.

```sh
cargo run -p tack --offline -- prepare-trained data/training/smollm2-pilot request.json
cargo run -p tack --features checkpoint --offline -- check-checkpoint-trained data/training/smollm2-pilot
cargo run -p tack --features checkpoint --offline -- decide-trained data/training/smollm2-pilot decision-input.json
cargo run -p tack --features checkpoint --offline -- check-forward-trained data/training/smollm2-pilot requests.json
cargo run -p tack --features checkpoint --offline -- check-forward-cached-trained data/training/smollm2-pilot requests.json
```

Prepared inputs and checkpoint summaries add a `trained` identity with base,
trained-weight, training-manifest, dataset, training-record, and training-tool
hashes. The existing `model` and `revision` fields describe the base architecture
and upstream revision. Base-model outputs omit the `trained` field. Trained
forward and decision outputs retain this identity in their prepared inputs.
`verify-trained EXPORT` checks the pilot files and returns their trained identity
without loading model tensors. With the checkpoint feature,
`score-development-trained EXPORT DATASET` uses the same development-only admission
and scoring path as the base candidates. It returns trained lineage alongside the
raw data and prediction digests. The gate checker requires the export explicitly:

```sh
target/debug/tack score-development-trained data/training/smollm2-pilot data/cases-development.jsonl | \
  .venv/bin/python tools/check_development_gates.py target/debug/tack data/cases-development.jsonl \
    --trained-export data/training/smollm2-pilot
```

The checker uses Rust to verify the export bytes, requires an exact match with the
reported trained identity and weight hash, and recomputes all development metrics.
It keeps the same pilot quality gates and returns the verified lineage. These checks
bind the supplied evidence to files; they do not attest how predictions were made.
The first trained candidate completed this path and failed its quality gates. A
second three-epoch trial is running.

The existing parity checker also accepts `--trained`. Its directory argument then
names one pilot export and `--model` is required. Rust verifies the files first;
Python loads those local weights with the pinned base tokenizer and configuration.
The checker requires trained lineage in every prepared input and verifies the
export again before it reports a pass. Token, logit, score, probability, repeated
request, and prefix-cache checks retain their existing tolerances. It uses authored
fixtures, not calibration or final test data. For an Apple Accelerate binary:

```sh
.venv/bin/python tools/check_forward_parity.py target/debug/tack data/training/smollm2-pilot \
  --model smollm2-360m-instruct --trained --cached --wide-labels --cpu-backend apple-accelerate
```

This command needs an actual completed export. The first local Qwen trial is saved
at the ignored path `data/training/qwen3-pilot-v1`. The runner exited 0 after all
940 steps. Its selected training-record digest was recomputed from the input and
matched the manifest; its tool digest matched the actual runner. Native
`verify-trained` passed all file checks. The trained weight digest is
`83c7d786417c1335dd3f6bba27b3a06f36bf2b792fe7162f56397b8bfd718e8a`,
and the training-manifest digest is
`0e90091bcc6c5ac489fa058a4452a807474d49ca1edb0c2d3c7113461952ffae`.
The trained weights differ from the pinned base weights.

```sh
cargo build -p tack --release --features accelerate --offline
RAYON_NUM_THREADS=4 .venv/bin/python -O tools/check_forward_parity.py \
  target/release/tack data/training/qwen3-pilot-v1 --model qwen3-0.6b \
  --trained --cached --wide-labels --cpu-backend apple-accelerate
```

This actual trained-export run passed all seven authored questions, including
the 77-label fixture and all three modes. The cache path matched separate Rust
prefix scoring exactly. Top labels and repeated requests matched. Against Python,
maximum probability difference was `0.0000002761`, selected-logit difference was
`0.00011424`, and token-log-probability difference was `0.00003337`. These remain
within the unchanged `0.0001` probability and `0.001` logit/log-probability limits.
The export was verified again before the checker reported success. This verifies
the tested inference paths; it does not establish development quality, calibrated
confidence, product performance, or parity for every possible input.

Exports that claim fitted calibration or accepted quality are not supported by
this pilot format. The first full trained-development run completed and failed
quality gates. The second trial is running. Calibration and final test data are
reserved.

The learning loop has passed a temporary tiny causal-model test: answer tokens and
the end token receive gradients, prompt-only predictions do not, training loss
falls, weights change, and safetensors export reloads with identical logits. This
is a mechanical training check, not evidence about either full candidate. The Qwen
trial above now supplies a real trained export and measured parity. Its first-step
NLL was `13.74135` and last-step NLL was `0.055466`; these are different training
questions and are not a before/after evaluation or a quality claim.
A complete token check prepared all 940 training questions in a temporary
extended dataset for both candidates. Qwen used at most 1,214 prompt tokens and
17 answer tokens; Smol used at most 1,476 prompt tokens and 20 answer tokens.
Both passed the Rust/Python token and context checks. The source dataset remained
unchanged. This job used no reserved-split preparation or model fitting.
Run the optional gradient tests with the pinned environment:

```sh
TACK_TRAINING_TESTS=1 .venv/bin/python -m unittest discover -s tools/tests -p test_train_local.py -v
```

`tools/models.json` pins full upstream commit hashes, file sizes, and SHA-256
hashes for the candidates. The model cards record the declared Apache-2.0 licence.
Qwen also supplies a separate licence file. SmolLM2's pinned repository has no
separate licence file; its model card is the licence evidence. The weight hashes
come from upstream file metadata. The original two weight files were checked
against local downloads. Both larger candidates' files also match their pins.

The metadata and weight fetch commands are separate network actions. Existing files
are checked and never overwritten. All runtime commands read local files only.

```sh
python3 tools/model_assets.py fetch-metadata qwen3-0.6b data/models
python3 tools/model_assets.py fetch-metadata smollm2-360m-instruct data/models
python3 tools/model_assets.py fetch-weights qwen3-0.6b data/models
python3 tools/model_assets.py fetch-weights smollm2-360m-instruct data/models
python3 tools/model_assets.py verify qwen3-0.6b data/models --require-weights
python3 tools/model_assets.py verify smollm2-360m-instruct data/models --require-weights
```

Files live under `DIRECTORY/MODEL_KEY/COMMIT_HASH/`. The tool rejects mutable
revisions, unsupported paths, duplicate manifest keys, symlink files or model
directories, missing metadata, and size or checksum mismatches. Weight downloads
are streamed to temporary files and published only after size and hash checks.
A failed download leaves no partial model file. Assets stay in ignored `data/`.

Two larger pretrained candidates are pinned for an inference-first comparison:
`qwen3-1.7b` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and
`qwen3-4b-instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`.
Both use split safetensors files. Their total pinned weight sizes are
4,063,515,592 and 8,044,982,000 bytes. Licence, tokenizer, configuration, and index
metadata and weight files have been downloaded and checked. Actual weight loading, prediction
parity, and quality acceptance remain separate gates. Neither candidate is
accepted by adding its pins.

The asset tools support two to eight consecutively numbered shards, with at most
4 GB per shard, 12 GB of weights per model, a 1 MiB index, and 16 MB per shard
header. They reject mixed single-file/sharded layouts and unpinned safetensors
files. Every file has a size and hash pin. The index must match the actual tensor
names, shard locations, and payload size; duplicate keys or tensors fail. Valid
parts of an interrupted download are retained and checked before fetching missing
parts. Rust loads owned, verified buffers rather than reopening unchecked files.

The pinned 4B upstream index declares 8,045,591,552 tensor bytes, but its 398
tensors contain 8,044,936,192 bytes. Its optional `shard_payload` pin records both
exact values. Verification checks the upstream declaration against the first pin
and the complete stored tensor payload against the second. All file hashes,
tensor names, routing, offsets, and runtime shape checks still apply. Other
models require the index total to equal the stored payload. Upstream files are
not changed. This compatibility check does not establish model quality.

Single-file model identities keep their original weight-file SHA-256. A sharded
identity is SHA-256 of ASCII `tack-weight-set-v1\n`, followed by rows sorted by
filename for the index and all shards. Each row is `name\tsize\tsha256\n`.
Python and Rust use the same encoding. The 4B model uses the pinned
`qwen3-instruct` profile, which omits the empty thinking block. Existing model
prompt bytes stay unchanged. Full-weight training still supports only the original
two models; a full-weight export from a sharded base fails explicitly. The separate
adapter path below supports the pinned Qwen3 candidates.

### Larger candidate measurements

Both larger checkpoints now load on CPU. Python, Rust CPU, and Metal f32
prediction parity passed on seven authored questions, including 77 options and
566 answer tokens. Repeated requests, prefix-cache scores, and top labels matched.
The largest probability differences from Python were 0.000000362 for 1.7B and
0.0000263 for 4B, below the fixed 0.0001 tolerance. These checks establish runtime
agreement on those inputs, not answer quality. All 112 Rust tests and 129 Python
tests passed, including four MPS tests with CPU fallback disabled. Formatting,
Clippy, and independent review passed.

The unchanged four caller probes required twelve correct answers and choice-order
total variation at most 0.02. The 1.7B base answered 8/12 correctly, with variation
0.772778. The 4B base answered 10/12, with variation 0.000000118. Its two errors
selected `high` instead of `low` on changed-state and changed-criteria score
questions. Neither candidate passed this gate.

The same frozen 96-case development sample was then used to measure the failures.
It contains 32 questions per mode and sixteen changed-criteria pairs per mode.
Both native scoring and independent native re-evaluation completed successfully.
Neither model had tied top probabilities. Both fail the fixed requirement of at
least 30/32 correct unique tops in every mode.

| Base candidate | Choice correct | Score correct | Yes/no correct | Changed-criteria pairs with both answers correct: choice / score / yes-no |
| --- | ---: | ---: | ---: | --- |
| Qwen3-1.7B | 22/32 | 13/32 | 17/32 | 7/16 / 0/16 / 2/16 |
| Qwen3-4B-Instruct-2507 | 30/32 | 17/32 | 22/32 | 14/16 / 1/16 / 6/16 |

The 4B candidate has the higher minimum mode accuracy on this sample, so it is
preferred for the next bounded training experiment. It is not an accepted model.
First establish a training path that fits the 48 GiB Mac and check its gradients,
export integrity, and Rust prediction parity. Do not start a full-weight 4B AdamW
job: f32 parameters, gradients, and two optimizer moments alone need about 64 GB.
No larger-candidate training, full development run, calibration fitting, or final
test inference has run. Quality gates remain unchanged; paid-job spending stays
at USD 0.

The source sample SHA-256 is
`3e4b4255e0c94d75b7a935029bda63c4b8110ad4c42621fa01a357bcc46171dd`.
Its typed `tack-serde-json-array-v1` data digest is
`cd736207b6c76807900a173f383d3310519ee9afc3c9f4399566b649bf0d1243`.
Typed prediction digests are
`13c33093523295aff6a704e34d8a39fe0b26429d08b33824114237fa1b7b47dd`
for 1.7B and
`dca3f962ba8898052e8396088026acfd467c459fe82b5ea3c7a31cb4d87af973`
for 4B. The scoring binary SHA-256 is
`6c96271cdf95c872b6cb8d8252ef2477da166f16fbafb099efe6668e3291b9ca`.
Both probe and sample runs used OS-level network denial and denied reads from the
linked worktree. Assets and binaries are preserved in the primary checkout.

The first adapter building block is available in `tools/lora.py`. It adds f32
low-rank matrices only to every Qwen3 causal LM query and value projection, with
rank 1..32 and a bounded scale. The base model, including tied embeddings, stays
frozen. Zero-initialized output factors preserve the base output; local seeds do
not change the global random generator. All targets are checked before replacing
modules. CPU and MPS tests compare outputs and input/factor gradients against a
dense matrix oracle and exercise a tiny real Qwen3 causal LM. The complete Python
suite passed 138 tests with no skips at that step.

`tools/train_adapter.py` now adds a separate train-only adapter experiment path.
It uses the same Rust preparation, token limits, pinned Python libraries, and
answer objectives as full-weight training. Its default is rank 8, alpha 16.0,
learning rate 0.0001, and candidate-distribution loss. Only query and value adapter
factors enter the optimizer and gradient clipping. Non-reentrant gradient
checkpointing is on by default and requires zero dropout. Hard and soft target
losses, every adapter gradient before clipping, and updates match a
checkpointing-disabled reference on tiny Qwen3 models on CPU and MPS. These are
mechanical checks; the actual one-step 4B measurements are below. Model quality
remains unaccepted.

Adapter training also accepts explicit `--device cuda`. CUDA must be available;
there is no automatic CPU fallback. The worker uses f32 parameters, requests IEEE
FP32 matrix multiplication, and checks model and adapter parameter placement.
CUDA memory measurements distinguish current and peak allocated bytes from
current and peak reserved bytes. CPU and MPS measurement fields stay unchanged.
Rust accepts CUDA provenance only for adapter exports; full-weight training stays
CPU/MPS-only. The runtime inference backends are unchanged.

CUDA boundary tests run on CPU with mocks. Real NVIDIA gradient and update checks
are opt-in and remain required before a CUDA execution claim:

```sh
TACK_TRAINING_TESTS=1 TACK_CUDA_TRAINING_TESTS=1 .venv/bin/python -m unittest \
  tools.tests.test_train_adapter.CudaCheckpointedAdapterTrainingTests -v
```

With this gate enabled, unavailable CUDA fails instead of skipping the hardware
check. The local suite passed all 118 Rust tests and 187 of 190 Python tests,
including actual MPS and native export checks. The three NVIDIA-only tests were
not enabled on this Mac. Formatting, Clippy, and the Metal release build passed.
Independent review closed a missing-helper defect in the CUDA test harness; a
CPU regression now exercises that harness. No blocking findings remain.
These local tests do not establish the Mac runtime's NVIDIA compatibility. The
[ZeroGPU documentation](https://huggingface.co/docs/hub/en/spaces-zerogpu)
requires a Gradio GPU function and a supported Python/PyTorch environment. The
Mac library pins stay on PyTorch 2.14.1. ZeroGPU rejected that version, so its
separate comparison runtime explicitly pins PyTorch 2.13.0. All other library
pins stay the same. The runner rejects version mismatches and reports both the
comparison runtime and `mac_training_runtime_match: false`. This is not evidence
that the Mac training runtime works on NVIDIA. Extra paid use remains limited
to USD 0. Quota must be checked before any GPU call, since included quota can
overflow into credits.

`tools/prepare_zerogpu_space.py` prepares an offline Space bundle from an exact
source-file allowlist. It copies no datasets, pretrained weights, tokens, tests,
or Git history. It pins the runtime, Gradio 6.30.0, and Spaces 0.51.3, and records
each file's size and SHA-256. Existing outputs and symlinked or special source
files are rejected. No API call or upload is part of preparation.

```sh
.venv/bin/python tools/prepare_zerogpu_space.py --output data/zerogpu/tack-cuda-smoke-next
```

The bundled app stays disabled unless `TACK_ZEROGPU_ENABLED=1`. When enabled,
it places a tiny Qwen3 model on CUDA at startup and exposes one fixed, no-input
compatibility check. A web-process guard permits one GPU call even if that call
fails; the GPU lease has a 30-second limit. The check runs two mixed-source LoRA
steps and compares all adapter factors and losses with a CPU reference. It also
checks finite factors, a changed adapter, and an unchanged base. Initial CPU
snapshots are taken before CUDA placement. CPU reference training runs inside
the GPU lease while its model parameters remain on CPU; this avoids an optimizer
CUDA-stream query before ZeroGPU grants a real device. Reference work counts
toward the same lease and elapsed time. This check does not train or accept the 4B model.
Space privacy and available quota must be verified before enabling or invoking it.

One explicitly approved call completed in the private `datavert/tack-cuda-trial`
Space on PyTorch 2.13.0. All fixed CPU/CUDA checks passed: maximum adapter-factor
difference was `1.2689270079135895e-8`, loss difference was zero, all factors were
finite, the adapter changed, and the base stayed unchanged. The two-step check
took 0.848 seconds within the lease and used 2.85954 included GPU seconds. Quota
changed from 2,400 to 2,397.14046 seconds; over-quota use was zero. The Space was
then paused and verified to have zero running replicas. No second call was made.
The deployed nine-file snapshot has `bundle.json` SHA-256
`3377f492040690388e75a945779edc228552e2b238df231a2176d6eb3616a702`.
It remains preserved locally; rebuilding from current tools records fresh source
hashes. This tiny compatibility result establishes neither 4B training capacity
nor model quality or production latency. The actual Mac runtime remains 2.14.1.

The adapter-only option `--objective public-answer-synthetic-candidate` uses
complete target-answer token loss for public training records and the existing
candidate-distribution loss for synthetic records. Selection uses the validated
training record's `source.kind`; unknown kinds fail. Public preparation retains
positive target answers, including soft-target weights, while synthetic
preparation retains every candidate and its target weight. A one-hot public
question with 77 labels needs one training forward pass. Synthetic replay and
factor-only optimization keep their existing checks. Both paths include the
complete JSON label and EOS; prompt tokens carry no loss.

The completion record names this policy
`public-answer-synthetic-candidate-nll-v1` and retains data and helper-source
hashes. Rust accepts it only in adapter exports. Full-weight CLI choices and
existing objective defaults stay unchanged. Mixed step losses come from different
objectives and must not be compared as a single quality trend. CPU and MPS checks
compare mixed hard/soft examples with full-autograd loss, raw and clipped
gradients, and AdamW updates. All 118 Rust and 168 Python tests passed, including
actual MPS and native export checks. Independent review found no blocking issue.
These checks do not accept model quality.

The actual mixed-objective 4B memory check completed two MPS steps, one per source.
Native preparation of all 2,360 training questions identified the largest public
prompt at 1,210 tokens with 77 labels, and the largest synthetic prompt at 227
tokens with three labels. The selected original records formed a two-case train
split; all original non-training lines stayed byte-identical. No held-out request
was tokenized or scored. Its dataset SHA-256 is
`eb6ef9aacce889106593b7f6dab06d62e655db7c04406d4ca7778942eb30a138`.
The worker completed in 13.836 seconds, including loading and saving. Maximum
process RSS was 24,507,367,424 bytes; post-step MPS current and driver allocation
snapshots were 16,247,945,728 and 18,968,821,760 bytes. These snapshots are not peak
GPU measurements. Both source losses were finite; their different objectives
make a first/last loss comparison unsuitable as a quality measure.

The export at `data/training/qwen3-4b-public-synthetic-smoke-v1` passed native
verification. All ten pinned base assets remained unchanged and all 144 adapter
tensors were finite F32. Completion-record SHA-256 is
`7422aadf7314d987576047272ee410fbc1dacc345f5801cbe04cdf4cc2778ba9`.
Actual Python CPU, Rust CPU, and Metal parity then passed the seven-question,
566-answer-token fixture, including 77 labels. Maximum probability, target-logit,
and token-log-probability differences were `0.0000035477307884779208`,
`0.0002972856445282446`, and `0.0003049390289184828`, within the unchanged limits.
Top labels, repeated requests, cached reference scores, and the CPU baseline
matched. This two-step export is a resource and parity check only.

The new `tack-lora-training-v1` completion record binds the unchanged pinned base
files, train-only records, tool and five helper-source hashes, settings, and
`adapter.safetensors`. Source hashes must remain unchanged across the job.
The worker saves no full model file. The parent checks the base files again,
links them into the export, writes the completion marker last, and runs native
verification before publishing a new output directory. Existing outputs are never
replaced. Hard links share storage; do not edit exported base files in place.

Adapter files are limited to 128 MB with a 16 MB header. Verification requires the
exact per-layer query/value A and B tensor names, config-derived shapes, contiguous
offsets, finite f32 values, and a size and SHA-256 pin. Native file opens use
descriptor-level no-follow and nonblocking flags, then require a regular file.
This currently requires Unix; other platforms fail closed. Rust rechecks owned
bytes and adds `B @ A * (alpha / rank)` while loading the f32 base weights. A
nonfinite merged weight fails. No Python is needed for inference. Python parity
explicitly applies the verified adapter to the base; loading the base alone is
not an adapter check. Existing full-weight exports retain their identity format.

The effective adapter weight identity is SHA-256 of ASCII
`tack-lora-weight-set-v1\nbase\tBASE\nadapter\tADAPTER\nrank\tRANK\nalpha_f64_bits\tHEX\ntargets\tq_proj,v_proj\n`.
`BASE` is the pinned base weight-set identity; `ADAPTER` is the adapter file hash.
`HEX` is the 16 lower-case hex digits of the big-endian float64 alpha bits. Python
and Rust test the same encoding. The completion record is provenance, not proof
that training occurred or that quality gates passed.

After building a Metal binary, a one-step memory check can use:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python tools/train_adapter.py \
  target/metal/release/tack data/cases-caller-pilot-v6.jsonl data/models \
  --model qwen3-4b-instruct-2507 --output data/training/qwen3-4b-lora-smoke-v1 \
  --device mps --steps 1 --max-seconds 600
```

The time limit covers the worker's loading, training, and adapter save. Its memory
measurements include process maximum RSS and post-step MPS current/driver snapshots;
those snapshots are not peak GPU measurements.

The actual one-step MPS smoke completed on the 48 GB Apple M5 Pro. It prepared
804 training questions, updated 2,949,120 adapter parameters, and published
`data/training/qwen3-4b-lora-smoke-v1`. Its finite loss was
`0.5750347169793483`. Worker elapsed time was 4.943 seconds, excluding parent
preparation. Process maximum RSS was 24,512,839,680 bytes; post-step MPS current
and driver allocations were 16,247,945,728 and 16,675,586,048 bytes. These are
one-step resource observations, not a full-training or product latency estimate.
All ten pinned base files were unchanged, and all 144 adapter tensors were finite
F32 values. Native verification passed. The adapter file SHA-256 is
`cb53477f90ba03a149b7e362164749e5e8532e99febbd6e410cff9bb6cb02f8f`;
the completion-record SHA-256 is
`1258ec78e5f39330b72d6cae7ae441ac881bf34981c12431a07369cd1839474a`.
The capture shell failed after trainer success because it used a reserved zsh
variable; separate native verification and integrity checks both exited zero.
Training was not repeated.

The saved adapter passed actual Python CPU, Rust CPU, and Metal parity on seven
authored questions and 566 answer tokens, including the 77-label fixture. Cached
and separate Rust scores matched exactly; top labels and repeated requests matched.
Maximum probability, target-logit, and token-log-probability differences were
`0.000006676749002260118`, `0.0003718074951173378`, and
`0.0003575805757369821`. The fixed limits remained 0.0001 for probabilities and
0.001 for token scores. The completion record remained unchanged. This passes
runtime parity only; no 4B model, calibration fit, or final-test quality is accepted.

The next 4B adapter trial completed 1,608 steps on the same 804 caller training
questions: rank 8, alpha 16.0, candidate-distribution objective, learning rate
0.0001, seed 17, MPS f32, and gradient checkpointing. Its export is
`data/training/qwen3-4b-lora-caller-v1-two-epochs`. Worker elapsed time was
4,509.832 seconds; process maximum RSS was 24,512,479,232 bytes. All ten pinned
base files were unchanged and all 144 adapter tensors were finite F32 values.
Native verification passed. The completion-record SHA-256 is
`30e1cf86b2907ce10b8e5926a815f383e6c05ab18a7cae16fadfd4a242d0823d`;
the effective-weight identity is
`b145e18314ef3f3baca5c9b5b6dbe97c066fb2e3f3218d200e79c30ca9bf4bab`.

This trained export passed Python CPU, Rust CPU, and Metal parity on the same
seven questions and 566 answer tokens. Maximum probability, target-logit, and
token-log-probability differences were `0.0000037901018967723132`,
`0.0003586127929722238`, and `0.0002476769262553802`, within the unchanged limits.
The frozen authored caller gate passed all twelve answers, including changed
state and changed criteria. Choice option-order total variation was
`0.0000003887519177021533`, below 0.02.

The unchanged 96-case development sample then passed its minimum of 30 correct
unique top answers out of 32 in each mode: choice 32, score 32, and yes/no 31,
with no ties. Both members were correct in all sixteen changed-criteria pairs
for choice and score, and fifteen of sixteen for yes/no. The typed prediction
digest is `f45fa127b49f80cfcff71dc71d5ceb0b9b4c5ec34f26686bda838498ab08b6d2`;
raw prediction JSONL SHA-256 is
`70d0ce264a4f4a41b6ce3813ccc27256e5df9cb71bb540bb9a0bf7bce9d63a09`.
The sample data remains the frozen file identified below. These are small,
correlated diagnostics; they do not establish enterprise quality.

The full original 779-case development run and separate 804-case caller challenge
are now complete for this export. On the original set, all 168 synthetic answers
were correct, including all changed-criteria pairs and option-order top labels.
Public BANKING77 accuracy was 416/611 (68.09%), Brier score was
0.6021953574974672, and log loss was 4.997728148704401. Log loss failed to beat
uniform probabilities (4.343805421853642). Confidence support was infeasible at
the unchanged 95% selective accuracy and 80% coverage requirements. Those goals
would require at least 465 correct public answers; this model had 416.

On the separate caller challenge, choice accuracy was 260/260, score 223/224,
and yes/no 317/320. All choice and score changed-criteria pairs were correct;
yes/no pair accuracy was 157/160. All 107 option-order pairs kept the same top
label, with mean total variation 0.0000003239661363206367. This challenge passed
its existing quality and confidence-support gates. It remains a correlated
synthetic diagnostic, separate from the public intent measurement.

Joint validation passed on the unchanged source records. The combined 1,583
development requests exceed the runtime's 1,000-request per-call limit, so scoring
used two separate calls with 779 and 804 requests. Both calls returned the same
trained identity. Predictions were merged in the exact combined development-case
order, then evaluated again with Rust. Metrics matched the component reports.
The joint confidence search remained infeasible for choice across public and
synthetic sources. Score and yes/no supported full coverage at the fixed goals.
The merged typed data and prediction digests are
`8c302efb7c24ce4e3cb250320d28146cdd6ea10841c79dd17e374790a4744b3d` and
`a93ea9acdcadc4a2d48a0bf4270d5f117f75669fbfe82a27497bfcc918cd9713`.
Merged prediction JSONL SHA-256 is
`5c64a8f0f7fd6ff8135d398a561d00ff6b249600fd78798cc5ec143fb46e8f61`.
Independent Root re-evaluation reproduced the full report and verified all 1,583
source records and raw and typed digests. This candidate is rejected for overall
acceptance. No calibration fitting or final-test inference followed these results.
The next training experiment must include licensed public training data while
retaining the caller behavior. Development requirements remain unchanged.

Before the next trial, a smaller public preflight set was frozen at
`data/cases-development-public-preflight-v1.jsonl`. It keeps one public development
case per intent: choose the smallest SHA-256 of `tack-public-preflight-v1`, a NUL
separator, and the case ID within each intent. It also keeps all 168 original
synthetic development records. All training, calibration, and final-test lines
stay byte-identical. Native validation passed: 2,360 train, 245 development,
783 calibration, and 784 test records. The file SHA-256 is
`280101b7aa93be9ea4e4e4aa758bd26c51dfce488f72815d748ee041edb43ae2`.

This preflight uses the existing metric and confidence-support gates after the
frozen caller checks. It can reject a weak public candidate before the long
original benchmark. Full 779-case development, the separate 804-case caller
challenge, and joint source-separated confidence support remain required before
calibration. Preflight selection used no predictions from the next trial.

The mixed-source 4B trial completed 4,720 MPS steps on 2,360 training questions
(1,232 public and 1,128 synthetic), with two epochs, rank 8, alpha 16, learning
rate 0.0001, and seed 17. The worker took 22,498.24 seconds. Native export
verification passed: all 144 adapter tensors were finite and all ten base files
matched their pins. The export is
`data/training/qwen3-4b-public-caller-mixed-v1-two-epochs`. Its manifest SHA-256 is
`1d70c6a386bbf3fc6c5dcf4bf457ac186ced0b31c35ce5537007d1a41428b9c5`;
effective weights SHA-256 is
`b43022b6499281a86d2304e5fbeb07b557d78ce1821375dafa684893c19f502e`.
Python/Rust CPU/Metal parity passed on seven questions and 566 answer tokens,
including 77-label questions. Maximum probability difference was 5.31e-8 and
maximum token log-probability difference was 0.000132, within the existing gates.
Process maximum resident memory was 24,575,770,624 bytes; GPU allocation snapshots
are not peak GPU memory measurements.

This candidate passed all 12 authored caller answers and all 96 frozen sample
cases, with 32 correct unique top labels in each mode and no ties. Authored choice
option-order total variation was 0.0000360. On the frozen 245-case preflight,
public accuracy was 66/77 (85.71%), Brier score was 0.2457669174, and log loss was
0.9129099023. Both probability metrics beat uniform. All 168 synthetic cases
were correct, and all metric and paired diagnostic gates passed.

The preflight confidence gate failed. Public choice alone could not meet 95%
selective accuracy at 80% coverage. Exhaustive threshold enumeration over the
saved predictions confirmed the native result: the best accuracy at the required
coverage was 59/63 (93.65%); the greatest coverage at 95% accuracy was 60/77
(77.92%), with 57 correct. Wrong answers included high-confidence predictions.
The typed development data and prediction digests are
`4336efbcbb84afb7ae8b9d2d5cf51c7dd1e010a2c0a053a102c2abaeebfc441c` and
`dac23cffb9a9e90e63d194e104915b617a889ef4a34824a62484f78d2b12b998`.
Scoring exited 0; the development gate checker exited 2. This candidate is
rejected for overall acceptance. The larger development runs, calibration
fitting, and final-test inference did not follow this failed preflight. Acceptance
requirements remain unchanged.

The expanded-public trial used the validated 3,275-question dataset, with 2,147
public and 1,128 synthetic questions. Native/Python preparation agreed on every
training input. The longest actual forward sequences were 1,234 public tokens
and 244 synthetic tokens. A separate two-step MPS resource check passed before
the full run; all 2,346 held-out lines stayed byte-identical.

The full run completed 6,550 steps with the same mixed objective, rank 8, alpha
16, learning rate 0.0001, seed 17, MPS f32, and gradient checkpointing. Worker
elapsed time was 32,934.96 seconds; total parent elapsed time was 33,352.05 seconds.
Native verification passed with 144 finite F32 adapter tensors and all ten base
files unchanged. Process maximum resident memory was 24,635,179,008 bytes; MPS
current and driver allocation snapshots were 16,247,945,728 and 21,125,840,896
bytes, not peak GPU measurements. The export is
`data/training/qwen3-4b-public20-mixed-v1-two-epochs`. Its manifest SHA-256 is
`727f9332af2347506d9ed6c9b828426c2e2b8b6e3d67fc1b5f6cd37ab48a0270`;
effective weights SHA-256 is
`dd4bcdf94ccd788b84f2a27b14cc5ff0940d9cced5ed66c434de8ec9bde29736`.

Python/Rust CPU/Metal parity passed the unchanged seven-question, 566-answer-token
fixture, including 77 labels. Maximum probability difference was `8.180387e-9`;
maximum token log-probability difference was `0.0001049042`. Cached scores,
repeated requests, top labels, and the CPU baseline matched. All twelve authored
caller answers passed; option-order total variation was `0.0001418700`, below
0.02. The frozen sample passed 32/32 unique correct top answers per mode, with
no ties and all changed-criteria pairs correct. Its typed prediction digest is
`8c720c11b43efd087236663886cf0622ec41f15dac62434cafc82b66f6217413`.
The frozen 245-case public preflight also passed. Public top-label accuracy was
65/77 (84.42%); Brier score was 0.2520035091 and log loss was 1.1225400079, both
better than uniform. All 168 synthetic answers and all paired diagnostic gates
passed. Choice confidence support selected 63/77 public cases (81.82% coverage),
with 60/63 correct (95.24% selective accuracy), using minimum margin
`0.994399590962352` and minimum top probability zero. The same controls selected
all 72 synthetic choice answers correctly. Score and yes/no supported full
coverage. These are development feasibility results, not fitted calibration.

The typed preflight data and prediction digests are
`4336efbcbb84afb7ae8b9d2d5cf51c7dd1e010a2c0a053a102c2abaeebfc441c` and
`9e6f800da0165827349eca302d057f9123e0e0cb8112901233bee02f24a3313d`.
Scoring and the checker each exited zero. The temporary wrapper then failed on
a missing `sys` import after recording both results; inference was not repeated.
Root reran the checker on the saved predictions, exited zero, and reproduced the
complete report exactly.

The expanded-public model then passed the full original 779-case development
check. Public accuracy was 545/611 (89.20%), Brier score was 0.1916284585,
and log loss was 0.6746492767. Both probability metrics beat uniform. All 168
original synthetic answers and all paired diagnostic gates passed. On the
separate 804-case caller challenge, choice accuracy was 257/260, score 223/224,
and yes/no 320/320. All 23 choice and 160 yes/no changed-criteria pairs were
fully correct; score passed with 39/40 fully correct pairs. Choice option-order
top labels agreed in 105/107 pairs, with mean total variation
0.017986111117753164, below the fixed 0.02 limit.

The 804-case file contains only development cases. The general gate checker
rejected its missing train, calibration, and test splits after scoring succeeded.
The correction validated the full combined dataset and checked the saved
predictions with native evaluation and the unchanged development gates.
Independent review found no blocking issue. Inference was not repeated.

Joint validation and evaluation passed for all 1,583 development cases. The
merged predictions preserve the exact case order and match both component
reports. One shared control pair per mode meets 95% selective accuracy and
80% coverage in every source group. Choice minimum top probability is
`0.9860164769267589` and minimum margin is `0.9766334656622373`.
These controls select 515/611 public cases, with 490/515 correct, and 258/260
caller choice cases, with 257/258 correct. Original synthetic choice, score,
and yes/no retain full coverage. Caller score and yes/no also retain full
coverage. These are development feasibility results, not fitted calibration
or final-test acceptance.

The joint typed data and prediction digests are
`8c302efb7c24ce4e3cb250320d28146cdd6ea10841c79dd17e374790a4744b3d` and
`e0211b73a9a169fb1be5e5c1f7f7aba88dfb8f51ab9feca1e6ca829eef81890b`.
The frozen combined dataset is
`data/cases-public20-development-joint-v1.jsonl`, SHA-256
`39d4e45cf965c1061ab9c6468983a02dbc1dfc4a29a296f1ff3ff9ddfe1e6c00`.
Calibration fitting completed on its 783 calibration cases with the unchanged
95%/80% requirements. All three modes were feasible. The saved fit is
`data/fits/qwen3-4b-public20-mixed-v1-confidence.json`, raw file SHA-256
`a2e3a7868e3353a3b20071642d1fcf4d5a1274de13846bcdffdafe3e407fc954`.
Choice temperature is `1.9892790178916253`; score and yes/no temperatures are
both at the lower bound, `0.05`. Choice controls select 530/615 public
calibration cases with 504 correct. All 168 synthetic calibration cases are
selected and correct. Root verified the saved fit and frozen input hashes before
the final-test run.

The one reserved final-test run completed all 784 cases and exited 2: this
candidate failed acceptance. Public choice selected 545/616 cases (88.47%
coverage), with 513/545 correct (94.13% selective accuracy), below 95%.
Synthetic choice selected 57/72 cases, all correct, but its 79.17% coverage was
below 80%. Score and yes/no each selected all 48 cases correctly. Choice
option-order top labels agreed in 17/24 pairs, with mean total variation
0.21041942681185122. Both quality flags remain false. Family-level uncertainty
was evaluated; each synthetic group has only one family, so its bounds are
uninformative. These results do not support a reliability claim.

Root independently recounted all 784 ordered test predictions and their source
group counts. Model, binary, dataset, and fit-file hashes remained fixed. The
typed test data and prediction digests are
`10840f50197680987bc4f433e8e28136874d8bdda286f946328cff93fec19120` and
`51c51d4bd0430c67ccec75cc83ce816ea40f48b8d3ce6f3ca0b7d399a8b7a227`.
The old final test is now consumed and can serve only as disclosed regression
data for later candidates. No refitting, threshold change, or repeated inference
followed this result. Before another candidate, freeze a new evaluation protocol
and audit fresh held-out source rows and family ancestry against all historical
training, development, calibration, test, and probe data. Native validation alone
does not establish this historical independence.

The approved known-history inventory is saved at
`data/evaluation/fresh-v1/history-inventory.json`, SHA-256
`bfeba08fe66b0c7d26c81a026f5fb10392a8b6ee3ffd7224cf9c217104519e7a`.
It pins 121 local paths, including 34 case files, 22 physical training manifests
with 14 distinct byte contents, and 24 probe or evaluation programs. It records
all 784 consumed test IDs. Basic text normalization finds seven official
train/test overlap groups; stronger Unicode and punctuation normalization finds
25. Both counts are retained with their methods. All historical public states
map back to the pinned source files.

The fixed similarity screen leaves 2,232 clean public row representatives in
2,182 components. Strong-text deduplication leaves 2,231 rows for future sampling.
"Clean" means retained by these declared checks, not proven independent. Entire
similarity components must stay in one split. The rejected inventory attempts
are preserved and do not supply semantic eligibility results.

`tools/inventory_evaluation_history.py` rebuilds this specific local snapshot from
raw inputs, checks strict JSON and all file pins, and defaults to read-only.
Publication requires the digest from a prior complete read-only run and uses
exclusive atomic publication. Eleven focused tests and independent review cover
normalization, overlap flags, transitive exclusions, consumed IDs, and publication.

```sh
python3 tools/inventory_evaluation_history.py --expect-sha256 bfeba08fe66b0c7d26c81a026f5fb10392a8b6ee3ffd7224cf9c217104519e7a
```

The governing rules are saved at
`data/evaluation/fresh-v1/evaluation-rules.json`, SHA-256
`02cec2a1879709d668e04c00a39c8874deec30bf512d88ee812fe97f508375d8`.
They fix acceptance, exclusions, deterministic whole-component sampling, and
stopping rules. They do not admit a data pool or authorize training. Complete
public and synthetic pool hashes, generators, label oracles, seeds, runtime
identity, and family ancestry still need validation and independent review.
Known local history cannot rule out unsaved inputs or model pretraining exposure;
similarity checks do not prove semantic independence. All audit files remain
ignored by Git. Preserve their pinned input bytes before final worktree cleanup.

## Local Rust compatibility checks

The runtime pins tokenizers 0.23.2 and optional Candle 0.11.0. `prepare` validates
one draft request, then creates one prompt per question with the full state and
that question. It preserves caller label IDs, descriptions, option order, and score
values. Its fixed format is `tack-single-question-json-label-v1`. Literal angle
brackets in caller content use JSON Unicode escapes, so caller chat markers remain
data. This encoding does not guarantee that a model will follow its instructions.
Qwen3 thinking is disabled. Preparation checks all questions before it prints output.

The provisional answer format is a JSON string containing exactly one supplied
label ID, followed by the model end-of-turn token. Future probability scoring must
score the complete answer sequence, including multi-token IDs and the end marker.
First-token scores cannot distinguish all caller IDs. Diagnostic complete-sequence
scoring is now implemented; it has no fitted calibration.

```sh
cargo build -p tack --offline
# REQUEST is a JSON file with the draft Request contract.
target/debug/tack prepare data/models qwen3-0.6b REQUEST

# Install reference dependencies once, then run with local assets only.
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements-tokenizer.txt
.venv/bin/python tools/check_tokenizer_parity.py target/debug/tack data/models

# Optional CPU checkpoint constructor check. No forward pass or generation.
cargo build -p tack --features checkpoint --offline
target/debug/tack check-checkpoint data/models qwen3-0.6b
target/debug/tack check-checkpoint data/models smollm2-360m-instruct
```

For each candidate, 12 question fixtures have identical rendered prompt bytes and
token IDs against Python tokenizers and the pinned upstream Jinja chat template.
Fixtures cover Unicode, JSON escapes, caller IDs, score values, option order, and
literal chat markers. Real 2,048-token inputs pass; 2,049-token inputs fail. Rust
and Python use the same Hugging Face tokenizer core, so this checks integration
parity, rather than an independent tokenization algorithm.

`prepare` limits request files to 128 KiB and rejects duplicate decoded JSON keys.
It verifies all pinned metadata before use. Its output binds token IDs to the
model revision, tokenizer hash, tokenizer-config hash, and prompt hash. The
`template_sha256` field hashes the whole pinned tokenizer configuration file.

The optional checkpoint check verifies weight bytes, then constructs all expected
model parameter tensors on CPU in f32 with Candle. Both candidates pass on the
local Apple Silicon machine. This command checks tensor loading only. The separate forward check below tests
raw scoring parity. Neither command measures decision quality or product speed. The default build does
not include Candle. No runtime command downloads assets or executes upstream code.

## Diagnostic forward and probability parity

`check-forward` accepts a JSON array of draft requests and scores every supplied
label. It is a diagnostic command, enabled by `--features checkpoint`. The whole
fixture file is limited to 128 KiB, with 1..16 requests and at most 64 answer
sequences across the batch. All requests and answer encodings pass admission before
weights are loaded. Failed checks print no partial result.

Each answer is a compact JSON string containing the label ID, with literal angle
brackets escaped as in the prompt, followed by exactly one pinned end-turn token.
Prompt and answer text are tokenized separately, without added BOS/EOS or truncation,
then their IDs are concatenated. This is an explicit token-sequence contract; it
need not equal tokenization of the combined text. Empty encodings, special tokens
inside an encoded label, and distinct labels with identical answer IDs are rejected.
The answer limit is 256 tokens including the end marker. Prompt plus answer must
fit the pinned model context: 40,960 for Qwen3 and 8,192 for SmolLM2.

For prompt length P and zero-based answer index i, use logit row P+i-1, which
follows P+i input tokens. Rust prefills the prompt and feeds answer tokens with an incremental
cache. Each label starts with an empty cache. Log-softmax uses the full vocabulary;
token log probabilities are summed in f64, with no length normalization. Stable
normalization over these complete-answer sums gives a distribution over the supplied
answer token sequences. It is not calibrated correctness confidence or the total
probability of all possible textual forms of a label. Longer IDs can have a scoring
bias; development checks must measure that effect before model selection.

```sh
# One explicit package-install step; subsequent checks use local assets only.
.venv/bin/pip install -r tools/requirements-forward.txt
cargo build -p tack --features checkpoint --release --offline
.venv/bin/python -O tools/check_forward_parity.py target/release/tack data/models
# To inspect diagnostic output for a JSON array of requests:
RAYON_NUM_THREADS=4 target/release/tack check-forward data/models qwen3-0.6b REQUESTS
```

The reference pins PyTorch 2.14.1, Transformers 5.19.0, tokenizers 0.23.2,
Jinja2 3.1.6, safetensors 0.8.0, and NumPy 2.5.4. It loads local safetensors only,
disables remote model code, uses CPU f32 with eager attention, evaluation mode,
and no gradient computation. Socket connections are blocked during reference model
loading and forward calls. Transitive package versions are not fully locked yet.

The reference uses a full teacher-forced forward pass and checks prompt and answer
IDs, selected logits, each target-token log probability, complete-answer sums,
normalized probabilities, and top labels. A multi-token answer also passes a slow
fresh-prefix check at each target. Checks remain active under Python optimization.
The fixed gates are a maximum probability difference of 0.0001 and selected-logit
and token-log-probability differences of 0.001, with matching top labels.

Both candidates pass six authored question fixtures on the local Apple Silicon
machine, across choice, ordered score, and yes/no modes. Fixtures cover shared-prefix
IDs, Unicode, quotes, backslashes, literal chat markers, repeated requests,
reordered options, and changed criteria. Repeated requests produce identical Rust
scores. Changed prompts are checked for parity, without a quality claim.

| Candidate | Scored answer tokens | Max probability difference | Max selected-logit difference | Max token-log-probability difference |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 114 | 0.00001062 | 0.00016611 | 0.00015054 |
| SmolLM2-360M-Instruct | 126 | 0.00000523 | 0.00004066 | 0.00002816 |

Outputs include model revision, weight hash, tokenizer and template hashes, prompt
hash and IDs, answer IDs, scores, and `calibrated: false`. Forward parity on this
small fixture set does not establish accuracy, robustness, option-order invariance,
confidence quality, speed, or parity across all possible input lengths.

The four-split dataset is now available at the ignored path
`data/cases-development.jsonl`: 784 training, 779 development, 783 calibration, and
784 test cases. Its SHA-256 is
`dbac4acb34d4453d49aaef571c272fe07fd1056fb5dc484c57817ba134fb3ed7`.
A second build is byte-identical. The original data file is unchanged, and the
calibration and test case IDs, requests, and targets match the original dataset.

Check all development inputs without inference:

```sh
.venv/bin/python -O tools/check_development_admission.py \
  target/release/tack data/models data/cases-development.jsonl
```

This check validates and hashes the same dataset bytes, then sends only development
requests to Rust preparation. It checks exact Python/Rust prompt token IDs, answer
token limits, and model context limits. It keeps every caller-defined label. Output
includes the data digest, development-record digest, model pins, counts, and failures.
A prompt-limit failure rejects the whole request. Answer-limit failures identify
the affected question. The command writes its result to stdout.

Both candidates admit all 779 development cases: 611 public and 168 synthetic.
The longest public prompt has 1,221 tokens for Qwen3 and 1,482 for SmolLM2, below
the 2,048-token input limit. The longest public answer, including its end token,
has 12 and 20 tokens respectively, below the 256-token answer limit.
These are input checks, not quality or confidence results.
Authored boundary requests also pass at exactly 2,048 tokens and fail at 2,049
for both pinned tokenizers. Rejected requests produce no partial stdout.

The current `check-forward` diagnostic accepts at most 64 answer sequences per
batch. All 611 BANKING77 development requests contain 77 labels, so they cannot
use that command. The report's `ready_for_check_forward` field describes each
request's input shape; it does not check weight availability or admit the entire
dataset as one batch.

The development scoring runner supports all 77 labels and loads weights once:

```sh
target/release/tack score-development data/models MODEL data/cases-development.jsonl
```

Build with `--features checkpoint`. The command validates the full dataset, selects
only development cases, and admits all selected inputs before loading weights.
Limits are 1,000 selected cases, 50,000 answer sequences, and 100 million estimated
tokens of work (each label's prompt plus complete answer). Existing per-request,
input, answer, and model context limits also apply. Any failure rejects the run;
no case or label is dropped. The f32 path uses one prompt prefill per question
and restores a separate cache branch for each label.

The default checkpoint build uses Candle's GEMM backend. On macOS, the optional
`accelerate` feature uses Apple's local Accelerate framework. The build dependency
`accelerate-src` is pinned to 0.3.2. After downloading that dependency once, builds
and inference can run offline. The feature requires an Apple target; portable CPU
builds use `checkpoint`. Outputs identify the chosen `cpu_backend`.

```sh
cargo build -p tack --release --features checkpoint --offline
cp target/release/tack target/release/tack-baseline
cargo build -p tack --release --features accelerate --offline
.venv/bin/python -O tools/check_forward_parity.py target/release/tack data/models \
  --cached --wide-labels --cpu-backend apple-accelerate \
  --baseline-binary target/release/tack-baseline
```

Both Accelerate candidates pass the same numerical gates against the unchanged
Rust build and Python reference, with matching tokens and top labels. The cached
path also exactly matches per-label prefill on the original fixtures. On the local
Apple M5 Pro (18 CPU cores, 48 GiB memory), one public development case with all
77 labels takes 17.68 seconds for SmolLM2 and 19.41 seconds for Qwen3 using
Accelerate, including loading. The matching GEMM runs take 34.65 and 36.01 seconds.
These single-case timings support run planning; they do not establish median or
p95 product latency. The runs set `RAYON_NUM_THREADS=4` and leave Accelerate's thread
limit at its default. A limit of one did not improve this sample's run time.

### Optional Metal inference

The optional `metal` feature adds Apple Metal inference to the Candle runtime. CPU
remains the default. Set `TACK_DEVICE=cpu` to select CPU or `TACK_DEVICE=metal` to
select Metal. The runtime reads this setting when it loads the tokenizer and keeps
that selection for the loaded instance. An invalid setting is rejected. Selecting
Metal requires a build with Metal support and an available Metal device. Otherwise,
it returns an error without switching to CPU. Model weights and cache use f32 on the
selected device; probability calculations remain on the CPU. Calibration and
confidence-fit identity includes the device and backend, so CPU fits do not match
Metal inference. The legacy
`cpu_backend` output field contains `metal` for Metal runs.

Build a CPU baseline if `target/release/tack` is not already the intended CPU
checkpoint binary, then build Metal into its own target directory and compare it
with both that CPU binary and the Python CPU f32 reference:

```sh
# Optional, when a CPU baseline is not already available at target/release/tack.
cargo build -p tack --release --features checkpoint --locked --offline
cargo build -p tack --release --features metal --locked --offline --target-dir target/metal
.venv/bin/python -O tools/check_forward_parity.py target/metal/release/tack data/models \
  --device metal --cpu-backend metal --cached --wide-labels \
  --baseline-binary target/release/tack
```

Both pinned model families passed the seven authored questions across all three
modes against the Python CPU f32 reference, including the 77-label fixture. For the
six questions in the original four-request fixture, Metal also matched the CPU
binary and its separate Rust prefix-scoring path against cached scores. Repeated
Metal requests returned identical scores. Top labels matched each applicable
comparison. The fixed maximum probability limit remains `0.0001`; the
selected-logit and token-log-probability limits remain `0.001`.

| Model | Maximum probability difference | Maximum selected-logit difference | Maximum token-log-probability difference |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | 0.0000038765 | 0.0002347357 | 0.0002117158 |
| SmolLM2-360M-Instruct | 0.0000060851 | 0.0000434420 | 0.0000260809 |

This verifies only the tested Metal operations and fixtures. It does not establish
full trained-model parity, decision quality, broad operation coverage, or a speed
gain. Load time, decision latency, and peak memory still need measurement.

Output goes to stdout after the entire run succeeds. It contains model, tokenizer,
template, runtime, precision, and scoring identities; development predictions;
metrics and paired diagnostics; a uniform comparison; and digests of the full
dataset bytes, selected development records, and generated predictions.
Outputs use `calibrated: false` and `abstained: false`. Confidence thresholds have
not been fitted. Public and synthetic metrics remain separate.
Progress counts go to stderr after each ten cases and at completion. They do not
include request content or partial predictions.

Check a complete scoring result against the fixed pilot gates without running
inference again. The checker reads scoring JSON from stdin. For a new run:

```sh
cargo build -p tack --offline
RAYON_NUM_THREADS=4 target/release/tack score-development data/models MODEL data/cases-development.jsonl | \
  python3 tools/check_development_gates.py target/debug/tack data/cases-development.jsonl
```

Use the current evaluator build with exact JSON float round trips. The checker
validates an immutable copy of the full dataset, then evaluates only development
predictions. It verifies case IDs and order, reported model identities against
the pins, dataset bytes, record digests, metrics, and the uniform baseline. It
requires diagnostics for each synthetic mode and applies the existing quality
limits without rounding or changing them. Identity fields do not attest that an
external caller ran a particular model. Temporary input files are removed; no
report file is created. Results go to stdout. Exit 0 means all pilot gates pass;
exit 2 means valid evidence fails a quality gate; exit 1 means invalid evidence
or a failed check. Neither a passing checker fixture nor parity selects a model.

Run the checker integration tests with an explicitly built evaluator:

```sh
TACK_TEST_BINARY=target/debug/tack python3 -m unittest discover -s tools/tests -v
```

Check prefix-cache isolation for the default GEMM build against the original
per-label prefill path and Python reference, including a 77-label authored fixture:

```sh
cargo build -p tack --release --features checkpoint --offline
.venv/bin/python -O tools/check_forward_parity.py target/release/tack data/models \
  --cached --wide-labels
```

The original `check-forward` limits remain in place. The separate
`check-forward-cached` diagnostic allows 16 requests and 128 answer sequences.
Both GEMM models pass the seven-question cached fixture set, including all 77 labels.
Cached scores exactly match the original Rust scores on the six original questions.
Against Python, maximum probability differences are 0.00001062 for Qwen3 and
0.00000523 for SmolLM2; selected-logit and token-log-probability differences remain
below the fixed 0.001 gates. Top labels match and repeated requests have equal scores.
Neither parity diagnostic selects a model. The complete base comparison above
selects Qwen only for training trials. Trained export verification and actual
trained parity passed. The first full trained-development run completed and failed
quality gates. The second three-epoch trial completed 2,820 steps on 940 training
questions and passed trained Python/Rust/Metal parity. On all 48 development yes/no
questions, accuracy was 0.9375, Brier score was 0.12911195982781493, log loss was
1.368811546903876, and changed-criteria pair accuracy was 0.875. Only Brier score
passed its gate. The model remains unaccepted; the full development evaluation was
not run for this trial. Final test cases remain reserved.
The trained Qwen v1 export passed this Metal parity command:

```sh
.venv/bin/python -O tools/check_forward_parity.py target/metal/release/tack data/training/qwen3-pilot-v1 \
  --model qwen3-0.6b --trained --cached --wide-labels --device metal --cpu-backend metal \
  --baseline-binary target/release/tack
```

It checked seven authored questions against Python CPU f32, including all 77 labels
and 566 answer tokens. Scores for the six original questions also matched the CPU
binary within the fixed limits; cached and separate Rust scores matched exactly.
Against Python, maximum absolute probability,
logit, and token log-probability differences were 6.067131330788483e-7,
6.66528320323323e-5, and 6.675692883106876e-5. Top labels and repeated requests
matched. The fixed parity gates did not change. This is a parity check, not a speed
or quality claim.

A separate one-step probe used the full pinned Qwen model on a MacBook Pro M5 Pro
with 48 GB memory. It placed all parameters on MPS in f32 and trained on one already
prepared training question with a 149-token prompt and six answer tokens. With
deterministic algorithms enabled, loss, gradients, and weights remained finite after
an AdamW step. It did not export a checkpoint or prove determinism across full runs.
The training runner now has the explicit MPS path described above; its full-model
export and parity checks pass. Real calibration and confidence fitting,
product-performance measurements,
Linux CPU and NVIDIA checks, runtime packaging, and final worktree and local-branch
cleanup remain.

### Four-epoch GPU development result

The third trial completed 3,760 steps on the same 940 training questions with MPS
in f32, seed 17, and learning rate 0.00001. Its ignored export path is
`data/training/qwen3-pilot-v3-mps-four-epochs`. The export passed native verification,
CPU tensor reload, and Python/Rust CPU/Metal parity. The trained weight SHA-256 is
`f4da1419fe1b6e49c71c138a8efb096cb88359eb8ad432810bff79fd6518cb00`.

The full 779-case development run on Metal passed the existing gates. All synthetic
choices, scores, and yes/no answers were correct. All changed-criteria pairs were
correct, and option-order top labels agreed in every pair. Public accuracy was
451/611 (73.8%), Brier score was 0.47435241404289213, and log loss was
2.9636782610656063. Public Brier score and log loss beat uniform probabilities.
The result binds the unchanged development dataset and verified export. The raw
scoring-output SHA-256 is
`c4953247c3e2d6200480f9161ea344daef784bc1aa48d8be93b56800e85d0ab4`.

Passing these gates does not establish confidence quality. On 611 hard targets,
80% coverage requires at least 489 selected cases. At 95% selective accuracy, at
least 465 of those must be correct. Only 451 development answers were correct, so
even ideal error rejection cannot meet both goals. This candidate remains
unselected. The next trial will use the bounded public training extension before
calibration or final-test scoring. No model-quality or product-speed claim is made.

### Development confidence support

New candidate selection must also pass the development confidence-support check:

```sh
python3 tools/check_development_gates.py target/debug/tack DATASET \
  --trained-export EXPORT --require-confidence-support < SCORING_JSON
```

The checker recomputes supplied development predictions with Rust. The additional
check searches observed probability and margin thresholds at fixed requirements:
95% selective accuracy and 80% coverage. One threshold pair per mode must satisfy
each public or synthetic source dataset separately. Hard-target ties and caller
abstentions stay uncertain; soft targets do not count toward these goals. The
existing four-million source/grid-cell work limit applies. Source counts and
exact data and prediction digests are included. The old gates remain available
without the flag for historical comparisons.

The core diagnostic and `tack confidence-support-development DATASET PREDICTIONS`
accept development records only. Valid feasible evidence returns exit 0; valid
infeasible evidence returns exit 2; invalid input returns exit 1 with no result.
The diagnostic fits no temperature and saves no calibration artifact. A pass
supports candidate selection only. It cannot establish calibration or final-test
quality, and raw-probability feasibility does not guarantee a feasible later fit.

### Fourth and fifth GPU trials

The fourth trial completed 6,224 MPS steps on 1,556 training questions, with the
same four-epoch schedule, seed 17, and learning rate 0.00001. Its export is
`data/training/qwen3-pilot-v4-public-mps-four-epochs`; trained weight SHA-256 is
`9281d76b6952891a59d8f8fa2902792bd42305c08f3335bab019bb1b96733619`.
Native verification and Python/Rust CPU/Metal parity passed. The 779-case
development run passed the previous gates: 494/611 public answers and all 168
synthetic answers were correct. All changed-criteria pairs were correct, and
option-order top labels agreed in every pair. Public Brier score was
0.33979328619114446 and log loss was 1.7585525995149311.

The fixed calibration run used 783 cases. Choice threshold selection was
infeasible at the unchanged 95% accuracy and 80% coverage requirements. Score
and yes/no selections each covered and correctly answered all 48 calibration
questions. The failed fit is retained at
`data/fits/qwen3-pilot-v4-public-metal-confidence.json`, with SHA-256
`7a727bf610ff221912e9aa3172caea747bcf0dc92915cb11c18697401d20e6e1`.
No final test cases were scored. Individual calibration errors are not used to
choose new training examples or settings.

The rebuilt dataset at `data/cases-training-public-extension-v5.jsonl` contains
1,531 added public records and 2,471 training questions. Two categories have fewer
than twenty eligible new records. The rebuild is byte-identical and all held-out
records are unchanged. Its SHA-256 is
`94b46bf85d143da62e10a085894d689432823fd4672cbcf3d7238118743755ff`.

The fifth trial completed all 9,884 MPS steps on those 2,471 training questions.
Its export is `data/training/qwen3-pilot-v5-public-expanded-mps-four-epochs`;
trained weight SHA-256 is
`8a4fc6ea132846eddf9fc4a59ff6df264853bd02bc8fcbcfe98e8b2d0925d29b`
and training-manifest SHA-256 is
`751f070feddc13f49d247f858766a3a7df7afcc030075bc085c1cee95b3aa949`.
All 310 exported tensors were finite f32 values. Their shapes matched the pinned
base; the only omitted tensor was its verified duplicate tied output embedding.
Native CPU loading, the three MPS training tests, and Python/Rust CPU/Metal parity
passed. All eight export files are also preserved in the primary checkout's data
directory.

Four caller requests were fixed before inspecting this model's answers. They
checked structured state, changed state, changed criteria, and option order across
all three question modes. Acceptance required all twelve expected labels and
choice order total variation at most 0.02. Only seven labels were correct. Choice
order total variation was `1.497314171901488e-7`, but the stable choice was wrong
in three requests. Score answers did not follow changed state or criteria. This
candidate is rejected before full development scoring, calibration, or final-test
inference. Runtime parity and a completed training run do not establish question
following.

### Caller-state training coverage

The fifth trial's training data contained 204 object-state cases. Numeric object
fields used only three fixed names. This is a coverage limitation; it does not
establish the cause of the observed model errors.

`tools/build_caller_training_extension.py` adds 804 training-only cases: 260
choice, 320 yes/no, and 224 score. Choice cases use two, three, or four options,
literal or unrelated label IDs, two state fields with different values, and
rotations and reversals of the option order. Numeric cases cover four comparison
relations, negative values, equality, distracting fields, and two- or three-level
scales with negative and uneven values. Targets are checked from request content.
Order diagnostics keep the criterion fixed; changed-criteria diagnostics keep the
state fixed and change the correct answer. Diagnostic bases have no diagnostic
of their own, as required by native validation.

This recipe uses the retained 1,556-question fourth-trial input, whose SHA-256 is
`ff86ddc87c6c41a0b6740531b48b9732eb322abe7d506139afbecec8466701cf`.
The resulting training split has 2,360 questions, within the existing 2,500 limit.
The builder validates the input and combined data with Rust, preserves the exact
input byte prefix and existing records, and refuses an existing output path.
Existing development, calibration, and final-test records remain unchanged.

```sh
python3 tools/build_caller_training_extension.py extend target/debug/tack \
  data/cases-training-public-extension.jsonl --output data/cases-caller-training-v6.jsonl
python3 tools/build_caller_training_extension.py development target/debug/tack \
  --output data/caller-development-v1.jsonl
```

Both files were rebuilt byte-identically. The 4,706-case combined dataset has
SHA-256 `e337b57876ac1e1d4810f1ba2618a7e7c336cc4a1cb940fa49cf7f5e05d7ca41`;
the caller development file has SHA-256
`ba7b165b096f8126b1375807fc8637e5338c5339d491e835542750066e31b680`.
All original held-out records and the exact input byte prefix are unchanged.
Joint native validation also passed with the new development cases included,
checking family and normalized-state separation across splits. Both files are
preserved in the primary checkout's ignored data directory.

The second command writes a separate 804-case development challenge with fields,
category values, and numeric thresholds that differ from the new training cases.
Wording templates remain shared. Related cases are correlated, and these simple
rules do not establish general question understanding or enterprise quality.
The challenge does not replace the existing 779-case development benchmark.

The first caller-only pilot reached its 1,200-second limit without saving a model.
The runner now reports completed steps and elapsed time on stderr. A fresh run
used the same 804 caller training questions, two epochs (1,608 steps), MPS f32,
learning rate `0.00001`, seed 17, and a 7,200-second worker limit. It completed
in 1,606 training-loop seconds. This timing excludes model loading and export.
Its input is `data/cases-caller-pilot-v6.jsonl`, with SHA-256
`8007959523f10e02f02c097eea4bc45fb5b1be0198ff7ef221e3c871fce7c7f5`.
It retains all original non-training records but trains only on the new caller
cases. The full 2,360-question training dataset remains unchanged.

The export is `data/training/qwen3-caller-pilot-v6-two-epochs-mps-progress`.
Its weights have SHA-256
`9bb2cd7d3d0b3e385467694efb6929425fcc8c2f8b9de9cb44924750736fb556`;
its training manifest has SHA-256
`14ce735cefccdb03bb705c1da2ea27514d554284bc852b78d002b7adefaf6abb`.
All 310 tensors were finite f32 values with the pinned base shapes. Native CPU
loading and Python/Rust CPU/Metal parity passed. All eight export files are
preserved in the primary checkout.

The unchanged four authored caller probes required all twelve expected answers.
Only seven were correct. The separately frozen 96-case development sample,
`data/caller-development-pilot-v2.jsonl`, has SHA-256
`3e4b4255e0c94d75b7a935029bda63c4b8110ad4c42621fa01a357bcc46171dd`.
It required at least 30 correct unique top answers per mode. The pinned base
answered 17/32 choice, 13/32 score, and 16/32 yes/no questions correctly; the
trained pilot answered 32/32, 12/32, and 16/32. Choice answered both members of
all sixteen changed-criteria pairs correctly. Score and yes/no each kept the
same top label across all sixteen pairs and answered no pair fully correctly.
Native re-evaluation reproduced the metrics and bound data/prediction digests.
This is a small, correlated diagnostic sample, not a broad quality estimate.
The pilot is rejected. No full training schedule, calibration fit, or final-test
inference follows from this result.

Isolating nine authored questions and renaming their IDs to the training key
`decision` did not change any selected label. A separate check froze six training
examples before scoring: two yes, two no, and two different score-level targets.
Only three were correct; both no cases were answered yes. This checks selected
seen examples, not held-out quality, and does not establish the cause of the
numeric failure. Review training preparation, loss, and runtime scoring before
choosing another training schedule.

Independent review found no blocking defect in training preparation, loss,
updates, or runtime scoring. On sixteen fixed training questions, token loss
fell without improving top-label accuracy. A separate candidate-distribution
objective was then checked against full-graph loss and every parameter gradient
on CPU and MPS, both before and after clipping. All 121 Python tests, including
four MPS tests, and all 107 Rust tests passed. Independent review also checked
the new objective's derivatives and provenance.

The seventh pilot used this objective with the same 804 training questions,
1,608 steps, learning rate, and seed. It completed in 2,428.8 training-loop
seconds with a 10,800-second worker limit. Its export is
`data/training/qwen3-caller-pilot-v7-candidate-mps-two-epochs`.
Weights SHA-256 is
`1526f28ebc1179278446258a5e7fe02d20c33ec0e2180e2bd69664e7f3e30068`;
training-manifest SHA-256 is
`c584e136ff43d838e7eaf3362afcfc18bbcc8a2f06355100c9030fb1612f1974`.
Finite-tensor checks, CPU loading, and Python/Rust CPU/Metal parity passed.
All eight export files are preserved in the primary checkout. The unchanged
authored probes produced six correct answers out of twelve. The model kept
nearly the same answer distributions when state or criteria changed. This
pilot is also rejected; no calibration or final-test inference was run.
On the same frozen 96-case development sample it answered 14/32 choice,
14/32 score, and 16/32 yes/no questions correctly, below every mode's gate.
None of the sixteen changed-criteria pairs in any mode had both answers correct.
The native scoring and re-evaluation commands completed successfully. Evaluation
bound the raw data bytes to SHA-256
`3e4b4255e0c94d75b7a935029bda63c4b8110ad4c42621fa01a357bcc46171dd`
and prediction bytes to SHA-256
`8b4002f4722129a44a996164f5166d393685784e41cdba81930714f781cbb9bd`.
The separate typed report digests were not retained for this diagnostic run.

The expanded-public 4B candidate described above passed development and calibration
but failed its reserved final test. Fresh evaluation pools have since passed
admission review. Their calibration and final-test records remain reserved.

A separate public development check selects one existing question per BANKING77
category by a fixed hash rank, then adds reversed and rotated option lists. The
231 records represent 77 correlated families and 154 option-order pairs. The
existing 4B candidate answered 67/77 base questions, 60/77 reversed questions,
and 62/77 rotated questions correctly. Top-label agreement was 83.12%, below 95%;
mean total variation was 0.1577, above 0.02. These are development measurements,
not acceptance evidence. A second 4B trial used one fixed case-specific public
option order for both epochs. It completed 6,550 updates and passed export integrity,
CPU/Metal parity, the 12 authored answers, and the 96-case caller screen (32 choice,
32 score, and 31 yes/no answers correct). On the same public cohort it answered
66/77 base, 64/77 reversed, and 63/77 rotated questions correctly. Agreement improved
to 89.61% and mean total variation to 0.1086; both order gates still fail.
Calibration and final test remain reserved. No model is accepted.

The adapter trainer now has an explicit `--public-order-epochs` option for the
`public-answer-synthetic-candidate` objective. It preserves the input option order
in epoch one and prepares a second deterministic public choice order for epoch two.
It requires exactly two epochs and retains the original shuffled question visits,
synthetic inputs, and update count. For 3,275 questions (2,147 public), this means
5,422 prepared views and 6,550 updates. Each view receives the same token-budget
and context checks. The worker and export metadata bind the prepared token content,
view mapping, and ordered schedule with digests; the Rust verifier validates the
schedule counts and helper-code pins. Existing exports remain supported. This
option has fixture checks only; no new long training trial has run.

Model acceptance, accepted-model offline CLI/server packaging and measurements,
and asset-preserving Git cleanup remain. Linux CPU and NVIDIA verification follow
later. The cloud spending cap remains USD 0. No quality or speed claim is made.

## Release boundary

Development remains private until GA. Public release history must exclude internal
commits, following the user-approved Bowline release approach. No history rewrite,
publication, or release action is part of this iteration.

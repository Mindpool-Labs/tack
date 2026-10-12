# Tack

Tack is being built as a standalone typed decision model for enterprise applications.
It will accept state, caller-defined questions, and criteria, then return choices,
ordered scores, and yes/no probabilities. Bowline will be an optional integration
and will retain its policy, placement, and execution authority checks.

**Current status: evaluation foundation. There is no model inference, trained Tack
checkpoint, HTTP server, calibration fit, or Bowline adapter yet.** The request and
prediction formats are draft internal contracts. Packages are not published.

## Development direction

1. Validate public and synthetic data, split isolation, and evaluation metrics.
2. Compare model candidates on unseen questions, changed criteria, and options.
3. Train in Python; check prediction parity with the Rust runtime.
4. Measure Apple Silicon, Linux CPU, and NVIDIA performance and offline operation.
5. Integrate with Bowline in observation mode before considering placement effects.

The current scope is English text and JSON state. The proposed initial model-input
budget is 2,048 tokens including questions and options; it is not implemented or
validated yet. No GA accuracy, latency, language, or hardware claim is made.

## Build and check

Rust 1.95 or later; Python 3.10 or later for the data tools. The Python tools use
only the standard library. Rust dependencies must be available before an offline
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
quality benchmark. Gold labels follow the rules in the generator. They still need
independent content assessment before being used as training-quality evidence.
The validator detects shared family keys and normalized exact states across splits;
it does not prove the absence of semantic similarity or pretrained-model exposure.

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

## Split roles and diagnostic pairs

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
for both files. Direct `serde_json` deserialization of draft types does not provide
this guarantee. CLI limits remain 1 MiB per line, 128 MiB per file, and 50,000 records.
There is no public API server in this iteration.

## Model candidates and pilot acceptance

This is a source review, not a measured ranking. No candidate is selected and no
weights are downloaded. Model metadata is now pinned for the first compatibility
step. The shortlist was checked on 2026-10-12:

| Candidate | Licence and size | Rust path | Main check still needed |
| --- | --- | --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | [Apache-2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE); 0.6B class | Candle has a [Qwen3 implementation](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/qwen3.rs) | Pin weights and tokenizer; disable thinking; check probability and tokenizer parity |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Apache-2.0; 360M class | Its [config uses Llama](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/main/config.json); Candle has a [Llama implementation](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/llama.rs) | Exact checkpoint compatibility is inferred, not tested; check config and tokenizer parity |

SmolLM2 is the smaller memory candidate; Qwen3 is the larger comparison candidate.
Parameter count alone does not show speed or decision quality.
[Candle](https://github.com/huggingface/candle) is a possible Rust runtime with CPU
and CUDA support. Apple Silicon support and exact model loading must pass local
checks before runtime selection. Linux CPU and NVIDIA checks will follow later.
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
- Before using Rust model outputs, compare them with Python on identical local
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

`tools/models.json` pins full upstream commit hashes, file sizes, and SHA-256
hashes for both candidates. The model cards record the declared Apache-2.0 licence.
Qwen also supplies a separate licence file. SmolLM2's pinned repository has no
separate licence file; its model card is the licence evidence. The weight hashes
come from upstream file metadata; no weights have been downloaded or checked yet.

The current step fetches only model cards, configuration, and tokenizer files.
It does not execute model code, load weights, compare token IDs, or run inference.
The Rust runtime is still a candidate and has not been pinned or built yet.

```sh
# Explicit network step. Existing files are checked and never overwritten.
python3 tools/model_assets.py fetch-metadata qwen3-0.6b data/models
python3 tools/model_assets.py fetch-metadata smollm2-360m-instruct data/models

# Offline check. No download or network fallback.
python3 tools/model_assets.py verify qwen3-0.6b data/models
python3 tools/model_assets.py verify smollm2-360m-instruct data/models
```

Files live under `DIRECTORY/MODEL_KEY/COMMIT_HASH/`. The tool rejects mutable
revisions, unsupported paths, duplicate manifest keys, symlink files or model
directories, missing metadata, and size or checksum mismatches. It checks
`model_type`, vocabulary size, and layer count in the pinned configuration.
Verified hashes identify the files; they do not prove compatibility or quality.
`verify --require-weights` also requires the pinned weight file, but cannot fetch it.
A failed download is not published as a model file. Local metadata stays in
ignored `data/`; only the manifest, tool, and tests belong in Git.

The next gate is to pin a Rust runtime, load both tokenizers, compare token IDs
with Python, and check local weight loading. Model selection must then use only
development cases. The final test data remains reserved.

## Release boundary

Development remains private until GA. Public release history must exclude internal
commits, following the user-approved Bowline release approach. No history rewrite,
publication, or release action is part of this iteration.

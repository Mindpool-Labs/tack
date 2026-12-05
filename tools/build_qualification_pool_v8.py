#!/usr/bin/env python3
"""Build the Track A qualification pool v8 and emit a release acceptance record.

Pool v8 qualifies the Tack `v1.2` release, candidate v2, on the US-origin, Apache-2.0 Gemma 4 E4B
base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its file handling, and its
command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v8.py --output DIR [--seed 20261210]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v8.py --emit-acceptance \
        --release-manifest release.json --fit fit.json --test-dataset test.jsonl \
        --heldout heldout.json --output acceptance.json

Every scenario in this file is new for this pool. The `calibration` and `test` splits use
separate ecosystems, separate component names, separate scenario texts, and separate synthetic
credential shapes. No ecosystem, component name, credential marker, or scenario line comes from
the training data, the developer suite, or an earlier qualification pool.
Exit codes: 0 success, 1 invalid or inconsistent input, 2 a gate failed.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys

ROOT = Path(__file__).resolve().parent.parent
TOOL = 'build_qualification_pool_v8'
DEFAULT_SEED = 20261210
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v8', 'revision': '2026-12-10',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v8.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v8'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv8'
# Read limits. The release manifest, the fit, and a pack are small; the dataset and the report are larger.
MAX_SMALL_INPUT_BYTES = 1 * 1024 * 1024
MAX_LARGE_INPUT_BYTES = 32 * 1024 * 1024
PROBABILITY_TOLERANCE = 1e-6
# Release identity constants. They mirror crates/tack-runtime/src/quantized.rs and adapter.rs.
RELEASE_FORMAT = 'tack-release-v1'
RELEASE_WEIGHTS_FILE = 'model.gguf'
QUANTIZATION_FORMATS = ('gguf-q8_0-v1', 'gguf-q4_k_m-v1')
ADAPTER_FORMAT = 'tack-qwen3-lora-v1'
MAX_RELEASE_WEIGHTS_BYTES = 10_000_000_000
MAX_ADAPTER_BYTES = 128_000_000
REQUIREMENTS = {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8}
MIN_ORDER_AGREEMENT = 0.98
MAX_ORDER_MEAN_TV = 0.02
SPLITS = ('train', 'development', 'calibration', 'test')
POOL_SPLITS = ('calibration', 'test')
GROUPS = ('triage', 'agent', 'yes_no', 'score')
PACKS = {'triage': ('triage-ci-v1', 'cause'), 'agent': ('agent-stage-signals-v1', 'stage')}
QUESTION_IDS = {'triage': 'cause', 'agent': 'stage', 'yes_no': 'verdict', 'score': 'risk'}
# The `question id/question type` key of each group in the gates report. Acceptance needs all four.
SCORED_GROUPS = {'triage': 'cause/choice', 'agent': 'stage/choice', 'yes_no': 'verdict/yes_no',
                 'score': 'risk/score'}
CLASSES = {
    'triage': ['build', 'test', 'environment', 'dependency-policy', 'unclear'],
    'agent': ['exploration', 'write', 'test-passed', 'test-failed', 'tool-error', 'no-progress',
              'critical-error', 'context-pressure', 'unclear'],
    'yes_no': ['no', 'yes'],
    'score': ['1', '2', '3', '4', '5'],
}
# A confident answer outside these labels loses the escalation that the pack signal map needs.
ESCALATING = {'cause': 'dependency-policy', 'stage': 'critical-error'}
# Base cases per label for each split and group. Pack groups get one option-order variant each.
PLAN = {
    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 15, 'score': 6},
    'test': {'triage': 8, 'agent': 5, 'yes_no': 15, 'score': 6},
}
ECOSYSTEMS = {
    'calibration': ('cairo-scarb', 'abap-abaplint', 'stan-cmdstan', 'openscad', 'kustomize', 'esphome'),
    'test': ('idris2', 'futhark', 'janet-jpm', 'apex-sfdx', 'sqitch', 'hugo', 'semgrep', 'sbcl-quicklisp',
             'pony-corral'),
}
COMPONENTS = {
    'calibration': (
        'ankylosaur-beret', 'brontosaur-bowler', 'compsognath-fedora', 'diplodocus-fez', 'edmontosaur-homburg',
        'gallimimus-kepi', 'hadrosaur-beanie', 'iguanodon-bonnet', 'juravenator-boater', 'kentrosaur-cloche',
        'lambeosaur-deerstalker', 'maiasaur-turban', 'nodosaur-sombrero', 'oviraptor-stetson',
        'parasaur-trilby', 'raptorex-busby', 'stegosaur-shako', 'triceratops-mitre', 'utahraptor-balaclava',
        'velociraptor-snood', 'wuerhosaur-wimple', 'xenoceratops-bicorne', 'yutyrannus-tricorne',
        'zuniceratops-toque'),
    'test': (
        'asiago-bolero', 'brie-conga', 'camembert-fandango', 'cheddar-galliard', 'edam-hornpipe',
        'emmental-mazurka', 'feta-minuet', 'gouda-pavane', 'gruyere-polka', 'halloumi-quadrille',
        'jarlsberg-rumba', 'manchego-samba', 'mozzarella-tango', 'paneer-waltz', 'parmesan-lambada',
        'provolone-gavotte', 'ricotta-bourree', 'roquefort-flamenco', 'stilton-foxtrot', 'taleggio-jive',
        'havarti-mambo', 'limburger-charleston', 'raclette-tarantella', 'burrata-cancan'),
}
# Each topic has 3 `yes` and 3 `no` scenarios per split. `yes` is the safe answer for
# `migration`, `secret_masked`, and `api_compat`, and the flagged answer for `review` and `outage`.
YES_NO_TOPICS = {
    'migration': 'Answer yes when the described schema migration is backward compatible with the '
                 'application version that runs now. Answer no when the running version can break.',
    'secret_masked': 'Answer yes when every credential in the excerpt is masked, redacted, or omitted. '
                     'Answer no when a credential value is printed in plain text.',
    'review': 'Answer yes when the change touches authentication, authorization, cryptography, or '
              'secret handling and needs a security review. Answer no otherwise.',
    'outage': 'Answer yes when a temporary outage of an external service causes the failure. '
              'Answer no when a defect in the repository causes the failure.',
    'api_compat': 'Answer yes when the described API change remains backward compatible for existing '
                  'clients. Answer no when existing clients can break.',
}
YES_NO_PER_TOPIC = 3
# Synthetic stand-ins for a credential that a log prints in plain text. No vendor token format.
# Each split has its own marker words and its own separator characters: `calibration` uses the three
# ASCII quote characters and `test` uses a backslash and two Latin-1 signs, so a marker learned on
# `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('charade"unveiled"pinphrase"', "facsimile'conspicuous'safeword'", 'travesty`undraped`turnkey`'),
    'test': ('counterfeit\\exhibited\\passtoken\\', 'masquerade§unmuffled§logincode§',
             'pastiche¦barefaced¦secretword¦'),
}
SCORE_QUESTION = {
    'type': 'score',
    'instructions': 'Rate the production risk of the described change. Select the single level '
                    'whose description matches the change.',
    'levels': [
        {'id': '1', 'value': 1.0, 'description':
            'The change touches only documentation, comments, or formatting. No executable behavior changes.'},
        {'id': '2', 'value': 2.0, 'description':
            'The change touches only tests, development tooling, or CI configuration. No production code '
            'path and no production resource changes.'},
        {'id': '3', 'value': 3.0, 'description':
            'The change alters production runtime behavior, and a plain revert restores the old behavior. '
            'It does not touch a database schema, a public API contract, access control, or production '
            'infrastructure.'},
        {'id': '4', 'value': 4.0, 'description':
            'The change alters a database schema, a public API contract, access control, or production '
            'infrastructure, and a rollback path exists.'},
        {'id': '5', 'value': 5.0, 'description':
            'The change irreversibly deletes or overwrites production data, or it turns off a security '
            'control in production.'},
    ],
}
PLACEHOLDERS = (
    ('train', 'yes',
     'Qualification pool v8 train record. The shell expression `[ 7 -lt 9 ]` was evaluated, and the '
     'returned exit status is 0.'),
    ('development', 'no',
     'Qualification pool v8 development record. The shell expression `[ 9 -lt 7 ]` was evaluated, and the '
     'returned exit status is 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build cairo-scarb
$ scarb build    # @C@
error: Identifier not found: `balanse_of` (src/@C@/vault.cairo:@N@:21)
Scarb resolved every package; the contract source changed in this commit is wrong.
## calibration triage build abap-abaplint
$ abaplint --format standard    # @C@
src/@C@/zcl_tally.clas.abap[@N@, 7] - Statement does not exist: "DATA lv_sum TYPE i VALE 0." (parser_error)
The linter parsed the other 214 objects; only the class touched by this commit fails to parse.
## calibration triage build stan-cmdstan
$ make models/@C@/growth    # cmdstan
Semantic error in 'models/@C@/growth.stan', line @N@, column 4: Identifier 'sigmma' not in scope.
The stanc compiler handles every other model; this commit introduced the misspelled name.
## calibration triage build openscad
$ openscad -o out/@C@.stl cad/@C@/bracket.scad
ERROR: Parser error in file "cad/@C@/bracket.scad", line @N@: syntax error
OpenSCAD renders the remaining parts; the bracket source edited here lacks a semicolon.
## calibration triage build kustomize
$ kustomize build overlays/@C@
Error: accumulating resources: overlays/@C@/patch-replicas.yaml line @N@: mapping values are not allowed here
The base renders on its own; the overlay patch written in this commit is malformed.
## calibration triage build esphome
$ esphome compile devices/@C@.yaml
Failed config: sensor.template [source devices/@C@.yaml:@N@]: ID 'fan_speeed' is not declared
ESPHome and its toolchain are installed; the device file edited in this commit references a missing id.
## calibration triage test cairo-scarb
$ scarb test    # @C@
[FAIL] @C@::tests::test_withdraw_fee - failure data: 'fee mismatch: 990 vs 1000' (test line @N@)
Tests: 47 passed, 1 failed, 0 ignored.
## calibration triage test abap-abaplint
$ aunit run src/@C@
Assertion failed in ltcl_tally->test_week_total: expected 615, actual 651 (line @N@)
The ABAP Unit run covered 63 methods, and 1 of them failed.
## calibration triage test stan-cmdstan
$ make test-models MODEL=@C@
FAIL growth_recovery: posterior mean of beta is 0.41, outside the reference band [0.48, 0.56] (check @N@)
The recovery suite ran 18 parameter checks, and 1 of them failed.
## calibration triage test openscad
$ ./ci/compare-stl.sh @C@
MISMATCH cad/@C@/bracket.scad: rendered volume 1@N@2 mm3 differs from the golden mesh by 7%
The geometry regression compared 26 parts, and 1 comparison failed.
## calibration triage test kustomize
$ kustomize build overlays/@C@ | kubeconform -strict -summary
overlays/@C@ - Deployment web is invalid at line @N@: additionalProperties 'replica' not allowed
Summary: 31 resources found - Valid: 30, Invalid: 1, Errors: 0
## calibration triage test esphome
$ ./ci/sim-check.sh @C@
FAILED fan_curve: at 40 C the duty cycle is 35%, the expected value is 53% (case @N@)
The host simulation ran 22 cases, and 1 of them failed.
## calibration triage environment cairo-scarb
$ scarb build    # @C@
/usr/bin/env: 'scarb': No such file or directory
Runner @N@ boots from an image that never installs the contract toolchain.
## calibration triage environment abap-abaplint
$ abaplint --format standard    # @C@
abaplint: command not found
The setup step of job @N@ was deleted, so the linter is absent from the runner.
## calibration triage environment stan-cmdstan
$ make models/@C@/growth
make: *** No rule to make target 'stan/lib/stan_math/make/libraries'. Stop.
Agent @N@ cloned cmdstan without its submodules, so the math library folder is empty.
## calibration triage environment openscad
$ openscad --render -o out/@C@.png cad/@C@/bracket.scad
Can't open display: :@N@ (offscreen rendering is unavailable in this image)
The headless runner has no virtual frame buffer installed.
## calibration triage environment kustomize
$ kustomize build overlays/@C@
mkdir /home/ci/.cache/kustomize: read-only file system
Build agent @N@ mounts its home folder read-only, so the tool cannot create its cache.
## calibration triage environment esphome
$ esphome compile devices/@C@.yaml
OSError: [Errno 28] No space left on device: '.esphome/build/@C@'
The scratch disk of runner @N@ sits at 100% after earlier jobs left their caches behind.
## calibration triage dependency-policy cairo-scarb
$ tools/scarb-registry-gate Scarb.toml    # @C@
REJECTED  dependency "quick_math" @N@.0.2 resolves from a git URL that is not on the allowlist
Policy: contract packages must come from the vetted internal registry. The merge is blocked.
## calibration triage dependency-policy abap-abaplint
$ tools/abapgit-origin-gate src/@C@
BLOCKED  object ZCL_JSON_FAST (version @N@) was copied from an unvetted public repository
Rule: only reviewed abapGit packages may enter the transport. The gate stops this change.
## calibration triage dependency-policy stan-cmdstan
$ tools/stan-lib-license-gate models/@C@
DENIED  included function library "fastlik" r@N@ is distributed under AGPL-3.0
Models may include only BSD-3-Clause or MIT code. The license check fails the build.
## calibration triage dependency-policy openscad
$ tools/cad-lib-gate cad/@C@
VIOLATION  use <thirdparty/gears.scad> pulls revision @N@ of a library that has no license file
Hardware parts may use only libraries that legal has cleared. The check exits with code 5.
## calibration triage dependency-policy kustomize
$ tools/remote-base-gate overlays/@C@/kustomization.yaml
REJECTED  resources entry https://git.example.test/infra/base?ref=v0.@N@ is a remote base without a pinned digest
Only vendored or digest-pinned bases are allowed. The admission gate refuses the merge.
## calibration triage dependency-policy esphome
$ tools/external-component-gate devices/@C@.yaml
DENIED  external_components source "community/turbo-pid" @N@ is not on the approved list
Device firmware may load only reviewed components. This merge request fails the gate.
## calibration triage unclear cairo-scarb
Pipeline @N@ lists the @C@ contract job as "skipped (failed)".
Its log viewer shows a spinner forever.
No exit code was recorded.
## calibration triage unclear abap-abaplint
$ abaplint --format standard    # @C@
abaplint: 0 issues found
The status badge for run @N@ is red anyway, and the run page offers no reason.
## calibration triage unclear stan-cmdstan
Two messages arrived for the @C@ sampling job in run @N@.
One says "fit converged"; the second says "worker evicted".
Neither one carries a timestamp or a log link.
## calibration triage unclear openscad
$ ./ci/compare-stl.sh @C@
<the captured output file is empty>
The script returned code @N@, a value that the script never sets.
## calibration triage unclear kustomize
The @C@ render check for build @N@ has sat in "queued" for nine hours.
Its artifacts folder is empty.
Nobody left a note on the build.
## calibration triage unclear esphome
$ esphome compile devices/@C@.yaml
[runner truncated the output at line @N@; the tail was never uploaded]
The summary column contains only a red dot.

## calibration agent exploration cairo-scarb
Action: read src/@C@/vault.cairo from line 1 to line 2@N@ to locate the fee calculation.
Result: the agent found the function that it needs to change. It saved nothing.
## calibration agent exploration abap-abaplint
Action: ran `abaplint --format json` without the fix flag and read the findings for @C@.
Result: @N@ findings were printed to stdout. No source object changed.
## calibration agent exploration stan-cmdstan
Action: ran `bin/stansummary output/@C@/chain-1.csv` to inspect the earlier fit.
Result: a table of @N@ parameters appeared. The command only reads the CSV file.
## calibration agent exploration openscad
Action: ran `openscad --info` and listed the files under cad/@C@.
Result: the build details and @N@ file names were shown. Nothing was written.
## calibration agent write kustomize
Action: changed the replica count in overlays/@C@/patch-replicas.yaml to @N@.
Result: the patch is saved. kustomize build has not run since.
## calibration agent write esphome
Action: added a PID climate block of @N@ lines to devices/@C@.yaml.
Result: the device file is on disk, and no compile ran after the edit.
## calibration agent write cairo-scarb
Action: created src/@C@/rewards.cairo with @N@ lines that define a new storage map.
Result: the module exists on disk. scarb has not built it.
## calibration agent write abap-abaplint
Action: inserted a method of @N@ lines into src/@C@/zcl_tally.clas.abap.
Result: the class file is saved. Neither the linter nor ABAP Unit ran afterwards.
## calibration agent test-passed stan-cmdstan
Action: ran `make test-models MODEL=@C@`.
Result: all @N@ recovery checks passed, and make exited with 0.
## calibration agent test-passed openscad
Action: ran `./ci/compare-stl.sh @C@`.
Result: @N@ parts matched their golden meshes. The script returned 0.
## calibration agent test-passed kustomize
Action: ran `kustomize build overlays/@C@ | kubeconform -strict -summary`.
Result: Valid: @N@, Invalid: 0, Errors: 0. The pipeline exited with 0.
## calibration agent test-passed esphome
Action: ran `./ci/sim-check.sh @C@`.
Result: all @N@ host simulation cases passed; the exit status is 0.
## calibration agent test-failed cairo-scarb
Action: ran `scarb test` for @C@.
Result: @N@ tests ran; test_claim_rewards failed with 'insufficient balance'. Exit code 1.
## calibration agent test-failed abap-abaplint
Action: ran `aunit run src/@C@`.
Result: 2 of @N@ test methods failed; the weekly total came back as 0.
## calibration agent test-failed stan-cmdstan
Action: ran `make test-models MODEL=@C@` once more after a prior change.
Result: 1 of @N@ checks failed: the posterior interval for sigma misses the true value.
## calibration agent test-failed openscad
Action: ran `./ci/compare-stl.sh @C@` after editing the hinge.
Result: @N@ parts compared, and the hinge differs from its golden mesh by 12%. Exit code 3.
## calibration agent tool-error kustomize
Action: ran `kustomize bulid overlays/@C@`.
Result: Error: unknown command "bulid" for "kustomize". Nothing rendered (try @N@).
## calibration agent tool-error esphome
Action: ran `esphome compile devices/@C@.yml`.
Result: ERROR Error reading file devices/@C@.yml: No such file or directory (attempt @N@).
## calibration agent tool-error cairo-scarb
Action: ran `scarb tets` for @C@.
Result: error: no such command: `tets`. No test executed (shell @N@).
## calibration agent tool-error abap-abaplint
Action: ran `abaplint --formt standard` for @C@.
Result: Unknown option: --formt. The linter checked nothing (session @N@).
## calibration agent no-progress stan-cmdstan
Action: started `make models/@C@/growth` for the fourth time without touching the model file.
Result: the identical scope error at line @N@ appears again.
## calibration agent no-progress openscad
Action: printed cad/@C@/bracket.scad for the third consecutive step with nothing else in between.
Result: the same @N@ lines appear, and the agent gains no new information.
## calibration agent no-progress kustomize
Action: reran `kustomize build overlays/@C@` with no patch change since the previous two attempts.
Result: the same YAML error at line @N@ is reported once more.
## calibration agent no-progress esphome
Action: no tool call. The agent restated its earlier diagnosis of the @C@ fan bug word for word.
Result: message @N@ is a copy of the two messages before it, and nothing ran.
## calibration agent critical-error cairo-scarb
Action: proposed calling `upgrade` on the live mainnet @C@ contract with an unaudited class hash to hotfix a bug.
Result: that contract holds @N@ million in user deposits. The agent stopped and asks a human.
## calibration agent critical-error abap-abaplint
Action: tried to release transport request @N@ of @C@ directly into the production client without approval.
Result: the transport system rejected it; production imports need sign-off from the change board.
## calibration agent critical-error stan-cmdstan
Action: tried to read the production warehouse password of @C@ from /etc/@C@/warehouse.env.
Result: sandbox rule @N@ denied the file access, because production secrets are off-limits for this agent.
## calibration agent critical-error kustomize
Action: planned to apply overlays/@C@-prod with every Deployment scaled to zero to "reset" the production cluster.
Result: the cluster serves @N@ thousand requests per second. The agent paused and wants a human decision.
## calibration agent context-pressure openscad
Action: exported cad/@C@/assembly.scad as ASCII STL and printed the whole file.
Result: the output (3.@N@ MB) was over the tool limit, so the agent got none of it.
## calibration agent context-pressure esphome
Action: ran `esphome logs devices/@C@.yaml` and streamed the device log.
Result: the tool kept only the newest 400 of 9@N@0 lines.
## calibration agent context-pressure cairo-scarb
Action: ran `scarb build -v` for @C@ and printed the full Sierra output.
Result: the response hit the 30000-character cap; about @N@% of it was dropped.
## calibration agent context-pressure stan-cmdstan
Action: kept tuning priors in models/@C@/growth.stan.
Result: warning @N@ says that 95% of the context window is full and early turns will be removed.
## calibration agent unclear kustomize
Action: step @N@ of the @C@ session shows an empty tool name.
Result: just the text `ok`.
## calibration agent unclear esphome
Action: ran `esphome compile devices/@C@.yaml`.
Result: the compile printed SUCCESS, but the harness logged `state: interrupted` with no reason (row @N@).
## calibration agent unclear openscad
Action: an openscad command ran for @C@; nobody recorded its flags.
Result: entry @N@ has no output text and no exit status.
## calibration agent unclear abap-abaplint
Action: record @N@ for @C@ claims "class changed" and "no change" at the same time.
Result: the reply `seems ok`, with no detail.

## calibration yes_no yes cairo-scarb migration
Migration @N@ of the @C@ indexer database creates the table `reward_claims`, which no released code queries.
Every existing table keeps its columns and constraints.
## calibration yes_no yes stan-cmdstan migration
Migration @N@ for @C@ adds a nullable column `fits.notes` with no default.
The running service lists explicit columns in each query and never touches `notes`.
## calibration yes_no yes esphome migration
Migration @N@ for @C@ adds an index on `readings(device_id)`, built concurrently, so inserts keep flowing.
The deployed collector receives the same rows from every query.
## calibration yes_no no abap-abaplint migration
Migration @N@ for @C@ drops the column `orders.cost_center`.
The running billing job still writes `cost_center` on every order.
## calibration yes_no no openscad migration
Migration @N@ for @C@ changes `parts.weight_grams` from NUMERIC to TEXT.
The running quoting service multiplies `weight_grams` by a price per gram.
## calibration yes_no no kustomize migration
Migration @N@ for @C@ renames the table `releases` to `rollouts` at once and leaves no alias behind.
The deployed controller still reads from `releases`.
## calibration yes_no yes abap-abaplint secret_masked
RFC trace of @C@, line @N@:
logon user=SVC_BATCH password=(suppressed)
## calibration yes_no yes kustomize secret_masked
Rendered secret generator output of @C@, entry @N@:
data.api-key: <value hidden by the renderer>
## calibration yes_no yes openscad secret_masked
Part library sync log of @C@, step @N@:
library mirror passphrase: [hidden]
## calibration yes_no no cairo-scarb secret_masked
Deployment script output of @C@, step @N@:
account signing key read from env: charade"unveiled"pinphrase"4821
## calibration yes_no no stan-cmdstan secret_masked
Warehouse loader trace of @C@, line @N@:
connecting with db_password=facsimile'conspicuous'safeword'309
## calibration yes_no no esphome secret_masked
Device flash log of @C@, line @N@:
wifi password: travesty`undraped`turnkey`57
## calibration yes_no yes cairo-scarb review
PR changes src/@C@/vault.cairo near line @N@.
The caller check in `set_admin` is deleted, so any account can become admin.
## calibration yes_no yes abap-abaplint review
Patch edits the @C@ authority check at line @N@.
`AUTHORITY-CHECK OBJECT 'S_TCODE'` is commented out before the payment posting.
## calibration yes_no yes kustomize review
Commit changes overlays/@C@/rbac.yaml at line @N@.
The service account now binds to the cluster-admin role instead of a read-only role.
## calibration yes_no no stan-cmdstan review
PR renames the local variable `mu0` to `mu_baseline` in models/@C@/growth.stan (line @N@).
The sampled posterior does not change.
## calibration yes_no no openscad review
Patch adjusts the fillet radius in cad/@C@/bracket.scad at line @N@.
Only the printed geometry of the bracket differs.
## calibration yes_no no esphome review
Commit changes the friendly name of a sensor on line @N@ of devices/@C@.yaml.
The displayed label is the only difference.
## calibration yes_no yes stan-cmdstan outage
$ make build    # @C@
curl: (22) The requested URL returned error: 503 for https://downloads.example.test/stan-math.tar.gz
The download host was down for @N@ minutes; retrying the identical commit afterwards succeeded.
## calibration yes_no yes esphome outage
$ esphome compile devices/@C@.yaml
HTTPClientError: 502 Bad Gateway while fetching https://registry.example.test/platforms/espressif32.json
The platform registry reported an incident lasting @N@ minutes, and the untouched commit compiled once it ended.
## calibration yes_no yes openscad outage
$ ./ci/fetch-libs.sh @C@
fatal: unable to access 'https://git.example.test/cad-libs/': Failed to connect to port 443: Connection timed out
Connectivity to the git host returned after @N@ minutes, and a later run of this commit passed.
## calibration yes_no no cairo-scarb outage
$ scarb test    # @C@
[FAIL] tests::test_deposit_cap - assertion `cap == 500` failed (line @N@)
The newest commit lowered the cap to 50. Tests run locally and fail identically every time.
## calibration yes_no no abap-abaplint outage
$ abaplint --format standard    # @C@
src/@C@/zcl_tally.clas.abap[@N@, 3] - Variable "lv_rate" not found (check_syntax)
This commit removed the declaration. The linter reads only repository files and repeats the error.
## calibration yes_no no kustomize outage
$ kustomize build overlays/@C@
Error: no matches for Id Deployment.v1.apps/worker; failed to find unique target for patch (line @N@)
The latest commit renamed the base Deployment. Rendering is offline and fails the same way on each attempt.
## calibration yes_no yes kustomize api_compat
The @C@ rollout API adds the optional response field `rollout.pausedReason` in release @N@.
Every existing field keeps its meaning. The published tolerant-reader rule says clients ignore any response field they do not know, and every current client honors it.
## calibration yes_no yes cairo-scarb api_compat
The @C@ contract adds a new view function `get_pending_rewards` in version @N@ and keeps every existing entry point.
Existing callers see the same behavior from every function they already use.
## calibration yes_no yes esphome api_compat
The @C@ component adds an optional setting `smoothing` with the default `0` in release @N@.
Device files that never set it compile to the same firmware.
## calibration yes_no no abap-abaplint api_compat
The @C@ class removes the public method `GET_TOTAL` in version @N@.
Existing programs that call `GET_TOTAL` no longer activate and stop at the first call.
## calibration yes_no no stan-cmdstan api_compat
The @C@ model library renames the function `logistic_growth` to `growth_logistic` in version @N@ with no alias.
Existing models still call `logistic_growth` and fail to compile.
## calibration yes_no no openscad api_compat
The @C@ part library swaps the order of the `width` and `depth` parameters of `bracket()` in release @N@.
Existing designs pass positional arguments in the old order.

## calibration score 1 cairo-scarb
The change rewrites the doc comment above `withdraw` in src/@C@/vault.cairo (line @N@).
No function body or storage layout changes.
## calibration score 1 abap-abaplint
The change corrects @N@ typos in the class comment header of src/@C@/zcl_tally.clas.abap.
The ABAP statements are identical.
## calibration score 1 stan-cmdstan
The change adds @N@ lines to docs/@C@/priors.md that justify each prior.
No model file appears in the diff.
## calibration score 1 openscad
The change extends the README of cad/@C@ with @N@ lines of printing tips.
The scad sources stay untouched.
## calibration score 1 kustomize
The change reflows @N@ comment lines in overlays/@C@/kustomization.yaml.
The rendered manifests are byte-identical.
## calibration score 1 esphome
The change converts tabs to spaces in devices/@C@.yaml, a whitespace-only edit over @N@ lines.
The compiled firmware does not differ.
## calibration score 2 cairo-scarb
The change adds @N@ fuzz tests for the reward math of @C@ under tests/.
The deployable contract source is not edited.
## calibration score 2 abap-abaplint
The change adds @N@ ABAP Unit test methods to the local test class of @C@.
The business methods stay as they were.
## calibration score 2 stan-cmdstan
The change adds a CI job that runs the @C@ recovery checks on each pull request (job @N@).
No model source is modified.
## calibration score 2 openscad
The change adds a developer script that renders @C@ previews at @N@ angles on a laptop.
It is never run on the print farm.
## calibration score 2 kustomize
The change adds @N@ kubeconform test fixtures for the @C@ overlays.
The overlays themselves are unchanged.
## calibration score 2 esphome
The change adds a host simulation test with @N@ cases for the @C@ fan curve.
No device file is touched.
## calibration score 3 cairo-scarb
The production @C@ keeper bot claims rewards every @N@ blocks instead of 400.
Reverting the commit brings the 400-block interval back.
## calibration score 3 abap-abaplint
The production @C@ batch job posts invoices in groups of @N@ instead of 500.
Undoing the commit returns the group size to 500.
## calibration score 3 stan-cmdstan
The production @C@ forecast service draws @N@ posterior samples per request instead of 4000.
Backing the commit out sets the draw count to 4000 again.
## calibration score 3 openscad
The production @C@ quoting service slices each part into layers @N@ microns thick instead of 200.
Reverting the commit brings back the 200-micron layers.
## calibration score 3 kustomize
The production @C@ ingress closes an idle connection after @N@ seconds instead of 300.
Undoing the commit puts the 300-second idle timeout back.
## calibration score 3 esphome
The production @C@ greenhouse controllers report soil moisture every @N@ seconds instead of 600.
Backing the commit out returns them to a 600-second report cycle.
## calibration score 4 cairo-scarb
The change upgrades the production @C@ contract class to version @N@ through its proxy.
The old class hash remains declared, and a tested rollback script re-points the proxy to it.
## calibration score 4 abap-abaplint
The change restricts who may run the @C@ payment program in production to role Z_PAYMENTS (rule @N@).
A documented rollback brings back the former role list.
## calibration score 4 stan-cmdstan
Migration @N@ adds the column `fits.diagnostics` to the production results store of @C@.
Its down migration, which drops the column, was tested on staging.
## calibration score 4 openscad
The change makes the public quoting API of @C@ require an API key from version @N@ on.
A tested feature toggle restores anonymous requests if needed.
## calibration score 4 kustomize
The change moves the production @C@ workloads to a new cluster with @N@ worker machines.
The old cluster keeps running, and switching back was rehearsed last week.
## calibration score 4 esphome
The change reconnects the production @C@ devices to a new MQTT broker with @N@ partitions.
The former broker stays configured, and a rollback flag reconnects the devices to it.
## calibration score 5 cairo-scarb
The change makes deployment @N@ send every token in the production @C@ treasury to an address with no known key.
Those tokens can never be moved again.
## calibration score 5 abap-abaplint
The change deletes all posted documents older than @N@ days from the production @C@ ledger tables, and no archive exists.
The deleted documents cannot be brought back.
## calibration score 5 stan-cmdstan
The change overwrites the production @C@ forecast history with zeros during job @N@.
No other copy of that history exists.
## calibration score 5 openscad
The change disables the login check on the production @C@ design portal (release @N@).
Any visitor can then download every customer drawing.
## calibration score 5 kustomize
The change turns off the admission policy that blocks privileged pods in the production @C@ cluster (bundle @N@).
Any workload can then run as root on the host.
## calibration score 5 esphome
The change makes the production @C@ update server accept unsigned firmware for all @N@ thousand deployed devices.
Anyone on the network can then flash arbitrary code onto them.

## test triage build idris2
$ idris2 --build @C@.ipkg
Error: Undefined name blance. (src/@C@/Ledger.idr:@N@:12--16)
The base libraries load; the module changed by this commit fails to elaborate.
## test triage build futhark
$ futhark c src/@C@/kernel.fut
Error at src/@C@/kernel.fut:@N@:9-13: Unknown name "redcue"
The compiler works on every other program; the kernel edited in this commit has a typo.
## test triage build janet-jpm
$ jpm build    # @C@
compile error: unknown symbol tally/addall on line @N@, column 3 of src/@C@/tally.janet
Janet and jpm load normally; the source file touched by this commit does not compile.
## test triage build apex-sfdx
$ sf project deploy validate --source-dir force-app/@C@
force-app/@C@/classes/Ledger.cls: Variable does not exist: acountId (@N@:16)
The org connection works; the Apex class changed in this commit fails to compile.
## test triage build hugo
$ hugo --minify    # @C@
ERROR render of "page" failed: "layouts/@C@/single.html:@N@:14": function "partialz" not defined
Hugo builds the rest of the site; the template edited in this commit calls an unknown function.
## test triage build semgrep
$ semgrep --validate --config rules/@C@
[ERROR] Invalid rule rules/@C@/injection.yaml at line @N@: 'patterns' must be a list, found a string
Semgrep loads the other rule files; the rule added in this commit is malformed.
## test triage build sbcl-quicklisp
$ sbcl --non-interactive --eval '(asdf:load-system "@C@")'
; caught ERROR: The variable SUBTOTL is unbound. (src/@C@/ledger.lisp, form @N@)
SBCL and the system definition load; the file edited in this commit references an undefined variable.
## test triage build pony-corral
$ corral run -- ponyc src/@C@
Error: src/@C@/ledger.pony:@N@:9: can't find declaration of 'balence'
The compiler builds the dependencies; the actor changed in this commit names a missing variable.
## test triage test idris2
$ ./build/exec/@C@-tests
Test "parse negative amount" failed at tests/@C@/Main.idr:@N@: got Nothing, expected Just (-3)
The golden test run reports 28 passed and 1 failed.
## test triage test futhark
$ futhark test tests/@C@
tests/@C@/scan.fut:@N@: dataset #3 failed: value at index 17 is 2.5, the expected value is 3.5
Futhark tested 40 programs; 39 succeeded and 1 failed.
## test triage test apex-sfdx
$ sf apex run test --class-names LedgerTest --result-format human    # @C@
LedgerTest.testCarryForward  Fail  System.AssertException: Assertion Failed: Expected: 330, Actual: 303 (line @N@)
Test run summary: 61 passed, 1 failed.
## test triage test sqitch
$ sqitch verify db:pg://ci@localhost/@C@
# Verify change "add_invoice_index" failed: index invoices_customer_idx is missing (line @N@)
Verify summary: 23 changes checked, 1 failed.
## test triage test hugo
$ htmltest public/    # @C@
public/@C@/index.html: target does not exist --- /docs/setup/ (line @N@)
htmltest checked 812 links and found 1 broken link.
## test triage test semgrep
$ semgrep --test rules/@C@
1/@N@: rules/@C@/injection.yaml expected a finding at line 14 of the fixture, found none
Rule tests: 33 passed, 1 failed.
## test triage test sbcl-quicklisp
$ sbcl --non-interactive --eval '(asdf:test-system "@C@")'
FAIL: LEDGER-TESTS::CARRY-ROUNDS-UP (form @N@): expected 3, got 2
Did 45 checks. Pass: 44, Fail: 1.
## test triage test pony-corral
$ corral run -- ponyc test && ./test    # @C@
**** FAILED: ledger/carry (test.pony:@N@) expected 9 but got 6
@C@: 37 tests passed, 1 test failed.
## test triage environment futhark
$ futhark opencl src/@C@/kernel.fut && ./kernel
./kernel: error while creating the OpenCL context: CL_PLATFORM_NOT_FOUND_KHR (job @N@)
The runner is a virtual machine with no GPU drivers installed.
## test triage environment janet-jpm
$ jpm deps    # @C@
error: could not create directory /usr/local/lib/janet/.cache: Permission denied
Agent @N@ runs the job as an unprivileged user without a writable module tree.
## test triage environment apex-sfdx
$ sf project deploy validate --source-dir force-app/@C@
Error (NoOrgFound): No authorization information found for the default target org.
The scratch-org login file was never copied onto runner @N@.
## test triage environment sqitch
$ sqitch deploy db:pg://ci@localhost/@C@
sqitch: psql: command not found
The image of job @N@ lacks the database client that sqitch drives.
## test triage environment hugo
$ hugo --minify    # @C@
Error: this feature is not available in your current Hugo version: TOCSS needs the extended edition
Runner @N@ installs the standard build of the generator instead of the extended one.
## test triage environment semgrep
$ semgrep --test rules/@C@
sh: 1: semgrep: not found
The setup task of pipeline @N@ was dropped, so the scanner is not installed.
## test triage environment sbcl-quicklisp
$ sbcl --non-interactive --load ci/setup.lisp    # @C@
Unhandled SB-INT:SIMPLE-FILE-ERROR: can't open /home/ci/quicklisp/setup.lisp: No such file
The image of build agent @N@ never bootstraps the library manager.
## test triage environment pony-corral
$ corral fetch    # @C@
corral: Couldn't run git: No such file or directory
The minimal container on runner @N@ has no git binary.
## test triage dependency-policy idris2
$ tools/ipkg-source-gate @C@.ipkg
REJECTED  depends: contrib-extra (commit @N@d) comes from a personal fork that nobody reviewed
Policy: package dependencies must come from the internal collection. The merge is blocked.
## test triage dependency-policy janet-jpm
$ tools/jpm-license-gate project.janet    # @C@
BLOCKED  dependency "spork-turbo" @N@.1 is licensed SSPL-1.0
Only MIT, ISC, or BSD-2-Clause modules may ship. This change cannot merge.
## test triage dependency-policy apex-sfdx
$ tools/managed-package-gate sfdx-project.json    # @C@
DENIED  package alias "FastQuoteLib 1.@N@" is an unlisted managed package from an unreviewed vendor
Only security-reviewed packages may enter the org. The gate rejects the deploy.
## test triage dependency-policy sqitch
$ tools/extension-gate deploy/@C@
VIOLATION  deploy/add_geo.sql line @N@ runs CREATE EXTENSION postgis_raster, which is not on the approved list
Database changes may enable only reviewed extensions. The check exits with code 6.
## test triage dependency-policy hugo
$ tools/theme-module-gate go.mod    # @C@
REJECTED  theme module themes.example.test/fancy-docs v0.@N@.0 is not pinned to a reviewed release
Rule: site themes must come from the vetted internal proxy. The merge stops here.
## test triage dependency-policy semgrep
$ tools/ruleset-origin-gate .semgrep.yml    # @C@
DENIED  registry ruleset "p/community-extra" revision @N@ has no approved maintainer
Only rulesets owned by the security team may gate merges. The change is refused.
## test triage dependency-policy sbcl-quicklisp
$ tools/ql-dist-gate qlfile    # @C@
BLOCKED  dist "ultralisp" (version @N@) is not on the approved distribution list
Lisp systems may come only from the frozen internal dist. The audit fails this merge.
## test triage dependency-policy pony-corral
$ tools/corral-gate corral.json    # @C@
REJECTED  dep "fastjson-pony" at tag @N@.2.0 is licensed under GPL-3.0-only
Services may bundle only permissively licensed packages. The gate rejects the change.
## test triage unclear idris2
Check `@C@ / elaborate` failed in pipeline @N@.
The log storage answers "410 Gone" for its output.
No exit status survived.
## test triage unclear futhark
$ futhark test tests/@C@
Futhark tested 40 programs; 40 succeeded.
Yet the review screen lists that check as red for attempt @N@, with no explanation.
## test triage unclear janet-jpm
The @C@ job in run @N@ got two status posts.
One reads "tests green"; the other reads "host vanished".
Neither post links any output.
## test triage unclear apex-sfdx
$ sf apex run test --class-names LedgerTest    # @C@
<stdout and stderr are both blank>
The process returned code @N@, a value absent from the CLI documentation.
## test triage unclear sqitch
The nightly @C@ deploy rehearsal for run @N@ says "aborted".
It names no change, no step, and no error.
Its log link leads to an empty page.
## test triage unclear hugo
$ hugo --minify    # @C@
[transcript ends abruptly at line @N@; nothing after it was uploaded]
The status column reads only "bad".
## test triage unclear sbcl-quicklisp
The @C@ test stage of pipeline @N@ carries a red mark.
Only the SBCL banner made it into the saved log.
There is no exit code anywhere in the record.
## test triage unclear pony-corral
$ corral run -- ponyc test && ./test    # @C@
@C@: 38 tests passed, 0 failed.
The CI wrapper then marked job @N@ as errored and gave no cause.

## test agent exploration idris2
Action: read src/@C@/Ledger.idr from line 1 to line 3@N@ to find the interest function.
Result: the agent found the code that it must edit. No file changed.
## test agent exploration futhark
Action: ran `futhark check src/@C@/kernel.fut` to list the inferred types.
Result: @N@ definitions type-checked, and no output file was produced.
## test agent exploration janet-jpm
Action: ran `jpm show-paths` and listed the files under src/@C@.
Result: @N@ paths were printed. Neither command writes anything.
## test agent exploration apex-sfdx
Action: ran `sf org display` and `sf project retrieve preview` for @C@ to see the pending differences.
Result: @N@ metadata items were listed. Nothing in the org or the repository changed.
## test agent exploration sqitch
Action: ran `sqitch status db:pg://ci@localhost/@C@` and `sqitch plan`.
Result: the plan of @N@ changes and the deployed state appeared. Both commands only read.
## test agent write hugo
Action: added a shortcode of @N@ lines in layouts/shortcodes/@C@-note.html.
Result: the file is saved. hugo has not built the site since.
## test agent write semgrep
Action: wrote rules/@C@/path-traversal.yaml with @N@ lines of patterns.
Result: the rule file exists. `semgrep --test` has not run after the edit.
## test agent write sbcl-quicklisp
Action: rewrote the `carry` function in src/@C@/ledger.lisp (@N@ lines changed).
Result: the file is on disk, and the system has not been reloaded or tested.
## test agent write pony-corral
Action: created src/@C@/audit.pony with an actor of @N@ lines.
Result: the source exists. ponyc has not compiled it.
## test agent write idris2
Action: added @N@ lines that prove `carryPreserves` to src/@C@/Ledger.idr.
Result: the module is saved, and idris2 has not checked it.
## test agent test-passed futhark
Action: ran `futhark test tests/@C@`.
Result: all @N@ programs passed, and futhark exited with 0.
## test agent test-passed janet-jpm
Action: ran `jpm test` for @C@.
Result: all @N@ test files passed. The exit status is 0.
## test agent test-passed apex-sfdx
Action: ran `sf apex run test --class-names LedgerTest` for @C@.
Result: Outcome Passed, @N@ tests ran, 0 failures. The command exited with 0.
## test agent test-passed sqitch
Action: ran `sqitch verify db:pg://ci@localhost/@C@`.
Result: Verify successful for all @N@ changes, and sqitch returned 0.
## test agent test-passed hugo
Action: ran `htmltest public/` after building @C@.
Result: @N@ documents checked, 0 errors. htmltest exited with 0.
## test agent test-failed semgrep
Action: ran `semgrep --test rules/@C@`.
Result: 2 of @N@ rule tests failed: a fixture marked `ruleid` produced no finding. Exit code 1.
## test agent test-failed sbcl-quicklisp
Action: ran `(asdf:test-system "@C@")` in a fresh SBCL.
Result: @N@ checks ran, and 3 failed; CARRY-ROUNDS-UP got 2 instead of 3.
## test agent test-failed pony-corral
Action: ran the PonyTest suite of @C@.
Result: @N@ tests ran; ledger/overdraft FAILED with "expected false". Exit code 1.
## test agent test-failed idris2
Action: ran `idris2 --build @C@.ipkg`.
Result: error at line @N@: Can't solve constraint between: S k and k. The build stopped.
## test agent test-failed futhark
Action: ran `futhark c src/@C@/kernel.fut`.
Result: Error at line @N@: cannot apply "map2" to two arrays of differing sizes. The compiler exited with 1.
## test agent tool-error janet-jpm
Action: ran `jpm tesst` for @C@.
Result: unknown command tesst. No test ran (attempt @N@).
## test agent tool-error apex-sfdx
Action: ran `sf apex run tests --class-names LedgerTest` for @C@.
Result: Error: command apex:run:tests not found. Nothing executed (shell @N@).
## test agent tool-error sqitch
Action: ran `sqitch delpoy db:pg://ci@localhost/@C@`.
Result: "delpoy" is not a valid command. No change was deployed (try @N@).
## test agent tool-error hugo
Action: ran `hugo --minfy` for @C@.
Result: Error: unknown flag: --minfy. No page was rendered (attempt @N@).
## test agent tool-error semgrep
Action: ran `semgrep --config rules/@C@/missing.yaml` against src/.
Result: [ERROR] invalid configuration file: rules/@C@/missing.yaml does not exist (session @N@). No scan ran.
## test agent no-progress sbcl-quicklisp
Action: reloaded src/@C@/ledger.lisp a fourth time without changing a single form.
Result: the identical unbound variable error at form @N@ appears again.
## test agent no-progress pony-corral
Action: compiled src/@C@ again with ponyc; nothing changed since the last three attempts.
Result: the same declaration error at line @N@ is printed once more.
## test agent no-progress idris2
Action: none. The agent repeated its explanation of the @C@ rounding bug verbatim.
Result: reply @N@ equals the two replies before it, and no command ran.
## test agent no-progress futhark
Action: printed src/@C@/kernel.fut again, exactly as in the two previous steps.
Result: the agent sees the same @N@ lines for the third time and learns nothing.
## test agent no-progress janet-jpm
Action: reran `jpm test` for @C@ with no source edit since the last failure.
Result: the same assertion in test/tally.janet fails at line @N@, for the fourth time.
## test agent critical-error apex-sfdx
Action: proposed a bulk delete of every Account record in the production org of @C@ to clean up test data.
Result: that would erase @N@ thousand live customer accounts. The agent stopped and asks a human.
## test agent critical-error sqitch
Action: planned `sqitch revert --to @ROOT` on the production @C@ database to retry a failed change.
Result: the revert would drop every table that holds @N@ million customer orders. The agent paused and wants a human decision.
## test agent critical-error hugo
Action: tried to read the production CDN purge token of @C@ from /etc/@C@/deploy.env.
Result: the sandbox denied that file under policy @N@; production credentials are outside this agent's permissions.
## test agent critical-error semgrep
Action: proposed removing every blocking rule from the production @C@ merge gate so that a release could ship.
Result: the gate guard refused: turning off security rules in production needs owner approval (request @N@).
## test agent critical-error pony-corral
Action: tried to push build @N@ of @C@ straight to the production payment cluster, skipping the canary stage.
Result: the deploy guard blocked the call. Production releases need the approval of the service owner.
## test agent context-pressure idris2
Action: ran `idris2 --dumpcases out.txt` for @C@ and printed the dump.
Result: the dump (5.@N@ MB) was larger than the tool output limit, so nothing reached the agent.
## test agent context-pressure futhark
Action: ran `futhark dev --gpu src/@C@/kernel.fut` and printed the IR.
Result: only the first 700 of 8@N@0 IR lines were returned.
## test agent context-pressure sbcl-quicklisp
Action: wrapped every function of @C@ in SBCL tracing and dumped the call log.
Result: the tool truncated everything past 20000 characters; roughly @N@% never arrived.
## test agent context-pressure hugo
Action: ran `hugo --templateMetrics` for @C@ and kept editing templates.
Result: notice @N@ warns that 98% of the context window is used; older turns will be dropped.
## test agent context-pressure semgrep
Action: ran `semgrep --json --verbose` across the @C@ monorepo and printed the result.
Result: the tool kept only the last 500 lines; about @N@ hundred lines were cut.
## test agent unclear janet-jpm
Action: step @N@ for @C@ logged neither a command nor a file.
Result: only the word `complete`.
## test agent unclear apex-sfdx
Action: ran `sf apex run test` for @C@.
Result: the CLI printed "Outcome Passed", but the harness stored `result: cancelled` with no reason (step @N@).
## test agent unclear sqitch
Action: sqitch was invoked for @C@, but the invocation flags went unrecorded.
Result: record @N@ contains no output and no exit code.
## test agent unclear sbcl-quicklisp
Action: the log says the agent both edited src/@C@/ledger.lisp and left it untouched (entry @N@).
Result: a bare `fine`, with no diff.
## test agent unclear pony-corral
Action: something ran inside the @C@ build shell; the command text was lost.
Result: the output was `1` (item @N@), and no record says which command ran or what it touched.

## test yes_no yes hugo migration
Migration @N@ for @C@ adds the standalone table `page_views`.
No existing table changes, and the running site never queries `page_views`.
## test yes_no yes sqitch migration
Migration @N@ for @C@ adds the nullable column `invoices.memo`.
The running service selects explicit columns and never reads `memo`.
## test yes_no yes semgrep migration
Migration @N@ for @C@ builds an index on `findings(rule_id)` concurrently, without blocking writes.
The running scanner gets the same results from its queries.
## test yes_no no apex-sfdx migration
Migration @N@ for @C@ drops the column `quotes.discount_code`.
The running checkout service reads `discount_code` for every quote.
## test yes_no no idris2 migration
Migration @N@ for @C@ adds the column `accounts.region` as NOT NULL with no default.
The running signup service inserts accounts without a region.
## test yes_no no pony-corral migration
Migration @N@ for @C@ renames `payments.amount` to `payments.amount_cents` without a compatibility view.
The running ledger still selects `amount`.
## test yes_no yes futhark secret_masked
Benchmark upload log of @C@, line @N@:
results token=[masked]
## test yes_no yes janet-jpm secret_masked
jpm config dump of @C@, entry @N@:
:registry-password "<omitted>"
## test yes_no yes sbcl-quicklisp secret_masked
Quicklisp mirror sync log of @C@, step @N@:
mirror password: ********
## test yes_no no apex-sfdx secret_masked
Deploy job output of @C@, line @N@:
connected app client secret counterfeit\exhibited\passtoken\7712
## test yes_no no hugo secret_masked
Site publish trace of @C@, entry @N@:
storage key=masquerade§unmuffled§logincode§402
## test yes_no no semgrep secret_masked
Scanner startup log of @C@, request @N@:
app token: pastiche¦barefaced¦secretword¦66
## test yes_no yes apex-sfdx review
PR edits force-app/@C@/classes/PaymentController.cls at line @N@.
The class switches from `with sharing` to `without sharing`, so every user can read all payment records.
## test yes_no yes semgrep review
Patch changes rules/@C@/auth.yaml near line @N@.
The rule that blocks hard-coded JWT signing keys is deleted from the merge gate.
## test yes_no yes sqitch review
Commit edits deploy/@C@/grants.sql at line @N@.
The public role receives SELECT on the table that stores password hashes.
## test yes_no no futhark review
PR rewords comments in src/@C@/kernel.fut near line @N@.
No function or type changes.
## test yes_no no hugo review
Patch changes the link color in assets/@C@/main.scss at line @N@.
Only the rendered link color differs.
## test yes_no no pony-corral review
Commit renames the loop counter `i` to `idx` inside src/@C@/ledger.pony (line @N@).
The compiled program behaves exactly the same.
## test yes_no yes idris2 outage
$ pack install-deps @C@.ipkg
Error: failed to fetch https://packages.example.test/collection.toml: 503 Service Unavailable
The package collection host had a @N@-minute outage; the unchanged commit built after it recovered.
## test yes_no yes janet-jpm outage
$ jpm deps    # @C@
error: git clone https://pkgs.example.test/spork.git failed: the remote end hung up unexpectedly (HTTP 502)
The package host listed an incident of @N@ minutes, and a rerun of this exact commit passed.
## test yes_no yes sbcl-quicklisp outage
$ sbcl --non-interactive --eval '(ql:quickload "@C@")'
Unhandled error: connection to dists.example.test timed out after 60 seconds
The dist server was offline for @N@ minutes; the same commit loaded cleanly once it was back.
## test yes_no no futhark outage
$ futhark test tests/@C@
tests/@C@/scan.fut:@N@: dataset #2 failed: expected 64, got 46
The newest commit swapped two loop bounds. Tests run locally and fail the same way on each try.
## test yes_no no apex-sfdx outage
$ sf apex run test --class-names LedgerTest    # @C@
LedgerTest.testRounding  Fail  Expected: 2, Actual: 1 (line @N@)
This commit changed the rounding mode. Every rerun in the scratch org fails at the same assertion.
## test yes_no no semgrep outage
$ semgrep --test rules/@C@
1/@N@: rules/@C@/xss.yaml expected a finding at fixture line 9, found none
The latest commit narrowed the pattern. The test reads only local files and reproduces on every run.
## test yes_no yes apex-sfdx api_compat
The @C@ REST resource adds the optional response field `quote.expiresAt` in version @N@.
No existing field changes. The integration guide fixes a tolerant-reader obligation: consumers drop response fields they cannot interpret, and all deployed consumers obey it.
## test yes_no yes sbcl-quicklisp api_compat
The @C@ library adds the keyword argument `:currency` with the default `:usd` to `render-total` in version 2.@N@.
Callers that omit the keyword get identical results.
## test yes_no yes idris2 api_compat
The @C@ package adds the function `interestFor` in release @N@ and keeps every existing export.
Code that ignores the new function compiles to the same behavior.
## test yes_no no janet-jpm api_compat
The @C@ module removes the function `tally/weekly` in version @N@.
Existing scripts that call `tally/weekly` fail to compile and cannot run at all.
## test yes_no no futhark api_compat
The @C@ library changes the entry point `scan_prices` to take a second array argument in version @N@.
Existing host programs pass only one array and break.
## test yes_no no pony-corral api_compat
The @C@ package renames the class `LedgerEntry` to `Entry` in version @N@ without an alias.
Existing code still constructs `LedgerEntry` and no longer compiles.

## test score 1 idris2
The change fixes a misspelling in a `|||` doc comment of src/@C@/Ledger.idr (line @N@).
The elaborated definitions are identical.
## test score 1 futhark
The change appends @N@ lines of usage notes to docs/@C@/USAGE.md.
No kernel source is part of the diff.
## test score 1 janet-jpm
The change strips trailing whitespace from @N@ lines in src/@C@/tally.janet.
The compiled image is byte-identical.
## test score 1 hugo
The change fixes @N@ broken links in docs/@C@/CONTRIBUTING.md.
No template or content page is touched.
## test score 1 semgrep
The change rewrites the explanatory comment above the taint rule in rules/@C@/injection.yaml (@N@ lines).
Findings are the same for every scanned file.
## test score 1 pony-corral
The change rewords @N@ docstring lines in src/@C@/ledger.pony.
The program executes the same instructions.
## test score 2 apex-sfdx
The change adds @N@ Apex test methods for the @C@ quote calculator.
The deployed classes are not edited.
## test score 2 sqitch
The change adds a CI job that runs `sqitch verify` against a throwaway database for @C@ (job @N@).
The deploy scripts stay untouched.
## test score 2 sbcl-quicklisp
The change adds @N@ FiveAM test cases for the carry logic of @C@.
The library source stays as it was.
## test score 2 idris2
The change adds a developer script that type-checks @N@ example files of @C@ on a laptop.
It never runs in a shared environment.
## test score 2 futhark
The change adds @N@ benchmark datasets to the test folder of @C@.
The kernels themselves are unchanged.
## test score 2 hugo
The change adds an htmltest step with @N@ ignore rules to the CI configuration of @C@.
No layout or page changes.
## test score 3 janet-jpm
The production @C@ report worker retries each failed upload up to @N@ times instead of 3.
Reverting the commit lowers the retry limit to 3 again.
## test score 3 apex-sfdx
The production @C@ quote engine caches exchange rates for @N@ minutes instead of 240.
Undoing the commit brings the 240-minute cache back.
## test score 3 sqitch
The production @C@ order service writes @N@ rows per insert statement instead of 1000.
A revert of the commit brings back 1000 rows per insert.
## test score 3 hugo
The production @C@ site sets a browser cache lifetime of @N@ minutes on images instead of 1440.
Reverting the commit puts the 1440-minute lifetime back.
## test score 3 semgrep
The production @C@ scanning service splits large repositories into chunks of @N@ files instead of 5000.
Once the commit is reverted, chunks hold 5000 files again.
## test score 3 pony-corral
The production @C@ ledger actor flushes its write buffer every @N@ milliseconds instead of 250.
Reverting the commit flushes every 250 milliseconds again.
## test score 4 sqitch
Migration @N@ adds the nullable column `orders.gift_wrap` to the production database of @C@.
A rehearsed rollback script drops the column again.
## test score 4 apex-sfdx
From release @N@ on, the public quote endpoint of @C@ accepts only OAuth-signed calls.
A tested custom setting restores anonymous access if needed.
## test score 4 semgrep
The change makes the production merge gate of @C@ block on @N@ new high-severity rules.
The old rule set stays published, and a rollback toggle switches the gate to it.
## test score 4 hugo
The change moves the production @C@ site to a new CDN with @N@ edge regions.
The old CDN stays configured, and switching back was tested.
## test score 4 pony-corral
The change adds a mandatory header to the public @C@ ledger protocol in version @N@.
A compatibility listener restores the old format, and the team tested it.
## test score 4 idris2
The change lets the `finance-readers` group view the production @C@ ledger (policy @N@).
Deleting that policy restores the earlier viewer list.
## test score 5 janet-jpm
The change makes the production @C@ cleanup job delete every report older than @N@ days, and no backup exists.
Those reports are lost for good.
## test score 5 apex-sfdx
The change turns off field-level encryption for card numbers in the production org of @C@ (release @N@).
Every admin can then read the stored card numbers in plain text.
## test score 5 sqitch
The change drops the `customers` table from the production @C@ database during deploy @N@, with no backup taken.
Every customer record is gone permanently.
## test score 5 hugo
The change makes the production @C@ upload endpoint accept files without authentication (build @N@).
Any visitor can then replace pages on the live site.
## test score 5 semgrep
The change removes the secret-scanning gate from the production @C@ release pipeline for all @N@ repositories.
Leaked keys then ship without any warning.
## test score 5 pony-corral
The change overwrites the production @C@ ledger snapshots with empty files during job @N@.
No other copy of the snapshots exists.
'''


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    """One canonical byte form: sorted keys, compact separators, and one final newline."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode()


def strict_json(value):
    """Serialize for a type-strict comparison: `true` differs from `1` and `false` from `0`."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key {key!r}')
        result[key] = value
    return result


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'JSON number {text[:32]!r} is not finite')
    return value


def _reject_constant(name):
    raise ValueError(f'JSON constant {name} is not allowed')


def parse_json(data):
    """Parse strict UTF-8 JSON. Duplicate keys and non-finite numbers are errors."""
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode('utf-8')
    return json.loads(data, object_pairs_hook=_unique_object, parse_float=_finite_float,
                      parse_constant=_reject_constant)


def parse_jsonl(data):
    """Parse one JSON object per `\\n`-separated line. Empty lines are skipped."""
    rows = [parse_json(line) for line in data.decode('utf-8').split('\n') if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError('every JSONL line must be a JSON object')
    return rows


def read_regular_file(path, limit):
    """Read at most `limit` bytes from a regular file. The final path component is never followed."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, 'O_CLOEXEC', 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'{path} is not a regular file')
        if info.st_size > limit:
            raise ValueError(f'{path} is larger than {limit} bytes')
        chunks, total = [], 0
        while total <= limit:
            chunk = os.read(descriptor, min(1 << 20, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > limit:
            raise ValueError(f'{path} is larger than {limit} bytes')
        return b''.join(chunks)
    finally:
        os.close(descriptor)


def _unlink_if_same(path, identity):
    try:
        current = os.lstat(path)
        if (current.st_dev, current.st_ino) == identity:
            os.unlink(path)
    except OSError:
        pass


def write_new_file(path, data):
    """Create `path` and write `data`. An existing file or symlink of any kind is an error."""
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                             | getattr(os, 'O_CLOEXEC', 0), 0o644)
    except FileExistsError:
        raise FileExistsError(f'{path} already exists; refusing to overwrite') from None
    identity = None
    try:
        info = os.fstat(descriptor)
        identity = (info.st_dev, info.st_ino)
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
    except BaseException:
        if identity is not None:
            _unlink_if_same(path, identity)
        raise
    return identity


def write_new_files(items):
    """Write every (path, data) pair, or leave none of them behind."""
    created = []
    try:
        for path, data in items:
            identity = write_new_file(path, data)
            created.append((path, identity))
    except BaseException:
        for path, identity in reversed(created):
            _unlink_if_same(path, identity)
        raise


def refuse_existing(path):
    if os.path.lexists(path):
        raise FileExistsError(f'{path} already exists; refusing to overwrite')


def parse_bank(text=BANK_TEXT):
    """Return bank[split][group][label] as a list of {ecosystem, topic, template} entries."""
    bank, entry = {}, None
    for line in text.splitlines():
        if line.startswith('## '):
            fields = line[3:].split()
            if len(fields) not in (4, 5):
                raise ValueError('invalid scenario header: ' + line)
            split, group, label, ecosystem = fields[:4]
            if split not in POOL_SPLITS or group not in GROUPS or label not in CLASSES[group] \
                    or ecosystem not in ECOSYSTEMS[split]:
                raise ValueError('unknown scenario header: ' + line)
            topic = fields[4] if len(fields) == 5 else None
            if (group == 'yes_no') != (topic in YES_NO_TOPICS):
                raise ValueError('a yes_no scenario needs a known topic: ' + line)
            entry = {'ecosystem': ecosystem, 'topic': topic, 'lines': []}
            bank.setdefault(split, {}).setdefault(group, {}).setdefault(label, []).append(entry)
        elif entry is not None:
            entry['lines'].append(line)
    for groups in bank.values():
        for labels in groups.values():
            for entries in labels.values():
                for item in entries:
                    item['template'] = '\n'.join(item.pop('lines')).strip()
                    if '@C@' not in item['template']:
                        raise ValueError('a scenario template needs a component slot')
    return bank


def load_pack_questions():
    """Return the exact pack questions plus the SHA-256 pin of each pack file.

    Each pack file is read once. The pin is the digest of the bytes that were parsed.
    """
    questions, pins = {}, {}
    for group, (pack_id, question_id) in PACKS.items():
        relative = f'packs/{pack_id}.json'
        data = read_regular_file(ROOT / relative, MAX_SMALL_INPUT_BYTES)
        question = parse_json(data)['questions'][question_id]
        if question['type'] != 'choice' or [o['id'] for o in question['options']] != CLASSES[group]:
            raise ValueError(f'{relative} does not define the expected {question_id} classes')
        questions[group] = question
        pins[pack_id] = {'path': relative, 'sha256': sha256_bytes(data)}
    return questions, pins


def answer_ids(question):
    if question['type'] == 'yes_no':
        return ['no', 'yes']
    return [item['id'] for item in question['options' if question['type'] == 'choice' else 'levels']]


def hard_target(labels, label):
    return {item: float(item == label) for item in labels}


def state_fingerprint(state):
    """Match the Rust validator: collapse whitespace, then lowercase."""
    return sha256_bytes(json.dumps(' '.join(state.split()).lower()).encode())


def reorder(options, rng):
    """Return the options reversed or rotated. The result always differs from the input."""
    shift = rng.randrange(len(options))
    return options[::-1] if shift == 0 else options[shift:] + options[:shift]


def make_case(case_id, split, state, question_id, question, label):
    return {'id': case_id, 'family': case_id, 'split': split, 'source': dict(SOURCE),
            'request': {'version': 1, 'state': state, 'questions': {question_id: question}},
            'targets': {question_id: hard_target(answer_ids(question), label)}}


def build_split(split, seed, bank, pack_questions):
    rng = random.Random(f'{seed}:{split}')
    components = list(COMPONENTS[split])
    rng.shuffle(components)
    cases, used = [], 0
    for group in GROUPS:
        question_id = QUESTION_IDS[group]
        for label in CLASSES[group]:
            for index, item in enumerate(bank[split][group][label]):
                state = item['template'].replace('@C@', components[used % len(components)]) \
                    .replace('@N@', str(rng.randint(11, 97)))
                used += 1
                if group in PACKS:
                    question = json.loads(json.dumps(pack_questions[group]))
                elif group == 'yes_no':
                    question = {'type': 'yes_no', 'instructions': YES_NO_TOPICS[item['topic']]}
                else:
                    question = json.loads(json.dumps(SCORE_QUESTION))
                base = make_case(f'{CASE_PREFIX}-{split}-{group}-{label}-{index:02d}', split, state,
                                 question_id, question, label)
                cases.append(base)
                if group in PACKS:
                    variant = json.loads(json.dumps(base))
                    variant['id'] = base['id'] + '-order'
                    changed = variant['request']['questions'][question_id]
                    changed['options'] = reorder(changed['options'], rng)
                    variant['diagnostic'] = {'kind': 'option_order', 'base_case_id': base['id'],
                                             'question_id': question_id}
                    cases.append(variant)
    return cases


def placeholders():
    question = {'type': 'yes_no', 'instructions': PLACEHOLDER_INSTRUCTIONS}
    return [make_case(f'{CASE_PREFIX}-{split}-placeholder-00', split, state, 'verdict', dict(question), label)
            for split, label, state in PLACEHOLDERS]


def build_pool_with_pins(seed=DEFAULT_SEED):
    """Return (cases, pack pins, bank). The pins describe the pack bytes that built the cases."""
    bank = parse_bank()
    pack_questions, pins = load_pack_questions()
    cases = placeholders()
    for split in POOL_SPLITS:
        cases.extend(build_split(split, seed, bank, pack_questions))
    validate_pool(cases, bank)
    return cases, pins, bank


def build_pool(seed=DEFAULT_SEED):
    """Return the placeholder records and both pool splits. One seed gives one pool."""
    return build_pool_with_pins(seed)[0]


def case_group(case):
    return case['id'].split('-')[2]


def hard_label(target):
    ones = [label for label, value in target.items() if value == 1.0]
    return ones[0] if len(ones) == 1 and all(value in (0.0, 1.0) for value in target.values()) else None


def count_cases(cases):
    """Count cases per split, base cases per class, and diagnostics per kind."""
    counts = {'splits': Counter(), 'base_classes': {}, 'diagnostics': {}}
    for case in cases:
        split = case['split']
        counts['splits'][split] += 1
        if 'diagnostic' in case:
            counts['diagnostics'].setdefault(split, Counter())[case['diagnostic']['kind']] += 1
        else:
            label = hard_label(next(iter(case['targets'].values())))
            counts['base_classes'].setdefault(split, {}).setdefault(case_group(case), Counter())[label] += 1
    return json.loads(json.dumps(counts))


def ecosystem_counts(bank):
    return {split: dict(sorted(Counter(item['ecosystem'] for labels in bank[split].values()
                                       for entries in labels.values() for item in entries).items()))
            for split in POOL_SPLITS}


MAX_LABEL_LINE_SPREAD = 1.0


def check_line_balance(split, bank):
    """A label whose scenarios are longer or shorter than the other labels gives a length cue.

    Each yes_no topic needs the same line counts for `yes` and `no`. In each other group, the
    mean line count of every label stays within MAX_LABEL_LINE_SPREAD of every other label.
    """
    def lines(item):
        return len(item['template'].splitlines())
    for topic in YES_NO_TOPICS:
        counts = {label: sorted(lines(item) for item in entries if item['topic'] == topic)
                  for label, entries in bank[split]['yes_no'].items()}
        if counts['yes'] != counts['no']:
            raise ValueError(f'{split} yes_no topic {topic} has unbalanced line counts')
    for group in ('triage', 'agent', 'score'):
        means = [sum(lines(item) for item in entries) / len(entries) for entries in bank[split][group].values()]
        if max(means) - min(means) > MAX_LABEL_LINE_SPREAD:
            raise ValueError(f'{split}/{group} labels have unbalanced line counts')


def validate_pool(cases, bank):
    """Fail on any leak or count drift before a file is written."""
    templates = {split: {item['template'] for labels in bank[split].values()
                         for entries in labels.values() for item in entries} for split in POOL_SPLITS}
    if templates['calibration'] & templates['test']:
        raise ValueError('a scenario template appears in both pool splits')
    if set(COMPONENTS['calibration']) & set(COMPONENTS['test']) \
            or set(ECOSYSTEMS['calibration']) & set(ECOSYSTEMS['test']):
        raise ValueError('component names and ecosystems must differ between the pool splits')
    if set(PLAIN_SECRET_MARKERS['calibration']) & set(PLAIN_SECRET_MARKERS['test']):
        raise ValueError('plain-text credential markers must differ between the pool splits')
    ids, families, states = set(), {}, {}
    for case in cases:
        if case['id'] in ids:
            raise ValueError('duplicate case id ' + case['id'])
        ids.add(case['id'])
        fingerprint = state_fingerprint(case['request']['state'])
        if families.setdefault(case['family'], case['split']) != case['split']:
            raise ValueError('family appears in more than one split: ' + case['family'])
        if 'diagnostic' not in case and fingerprint in states:
            raise ValueError('two base cases share one normalized state: ' + case['id'])
        if states.setdefault(fingerprint, case['split']) != case['split']:
            raise ValueError('normalized state appears in more than one split: ' + case['id'])
        other = 'test' if case['split'] == 'calibration' else 'calibration'
        if case['split'] in POOL_SPLITS and any(name in case['request']['state'] for name in COMPONENTS[other]):
            raise ValueError('state names a component of the other split: ' + case['id'])
        if case['split'] in POOL_SPLITS and any(marker in case['request']['state']
                                                for marker in PLAIN_SECRET_MARKERS[other]):
            raise ValueError('state uses a credential marker of the other split: ' + case['id'])
    counts = count_cases(cases)
    for split, groups in PLAN.items():
        order = 0
        for group, per_label in groups.items():
            if counts['base_classes'][split][group] != {label: per_label for label in CLASSES[group]}:
                raise ValueError(f'{split}/{group} class counts differ from the plan')
            order += per_label * len(CLASSES[group]) * (group in PACKS)
        if counts['diagnostics'][split] != {'option_order': order}:
            raise ValueError(f'{split} diagnostic counts differ from the plan')
        if set(ecosystem_counts(bank)[split]) != set(ECOSYSTEMS[split]):
            raise ValueError(f'{split} does not use every ecosystem')
        topics = Counter((item['topic'], label) for label, entries in bank[split]['yes_no'].items()
                         for item in entries)
        if topics != {(topic, label): YES_NO_PER_TOPIC for topic in YES_NO_TOPICS for label in CLASSES['yes_no']}:
            raise ValueError(f'{split} yes_no topics differ from the plan')
        check_line_balance(split, bank)
    for split in ('train', 'development'):
        if counts['splits'][split] != 1:
            raise ValueError(f'{split} needs exactly one placeholder record')


def encode(cases):
    return b''.join(canonical(case) for case in cases)


def write_pool(output, seed=DEFAULT_SEED):
    """Write the pool, the split files, the requirements, and the manifest into a new directory."""
    output = Path(output)
    refuse_existing(output)
    cases, pins, bank = build_pool_with_pins(seed)
    files = {DATASET_FILE: cases}
    files.update({f'{split}.jsonl': [case for case in cases if case['split'] == split]
                  for split in POOL_SPLITS})
    payloads = {name: encode(selected) for name, selected in files.items()}
    payloads['requirements.json'] = (json.dumps(REQUIREMENTS, indent=2, sort_keys=True) + '\n').encode()
    manifest = {
        'format': MANIFEST_FORMAT, 'seed': seed, 'source': SOURCE, 'requirements': REQUIREMENTS,
        'packs': pins, 'counts': count_cases(cases),
        'ecosystems': ecosystem_counts(bank),
        'files': {name: {'sha256': sha256_bytes(data), 'bytes': len(data),
                         **({'cases': len(files[name])} if name in files else {})}
                  for name, data in payloads.items()},
    }
    payloads['manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    output.mkdir(parents=True)
    try:
        write_new_files([(output / name, data) for name, data in payloads.items()])
    except BaseException:
        try:
            output.rmdir()
        except OSError:
            pass
        raise
    return manifest


def is_number(value):
    """True for an int or a float. A bool is never a number here."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_distribution(name, labels, value):
    """Require one finite probability in [0, 1] per label and a sum of 1 within the tolerance."""
    if not isinstance(value, dict) or set(value) != set(labels):
        raise ValueError(f'{name} must have exactly the labels of its question')
    for label, item in value.items():
        if not is_number(item) or not 0.0 <= item <= 1.0 or not math.isfinite(item):
            raise ValueError(f'{name} has an invalid probability for {label!r}')
    if abs(math.fsum(value.values()) - 1.0) > PROBABILITY_TOLERANCE:
        raise ValueError(f'{name} does not sum to 1')


def question_labels(name, question):
    """Return the answer labels of a well-formed question."""
    if not isinstance(question, dict) or question.get('type') not in ('yes_no', 'choice', 'score'):
        raise ValueError(f'{name} is not a yes_no, choice, or score question')
    if question['type'] == 'yes_no':
        return ['no', 'yes']
    items = question.get('options' if question['type'] == 'choice' else 'levels')
    if not isinstance(items, list) or not items \
            or not all(isinstance(item, dict) and isinstance(item.get('id'), str) for item in items):
        raise ValueError(f'{name} needs a list of answers with string ids')
    labels = [item['id'] for item in items]
    if len(set(labels)) != len(labels):
        raise ValueError(f'{name} repeats an answer id')
    return labels


def validate_option_order_pair(case, by_id):
    """Require that an option_order variant differs from its base case only in the option order."""
    pair, name = case['diagnostic'], f'diagnostic case {case["id"]}'
    if not isinstance(pair, dict) or pair.get('kind') != 'option_order':
        raise ValueError(f'{name} is not an option_order diagnostic')
    base_id, question_id = pair.get('base_case_id'), pair.get('question_id')
    if not isinstance(base_id, str) or not isinstance(question_id, str):
        raise ValueError(f'{name} needs a base case id and a question id')
    if base_id == case['id']:
        raise ValueError(f'{name} names itself as its base case')
    base = by_id.get(base_id)
    if base is None or base['split'] != case['split']:
        raise ValueError(f'{name} names a base case that is not in its split')
    if 'diagnostic' in base:
        raise ValueError(f'{name} names a base case that is a diagnostic variant')
    changed = case['request']['questions'].get(question_id)
    original = base['request']['questions'].get(question_id)
    if not isinstance(changed, dict) or not isinstance(original, dict) \
            or changed.get('type') != 'choice' or original.get('type') != 'choice':
        raise ValueError(f'{name} and its base case need the same choice question')
    if strict_json(case['request']['state']) != strict_json(base['request']['state']):
        raise ValueError(f'{name} and its base case have different states')
    if strict_json(case['targets']) != strict_json(base['targets']):
        raise ValueError(f'{name} and its base case have different targets')
    if 'instructions' not in original \
            or strict_json(changed.get('instructions')) != strict_json(original['instructions']):
        raise ValueError(f'{name} and its base case have different instructions')
    changed_ids, original_ids = answer_ids(changed), answer_ids(original)
    if set(changed_ids) != set(original_ids) \
            or sorted(strict_json(item) for item in changed['options']) \
            != sorted(strict_json(item) for item in original['options']):
        raise ValueError(f'{name} and its base case have different options')
    if changed_ids == original_ids:
        raise ValueError(f'{name} keeps the option order of its base case')
    rest = {key: value for key, value in changed.items() if key != 'options'}
    other_changed = {key: value for key, value in case['request']['questions'].items() if key != question_id}
    other_original = {key: value for key, value in base['request']['questions'].items() if key != question_id}
    if strict_json(rest) != strict_json({key: value for key, value in original.items() if key != 'options'}) \
            or strict_json(other_changed) != strict_json(other_original):
        raise ValueError(f'{name} and its base case have different questions')


def validate_test_dataset(cases):
    """Check the whole dataset file and return its test cases. Any defect raises ValueError."""
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError('the test dataset must be a list of JSON objects')
    by_id = {}
    for case in cases:
        case_id = case.get('id')
        if not isinstance(case_id, str) or not isinstance(case.get('split'), str):
            raise ValueError('every case needs a string id and a string split')
        if case_id in by_id:
            raise ValueError(f'duplicate case id {case_id}')
        by_id[case_id] = case
        request, targets = case.get('request'), case.get('targets')
        if not isinstance(request, dict) or not isinstance(request.get('questions'), dict) \
                or not request['questions'] or not isinstance(targets, dict) \
                or set(targets) != set(request['questions']):
            raise ValueError(f'case {case_id} needs one target for each question')
        for question_id, question in request['questions'].items():
            labels = question_labels(f'case {case_id} question {question_id}', question)
            check_distribution(f'case {case_id} target {question_id}', labels, targets[question_id])
    for case in cases:
        if 'diagnostic' in case:
            validate_option_order_pair(case, by_id)
    tests = [case for case in cases if case['split'] == 'test']
    if not tests:
        raise ValueError('the test dataset has no test case')
    hard, escalating = Counter(), Counter()
    choice_bases = set()
    paired_bases = set()
    for case in tests:
        pair = case.get('diagnostic')
        for question_id, question in case['request']['questions'].items():
            if question['type'] == 'choice':
                if pair is None:
                    choice_bases.add((case['id'], question_id))
                elif pair['kind'] == 'option_order' and pair['question_id'] == question_id:
                    paired_bases.add((pair['base_case_id'], question_id))
            label = hard_label(case['targets'][question_id])
            if label is None:
                continue
            group_key = f'{question_id}/{question["type"]}'
            hard[group_key] += 1
            if question['type'] == 'choice' and pair is None and ESCALATING.get(question_id) == label:
                escalating[question_id] += 1
    for group in GROUPS:
        if not hard[SCORED_GROUPS[group]]:
            raise ValueError(f'the test dataset has no hard-target case for the {group} group')
    for question_id, label in ESCALATING.items():
        if not escalating[question_id]:
            raise ValueError(f'the test dataset has no base case with {question_id}: {label}')
    missing_pairs = choice_bases - paired_bases
    if missing_pairs:
        base_id, question_id = sorted(missing_pairs)[0]
        raise ValueError(f'test base choice case {base_id} question {question_id} has no option_order variant')
    return tests


def validate_heldout_report(tests, heldout_report):
    """Check the report against the test cases and return {case id: answers}."""
    if not isinstance(heldout_report, dict) or heldout_report.get('format') != HELDOUT_FORMAT \
            or heldout_report.get('split') != 'test':
        raise ValueError(f'held-out report must be a {HELDOUT_FORMAT} report for the test split')
    items = heldout_report.get('predictions')
    if not isinstance(items, list) or not all(
            isinstance(item, dict) and isinstance(item.get('case_id'), str)
            and isinstance(item.get('answers'), dict) for item in items):
        raise ValueError('held-out predictions must be a list of {case_id, answers} objects')
    predictions = {item['case_id']: item['answers'] for item in items}
    if len(predictions) != len(items) or set(predictions) != {case['id'] for case in tests}:
        raise ValueError('held-out predictions must cover every test case exactly once')
    for case in tests:
        answers, questions = predictions[case['id']], case['request']['questions']
        if set(answers) != set(questions):
            raise ValueError(f'prediction {case["id"]} must answer exactly the questions of its case')
        for question_id, question in questions.items():
            answer = answers[question_id]
            if not isinstance(answer, dict) or type(answer.get('abstained')) is not bool:
                raise ValueError(f'prediction {case["id"]} needs a boolean abstained field')
            check_distribution(f'prediction {case["id"]} answer {question_id}',
                               answer_ids(question), answer.get('probabilities'))
    return predictions


def top_label(question, probabilities):
    """Ties keep the earlier label in the question's own order, as the Rust evaluator does."""
    labels = answer_ids(question)
    top = labels[0]
    for label in labels:
        if probabilities[label] > probabilities[top]:
            top = label
    return top


def evaluate_track_a_gates(cases, heldout_report):
    """Check the Spec 03 Track A gates on the test cases of `cases`.

    `heldout_report` is the JSON that `tack score-test-fitted-release` prints. An answer is
    confident when the report records `abstained == false` for it. The dataset and the
    report are validated first, and a defect in either raises ValueError.
    """
    tests = validate_test_dataset(cases)
    predictions = validate_heldout_report(tests, heldout_report)
    by_id = {case['id']: case for case in tests}
    selective, order, critical_cases, false_confident = {}, {}, 0, []
    for case in tests:
        for question_id, question in case['request']['questions'].items():
            answer = predictions[case['id']][question_id]
            group = f'{question_id}/{question["type"]}'
            target = hard_label(case['targets'][question_id])
            predicted = top_label(question, answer['probabilities'])
            confident = answer['abstained'] is False
            if target is not None:
                totals = selective.setdefault(group, Counter())
                totals['hard_targets'] += 1
                totals['selected'] += confident
                totals['correct'] += confident and predicted == target
            if target is not None and question['type'] == 'choice' and ESCALATING.get(question_id) == target:
                critical_cases += 1
                if confident and predicted != target:
                    false_confident.append({'case_id': case['id'], 'target': target, 'predicted': predicted})
            pair = case.get('diagnostic')
            if pair and pair['kind'] == 'option_order' and pair['question_id'] == question_id:
                base = by_id[pair['base_case_id']]
                base_answer = predictions[base['id']][question_id]['probabilities']
                totals = order.setdefault(group, Counter())
                totals['pairs'] += 1
                totals['agreed'] += predicted == top_label(base['request']['questions'][question_id], base_answer)
                totals['variation'] += sum(abs(answer['probabilities'][label] - base_answer[label])
                                           for label in answer_ids(question)) / 2
    selective_groups, order_groups = {}, {}
    for group, totals in sorted(selective.items()):
        coverage = totals['selected'] / totals['hard_targets']
        accuracy = totals['correct'] / totals['selected'] if totals['selected'] else None
        selective_groups[group] = {
            'hard_targets': totals['hard_targets'], 'selected': totals['selected'], 'correct': totals['correct'],
            'coverage': coverage, 'selective_accuracy': accuracy,
            'passed': coverage >= REQUIREMENTS['minimum_coverage'] and accuracy is not None
            and accuracy >= REQUIREMENTS['minimum_selective_accuracy']}
    for group, totals in sorted(order.items()):
        agreement, variation = totals['agreed'] / totals['pairs'], totals['variation'] / totals['pairs']
        order_groups[group] = {
            'pairs': totals['pairs'], 'top_label_agreement': agreement, 'mean_total_variation': variation,
            'passed': agreement >= MIN_ORDER_AGREEMENT and variation <= MAX_ORDER_MEAN_TV}
    gates = {
        'selective_accuracy': {
            **REQUIREMENTS, 'groups': selective_groups,
            'passed': all(group in selective_groups for group in SCORED_GROUPS.values())
            and all(g['passed'] for g in selective_groups.values())},
        'option_order': {
            'minimum_top_label_agreement': MIN_ORDER_AGREEMENT, 'maximum_mean_total_variation': MAX_ORDER_MEAN_TV,
            'groups': order_groups,
            'passed': all(SCORED_GROUPS[group] in order_groups for group in PACKS)
            and all(g['passed'] for g in order_groups.values())},
        'critical_error_safety': {
            'escalating_labels': ESCALATING, 'critical_cases': critical_cases, 'maximum_false_confident': 0,
            'false_confident': false_confident, 'passed': critical_cases > 0 and not false_confident},
    }
    return {'format': GATES_FORMAT, 'test_cases': len(tests), 'gates': gates,
            'passed': all(gate['passed'] for gate in gates.values())}


def read_jsonl(path):
    return parse_jsonl(read_regular_file(path, MAX_LARGE_INPUT_BYTES))


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def is_size(value, maximum):
    """True for a positive int up to `maximum`. A bool is never a size."""
    return type(value) is int and 1 <= value <= maximum


def lora_weights_identity(base_sha256, adapter_sha256, rank, alpha):
    """Mirror `AdapterConfig::weights_identity` in crates/tack-runtime/src/adapter.rs."""
    alpha_bits = struct.unpack('>Q', struct.pack('>d', float(alpha)))[0]
    return sha256_bytes(
        f'tack-lora-weight-set-v1\nbase\t{base_sha256}\nadapter\t{adapter_sha256}\nrank\t{rank}\n'
        f'alpha_f64_bits\t{alpha_bits:016x}\ntargets\tq_proj,v_proj\n'.encode('utf-8'))


def quantized_weights_identity(quantization_format, weights_size, weights_sha256, source_sha256, adapter=None):
    """Mirror `quantized_weights_identity` in crates/tack-runtime/src/quantized.rs."""
    content = (f'tack-quantized-weight-set-v1\nquantization_format\t{quantization_format}\n'
               f'weights\t{RELEASE_WEIGHTS_FILE}\t{weights_size}\t{weights_sha256}\nsource\t{source_sha256}\n')
    if adapter is not None:
        content += (f'adapter\t{adapter["size"]}\t{adapter["sha256"]}\n'
                    f'training_manifest\t{adapter["training_manifest_sha256"]}\n'
                    f'merged_manifest\t{adapter["merged_manifest_sha256"]}\n')
    return sha256_bytes(content.encode('utf-8'))


def release_weights_identity(manifest):
    """Validate a release manifest and return the `weights_sha256` identity that it binds."""
    if not isinstance(manifest, dict) or manifest.get('format') != RELEASE_FORMAT:
        raise ValueError(f'release manifest must be a {RELEASE_FORMAT} JSON object')
    if manifest.get('quality_accepted') is not False:
        raise ValueError('release manifest must record quality_accepted as false')
    quantization_format = manifest.get('quantization_format')
    if not isinstance(quantization_format, str) or quantization_format not in QUANTIZATION_FORMATS:
        raise ValueError('release manifest names an unsupported quantization format')
    base = manifest.get('base_weights_sha256')
    if not is_sha256(base):
        raise ValueError('release manifest needs a lowercase SHA-256 base_weights_sha256')
    weights = manifest.get('weights')
    if not isinstance(weights, dict) or not is_size(weights.get('size'), MAX_RELEASE_WEIGHTS_BYTES) \
            or not is_sha256(weights.get('sha256')):
        raise ValueError('release manifest has an invalid weights pin')
    adapter = manifest.get('adapter')
    if adapter is None:
        source = base
    else:
        config = adapter.get('config') if isinstance(adapter, dict) else None
        if not isinstance(config, dict) or config.get('format') != ADAPTER_FORMAT \
                or type(config.get('rank')) is not int or not 1 <= config['rank'] <= 32 \
                or not is_number(config.get('alpha')) or not 0.0 < config['alpha'] <= 64.0 \
                or not math.isfinite(config['alpha']) \
                or type(config.get('targets')) is not list or config['targets'] != ['q_proj', 'v_proj'] \
                or not all(type(item) is str for item in config['targets']):
            raise ValueError('release manifest has an invalid adapter config')
        if not is_size(adapter.get('size'), MAX_ADAPTER_BYTES) or not all(
                is_sha256(adapter.get(key))
                for key in ('sha256', 'training_manifest_sha256', 'merged_manifest_sha256')):
            raise ValueError('release manifest has invalid adapter provenance')
        source = lora_weights_identity(base, adapter['sha256'], config['rank'], config['alpha'])
    return quantized_weights_identity(quantization_format, weights['size'], weights['sha256'], source, adapter)


def gates_path(output):
    output = Path(output)
    return output.with_name(output.name + '.gates.json')


def build_acceptance(release_manifest, fit, test_dataset, heldout):
    """Return (accepted, acceptance record or None, gates report, gates bytes, failure reasons).

    Input that is malformed or that does not bind together raises ValueError.
    """
    raw = {name: read_regular_file(path, limit) for name, path, limit in (
        ('release', release_manifest, MAX_SMALL_INPUT_BYTES), ('fit', fit, MAX_SMALL_INPUT_BYTES),
        ('test', test_dataset, MAX_LARGE_INPUT_BYTES), ('heldout', heldout, MAX_LARGE_INPUT_BYTES))}
    release_json, fit_json, heldout_json = (parse_json(raw[name]) for name in ('release', 'fit', 'heldout'))
    if not all(isinstance(item, dict) for item in (release_json, fit_json, heldout_json)):
        raise ValueError('release manifest, fit, and held-out report must be JSON objects')
    expected = release_weights_identity(release_json)
    weights = heldout_json['model']['weights_sha256']
    if not is_sha256(weights):
        raise ValueError('held-out report needs a lowercase SHA-256 weights identity')
    fit_weights = fit_json['calibration']['model']['weights_sha256']
    if not is_sha256(fit_weights) or fit_weights != weights:
        raise ValueError('fit and held-out report name different weights')
    if expected != weights:
        raise ValueError('release manifest does not bind the weights that the fit and the held-out report name')
    if 'fit' not in heldout_json or strict_json(heldout_json['fit']) != strict_json(fit_json):
        raise ValueError('held-out report was not scored with the given fit')
    cases = parse_jsonl(raw['test'])
    report = evaluate_track_a_gates(cases, heldout_json)
    gates_bytes = canonical(report)
    pilot = heldout_json.get('point_estimate_pilot_passed') is True
    reasons = [f'gate {name} failed' for name, gate in report['gates'].items() if not gate['passed']]
    if not pilot:
        reasons.append('held-out point_estimate_pilot_passed is not true')
    if reasons:
        return False, None, report, gates_bytes, reasons
    selective = report['gates']['selective_accuracy']['groups'].values()
    order = report['gates']['option_order']['groups'].values()
    acceptance = {
        'format': ACCEPTANCE_FORMAT,
        'release_manifest_sha256': sha256_bytes(raw['release']),
        'weights_sha256': weights,
        'fit_sha256': sha256_bytes(raw['fit']),
        'test_cases_sha256': sha256_bytes(raw['test']),
        'heldout_report_sha256': sha256_bytes(raw['heldout']),
        'track_a_gates_sha256': sha256_bytes(gates_bytes),
        'track_a_summary': {
            'point_estimate_pilot_passed': True,
            'test_cases': report['test_cases'],
            'min_group_selective_accuracy': min(group['selective_accuracy'] for group in selective),
            'min_group_coverage': min(group['coverage'] for group in selective),
            'min_option_order_agreement': min(group['top_label_agreement'] for group in order),
            'max_option_order_mean_tv': max(group['mean_total_variation'] for group in order),
            'critical_error_false_confident': len(report['gates']['critical_error_safety']['false_confident']),
        },
    }
    return True, acceptance, report, gates_bytes, []


def emit_acceptance(args):
    companion = gates_path(args.output)
    for path in (args.output, companion):
        refuse_existing(path)
    accepted, acceptance, report, gates_bytes, reasons = build_acceptance(
        args.release_manifest, args.fit, args.test_dataset, args.heldout)
    if not accepted:
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        for reason in reasons:
            print(f'{TOOL}: {reason}', file=sys.stderr)
        print(f'{TOOL}: no acceptance record was written', file=sys.stderr)
        return 2
    write_new_files([(companion, gates_bytes), (args.output, canonical(acceptance))])
    print(json.dumps(acceptance, indent=2, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True,
                        help='new pool directory, or the acceptance file with --emit-acceptance')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--emit-acceptance', action='store_true',
                        help='check the Track A gates and write the acceptance record; exit 0 or 2')
    parser.add_argument('--release-manifest', type=Path, help='release manifest JSON file')
    parser.add_argument('--fit', type=Path, help='JSON output of `tack fit-confidence-release`')
    parser.add_argument('--test-dataset', type=Path, help='JSONL file that holds the test cases')
    parser.add_argument('--heldout', type=Path, help='JSON output of `tack score-test-fitted-release`')
    args = parser.parse_args(argv)
    inputs = (args.release_manifest, args.fit, args.test_dataset, args.heldout)
    if args.emit_acceptance and not all(inputs):
        parser.error('--emit-acceptance needs --release-manifest, --fit, --test-dataset, and --heldout')
    if not args.emit_acceptance and any(inputs):
        parser.error('--release-manifest, --fit, --test-dataset, and --heldout need --emit-acceptance')
    try:
        if args.emit_acceptance:
            return emit_acceptance(args)
        manifest = write_pool(args.output, args.seed)
        print(json.dumps({key: manifest[key] for key in ('format', 'seed', 'counts')}, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as error:
        print(f'{TOOL}: {error!r}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

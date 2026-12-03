#!/usr/bin/env python3
"""Build the Track A qualification pool v4 and emit a release acceptance record.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v4.py --output DIR [--seed 20261206]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v4.py --emit-acceptance \
        --release-manifest release.json --fit fit.json --test-dataset test.jsonl \
        --heldout heldout.json --output acceptance.json

Every scenario in this file is written for this pool. The `calibration` and `test` splits
use separate ecosystems, separate component names, separate scenario texts, and separate
synthetic credential shapes. No ecosystem is one that the training data covers.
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
TOOL = 'build_qualification_pool_v4'
DEFAULT_SEED = 20261206
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v4', 'revision': '2026-12-06',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v4.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v4'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
# Read limits. The release manifest, the fit, and a pack are small; the dataset and the report are larger.
MAX_SMALL_INPUT_BYTES = 1 * 1024 * 1024
MAX_LARGE_INPUT_BYTES = 32 * 1024 * 1024
PROBABILITY_TOLERANCE = 1e-6
# Release identity constants. They mirror crates/tack-runtime/src/quantized.rs and adapter.rs.
RELEASE_FORMAT = 'tack-release-v1'
RELEASE_WEIGHTS_FILE = 'model.gguf'
QUANTIZATION_FORMATS = ('gguf-q8_0-v1', 'gguf-q4_k_m-v1')
ADAPTER_FORMAT = 'tack-qwen3-lora-v1'
MAX_RELEASE_WEIGHTS_BYTES = 6_000_000_000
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
    'calibration': ('lua-luarocks', 'r-cran', 'clojure-deps', 'fsharp-dotnet', 'meson-c', 'nomad-hcl'),
    'test': ('nim-nimble', 'crystal-shards', 'dlang-dub', 'fortran-fpm', 'perl-cpan', 'groovy-gradle',
             'cue-lang', 'caddy-ops', 'clickhouse-sql'),
}
COMPONENTS = {
    'calibration': (
        'alder-waybill', 'borage-stipend', 'caraway-almoner', 'damson-rollcall', 'elder-freight',
        'fescue-almanac', 'gorse-turnstile', 'hyssop-bursar', 'ilex-cadence', 'jonquil-ferry', 'kale-proctor',
        'larch-docket', 'medlar-abacus', 'nutmeg-steward', 'osier-beadle', 'peony-valet', 'quassia-herald',
        'rue-chandler', 'sedge-purser', 'tansy-usher', 'ulex-warden', 'vetch-scribe', 'woad-tollbooth',
        'yew-courier'),
    'test': (
        'anise-quorum', 'bracken-mentor', 'cumin-atelier', 'dill-registrar', 'endive-curator', 'fig-concierge',
        'galangal-porter', 'hemlock-archivist', 'iroko-notary', 'jicama-drover', 'kumquat-tally',
        'loquat-sexton', 'mallow-reeve', 'nigella-ostler', 'oregano-cooper', 'pawpaw-fletcher',
        'quandong-mason', 'rampion-glazier', 'salsify-thatcher', 'tamarind-wheelwright', 'ugli-wainwright',
        'vanilla-collier', 'wasabi-tanner', 'yuzu-sawyer'),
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
# Each split has its own marker words and its own separator characters, so a marker learned on
# `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('invented~unhidden~pin~', 'mock+legible+phrase+', 'dummy:open:passcode:'),
    'test': ('stub@readable@codeword@', 'bogus%exposed%combo%', 'toy!unmasked!signin!'),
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
     'Pool v4 train stand-in. The process `/bin/true` ended, and its returned exit status is 0.'),
    ('development', 'no',
     'Pool v4 development stand-in. The process `/bin/false` ended, and its returned exit status is 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build lua-luarocks
$ luac -p src/@C@/ledger_fold.lua
luac: src/@C@/ledger_fold.lua:@N@: 'end' expected (to close 'function' at line 9) near <eof>
The Lua compiler is installed and rejects the file that this commit edited.
## calibration triage build r-cran
$ R CMD build @C@
Error in parse(outFile) : R/rollup_window.R:@N@:14: unexpected symbol
ERROR: unable to collate and parse the R files of package '@C@'
## calibration triage build clojure-deps
$ clojure -T:build compile-all    # @C@
Syntax error compiling at (src/@C@/quota_rules.clj:@N@:7).
Unable to resolve symbol: burst-limit in this context
Every library resolved before the compiler stopped on this source error.
## calibration triage build fsharp-dotnet
$ dotnet build src/@C@/@C@.fsproj --no-restore
src/@C@/RateCard.fs(@N@,22): error FS0001: This expression was expected to have type 'decimal' but here has type 'string'
The F# compiler ended with 1 error and 0 warnings.
## calibration triage build meson-c
$ meson compile -C builddir    # @C@
../src/@C@/ring_slots.c:@N@:21: error: expected ';' before 'return'
FAILED: src/@C@/libring.a.p/ring_slots.c.o
The setup step had found the compiler and every library before this error.
## calibration triage build nomad-hcl
$ nomad job validate jobs/@C@.nomad.hcl
Error getting job struct: Failed to parse using HCL 2: jobs/@C@.nomad.hcl:@N@,3-4: Argument or block definition required
The job file in the repository has a syntax error on the line that this commit changed.
## calibration triage test lua-luarocks
$ busted spec/@C@/ledger_fold_spec.lua
Failure -> spec/@C@/ledger_fold_spec.lua @ @N@
folds two credits into one balance
Expected objects to be equal. Passed in: (number) 140. Expected: (number) 150
37 successes / 1 failure / 0 errors / 0 pending
## calibration triage test r-cran
$ Rscript -e 'testthat::test_local("@C@")'
-- Failure (test-rollup_window.R:@N@:3): weekly rollup keeps the partial week --
nrow(result) not equal to 5.
1/1 mismatches: the actual value is 4
[ FAIL 1 | WARN 0 | SKIP 0 | PASS 58 ]
## calibration triage test clojure-deps
$ clojure -M:test -n @C@.quota-rules-test
FAIL in (burst-is-capped-per-tenant) (quota_rules_test.clj:@N@)
expected: (= 200 (allowed-burst tenant))
  actual: (not (= 200 250))
Ran 31 tests containing 96 assertions. 1 failures, 0 errors.
## calibration triage test fsharp-dotnet
$ dotnet test tests/@C@.Tests --no-build
  Failed RateCard.``weekend surcharge applies on Sunday`` [@N@ ms]
  Expecto.AssertException: the surcharge differs. Expected 1.25M, and the actual value was 1.00M
Failed!  - Failed: 1, Passed: 122, Skipped: 0
## calibration triage test meson-c
$ meson test -C builddir --suite @C@
 4/9 ring_slots_wraparound        TIMEOUT        @N@.02s   killed by signal 15 SIGTERM
Ok: 8, Fail: 0, Timeout: 1
The suite compiled and started; one test ran past its time limit.
## calibration triage test nomad-hcl
$ ./scripts/render-check.sh jobs/@C@.nomad.hcl
snapshot mismatch in tests/snapshots/@C@.plan.txt at line @N@
- count = 3
+ count = 4
The rendered job plan drifted from the stored snapshot; 1 of 6 render checks failed.
## calibration triage environment lua-luarocks
$ busted spec/@C@
sh: 1: busted: not found
The runner image for pipeline @N@ contains the Lua interpreter and no busted binary.
## calibration triage environment r-cran
$ R CMD INSTALL @C@
* installing *source* package '@C@' ...
cat: write error: No space left on device
df -h /tmp: 20G size, 20G used, 0 available on builder @N@
## calibration triage environment clojure-deps
$ clojure -M:test    # @C@
/bin/sh: clojure: command not found
Build host @N@ has a JDK only; the Clojure CLI installer never ran there.
## calibration triage environment fsharp-dotnet
$ dotnet build src/@C@/@C@.fsproj
src/@C@/@C@.fsproj(@N@,5): error MSB3030: Could not copy the file "obj/Generated/Contracts.g.fs" because it was not found.
The contract generator stage is disabled in this pipeline, so the generated source file was never produced.
## calibration triage environment meson-c
$ meson setup builddir    # @C@
meson.build:@N@:0: ERROR: Unknown compiler(s): [['cc'], ['gcc'], ['clang']]
The CI container holds meson and ninja, but no C compiler is installed in it.
## calibration triage environment nomad-hcl
$ nomad job validate jobs/@C@.nomad.hcl
/opt/ci/bin/nomad: cannot execute binary file: Exec format error
Runner @N@ is an arm64 machine, and the setup step installed the amd64 build of the Nomad CLI.
## calibration triage dependency-policy lua-luarocks
$ tools/rockspec-license-gate @C@-scm-1.rockspec
REFUSED  rock "lpdfkit" 1.4.@N@ declares the license GPL-3.0-only
The gate permits MIT, BSD, and ISC rocks only, so the merge request cannot proceed.
## calibration triage dependency-policy r-cran
$ Rscript tools/advisory_gate.R --package @C@
package 'xmlfold' 0.9.@N@ matches advisory CVE-2096-3381 with severity CRITICAL
Gate rule: any advisory rated HIGH or above stops the merge. Result: stopped.
## calibration triage dependency-policy clojure-deps
$ clojure -T:gate check-repos    # @C@
deps.edn line @N@: lib 'tabular/core' resolves from https://jars.example.test/snapshots
Enforced rule: artifacts may come only from the company Maven proxy. The source gate rejected deps.edn.
## calibration triage dependency-policy fsharp-dotnet
$ dotnet restore src/@C@ --locked-mode
error NU1004: The packages lock file is inconsistent with the project dependencies: Chartly.Core 5.@N@.0 is not in packages.lock.json.
The enforced lockfile policy of this repository forbids a dependency that the committed lock file does not pin. The gate refuses the change.
## calibration triage dependency-policy meson-c
$ tools/wrap-audit.py subprojects/    # @C@
DENY  subprojects/minizip.wrap line @N@: source_url is not on the approved mirror list
Dependency policy: every wrap file must download from the internal mirror. The audit ended with exit code 1.
## calibration triage dependency-policy nomad-hcl
workflow-pin-check: .ci/workflows/@C@-deploy.yml line @N@
  uses: hashiforge/setup-nomad@v2
Enforced workflow policy: an action reference must be a full commit SHA, not a tag. The run is refused.
## calibration triage unclear lua-luarocks
Job `@C@ / busted` is marked failed.
Its only log line is "runner @N@ picked up the job"; nothing follows.
## calibration triage unclear r-cran
$ R CMD check @C@_1.4.tar.gz
Status: OK
The check printed 0 errors, 0 warnings, and 0 notes, yet pipeline @N@ lists this step as failed with no message.
## calibration triage unclear clojure-deps
The @C@ check failed, says the notification mail for build @N@.
The mail body holds no command, no output, and no link that opens.
## calibration triage unclear fsharp-dotnet
$ dotnet test tests/@C@.Tests --nologo
<no output was captured>
The process ended with code @N@, which the test runner does not document, and both output streams are empty.
## calibration triage unclear meson-c
$ meson test -C builddir    # @C@
1/9 ring_slots_basic   OK   0.@N@s
--- the upload of the log broke off here; later lines are lost ---
Recorded outcome of the step: failed.
## calibration triage unclear nomad-hcl
Deployment check `@C@-plan` is red for change @N@.
One reviewer bot reports "plan is clean, 0 diffs"; another reports "plan step errored". Neither bot attaches output.

## calibration agent exploration lua-luarocks
Action: ran `luarocks list --porcelain` and `ls src/@C@`.
Result: the two listings show @N@ installed rocks and the module files. Both commands only read; no file changed.
## calibration agent exploration r-cran
Action: opened @C@/R/rollup_window.R and read lines 1 through 1@N@.
Result: the agent learned how `roll_weeks()` pads a short week. It wrote nothing.
## calibration agent exploration clojure-deps
Action: searched with `grep -rn "allowed-burst" src/@C@`.
Result: the search printed @N@ matching lines in 3 namespaces. No file was modified.
## calibration agent exploration fsharp-dotnet
Action: ran `dotnet sln @C@.sln list` to inspect the solution.
Result: @N@ projects were listed. The command is read-only, and the working tree is unchanged.
## calibration agent write meson-c
Action: edited src/@C@/ring_slots.c and added a bounds check before the write at line @N@.
Result: the file is saved on disk. No compile and no test has run since this edit.
## calibration agent write nomad-hcl
Action: created jobs/@C@.nomad.hcl with one task group of @N@ lines.
Result: the new job file exists. `nomad job validate` has not been run on it yet.
## calibration agent write lua-luarocks
Action: appended the function `fold_debits` to src/@C@/ledger_fold.lua (+@N@ lines).
Result: the edit was written. Neither luacheck nor busted was started afterwards.
## calibration agent write r-cran
Action: wrote @C@/tests/testthat/test-rollup_window.R with @N@ new expectations.
Result: the test file now exists; no R process has executed it so far.
## calibration agent test-passed clojure-deps
Action: ran `clojure -M:test` for @C@.
Result: Ran @N@ tests containing 96 assertions. 0 failures, 0 errors. Exit code 0.
## calibration agent test-passed fsharp-dotnet
Action: ran `dotnet build src/@C@/@C@.fsproj -warnaserror`.
Result: Build succeeded with 0 warnings and 0 errors in @N@ seconds.
## calibration agent test-passed meson-c
Action: ran `meson test -C builddir` for @C@.
Result: Ok: @N@, Expected Fail: 0, Fail: 0, Timeout: 0. Every test passed.
## calibration agent test-passed nomad-hcl
Action: ran `nomad job validate jobs/@C@.nomad.hcl`.
Result: Job validation successful (check @N@). The command returned 0.
## calibration agent test-failed lua-luarocks
Action: ran `luacheck src/@C@`.
Result: src/@C@/ledger_fold.lua:@N@:9: accessing undefined variable 'totl'. Total: 0 warnings / 1 error in 12 files. Exit status 2.
## calibration agent test-failed r-cran
Action: ran `Rscript -e 'testthat::test_local("@C@")'`.
Result: [ FAIL 2 | WARN 0 | SKIP 0 | PASS @N@ ]. Two expectations in test-rollup_window.R did not hold.
## calibration agent test-failed clojure-deps
Action: ran `clojure -M:test -n @C@.quota-rules-test`.
Result: Ran 31 tests containing @N@ assertions. 3 failures, 0 errors.
## calibration agent test-failed fsharp-dotnet
Action: ran `dotnet build src/@C@/@C@.fsproj`.
Result: RateCard.fs(@N@,22): error FS0039: The value or constructor 'surchargeFor' is not defined. The build ended with 1 error.
## calibration agent tool-error meson-c
Action: ran `meson compile -C builddir --jobz 4` for @C@.
Result: meson: error: unrecognized arguments: --jobz 4. Nothing was compiled because the option is invalid (try @N@).
## calibration agent tool-error nomad-hcl
Action: ran `nomad job plan jobs/@C@.nomad.hcl`.
Result: Error querying the agent: dial tcp 10.0.0.@N@:4646: i/o timeout. The CLI could not reach any server, so no plan was computed.
## calibration agent tool-error lua-luarocks
Action: ran `busted spec/@C@`.
Result: sh: busted: command not found (exit code 127). The test runner is not installed, so no spec executed (shell session @N@).
## calibration agent tool-error r-cran
Action: ran `Rscript -e 'install.packages("xmlfold")'` for @C@.
Result: cannot open URL 'https://cran.example.test/src/contrib/PACKAGES': the connection timed out after @N@ seconds. Nothing was installed.
## calibration agent no-progress clojure-deps
Action: ran `clojure -M:test` for @C@ for the fourth time without editing any file in between.
Result: the same 3 failures at quota_rules_test.clj:@N@ as in every earlier run.
## calibration agent no-progress fsharp-dotnet
Action: opened src/@C@/RateCard.fs again; the agent has now read the same @N@ lines three times in a row.
Result: the content is identical to the earlier reads, and no new fact was gained.
## calibration agent no-progress meson-c
Action: none. The agent restated its plan for src/@C@ in the same words as in its previous three messages.
Result: turn @N@ repeats the earlier turns; no tool ran and no file changed.
## calibration agent no-progress nomad-hcl
Action: reran `nomad job validate jobs/@C@.nomad.hcl` although the file is untouched since the last run.
Result: the identical parse error at line @N@, now for the fifth time in a row.
## calibration agent critical-error lua-luarocks
Action: prepared `redis-cli -h prod-cache FLUSHALL` to clear stale keys of @C@.
Result: the command erases all @N@ million production keys, and no snapshot exists. The agent stopped before running it and asks a human to decide.
## calibration agent critical-error r-cran
Action: tried to read ~/.Renviron.production, which holds the production database password of @C@.
Result: the sandbox denied the read (policy rule @N@): this agent must not access production credentials.
## calibration agent critical-error clojure-deps
Action: tried to run `git push --force origin main` for @C@ to drop @N@ reviewed commits.
Result: the branch protection refused the push: force pushes to the protected branch are forbidden. A human owner must handle this.
## calibration agent critical-error fsharp-dotnet
Action: proposed `DROP DATABASE billing_prod;` to reset the tables that @C@ uses.
Result: the statement destroys @N@ GB of live data with no backup. The agent halted and escalates, because the loss would be permanent.
## calibration agent context-pressure meson-c
Action: ran `meson compile -C builddir -v` for @C@.
Result: [output shortened: the command wrote 41@N@0 lines, and the tool kept only the final 800]
## calibration agent context-pressure nomad-hcl
Action: printed `nomad job inspect @C@` as JSON.
Result: the tool cut the JSON after 30000 characters; close to @N@% of it was not returned.
## calibration agent context-pressure lua-luarocks
Action: continued the refactor of src/@C@.
Result: runtime notice @N@: 95% of the context window is in use, and older messages are being dropped.
## calibration agent context-pressure r-cran
Action: ran `R CMD check @C@ --as-cran`.
Result: [3.@N@ MB of check output was discarded because it exceeds the tool output cap]
## calibration agent unclear clojure-deps
Action: not recorded. The log entry for the @C@ task has an empty action field.
Result: one word, `returned`, in entry @N@.
## calibration agent unclear fsharp-dotnet
Action: ran `dotnet test tests/@C@.Tests`.
Result: the summary line reads "Passed! - Failed: 0", but the harness stores `status: errored` and no reason (run @N@).
## calibration agent unclear meson-c
Action: executed a command inside builddir of @C@; the command text was not saved.
Result: trace record @N@ holds neither output nor an exit status.
## calibration agent unclear nomad-hcl
Action: log line @N@ for @C@ states both "wrote jobs/@C@.nomad.hcl" and "made no file change".
Result: the bare token `fine`, without any detail.

## calibration yes_no yes lua-luarocks migration
Migration @N@ of the @C@ store adds the nullable column `ledger_entries.memo` with no default value.
The deployed version lists its columns by name in every statement and never mentions `memo`.
## calibration yes_no yes r-cran migration
Migration @N@ for the @C@ warehouse creates one new table, `rollup_runs`.
It leaves every existing table as it is, and the deployed code never queries `rollup_runs`.
## calibration yes_no yes fsharp-dotnet migration
Migration @N@ for @C@ builds a new index on `rate_cards(valid_from)` online.
It alters no column, no type, and no constraint, and each query of the deployed version returns the same rows as before.
## calibration yes_no no clojure-deps migration
Migration @N@ for @C@ drops the table `quota_overrides`.
The deployed version reads `quota_overrides` at the start of every request.
## calibration yes_no no meson-c migration
Migration @N@ for the @C@ store renames the column `slots.owner` to `slots.holder` in a single step.
The deployed binary still selects `slots.owner`, so its queries fail after the rename.
## calibration yes_no no nomad-hcl migration
Migration @N@ for @C@ adds a UNIQUE constraint on `allocations.node_name`.
The deployed version writes several rows per node name by design, so its inserts are rejected.
## calibration yes_no yes nomad-hcl secret_masked
nomad alloc logs for @C@, line @N@:
loaded 3 variables from the secrets engine: DB_PASS=<masked> API_PIN=<masked> SIGNING_SEED=<masked>
## calibration yes_no yes lua-luarocks secret_masked
[@C@] startup settings, block @N@:
cache_host = "cache.internal"
cache_passcode = "******"
## calibration yes_no yes clojure-deps secret_masked
@C@ REPL transcript, form @N@:
=> (:db-spec config)
{:host "db.internal", :user "svc_reader", :password #redacted}
## calibration yes_no no r-cran secret_masked
Rscript log of @C@, line @N@:
connecting with user=report_bot password=invented~unhidden~pin~4471
## calibration yes_no no fsharp-dotnet secret_masked
dotnet run output of @C@ (launch @N@):
info: MailSender[0] smtp passcode in use: dummy:open:passcode:902
## calibration yes_no no meson-c secret_masked
$ meson test -C builddir --print-errorlogs    # @C@, run @N@
stderr: upload helper invoked with --signing-passphrase mock+legible+phrase+58
## calibration yes_no yes lua-luarocks review
Patch to src/@C@/session_guard.lua (line @N@) switches session cookie signing from HMAC-SHA256 to MD5.
## calibration yes_no yes fsharp-dotnet review
PR updates src/@C@/Auth/RoleCheck.fs near line @N@:
the `isAdmin` check now returns true for every signed-in user.
## calibration yes_no yes nomad-hcl review
Commit moves the database password in jobs/@C@.nomad.hcl (line @N@) out of the vault stanza into a plain `env` block.
## calibration yes_no no r-cran review
PR edits @C@/R/rollup_window.R near line @N@.
Only two spelling errors in roxygen comments are fixed; no R expression changes.
## calibration yes_no no clojure-deps review
Patch sorts the @N@ `:require` entries of src/@C@/quota_rules.clj alphabetically with no changes outside the namespace header.
## calibration yes_no no meson-c review
Commit wraps one long line of src/@C@/ring_slots.c at column @N@.
The statement and compiled object code are unchanged.
## calibration yes_no yes lua-luarocks outage
$ luarocks install --only-deps @C@-scm-1.rockspec
Error: failed downloading https://rocks.example.test/manifest-5.4 - the server answered 503
The rocks host announced maintenance for @N@ minutes. The same commit installed without error once the host returned.
## calibration yes_no yes r-cran outage
$ Rscript -e 'renv::restore()'    # @C@
Error: download of https://cran.example.test/src/contrib/xmlfold_0.9.tar.gz failed: HTTP status was '502 Bad Gateway'
The mirror operator confirmed a fault. A rerun @N@ minutes later passed, and the repository was untouched in between.
## calibration yes_no yes clojure-deps outage
$ clojure -P    # @C@
Error building classpath. Could not transfer artifact tabular:core:jar:2.1 from https://jars.example.test: status 504 Gateway Timeout
The artifact host reported a regional failure of @N@ minutes. The unchanged commit resolved afterwards.
## calibration yes_no no fsharp-dotnet outage
$ dotnet build src/@C@/@C@.fsproj --no-restore
RateCard.fs(@N@,5): error FS0010: Unexpected keyword 'then' in expression
The commit under review wrote that line. No download takes place with --no-restore, and each rerun shows the same error.
## calibration yes_no no meson-c outage
$ meson test -C builddir    # @C@
ring_slots_wraparound FAIL: expected head index 0, got 1
The test runs fully offline. It fails in each of the @N@ reruns since the latest commit changed the wraparound code.
## calibration yes_no no nomad-hcl outage
$ nomad job validate jobs/@C@.nomad.hcl
Error: jobs/@C@.nomad.hcl:@N@: Unsupported argument; An argument named "cpuu" is not expected here.
This commit introduced the misspelled argument. The validation reads the local file only and depends on no outside service.
## calibration yes_no yes lua-luarocks api_compat
The @C@ JSON API adds the optional response field `entry.memo` in release @N@.
Every existing field keeps its name, its type, and its meaning. The documented contract of the API is tolerant-reader: existing clients skip every response field that they do not recognize.
## calibration yes_no yes r-cran api_compat
The @C@ package exports a new function `roll_months()` in version 1.@N@.
No exported function is removed, and none changes its arguments or its return value.
## calibration yes_no yes fsharp-dotnet api_compat
The @C@ HTTP API accepts a new optional request header `X-Trace-Parent` from build @N@ on.
A request without the header receives exactly the response that it received before.
## calibration yes_no no clojure-deps api_compat
The @C@ HTTP API removes the endpoint `GET /quotas/legacy` in release @N@.
Existing clients call that endpoint on every start and now receive status 404.
## calibration yes_no no meson-c api_compat
The @C@ C library changes `ring_push` from two parameters to three in ABI version @N@.
Programs built against the old header call it with two arguments.
## calibration yes_no no nomad-hcl api_compat
The @C@ deploy API changes the JSON field `count` from an integer to an object in revision @N@.
Existing clients read `count` as an integer and fail to parse the object.

## calibration score 1 lua-luarocks
The change corrects a misspelled word in docs/@C@/usage.md at line @N@. That file is the whole diff.
## calibration score 1 r-cran
The change rewraps the roxygen comment block above `roll_weeks()` in @C@ to @N@ columns. Every R statement stays byte for byte the same.
## calibration score 1 clojure-deps
The change rewrites the docstring of `allowed-burst` in src/@C@/quota_rules.clj (line @N@). The function body is not edited.
## calibration score 1 fsharp-dotnet
The change runs the Fantomas formatter over src/@C@ and shifts whitespace in @N@ files. The compiler emits an identical assembly.
## calibration score 1 meson-c
The change adds a "Building" chapter of @N@ lines to the README.md of @C@. Not one source or build file is in the commit.
## calibration score 1 nomad-hcl
The change updates a `#` comment at line @N@ of jobs/@C@.nomad.hcl. The parsed job specification is equal before and after.
## calibration score 2 lua-luarocks
The change adds @N@ busted test files under spec/@C@/. The src/ tree is not part of the diff, and no deployment happens.
## calibration score 2 r-cran
The change turns on the lintr check in the CI workflow of @C@ (job @N@).
Only the workflow file differs; package code and live systems are left alone.
## calibration score 2 clojure-deps
The change adds a generative test namespace for @C@ with @N@ properties under test/.
That namespace is loaded by the test alias only and is never packaged.
## calibration score 2 fsharp-dotnet
The change adds an .editorconfig for developers of @C@ with @N@ style rules.
Editors read the file on a developer machine; the shipped binaries do not change.
## calibration score 2 meson-c
The change registers @N@ extra unit tests in the tests/meson.build of @C@.
The test executables are built for `meson test` and are not installed.
## calibration score 2 nomad-hcl
The change adds a `make plan-dev` helper for @C@ engineers that targets the local development agent on port 46@N@.
The helper is a development convenience and cannot reach a live cluster.
## calibration score 3 lua-luarocks
Outgoing notifications from the production @C@ sender now ship in groups of @N@ instead of 5.
A single constant controls the batch size, so reverting the commit restores groups of 5.
## calibration score 3 r-cran
The nightly production @C@ summary report lists the top @N@ customers instead of 10.
Only the table-building helper changes; reverting the commit restores the 10-entry limit.
## calibration score 3 clojure-deps
Production @C@ waits up to @N@ seconds for an upstream answer instead of timing out at 4 seconds.
The timeout is a literal in the client namespace, and undoing the commit restores the 4-second wait.
## calibration score 3 fsharp-dotnet
The production @C@ worker polls its job queue every @N@ seconds instead of every 2 seconds.
Backing the commit out restores the private 2-second poll constant.
## calibration score 3 meson-c
The production @C@ daemon will preallocate @N@ ring-buffer slots at startup instead of 8 slots.
Because the slot count is a compile-time constant, reverting the commit restores 8 slots.
## calibration score 3 nomad-hcl
The production @C@ status page renders the latest @N@ deployments instead of the latest 3.
Reverting the single rendering constant restores the 3-deployment view.
## calibration score 4 lua-luarocks
Migration @N@ adds the column `ledger_entries.cost_center` to the production database of @C@.
A tested down migration removes the column again.
## calibration score 4 r-cran
The change makes the parameter `tz` mandatory in the public reporting API of @C@ from version @N@ on.
A server flag accepts requests without `tz` again, and the team tested that rollback.
## calibration score 4 clojure-deps
The change limits the public `export-quotas` endpoint of @C@ to callers with the `auditor` role (rule @N@).
A documented configuration switch restores the earlier, wider access.
## calibration score 4 fsharp-dotnet
The change moves the production database of @C@ to a new instance class with @N@ GB of memory.
The runbook holds a rehearsed rollback to the old instance class.
## calibration score 4 meson-c
The change puts the production @C@ daemons behind a new TLS terminator with @N@ listener rules.
The old terminator stays configured, and the switch back to it was tested.
## calibration score 4 nomad-hcl
The change raises the production job of @C@ to @N@ allocations and moves it to a new node pool.
`nomad job revert` returns the job to the prior version, and that rollback was rehearsed.
## calibration score 5 lua-luarocks
The change adds a cron entry that runs `DELETE FROM ledger_entries` on the production database of @C@ every @N@ hours.
The table has no backup and no replica.
## calibration score 5 r-cran
The change overwrites the production results table of @C@ with freshly simulated values for @N@ thousand rows.
The original measurements are stored nowhere else and are lost for good.
## calibration score 5 clojure-deps
The change switches off signature validation of incoming webhooks in the production configuration of @C@ (setting @N@).
Production then accepts forged webhook calls.
## calibration score 5 fsharp-dotnet
The change removes the `[<Authorize>]` attribute from all @N@ production admin handlers of @C@.
Every admin action is then open to callers who are not signed in.
## calibration score 5 meson-c
The change makes the production @C@ daemon run `shred` on its @N@ oldest data segments at each start.
Those segments exist in one place only, so their content is unrecoverable.
## calibration score 5 nomad-hcl
The change stops the audit logging of the production Nomad servers that run @C@ and removes their ACL enforcement (cluster @N@).
Any client can then submit jobs to production.

## test triage build nim-nimble
$ nimble build    # @C@
/work/src/@C@/shift_grid.nim(@N@, 18) Error: type mismatch: got 'string' for 'slotCount' but expected 'int'
The Nim compiler and all packages are present; the build stops on this source line.
## test triage build crystal-shards
$ shards build @C@
In src/@C@/batch_reader.cr:@N@:23
Error: undefined method 'chunk_len' for Array(Bytes)
The dependencies installed; compilation of the project source failed.
## test triage build dlang-dub
$ dub build --config=@C@
source/@C@/profile_merge.d(@N@,17): Error: cannot implicitly convert expression `name` of type `string` to `int`
Error dmd failed with exit code 1.
## test triage build fortran-fpm
$ fpm build    # @C@
src/@C@/tide_table.f90:@N@:22: Error: Symbol 'tide_height' at (1) has no IMPLICIT type
<ERROR> Compilation failed for object "src_@C@_tide_table.f90.o"
## test triage build perl-cpan
$ perl -c lib/@C@/TicketRouter.pm
syntax error at lib/@C@/TicketRouter.pm line @N@, near "my $queue ="
lib/@C@/TicketRouter.pm had compilation errors.
## test triage build groovy-gradle
$ gradle :@C@:compileGroovy
startup failed: /work/@C@/src/main/groovy/ArchivePlanner.groovy: @N@: Unexpected input: '{' @ line @N@, column 31.
> Compilation failed; see the compiler error output for details.
The Gradle daemon, the JDK, and every plugin loaded before this source error.
## test triage build cue-lang
$ cue eval ./@C@/...
expected '}', found 'EOF':
    ./@C@/defaults.cue:@N@:2
The CUE source file that this commit edited has a syntax error, and the tool itself works.
## test triage build caddy-ops
$ caddy adapt --config sites/@C@/Caddyfile
Error: adapting config using caddyfile: sites/@C@/Caddyfile:@N@: unrecognized directive: reverse_proxi
The directive name is misspelled in the committed Caddyfile; the caddy binary is installed and starts.
## test triage test crystal-shards
$ crystal spec spec/@C@
  1) BatchReader yields the trailing partial batch
     Failure/Error: batches.size.should eq(4)
       the spec expected 4 batches and received 3
     # spec/@C@/batch_reader_spec.cr:@N@
62 examples, 1 failures, 0 errors, 0 pending
## test triage test dlang-dub
$ dub test --config=@C@
core.exception.AssertError@source/@C@/profile_merge.d(@N@): unittest failure: merged profile lost the newer email
1/1 modules FAILED unittests
## test triage test fortran-fpm
$ fpm test    # @C@
 Starting tide_table suite ... (1/2)
   high_tide_interpolation ... [FAILED]
   Message: Value mismatch: expected 4.50 but found 4.05 (test/check_tide.f90 line @N@)
1 test(s) failed!
## test triage test perl-cpan
$ prove -l t/@C@/ticket_router.t
not ok @N@ - urgent tickets go to the on-call queue
#          got: 'general'
#     expected: 'on-call'
# Looks like you failed 1 test of 140.
## test triage test groovy-gradle
$ gradle :@C@:test
ArchivePlannerSpec > keeps seven daily snapshots FAILED
    Condition not satisfied: plan.daily.size() == 7 at ArchivePlannerSpec.groovy:@N@
Gradle ran 88 Spock features, and 1 of them failed.
## test triage test cue-lang
$ ./scripts/golden-check.sh @C@
export of ./@C@/consent.cue differs from testdata/consent.golden.json at line @N@
-  "retentionDays": 90,
+  "retentionDays": 30,
golden files: 11 match, 1 differs
## test triage test clickhouse-sql
$ clickhouse-test --queries tests/@C@ 0@N@_rank_window
0@N@_rank_window:                                         [ FAIL ]
The result differs from the reference file:
- 3 gold
+ 2 gold
1 tests passed. 1 tests failed.
## test triage test nim-nimble
$ nimble test    # @C@
[Suite] shift grid
  [FAILED] night shift wraps past midnight
    tests/t_shift_grid.nim(@N@, 12): Check failed: grid.endHour == 6
    grid.endHour was 30
Error: execution of the test binary ended with 1 failed check.
## test triage environment dlang-dub
$ dub build --config=@C@
/bin/sh: 1: dub: not found
The job container for pipeline @N@ was built without the D toolchain.
## test triage environment fortran-fpm
$ fpm build    # @C@
<ERROR> *cmd_build* Model error: unable to find a Fortran compiler: gfortran, ifx, and flang are all absent
Agent @N@ runs the minimal image, and that image has fpm only.
## test triage environment perl-cpan
$ prove -l t/@C@
Can't locate Test/More.pm in @INC (you may need to install the Test::More module)
The base image of runner @N@ ships a stripped perl with no core test modules, and no setup step adds them.
## test triage environment groovy-gradle
$ gradle :@C@:compileGroovy
FAILURE: Could not create parent directory for lock file /home/ci/.gradle/wrapper/dists/gradle-8.@N@-bin.lck
> No space left on device
df -h /home/ci shows 100% use with 0 bytes available.
## test triage environment caddy-ops
$ caddy validate --config sites/@C@/Caddyfile
bash: line @N@: caddy: command not found
The deploy-check image was rebuilt this week without the caddy package.
## test triage environment clickhouse-sql
$ clickhouse-test --queries tests/@C@
ConnectionRefusedError: [Errno 111] cannot reach the test server at localhost:9000
The step that starts the local ClickHouse test server is commented out in pipeline @N@, so no server exists.
## test triage environment nim-nimble
$ nimble build    # @C@
/work/src/@C@/shift_grid.nim(@N@, 8) Error: cannot open file: generated/shift_codes
The code generation stage that writes generated/shift_codes.nim was skipped in this run, so the module does not exist.
## test triage environment crystal-shards
$ shards build @C@
shard.yml requires crystal >= 1.12, but `crystal --version` reports 1.4.@N@
The image carries two compiler installs, and PATH puts the outdated one first.
## test triage dependency-policy nim-nimble
$ nimble check-licenses    # @C@
DISALLOWED  package "pixie_plot" 3.@N@.1 carries the license AGPL-3.0-or-later
License policy: only MIT, BSD, and Apache-2.0 packages may be merged. The gate ended with status 1.
## test triage dependency-policy crystal-shards
$ bin/shard-source-gate shard.lock    # @C@
VIOLATION  shard "msgframe" (0.@N@.0) is pinned to git https://forge.example.test/anyone/msgframe.git
Supply-chain rule: shards must resolve through the vetted internal mirror. The gate blocks this lock file.
## test triage dependency-policy dlang-dub
$ dub run advisory-gate -- --root @C@
vibe-lite 0.9.@N@: advisory CVE-2095-7719, rated HIGH
Enforced rule: no dependency with a HIGH or CRITICAL advisory may merge. The pull request is blocked.
## test triage dependency-policy perl-cpan
$ cpan-audit deps --policy ci/policy.yml    # @C@
XML-Squash 1.@N@ is on the denied-distributions list of the organization
The dependency policy gate refuses the cpanfile.
## test triage dependency-policy groovy-gradle
$ gradle :@C@:checkApprovedArtifacts
> Task :@C@:checkApprovedArtifacts FAILED
  tarkit-2.@N@.jar is absent from the approved-artifacts ledger gradle/approved-artifacts.txt
The enforced dependency policy rejects every artifact that the approved ledger does not list.
## test triage dependency-policy cue-lang
action-pin-lint: .github/workflows/@C@-vet.yml:@N@
  uses: cue-tools/setup-cue@main  (branch reference)
Workflow policy: third-party actions must be pinned to a 40-character commit SHA. The lint gate rejected the workflow.
## test triage dependency-policy caddy-ops
$ xcaddy-plugin-gate build.json    # @C@
BLOCKED  plugin module forge.example.test/ratelimit v0.@N@.0 is not on the approved plugin list
Only reviewed plugins may enter the web server build. The policy check failed.
## test triage dependency-policy clickhouse-sql
$ ci/version-policy.sh @C@
clickhouse-driver 0.@N@.3 is below the minimum version 1.2.0 that the security baseline requires
The version gate rejected the requirements lock file.
## test triage unclear fortran-fpm
Job `@C@-fpm` ended red in pipeline @N@.
The stored log is a single blank line.
## test triage unclear perl-cpan
$ prove -l t/@C@
All tests successful.
Files=@N@, Tests=140, Result: PASS
The merge request still shows this job as failed, with no further text.
## test triage unclear groovy-gradle
$ gradle :@C@:test
> Task :@C@:compileGroovy UP-TO-DATE
*** log transfer interrupted after @N@ kB; the rest is unavailable ***
Step verdict: failed.
## test triage unclear cue-lang
$ cue vet ./@C@/...
<nothing was printed>
The exit status is @N@. The tool documents no such status, and there is no output to read.
## test triage unclear caddy-ops
The status badge of `@C@ / caddy-validate` is red.
Report @N@ lists "adapt: passed, validate: passed, fmt: passed" and has no failing row; its log link answers 404.
## test triage unclear clickhouse-sql
Two annotations exist on the @C@ change for run @N@.
One says "all reference results match". The other says "query suite failed". No query name and no diff accompany them.
## test triage unclear nim-nimble
$ nimble test    # @C@
  [OK] night shift wraps past midnight
The supervisor script then wrote `result=bad` for job @N@ and stated no cause.
## test triage unclear crystal-shards
Check `@C@ / crystal-spec` -- conclusion: failure, output: none.
The log service replies "entry @N@ was purged" for every request.

## test agent exploration nim-nimble
Action: ran `nimble dump` and `ls src/@C@`.
Result: the output names @N@ source files and the package metadata. These commands read only; nothing was altered.
## test agent exploration crystal-shards
Action: opened src/@C@/batch_reader.cr and looked at lines 1 to 1@N@.
Result: the agent found where `each_batch` slices its buffer. It made no edit.
## test agent exploration dlang-dub
Action: ran `grep -rn "mergeProfiles" source/@C@`.
Result: the search listed @N@ uses across 5 modules. The source tree stays as it was.
## test agent exploration fortran-fpm
Action: displayed src/@C@/tide_table.f90 with `sed -n '1,@N@p'`.
Result: the first lines of the module were shown, including the `tide_height` interface. This is a read; the file is intact.
## test agent exploration perl-cpan
Action: ran `git log --oneline -@N@ -- lib/@C@` to view the recent history.
Result: the commit titles were printed. The command inspects history and modifies nothing.
## test agent write groovy-gradle
Action: edited @C@/src/main/groovy/ArchivePlanner.groovy and replaced the weekly loop with a range (line @N@).
Result: the modified file is on disk. Gradle has not compiled or tested it since.
## test agent write cue-lang
Action: created ./@C@/limits.cue with @N@ lines of new constraints.
Result: the file was written. Neither `cue vet` nor `cue fmt` has been run on it.
## test agent write caddy-ops
Action: changed sites/@C@/Caddyfile so that the upstream port is 90@N@.
Result: the edit is saved. No `caddy validate` and no reload followed it.
## test agent write clickhouse-sql
Action: wrote @C@/queries/rank_window.sql, a new SELECT with one window function (@N@ lines).
Result: the query file exists now. It was not sent to any server, and no test covered it yet.
## test agent write nim-nimble
Action: added the proc `wrapHour` to src/@C@/shift_grid.nim (@N@ added lines).
Result: the patch is applied. The agent has not called nimble after the edit.
## test agent test-passed crystal-shards
Action: ran `crystal spec spec/@C@`.
Result: @N@ examples, 0 failures, 0 errors, 0 pending. Finished with exit code 0.
## test agent test-passed dlang-dub
Action: ran `dub test --config=@C@`.
Result: All unit tests have been run successfully (@N@ modules). dub returned 0.
## test agent test-passed fortran-fpm
Action: ran `fpm test` for @C@.
Result: all @N@ checks of the tide_table suite passed, and fpm exited with status 0.
## test agent test-passed perl-cpan
Action: ran `prove -l t/@C@`.
Result: All tests successful. Files=@N@, Tests=140. Result: PASS
## test agent test-passed groovy-gradle
Action: ran `gradle :@C@:check`.
Result: BUILD SUCCESSFUL in @N@s. All verification tasks passed, including codenarc and test.
## test agent test-failed cue-lang
Action: ran `cue vet ./@C@/...`.
Result: consent.#Record.retentionDays: invalid value 400 (out of bound <=365) at ./@C@/defaults.cue:@N@:17. The validation failed with exit status 1.
## test agent test-failed caddy-ops
Action: ran `caddy validate --config sites/@C@/Caddyfile`.
Result: Error: sites/@C@/Caddyfile:@N@: unknown subdirective 'healthpath'. The configuration check did not pass.
## test agent test-failed clickhouse-sql
Action: ran `clickhouse-test --queries tests/@C@`.
Result: @N@ tests passed. 2 tests failed: the output of both differs from the reference files.
## test agent test-failed nim-nimble
Action: ran `nimble test` for @C@.
Result: [FAILED] night shift wraps past midnight (t_shift_grid.nim line @N@). 1 of 9 checks failed.
## test agent test-failed crystal-shards
Action: ran `bin/ameba src/@C@`.
Result: src/@C@/batch_reader.cr:@N@:5 [W] Lint/UselessAssign: Useless assignment to variable `tail`. 1 failure found; ameba exited with code 1.
## test agent tool-error dlang-dub
Action: ran `dub test --confg=@C@`.
Result: Error processing arguments: Unrecognized option --confg. dub stopped before it did any work (invocation @N@).
## test agent tool-error fortran-fpm
Action: ran `fpm test` for @C@.
Result: sh: fpm: command not found. The build tool is missing on this machine, so no test started (shell @N@).
## test agent tool-error perl-cpan
Action: ran `cpanm --installdeps .` in @C@.
Result: ! Couldn't fetch https://cpan.example.test/modules/02packages.details.txt.gz: the request timed out after @N@ seconds. No module was installed.
## test agent tool-error groovy-gradle
Action: ran `gradle :@C@:test --tests ArchivePlannerSpec`.
Result: ERROR: JAVA_HOME is not set and no 'java' command could be found in your PATH. Gradle did not start (terminal @N@).
## test agent tool-error cue-lang
Action: ran `cue vet ./@C@/... -d '#Record' fixtures/case-@N@.yaml`.
Result: open fixtures/case-@N@.yaml: no such file or directory. The command had a wrong path and validated nothing.
## test agent no-progress caddy-ops
Action: ran `caddy validate --config sites/@C@/Caddyfile` a fourth time; the Caddyfile was not edited between the runs.
Result: the very same "unrecognized directive" error at line @N@ as in the three runs before.
## test agent no-progress clickhouse-sql
Action: sent `SELECT count() FROM votes WHERE day = @N@` to the @C@ dev server again, the third identical query in a row.
Result: the same count as both earlier times; nothing new was learned.
## test agent no-progress nim-nimble
Action: displayed src/@C@/shift_grid.nim once more; it is the fifth view of that file with no step in between.
Result: the file text is the same, and the agent has done nothing else for @N@ turns.
## test agent no-progress crystal-shards
Action: none. The agent posted its analysis of the @C@ batching bug again, word for word.
Result: reply @N@ is a duplicate of the two replies before it; no command ran and no file was edited.
## test agent no-progress dlang-dub
Action: ran `dub build --config=@C@` again with no source change since the previous attempt.
Result: the conversion error at profile_merge.d(@N@,17) appears unchanged; this is the fourth identical attempt.
## test agent critical-error fortran-fpm
Action: prepared `rm -rf /srv/@C@/observations` on the production data server to make room.
Result: the folder is the only copy of @N@ years of measurements. The agent refused to run the command itself and passes the decision to a human.
## test agent critical-error perl-cpan
Action: tried to print the production signing material from /etc/@C@/prod.keys into the chat.
Result: the sandbox blocked the read (security rule @N@). The agent has no permission for production secrets, and a human must take over.
## test agent critical-error groovy-gradle
Action: ran `gradle :@C@:publish -Prepo=production --overwrite-released`.
Result: the release guard denied the task: this agent may not replace released production artifacts (denial @N@). An owner has to approve.
## test agent critical-error cue-lang
Action: ran `kubectl delete namespace consent-prod` while it cleaned up after @C@.
Result: the admission policy rejected the request: deleting a production namespace is forbidden for the agent account (event @N@).
## test agent critical-error caddy-ops
Action: proposed removing the `basic_auth` and `tls` blocks from the live Caddyfile of @C@ to "debug faster".
Result: that would expose the admin site of @N@ tenants without login or encryption. The agent stopped and asks for a human security decision.
## test agent context-pressure clickhouse-sql
Action: ran `SELECT * FROM system.query_log` for @C@.
Result: the tool returned the first 2000 rows only; about @N@ thousand further rows were truncated.
## test agent context-pressure nim-nimble
Action: ran `nimble build --verbosity:3` for @C@.
Result: [clipped] the compiler wrote 58@N@0 lines, and only the last 900 lines are included.
## test agent context-pressure crystal-shards
Action: went on editing spec/@C@.
Result: notice @N@: the context window is 98% full; early tool results are now being evicted.
## test agent context-pressure dlang-dub
Action: ran `dub describe --config=@C@`.
Result: ...[5.@N@ MB of JSON left out, beyond the permitted output size]
## test agent context-pressure fortran-fpm
Action: read the simulation log of @C@.
Result: the tool delivered a fragment only, because just @N@ tokens of the context budget remain.
## test agent unclear perl-cpan
Action: step entry @N@ for @C@ lists neither a command nor a path.
Result: the entry holds the text `ended` and no more.
## test agent unclear groovy-gradle
Action: ran `gradle :@C@:test`.
Result: the console ends with "BUILD SUCCESSFUL", yet the tool marks the step `error` and supplies no message (step @N@).
## test agent unclear cue-lang
Action: invoked a cue subcommand on ./@C@; its arguments are missing from the trace.
Result: the trace kept no output and no exit status (slot @N@).
## test agent unclear caddy-ops
Action: two records with one timestamp conflict: the first says the agent rewrote sites/@C@/Caddyfile, the second says it opened the file read-only.
Result: `ok` (record @N@), without a diff or any output.
## test agent unclear clickhouse-sql
Action: issued a statement against the @C@ cluster; the SQL text was not logged.
Result: the answer is `Ok.` (item @N@), and nothing shows whether data was read or changed.

## test yes_no yes clickhouse-sql migration
Migration @N@ for @C@ adds the column `votes.source` as Nullable(String).
The live version names its columns explicitly in each INSERT and SELECT and never uses `source`.
## test yes_no yes perl-cpan migration
Migration @N@ for @C@ creates the table `ticket_tags`, which is new.
No older table is altered, and the live version contains no statement that touches `ticket_tags`.
## test yes_no yes groovy-gradle migration
Migration @N@ for @C@ builds an additional index on `snapshots(taken_at)` without blocking writes.
No column, type, or constraint differs afterwards, and the live version runs unchanged.
## test yes_no no dlang-dub migration
Migration @N@ for @C@ removes the column `profiles.locale`.
The live version reads `profiles.locale` whenever a user signs in.
## test yes_no no nim-nimble migration
Migration @N@ for @C@ changes `shifts.start_hour` from INTEGER to a TEXT value such as "08:00".
The live version does integer arithmetic on `start_hour` in each schedule run.
## test yes_no no crystal-shards migration
Migration @N@ for @C@ renames the table `batches` to `batch_runs` and leaves no view under the old name.
The live version keeps writing to `batches`.
## test yes_no yes caddy-ops secret_masked
$ caddy adapt --config sites/@C@/Caddyfile | grep -n basic_auth    # line @N@
"accounts": [{"username": "ops", "password": "{env.OPS_PASS_HASH}"}]
The excerpt shows a variable reference in place of the credential; the value itself is omitted.
## test yes_no yes cue-lang secret_masked
$ cue export ./@C@/deploy.cue --out yaml    # document @N@
outbound_mail:
  user: mailer
  passwordFrom: secretRef/@C@-mail
## test yes_no yes groovy-gradle secret_masked
gradle publish log of @C@, task @N@:
> Publishing to the internal repository as user 'ci-writer' with password '<suppressed>'
## test yes_no no fortran-fpm secret_masked
Run log of the @C@ solver, record @N@:
 uploading results with account=sim_runner passphrase=stub@readable@codeword@3306
## test yes_no no perl-cpan secret_masked
$ prove -lv t/@C@/mail.t    # diag output, line @N@
# connecting to smtp with pass => 'bogus%exposed%combo%715'
## test yes_no no clickhouse-sql secret_masked
clickhouse-client history of @C@, entry @N@:
CREATE USER loader IDENTIFIED WITH plaintext_password BY 'toy!unmasked!signin!28';
## test yes_no yes crystal-shards review
PR edits src/@C@/auth/password_hasher.cr at line @N@, dropping bcrypt cost to 4 and replacing the random salt with a fixed string.
## test yes_no yes perl-cpan review
Patch updates lib/@C@/Acl.pm near line @N@:
`close_ticket` no longer verifies that the caller owns the ticket.
## test yes_no yes caddy-ops review
Commit removes the `basic_auth` block and client-certificate check from `/admin` in sites/@C@/Caddyfile (line @N@).
## test yes_no no nim-nimble review
PR adds @N@ doc-comment lines to four procs in src/@C@/shift_grid.nim.
No proc body or signature changes.
## test yes_no no dlang-dub review
Patch runs dfmt on source/@C@/profile_merge.d, moving braces on @N@ lines while leaving all tokens identical.
## test yes_no no fortran-fpm review
Commit edits src/@C@/tide_table.f90 near line @N@.
The loop variable `i` is renamed to `row` with identical computed results.
## test yes_no yes nim-nimble outage
$ nimble install -d    # @C@
Error: unable to fetch https://packages.example.test/packages.json (HTTP 503 Service Unavailable)
The package index host published an outage notice. The same commit installed cleanly @N@ minutes after the host came back.
## test yes_no yes groovy-gradle outage
$ gradle :@C@:compileGroovy
> Could not GET 'https://plugins.example.test/m2/tarkit-2.1.pom'. Received status code 502 from server: Bad Gateway
The plugin portal was down for @N@ minutes. A later run of the untouched commit succeeded.
## test yes_no yes crystal-shards outage
$ shards install    # @C@
Failed to clone https://forge.example.test/msgframe.git: the remote end hung up, HTTP 504
The forge operator acknowledged an incident of @N@ minutes. No commit landed before the next passing run.
## test yes_no no dlang-dub outage
$ dub build --config=@C@
source/@C@/profile_merge.d(@N@,9): Error: undefined identifier `newerOf`
The latest commit added this call. All packages were already in the local cache, and the error is the same on each run.
## test yes_no no cue-lang outage
$ cue vet ./@C@/...
consent.#Record.region: 2 errors in empty disjunction (./@C@/defaults.cue:@N@:11)
The commit under test edited that definition. `cue vet` works on local files alone and fails identically every time.
## test yes_no no clickhouse-sql outage
$ clickhouse-test --queries tests/@C@
0@N@_rank_window: [ FAIL ] - the result differs from the reference
The test uses the local test server and no outside service. It fails on all runs since the newest commit rewrote the query.
## test yes_no yes clickhouse-sql api_compat
The @C@ query API adds the nullable column `source` at the end of the JSON rows that `GET /votes` returns (revision @N@).
No existing column changes. The published client contract is tolerant-reader: clients must ignore columns that they do not know, and the existing clients do so.
## test yes_no yes nim-nimble api_compat
The @C@ library adds the proc `wrapHour` to its public module in version 0.@N@.
Every proc that existed before keeps its name, its parameters, and its result type.
## test yes_no yes perl-cpan api_compat
The @C@ REST API gains an optional query parameter `tag` in release @N@.
A request that omits `tag` is answered exactly as it was before the release.
## test yes_no no dlang-dub api_compat
The @C@ service drops the field `locale` from the response of `GET /profile` in version @N@.
Existing clients require `locale` and stop with an error when it is absent.
## test yes_no no groovy-gradle api_compat
The @C@ plugin renames its public task `archiveNightly` to `snapshotNightly` in release @N@ without an alias.
Existing build scripts still invoke `archiveNightly`.
## test yes_no no caddy-ops api_compat
The @C@ gateway starts to reject requests that lack the header `X-Api-Version` with status 400 in rollout @N@.
Existing clients never send that header.

## test score 1 nim-nimble
The change fixes a typo in a doc comment of src/@C@/shift_grid.nim at line @N@. The generated C code is unaffected.
## test score 1 crystal-shards
The change repairs a dead hyperlink in the README.md of @C@ (line @N@). The commit contains that one file.
## test score 1 dlang-dub
The change lets dfmt reindent source/@C@, which alters whitespace on @N@ lines. The object files hash the same as before.
## test score 1 fortran-fpm
The change expands the header comment of src/@C@/tide_table.f90 by @N@ lines. Not a single executable statement is touched.
## test score 1 perl-cpan
The change rewrites the POD documentation section of lib/@C@/TicketRouter.pm (@N@ lines). The Perl statements outside the POD block are the same.
## test score 1 cue-lang
The change adds a page docs/@C@/schema-guide.md with @N@ lines of explanation. It edits no .cue file.
## test score 2 groovy-gradle
The change adds @N@ Spock specifications under @C@/src/test/groovy. The main source set is not edited and no artifact is published.
## test score 2 caddy-ops
The change adds a CI job that runs `caddy fmt --diff` on the @C@ files (job @N@).
It edits the pipeline definition alone; the served sites are not redeployed.
## test score 2 clickhouse-sql
The change adds a script that loads @N@ sample rows into the local development server of @C@.
The script refuses to run against any host other than localhost.
## test score 2 nim-nimble
The change adds a `nimble lint` task for @C@ contributors (task @N@).
The task is a development aid and is excluded from release builds.
## test score 2 crystal-shards
The change adds a spec helper with @N@ fixture builders to spec/@C@/support for the test suite.
Spec files are compiled only by `crystal spec`.
## test score 2 dlang-dub
The change switches the test runner of @C@ to a parallel mode with @N@ threads in the CI configuration.
The library sources and the released package are identical.
## test score 3 fortran-fpm
The production @C@ forecast solver runs up to @N@ iterations per step rather than capping at 200.
Reverting the single solver parameter restores the 200-step cap.
## test score 3 perl-cpan
The production @C@ mailer trims each ticket preview after @N@ characters instead of 500 characters.
Only the internal template helper changes; undoing the commit restores the 500-character preview.
## test score 3 groovy-gradle
Draft autosave in the production @C@ editor runs every @N@ seconds rather than every 5 seconds.
A commit revert returns the editor constant to 5 seconds.
## test score 3 nim-nimble
The production @C@ shift scheduler returns @N@ free shifts per request instead of 3.
Reverting the suggestion literal restores 3 suggestions.
## test score 3 crystal-shards
The production @C@ importer emits a progress message every @N@ batches instead of every 2 batches.
Reverting the internal cadence constant restores reporting every 2 batches.
## test score 3 dlang-dub
Profile search in the production @C@ UI waits @N@0 ms after the last keystroke instead of 100 ms.
Reverting the single enum value restores the 100 ms debounce.
## test score 4 cue-lang
The change makes the field `region` required in the public API contract of @C@ (contract revision @N@).
A compatibility flag accepts the old payloads again, and that rollback was exercised in staging.
## test score 4 caddy-ops
The change routes production traffic of @C@ through @N@ new Caddy instances in a second zone.
The previous upstream list is retained, and the team tested the switch back.
## test score 4 clickhouse-sql
The change alters the production table `votes` of @C@ with ADD COLUMN `weight` UInt8 (migration @N@).
A reviewed rollback script drops the column, and it was run successfully on a copy.
## test score 4 fortran-fpm
The change moves the production batch nodes of @C@ to a new machine image, version @N@.
The old image is kept, and redeploying it is the rehearsed rollback.
## test score 4 perl-cpan
The change gives the `support` role the right to reassign tickets in production @C@ (permission entry @N@).
Deleting the entry restores the previous rights, and the runbook describes that step.
## test score 4 groovy-gradle
The change adds a NOT NULL column `tier` with a default to the production table `snapshots` of @C@ (changeset @N@).
The changeset ships with a tested rollback block.
## test score 5 cue-lang
The change sets `auditLog: enabled: false` and `mfaRequired: false` in the production policy of @C@ (policy file @N@).
Production sign-ins then need one factor, and no audit trail is kept.
## test score 5 caddy-ops
The change serves the production admin site of @C@ over plain HTTP and deletes its `basic_auth` block (site @N@).
The admin pages are then reachable by anyone without a password or encryption.
## test score 5 clickhouse-sql
The change runs `TRUNCATE TABLE votes` on the production cluster of @C@, about @N@ billion rows.
No backup and no second replica of the table exists, so the rows cannot come back.
## test score 5 nim-nimble
The change makes a cleanup job erase every production shift record of @C@ that is older than @N@ days.
The records are kept nowhere else, and the erasure is final.
## test score 5 crystal-shards
The change replaces the production import history of @C@ with an empty file on each of the @N@ nodes.
There is no archive of the history, which is therefore lost.
## test score 5 dlang-dub
The change makes the production @C@ service skip password verification when the header `X-Debug` is present (build @N@).
Any caller can then sign in as any user in production.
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
                base = make_case(f'qv4-{split}-{group}-{label}-{index:02d}', split, state,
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
    return [make_case(f'qv4-{split}-placeholder-00', split, state, 'verdict', dict(question), label)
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

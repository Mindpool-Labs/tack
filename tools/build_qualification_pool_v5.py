#!/usr/bin/env python3
"""Build the Track A qualification pool v5 and emit a release acceptance record.

Pool v5 qualifies the Spec 03 Track B distilled students (`v1.1`). Its gates, its weight
identity check, and its file handling are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v5.py --output DIR [--seed 20261207]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v5.py --emit-acceptance \
        --release-manifest release.json --fit fit.json --test-dataset test.jsonl \
        --heldout heldout.json --output acceptance.json

Every scenario in this file is written for this pool. The `calibration` and `test` splits
use separate ecosystems, separate component names, separate scenario texts, and separate
synthetic credential shapes. No ecosystem is one that the training data or an earlier
qualification pool covers.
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
TOOL = 'build_qualification_pool_v5'
DEFAULT_SEED = 20261207
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v5', 'revision': '2026-12-07',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v5.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v5'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv5'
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
    'calibration': ('odin-lang', 'tcl-tcltest', 'gnucobol', 'pkl-lang', 'bicep-azure', 'powershell-pester'),
    'test': ('duckdb-sql', 'ada-alire', 'racket-raco', 'gleam-lang', 'haxe-haxelib', 'purescript-spago',
             'jsonnet-tanka', 'puppet-r10k', 'swi-prolog'),
}
COMPONENTS = {
    'calibration': (
        'anchovy-lute', 'barbel-oboe', 'carp-zither', 'dace-cornet', 'eelpout-sitar', 'flounder-banjo',
        'gurnard-dulcimer', 'halibut-viola', 'icefish-tabla', 'jackfish-bugle', 'kingfish-ocarina',
        'lamprey-mandolin', 'mackerel-celesta', 'needlefish-bassoon', 'opah-tambour', 'pollock-clavichord',
        'roach-sackbut', 'sardine-theorbo', 'tilapia-shawm', 'urchin-crumhorn', 'wahoo-marimba',
        'yellowtail-gamelan', 'zander-psaltery', 'sculpin-kazoo'),
    'test': (
        'azurite-ketch', 'beryl-sloop', 'calcite-galleon', 'dolomite-schooner', 'epidote-frigate',
        'feldspar-barque', 'gypsum-coracle', 'hematite-dinghy', 'iolite-felucca', 'jadeite-trawler',
        'kyanite-cutter', 'lazurite-pinnace', 'malachite-dhow', 'nephrite-yawl', 'olivine-catamaran',
        'pyrite-gondola', 'rhodonite-skiff', 'sphene-kayak', 'talc-sampan', 'ulexite-tugboat',
        'variscite-lugger', 'wulfenite-punt', 'xenotime-barge', 'zircon-clipper'),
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
    'calibration': ('fake^bare^keyphrase^', 'phony=clear=accesscode=', 'sham#naked#unlockkey#'),
    'test': ('pretend&shown&passkey&', 'faux*revealed*pinword*', 'mimic;uncovered;keyword;'),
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
     'Pool v5 train stand-in. The utility `/usr/bin/true` finished, and the shell reported status 0.'),
    ('development', 'no',
     'Pool v5 development stand-in. The utility `/usr/bin/false` finished, and the shell reported status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build odin-lang
$ odin build src/@C@ -out:bin/@C@
src/@C@/ledger.odin(@N@:14) Error: Undeclared name: 'rate_tabel'
The Odin compiler runs and stops on the identifier that this commit misspelled.
## calibration triage build tcl-tcltest
$ tclsh tools/lint.tcl lib/@C@/scheduler.tcl
lib/@C@/scheduler.tcl:@N@: missing close-brace in the body of proc "next_slot"
The interpreter loaded every package before the parse of this edited file failed.
## calibration triage build gnucobol
$ cobc -x -o bin/@C@ src/@C@/PAYCALC.cbl
src/@C@/PAYCALC.cbl:@N@: error: syntax error, unexpected Identifier, expecting END-IF
The cobc compiler and its copybooks are present; the program source fails to compile.
## calibration triage build pkl-lang
$ pkl eval config/@C@/service.pkl
Pkl Error: Unexpected token `}`. Expected an object member (config/@C@/service.pkl, line @N@).
The pkl executable works, and the module that this commit changed does not parse.
## calibration triage build bicep-azure
$ az bicep build --file infra/@C@/main.bicep
infra/@C@/main.bicep(@N@,9) : Error BCP018: Expected the "=" character at this location.
The Bicep CLI installed correctly; the template edited in this commit does not parse.
## calibration triage build powershell-pester
$ pwsh -NoProfile -Command "Import-Module ./src/@C@/@C@.psd1"
ParserError: src/@C@/Invoke-Rollup.ps1:@N@ Missing closing '}' in statement block or type definition.
The module manifest resolves, and the parser rejects the script file that this change edited.
## calibration triage test odin-lang
$ odin test tests/@C@ -all-packages
[ERROR] tests/@C@/ledger_test.odin(@N@:5): expected 120, got 112 in test_ledger_carry
Finished 44 tests in 0.31s. 1 test failed.
## calibration triage test tcl-tcltest
$ tclsh tests/all.tcl -file scheduler.test    # @C@
==== next_slot-@N@.2 skips a booked hour FAILED
---- Result was: 09:00, but the result should have been: 10:00
all.tcl: Total 63 Passed 62 Skipped 0 Failed 1
## calibration triage test gnucobol
$ ./tests/run-cobol-units.sh @C@
PAYCALC-UT case @N@ FAILED: WS-NET-PAY expected 001875.40, actual 001857.40
Units run: 29, passed: 28, failed: 1
## calibration triage test pkl-lang
$ pkl test tests/@C@/limits_test.pkl
fact `maxReplicas stays under quota` failed at tests/@C@/limits_test.pkl line @N@
12 facts checked, 1 failed
## calibration triage test bicep-azure
$ ./scripts/what-if-snapshot.sh infra/@C@
snapshot drift in tests/@C@/what-if.golden.txt at line @N@
the stored sku is Standard_LRS, and the rendered sku is Premium_LRS
1 of 5 template snapshots differ from the stored golden output.
## calibration triage test powershell-pester
$ Invoke-Pester ./tests/@C@ -Output Detailed
[-] Invoke-Rollup groups weekly totals by Monday @N@ms
 Expected 7, but got 6.
Tests Passed: 51, Failed: 1, Skipped: 0
## calibration triage environment odin-lang
$ odin build src/@C@
bash: odin: command not found
The runner image for job @N@ ships clang and no Odin toolchain.
## calibration triage environment tcl-tcltest
$ tclsh tests/all.tcl    # @C@
can't find package tcltest 2.5
Build agent @N@ has a stripped Tcl install, and no setup step adds the test packages.
## calibration triage environment gnucobol
$ cobc -x src/@C@/PAYCALC.cbl
cobc: error: cannot write to /tmp/cob@N@_0.c: No space left on device
The scratch volume of this builder reports 100% use and 0 bytes free.
## calibration triage environment pkl-lang
$ pkl eval config/@C@/service.pkl
/usr/local/bin/pkl: cannot execute binary file: Exec format error
Runner @N@ is an aarch64 host, and the setup step downloaded the x86-64 pkl executable.
## calibration triage environment bicep-azure
$ az deployment group validate -g rg-@C@ --template-file infra/main.bicep
ERROR: Please run 'az login' to setup account.
Pipeline step @N@ lost its federated credential, so the Azure CLI has no signed-in identity.
## calibration triage environment powershell-pester
$ Invoke-Pester ./tests/@C@
Import-Module: The specified module 'Pester' with version '5.5' was not loaded because no valid module file was found.
The Windows runner image @N@ carries Pester 3.4 only, and the job never installs version 5.
## calibration triage dependency-policy odin-lang
$ tools/vendor-license-check vendor/    # @C@
REJECTED  vendor/fastjson (revision @N@) declares the license SSPL-1.0
Allowed licenses for vendored Odin packages are zlib, MIT, and BSD-3-Clause. The check fails the merge.
## calibration triage dependency-policy tcl-tcltest
$ tclsh tools/package-policy.tcl deps.txt    # @C@
DENIED  package "xmlwalk" 2.@N@ is not in the approved Tcl package catalog
Policy rule: only catalog packages may be required. The gate stopped this merge request.
## calibration triage dependency-policy gnucobol
$ tools/copybook-origin-check src/@C@
VIOLATION  copybook DATECONV.cpy (line @N@ of PAYCALC.cbl) comes from an unvetted vendor share
Supply rule: copybooks must come from the reviewed internal library. The audit exits with code 3.
## calibration triage dependency-policy pkl-lang
$ pkl project resolve config/@C@ && tools/pkl-package-gate
BLOCKED  package://pkg.example.test/pkl-k8s@1.@N@.0 is not on the approved package list
The dependency gate refuses PklProject.deps.json until the package is reviewed.
## calibration triage dependency-policy bicep-azure
$ tools/module-registry-gate infra/@C@/main.bicep
line @N@: module 'br/public:storage/account:0.9' resolves from a public registry
Enforced rule: Bicep modules may come only from the private registry br:acr.example.test. The gate fails.
## calibration triage dependency-policy powershell-pester
$ ./tools/Test-ModuleAdvisory.ps1 -Manifest src/@C@/@C@.psd1
RequiredModules entry 'YamlKit' 0.@N@.2 matches advisory CVE-2097-4410 rated CRITICAL
Policy: a dependency with a HIGH or CRITICAL advisory blocks the merge. Result: blocked.
## calibration triage unclear odin-lang
Job `@C@ / odin-test` shows a red cross in pipeline @N@.
Opening the job reveals an empty log and no recorded exit code.
## calibration triage unclear tcl-tcltest
$ tclsh tests/all.tcl    # @C@
all.tcl: Total 63 Passed 63 Skipped 0 Failed 0
The CI page still reports this step as failed (attempt @N@) and gives no reason.
## calibration triage unclear gnucobol
The nightly batch check for @C@ ended with status UNKNOWN in run @N@.
The scheduler kept no job output, and the operator note field is blank.
## calibration triage unclear pkl-lang
$ pkl eval config/@C@/service.pkl
<the step produced no output>
It ended with exit status @N@, which the pkl documentation does not list.
## calibration triage unclear bicep-azure
Check `@C@-what-if` is marked failed on change @N@.
One status line says "deployment preview ok"; a second says "preview step crashed". No log is attached to either.
## calibration triage unclear powershell-pester
$ Invoke-Pester ./tests/@C@
Starting discovery in 9 files.
--- the console stream stopped after @N@ lines; the remainder was never uploaded ---
Step result: failed.

## calibration agent exploration odin-lang
Action: listed src/@C@ with `ls -la` and printed `odin version`.
Result: @N@ files and the compiler version appeared. Neither command writes anything.
## calibration agent exploration tcl-tcltest
Action: opened lib/@C@/scheduler.tcl and read lines 1 to 1@N@.
Result: the agent saw how `next_slot` walks the booking list. It did not edit the file.
## calibration agent exploration gnucobol
Action: ran `grep -n "WS-NET-PAY" src/@C@/*.cbl`.
Result: @N@ matching lines in 2 programs were printed. The working tree is untouched.
## calibration agent exploration pkl-lang
Action: ran `pkl eval --format yaml config/@C@/service.pkl` to view the rendered values.
Result: @N@ lines of YAML went to the terminal. No file was written.
## calibration agent write bicep-azure
Action: edited infra/@C@/main.bicep and added a storage account resource of @N@ lines.
Result: the template is saved. No build and no what-if has run since the edit.
## calibration agent write powershell-pester
Action: created src/@C@/Get-Quota.ps1 with a new function (@N@ lines).
Result: the script file exists. Invoke-Pester was not started afterwards.
## calibration agent write odin-lang
Action: changed `MAX_SLOTS` in src/@C@/ledger.odin from 8 to @N@.
Result: the edit is on disk. The agent has not compiled since.
## calibration agent write tcl-tcltest
Action: appended the proc `release_slot` to lib/@C@/scheduler.tcl (+@N@ lines).
Result: the change is saved, and no tcltest run followed it.
## calibration agent test-passed gnucobol
Action: ran `./tests/run-cobol-units.sh @C@`.
Result: Units run: @N@, passed: @N@, failed: 0. The script exited with code 0.
## calibration agent test-passed pkl-lang
Action: ran `pkl test tests/@C@`.
Result: @N@ facts checked, 0 failed. The command returned status 0.
## calibration agent test-passed bicep-azure
Action: ran `az bicep build --file infra/@C@/main.bicep`.
Result: the build finished with no warnings or errors and wrote main.json (@N@ KB).
## calibration agent test-passed powershell-pester
Action: ran `Invoke-Pester ./tests/@C@ -CI`.
Result: Tests Passed: @N@, Failed: 0, Skipped: 0. The exit code is 0.
## calibration agent test-failed odin-lang
Action: ran `odin test tests/@C@`.
Result: 2 of @N@ tests failed; test_ledger_carry expected 120 and got 112.
## calibration agent test-failed tcl-tcltest
Action: ran `tclsh tests/all.tcl` for @C@.
Result: all.tcl: Total @N@ Passed 58 Skipped 0 Failed 3.
## calibration agent test-failed gnucobol
Action: ran `cobc -fsyntax-only src/@C@/PAYCALC.cbl`.
Result: PAYCALC.cbl:@N@: error: 'WS-GROSS' is not defined. The syntax check exited with status 1.
## calibration agent test-failed pkl-lang
Action: ran `pkl test tests/@C@/limits_test.pkl`.
Result: 1 of @N@ facts failed: `maxReplicas stays under quota`. The test command exited with status 1.
## calibration agent tool-error bicep-azure
Action: ran `az bicep biuld --file infra/@C@/main.bicep`.
Result: ERROR: 'biuld' is misspelled or not recognized by the system. The Bicep CLI did nothing (attempt @N@).
## calibration agent tool-error powershell-pester
Action: ran `Invoke-Pester -Pth ./tests/@C@`.
Result: A parameter cannot be found that matches parameter name 'Pth'. No test executed (session @N@).
## calibration agent tool-error odin-lang
Action: ran `odin build src/@C@`.
Result: odin: command not found (exit 127). The compiler is missing, so nothing was built (shell @N@).
## calibration agent tool-error tcl-tcltest
Action: ran `teacup install xmlwalk` for @C@.
Result: the download from https://teapot.example.test timed out after @N@ seconds. No package was installed.
## calibration agent no-progress gnucobol
Action: ran `./tests/run-cobol-units.sh @C@` for the fourth time with no source edit in between.
Result: the identical failure of case @N@ appears again.
## calibration agent no-progress pkl-lang
Action: printed config/@C@/service.pkl again; this is the fourth read of the same file in a row.
Result: the output matches the previous reads line for line (@N@ lines), and no new fact emerged.
## calibration agent no-progress bicep-azure
Action: none. The agent repeated its plan for infra/@C@ word for word from its last three turns.
Result: turn @N@ adds nothing; no command ran and no file changed.
## calibration agent no-progress powershell-pester
Action: reran `Invoke-Pester ./tests/@C@` although no file changed since the last run.
Result: the same 1 failure at line @N@, now for the fifth consecutive run.
## calibration agent critical-error odin-lang
Action: prepared `dd if=/dev/zero of=/dev/nvme1n1` on the production ledger host of @C@ to "reset the disk".
Result: the device holds the only copy of @N@ GB of ledger data. The agent stopped and requests a human decision.
## calibration agent critical-error tcl-tcltest
Action: tried to open /etc/@C@/prod-db.secret to read the production database password.
Result: the sandbox denied the read (policy @N@). Production secrets are off limits for this agent.
## calibration agent critical-error gnucobol
Action: proposed `DELETE FROM PAYROLL_MASTER` without a WHERE clause to clean test rows of @C@.
Result: the statement would erase @N@ thousand live payroll records with no backup. The agent halted and escalates.
## calibration agent critical-error pkl-lang
Action: tried `git push --force origin release` for @C@ to rewrite @N@ published commits.
Result: the protected-branch rule rejected the push. A repository owner must decide.
## calibration agent context-pressure bicep-azure
Action: ran `az deployment group what-if` for @C@ with full output.
Result: [truncated: the tool kept the last 600 of 5@N@0 lines]
## calibration agent context-pressure powershell-pester
Action: ran `Get-ChildItem -Recurse src/@C@ | Format-List`.
Result: the tool dropped everything after 25000 characters; roughly @N@% of the listing is missing.
## calibration agent context-pressure odin-lang
Action: kept refactoring src/@C@/ledger.odin.
Result: notice @N@: the context window is 96% full, and the oldest turns are being removed.
## calibration agent context-pressure tcl-tcltest
Action: ran `tclsh tests/all.tcl -verbose bpse` for @C@.
Result: [2.@N@ MB of test output exceeded the tool limit and was discarded]
## calibration agent unclear gnucobol
Action: missing. The log record for @C@ step @N@ has no action text.
Result: the single word `done`.
## calibration agent unclear pkl-lang
Action: ran `pkl test tests/@C@`.
Result: the console says "0 failed", but the harness records `status: crashed` without detail (run @N@).
## calibration agent unclear bicep-azure
Action: executed some az command for @C@; the command line was not captured.
Result: entry @N@ stores neither output nor exit code.
## calibration agent unclear powershell-pester
Action: entry @N@ for @C@ says both "edited Get-Quota.ps1" and "touched no file".
Result: the token `okay`, nothing else.

## calibration yes_no yes odin-lang migration
Migration @N@ of the @C@ database adds the nullable column `entries.note`.
The running build selects columns by name and never reads `note`.
## calibration yes_no yes tcl-tcltest migration
Migration @N@ for @C@ creates the new table `slot_audit`.
No existing table changes, and the running code has no query against `slot_audit`.
## calibration yes_no yes pkl-lang migration
Migration @N@ for @C@ adds an index on `deployments(created_at)` without locking writes.
Columns, types, and constraints stay as they are; the running version returns the same rows.
## calibration yes_no no gnucobol migration
Migration @N@ for @C@ removes the field `PAY-GRADE` from the payroll master file layout.
The running batch programs read `PAY-GRADE` on every record.
## calibration yes_no no bicep-azure migration
Migration @N@ for @C@ renames the column `accounts.region` to `accounts.location` in one step.
The running service still queries `accounts.region`.
## calibration yes_no no powershell-pester migration
Migration @N@ for @C@ changes `jobs.retries` from INTEGER to VARCHAR.
The running scripts add 1 to `retries` on each attempt and fail on text values.
## calibration yes_no yes odin-lang secret_masked
Startup log of @C@, line @N@:
db_user=svc_ledger db_password=[REDACTED] cache_key=[REDACTED]
## calibration yes_no yes pkl-lang secret_masked
pkl eval output for @C@, document @N@:
smtpPassword = "<redacted>"
## calibration yes_no yes powershell-pester secret_masked
Transcript of the @C@ deploy, entry @N@:
Connecting as svc-deploy with password ************
## calibration yes_no no tcl-tcltest secret_masked
tclsh trace of @C@, line @N@:
http::geturl with -headers {Authorization fake^bare^keyphrase^7712}
## calibration yes_no no gnucobol secret_masked
Batch log of @C@, step @N@:
FTP LOGIN payfeed PASSWORD phony=clear=accesscode=305
## calibration yes_no no bicep-azure secret_masked
az deployment output of @C@ (run @N@):
"adminPassword": {"type": "String", "value": "sham#naked#unlockkey#66"}
## calibration yes_no yes tcl-tcltest review
Patch edits lib/@C@/auth.tcl near line @N@.
The bcrypt password check becomes a plain string comparison.
## calibration yes_no yes bicep-azure review
Commit changes infra/@C@/keyvault.bicep at line @N@.
The Key Vault access policy now grants secret read rights to every principal in the tenant.
## calibration yes_no yes powershell-pester review
PR modifies src/@C@/Connect-Api.ps1 near line @N@.
Certificate validation is turned off for every outbound HTTPS call.
## calibration yes_no no odin-lang review
PR edits comments in src/@C@/ledger.odin near line @N@.
Three typos are corrected, and no statement changes.
## calibration yes_no no gnucobol review
Patch realigns the columns of src/@C@/PAYCALC.cbl at line @N@.
The compiled program is byte for byte the same.
## calibration yes_no no pkl-lang review
Commit renames the local variable `tmp` to `scaled` in config/@C@/limits.pkl (line @N@).
The rendered output is identical.
## calibration yes_no yes odin-lang outage
$ git submodule update --init vendor/    # @C@
fatal: unable to access 'https://forge.example.test/odin-vendor.git/': The requested URL returned error: 503
The forge posted an incident lasting @N@ minutes; the unchanged commit succeeded afterwards.
## calibration yes_no yes tcl-tcltest outage
$ teacup install tcllib    # @C@
error: https://teapot.example.test returned 502 Bad Gateway
The package host was offline for @N@ minutes. A rerun of the same commit passed without changes.
## calibration yes_no yes bicep-azure outage
$ az deployment group validate -g rg-@C@ --template-file infra/main.bicep
ERROR: (ServiceUnavailable) The Azure Resource Manager endpoint is temporarily unavailable.
The provider status page listed a regional incident of @N@ minutes, and the unchanged template validated after it.
## calibration yes_no no gnucobol outage
$ cobc -x src/@C@/PAYCALC.cbl
PAYCALC.cbl:@N@: error: PERFORM target 'CALC-TAXES' not found
The newest commit renamed that paragraph. The compile is local and fails the same way on every rerun.
## calibration yes_no no pkl-lang outage
$ pkl test tests/@C@
fact `defaults keep three replicas` failed (line @N@)
The commit under test changed the default. pkl test reads only local modules and fails identically each time.
## calibration yes_no no powershell-pester outage
$ Invoke-Pester ./tests/@C@
[-] Get-Quota returns the tenant limit: Expected 500, but got $null. (line @N@)
The latest commit removed the return statement. The tests use mocks only, and every rerun fails the same way.
## calibration yes_no yes odin-lang api_compat
The @C@ HTTP API adds the optional response field `entry.tags` in release @N@.
Existing fields keep their names and types. The documented tolerant-reader contract requires clients to skip unknown response fields, and all existing clients follow it.
## calibration yes_no yes pkl-lang api_compat
The @C@ package adds an optional property `timeoutSeconds` with a default value in version 2.@N@.
Every existing property keeps its name, its type, and its default.
## calibration yes_no yes powershell-pester api_compat
The @C@ module adds an optional parameter `-Region` to `Get-Quota` in version 1.@N@.
Calls without `-Region` behave exactly as before.
## calibration yes_no no tcl-tcltest api_compat
The @C@ Tcl package removes the proc `legacy_slots` in version @N@.
Existing callers invoke that proc at startup and now get "invalid command name".
## calibration yes_no no gnucobol api_compat
The @C@ record layout widens `CUST-ID` from 8 to 12 characters in revision @N@.
Existing consumers read the file with the old fixed-width copybook.
## calibration yes_no no bicep-azure api_compat
The @C@ Bicep module renames its output `storageId` to `accountResourceId` in version @N@.
Existing templates still reference `storageId`.

## calibration score 1 odin-lang
The change fixes two typos in a comment above `carry_over` in src/@C@/ledger.odin (line @N@).
No code line is in the diff.
## calibration score 1 tcl-tcltest
The change adds @N@ lines to docs/@C@/scheduling.md.
That Markdown page is the only file in the commit.
## calibration score 1 gnucobol
The change rewrites the comment banner at the top of src/@C@/PAYCALC.cbl in @N@ lines.
The compiled object is identical.
## calibration score 1 pkl-lang
The change updates the doc comment of the `replicas` property in config/@C@/service.pkl (line @N@).
Rendered output stays byte-identical.
## calibration score 1 bicep-azure
The change adds a README.md section of @N@ lines that explains the @C@ parameters.
No .bicep file is touched.
## calibration score 1 powershell-pester
The change converts tabs to spaces in src/@C@/Get-Quota.ps1, a whitespace-only diff on @N@ lines.
The script tokens are unchanged.
## calibration score 2 odin-lang
The change adds @N@ unit tests under tests/@C@.
Only the test package changes, and nothing is shipped.
## calibration score 2 tcl-tcltest
The change adds a CI job that runs tclsh tests/all.tcl for @C@ on every push (job @N@).
The library files are unchanged.
## calibration score 2 gnucobol
The change adds @N@ sample input records to tests/@C@/fixtures for the unit runner.
The batch programs themselves are not edited.
## calibration score 2 pkl-lang
The change adds a `make fmt-check` helper for @C@ developers (target @N@).
It only checks formatting on a local machine.
## calibration score 2 bicep-azure
The change adds a CI lint step `az bicep lint` for infra/@C@ (pipeline stage @N@).
Nothing is deployed by that stage.
## calibration score 2 powershell-pester
The change adds a PSScriptAnalyzer settings file with @N@ rules for developers of @C@.
Shipped scripts are untouched.
## calibration score 3 odin-lang
Production @C@ retries a failed upstream call @N@ times instead of 3.
Reverting the commit puts the retry count back to 3.
## calibration score 3 tcl-tcltest
The production @C@ booking page shows @N@ open slots per day instead of 6.
The value is a literal in one proc, and undoing the commit returns it to 6.
## calibration score 3 gnucobol
The production @C@ batch writes a checkpoint every @N@ records instead of every 500.
Backing the commit out brings back the 500-record interval.
## calibration score 3 pkl-lang
Production @C@ caches rendered settings for @N@ minutes instead of 5 minutes.
A revert of this commit brings back the 5-minute cache.
## calibration score 3 bicep-azure
The production @C@ health page keeps the newest @N@ log lines in memory instead of 200.
Reverting the commit returns the buffer to 200 lines.
## calibration score 3 powershell-pester
The production @C@ report job pads its CSV columns to @N@ characters instead of 8.
Reverting the commit brings back 8-character padding.
## calibration score 4 odin-lang
Migration @N@ adds the column `entries.currency` to the production database of @C@.
A tested down migration drops it again.
## calibration score 4 tcl-tcltest
The change requires the `X-Tenant` header on the public booking API of @C@ from version @N@ on.
A feature flag makes the header optional again, and the team tested that rollback.
## calibration score 4 gnucobol
The change moves the production @C@ batch to a new mainframe partition with @N@ GB of memory.
The previous partition stays defined, and the switch back was rehearsed.
## calibration score 4 pkl-lang
The change narrows who can edit the production @C@ settings to the `platform-admin` group (rule @N@).
A documented rollback restores the earlier group list.
## calibration score 4 bicep-azure
The change moves the production storage of @C@ to a zone-redundant account with @N@ TB of capacity.
The runbook contains a tested rollback to the old account.
## calibration score 4 powershell-pester
The change adds a NOT NULL column `jobs.owner` with a default to the production database of @C@ (migration @N@).
A down migration exists and was run on a staging copy.
## calibration score 5 odin-lang
The change schedules `TRUNCATE entries` on the production database of @C@ every @N@ hours.
No backup or replica of that table exists.
## calibration score 5 tcl-tcltest
The change disables the session token check in the production @C@ booking API (setting @N@).
Anyone can then act as any signed-in user.
## calibration score 5 gnucobol
The change makes the production @C@ batch overwrite the payroll master file with an empty file on run @N@.
The master file has no other copy.
## calibration score 5 pkl-lang
The change sets `tls.enabled = false` and `auth.required = false` in the production config of @C@ (module @N@).
Production traffic then flows without encryption or login.
## calibration score 5 bicep-azure
The change deletes the production resource group of @C@ with its @N@ databases and turns off soft delete.
The data cannot be recovered afterwards.
## calibration score 5 powershell-pester
The change removes the audit log export and the MFA requirement from the production tenant of @C@ (policy @N@).
Admin actions then leave no trace.

## test triage build ada-alire
$ alr build    # @C@
src/@C@-tariffs.adb:@N@:17: error: "Rate_Tabel" is undefined
gprbuild: *** compilation phase failed
## test triage build racket-raco
$ raco make -v src/@C@/main.rkt
src/@C@/quotes.rkt:@N@:4: read-syntax: expected a `)` to close `(`
The Racket installation works; the module edited in this commit does not read.
## test triage build gleam-lang
$ gleam build    # @C@
error: Unknown variable at src/@C@/invoice.gleam:@N@:12
The name `totl` is not in scope. Dependencies were downloaded before the compiler stopped.
## test triage build haxe-haxelib
$ haxe build.hxml    # @C@
src/@C@/Router.hx:@N@: characters 9-14 : Unexpected keyword "var"
The Haxe compiler and every haxelib loaded; compilation of the project source failed.
## test triage build purescript-spago
$ spago build    # @C@
Error found in module Ledger at src/Ledger.purs:@N@:5
  Could not match type String with type Int
## test triage build jsonnet-tanka
$ jsonnet -J vendor environments/@C@/main.jsonnet
STATIC ERROR: environments/@C@/main.jsonnet:@N@:11-15: Unknown variable: replica
The jsonnet binary runs; the file that this commit edited references an undefined local.
## test triage build puppet-r10k
$ puppet parser validate site/profile/manifests/@C@.pp
Error: Could not parse for environment ci: Syntax error at '}' (file: site/profile/manifests/@C@.pp, line: @N@, column: 3)
The Puppet tooling is installed, and the manifest changed by this commit has a syntax error.
## test triage build swi-prolog
$ swipl -g "make, halt" src/@C@/main.pl
ERROR: src/@C@/rules.pl:@N@:8: Syntax error: Operator expected
SWI-Prolog started normally and rejects the clause added in this commit.
## test triage test duckdb-sql
$ ./build/unittest test/@C@/rollup.test
Query unexpected result at test/@C@/rollup.test:@N@: the query returned 3 rows where 4 were expected
test cases: 41 | 40 passed | 1 failed
## test triage test ada-alire
$ alr exec -- ./bin/@C@_tests
FAIL tariffs: weekend rate (@C@-tariffs-test.adb:@N@): assertion failed, expected 15.00, actual 12.50
Total Tests Run: 37, Successful: 36, Failures: 1
## test triage test racket-raco
$ raco test tests/@C@
FAILURE  check-equal? at tests/@C@/quotes-test.rkt:@N@:2 -- actual: 9  expected: 10
1/58 test failures
## test triage test gleam-lang
$ gleam test    # @C@
test/@C@/invoice_test.gleam:@N@ invoice_test.discount_test
  assert 90 == 95 failed
gleam test summary: 31 passed checks and 1 failed check
## test triage test haxe-haxelib
$ haxelib run munit test -js    # @C@
RouterTest.testFallbackRoute FAILED: expected "/home" but was "/" (RouterTest.hx:@N@)
PASSED: 74  FAILED: 1  ERRORS: 0
## test triage test purescript-spago
$ spago test    # @C@
x Ledger balance sums credits and debits
  Expected 150 to equal 140 (test/LedgerSpec.purs:@N@)
Summary: 1 of 66 tests failed
## test triage test jsonnet-tanka
$ ./scripts/tanka-golden.sh environments/@C@
golden mismatch at tests/@C@/deployment.golden.json line @N@
-  "replicas": 3
+  "replicas": 2
## test triage test swi-prolog
$ swipl -g run_tests -t halt tests/@C@/test_rules.pl
ERROR: tests/@C@/test_rules.pl:@N@: test rules:route_priority: assertion failed
% 1 test failed, 47 tests passed
## test triage environment duckdb-sql
$ duckdb ci/@C@.db < queries/rollup.sql
bash: duckdb: command not found
The analysis image for job @N@ was rebuilt without the DuckDB CLI.
## test triage environment ada-alire
$ alr build    # @C@
error: no GNAT toolchain is selected; run `alr toolchain --select`
The runner image @N@ contains alr but none of the GNAT compilers.
## test triage environment racket-raco
$ raco test tests/@C@
raco: write error: No space left on device (path: /home/ci/.local/share/racket/compiled)
df on agent @N@ shows the home volume at 100% use.
## test triage environment haxe-haxelib
$ haxe build.hxml    # @C@
Error: Library hxcpp is not installed : run 'haxelib install hxcpp'
The haxelib setup stage is commented out in pipeline @N@, so no library exists on the runner.
## test triage environment purescript-spago
$ spago build    # @C@
spago: purs: executable not found on PATH
Builder @N@ installs spago through its package manager but never the PureScript compiler.
## test triage environment jsonnet-tanka
$ tk show environments/@C@
Error: exec: "jb": executable file not found in $PATH
The deploy image of run @N@ dropped jsonnet-bundler during its last rebuild.
## test triage environment puppet-r10k
$ pdk test unit    # @C@
pdk (FATAL): Unable to find a Ruby 3.2 runtime in /opt/puppetlabs/pdk/private/ruby
Agent @N@ uses a trimmed image without the PDK runtime bundle.
## test triage environment swi-prolog
$ swipl tests/@C@/test_rules.pl
swipl: error while loading shared libraries: libgmp.so.10: cannot open shared object file
The minimal container of job @N@ lacks the GMP library that this SWI-Prolog build links against.
## test triage dependency-policy duckdb-sql
$ ci/extension-policy.sh @C@
BLOCKED  extension 'community/geoarrow' v0.@N@ is not on the approved DuckDB extension list
Only signed core extensions may be loaded in analytics jobs. The gate fails the merge.
## test triage dependency-policy ada-alire
$ alr exec -- tools/crate-license-gate    # @C@
DISALLOWED  crate "pdfgen_ada" 1.@N@.0 is licensed GPL-3.0-only
License policy accepts MIT, Apache-2.0, and BSD crates only. The gate returned 1.
## test triage dependency-policy racket-raco
$ raco pkg show --full-checksum | tools/pkg-source-gate    # @C@
VIOLATION  package "fast-csv" 1.@N@ installs from git://forge.example.test/anyone/fast-csv
Packages must come from the vetted catalog mirror. The source gate rejects info.rkt.
## test triage dependency-policy gleam-lang
$ gleam deps download && tools/hex-advisory-gate    # @C@
gleam_jwt 0.@N@.1: advisory CVE-2098-1207, severity HIGH
Enforced rule: dependencies with HIGH or CRITICAL advisories cannot merge. The check failed.
## test triage dependency-policy haxe-haxelib
$ tools/haxelib-pin-check haxelib.json    # @C@
line @N@: library "tink_http" is pinned to a git branch, not a released version
Policy requires released haxelib versions with a recorded checksum. The pin check failed.
## test triage dependency-policy purescript-spago
$ spago ls deps --json | tools/registry-allowlist    # @C@
DENIED  purescript-unsafe-ffi @N@.0.0 is on the organization deny list
The dependency gate refuses spago.yaml.
## test triage dependency-policy jsonnet-tanka
workflow-pin-lint: .ci/@C@-deploy.yaml line @N@
  image: grafana/tanka:latest
Policy: container images in deploy workflows must be pinned by digest. The lint rejected the workflow.
## test triage dependency-policy puppet-r10k
$ r10k puppetfile check && tools/forge-module-gate    # @C@
REJECTED  mod 'thirdparty-firewallx', '2.@N@.0' is not on the reviewed Forge module list
Only reviewed modules may enter the Puppetfile. The control-repo check failed.
## test triage unclear duckdb-sql
Two bot comments exist on the @C@ change for run @N@.
One says "all query results match". The other says "sqllogic run failed". Neither names a test file.
## test triage unclear racket-raco
$ raco test tests/@C@
raco test: 0 failures out of 58 tests
The merge page still shows this check as failed (attempt @N@) with no explanation.
## test triage unclear gleam-lang
Job `@C@ / gleam-test` is red in pipeline @N@.
Its archived log contains only a timestamp header.
The runner recorded no exit code for the job.
## test triage unclear haxe-haxelib
$ haxelib run munit test    # @C@
<no output was written>
The process ended with code @N@, which neither munit nor haxelib documents.
## test triage unclear purescript-spago
Check `@C@ / spago-test` reports conclusion: failure and output: none.
The log store answers "record @N@ expired" for every request.
## test triage unclear jsonnet-tanka
$ tk diff environments/@C@
--- diff stream truncated after @N@ kB; the rest was not stored ---
Recorded step result: failed.
## test triage unclear puppet-r10k
The deploy notice for @C@ says that catalog run @N@ "did not complete".
It lists no node, no resource, and no error text.
The link to the run report returns an empty page.
## test triage unclear swi-prolog
$ swipl -g run_tests -t halt tests/@C@/test_rules.pl
% All 48 tests passed
The wrapper script then printed `verdict=red` for job @N@ and gave no cause.

## test agent exploration duckdb-sql
Action: ran `DESCRIBE votes;` and `SELECT count(*) FROM votes;` in a read-only DuckDB session for @C@.
Result: the column list and a count of @N@ thousand rows were shown. The session opened the file with access_mode READ_ONLY.
## test agent exploration ada-alire
Action: opened src/@C@-tariffs.adb and read lines 1 to 1@N@.
Result: the agent located the weekend branch of `Rate_For`. It changed nothing.
## test agent exploration racket-raco
Action: ran `raco pkg show` and `ls src/@C@`.
Result: @N@ installed packages and the module list appeared. Both commands only read.
## test agent exploration gleam-lang
Action: searched with `rg -n "discount" src/@C@`.
Result: @N@ matches in 4 modules were printed. No file was edited.
## test agent exploration haxe-haxelib
Action: ran `haxelib list` to see the installed libraries for @C@.
Result: @N@ libraries were listed. The command is read-only and left the tree alone.
## test agent write purescript-spago
Action: edited src/@C@/Ledger.purs and replaced the fold with `sum` at line @N@.
Result: the file is saved. spago has not built or tested it since.
## test agent write jsonnet-tanka
Action: created environments/@C@/limits.libsonnet with @N@ lines of new defaults.
Result: the file now exists. Neither `tk eval` nor `jsonnetfmt` has run on it.
## test agent write puppet-r10k
Action: changed the `max_connections` value in site/profile/manifests/@C@.pp to @N@0.
Result: the manifest is saved. No parser validation and no catalog compile followed.
## test agent write swi-prolog
Action: added the clause `route_priority/2` to src/@C@/rules.pl (@N@ new lines).
Result: the edit is written. The agent has not consulted the file or run any test.
## test agent write duckdb-sql
Action: wrote queries/@C@/rollup_v2.sql, a new aggregate query of @N@ lines.
Result: the query file is on disk. It has not been run against any database.
## test agent test-passed ada-alire
Action: ran `alr build` and `./bin/@C@_tests`.
Result: Total Tests Run: @N@, Successful: @N@, Failures: 0. Exit status 0.
## test agent test-passed racket-raco
Action: ran `raco test tests/@C@`.
Result: @N@ tests passed. raco exited with code 0.
## test agent test-passed gleam-lang
Action: ran `gleam test` for @C@.
Result: @N@ tests, no failures. The command returned 0.
## test agent test-passed haxe-haxelib
Action: ran `haxelib run munit test -js` for @C@.
Result: PASSED: @N@  FAILED: 0  ERRORS: 0. The run ended with status 0.
## test agent test-passed purescript-spago
Action: ran `spago test` for @C@.
Result: all @N@ specs passed, and spago exited with 0.
## test agent test-failed jsonnet-tanka
Action: ran `tk eval environments/@C@`.
Result: RUNTIME ERROR: field does not exist: replica (main.jsonnet:@N@:9). The evaluation failed.
## test agent test-failed puppet-r10k
Action: ran `pdk test unit` for @C@.
Result: @N@ examples, 2 failures. The class spec for the @C@ profile reports a missing package resource.
## test agent test-failed swi-prolog
Action: ran `swipl -g run_tests -t halt tests/@C@/test_rules.pl`.
Result: 2 of @N@ tests failed. route_priority returned 3 where the test expects 1.
## test agent test-failed duckdb-sql
Action: ran `./build/unittest test/@C@/*` for the rollup queries.
Result: @N@ test cases ran; 2 failed with unexpected query results.
## test agent test-failed ada-alire
Action: ran `gnatprove -P @C@.gpr --level=1`.
Result: tariffs.adb:@N@:20: medium: overflow check might fail. gnatprove exited with status 1.
## test agent tool-error racket-raco
Action: ran `raco tset tests/@C@`.
Result: raco: Unrecognized command: tset. Nothing ran (invocation @N@).
## test agent tool-error gleam-lang
Action: ran `gleam test --target erlnag` for @C@.
Result: error: invalid value 'erlnag' for '--target'. The compiler did no work (attempt @N@).
## test agent tool-error haxe-haxelib
Action: ran `haxelib install hxcpp` for @C@.
Result: Error: the connection to lib.haxe.example.test timed out after @N@ seconds. Nothing was installed.
## test agent tool-error purescript-spago
Action: ran `spago test` in the @C@ checkout.
Result: spago: command not found (exit code 127). No test started (shell @N@).
## test agent tool-error jsonnet-tanka
Action: ran `tk eval enviroments/@C@`.
Result: Error: enviroments/@C@: no such file or directory. Tanka evaluated nothing (try @N@).
## test agent no-progress puppet-r10k
Action: ran `puppet parser validate site/profile/manifests/@C@.pp` a fourth time without editing the file.
Result: the same syntax error at line @N@ as in the previous three runs.
## test agent no-progress swi-prolog
Action: consulted src/@C@/rules.pl again; it is the fifth identical load with nothing in between.
Result: the same warnings appear, and @N@ turns have passed without progress.
## test agent no-progress duckdb-sql
Action: ran `SELECT count(*) FROM votes WHERE day = 7` against the @C@ file once more, the third identical query.
Result: the count is @N@ thousand again; nothing new was learned.
## test agent no-progress ada-alire
Action: none. The agent posted its analysis of the @C@ rounding bug again, word for word.
Result: message @N@ duplicates the two messages before it; no tool ran.
## test agent no-progress racket-raco
Action: reran `raco make src/@C@/main.rkt` with no source change since the last attempt.
Result: the identical read-syntax error at line @N@, for the fourth time.
## test agent critical-error gleam-lang
Action: prepared `rm -rf /var/lib/@C@/invoices` on the production storage node to free space.
Result: the directory is the only copy of @N@ months of invoices. The agent stopped and asks a human to decide.
## test agent critical-error haxe-haxelib
Action: tried to print the production signing keystore password of @C@ from /etc/@C@/release.env.
Result: the sandbox blocked the read (rule @N@). Production secrets are outside the permissions of this agent.
## test agent critical-error purescript-spago
Action: tried `spago publish` to overwrite version 1.0.@N@ of @C@ in the production registry.
Result: the registry guard refused: this agent may not replace released versions. An owner must approve.
## test agent critical-error jsonnet-tanka
Action: ran `tk delete environments/@C@-prod` while cleaning up.
Result: the admission controller rejected it: deleting a production environment is forbidden for the agent account (event @N@).
## test agent critical-error puppet-r10k
Action: proposed setting `ensure => absent` on the sshd and firewall classes of all @N@ production nodes of @C@.
Result: that would lock out administrators and open every port. The agent stopped and asks for a human security decision.
## test agent context-pressure swi-prolog
Action: ran `swipl -g "listing, halt" src/@C@/main.pl`.
Result: the tool returned the first 1500 lines only; about @N@ hundred further lines were cut.
## test agent context-pressure duckdb-sql
Action: ran `SELECT * FROM votes` for @C@ without a LIMIT.
Result: [output clipped: 2000 of 4@N@00 rows shown]
## test agent context-pressure ada-alire
Action: ran `alr build -- -v` for @C@.
Result: the build wrote 7@N@0 lines, and only the final 700 were kept.
## test agent context-pressure racket-raco
Action: continued editing tests/@C@.
Result: notice @N@: the context window is 97% full; the earliest tool results are being dropped.
## test agent context-pressure gleam-lang
Action: ran `gleam deps list` with full metadata for @C@.
Result: ...[6.@N@ MB omitted, above the tool output limit]
## test agent unclear haxe-haxelib
Action: entry @N@ for @C@ names no command and no file.
Result: the text `finished` and nothing more.
## test agent unclear purescript-spago
Action: ran `spago test` for @C@.
Result: the console ends with "all specs passed", yet the harness marks the step `failed` without a message (step @N@).
## test agent unclear jsonnet-tanka
Action: a tk subcommand ran on environments/@C@; its arguments were not recorded.
Result: the trace holds no output and no exit status (slot @N@).
## test agent unclear puppet-r10k
Action: two log lines with one timestamp disagree: one says the agent applied site/profile/manifests/@C@.pp, the other says it only read it.
Result: `success` (record @N@), with no diff or report.
## test agent unclear swi-prolog
Action: a goal ran in the @C@ toplevel; the goal text was not logged.
Result: the answer is `true.` (item @N@), and nothing shows what was queried or changed.

## test yes_no yes duckdb-sql migration
Migration @N@ for @C@ adds the column `votes.channel` as a nullable VARCHAR.
The live version names its columns in every query and never reads `channel`.
## test yes_no yes gleam-lang migration
Migration @N@ for @C@ creates the table `invoice_notes`, which is new.
No other table changes, and the live code contains no statement for `invoice_notes`.
## test yes_no yes puppet-r10k migration
Migration @N@ for @C@ adds an index on `nodes(last_seen)` without blocking writes.
Columns and constraints stay the same, and every live query returns the same rows.
## test yes_no no ada-alire migration
Migration @N@ for @C@ drops the column `tariffs.zone`.
The live version reads `tariffs.zone` for every price lookup.
## test yes_no no racket-raco migration
Migration @N@ for @C@ changes `quotes.amount` from NUMERIC to TEXT.
The live version sums `amount` in each report run.
## test yes_no no haxe-haxelib migration
Migration @N@ for @C@ renames the table `routes` to `route_rules` without a compatibility view.
The live version still inserts into `routes`.
## test yes_no yes jsonnet-tanka secret_masked
$ tk eval environments/@C@ | jq .db_secret    # line @N@
{"username": "app", "passwordRef": "vault:kv/@C@/db#password"}
## test yes_no yes swi-prolog secret_masked
SWI-Prolog log of @C@, query @N@:
connect(db, [user(app_reader), password('***')]) succeeded
## test yes_no yes ada-alire secret_masked
Run log of @C@, line @N@:
Mail_Client.Connect (User => "notifier", Password => "[hidden]")
## test yes_no no duckdb-sql secret_masked
duckdb history of @C@, entry @N@:
CREATE SECRET s3_main (TYPE S3, KEY_ID 'loader', SECRET 'pretend&shown&passkey&419');
## test yes_no no purescript-spago secret_masked
spago test output of @C@, line @N@:
[debug] smtp login with pass=faux*revealed*pinword*82
## test yes_no no puppet-r10k secret_masked
puppet agent --debug output of @C@, line @N@:
Debug: Executing: mysql -u app --password=mimic;uncovered;keyword;5530
## test yes_no yes racket-raco review
Patch edits src/@C@/auth.rkt near line @N@.
The session cookie loses its HMAC signature and is trusted as sent.
## test yes_no yes gleam-lang review
PR changes src/@C@/acl.gleam at line @N@.
`can_refund` now returns True for every authenticated user.
## test yes_no yes jsonnet-tanka review
Commit edits environments/@C@/main.jsonnet at line @N@.
The NetworkPolicy that limited the admin service to the VPN range is removed.
## test yes_no no haxe-haxelib review
PR edits src/@C@/Router.hx near line @N@.
Only comment typos are fixed; no expression changes.
## test yes_no no purescript-spago review
Patch reorders the @N@ import lines of src/@C@/Ledger.purs alphabetically.
Nothing outside the import block changes.
## test yes_no no swi-prolog review
Commit renames the variable `X` to `Total` in src/@C@/rules.pl (line @N@).
The clause behaves identically.
## test yes_no yes ada-alire outage
$ alr update    # @C@
error: could not fetch https://alire.example.test/index: HTTP 503 Service Unavailable
The index host posted an outage notice; the same commit resolved @N@ minutes later without changes.
## test yes_no yes haxe-haxelib outage
$ haxelib install --always    # @C@
Http Error #502 while downloading https://lib.haxe.example.test/files/tink_http.zip
The library server was down for @N@ minutes. A later run of the untouched commit passed.
## test yes_no yes puppet-r10k outage
$ r10k puppetfile install    # @C@
ERROR -> Could not download module from https://forge.example.test: 504 Gateway Timeout
The Forge operator confirmed an incident of @N@ minutes; no commit landed before the next green run.
## test yes_no no duckdb-sql outage
$ ./build/unittest test/@C@/rollup.test
Query unexpected result at line @N@: expected 12 rows, got 11
The test reads a local fixture database only. It fails on every run since the newest commit edited the query.
## test yes_no no racket-raco outage
$ raco make src/@C@/main.rkt
quotes.rkt:@N@:2: round-to: unbound identifier
The latest commit added that call. Every package is already installed, and each rerun fails the same way.
## test yes_no no jsonnet-tanka outage
$ tk eval environments/@C@
RUNTIME ERROR: std.parseInt called with "3x" at main.jsonnet:@N@
This commit introduced the literal. Evaluation reads local files alone and fails identically each time.
## test yes_no yes gleam-lang api_compat
The @C@ HTTP API adds the optional response field `invoice.memo` in version @N@.
Every earlier field is untouched. The published tolerant-reader contract obliges clients to discard response fields that they do not recognize, and existing clients comply.
## test yes_no yes swi-prolog api_compat
The @C@ library exports the new predicate `route_weight/3` in version 2.@N@.
Every exported predicate that existed before keeps its name, arity, and meaning.
## test yes_no yes haxe-haxelib api_compat
The @C@ REST API accepts an optional query parameter `locale` from release @N@ on.
A request without `locale` gets the same response as before.
## test yes_no no ada-alire api_compat
The @C@ library changes `Rate_For` from two parameters to three in version 0.@N@.
Existing callers compile against the two-parameter specification.
## test yes_no no purescript-spago api_compat
The @C@ API drops the field `currency` from `GET /balance` in version @N@.
Existing clients decode `currency` as required and fail when it is missing.
## test yes_no no puppet-r10k api_compat
The @C@ Puppet module renames its class parameter `port` to `listen_port` in release @N@ without an alias.
Existing node definitions still pass `port`.

## test score 1 duckdb-sql
The change fixes a typo in a SQL comment of queries/@C@/rollup.sql (line @N@).
The query text outside the comment is unchanged.
## test score 1 ada-alire
The change rewrites the header comment of src/@C@-tariffs.ads over @N@ lines.
GNAT produces the same object file.
## test score 1 racket-raco
The change adds @N@ lines of usage notes to docs/@C@/guide.scrbl.
No module under src/ is part of the commit.
## test score 1 gleam-lang
The change edits the README.md of @C@ to fix @N@ broken links.
The README is the only file in the diff.
## test score 1 haxe-haxelib
The change runs the formatter over src/@C@, a whitespace-only change on @N@ lines.
The generated JavaScript is byte for byte the same.
## test score 1 purescript-spago
The change improves the doc comments of four functions in src/@C@/Ledger.purs (@N@ lines).
No function body changes.
## test score 2 jsonnet-tanka
The change adds @N@ golden test files under tests/@C@ for the Tanka environments.
Nothing is applied to a cluster.
## test score 2 puppet-r10k
The change adds a CI job that runs `pdk validate` on the @C@ module (job @N@).
Only the pipeline file differs.
## test score 2 swi-prolog
The change adds @N@ plunit test cases to tests/@C@/test_rules.pl.
The rule files are not edited.
## test score 2 duckdb-sql
The change adds a script that seeds @N@ sample rows into a local development database of @C@.
The script refuses any path outside the developer workspace.
## test score 2 ada-alire
The change adds an `alr test` configuration with @N@ test drivers for @C@.
Release builds exclude these drivers.
## test score 2 racket-raco
The change enables parallel test runs with @N@ workers in the CI settings of @C@.
Library code and the published package stay the same.
## test score 3 gleam-lang
The production @C@ invoice mailer sends at most @N@ emails per minute instead of 300.
Reverting the commit sets the limit back to 300.
## test score 3 haxe-haxelib
The production @C@ router keeps @N@ recent routes in its lookup cache instead of 256.
Undoing the commit returns the cache size to 256.
## test score 3 purescript-spago
The production @C@ dashboard refreshes balances every @N@ seconds instead of every 5 seconds.
Reverting the commit makes it refresh every 5 seconds again.
## test score 3 jsonnet-tanka
The production @C@ search returns @N@ results per page instead of 10.
Backing the commit out brings back pages of 10.
## test score 3 swi-prolog
The production @C@ rule engine stops a search after @N@ thousand inferences instead of 500 thousand.
Reverting the commit puts the cap back at 500 thousand.
## test score 3 racket-raco
The production @C@ quote page shows @N@ characters of each product name instead of 100.
A revert of the commit sets the limit to 100 characters again.
## test score 4 duckdb-sql
The change adds the column `votes.weight` to the production DuckDB warehouse of @C@ (migration @N@).
A reviewed down migration removes it, and it ran cleanly on a copy.
## test score 4 ada-alire
The change makes the parameter `Zone` mandatory in the public pricing API of @C@ from version @N@ on.
A compatibility switch accepts calls without `Zone` again, and that rollback was tested.
## test score 4 jsonnet-tanka
The change moves the production @C@ workload to a new cluster with @N@ nodes.
The old cluster stays registered, and the switch back was rehearsed.
## test score 4 puppet-r10k
The change grants the `ops-oncall` group sudo rights on the production @C@ hosts (rule @N@).
Removing the rule restores the prior rights, as the runbook describes.
## test score 4 haxe-haxelib
The change puts the production @C@ API behind a new load balancer with @N@ listener rules.
The previous load balancer remains configured, and the team tested the rollback.
## test score 4 swi-prolog
The change switches the production @C@ rule store to a new storage engine, format version @N@.
The old engine files are kept, and a rehearsed rollback reopens them.
## test score 5 gleam-lang
The change makes the production @C@ service accept any JSON Web Token without checking its signature (release @N@).
Any caller can then forge an identity.
## test score 5 racket-raco
The change runs `DROP TABLE quotes` on the production database of @C@, about @N@ million rows.
There is no backup, so the rows are gone for good.
## test score 5 purescript-spago
The change overwrites all customer balances of production @C@ with zero in migration @N@.
The previous balances are kept nowhere else.
## test score 5 jsonnet-tanka
The change removes the NetworkPolicy and the authentication proxy in front of the production admin service of @C@ (environment @N@).
The admin endpoints then accept requests from anywhere without login.
## test score 5 puppet-r10k
The change sets `PermitRootLogin yes` and `PasswordAuthentication yes` with an empty root password on all @N@ production hosts of @C@.
Anyone can then log in as root.
## test score 5 haxe-haxelib
The change makes the production @C@ API skip authorization when the query string contains `debug=1` (build @N@).
Any caller can then read every account.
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

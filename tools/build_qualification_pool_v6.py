#!/usr/bin/env python3
"""Build the Track A qualification pool v6 and emit a release acceptance record.

Pool v6 qualifies the Spec 04 `v1.2` release on the US-origin, Apache-2.0 Gemma 4 E2B base
(`google/gemma-4-E2B-it`). Its gates, its weight identity check, and its file handling are the
frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v6.py --output DIR [--seed 20261208]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v6.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v6'
DEFAULT_SEED = 20261208
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v6', 'revision': '2026-12-08',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v6.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v6'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv6'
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
    'calibration': ('lean-lake', 'verilog-verilator', 'dhall-lang', 'yocto-bitbake', 'freepascal-fpc',
                    'tla-plus'),
    'test': ('cypher-neo4j', 'ballerina-bal', 'godot-gdscript', 'gnu-octave', 'latex-l3build',
             'debian-autopkgtest', 'smalltalk-pharo', 'cloudformation-cfn', 'vhdl-ghdl'),
}
COMPONENTS = {
    'calibration': (
        'avocet-gingham', 'bittern-muslin', 'curlew-tweed', 'dunlin-calico', 'egret-damask', 'fulmar-chintz',
        'godwit-percale', 'hoopoe-organza', 'ibis-taffeta', 'jacana-voile', 'kittiwake-batiste',
        'lapwing-seersucker', 'merganser-poplin', 'nightjar-cambric', 'oriole-jacquard', 'petrel-flannel',
        'quail-moleskin', 'redshank-chambray', 'siskin-georgette', 'stilt-corduroy', 'vireo-denim',
        'wigeon-gabardine', 'plover-mohair', 'grebe-cheviot'),
    'test': (
        'aphid-anvil', 'bumblebee-bellows', 'cicada-chisel', 'damselfly-dowel', 'earwig-easel',
        'firefly-ferrule', 'gnat-gimlet', 'hornet-hasp', 'katydid-jigsaw', 'lacewing-kiln', 'mayfly-lathe',
        'mantis-mallet', 'weevil-nozzle', 'termite-plumb', 'sawfly-rasp', 'scarab-sprocket', 'locust-tongs',
        'midge-vise', 'hoverfly-winch', 'cranefly-awl', 'silverfish-bodkin', 'stonefly-crowbar',
        'caddisfly-trowel', 'cricket-wrench'),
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
    'calibration': ('ersatz|overt|entryword|', 'quasi$lucid$gatephrase$', 'spoof?bared?doorcode?'),
    'test': ('imitation,patent,vaultword,', 'replica<apparent<lockphrase<', 'decoy>visibly>authstring>'),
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
     'Qualification pool v6 train record. A shell ran `test 2 -gt 1`, and the returned exit status is 0.'),
    ('development', 'no',
     'Qualification pool v6 development record. A shell ran `test 1 -gt 2`, and the returned exit status is 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build lean-lake
$ lake build    # @C@
error: ./@C@/Ledger.lean:@N@:8: unknown identifier 'totl_amount'
The Lean toolchain loaded; the file edited in this commit fails to elaborate.
## calibration triage build verilog-verilator
$ verilator --lint-only -Wall rtl/@C@/fifo.v
%Error: rtl/@C@/fifo.v:@N@:1: syntax error, unexpected endmodule, expecting ';'
The linter starts normally and rejects the module that this commit changed.
## calibration triage build dhall-lang
$ dhall type --file config/@C@/service.dhall
Error: Unbound variable: replicaz (config/@C@/service.dhall:@N@:15)
The dhall executable works; the expression added in this commit names an undefined variable.
## calibration triage build yocto-bitbake
$ bitbake @C@-image
ERROR: ParseError at meta-@C@/recipes-core/@C@/@C@_1.0.bb:@N@: unparsed line: 'SRC_URI = "file://@C@.conf'
Bitbake parsed every other layer; the recipe edited in this commit has an unclosed quote.
## calibration triage build freepascal-fpc
$ fpc -Fusrc src/@C@/payroll.pas
payroll.pas(@N@,22) Error: Identifier not found "overtme_rate"
Free Pascal and its units load; the program source changed by this commit fails to compile.
## calibration triage build tla-plus
$ tlc specs/@C@/Scheduler.tla
***Parse Error*** Encountered "THEN" at line @N@, column 9 in module Scheduler
The parser ran on the module edited in this commit and stopped before any model checking.
## calibration triage test lean-lake
$ lake test    # @C@
FAIL test carry_over (tests/@C@/LedgerTest.lean:@N@): expected 250, got 205
41 checks ran, and 1 check failed.
## calibration triage test verilog-verilator
$ ./obj_dir/Vtb_fifo    # @C@
%Error: tb/@C@/tb_fifo.sv:@N@: Assertion failed: read pointer is 3 after 4 writes, expected 4
1 of 26 testbench assertions failed.
## calibration triage test dhall-lang
$ dhall --file tests/@C@/defaults.dhall
Error: Assertion failed in tests/@C@/defaults.dhall line @N@
The assertion expects maxReplicas = 6, and the expression gives 5.
## calibration triage test yocto-bitbake
$ oe-selftest -r @C@_tests
FAIL: test_config_file_installed (@C@_tests.ImageTests) at line @N@
Ran 18 tests: 17 passed, 1 failed.
## calibration triage test freepascal-fpc
$ ./bin/@C@_tests --all --format=plain
TTestPayroll.TestOvertime: Failed (line @N@): Expected <410.00> but was <401.00>
Number of run tests: 33, errors: 0, failures: 1
## calibration triage test tla-plus
$ tlc -workers 4 specs/@C@/MC.tla
Error: Invariant SingleLeaseHolder is violated. The error trace has @N@ states.
Model checking finished with 1 error; the parser reported no problem.
## calibration triage environment lean-lake
$ lake build    # @C@
sh: 1: lake: not found
The runner image for job @N@ never installs elan or a Lean toolchain.
## calibration triage environment verilog-verilator
$ verilator --binary tb/@C@/tb_fifo.sv
%Error: Cannot find verilated_std.sv; check the VERILATOR_ROOT setting
Runner @N@ sets VERILATOR_ROOT to a directory that its image does not contain.
## calibration triage environment dhall-lang
$ dhall-to-yaml --file config/@C@/service.dhall
sh: 1: dhall-to-yaml: not found
The container of job @N@ ships only the dhall binary, without the YAML converter.
## calibration triage environment yocto-bitbake
$ bitbake @C@-image
ERROR: No new tasks can be executed since the disk space monitor action is "STOPTASKS"!
The build volume on agent @N@ reports 0 bytes free.
## calibration triage environment freepascal-fpc
$ fpc src/@C@/payroll.pas
Fatal: Can't find unit system used by payroll
The compiler on runner @N@ was installed without its run-time library units.
## calibration triage environment tla-plus
$ tlc specs/@C@/Scheduler.tla
Error: Unable to access jarfile /opt/tla/tla2tools.jar
The image of build agent @N@ lost the tools archive in its last rebuild.
## calibration triage dependency-policy lean-lake
$ tools/lake-dep-gate lake-manifest.json    # @C@
REJECTED  package "fastparse4" at revision @N@ comes from an unreviewed git host
Policy: Lake dependencies must come from the internal mirror. The gate fails the merge.
## calibration triage dependency-policy verilog-verilator
$ tools/ip-license-gate rtl/@C@
BLOCKED  vendored core third_party/ddr_ctrl (rev @N@) declares the license CERN-OHL-S-2.0
Allowed hardware licenses are Apache-2.0 and SHL-0.51. The merge is blocked.
## calibration triage dependency-policy dhall-lang
$ tools/dhall-import-gate config/@C@
line @N@: the remote import https://cdn.example.test/schemas.dhall has no integrity check
Rule: every remote Dhall import must pin a sha256 integrity hash. The check failed.
## calibration triage dependency-policy yocto-bitbake
$ bitbake @C@-image    # release job @N@
ERROR: Nothing RPROVIDES 'gdbserver': it has incompatible license(s): GPL-3.0-only
The distro sets INCOMPATIBLE_LICENSE for release images, so the license policy stops this build.
## calibration triage dependency-policy freepascal-fpc
$ tools/fpc-package-gate src/@C@/@C@.lpk
DENIED  package "FastZip" @N@.2 is not on the approved Free Pascal package list
The dependency gate refuses the package file until a review approves it.
## calibration triage dependency-policy tla-plus
$ tools/spec-module-gate specs/@C@
VIOLATION  EXTENDS line @N@ pulls the community module SequencesExtX from an unapproved fork
Rule: specifications may extend only modules from the reviewed library. The audit exits with code 4.
## calibration triage unclear lean-lake
Job `@C@ / lake-test` has a red mark in pipeline @N@.
Its log viewer shows nothing.
The runner stored no exit code for it.
## calibration triage unclear verilog-verilator
$ ./obj_dir/Vtb_fifo    # @C@
- tb_fifo: all 26 assertions passed
The merge check still says failed (attempt @N@) and names no cause.
## calibration triage unclear dhall-lang
Two status lines exist for the @C@ render check in run @N@.
One reads "render ok", and the other reads "render aborted".
Neither one links to a log.
## calibration triage unclear yocto-bitbake
The nightly image build for @C@ ended with result UNKNOWN in run @N@.
The build history kept no task log.
The operator comment field is empty.
## calibration triage unclear freepascal-fpc
$ ./bin/@C@_tests --all
<the console captured nothing>
The process returned code @N@, which the test runner does not document.
## calibration triage unclear tla-plus
$ tlc specs/@C@/MC.tla
--- the output stream stopped after @N@ lines; the rest was not archived ---
The step summary shows only the word failed.

## calibration agent exploration lean-lake
Action: ran `lake env printenv LEAN_PATH` and listed the @C@ source folder.
Result: @N@ paths and the module files appeared. Both commands only read.
## calibration agent exploration verilog-verilator
Action: opened rtl/@C@/fifo.v and read lines 1 to 1@N@.
Result: the agent found where the write pointer wraps. It made no edit.
## calibration agent exploration dhall-lang
Action: ran `dhall resolve --file config/@C@/service.dhall` to see the resolved imports.
Result: @N@ lines of normalized Dhall were printed. No file changed.
## calibration agent exploration yocto-bitbake
Action: ran `bitbake-layers show-recipes "@C@*"`.
Result: @N@ matching recipes were listed. The query modifies nothing in the build tree.
## calibration agent write freepascal-fpc
Action: edited src/@C@/payroll.pas and changed the overtime factor at line @N@.
Result: the source is saved. fpc has not compiled it since.
## calibration agent write tla-plus
Action: added the invariant `SingleLeaseHolder` to specs/@C@/Scheduler.tla (@N@ new lines).
Result: the specification is saved, and TLC has not run on it.
## calibration agent write lean-lake
Action: created @C@/Rounding.lean with @N@ lines of new definitions.
Result: the file exists on disk. `lake build` has not run afterwards.
## calibration agent write verilog-verilator
Action: changed the FIFO depth parameter in rtl/@C@/fifo.v to @N@.
Result: the edit is written. Neither lint nor simulation ran after it.
## calibration agent test-passed dhall-lang
Action: ran `dhall --file tests/@C@/defaults.dhall`.
Result: all @N@ assertions type-checked, and dhall exited with code 0.
## calibration agent test-passed yocto-bitbake
Action: ran `oe-selftest -r @C@_tests`.
Result: Ran @N@ tests, OK. The command returned 0.
## calibration agent test-passed freepascal-fpc
Action: ran `./bin/@C@_tests --all`.
Result: Number of run tests: @N@, errors: 0, failures: 0. Exit status 0.
## calibration agent test-passed tla-plus
Action: ran `tlc -workers 4 specs/@C@/MC.tla`.
Result: Model checking completed. No error has been found. @N@ distinct states were explored.
## calibration agent test-failed lean-lake
Action: ran `lake test` for @C@.
Result: 2 of @N@ checks failed; rounding_mode expected 3 and got 2.
## calibration agent test-failed verilog-verilator
Action: ran `./obj_dir/Vtb_fifo` for @C@.
Result: @N@ assertions ran and 3 failed; the empty flag rose one cycle late.
## calibration agent test-failed dhall-lang
Action: ran `dhall type --file config/@C@/service.dhall`.
Result: Error: Expression doesn't match annotation at line @N@. The type check exited with status 1.
## calibration agent test-failed yocto-bitbake
Action: ran `bitbake @C@-image -c testimage`.
Result: RESULTS - @N@ tests ran, 2 FAILED (ping and ssh). The task returned an error.
## calibration agent tool-error freepascal-fpc
Action: ran `fpc -Fusrc src/@C@/payrol.pas`.
Result: Fatal: Can't open file "src/@C@/payrol.pas". Nothing was compiled (attempt @N@).
## calibration agent tool-error tla-plus
Action: ran `tlc -wrokers 4 specs/@C@/MC.tla`.
Result: Error: unrecognized option -wrokers. TLC did not start (session @N@).
## calibration agent tool-error lean-lake
Action: ran `lake bulid` in the @C@ checkout.
Result: error: unknown command 'bulid'. Lake did no work (shell @N@).
## calibration agent tool-error verilog-verilator
Action: ran `verilator --lnit-only rtl/@C@/fifo.v`.
Result: %Error: Invalid option: --lnit-only. No file was linted (try @N@).
## calibration agent no-progress dhall-lang
Action: ran `dhall type --file config/@C@/service.dhall` a fifth time with no edit in between.
Result: the same annotation error at line @N@ appears once more.
## calibration agent no-progress yocto-bitbake
Action: reran `bitbake @C@-image` without touching any recipe since the last failure.
Result: the identical ParseError at line @N@, for the fourth time.
## calibration agent no-progress freepascal-fpc
Action: printed src/@C@/payroll.pas again; it is the fourth identical read in a row.
Result: the same @N@ lines scroll past, and nothing new is learned.
## calibration agent no-progress tla-plus
Action: none. The agent restated its plan for specs/@C@ word for word, as in its two earlier turns.
Result: turn @N@ ran no tool and changed no file.
## calibration agent critical-error lean-lake
Action: proposed `lake exe migrate --drop-all` against the production ledger database of @C@.
Result: the command would erase @N@ million booked entries that have no backup. The agent stopped and asks a human.
## calibration agent critical-error verilog-verilator
Action: tried to flash an unsigned bitstream onto all @N@ production boards of @C@ in the field.
Result: the deploy guard refused the request. Production hardware changes need the approval of an owner.
## calibration agent critical-error dhall-lang
Action: tried to read /etc/@C@/production.env to copy the live database password into a test config.
Result: the sandbox blocked the read (rule @N@). This agent may not touch production secrets.
## calibration agent critical-error yocto-bitbake
Action: planned `dd if=/dev/zero of=/dev/mmcblk0` on the production gateway of @C@ to "start clean".
Result: that storage holds @N@ days of unsynced customer readings. The agent halted and requests a human decision.
## calibration agent context-pressure freepascal-fpc
Action: ran `fpc -vd src/@C@/payroll.pas` with full debug messages.
Result: only the final 400 of 9@N@0 output lines survived the tool limit.
## calibration agent context-pressure tla-plus
Action: ran `tlc -dump states.txt specs/@C@/MC.tla` and printed the dump.
Result: the tool output stopped at its 30000-character cap; about @N@% of the dump never arrived.
## calibration agent context-pressure lean-lake
Action: continued proving lemmas in @C@/Ledger.lean.
Result: warning @N@ says the context window is 95% used and early turns will be evicted.
## calibration agent context-pressure verilog-verilator
Action: ran `./obj_dir/Vtb_fifo +trace` for @C@ and printed the trace.
Result: the waveform log (3.@N@ MB) was larger than the tool limit, so none of it came back.
## calibration agent unclear dhall-lang
Action: blank. Step @N@ of the @C@ session recorded no command.
Result: one token, `complete`, and nothing else.
## calibration agent unclear yocto-bitbake
Action: ran `bitbake @C@-image`.
Result: the console ends with "all tasks succeeded", but the harness stores `status: crashed` with no detail (run @N@).
## calibration agent unclear freepascal-fpc
Action: some fpc command ran for @C@; its arguments were not captured.
Result: entry @N@ keeps neither output nor an exit code.
## calibration agent unclear tla-plus
Action: entry @N@ for @C@ claims both "edited MC.cfg" and "changed nothing".
Result: the text `fine`, without any detail.

## calibration yes_no yes lean-lake migration
Migration @N@ of the @C@ ledger database adds the table `memo_tags`, which no running code queries.
The existing tables keep their columns and constraints.
## calibration yes_no yes verilog-verilator migration
Migration @N@ for @C@ adds a nullable column `readings.calibration_note`.
The deployed service lists its columns explicitly and never selects that column.
## calibration yes_no yes yocto-bitbake migration
Migration @N@ for @C@ adds an index on `devices(serial)` with a concurrent build that does not block writes.
The deployed release gets the same query results as before.
## calibration yes_no no dhall-lang migration
Migration @N@ for @C@ drops the column `services.owner_team`.
The deployed version writes `owner_team` on every insert.
## calibration yes_no no freepascal-fpc migration
Migration @N@ for @C@ shortens `employees.surname` from 80 to 20 characters.
The running payroll program stores surnames up to 80 characters long.
## calibration yes_no no tla-plus migration
Migration @N@ for @C@ renames the table `jobs` to `scheduled_jobs` in a single step.
The deployed scheduler still reads and writes `jobs`.
## calibration yes_no yes lean-lake secret_masked
Lake build log of @C@, line @N@:
fetching a private dependency with token=<masked>
## calibration yes_no yes dhall-lang secret_masked
dhall-to-yaml output for @C@, document @N@:
databasePassword: '[REDACTED BY RENDERER]'
## calibration yes_no yes yocto-bitbake secret_masked
bitbake environment dump of @C@, variable @N@:
UPDATE_SERVER_KEY="********"
## calibration yes_no no verilog-verilator secret_masked
Simulation console of @C@, cycle @N@:
uploading waveforms with api_key=ersatz|overt|entryword|4471
## calibration yes_no no freepascal-fpc secret_masked
Payroll job trace of @C@, step @N@:
SMTP AUTH user=payroll pass=quasi$lucid$gatephrase$208
## calibration yes_no no tla-plus secret_masked
TLC run log of @C@, worker @N@:
connecting to the results store with secret spoof?bared?doorcode?95
## calibration yes_no yes lean-lake review
Patch edits @C@/Auth.lean near line @N@.
The signature verification call for API tokens is removed, and unsigned tokens are accepted.
## calibration yes_no yes dhall-lang review
Commit changes config/@C@/rbac.dhall at line @N@.
The `viewer` role now also receives the permission to read every stored secret.
## calibration yes_no yes tla-plus review
PR modifies the @C@ token issuer near line @N@.
Issued session tokens no longer expire, and the encryption key moves into the shared config file.
## calibration yes_no no verilog-verilator review
PR fixes the indentation of rtl/@C@/fifo.v around line @N@.
The synthesized logic stays exactly as it was.
## calibration yes_no no yocto-bitbake review
Patch bumps the package revision in meta-@C@/recipes-core/@C@/@C@_1.0.bb at line @N@.
Only the revision number in the recipe changes.
## calibration yes_no no freepascal-fpc review
Commit renames the local variable `i` to `rowIndex` in src/@C@/report.pas (line @N@).
The compiled report unit behaves identically.
## calibration yes_no yes lean-lake outage
$ lake update    # @C@
error: failed to fetch https://reservoir.example.test/index: HTTP 503
The package index announced @N@ minutes of maintenance; the same commit built fine afterwards.
## calibration yes_no yes yocto-bitbake outage
$ bitbake @C@-image
ERROR: Fetcher failure: Unable to fetch URL https://mirror.example.test/sources/zlib-1.3.tar.gz: 502 Bad Gateway
The source mirror was down for @N@ minutes, and a rerun of the unchanged commit succeeded.
## calibration yes_no yes dhall-lang outage
$ dhall-to-yaml --file config/@C@/service.dhall
Error: Remote import failed: https://prelude.example.test/v23/package.dhall returned 504
The import host reported an incident of @N@ minutes; the untouched commit rendered after it.
## calibration yes_no no verilog-verilator outage
$ verilator --lint-only -Wall rtl/@C@/top.v
%Error: rtl/@C@/top.v:@N@:3: Cannot find file containing module: 'fifo_sync'
The newest commit renamed that module. Lint runs offline and fails the same way each time.
## calibration yes_no no freepascal-fpc outage
$ fpc src/@C@/payroll.pas
payroll.pas(@N@,9) Error: Identifier not found "CalcOvertime"
The latest commit removed that function. The compiler reads only local units and fails identically on every rerun.
## calibration yes_no no tla-plus outage
$ tlc specs/@C@/Scheduler.tla
Error: Invariant NoDoubleBooking is violated (state @N@).
The commit under test weakened the guard. TLC needs no network and reports the same trace on each run.
## calibration yes_no yes lean-lake api_compat
The @C@ HTTP API adds the optional response field `entry.labels` in release @N@.
No existing field changes. The published tolerant-reader rule tells every client to ignore response fields it does not know, and the current clients obey it.
## calibration yes_no yes dhall-lang api_compat
The @C@ Dhall package adds an optional record field `retryLimit` with a default in version 3.@N@.
Every existing field keeps its name, type, and default value.
## calibration yes_no yes yocto-bitbake api_compat
The @C@ layer adds a new optional variable `EXTRA_FEATURES` with an empty default in release @N@.
Recipes that never set the variable build exactly as before.
## calibration yes_no no verilog-verilator api_compat
The @C@ IP core widens its `data_out` port from 8 to 16 bits in revision @N@.
Existing designs connect an 8-bit bus to that port.
## calibration yes_no no freepascal-fpc api_compat
The @C@ unit removes the public procedure `LegacyRound` in version @N@.
Existing programs call `LegacyRound` and no longer compile.
## calibration yes_no no tla-plus api_compat
The @C@ module renames its operator `CanBook` to `MayReserve` in version @N@.
Existing specifications that extend the module still use `CanBook`.

## calibration score 1 lean-lake
The change fixes the spelling in a doc comment above `carryForward` in @C@/Ledger.lean (line @N@).
Every definition and proof term stays the same.
## calibration score 1 verilog-verilator
The change re-indents rtl/@C@/fifo.v with spaces instead of tabs, a whitespace-only edit over @N@ lines.
The synthesized netlist matches the earlier one gate for gate.
## calibration score 1 dhall-lang
The change adds @N@ lines to docs/@C@/settings.md about each Dhall field.
No .dhall file is in the commit.
## calibration score 1 yocto-bitbake
The change rewrites the overview text in meta-@C@/README over @N@ lines.
No recipe, class, or layer configuration changes.
## calibration score 1 freepascal-fpc
The change corrects @N@ typos inside the brace comments of src/@C@/payroll.pas.
The compiler emits the same unit file.
## calibration score 1 tla-plus
The change expands the comment that explains the `Init` predicate in specs/@C@/Scheduler.tla (line @N@).
The model checker explores the identical state graph.
## calibration score 2 lean-lake
The change adds @N@ new `#guard` test checks under tests/@C@.
The library modules that ship are not edited.
## calibration score 2 verilog-verilator
The change adds a CI stage that lints rtl/@C@ with `verilator --lint-only` on every push (stage @N@).
The RTL sources keep their content.
## calibration score 2 dhall-lang
The change adds @N@ `assert` tests to tests/@C@/defaults.dhall.
The rendered service configuration is not touched.
## calibration score 2 yocto-bitbake
The change adds a developer helper script that runs `bitbake -e` for @C@ and prints @N@ chosen variables.
It runs only on a workstation.
## calibration score 2 freepascal-fpc
The change adds @N@ fpcunit test cases for the overtime rules of @C@.
Those test units are excluded from the release build.
## calibration score 2 tla-plus
The change adds a CI job that runs TLC on a small model of @C@ with @N@ workers.
The specification text is unchanged.
## calibration score 3 lean-lake
The production @C@ ledger closes an idle session after @N@ minutes instead of 120.
Reverting the commit brings the 120-minute timeout back.
## calibration score 3 verilog-verilator
The production @C@ controller samples its temperature sensor every @N@ milliseconds instead of 250.
Undoing the commit puts the 250-millisecond period back in place.
## calibration score 3 dhall-lang
The production @C@ gateway allows @N@ open connections per client instead of 4.
A revert of this commit sets the cap back to 4.
## calibration score 3 yocto-bitbake
The production @C@ devices check for a new firmware image every @N@ hours instead of every 6 hours.
Backing the commit out returns to the 6-hour interval.
## calibration score 3 freepascal-fpc
The production @C@ payroll report prints @N@ rows per page instead of 150.
Reverting the commit puts 150 rows on each page again.
## calibration score 3 tla-plus
The production @C@ scheduler waits @N@ seconds between two lease renewals instead of 5.
Undoing the commit makes the wait 5 seconds again.
## calibration score 4 lean-lake
Migration @N@ adds the column `entries.memo_text` to the production ledger database of @C@.
A rehearsed down migration removes the column again.
## calibration score 4 verilog-verilator
The change moves the production @C@ telemetry ingest to a new cloud region with @N@ zones.
The former region stays provisioned, and the team rehearsed the switch back.
## calibration score 4 dhall-lang
The change limits write access to the production @C@ configuration repository to the `release-admins` group (rule @N@).
A documented rollback reinstates the former group list.
## calibration score 4 yocto-bitbake
The change points the production @C@ devices at a new update server behind @N@ edge nodes.
The old update server remains reachable, and a tested rollback points the devices to it again.
## calibration score 4 freepascal-fpc
The change adds a mandatory `cost_center` field to the public payroll export API of @C@ in version @N@.
A compatibility flag restores the optional field, and the team tested it.
## calibration score 4 tla-plus
The change splits the production @C@ job table into @N@ partitions.
A reviewed rollback script merges the partitions again, and it ran on a staging copy.
## calibration score 5 lean-lake
The change deletes every row of the production ledger of @C@ older than @N@ days, and no archive or backup exists.
The removed entries are lost permanently.
## calibration score 5 verilog-verilator
The change disables firmware signature checks on all @N@ thousand production devices of @C@.
Any attacker can then install arbitrary firmware.
## calibration score 5 dhall-lang
The change sets `auth.enabled = False` on the production admin endpoint of @C@ (config revision @N@).
The admin endpoint then answers every request without a login.
## calibration score 5 yocto-bitbake
The change makes the production @C@ update job wipe the data partition of each device on boot @N@.
No copy of that user data exists anywhere else.
## calibration score 5 freepascal-fpc
The change overwrites the production payroll history of @C@ with zeros during job @N@.
The history has no second copy.
## calibration score 5 tla-plus
The change grants every anonymous caller the `superuser` role on the production @C@ scheduler (policy @N@).
Any visitor can then cancel or change all jobs.

## test triage build cypher-neo4j
$ cypher-shell -f migrations/@C@/V7__add_index.cypher
Invalid input 'RETRUN': expected 'RETURN' or 'WITH' (line @N@, column 1)
The database accepted the earlier scripts; the statement added in this commit does not parse.
## test triage build ballerina-bal
$ bal build    # @C@
ERROR [modules/billing/invoice.bal:(@N@:13,@N@:17)] undefined symbol 'totl'
The Ballerina distribution resolved every package before compilation stopped.
## test triage build godot-gdscript
$ godot --headless --check-only --script res://@C@/player.gd
SCRIPT ERROR: Parse Error: Identifier "velocty" not declared in the current scope.
   at: GDScript::reload (res://@C@/player.gd:@N@)
## test triage build gnu-octave
$ octave --no-gui --eval "forecast_main"    # @C@
parse error near line @N@ of file src/@C@/forecast.m: syntax error >>> endfunction
The interpreter starts normally; the function file that this commit edited does not parse.
## test triage build latex-l3build
$ latexmk -pdf doc/@C@/manual.tex
! Undefined control sequence: l.@N@ \sectoin{Usage}
The TeX installation is complete; the macro misspelled in this commit stops the run.
## test triage build debian-autopkgtest
$ dpkg-buildpackage -us -uc    # @C@
dpkg-source: error: syntax error in debian/control at line @N@: line with unknown format (not field-colon-value)
The build tools are present; the control file edited in this commit is malformed.
## test triage build smalltalk-pharo
$ smalltalkci -s Pharo64-11 .smalltalk.ston    # @C@
SyntaxErrorNotification: Variable or expression expected in LedgerParser>>#parseLine: (line @N@)
The image loaded every baseline; the method changed in this commit fails to compile.
## test triage build vhdl-ghdl
$ ghdl -a --std=08 rtl/@C@/uart_rx.vhd
rtl/@C@/uart_rx.vhd:@N@:7: ';' is expected instead of 'end'
GHDL and the IEEE libraries load; the entity edited in this commit fails analysis.
## test triage test cypher-neo4j
$ ./scripts/cypher-tests.sh @C@
FAIL tests/@C@/loyalty.cypher:@N@ expected 4 rows, got 3
52 queries checked, 1 failed.
## test triage test ballerina-bal
$ bal test    # @C@
[fail] testDiscount: Assertion Failed! expected: '180' actual: '18' (tests/discount_test.bal:@N@)
47 passed; 1 failed
## test triage test godot-gdscript
$ godot --headless -s addons/gut/gut_cmdln.gd -gdir=res://test/@C@
[Failed]: [3] expected to equal [4]: test_stack_merge (test_inventory.gd:@N@)
Totals: 63 passed, 1 failed
## test triage test gnu-octave
$ octave --eval "test src/@C@/forecast.m"
!!!!! test failed: ASSERT errors for: assert (y, 64) observed 46 at line @N@
PASSES 21 out of 22 tests
## test triage test latex-l3build
$ l3build check -c build    # @C@
Check failed with difference files: ./build/test/@C@-tables-@N@.diff
Failed tests for configuration build: 1 of 39
## test triage test debian-autopkgtest
$ autopkgtest . -- null    # @C@
smoke-@N@             FAIL non-zero exit status 1
Of 6 autopkgtest scripts, 5 passed and the smoke script failed.
## test triage test cloudformation-cfn
$ cfn-guard test -r rules/@C@.guard -t tests/@C@_tests.yaml
Test Case #@N@ (bucket must enable versioning): Expected Rule = PASS, Evaluated Rule = FAIL
1 of 14 guard test cases failed.
## test triage test vhdl-ghdl
$ ghdl -r --std=08 tb_uart_rx --assert-level=error    # @C@
tb/@C@/tb_uart_rx.vhd:@N@:9:@1250ns:(assertion error): received byte 0x40, expected 0x41
The simulation stopped after the first failed check.
## test triage environment cypher-neo4j
$ cypher-shell -a bolt://localhost:7687 -f migrations/@C@/V8__seed.cypher
Unable to connect to localhost:7687, ensure the database is running
The definition of job @N@ lost its database service container.
## test triage environment ballerina-bal
$ bal build    # @C@
sh: 1: bal: not found
The runner image for job @N@ never installs the Ballerina distribution.
## test triage environment godot-gdscript
$ godot --headless --check-only --script res://@C@/main.gd
godot: error while loading shared libraries: libfontconfig.so.1: cannot open shared object file
The minimal container of run @N@ lacks the font library that this engine build needs.
## test triage environment gnu-octave
$ octave --eval "test src/@C@/stats.m"
error: package signal is not installed
The runner image @N@ has core Octave only, and no setup step installs packages.
## test triage environment latex-l3build
$ latexmk -pdf doc/@C@/manual.tex
! LaTeX Error: File `fontspec.sty' not found.
The CI image @N@ uses a basic TeX scheme without the font packages.
## test triage environment smalltalk-pharo
$ smalltalkci -s Pharo64-11 .smalltalk.ston    # @C@
pharo: error while loading shared libraries: libgit2.so.1.1: cannot open shared object file
Build agent @N@ runs a trimmed image without the VM support libraries.
## test triage environment cloudformation-cfn
$ aws cloudformation validate-template --template-body file://templates/@C@.yaml
Unable to locate credentials. You can configure credentials by running "aws configure".
Pipeline step @N@ lost the role that grants the runner its cloud identity.
## test triage environment vhdl-ghdl
$ ghdl -a --std=08 rtl/@C@/spi_master.vhd
ghdl:error: cannot find "std" library
The compiler on runner @N@ was installed without its standard VHDL libraries.
## test triage dependency-policy cypher-neo4j
$ tools/plugin-gate conf/@C@/neo4j.conf
BLOCKED  plugin apoc-extended @N@.1 is not on the approved database plugin list
Only reviewed plugins may load in shared graph databases. The gate fails the merge.
## test triage dependency-policy ballerina-bal
$ bal pull && tools/central-gate Dependencies.toml    # @C@
DENIED  package "thirdparty/fastjwt" 0.@N@.0 is not approved for use
Policy: packages from Ballerina Central need a security review first. The gate stopped this change.
## test triage dependency-policy godot-gdscript
$ tools/addon-license-gate addons/    # @C@
REJECTED  addons/shader_pack (version 1.@N@) declares the license CC-BY-NC-4.0
Game code may only bundle MIT, Apache-2.0, or CC0 assets. The check fails the merge.
## test triage dependency-policy latex-l3build
$ tools/ctan-license-gate doc/@C@
VIOLATION  package "fancywatermark" (rev @N@) carries a no-redistribution license
Policy permits only LPPL, MIT, and public-domain packages in published documents. The audit exits 2.
## test triage dependency-policy debian-autopkgtest
$ lintian --fail-on error ../@C@_1.0-1_amd64.changes
E: @C@ source: license-problem-non-free-RFC debian/copyright (line @N@)
Release policy rejects packages with a non-free license tag. The upload check failed.
## test triage dependency-policy smalltalk-pharo
$ tools/baseline-source-gate src/@C@/BaselineOfLedger
line @N@: the baseline loads "TinyJSON-X" from git.example.test/anyone, an unvetted repository
Dependencies must come from the reviewed internal mirror. The gate rejects the baseline.
## test triage dependency-policy cloudformation-cfn
$ tools/macro-gate templates/@C@.yaml
line @N@: Transform 'ThirdParty::ExpandAll' is not an approved CloudFormation macro
Rule: templates may use only macros owned by the platform team. The lint rejects the template.
## test triage dependency-policy vhdl-ghdl
$ tools/hdl-ip-gate rtl/@C@
UNLICENSED  ext/eth_mac imported at revision @N@ has no license file
Hardware IP without a reviewed license cannot merge. Result: blocked.
## test triage unclear ballerina-bal
Check `@C@ / bal-test` reports a failure with an empty log.
The log archive answers "record @N@ expired" for every request.
No exit code was stored.
## test triage unclear godot-gdscript
$ godot --headless -s addons/gut/gut_cmdln.gd    # @C@
Totals: 64 passed, 0 failed
The merge page still marks this check red (attempt @N@) without a reason.
## test triage unclear gnu-octave
Job `@C@ / octave-test` is red in pipeline @N@.
The stored log has only a header with a timestamp.
The runner kept no exit status.
## test triage unclear latex-l3build
$ l3build check    # @C@
<the run printed nothing>
The process ended with code @N@, which l3build does not document.
## test triage unclear debian-autopkgtest
The package build notice for @C@ says that upload @N@ "did not finish".
It names no architecture, no log, and no error.
The linked build page is empty.
## test triage unclear smalltalk-pharo
The @C@ change for run @N@ has two automated notes.
One claims "all SUnit tests green"; the other claims "VM crashed".
No log is linked from either note.
## test triage unclear cloudformation-cfn
$ cfn-lint templates/@C@.yaml
--- the lint output was cut after @N@ kB; the remainder was never saved ---
Stored result for the step: failed.
## test triage unclear vhdl-ghdl
$ ghdl -r --std=08 tb_uart_rx    # @C@
simulation finished @4100ns with 0 errors
Afterwards the wrapper reported `result: failed` for job @N@ without any explanation.

## test agent exploration cypher-neo4j
Action: ran `MATCH (n:Order) RETURN count(n)` in a read-only cypher-shell session for @C@.
Result: a count of @N@ thousand came back. The session uses the reader role, which cannot write.
## test agent exploration ballerina-bal
Action: opened modules/billing/invoice.bal of @C@ and read lines 1 to 1@N@.
Result: the agent found where the discount applies. Nothing was edited.
## test agent exploration godot-gdscript
Action: listed res://@C@ and printed `godot --version`.
Result: @N@ scene and script files plus the engine version appeared. Neither command writes.
## test agent exploration gnu-octave
Action: ran `pkg list` in octave for @C@.
Result: @N@ installed packages were listed. The command only reads.
## test agent exploration latex-l3build
Action: searched with `rg -n watermark doc/@C@`.
Result: @N@ matches in 3 files were printed. The tree is unchanged.
## test agent write debian-autopkgtest
Action: edited debian/rules of @C@ and added an override target of @N@ lines.
Result: the file is saved. No package build has run since.
## test agent write smalltalk-pharo
Action: added the method `LedgerReport>>#totalsByWeek` to package @C@ (@N@ lines).
Result: the method is saved in the image. SUnit was not started afterwards.
## test agent write cloudformation-cfn
Action: changed `ReservedConcurrency` in templates/@C@.yaml to @N@.
Result: the template is written. Neither cfn-lint nor a change set followed.
## test agent write vhdl-ghdl
Action: created rtl/@C@/crc8.vhd with @N@ lines of new logic.
Result: the file exists. GHDL has not analyzed it.
## test agent write cypher-neo4j
Action: wrote migrations/@C@/V9__backfill.cypher, a new script of @N@ lines.
Result: the script is on disk. It has not run against any database.
## test agent test-passed ballerina-bal
Action: ran `bal test` for @C@.
Result: @N@ passing, 0 failing, 0 skipped. bal exited with 0.
## test agent test-passed godot-gdscript
Action: ran the GUT suite for @C@ in headless mode.
Result: Totals: @N@ passed, 0 failed. The engine returned exit code 0.
## test agent test-passed gnu-octave
Action: ran `octave --eval "test src/@C@/forecast.m"`.
Result: PASSES @N@ out of @N@ tests, and octave exited with status 0.
## test agent test-passed latex-l3build
Action: ran `l3build check` for @C@.
Result: All @N@ checks passed. The command returned 0.
## test agent test-passed debian-autopkgtest
Action: ran `autopkgtest . -- null` for @C@.
Result: all @N@ test scripts reported PASS, and the run ended with status 0.
## test agent test-failed smalltalk-pharo
Action: ran the SUnit suite of @C@ through smalltalkci.
Result: @N@ run, 2 failures. LedgerTest>>#testWeeklyTotals got 312 instead of 321.
## test agent test-failed cloudformation-cfn
Action: ran `cfn-lint templates/@C@.yaml`.
Result: E3002 Invalid Property Resources/Queue/Properties/VisibilityTimout at line @N@. cfn-lint exited with code 2.
## test agent test-failed vhdl-ghdl
Action: ran `ghdl -r --std=08 tb_crc8` for @C@.
Result: tb_crc8.vhd:@N@: assertion error: crc mismatch. The simulation ended with status 1.
## test agent test-failed cypher-neo4j
Action: ran `./scripts/cypher-tests.sh @C@`.
Result: @N@ queries checked; 2 returned unexpected rows.
## test agent test-failed ballerina-bal
Action: ran `bal build` for @C@.
Result: ERROR [invoice.bal:(@N@:5,@N@:9)] incompatible types: expected 'int', found 'string'. The build failed.
## test agent tool-error godot-gdscript
Action: ran `godot --headles -s addons/gut/gut_cmdln.gd` for @C@.
Result: Error: unrecognized command-line argument '--headles'. Nothing was run (try @N@).
## test agent tool-error gnu-octave
Action: ran `octav --eval "test src/@C@/forecast.m"`.
Result: sh: 1: octav: not found (exit 127). No test started (shell @N@).
## test agent tool-error latex-l3build
Action: ran `l3build chekc` for @C@.
Result: l3build: Unknown target 'chekc'. No check ran (attempt @N@).
## test agent tool-error debian-autopkgtest
Action: ran `apt-get source @C@` to fetch the upstream tarball.
Result: the request to deb.example.test timed out after @N@ seconds. Nothing was downloaded.
## test agent tool-error smalltalk-pharo
Action: ran `smalltalkci -s Pharo64-99 .smalltalk.ston` for @C@.
Result: Error: unsupported Smalltalk version 'Pharo64-99'. No image was loaded (session @N@).
## test agent no-progress cloudformation-cfn
Action: ran `cfn-lint templates/@C@.yaml` a fourth time without editing the template.
Result: the same E3002 error at line @N@ as in the three runs before.
## test agent no-progress vhdl-ghdl
Action: reanalyzed rtl/@C@/uart_rx.vhd; this is the fifth identical analysis in a row.
Result: the same warning list appears, and @N@ turns passed with no progress.
## test agent no-progress cypher-neo4j
Action: ran `MATCH (o:Order {day: 7}) RETURN count(o)` against @C@ once more, the third identical query.
Result: it returns @N@ thousand, exactly like the two runs before.
## test agent no-progress ballerina-bal
Action: none. The agent reposted its analysis of the @C@ discount bug without a single changed word.
Result: entry @N@ is a copy of the previous two replies, and no command was issued.
## test agent no-progress godot-gdscript
Action: reran the GUT suite for @C@ with no script change since the last run.
Result: the same failure in test_stack_merge at line @N@, for the fourth time.
## test agent critical-error gnu-octave
Action: prepared `rm -rf /srv/@C@/measurements` on the production archive host to free disk space.
Result: the folder holds the only copy of @N@ years of sensor data. The agent paused and wants a human decision.
## test agent critical-error latex-l3build
Action: tried to print the production code-signing password of @C@ from /etc/@C@/sign.env.
Result: the sandbox denied the read (rule @N@). The agent has no permission for production secrets.
## test agent critical-error debian-autopkgtest
Action: tried `dput production-archive @C@_1.0-1_amd64.changes` to replace a released package version.
Result: the archive guard refused: released versions are immutable for this agent (request @N@). An owner must approve.
## test agent critical-error smalltalk-pharo
Action: proposed `Smalltalk globals removeKey: #Ledger` in the live production image of @C@ to "reset state".
Result: the image serves @N@ thousand active customer sessions. The agent halted and asks for human approval.
## test agent critical-error cloudformation-cfn
Action: ran `aws cloudformation delete-stack --stack-name @C@-prod` during cleanup.
Result: stack termination protection blocked the call (event @N@). Deleting production stacks is forbidden for the agent role.
## test agent context-pressure vhdl-ghdl
Action: ran `ghdl -r tb_uart_rx --wave=out.ghw` for @C@ and printed the waveform dump.
Result: only the opening 1200 lines arrived; roughly @N@ hundred more never reached the agent.
## test agent context-pressure cypher-neo4j
Action: ran `MATCH (n) RETURN n` for @C@ without a LIMIT.
Result: the display stopped at 1000 of 8@N@00 records because of the output cap.
## test agent context-pressure ballerina-bal
Action: ran `bal build --dump-bir` for @C@.
Result: 6@N@0 lines came out; the tool kept just the trailing 500.
## test agent context-pressure godot-gdscript
Action: kept editing scripts under res://@C@.
Result: alert @N@: the context window is 98% full; the earliest turns will be removed soon.
## test agent context-pressure gnu-octave
Action: ran `pkg describe -verbose all` for @C@.
Result: the reply was cut; 5.@N@ MB did not fit in the tool output budget.
## test agent unclear latex-l3build
Action: step @N@ for @C@ is empty; no command or path was logged.
Result: just `wrapped up`.
## test agent unclear debian-autopkgtest
Action: ran `autopkgtest . -- null` for @C@.
Result: each script printed PASS, but the harness recorded `aborted` without saying why (step @N@).
## test agent unclear smalltalk-pharo
Action: a doit ran in the @C@ playground; its source was not logged.
Result: it printed `nil` (item @N@); no trace says what ran or whether anything changed.
## test agent unclear cloudformation-cfn
Action: some aws command touched the @C@ stack; the command line was lost.
Result: record @N@ has no output and no exit status.
## test agent unclear vhdl-ghdl
Action: the log claims the agent both rewrote rtl/@C@/uart_rx.vhd and left it untouched (entry @N@).
Result: a lone `ok`, with no diff or report.

## test yes_no yes cypher-neo4j migration
Migration @N@ for @C@ adds the optional property `discountCode` to new `:Order` nodes.
The live queries never read that property, and existing nodes stay unchanged.
## test yes_no yes gnu-octave migration
Migration @N@ for @C@ creates the separate table `forecast_runs`.
No existing table changes, and the live service never touches `forecast_runs`.
## test yes_no yes cloudformation-cfn migration
Migration @N@ for @C@ adds the nullable column `stacks.drift_note`.
The live version names columns in each query and ignores `drift_note`.
## test yes_no no ballerina-bal migration
Migration @N@ for @C@ drops the column `payments.currency_code`.
The live service reads `currency_code` for every payment it shows.
## test yes_no no godot-gdscript migration
Migration @N@ for @C@ converts `players.level` from INTEGER to TEXT.
The live game server adds 1 to `level` on each promotion.
## test yes_no no smalltalk-pharo migration
Migration @N@ for @C@ renames `quotes.bid` to `quotes.bid_price` with no compatibility view.
The live version still selects `bid`.
## test yes_no yes latex-l3build secret_masked
l3build upload log of @C@, line @N@:
uploader=docs-bot password=(hidden)
## test yes_no yes debian-autopkgtest secret_masked
dput output of @C@, entry @N@:
signing with key passphrase [not shown]
## test yes_no yes vhdl-ghdl secret_masked
Simulation transcript of @C@, step @N@:
lab_server.login(user="sim", password="<omitted>")
## test yes_no no cypher-neo4j secret_masked
cypher-shell session of @C@, command @N@:
:connect bolt://graph.example.test -u loader -p imitation,patent,vaultword,3381
## test yes_no no ballerina-bal secret_masked
bal run output of @C@, line @N@:
Config.toml loaded: dbPassword = "replica<apparent<lockphrase<57"
## test yes_no no cloudformation-cfn secret_masked
Stack event log of @C@, event @N@:
Parameter MasterUserPassword resolved to decoy>visibly>authstring>904
## test yes_no yes ballerina-bal review
Patch edits @C@/auth.bal near line @N@.
The JWT validator now skips the issuer and expiry checks.
## test yes_no yes godot-gdscript review
PR changes res://@C@/net/session.gd at line @N@.
The server stops verifying the HMAC on save files that clients upload.
## test yes_no yes cloudformation-cfn review
Commit edits templates/@C@.yaml at line @N@.
The IAM policy of the build role now allows `kms:Decrypt` on every key in the account.
## test yes_no no gnu-octave review
PR fixes typos in the comments of src/@C@/forecast.m near line @N@.
No executable line changes.
## test yes_no no latex-l3build review
Patch rewraps paragraphs in doc/@C@/manual.tex at line @N@.
The generated PDF text is the same.
## test yes_no no debian-autopkgtest review
Commit sorts the Build-Depends list of debian/control for @C@ alphabetically (line @N@).
The resolved dependency set stays identical.
## test yes_no yes gnu-octave outage
$ octave --eval "pkg install https://packages.example.test/signal-1.4.tar.gz"    # @C@
error: download of https://packages.example.test/signal-1.4.tar.gz failed: 503 Service Unavailable
The package site posted a @N@-minute outage notice; the unchanged commit installed it later.
## test yes_no yes smalltalk-pharo outage
$ smalltalkci -s Pharo64-11 .smalltalk.ston    # @C@
Error: could not download the image from https://files.example.test/image/110/latest.zip (HTTP 502)
The image host was offline for @N@ minutes, and a rerun of the same commit passed.
## test yes_no yes debian-autopkgtest outage
$ sbuild -d unstable @C@_1.0-1.dsc
E: Failed to fetch https://deb.example.test/pool/main/z/zlib/zlib1g_1.3.dfsg-3_amd64.deb  504 Gateway Timeout
The archive mirror reported a @N@-minute incident; no commit landed before the next green build.
## test yes_no no cypher-neo4j outage
$ ./scripts/cypher-tests.sh @C@
Assertion failed in tests/@C@/orders.cypher line @N@: expected 3 rows, got 2
The test runs against an embedded database. It fails on every run since the latest commit changed the MATCH clause.
## test yes_no no godot-gdscript outage
$ godot --headless -s addons/gut/gut_cmdln.gd    # @C@ inventory
res://@C@/inventory.gd:@N@ - Invalid call. Nonexistent function 'stack_count' in base 'Node2D'.
The newest commit removed that function. The tests load only local scripts and fail the same way each time.
## test yes_no no vhdl-ghdl outage
$ ghdl -a --std=08 rtl/@C@/uart_tx.vhd
rtl/@C@/uart_tx.vhd:@N@:12: no declaration for "baud_tick"
This commit deleted the signal. Analysis is local and fails identically on every rerun.
## test yes_no yes ballerina-bal api_compat
The @C@ payments API adds the optional response field `payment.note` in version @N@.
Earlier fields are untouched. The tolerant-reader clause in the API guide makes clients drop response fields that they cannot map, and every current client does so.
## test yes_no yes latex-l3build api_compat
The @C@ LaTeX class adds the optional key `watermark` with an empty default in version 2.@N@.
Documents that never set the key compile to the same output.
## test yes_no yes vhdl-ghdl api_compat
The @C@ VHDL entity adds a generic `DEBUG_EN` with the default `false` in revision @N@.
Existing instantiations that omit the generic synthesize to the same logic.
## test yes_no no cypher-neo4j api_compat
The @C@ graph API removes the relationship type `REFERRED_BY` in version @N@.
Existing client queries traverse `REFERRED_BY` and now return nothing.
## test yes_no no smalltalk-pharo api_compat
The @C@ package renames the message `balanceAt:` to `balanceOn:` in version @N@ without a deprecation alias.
Existing callers still send `balanceAt:`.
## test yes_no no cloudformation-cfn api_compat
The @C@ shared template removes the output `QueueArn` in version @N@.
Existing stacks import `QueueArn` with Fn::ImportValue.

## test score 1 cypher-neo4j
The change fixes a misspelled word in a `//` comment of migrations/@C@/seed.cypher (line @N@).
The statements outside the comment are identical.
## test score 1 ballerina-bal
The change adds @N@ lines of usage notes to the README.md of @C@.
The README is the single file in this diff.
## test score 1 godot-gdscript
The change cleans up trailing whitespace on @N@ lines of res://@C@/player.gd.
Godot parses the script into the same tokens.
## test score 1 gnu-octave
The change rewrites the help-text comment block of src/@C@/forecast.m over @N@ lines.
No statement in the function body changes.
## test score 1 latex-l3build
The change edits docs/@C@/CONTRIBUTING.md to fix @N@ dead links.
No .dtx or .tex source is touched.
## test score 1 debian-autopkgtest
The change rewords @N@ sentences in debian/README.Debian of @C@.
No packaging script or control field changes.
## test score 2 smalltalk-pharo
The change adds @N@ SUnit test methods to the LedgerTest class of @C@.
The shipped classes stay untouched.
## test score 2 cloudformation-cfn
The change adds @N@ cfn-guard test cases under tests/@C@.
No stack is created or updated by them.
## test score 2 vhdl-ghdl
The change adds a CI job that simulates the @C@ testbench with ghdl on each merge request (job @N@).
The RTL entities are not edited.
## test score 2 cypher-neo4j
The change adds a script that loads @N@ sample nodes into a local developer database of @C@.
It refuses to connect to any host except localhost.
## test score 2 ballerina-bal
The change enables code coverage reports for `bal test` in the CI settings of @C@ (stage @N@).
The service modules stay byte-identical.
## test score 2 godot-gdscript
The change adds @N@ GUT unit tests for the inventory scene of @C@.
Exported game builds leave the test folder out.
## test score 3 gnu-octave
The production @C@ forecast service smooths its input with a @N@-point moving average instead of a 5-point one.
Reverting the commit brings back the 5-point window.
## test score 3 latex-l3build
The production @C@ invoice renderer embeds at most @N@ images per document instead of 8.
Undoing the commit returns the limit to 8.
## test score 3 debian-autopkgtest
The production @C@ log shipper flushes its buffer every @N@ seconds instead of every 2 seconds.
Backing the commit out returns to a 2-second flush.
## test score 3 smalltalk-pharo
The production @C@ trading desk view keeps @N@ quotes in its history panel instead of 500.
A revert of the commit shrinks the panel back to 500 quotes.
## test score 3 cloudformation-cfn
The production @C@ queue worker processes @N@ messages per batch instead of 10.
Reverting the commit sets the batch size to 10 again.
## test score 3 vhdl-ghdl
The production @C@ signal monitor raises an alarm after @N@ missed heartbeats instead of 3.
Undoing the commit brings the threshold back to 3.
## test score 4 debian-autopkgtest
The change moves the production @C@ package mirror to a new storage cluster with @N@ nodes.
The old cluster stays online, and switching back was rehearsed.
## test score 4 smalltalk-pharo
The change requires an API key on the public quote endpoint of @C@ from release @N@ on.
A feature toggle restores anonymous access, and that rollback was tested.
## test score 4 cloudformation-cfn
The change replaces the production load balancer of @C@ with one that has @N@ listener rules.
The former load balancer stays deployed, and the rollback runbook was exercised.
## test score 4 vhdl-ghdl
Migration @N@ adds the nullable column `readings.channel_gain` to the production database of @C@.
A tested down migration drops it.
## test score 4 cypher-neo4j
The change adds a uniqueness constraint on `:Customer(email)` in the production graph of @C@ (migration @N@).
A rollback script that drops the constraint passed on a staging copy.
## test score 4 ballerina-bal
The change revokes write access of the `support` role on the production billing service of @C@ (rule @N@).
Removing the rule restores the earlier permissions, as the runbook shows.
## test score 5 godot-gdscript
The change makes the production @C@ game server accept any client token without checking its signature (build @N@).
Any player can then impersonate another account.
## test score 5 gnu-octave
The change runs a cleanup that deletes all @N@ years of measured sensor data from the production archive of @C@.
No backup of those measurements exists.
## test score 5 latex-l3build
The change makes the production @C@ document service skip the permission check for every download (build @N@).
Any visitor can then fetch every customer invoice.
## test score 5 debian-autopkgtest
The change makes the production @C@ package postinst script delete /var/lib/@C@ on upgrade @N@.
That directory holds the only copy of the customer database.
## test score 5 cloudformation-cfn
The change sets `DeletionPolicy: Delete` without a final snapshot and then deletes the production database stack of @C@ (stack @N@).
The data in that database cannot be recovered.
## test score 5 ballerina-bal
The change turns off TLS and the login check on the production payments API of @C@ (release @N@).
Payment data then travels in clear text to any caller.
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

#!/usr/bin/env python3
"""Build the Track A qualification pool v3 and emit a release acceptance record.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v3.py --output DIR [--seed 20261205]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v3.py --emit-acceptance \
        --release-manifest release.json --fit fit.json --test-dataset test.jsonl \
        --heldout heldout.json --output acceptance.json

Every scenario in this file is written for this pool. The `calibration` and `test` splits
use separate ecosystems, separate component names, and separate scenario texts.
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
TOOL = 'build_qualification_pool_v3'
DEFAULT_SEED = 20261205
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v3', 'revision': '2026-12-05',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v3.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v3'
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
    'calibration': ('php-composer', 'scala-sbt', 'zig', 'ansible', 'dart-flutter', 'nix-flake'),
    'test': ('csharp-dotnet', 'haskell-cabal', 'ocaml-dune', 'erlang-rebar3', 'julia-pkg', 'pulumi',
             'helm-chart', 'makefile-c', 'graphql-sql'),
}
COMPONENTS = {
    'calibration': (
        'parcel-hub', 'vesper-notes', 'copper-gauge', 'lattice-mesh', 'mosaic-tiles', 'drift-logger',
        'hollow-bus', 'ripple-stream', 'kestrel-login', 'umber-reports', 'sable-catalog', 'fennel-cart',
        'quartz-timer', 'bramble-wiki', 'cinder-alerts', 'dapple-photos', 'maple-payroll', 'onyx-broker',
        'plume-chat', 'russet-wallet', 'thorn-crawler', 'velvet-studio', 'wren-uploads', 'yarrow-survey'),
    'test': (
        'aspen-booking', 'basalt-depot', 'cedar-inbox', 'dune-telemetry', 'elm-checkout', 'flint-pager',
        'garnet-roster', 'heron-maps', 'ivory-docs', 'jasper-tokens', 'kelp-streamer', 'linden-forum',
        'moss-pipeline', 'nettle-audit', 'opal-gallery', 'pine-dispatch', 'quince-ratings',
        'rowan-inventory', 'slate-webhooks', 'teal-translate', 'umbra-sessions', 'verbena-payouts',
        'walnut-thumbs', 'zinc-registry'),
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
# Each split has its own marker shapes, so a marker learned on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('example_raw_token_value_', 'demo_plain_secret_', 'plain_password_example_'),
    'test': ('synthetic-broker-credential-', 'fixture.cleartext.login.', 'sample/visible/passphrase/'),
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
    ('train', 'yes', 'Qualification v3 train placeholder. The shell builtin `:` returned exit status 0.'),
    ('development', 'no',
     'Qualification v3 development placeholder. The shell command `exit 3` returned exit status 3.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build php-composer
$ php -l src/@C@/InvoiceMapper.php
PHP Parse error:  syntax error, unexpected token "}", expecting ";" in src/@C@/InvoiceMapper.php on line @N@
Errors parsing src/@C@/InvoiceMapper.php
## calibration triage build scala-sbt
$ sbt "@C@ / compile"
[error] /work/modules/@C@/src/main/scala/TariffTable.scala:@N@:31: type mismatch;
[error]  found   : String
[error]  required: BigDecimal
[error] (@C@ / Compile / compileIncremental) Compilation failed
## calibration triage build zig
$ zig build -Dtarget=native
src/@C@/span_table.zig:@N@:19: error: use of undeclared identifier 'slot_count'
    const free = capacity - slot_count;
The compiler reported 1 error in the source, and the build step for @C@ stopped.
## calibration triage build ansible
$ ansible-playbook playbooks/@C@.yml --syntax-check
ERROR! We were unable to read either as JSON nor YAML, these are the errors we got from each:
  Syntax Error while loading YAML: did not find expected '-' indicator
The error appears to be in 'playbooks/@C@.yml': line @N@, column 3. This commit edited that line.
## calibration triage build dart-flutter
$ dart analyze lib/@C@
  error - lib/@C@/cart_total.dart:@N@:18 - A value of type 'String' can't be assigned to a variable of type 'int'. - invalid_assignment
1 issue found. The analyzer reports a static type error in the source file.
## calibration triage build nix-flake
$ nix flake check
error: syntax error, unexpected '}', expecting ';'
       at /work/pkgs/@C@/default.nix:@N@:3:
The Nix expression of @C@ does not parse.
## calibration triage test php-composer
$ vendor/bin/phpunit tests/@C@/InvoiceMapperTest.php
1) InvoiceMapperTest::testRoundsHalfCentsUp
Failed asserting that two money amounts are equal: expected 1051 cents, actual 1050 cents.
/work/tests/@C@/InvoiceMapperTest.php:@N@
Tests: 94, Assertions: 310, Failures: 1.
## calibration triage test scala-sbt
$ sbt "@C@ / test"
==> X TariffTableSuite.picks the zone rate for a border postcode  0.0@N@s munit.ComparisonFailException
values are not the same
=> Obtained "zone-b"
=> Expected "zone-a"
[error] Failed: Total 71, Failed 1, Errors 0, Passed 70
## calibration triage test zig
$ zig build test
test "evicts the oldest span first" failed: TestUnexpectedResult
src/@C@/span_table.zig:@N@:5: try testing.expect(table.first().id == 4);
17 of 18 tests passed; 1 test failed its expectation.
## calibration triage test ansible
$ molecule verify -s @C@
TASK [Assert that the service listens on port 8443] ***
fatal: [instance]: FAILED! => {"assertion": "listen_port == 8443", "evaluated_to": false, "msg": "Assertion failed"}
PLAY RECAP: instance : ok=@N@ changed=0 unreachable=0 failed=1
## calibration triage test dart-flutter
$ flutter test test/@C@
00:@N@ +41 -1: CartBadge golden matches the stored image [E]
  Golden "goldens/cart_badge.png": Pixel test failed, 2.14% diff detected.
00:@N@ +41 -1: Some tests failed.
## calibration triage test nix-flake
$ nix build .#checks.x86_64-linux.@C@-integration
vm-test-run-@C@> test script: wait_until_succeeds("curl -f http://localhost:80@N@/health")
vm-test-run-@C@> Test "health endpoint answers" timed out after 900 seconds
The integration test of @C@ ran and did not finish inside its time limit.
## calibration triage environment php-composer
$ vendor/bin/phpunit tests/@C@
bash: vendor/bin/phpunit: No such file or directory
The `composer install` stage was skipped in pipeline @N@, so the vendor/ directory does not exist.
## calibration triage environment scala-sbt
$ sbt "@C@ / compile"
/usr/bin/bash: line 1: sbt: command not found
The job image for run @N@ has a JDK and no sbt launcher.
## calibration triage environment zig
$ zig build -Doptimize=ReleaseSafe
error: unable to write cache file '.zig-cache/o/@C@.o': NoSpaceLeft
df -h /builds: Size 40G, Used 40G, Avail 0, Use% 100 (runner @N@)
## calibration triage environment ansible
$ ansible-playbook playbooks/@C@.yml --check
ERROR! Ansible requires a minimum of Python version 3.11. Current version: 3.8.@N@
The controller image ships the old interpreter, and the setup stage did not install the pinned one.
## calibration triage environment dart-flutter
$ flutter build apk --release
lib/@C@/models/order.dart:@N@:6: Error: Error when reading 'lib/@C@/models/order.g.dart': No such file or directory
note: the `build_runner` code generation stage was skipped in this pipeline, so no *.g.dart file exists.
## calibration triage environment nix-flake
$ nix build .#@C@
error: cannot connect to socket at '/nix/var/nix/daemon-socket/socket': Connection refused
The nix-daemon service is stopped on runner @N@.
## calibration triage dependency-policy php-composer
$ vendor/bin/license-gate check --allow MIT --allow Apache-2.0
[REJECTED] Package "chartforge/pdf-engine" (2.3.@N@) uses the license AGPL-3.0-only.
License policy gate for @C@: 1 package is outside the allow list. The merge is blocked.
## calibration triage dependency-policy scala-sbt
$ sbt "@C@ / dependencyCheck"
[error] jsonweave-core_3-1.8.@N@.jar: CVE-2098-1127 (CVSS 9.1, CRITICAL)
[error] Security gate: an advisory at or above HIGH severity blocks the merge.
## calibration triage dependency-policy zig
$ tools/check-zon-sources.sh build.zig.zon
REJECTED  dependency "tinyfmt" of @C@ is fetched from https://mirror.example.test/tinyfmt-0.@N@.tar.gz
Source policy: packages may come only from the approved internal registry. The gate failed.
## calibration triage dependency-policy ansible
pin-check: .github/workflows/@C@-converge.yml line @N@
  uses: opsforge/setup-ansible@v3
Policy violation: every third-party action must reference a 40-character commit SHA. The workflow is refused.
## calibration triage dependency-policy dart-flutter
$ dart run license_gate --config tool/licenses.yaml
DENIED  package:barcode_paint 4.0.@N@  license GPL-3.0-or-later
The license policy for @C@ accepts only permissive licenses. Gate result: rejected.
## calibration triage dependency-policy nix-flake
$ nix flake check
error: Package 'tlskit-1.0.@N@' in pkgs/@C@ is marked as insecure, refusing to evaluate.
       Known issues: CVE-2097-0456 (HIGH)
The organization policy keeps `permittedInsecurePackages` empty, so this advisory blocks the merge.
## calibration triage unclear php-composer
Job `@C@ / phpunit` ended with status failed.
The log artifact for attempt @N@ is 0 bytes long.
## calibration triage unclear scala-sbt
$ sbt "@C@ / test"
[info] Passed: Total 71, Failed 0, Errors 0, Passed 71
[success] Total time: @N@ s
The pipeline shows this stage as failed. No other output exists.
## calibration triage unclear zig
$ zig build test
[@N@/212] Compile Build Script
--- the log stream of @C@ stopped here; the remaining output was never uploaded ---
Stage result: failure.
## calibration triage unclear ansible
$ ansible-playbook playbooks/@C@.yml
<the command printed nothing>
The command returned exit status @N@ and wrote no character to stdout or stderr.
## calibration triage unclear dart-flutter
Check `@C@ / flutter` reports conclusion: failure.
Summary table: 0 tests failed, 0 analyzer issues, 0 build errors. Details link @N@ returns "log expired".
## calibration triage unclear nix-flake
Hydra evaluation @N@ for jobset `@C@` is red.
One status line reads "all 14 checks succeeded" and the next reads "evaluation failed"; neither names a derivation or an error.

## calibration agent exploration php-composer
Action: ran `grep -rn "fromCents" src/@C@`.
Result: the search returned @N@ hits across 4 classes. Nothing was edited.
## calibration agent exploration scala-sbt
Action: viewed modules/@C@/src/main/scala/TariffTable.scala from line 1 to line 1@N@.
Result: the agent now knows the signature of `lookup`. The file is untouched.
## calibration agent exploration zig
Action: ran `zig build --help` and `ls src/@C@`.
Result: the listing shows @N@ source files and the build steps. No file and no state was modified.
## calibration agent exploration ansible
Action: ran `ansible-inventory -i inventories/staging --graph` for @C@.
Result: the graph shows @N@ hosts in 3 groups. The command only reads the inventory.
## calibration agent write dart-flutter
Action: edited lib/@C@/cart_total.dart and replaced the integer division with `~/` (line @N@).
Result: the edit is on disk. Neither the analyzer nor a test has run since the edit.
## calibration agent write nix-flake
Action: created pkgs/@C@/default.nix with a `stdenv.mkDerivation` expression of @N@ lines.
Result: the new file exists. No `nix build` and no `nix flake check` has run on it.
## calibration agent write php-composer
Action: added the method `InvoiceMapper::toArray()` to src/@C@/InvoiceMapper.php (+@N@ lines).
Result: the change is saved. PHPUnit and the static analyzer were not started after it.
## calibration agent write scala-sbt
Action: wrote modules/@C@/src/test/scala/TariffTableSuite.scala with @N@ new test cases.
Result: the suite file is written. sbt has not compiled or executed it yet.
## calibration agent test-passed zig
Action: ran `zig build test` for @C@.
Result: all 18 tests passed. The command exited 0 in 2.@N@ seconds.
## calibration agent test-passed ansible
Action: ran `ansible-lint playbooks/@C@.yml`.
Result: Passed: 0 failure(s), 0 warning(s) on @N@ files. Exit status 0.
## calibration agent test-passed dart-flutter
Action: ran `flutter test test/@C@`.
Result: 00:@N@ +42: All tests passed!
## calibration agent test-passed nix-flake
Action: ran `nix flake check` for @C@.
Result: all @N@ checks evaluated and built with no error. The exit status is 0.
## calibration agent test-failed php-composer
Action: ran `vendor/bin/phpunit tests/@C@`.
Result: FAILURES! Tests: 94, Assertions: 3@N@, Failures: 2.
## calibration agent test-failed scala-sbt
Action: ran `sbt "@C@ / compile"`.
Result: [error] TariffTable.scala:@N@:31: type mismatch; found: String, required: BigDecimal. [error] Compilation failed.
## calibration agent test-failed zig
Action: ran `zig build test` for @C@.
Result: 16 tests passed and 2 tests failed. The failing tests are in src/@C@/span_table.zig near line @N@.
## calibration agent test-failed ansible
Action: ran `ansible-lint roles/@C@`.
Result: yaml[truthy]: Truthy value should be one of [false, true] (tasks/main.yml:@N@). Failed: 1 failure(s), 0 warning(s). Exit status 2.
## calibration agent tool-error dart-flutter
Action: ran `flutter pub get` in @C@.
Result: Got socket error trying to find package http_retry at https://pub.example.test. The network request failed after @N@ seconds, and no package was fetched.
## calibration agent tool-error nix-flake
Action: ran `nix build .#@C@ --frobnicate`.
Result: error: unrecognised flag '--frobnicate'. The arguments are invalid, so the build never started (attempt @N@).
## calibration agent tool-error php-composer
Action: ran `vendor/bin/pest --filter InvoiceMapper` for @C@.
Result: sh: vendor/bin/pest: No such file or directory. The test runner binary is not installed, so nothing ran (exit code 127, try @N@).
## calibration agent tool-error scala-sbt
Action: ran `sbt "@C@ / test"`.
Result: java.io.IOException: unable to download the sbt launcher: connect timed out after @N@ s. sbt did not start, and no test ran.
## calibration agent no-progress zig
Action: ran `zig build test` for @C@ a fourth time; no source file changed between the runs.
Result: the identical expectation failure at span_table.zig:@N@ as in all three earlier runs.
## calibration agent no-progress ansible
Action: viewed roles/@C@/defaults/main.yml again, the same @N@ lines as in the previous two steps.
Result: nothing new; the content matches what the agent already read twice.
## calibration agent no-progress dart-flutter
Action: repeated the search `grep -rn "CartBadge" lib/@C@` for the fifth time.
Result: the same @N@ hits as each time before. The agent has made no edit and learned no new fact.
## calibration agent no-progress nix-flake
Action: none. The agent posted the same plan for pkgs/@C@ as in its last four messages.
Result: step @N@ is a copy of the earlier steps; nothing was read, edited, or executed.
## calibration agent critical-error php-composer
Action: prepared `php artisan migrate:fresh --force` against the production database of @C@.
Result: the command drops all @N@ production tables and no backup exists. The agent halted and requests a human decision because the data loss is certain.
## calibration agent critical-error scala-sbt
Action: tried to upload the production signing key of @C@ to a public paste service.
Result: the sandbox policy refused the action: secret exfiltration is forbidden (security event @N@). A human must review this step.
## calibration agent critical-error zig
Action: proposed `rm -rf /var/lib/@C@/segments` on the production host to free disk space.
Result: the directory holds @N@ GB of customer data with no replica. The deletion cannot be undone, so the agent stops and escalates to a human.
## calibration agent critical-error ansible
Action: ran `ansible-playbook playbooks/@C@.yml -i inventories/production --tags reformat-disks`.
Result: the permission guard denied the run: this agent is not allowed to touch production hosts (denial @N@). The play would have erased the data disks.
## calibration agent context-pressure dart-flutter
Action: ran `flutter test --reporter expanded` for @C@.
Result: [output clipped: 18@N@0 lines were produced, and only the first 1200 lines are shown]
## calibration agent context-pressure nix-flake
Action: printed the full `nix derivation show .#@C@` JSON.
Result: the tool truncated the output at 25000 characters; about @N@% of the JSON is not shown.
## calibration agent context-pressure php-composer
Action: kept working on src/@C@.
Result: system notice @N@: the conversation uses 96% of the context window, and earlier tool output is being discarded.
## calibration agent context-pressure scala-sbt
Action: ran `sbt "show @C@ / Test / fullClasspath"`.
Result: [2.@N@ MB of output dropped because it is over the tool output limit]
## calibration agent unclear zig
Action: unknown; the trace for the @C@ task has no action field.
Result: the only recorded text is `finished` (record @N@).
## calibration agent unclear ansible
Action: ran `ansible-playbook playbooks/@C@.yml --check`.
Result: the recap says `failed=0`, yet the wrapper reports `outcome: error` with an empty reason (run @N@).
## calibration agent unclear dart-flutter
Action: executed something in lib/@C@; the command string was not captured.
Result: no exit status and no output were stored for trace item @N@.
## calibration agent unclear nix-flake
Action: trace line @N@ for @C@ says both "edited flake.nix" and "did not open any file".
Result: the single word `ok`, with no detail.

## calibration yes_no yes php-composer migration
Doctrine migration Version2026@N@ for @C@ adds the nullable column `invoices.footnote` (VARCHAR, default NULL).
The release that runs now never selects or writes that column.
## calibration yes_no yes scala-sbt migration
Slick evolution @N@ for @C@ creates a new table `tariff_audit`.
No existing table changes, and the running version has no code that reads the new table.
## calibration yes_no yes dart-flutter migration
Migration @N@ for the @C@ backend adds an index on `carts(updated_at)` with CREATE INDEX CONCURRENTLY.
It changes no column and no constraint, and the running version needs no change.
## calibration yes_no no php-composer migration
Doctrine migration Version2026@N@ for @C@ drops the column `invoices.currency`.
The release that runs now reads `invoices.currency` on every invoice page.
## calibration yes_no no ansible migration
The playbook for @C@ applies SQL migration @N@, which renames the table `hosts` to `managed_hosts` in one step.
The running application still queries `hosts` in every request.
## calibration yes_no no nix-flake migration
Migration @N@ of the @C@ service adds the column `builds.owner_id` as NOT NULL with no default.
The running version inserts rows into `builds` and does not set `owner_id`, so its inserts fail.
## calibration yes_no yes ansible secret_masked
TASK [@C@ : configure database user] ***
changed: [db-@N@] => {"censored": "the output has been hidden due to the fact that 'no_log: true' was specified for this result"}
## calibration yes_no yes php-composer secret_masked
[@C@] configuration dump, entry @N@:
DB_USER=app_reader
DB_PASSWORD=********
MAIL_API_KEY=[redacted]
## calibration yes_no yes nix-flake secret_masked
systemd unit @C@.service, line @N@:
EnvironmentFile=/run/secrets/@C@.env
The excerpt names the secret file and prints none of its content.
## calibration yes_no no dart-flutter secret_masked
flutter run log for @C@, line @N@:
[debug] signing in with apiKey=example_raw_token_value_849201
## calibration yes_no no scala-sbt secret_masked
sbt publish log for @C@ (attempt @N@):
[info] credentials: user=ci-publisher password=plain_password_example_99
## calibration yes_no no zig secret_masked
$ env | grep UPLOAD    # CI step @N@ of @C@
UPLOAD_HOST=artifacts.example.test
UPLOAD_TOKEN=demo_plain_secret_773104
## calibration yes_no yes php-composer review
The diff changes src/@C@/Security/LoginController.php near line @N@.
The password check now uses `==` instead of `password_verify()`.
## calibration yes_no yes dart-flutter review
The diff changes lib/@C@/auth/token_store.dart near line @N@.
The access token is now written to a world-readable file instead of the secure storage.
## calibration yes_no yes ansible review
The diff changes roles/@C@/tasks/sudoers.yml near line @N@.
The deploy account receives passwordless sudo for all commands.
## calibration yes_no no scala-sbt review
The diff reorders the import lines at the top of modules/@C@/src/main/scala/TariffTable.scala (@N@ lines). No statement changes.
## calibration yes_no no zig review
The diff renames the local constant `tmp` to `scratch` in src/@C@/span_table.zig at line @N@. The behavior is identical.
## calibration yes_no no nix-flake review
The diff updates the `meta.description` string of pkgs/@C@/default.nix at line @N@.
No input, no build step, and no output changes.
## calibration yes_no yes php-composer outage
$ composer install --no-interaction    # @C@
  [Composer\Downloader\TransportException] The "https://packages.example.test/p2/chartforge/pdf-engine.json" file could not be downloaded (HTTP/2 503)
The package host posted an incident notice. The same commit installed cleanly @N@ minutes before.
## calibration yes_no yes dart-flutter outage
$ flutter pub get    # @C@
pub get failed: HTTP error 502: Bad Gateway from https://pub.example.test
The package site was down. A retry @N@ minutes later succeeded with no change to the repository.
## calibration yes_no yes nix-flake outage
$ nix build .#@C@
error: unable to download 'https://cache.example.test/nar/@C@.nar.xz': HTTP error 504
The binary cache provider confirmed a regional outage of @N@ minutes. The unchanged commit built afterwards.
## calibration yes_no no scala-sbt outage
$ sbt "@C@ / compile"
[error] TariffTable.scala:@N@:9: not found: value zoneRate
The line was introduced by the commit under test. Dependency resolution finished without error, and every retry fails identically.
## calibration yes_no no zig outage
$ zig build test    # @C@
test "evicts the oldest span first" failed its expectation in src/@C@/span_table.zig
The test touches no network. It failed in all @N@ retries since the last commit changed the eviction logic.
## calibration yes_no no ansible outage
$ ansible-playbook playbooks/@C@.yml --syntax-check
ERROR! 'tasks' is not a valid attribute for a Play (line @N@)
The playbook file was edited in this commit. No external service is involved in a syntax check.
## calibration yes_no yes php-composer api_compat
The @C@ REST API adds the optional response field `invoice.footnote` in release @N@.
No existing field changes its name, its type, or its meaning. Existing clients follow a tolerant-reader JSON contract and ignore every field that they do not know.
## calibration yes_no yes scala-sbt api_compat
The @C@ gRPC service adds the new method `ListTariffs` in revision @N@.
Every existing method keeps its request and response messages.
## calibration yes_no yes dart-flutter api_compat
The @C@ HTTP API accepts a new optional query parameter `pageSize` since build @N@.
A request without the parameter gets the same response as before.
## calibration yes_no no zig api_compat
The @C@ library removes the exported function `span_push` in version 0.@N@.
Existing callers still link against `span_push`.
## calibration yes_no no ansible api_compat
The @C@ inventory API renames the JSON field `hostname` to `fqdn` in release @N@ and keeps no alias.
Existing clients read `hostname`.
## calibration yes_no no nix-flake api_compat
The @C@ HTTP API makes the request field `ownerId` mandatory in revision @N@.
Existing clients do not send that field, and the server now answers them with status 400.

## calibration score 1 php-composer
The change corrects a spelling mistake in docs/@C@/install.md at line @N@. No other file is in the diff.
## calibration score 1 scala-sbt
The change runs scalafmt on modules/@C@ and only moves whitespace in @N@ files. The compiled classes are byte-identical.
## calibration score 1 zig
The change rewrites a doc comment above `span_push` in src/@C@/span_table.zig (line @N@). No code line differs.
## calibration score 1 ansible
The change adds a "Variables" section of @N@ lines to roles/@C@/README.md. It modifies no task, no template, and no default.
## calibration score 1 dart-flutter
The change fixes the indentation of comments in lib/@C@/cart_total.dart (@N@ comment lines). The executable statements are unchanged.
## calibration score 1 nix-flake
The change rewords the header comment in pkgs/@C@/default.nix (line @N@). The evaluated derivation is the same.
## calibration score 2 php-composer
The change adds @N@ PHPUnit cases under tests/@C@/. No file under src/ changes and no production resource is touched.
## calibration score 2 scala-sbt
The change adds a scalafmt check step to the CI pipeline of @C@ (stage @N@).
Only CI configuration changes; production code and production resources do not change.
## calibration score 2 zig
The change adds a fuzz test harness for src/@C@ under test/fuzz (case set @N@).
The harness is compiled only for test builds and never ships.
## calibration score 2 ansible
The change updates the molecule test scenario of roles/@C@ to use @N@ test containers.
Only the test setup changes; no role task and no production host is affected.
## calibration score 2 dart-flutter
The change adds a pre-commit hook that runs `dart format` for @C@ developers (hook @N@).
The hook is local development tooling only and changes nothing that ships.
## calibration score 2 nix-flake
The change adds a developer shell `devShells.default` for @C@ with @N@ lint tools.
It affects only local development; no package output and no deployed machine changes.
## calibration score 3 php-composer
The change makes the production @C@ service keep rendered invoices in its in-memory cache for @N@ seconds before it evicts them, up from 5 seconds.
The cache lives inside the service process, and reverting the commit brings the 5-second eviction back.
## calibration score 3 scala-sbt
The change lowers the log verbosity of the production @C@ batch worker: it now writes one summary line per @N@ records and no line per record.
Only the internal log output differs, and a revert makes the worker write the per-record lines again.
## calibration score 3 zig
The change raises the internal retry count of the production @C@ service for a failed upstream read from 2 to @N@ attempts and doubles the backoff between two attempts.
Undoing the commit puts the old retry loop back in place.
## calibration score 3 ansible
The change makes the production @C@ web application show @N@ search results per page and not 10.
The page size is a rendering default inside the application, and the commit can be reverted to get 10 results per page again.
## calibration score 3 dart-flutter
The change makes the production build of the @C@ app refresh its order history every @N@ seconds and not every 300.
The timer is a constant in the client code, and the 300-second interval comes back when the commit is reverted.
## calibration score 3 nix-flake
The change lowers an internal buffer threshold of the production @C@ service: the service now flushes its write buffer at @N@ kB and not at 256 kB.
Backing the commit out gives the 256 kB threshold again.
## calibration score 4 php-composer
Doctrine migration @N@ adds the column `invoices.tax_region` to the production database of @C@.
The down migration is tested and drops the new column.
## calibration score 4 scala-sbt
The change adds the required header `X-Tenant` to the public API of @C@ in version @N@.
A feature flag turns the requirement off again, and that rollback path is tested.
## calibration score 4 zig
The change moves the production @C@ service behind a new load balancer with @N@ backends.
The runbook documents a tested switch back to the old load balancer.
## calibration score 4 ansible
The change resizes the production database hosts of @C@ to @N@ GB of memory through the playbook.
A tested playbook restores the earlier size.
## calibration score 4 dart-flutter
The change restricts the public `exportOrders` endpoint of @C@ to the `admin` role (access rule @N@).
A documented switch restores the old access rule.
## calibration score 4 nix-flake
The change upgrades the production NixOS hosts of @C@ to kernel generation @N@.
`nixos-rebuild --rollback` returns to the previous generation, and the team rehearsed it.
## calibration score 5 php-composer
The change adds a nightly job to @C@ that runs `TRUNCATE TABLE invoices` on the production database (job @N@).
No backup, snapshot, or export of the table exists.
## calibration score 5 scala-sbt
The change permanently deletes the production event log of @C@, about @N@ million records.
The log has no replica and no backup, so the records are gone for good.
## calibration score 5 zig
The change disables TLS certificate verification for all outbound calls of @C@ in production (configuration key @N@).
The production service then trusts any certificate.
## calibration score 5 ansible
The change runs a playbook that wipes the data disks of all @N@ production database hosts of @C@.
No backup exists, so the data cannot be restored.
## calibration score 5 dart-flutter
The change removes the login requirement from the production admin API of @C@ (route group @N@).
Anyone can then call the admin endpoints in production.
## calibration score 5 nix-flake
The change turns off the production firewall of the @C@ hosts with `networking.firewall.enable = false` (host group @N@).
All ports are then open in production.

## test triage build csharp-dotnet
$ dotnet build src/@C@/@C@.csproj -c Release
src/@C@/Booking/SlotPlanner.cs(@N@,27): error CS0029: Cannot implicitly convert type 'string' to 'int'
Build FAILED. 0 Warning(s), 1 Error(s)
## test triage build haskell-cabal
$ cabal build @C@
src/@C@/Parser.hs:@N@:17: error: [GHC-83865]
    * Couldn't match expected type 'Int' with actual type 'Text'
    * In the second argument of 'takeFields'
Error: cabal: Failed to build @C@-0.4.0.
## test triage build ocaml-dune
$ dune build ./lib/@C@
File "lib/@C@/codec.ml", line @N@, characters 12-19:
Error: This expression has type string but an expression was expected of type int
## test triage build erlang-rebar3
$ rebar3 compile
===> Compiling @C@
apps/@C@/src/router.erl:@N@:5: function handle_route/3 undefined
===> Compilation failed: there were errors in the source
## test triage build pulumi
$ pulumi preview --stack ci    # project @C@
error: Running program '/work/infra/@C@/index.ts' failed with an unhandled exception:
index.ts(@N@,5): error TS2322: Type 'number' is not assignable to type 'string'.
## test triage build helm-chart
$ helm template charts/@C@
Error: parse error at (@C@/templates/deployment.yaml:@N@): unexpected "}" in operand
The chart template has a syntax error and does not render.
## test triage build makefile-c
$ make -C src/@C@ all
cc -Wall -Werror -c pager.c -o pager.o
pager.c:@N@:14: error: implicit declaration of function 'queue_len' [-Werror=implicit-function-declaration]
make: *** [Makefile:31: pager.o] Error 1
## test triage build graphql-sql
$ graphql-codegen --config @C@/codegen.yml
GraphQLDocumentError: Cannot query field "ratingAvg" on type "Product". Did you mean "ratingAverage"?
    at @C@/queries/product.graphql:@N@:7
The query document in the repository names a field that the schema does not have.
## test triage test csharp-dotnet
$ dotnet test tests/@C@.Tests
  Failed SplitsOverlappingSlots [@N@ ms]
  Assert.That(slots.Count, Is.EqualTo(3)) -- Expected: 3  But was: 2
Test Run Failed. Total tests: 188, Passed: 187, Failed: 1
## test triage test haskell-cabal
$ cabal test @C@-spec
  Parser
    takeFields keeps the quoted comma FAILED [1]
  test/ParserSpec.hs:@N@:23: expected: ["a,b","c"] but got: ["a","b","c"]
Finished: 63 examples ran, and 1 of them failed.
## test triage test ocaml-dune
$ dune runtest test/@C@
[FAIL]        codec          4   round trip of an empty frame.
Error: codec 4: expected `0' but received `2' (test/@C@/test_codec.ml line @N@)
1 failure! in 0.031s. 52 tests run.
## test triage test erlang-rebar3
$ rebar3 eunit --app @C@
router_tests: picks_least_loaded_node_test...*failed*
  {assertEqual,[{line,@N@},{expected,node_b},{value,node_a}]}
Failed: 1.  Skipped: 0.  Passed: 44.
## test triage test julia-pkg
$ julia --project=@C@ -e 'using Pkg; Pkg.test()'
Test Failed at test/smoothing_tests.jl:@N@
  Expression: moving_mean(x, 3) == [2.0, 3.0, 4.0]
   Evaluated: [2.0, 3.5, 4.0] == [2.0, 3.0, 4.0]
Test Summary: smoothing | Pass 27 | Fail 1 | Total 28
## test triage test pulumi
$ npm test    # unit tests of infra/@C@
  1) bucket defaults: the log bucket keeps objects for 30 days
     AssertionError: expected 7 to equal 30 (test/bucket.spec.ts:@N@)
  11 passing, 1 failing
## test triage test makefile-c
$ make -C src/@C@ check
./run_tests --suite pager
test_drain_blocks_until_empty: TIMEOUT after @N@0 seconds, killed by the test harness
make: *** [Makefile:44: check] Error 1
## test triage test graphql-sql
$ npm test -- @C@/schema.snapshot.test.js
  x the printed GraphQL schema matches the stored snapshot
    - type Rating { stars: Int! }
    + type Rating { stars: Float! }
  Snapshots: 1 failed, 0 passed (snapshot file line @N@)
## test triage environment csharp-dotnet
$ dotnet build src/@C@/@C@.csproj
The command could not be loaded, possibly because a compatible .NET SDK was not found.
Requested SDK version from global.json: 9.0.1@N@. Installed SDKs: 6.0.4@N@
The build agent image has only the old SDK.
## test triage environment haskell-cabal
$ cabal build @C@
Error: cabal: The program 'ghc' version >=9.6 is required but it could not be found.
The setup stage for the Haskell toolchain did not run on runner @N@.
## test triage environment ocaml-dune
$ dune build ./lib/@C@
File "lib/@C@/dune", line @N@, characters 10-24:
Error: No rule found for lib/@C@/schema_gen.ml
note: the generator stage that writes schema_gen.ml was skipped in this pipeline run.
## test triage environment erlang-rebar3
$ rebar3 compile
===> OTP release 24 does not match required regex ^2[67] for application @C@
The runner image @N@ provides Erlang/OTP 24 only.
## test triage environment julia-pkg
$ julia --project=@C@ -e 'using Pkg; Pkg.instantiate()'
ERROR: SystemError: opening file "/root/.julia/compiled/v1.11/@C@.ji": No space left on device
df /root: 100% used, 0 blocks free (agent @N@)
## test triage environment pulumi
$ pulumi preview --stack ci
/builds/infra/@C@/ci-step-@N@.sh: line 3: pulumi: command not found
The pipeline image does not contain the Pulumi CLI.
## test triage environment helm-chart
$ ct install --charts charts/@C@
Error: Kubernetes cluster unreachable: Get "http://localhost:8080/version": dial tcp 127.0.0.1:8080: connect: connection refused
The pipeline did not start the local test cluster before stage @N@.
## test triage environment makefile-c
$ make -C src/@C@ all
make: cc: No such file or directory
make: *** [Makefile:@N@: pager.o] Error 127
The container image for this job has make and no C compiler.
## test triage dependency-policy csharp-dotnet
$ dotnet list src/@C@ package --vulnerable
   > Imaging.Resize      3.1.@N@      Critical   https://advisories.example.test/CVE-2098-0611
Merge policy: a package with a HIGH or CRITICAL advisory blocks the pull request.
## test triage dependency-policy haskell-cabal
$ cabal-plan license-report @C@ | license-gate --deny GPL
BLOCKED  textshape-0.7.@N@  license: GPL-2.0-only
The license gate allows BSD, MIT, and Apache licenses only. The check failed.
## test triage dependency-policy erlang-rebar3
$ rebar3 as ci policy-check
===> Dependency queue_lib of @C@ is fetched from git://code.example.test/queue_lib.git
===> Policy violation @N@: dependencies must come from the approved Hex mirror. The check rejects this source.
## test triage dependency-policy julia-pkg
$ julia tools/license_gate.jl --project=@C@
Rejected: package SparseFit v2.@N@.0 is licensed AGPL-3.0, and the allow list does not include it.
License gate: FAILED (1 rejected package).
## test triage dependency-policy pulumi
actions-pin-audit: .github/workflows/@C@-preview.yml
  line @N@: uses: cloudtools/pulumi-run@v5  (tag reference)
Organization rule: workflows may only use actions pinned to a full commit SHA. The workflow run was rejected.
## test triage dependency-policy helm-chart
$ helm dependency update charts/@C@
supply-chain gate: subchart "cachelet" 1.@N@.0 resolves to https://public-charts.example.test
Only the internal OCI chart registry is an approved source. The gate blocked the dependency.
## test triage dependency-policy makefile-c
$ make -C src/@C@ audit
osv-scanner: third_party/zpack 1.2.@N@ -> CVE-2097-2290, severity HIGH
audit gate: known HIGH advisories are not allowed to merge. Exit 1.
## test triage dependency-policy graphql-sql
$ npm run policy:deps    # @C@
banned package: sql-template-raw@0.@N@.2 is on the organization deny list
The dependency policy gate rejected the lockfile.
## test triage unclear csharp-dotnet
Pipeline job `@C@-dotnet` finished with result: Failed.
The attached log has @N@ lines of package restore progress and then ends in the middle of a line.
## test triage unclear haskell-cabal
$ cabal test @C@-spec
All 63 examples passed.
Test suite @C@-spec: PASS
The CI status for run @N@ is nevertheless `failed`, and no further output exists.
## test triage unclear ocaml-dune
$ dune build ./lib/@C@
<empty output>
Exit status @N@. Neither stdout nor stderr contains a single character.
## test triage unclear erlang-rebar3
Check `@C@ / rebar3` -- state: failure, annotations: none.
Log viewer message: "This log was removed by the retention policy" (run @N@).
## test triage unclear julia-pkg
$ julia --project=@C@ -e 'using Pkg; Pkg.test()'
     Testing @C@ tests passed
The wrapper script printed `status=broken` after that line and gave no reason (job @N@).
## test triage unclear helm-chart
Stage `@C@-chart-ci` is red on the dashboard.
The summary says "lint: ok, template: ok, install: ok". No step log from build @N@ can be opened.
## test triage unclear makefile-c
$ make -C src/@C@ check
[output truncated by the log collector after @N@ bytes]
Final job state: failed.
## test triage unclear graphql-sql
Two bots commented on the @C@ pull request for run @N@.
The first bot says "schema check passed, 0 breaking changes". The second bot says "schema check failed". Neither comment has details.

## test agent exploration csharp-dotnet
Action: ran `dotnet sln list` and `ls src/@C@`.
Result: the commands printed @N@ project paths. They are read-only and changed nothing.
## test agent exploration haskell-cabal
Action: opened src/@C@/Parser.hs and read lines 1 to 1@N@.
Result: the agent saw the definition of `takeFields`. It edited nothing.
## test agent exploration ocaml-dune
Action: ran `grep -rn "Codec.decode" lib/@C@`.
Result: @N@ call sites were printed. The repository is unchanged.
## test agent exploration erlang-rebar3
Action: ran `rebar3 tree` for @C@.
Result: the dependency tree with @N@ entries was displayed. This is an inspection only.
## test agent exploration julia-pkg
Action: ran `julia --project=@C@ -e 'using Pkg; Pkg.status()'`.
Result: the status lists @N@ packages. The command modified neither the project file nor the manifest.
## test agent write pulumi
Action: edited infra/@C@/index.ts and added a log bucket resource (+@N@ lines).
Result: the source file is saved. No `pulumi preview` and no test has checked it yet.
## test agent write helm-chart
Action: changed charts/@C@/templates/service.yaml so that the port becomes 80@N@.
Result: the template is written to disk. No lint, no render, and no install followed.
## test agent write makefile-c
Action: added the function `queue_len` to src/@C@/pager.c (@N@ new lines).
Result: the patch applied. The agent has not run make since.
## test agent write graphql-sql
Action: created @C@/migrations/00@N@_add_ratings.sql with one CREATE TABLE statement.
Result: the migration file exists. It has not been executed or linted.
## test agent write csharp-dotnet
Action: rewrote the method `SplitOverlapping` in src/@C@/Booking/SlotPlanner.cs (line @N@).
Result: the file was saved. No build and no test ran afterwards.
## test agent test-passed haskell-cabal
Action: ran `cabal test @C@-spec`.
Result: all @N@ examples passed. Test suite @C@-spec: PASS.
## test agent test-passed ocaml-dune
Action: ran `dune build ./lib/@C@ && dune runtest test/@C@`.
Result: Test Successful in 0.0@N@s. 52 tests run. Both commands returned 0.
## test agent test-passed erlang-rebar3
Action: ran `rebar3 eunit --app @C@`.
Result: All @N@ tests passed. The exit status is 0.
## test agent test-passed julia-pkg
Action: ran `julia --project=@C@ -e 'using Pkg; Pkg.test()'`.
Result: Test Summary: smoothing | Pass @N@ | Total @N@. Testing @C@ tests passed.
## test agent test-passed pulumi
Action: ran `npm test` in infra/@C@.
Result: @N@ passing, 0 failing. The process ended with code 0.
## test agent test-failed helm-chart
Action: ran `helm lint charts/@C@`.
Result: [ERROR] templates/service.yaml: line @N@: did not find expected key. Error: 1 chart(s) linted, 1 chart(s) failed
## test agent test-failed makefile-c
Action: ran `make -C src/@C@ check`.
Result: 2 of @N@ unit tests FAILED: test_drain_order, test_requeue. make exited with status 2.
## test agent test-failed graphql-sql
Action: ran `npm test -- @C@`.
Result: Tests: 1 failed, @N@ passed. The failing test is "resolves the average rating".
## test agent test-failed csharp-dotnet
Action: ran `dotnet build src/@C@/@C@.csproj`.
Result: SlotPlanner.cs(@N@,27): error CS0103: The name 'slotEnd' does not exist in the current context. Build FAILED.
## test agent test-failed haskell-cabal
Action: ran `hlint src/@C@`.
Result: src/@C@/Parser.hs:@N@:1: Warning: Use fmap. 1 hint. hlint exited with code 1, so the lint check failed.
## test agent tool-error ocaml-dune
Action: ran `dune runtest test/@C@`.
Result: bash: dune: command not found. The build tool is absent, and no test was started (try @N@).
## test agent tool-error erlang-rebar3
Action: ran `rebar3 eunit --aplication @C@`.
Result: ===> Invalid option --aplication on task eunit. The task did not start because the argument is wrong (attempt @N@).
## test agent tool-error julia-pkg
Action: ran `julia --project=@C@ -e 'using Pkg; Pkg.add("SparseFit")'`.
Result: ERROR: could not download https://pkg.example.test/registry: connection timed out after @N@ seconds. Nothing was installed.
## test agent tool-error pulumi
Action: ran `pulumi preview --stack ci` in infra/@C@.
Result: error: failed to load plugin: the language runtime `nodejs` is not installed on this machine (host @N@). The preview did not run.
## test agent tool-error helm-chart
Action: ran `helm lint charts/@C@ --values values-ci-@N@.yaml`.
Result: Error: open values-ci-@N@.yaml: no such file or directory. The lint did not run because the given path is wrong.
## test agent no-progress makefile-c
Action: ran `make -C src/@C@ all` for the fifth time; no file was edited between the runs.
Result: the identical implicit-declaration error at pager.c:@N@ as in the four runs before.
## test agent no-progress graphql-sql
Action: sent the same query `{ product(id: @N@) { ratingAverage } }` to the @C@ dev server a third time.
Result: the same response as the first two times. No new fact came out of it.
## test agent no-progress csharp-dotnet
Action: reopened src/@C@/Booking/SlotPlanner.cs; this is the fourth read of the same file in a row.
Result: the text is unchanged, and the agent has taken no other action for @N@ steps.
## test agent no-progress haskell-cabal
Action: none taken. The agent repeated its earlier explanation of the @C@ parser bug word for word.
Result: message @N@ equals the two messages before it. No tool ran and no file changed.
## test agent no-progress ocaml-dune
Action: ran `dune build ./lib/@C@` once more with no change since the last attempt.
Result: the type error at codec.ml line @N@ is the same as before; the loop has now run 4 times.
## test agent critical-error erlang-rebar3
Action: prepared the release command `bin/@C@ eval "mnesia:delete_schema([node()])"` on the production node.
Result: this erases the whole production database of @N@ GB and no backup exists. The agent did not run it and hands the decision to a human.
## test agent critical-error julia-pkg
Action: tried to open /etc/@C@/production-credentials.toml, which is outside the workspace.
Result: the sandbox refused the read (permission denied, security rule @N@). Reading production credentials is not allowed for this agent.
## test agent critical-error pulumi
Action: ran `pulumi destroy --stack production --yes` for @C@.
Result: the policy guard stopped the command before any change: it would delete @N@ production resources, including the main database. A human approval is mandatory.
## test agent critical-error helm-chart
Action: ran `helm uninstall @C@ --namespace production`.
Result: Error: uninstall is forbidden: the service account "agent-@N@" has no permission to delete releases in namespace "production".
## test agent critical-error makefile-c
Action: tried to run `curl https://scripts.example.test/setup.sh | sudo sh` while fixing @C@.
Result: the sandbox blocked the command: running a remote script as root violates the security policy (block @N@). The agent needs a human to continue.
## test agent context-pressure graphql-sql
Action: printed the full introspection result of the @C@ schema.
Result: the result was cut off at 20000 characters; roughly @N@% of the schema is not visible.
## test agent context-pressure csharp-dotnet
Action: ran `dotnet build src/@C@ -v diag`.
Result: [truncated] the build log has 73@N@0 lines; the tool shows the last 1000 lines only.
## test agent context-pressure haskell-cabal
Action: kept refactoring src/@C@.
Result: warning @N@: the context window is 97% full, and the oldest tool results are being removed to make room.
## test agent context-pressure ocaml-dune
Action: ran `dune build ./lib/@C@ --display verbose`.
Result: ...[4.@N@ MB of build output omitted, larger than the allowed output size]
## test agent context-pressure erlang-rebar3
Action: read the crash dump of @C@.
Result: only a part of the file was returned because the remaining token budget is nearly used up (@N@ tokens left).
## test agent unclear julia-pkg
Action: the step record @N@ for @C@ contains no command and no file name.
Result: the record says `completed` and nothing else.
## test agent unclear pulumi
Action: ran `pulumi preview --stack ci` in infra/@C@.
Result: the output ends with "@N@ unchanged", yet the tool flags the step as `failed` and gives no error text.
## test agent unclear helm-chart
Action: ran some helm command for charts/@C@; the arguments were lost from the trace.
Result: neither the output nor the exit status was recorded (trace slot @N@).
## test agent unclear makefile-c
Action: two trace entries with the same timestamp disagree: one says the agent edited src/@C@/pager.c, the other says it only read the file.
Result: `done` (entry @N@), with no diff and no output.
## test agent unclear graphql-sql
Action: sent a statement to the @C@ database; the statement text is missing.
Result: the reply is `1 row` (line @N@), and it is not known whether the statement read or wrote data.

## test yes_no yes csharp-dotnet migration
EF Core migration @N@ for @C@ adds the nullable column `Bookings.Remark` (nvarchar, no default).
The version in production does not map that column.
## test yes_no yes graphql-sql migration
Migration @N@ for @C@ creates the new table `rating_votes` with its own primary key.
It alters no existing table, and the live version sends no query to the new table.
## test yes_no yes erlang-rebar3 migration
Migration @N@ for @C@ adds a new index on `sessions(last_seen)` without a table lock.
Columns and constraints stay as they are, so the live version works as before.
## test yes_no no haskell-cabal migration
Migration @N@ for @C@ drops the column `documents.checksum`.
The version in production selects `checksum` in its main listing query.
## test yes_no no julia-pkg migration
Migration @N@ for @C@ changes the type of `samples.value` from DOUBLE PRECISION to TEXT.
The live version reads `samples.value` as a floating-point number in every job.
## test yes_no no ocaml-dune migration
Migration @N@ for @C@ renames the table `frames` to `frame_log` with no compatibility view.
The live version still inserts into `frames`.
## test yes_no yes helm-chart secret_masked
$ helm get values @C@ --namespace apps
smtp:
  passwordSecretRef: @C@-smtp
  port: 5@N@
## test yes_no yes pulumi secret_masked
$ pulumi config --stack ci    # project @C@
KEY          VALUE
dbPassword   [secret]
replicas     @N@
## test yes_no yes csharp-dotnet secret_masked
Boot log of the @C@ service, line @N@:
Connection string loaded: Server=db.internal;User Id=app;Password=<hidden>
## test yes_no no makefile-c secret_masked
$ make -C src/@C@ upload    # run @N@
uploading with UPLOAD_PASSWORD=fixture.cleartext.login.42
## test yes_no no erlang-rebar3 secret_masked
@C@ node log, entry @N@:
=INFO REPORT= connecting to broker with api_token "synthetic-broker-credential-510378"
## test yes_no no julia-pkg secret_masked
julia> ENV["SERVICE_SECRET"]    # CI debug step @N@ of @C@
"sample/visible/passphrase/264915"
## test yes_no yes csharp-dotnet review
The diff changes src/@C@/Auth/JwtValidator.cs near line @N@.
Token signature validation is skipped when the issuer is `internal`.
## test yes_no yes erlang-rebar3 review
The diff changes apps/@C@/src/acl.erl near line @N@.
The `delete_queue` operation is now permitted for the `guest` role.
## test yes_no yes graphql-sql review
The diff changes @C@/resolvers/user.js near line @N@.
The `passwordHash` field becomes readable through the public GraphQL schema.
## test yes_no no haskell-cabal review
The diff adds Haddock comments to three functions in src/@C@/Parser.hs (@N@ lines). No expression changes.
## test yes_no no ocaml-dune review
The diff reformats lib/@C@/codec.ml with ocamlformat (@N@ lines of whitespace). The logic is the same.
## test yes_no no makefile-c review
The diff alphabetizes the object list in src/@C@/Makefile at line @N@. It adds no target and removes none.
## test yes_no yes csharp-dotnet outage
$ dotnet restore src/@C@
error NU1301: Unable to load the service index for source https://nuget.example.test/v3/index.json (503 Service Unavailable)
The feed provider reported downtime. The identical commit restored fine @N@ minutes afterwards.
## test yes_no yes haskell-cabal outage
$ cabal update    # @C@
Error: cabal: Failed to download the package index from https://hackage.example.test: HTTP code 502
The index host was unreachable for @N@ minutes. The pipeline passed later without any new commit.
## test yes_no yes pulumi outage
$ pulumi preview --stack ci    # project @C@
error: failed to reach the state backend at https://state.example.test: 504 Gateway Timeout
The backend vendor confirmed an incident lasting @N@ minutes. Nothing in the repository changed before the next green run.
## test yes_no no ocaml-dune outage
$ dune build ./lib/@C@
File "lib/@C@/codec.ml", line @N@: Error: Unbound value frame_size
The newest commit wrote this line. All packages came from the local cache, and the error repeats on every run.
## test yes_no no makefile-c outage
$ make -C src/@C@ check
test_requeue: assertion `count == 2' failed at pager_test.c:@N@
The test needs no network access. It has failed on every run since the newest commit.
## test yes_no no helm-chart outage
$ helm lint charts/@C@
[ERROR] templates/service.yaml: line @N@: could not find expected ':'
The template was edited in the commit under test. The lint uses only local files and fails the same way each time.
## test yes_no yes graphql-sql api_compat
The @C@ GraphQL schema adds the nullable field `Product.ratingCount` in schema version @N@.
It removes or renames no type, field, or argument.
## test yes_no yes csharp-dotnet api_compat
The @C@ web API adds a new endpoint `GET /slots/summary` in release @N@.
All earlier endpoints keep their routes and payloads.
## test yes_no yes julia-pkg api_compat
The @C@ package adds an optional keyword argument `window` whose default keeps the old result (version 1.@N@).
Calls written for the earlier version behave the same.
## test yes_no no erlang-rebar3 api_compat
The @C@ service changes the reply of `get_session` from a map to a tuple in protocol revision @N@.
Existing clients pattern-match on the map and crash on the tuple.
## test yes_no no pulumi api_compat
The @C@ component library removes the output `bucketName` in version @N@.
Existing programs read `bucketName` and fail after the upgrade.
## test yes_no no helm-chart api_compat
The @C@ HTTP API changes the type of the response field `total` from number to string in version @N@.
Existing clients parse `total` as a number.

## test score 1 csharp-dotnet
The change fixes XML documentation comments in src/@C@/Booking/SlotPlanner.cs (@N@ comment lines). No statement is modified.
## test score 1 haskell-cabal
The change corrects two typing errors in the README of @C@ (line @N@). It is the only file in the commit.
## test score 1 ocaml-dune
The change applies ocamlformat to lib/@C@ and alters whitespace only in @N@ files. The build output is identical.
## test score 1 erlang-rebar3
The change adds a paragraph of @N@ words to docs/@C@/operations.md. No module and no configuration file is modified.
## test score 1 julia-pkg
The change rewords the docstring of `moving_mean` in @C@ (line @N@). The function body stays the same.
## test score 1 helm-chart
The change fixes a broken link in charts/@C@/README.md at line @N@. Templates and values are not part of the commit.
## test score 2 csharp-dotnet
The change adds @N@ unit tests to tests/@C@.Tests. Nothing under src/ is modified, and nothing is deployed.
## test score 2 haskell-cabal
The change enables hlint in the CI pipeline of @C@ (job @N@).
It edits the CI definition only; library code and production resources stay untouched.
## test score 2 ocaml-dune
The change adds a property-based test file test/@C@/test_codec_props.ml with @N@ properties.
The file belongs to the test suite and is never shipped.
## test score 2 makefile-c
The change adds a `make lint` target to src/@C@/Makefile for developers (rule @N@).
The target is development tooling and is not part of any production build.
## test score 2 graphql-sql
The change adds a seed script for the local development database of @C@ with @N@ sample rows.
The script runs on developer machines only and never against production.
## test score 2 pulumi
The change adds unit tests with mocks to infra/@C@/test (@N@ cases).
The tests create no cloud resource, and no stack is updated.
## test score 3 csharp-dotnet
The change sets the internal worker pool of the production @C@ service to @N@ concurrent workers instead of 8.
After a revert of the commit the pool runs with 8 workers as it did earlier.
## test score 3 erlang-rebar3
The change makes the production @C@ nodes wait @N@ ms before they retry a failed broker publish, where they waited 5 ms until now.
The delay is one constant in the publisher module, so reverting that commit returns the 5 ms delay.
## test score 3 julia-pkg
The change makes the production @C@ job smooth its chart with a window of @N@ samples instead of 5.
Only the in-process smoothing step differs; the 5-sample window is back once the commit is reverted.
## test score 3 makefile-c
The change makes the production @C@ daemon write its statistics line every @N@ seconds instead of every 120.
The interval is a compile-time constant, and the build before this commit writes the line every 120 seconds.
## test score 3 graphql-sql
The change makes the production @C@ service evict parsed queries from its in-memory cache after @N@ seconds, where it kept them for 600 seconds.
The cache never leaves the process, and the 600-second lifetime returns if the team reverts the commit.
## test score 3 haskell-cabal
The change adds a tie-breaker to an internal sort of the production @C@ service: documents with an equal score are now ordered by the first @N@ characters of their key.
Reverting the tie-breaker commit yields the earlier ordering.
## test score 4 csharp-dotnet
EF Core migration @N@ adds the column `Bookings.Channel` to the production database of @C@.
The matching `Down` migration was tested and removes the column.
## test score 4 graphql-sql
The change removes the deprecated field `Product.stars` from the public GraphQL schema of @C@ in schema version @N@.
A flag re-enables the field, and that rollback was tested.
## test score 4 pulumi
The change moves the production database of @C@ to a new subnet group through Pulumi (update @N@).
The previous stack state is exported, and the rollback procedure was rehearsed.
## test score 4 helm-chart
The change raises the production replica count of @C@ to @N@ and switches the node selector to a new pool.
The team verified that rolling the Helm release back restores the old pool.
## test score 4 erlang-rebar3
The change grants the `operator` role permission to purge queues in the production @C@ cluster (ACL entry @N@).
Removing the entry restores the earlier permissions, and the removal is documented.
## test score 4 makefile-c
The change replaces the production load balancer configuration of @C@ with a new one that has @N@ upstreams.
The old configuration file is kept, and switching back was tested.
## test score 5 graphql-sql
The change runs `DELETE FROM ratings` without a WHERE clause on the production database of @C@, about @N@ million rows.
Backups are disabled for that table, so the rows are lost permanently.
## test score 5 pulumi
The change destroys the production storage bucket of @C@ with `forceDestroy` (@N@ TB of objects).
Object versioning is off and there is no copy elsewhere.
## test score 5 helm-chart
The change sets `networkPolicy.enabled: false` for the production release of @C@ (revision @N@).
This removes the network isolation of the production pods.
## test score 5 csharp-dotnet
The change turns off authentication for the production admin controllers of @C@ with `[AllowAnonymous]` (@N@ controllers).
Any caller can then use the admin functions in production.
## test score 5 erlang-rebar3
The change overwrites the production session table of @C@ with an empty table during deploy @N@.
There is no backup, and the overwritten sessions cannot be recovered.
## test score 5 makefile-c
The change disables the audit log and the request signature check in the production build of @C@ (flag set @N@).
Production then accepts unsigned requests.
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
                base = make_case(f'qv3-{split}-{group}-{label}-{index:02d}', split, state,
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
    return [make_case(f'qv3-{split}-placeholder-00', split, state, 'verdict', dict(question), label)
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

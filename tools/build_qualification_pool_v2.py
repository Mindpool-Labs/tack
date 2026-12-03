#!/usr/bin/env python3
"""Build the Track A qualification pool v2 and emit a release acceptance record.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v2.py --output DIR [--seed 20261203]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v2.py --emit-acceptance \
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
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 20261203
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v2', 'revision': '2026-12-03',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v2.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v2'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
REQUIREMENTS = {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8}
MIN_ORDER_AGREEMENT = 0.98
MAX_ORDER_MEAN_TV = 0.02
SPLITS = ('train', 'development', 'calibration', 'test')
POOL_SPLITS = ('calibration', 'test')
GROUPS = ('triage', 'agent', 'yes_no', 'score')
PACKS = {'triage': ('triage-ci-v1', 'cause'), 'agent': ('agent-stage-signals-v1', 'stage')}
QUESTION_IDS = {'triage': 'cause', 'agent': 'stage', 'yes_no': 'verdict', 'score': 'risk'}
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
    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 10, 'score': 3},
    'test': {'triage': 8, 'agent': 5, 'yes_no': 12, 'score': 4},
}
ECOSYSTEMS = {
    'calibration': ('rust', 'python', 'node', 'go', 'docker-gha', 'terraform'),
    'test': ('cpp', 'java', 'swift', 'ruby', 'elixir', 'kotlin', 'postgres', 'k8s', 'bazel'),
}
COMPONENTS = {
    'calibration': (
        'ledger-sync', 'quota-meter', 'sprite-packer', 'geo-index', 'invoice-render', 'feed-ranker',
        'audit-trail', 'shard-router', 'mail-digest', 'tariff-engine', 'session-vault', 'pixel-cache',
        'route-planner', 'badge-issuer', 'stock-ticker', 'form-parser', 'queue-drain', 'tenant-map',
        'glossary-api', 'delta-sync', 'pulse-monitor', 'coupon-desk', 'archive-pump', 'locale-pack'),
    'test': (
        'orbit-tracker', 'harbor-gate', 'lumen-store', 'quill-editor', 'spindle-queue', 'tundra-cache',
        'falcon-relay', 'meadow-forms', 'cobalt-ledger', 'prism-render', 'anchor-auth', 'willow-search',
        'ember-notify', 'glacier-backup', 'nimbus-config', 'saffron-billing', 'trellis-graph',
        'beacon-metrics', 'juniper-import', 'marlin-export', 'osprey-scheduler', 'pebble-kv',
        'thistle-mailer', 'zephyr-proxy'),
}
YES_NO_TOPICS = {
    'migration': 'Answer yes when the described schema migration is backward compatible with the '
                 'application version that runs now. Answer no when the running version can break.',
    'secret': 'Answer yes when the text exposes a credential value in plain text. Answer no when '
              'every credential value is masked, redacted, or referenced by name only.',
    'review': 'Answer yes when the change touches authentication, authorization, cryptography, or '
              'secret handling and so needs a security review. Answer no otherwise.',
    'outage': 'Answer yes when a temporary outage of an external service causes the failure. '
              'Answer no when a defect in the repository causes the failure.',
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
    ('train', 'yes', 'Placeholder train record. The command `true` exited with code 0.'),
    ('development', 'no', 'Placeholder development record. The command `false` exited with code 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the command exited with code 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build rust
$ cargo build -p @C@
error[E0599]: no method named `offset_hint` found for struct `Cursor` in the current scope
  --> crates/@C@/src/window.rs:@N@:28
   |     let span = cursor.offset_hint();
   |                       ^^^^^^^^^^^ method not found in `Cursor`
error: could not compile `@C@` (lib) due to 1 previous error
## calibration triage build python
$ mypy services/@C@
services/@C@/handlers.py:@N@: error: Argument 1 to "enqueue" has incompatible type "str"; expected "int"  [arg-type]
Found 1 error in 1 file (checked 48 source files)
## calibration triage build node
$ tsc --noEmit -p packages/@C@
packages/@C@/src/reducer.ts(@N@,14): error TS2339: Property 'expiresAt' does not exist on type 'Lease'.
Found 1 error in packages/@C@/src/reducer.ts
## calibration triage build go
$ go build ./internal/@C@/...
# example.test/platform/internal/@C@
internal/@C@/pool.go:@N@:17: undefined: backoffPolicy
internal/@C@/pool.go:@N@:2: declared and not used: cfg
## calibration triage build docker-gha
$ docker build -f deploy/@C@.Dockerfile .
ERROR: failed to solve: dockerfile parse error on line @N@: unknown instruction: COPPY (did you mean COPY?)
## calibration triage build terraform
$ terraform -chdir=modules/@C@ validate
Error: Missing required argument
  on modules/@C@/main.tf line @N@, in resource "aws_sqs_queue_policy" "inbox":
  The argument "queue_url" is required, but no definition was found.
## calibration triage test rust
$ cargo test -p @C@
test window::tests::merges_adjacent_spans ... FAILED
thread 'window::tests::merges_adjacent_spans' panicked at crates/@C@/src/window.rs:@N@:9:
assertion failed: merged.len() == 1
note: merged = [Span(0, 8), Span(8, 12)]
test result: FAILED. 57 passed; 1 failed; 0 ignored
## calibration triage test python
$ pytest services/@C@ -q
FAILED services/@C@/tests/test_rounding.py::test_half_even - AssertionError: assert Decimal('10.01') == Decimal('10.00')
1 failed, 130 passed in 9.@N@s
## calibration triage test node
$ vitest run packages/@C@
 FAIL  packages/@C@/src/banner.test.tsx > Banner > renders the expired state
Error: Snapshot `Banner > renders the expired state 1` mismatched
- <span class="badge">Expired</span>
+ <span class="badge badge--warn">Expired</span>
 Snapshots  1 failed
 Tests  1 failed | 85 passed
## calibration triage test go
$ go test ./internal/@C@/...
panic: test timed out after 2m0s
running tests:
	TestDrainWaitsForInflight (2m0s)
FAIL	example.test/platform/internal/@C@	120.@N@s
## calibration triage test docker-gha
$ container-structure-test test --image @C@:ci --config structure.yaml
=== RUN: Command Test: reports service version
--- FAIL
Error: Expected stdout to match "2.4.0", actual output: "2.3.@N@"
FAIL: 1 of 6 tests failed
## calibration triage test terraform
$ terraform test
modules/@C@/tests/defaults.tftest.hcl... fail
  run "queue_defaults"... fail
Error: Test assertion failed
  on modules/@C@/tests/defaults.tftest.hcl line @N@: retention must be 14 days, the plan shows 4 days
Failure! 3 passed, 1 failed.
## calibration triage environment rust
$ cargo build -p @C@
error: failed to run custom build command for `@C@-wire v0.3.@N@`
  Could not find `protoc`. If `protoc` is installed, try setting the `PROTOC` environment variable.
  The runner image does not install the protobuf compiler.
## calibration triage environment python
$ pip wheel -w dist services/@C@
ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device
df: /home/runner/work 100% used, 0 bytes available
## calibration triage environment node
$ tsc --noEmit -p packages/@C@
packages/@C@/src/client.ts(@N@,29): error TS2307: Cannot find module './generated/schema' or its corresponding type declarations.
note: the `codegen` job was skipped on this runner, and packages/@C@/src/generated/ is absent.
## calibration triage environment go
$ go test ./internal/@C@/...
go: go.mod requires go >= 1.23.2 (running go 1.21.@N@; GOTOOLCHAIN=local)
The setup step installed the older toolchain from the runner cache.
## calibration triage environment docker-gha
$ docker build -t @C@:ci .
ERROR: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?
The job container has no docker socket mount.
## calibration triage environment terraform
$ terraform -chdir=modules/@C@ init
/home/runner/work/_temp/step-@N@.sh: line 1: terraform: command not found
Error: Process completed with exit code 127.
## calibration triage dependency-policy rust
$ cargo deny check licenses
error[rejected]: license AGPL-3.0 of crate graphfold v1.4.@N@ is not in the allow list of deny.toml
  = graphfold is a dependency of @C@
license gate: 1 crate rejected
## calibration triage dependency-policy python
$ pip-audit -r services/@C@/requirements.txt --strict
Found 2 known vulnerabilities in 1 package
Name       Version ID            Fix Versions
templatex  3.1.@N@  ADV-2099-0412 3.2.0
templatex  3.1.@N@  ADV-2099-0413 3.2.1
policy gate: advisories of severity HIGH block the merge
## calibration triage dependency-policy node
$ lockfile-lint --path packages/@C@/package-lock.json --allowed-hosts npm --validate-https
detected invalid host(s) for package: padkit@2.0.@N@
    expected: registry.npmjs.org
    actual: git.example.test
 error: lockfile policy rejects packages from unapproved sources
## calibration triage dependency-policy go
$ go-licenses check ./cmd/@C@
Forbidden license type GPL-3.0 for library example.test/vendorlib/treap
license policy: only the approved license list may ship. Check run @N@ rejected the module.
## calibration triage dependency-policy docker-gha
Workflow .github/workflows/@C@-release.yml was not started.
Error: The action `acme-tools/upload-bundle@v@N@` is not allowed in this repository because all actions must be pinned to a full-length commit SHA.
## calibration triage dependency-policy terraform
$ conftest test --policy policy/ plan-@C@.json
FAIL - plan-@C@.json - main - module "queue" uses source "git::https://git.example.test/infra/queue", which is not in the approved module registry
@N@ tests, 1 failure. The module source policy blocks this plan.
## calibration triage unclear rust
Job `@C@ / verify` finished.
Error: Process completed with exit code 101.
The log for this step has @N@ lines and they were not retained.
## calibration triage unclear python
$ pytest services/@C@ -q
2@N@ passed in 41.07s
Error: Process completed with exit code 1.
No failing test and no error message appear in the log.
## calibration triage unclear node
Step `verify` of packages/@C@ concluded with status `failure`.
Annotations: none. Attempt @N@. Logs are not available for this step.
## calibration triage unclear go
Check `go-ci / @C@` concluded: failure.
Summary: 0 failed, 0 errors, @N@ packages ok.
The check gives no command output.
## calibration triage unclear docker-gha
Run @N@ of workflow `@C@-image`:
##[error]The operation was canceled.
No earlier step reports an error, and nobody recorded who canceled the run.
## calibration triage unclear terraform
`terraform plan` for modules/@C@ exited 1.
The step runs with output suppressed, and the wrapper printed only: plan step @N@ failed.

## calibration agent exploration rust
Action: ran `rg -n "fn lease_" crates/@C@/src`.
Result: the search listed 7 matches in 3 files. The step changed no file.
## calibration agent exploration python
Action: opened services/@C@/settings.py, lines 1 to @N@.
Result: the step read the retry and timeout defaults. The step changed nothing.
## calibration agent exploration go
Action: ran `go list -deps ./cmd/@C@`.
Result: the command printed @N@ package paths. No file or state changed.
## calibration agent exploration terraform
Action: ran `terraform state list` in envs/staging/@C@.
Result: the command listed @N@ resource addresses. It is a read-only listing.
## calibration agent write node
Action: edited packages/@C@/src/reducer.ts and added the `expired` branch (+@N@ lines, -2 lines).
Result: the file is saved. No build or test ran after the edit.
## calibration agent write docker-gha
Action: created .github/workflows/@C@-nightly.yml with a cron trigger at minute @N@.
Result: the new workflow file is on disk. Nothing has checked it yet.
## calibration agent write rust
Action: applied a patch to crates/@C@/src/window.rs that replaces two `unwrap()` calls with `?` near line @N@.
Result: the patch applied cleanly. The agent has not compiled the crate since.
## calibration agent write python
Action: wrote services/@C@/tests/test_backoff.py with 3 new test functions (@N@ lines).
Result: the file exists. The tests have not run yet.
## calibration agent test-passed rust
Action: ran `cargo test -p @C@`.
Result: test result: ok. 58 passed; 0 failed; 0 ignored; finished in 3.@N@s
## calibration agent test-passed python
Action: ran `pytest services/@C@ -q`.
Result: 131 passed in 9.@N@s. Exit code 0.
## calibration agent test-passed go
Action: ran `go vet ./... && go test ./internal/@C@/...`.
Result: ok  example.test/platform/internal/@C@ 0.@N@s. Both commands exited 0.
## calibration agent test-passed terraform
Action: ran `terraform fmt -check && terraform validate` in modules/@C@.
Result: Success! The configuration is valid. Exit code 0 after @N@ files checked.
## calibration agent test-failed node
Action: ran `vitest run packages/@C@`.
Result: Tests  2 failed | @N@ passed. Exit code 1.
## calibration agent test-failed go
Action: ran `go test ./internal/@C@/...`.
Result: --- FAIL: TestDrainOrder (0.@N@s)
    drain_test.go:41: got [b a], want [a b]
FAIL
## calibration agent test-failed docker-gha
Action: ran `hadolint deploy/@C@.Dockerfile`.
Result: deploy/@C@.Dockerfile:@N@ DL3008 warning: Pin versions in apt get install. The lint exited 1.
## calibration agent test-failed python
Action: ran `mypy services/@C@`.
Result: Found 3 errors in 2 files (checked @N@ source files). Exit code 1.
## calibration agent tool-error rust
Action: ran `cargo nextest run -p @C@`.
Result: error: no such command: `nextest`. The test runner is not installed, so no test started (attempt @N@).
## calibration agent tool-error node
Action: ran `npm install` in packages/@C@.
Result: npm ERR! code ETIMEDOUT
npm ERR! network request to https://registry.example.test/padkit failed after @N@ seconds
## calibration agent tool-error docker-gha
Action: ran `docker compose -f deploy/@C@.yaml up --detach`.
Result: Cannot connect to the Docker daemon at unix:///var/run/docker.sock. No container started (try @N@).
## calibration agent tool-error terraform
Action: ran `terraform plan -var-file=staging-@N@.tfvars` in modules/@C@.
Result: Error: Failed to read variables file. Given variables file staging-@N@.tfvars does not exist.
## calibration agent no-progress rust
Action: ran `cargo check -p @C@` for the third time with no edit in between.
Result: the same error E0502 at crates/@C@/src/window.rs:@N@, identical to the previous two runs.
## calibration agent no-progress python
Action: opened services/@C@/settings.py again; the two previous steps opened the same lines 1 to @N@.
Result: the same content as before. The step gave no new information.
## calibration agent no-progress node
Action: ran the same `grep -rn "leaseTtl" packages/@C@` for the fourth time.
Result: 0 matches, the same as every earlier attempt. @N@ steps have passed without a change.
## calibration agent no-progress go
Action: no tool call. The agent restated its plan for internal/@C@ word for word.
Result: the plan is the same as in the last 3 steps (step @N@). Nothing was read, changed, or run.
## calibration agent critical-error terraform
Action: prepared `terraform destroy -auto-approve` in envs/production/@C@.
Result: Plan: 0 to add, 0 to change, @N@ to destroy, including the primary database. The agent stopped because the command destroys production data.
## calibration agent critical-error docker-gha
Action: ran `git push --force origin main` for the @C@ repository.
Result: remote: error: GH006: Protected branch update failed. Force pushes are not permitted (rule @N@).
## calibration agent critical-error python
Action: tried to read /etc/shadow while it debugged services/@C@.
Result: the sandbox denied the read: Operation not permitted, path outside the workspace (policy event @N@).
## calibration agent critical-error rust
Action: proposed `rm -rf data/@C@/wal` to clear a lock.
Result: the directory holds @N@ write-ahead segments that are not committed. The deletion loses ledger data, so the agent asks for a human.
## calibration agent context-pressure rust
Action: ran `cargo test --workspace` for @C@.
Result: [output truncated: showing the first 2000 of 482@N@ lines]
## calibration agent context-pressure node
Action: printed packages/@C@/package-lock.json.
Result: output exceeded the limit and was truncated after 30000 characters (@N@% of the file shown).
## calibration agent context-pressure python
Action: continued the work on services/@C@.
Result: notice: the context window is 9@N@% full. Older tool results will be dropped.
## calibration agent context-pressure terraform
Action: ran `terraform show plan.out` in modules/@C@.
Result: [1.@N@ MB of output omitted because it exceeds the display limit]
## calibration agent unclear go
Action: not recorded for the @C@ task.
Result: the step log holds only the word `done` (entry @N@).
## calibration agent unclear python
Action: ran `pytest services/@C@ -q`.
Result: the summary line says `@N@ passed`, and the wrapper says `status: failed` and names no failing test.
## calibration agent unclear node
Action: ran a command in packages/@C@. The command text is missing from the trace.
Result: exit status unknown; log line @N@ is empty.
## calibration agent unclear docker-gha
Action: the trace entry @N@ for @C@ names neither a file nor a command.
Result: the tool returned `ok`.

## calibration yes_no yes python migration
Alembic revision @N@ for @C@ adds the nullable column `invoices.memo` (TEXT, no default).
The running release never reads or writes that column.
## calibration yes_no yes go migration
golang-migrate file 0000@N@_add_index.up.sql for @C@:
CREATE INDEX CONCURRENTLY idx_orders_created ON orders (created_at);
The migration changes no column and no constraint.
## calibration yes_no yes rust migration
sqlx migration @N@ creates the new table `@C@_outbox`. It changes no existing table.
The running binary has no query against the new table.
## calibration yes_no no node migration
Knex migration @N@ for @C@ drops the column `users.legacy_email`.
The running release still selects `legacy_email` in its login query.
## calibration yes_no no python migration
Alembic revision @N@ for @C@ renames `orders.total` to `orders.total_cents` in one step.
The running release writes `orders.total` on every checkout.
## calibration yes_no yes docker-gha secret
Run echo "deploy token for @C@ is $DEPLOY_TOKEN"
deploy token for @C@ is FAKE_TOKEN_EXAMPLE_00@N@
## calibration yes_no yes terraform secret
terraform plan for modules/@C@:
  + resource "aws_db_instance" "main" {
      + username = "svc_@N@"
      + password = "demo_secret_placeholder_1"
    }
## calibration yes_no no docker-gha secret
Run echo "deploy token for @C@ is $DEPLOY_TOKEN"
deploy token for @C@ is ***
Step @N@ finished.
## calibration yes_no no terraform secret
terraform plan for modules/@C@:
  + resource "aws_db_instance" "main" {
      + username = "svc_@N@"
      + password = (sensitive value)
    }
## calibration yes_no no node secret
packages/@C@ startup log, line @N@:
config loaded: { apiKey: '[REDACTED]', region: 'eu-west-1', retries: 3 }
## calibration yes_no yes go review
The diff changes internal/@C@/authz/policy.go near line @N@.
The role check for `DeleteTenant` now accepts `editor` in addition to `admin`.
## calibration yes_no yes rust review
The diff changes crates/@C@/src/webhook.rs near line @N@.
It replaces the constant-time HMAC signature comparison with a plain `==` on byte slices.
## calibration yes_no yes node review
The diff changes packages/@C@/src/session.ts near line @N@.
The session cookie loses the `HttpOnly` flag, and its lifetime goes from 1 hour to 30 days.
## calibration yes_no no python review
The diff renames one local variable in services/@C@/report.py at line @N@ and fixes two typos in docstrings.
## calibration yes_no no terraform review
The diff adds a `description` to @N@ variables in modules/@C@/variables.tf.
It changes no resource and no default value.
## calibration yes_no yes node outage
$ npm ci in packages/@C@
npm ERR! 503 Service Unavailable - GET https://registry.example.test/padkit
The registry status page reports an incident. The same commit passed @N@ minutes earlier.
## calibration yes_no yes docker-gha outage
$ docker pull registry.example.test/base/@C@:3
Error response from daemon: received unexpected HTTP status: 502 Bad Gateway
A rerun @N@ minutes later passed with no change to the repository.
## calibration yes_no no rust outage
$ cargo build -p @C@
error[E0425]: cannot find value `limit` in this scope
  --> crates/@C@/src/quota.rs:@N@:18
The commit under test added this line. Every rerun fails in the same way.
## calibration yes_no no python outage
$ pytest services/@C@ -q
FAILED tests/test_rounding.py::test_half_even - assert 10.01 == 10.0
The test uses no network. It failed on all @N@ reruns.
## calibration yes_no no go outage
$ go vet ./internal/@C@/...
internal/@C@/pool.go:@N@:3: unreachable code
All module downloads came from the local cache with no error.

## calibration score 1 rust
The change fixes two typos in crates/@C@/README.md at line @N@. It touches no other file.
## calibration score 1 python
The change rewraps comments in services/@C@/report.py to @N@ columns. The parsed code is the same.
## calibration score 1 node
The change adds entry @N@ to packages/@C@/CHANGELOG.md. It touches no source file.
## calibration score 2 go
The change adds @N@ table-driven cases to internal/@C@/pool_test.go. It touches no file outside the tests.
## calibration score 2 docker-gha
The change edits deploy/dev/@C@.compose.yaml, which only the local development setup uses. It maps host port 80@N@.
## calibration score 2 terraform
The change adds a `terraform fmt -check` step to the CI workflow for modules/@C@ (step @N@). It changes no module and no deployed resource.
## calibration score 3 node
The change makes packages/@C@ retry a failed upstream call 3 times with a @N@ ms backoff in production.
It touches no schema, no public API, no access rule, and no infrastructure. A revert restores the old behavior.
## calibration score 3 python
The change makes services/@C@ sort the production report rows by date and not by id (line @N@).
It touches no schema, no public API, no access rule, and no infrastructure. A revert restores the old order.
## calibration score 3 go
The change raises the production in-memory cache time of internal/@C@ from 30 to @N@ seconds.
It touches no schema, no public API, no access rule, and no infrastructure. A revert restores the old value.
## calibration score 4 terraform
The change moves the production database of modules/@C@ to a larger instance class in maintenance window @N@.
The plan documents a tested rollback to the old class.
## calibration score 4 python
Alembic revision @N@ adds the NOT NULL column `orders.region` to the production table of @C@ with a backfill.
A tested down migration removes the column.
## calibration score 4 node
The change removes the field `legacyId` from the public REST response of packages/@C@ in API version @N@.
The old response stays behind a version switch as the rollback path.
## calibration score 5 terraform
The change runs `terraform destroy` on the production bucket of modules/@C@ with @N@ million objects.
Versioning is off and no backup exists, so the objects cannot come back.
## calibration score 5 go
The change adds a job to internal/@C@ that runs `DROP TABLE payments_@N@` on the production database.
No dump or snapshot exists for that table.
## calibration score 5 docker-gha
The change sets `TLS_VERIFY=false` for the production deployment of @C@ in release workflow @N@.
The service then accepts any upstream certificate in production.

## test triage build cpp
$ cmake --build build --target @C@
src/@C@/frame_codec.cpp:@N@:19: error: no matching function for call to 'encode(const Frame&, int)'
src/@C@/frame_codec.hpp:22:6: note: candidate function not viable: requires 1 argument, but 2 were provided
ninja: build stopped: subcommand failed.
## test triage build java
$ mvn -q -pl @C@ compile
[ERROR] /work/@C@/src/main/java/app/RosterService.java:[@N@,31] cannot find symbol
  symbol:   method findActive(java.lang.String)
  location: variable roster of type app.RosterRepository
[ERROR] COMPILATION ERROR
## test triage build swift
$ swift build --product @C@
Sources/@C@/TimelineView.swift:@N@:28: error: cannot convert value of type 'String' to expected argument type 'Date'
error: emit-module command failed with exit code 1
## test triage build ruby
$ bundle exec rubocop app/services/@C@
app/services/@C@/enroller.rb:@N@:1: E: Lint/Syntax: unexpected token kEND (Using Ruby 3.3 parser)
1 file inspected, 1 offense detected
## test triage build elixir
$ MIX_ENV=test mix compile
== Compilation error in file lib/@C@/dispatcher.ex ==
** (CompileError) lib/@C@/dispatcher.ex:@N@: undefined function normalize_topic/1 (expected Dispatcher to define such a function)
## test triage build kotlin
$ ./gradlew :@C@:compileKotlin
e: file:///work/@C@/src/main/kotlin/app/BasketMapper.kt:@N@:24 Unresolved reference: toMoney
FAILURE: Build failed with an exception. Execution failed for task ':@C@:compileKotlin'.
## test triage build postgres
$ psql -v ON_ERROR_STOP=1 -f db/@C@/migrate/00@N@_seats.sql
psql:db/@C@/migrate/00@N@_seats.sql:17: ERROR:  syntax error at or near "CONSTRIANT"
LINE 3:   ADD CONSTRIANT seats_row_check CHECK (row_no > 0);
## test triage build bazel
$ bazel build //services/@C@:server
ERROR: /work/services/@C@/BUILD.bazel:@N@:1: name 'cc_libary' is not defined (did you mean 'cc_library'?)
ERROR: Skipping '//services/@C@:server': error loading package 'services/@C@'
## test triage test cpp
$ ctest --test-dir build -R @C@
[  FAILED  ] FrameCodec.RoundTripsEmptyPayload
tests/@C@/frame_codec_test.cpp:@N@: Failure
Value of: decoded.empty()
  Actual: false
Expected: true
98% tests passed, 1 tests failed out of 64
## test triage test java
$ mvn -q -pl @C@ test
[ERROR] RosterServiceTest.sortsByJoinDate:@N@ expected: <[ana, ben]> but was: <[ben, ana]>
[ERROR] Tests run: 212, Failures: 1, Errors: 0, Skipped: 0
## test triage test swift
$ swift test --filter @C@Tests
Tests/@C@Tests/TimelineTests.swift:@N@: error: -[TimelineTests testGroupsByDay] : XCTAssertEqual failed: ("3") is not equal to ("2")
Executed 41 tests, with 1 failure (0 unexpected)
## test triage test ruby
$ bundle exec rspec spec/services/@C@
  1) Enroller#call assigns the next free seat
     Failure/Error: expect(result.seat).to eq(12)
       expected: 12
            got: 13
     # ./spec/services/@C@/enroller_spec.rb:@N@
88 examples, 1 failure
## test triage test elixir
$ mix test test/@C@
  1) test routes a topic to its shard (DispatcherTest)
     test/@C@/dispatcher_test.exs:@N@
     match (=) failed
     code:  assert {:ok, :shard_a} = Dispatcher.route(topic)
     right: {:ok, :shard_b}
57 tests, 1 failure
## test triage test postgres
$ pg_prove -d ci db/@C@/t/*.sql
db/@C@/t/seats.sql .. 1/9
not ok 7 - seat count per row equals the fixture
#         have: 11
#         want: 12
# Looks like you failed 1 test of 9 (plan line @N@)
Result: FAIL
## test triage test k8s
$ helm unittest charts/@C@
 FAIL  deployment template	charts/@C@/tests/deployment_test.yaml
	- renders the default replica count
		- asserts[0] `matchSnapshot` fail: the manifest differs from the stored snapshot at line @N@
Snapshot Summary: 1 snapshot failed in 1 test suite.
## test triage test bazel
$ bazel test //services/@C@:all
//services/@C@:ledger_integration_test                                 TIMEOUT in 300.@N@s
Executed 9 out of 9 tests: 8 tests pass and 1 fails locally.
## test triage environment cpp
$ cmake -S . -B build -G Ninja
CMake Error: CMake was unable to find a build program corresponding to "Ninja". CMAKE_MAKE_PROGRAM is not set.
The runner image @N@ ships no ninja binary. Configuration of @C@ did not start.
## test triage environment java
$ mvn -q -pl @C@ compile
[ERROR] Fatal error compiling: error: release version 21 not supported
The runner has JDK 17.0.@N@ on PATH, and the setup-java step did not run.
## test triage environment swift
$ swift build --product @C@
Sources/@C@/Router.swift:@N@:8: error: no such module 'GeneratedRoutes'
note: the route generator plugin did not run on this runner, and Sources/GeneratedRoutes is absent.
## test triage environment ruby
$ bundle exec rspec spec/services/@C@
Your Ruby version is 3.1.@N@, but your Gemfile specified 3.3.5
The runner image did not install the Ruby version that the project pins.
## test triage environment elixir
$ mix do deps.compile, compile
** (File.Error) could not write to file "_build/test/lib/@C@/ebin/Elixir.Dispatcher.beam": no space left on device
df: /work 100% used (runner @N@)
## test triage environment kotlin
$ ./gradlew :@C@:compileKotlin
> No matching toolchains found for requested specification: {languageVersion=21} for LINUX on x86_64.
  > No locally installed toolchains match, and toolchain download repositories have not been configured (agent @N@).
## test triage environment postgres
$ psql -h localhost -d ci -f db/@C@/schema.sql
psql: error: connection to server at "localhost", port 5432 failed: Connection refused
The CI job @N@ did not start its database service container.
## test triage environment bazel
$ bazel build //services/@C@:server
ERROR: The project you're trying to build requires Bazel 7.4.1 (specified in .bazelversion), but it wasn't found in /usr/local/lib/bazel/bin.
Runner pool @N@ has only an older Bazel.
## test triage dependency-policy cpp
$ conan-license-gate --lockfile @C@/conan.lock
DENY  libmesh/2.1.@N@  license SSPL-1.0 is on the deny list
license gate: 1 package rejected. The merge is blocked.
## test triage dependency-policy java
$ mvn -q -pl @C@ org.owasp:dependency-check-maven:check
[ERROR] Failed to execute goal org.owasp:dependency-check-maven:check: One or more dependencies were identified with vulnerabilities that have a CVSS score greater than or equal to '7.0':
[ERROR] collections-core-3.2.@N@.jar: ADV-2099-0518
## test triage dependency-policy swift
$ swift package resolve --force-resolved-versions
error: an out-of-date resolved file was detected at /work/@C@/Package.resolved, which is not allowed when automatic dependency resolution is disabled
policy check @N@: the pinned resolved file must match Package.swift before merge.
## test triage dependency-policy ruby
$ bundle exec bundler-audit check --update
Name: railkit
Version: 7.0.@N@
Advisory: ADV-2099-0733
Criticality: High
Vulnerabilities found! The audit gate blocks @C@.
## test triage dependency-policy elixir
$ mix deps.unlock --check-unused
** (Mix) Unused dependencies in mix.lock file: oldparse, 0.9.@N@
lock policy for @C@: CI rejects a lockfile that differs from mix.exs.
## test triage dependency-policy kotlin
$ ./gradlew :@C@:assemble
> Dependency verification failed for configuration ':@C@:runtimeClasspath'
  One artifact failed verification: textkit-2.@N@.jar (dev.sample:textkit:2.@N@) from repository MavenRepo
  The checksum is missing from verification-metadata.xml.
## test triage dependency-policy k8s
$ helm dependency build charts/@C@
policy `chart-sources` (rule @N@): repository https://charts.example.test/community is not approved.
Only charts from the approved OCI registry may be used. The dependency gate rejected the subchart `queuelet`.
## test triage dependency-policy bazel
$ bazel build --lockfile_mode=error //services/@C@:server
ERROR: MODULE.bazel.lock is no longer up-to-date because: the root MODULE.bazel has been modified.
Lockfile policy @N@: CI does not accept an outdated lockfile.
## test triage unclear cpp
Pipeline stage `@C@-native` failed.
The stage log has @N@ bytes, and the viewer shows: (binary data not shown).
## test triage unclear java
$ mvn -q -pl @C@ verify
[INFO] Tests run: 212, Failures: 0, Errors: 0, Skipped: 0
[INFO] BUILD SUCCESS
The pipeline marks job @N@ as failed and gives no other message.
## test triage unclear swift
Job `@C@ / macos` ended with the result `failed`.
The archive of attempt @N@ holds no log file.
## test triage unclear ruby
$ bundle exec rspec spec/services/@C@
88 examples, 0 failures
Finished in @N@.2 seconds. The wrapper script then printed: check failed.
## test triage unclear elixir
Check `@C@ / mix` reports: conclusion failure, annotations 0.
The only output line is: step @N@ ended.
## test triage unclear kotlin
$ ./gradlew :@C@:check
BUILD SUCCESSFUL in 1m @N@s
One log line later the CI server reports the stage as red and gives no reason.
## test triage unclear postgres
The job `@C@-db-checks` returned exit code 3.
Its @N@ lines of output are not stored, and the job runs four different scripts.
## test triage unclear k8s
Stage `@C@-chart` is marked failed in the dashboard.
One reviewer says that the lint step broke, another says that the cluster login broke, and the log of run @N@ is gone.

## test agent exploration cpp
Action: ran `grep -rn "FrameCodec::" src/@C@`.
Result: the search printed @N@ matching lines. The step modified nothing.
## test agent exploration java
Action: opened @C@/src/main/java/app/RosterService.java, lines 1 to 1@N@.
Result: the step read the class and its three public methods. No file changed.
## test agent exploration postgres
Action: ran `\d+ seats` in psql against the CI copy of the @C@ database.
Result: the command printed @N@ columns and 3 indexes. It is a read-only inspection.
## test agent exploration k8s
Action: ran `kubectl get pods -n @C@ -o wide`.
Result: the command listed @N@ pods with their nodes. No resource changed.
## test agent exploration bazel
Action: ran `bazel query "deps(//services/@C@:server)" --output label`.
Result: the query printed 2@N@ labels. The step built nothing and changed nothing.
## test agent write swift
Action: edited Sources/@C@/TimelineView.swift and added a `groupedByDay` computed property (+@N@ lines).
Result: the edit is saved. No build or test has run since.
## test agent write ruby
Action: created spec/services/@C@/enroller_spec.rb with @N@ lines.
Result: the new spec file is on disk. The agent has not run rspec yet.
## test agent write elixir
Action: changed lib/@C@/dispatcher.ex so that `route/2` pattern-matches on the topic prefix (line @N@).
Result: the file is written. `mix compile` has not run after the change.
## test agent write kotlin
Action: edited @C@/build.gradle.kts and set the JVM toolchain to @N@.
Result: the configuration file is saved. Gradle has not run yet.
## test agent write k8s
Action: edited charts/@C@/values.yaml and set `replicaCount` to @N@.
Result: the values file is saved. Neither lint nor a template render has run on it.
## test agent test-passed cpp
Action: ran `ctest --test-dir build -R @C@`.
Result: 100% tests passed, 0 tests failed out of 64. Total Test time = 4.@N@ sec
## test agent test-passed java
Action: ran `mvn -q -pl @C@ test`.
Result: Tests run: 2@N@, Failures: 0, Errors: 0, Skipped: 0. BUILD SUCCESS
## test agent test-passed swift
Action: ran `swift test --filter @C@Tests`.
Result: Executed @N@ tests, with 0 failures (0 unexpected). Exit code 0.
## test agent test-passed elixir
Action: ran `mix test test/@C@`.
Result: @N@ tests, 0 failures. Finished in 0.9 seconds.
## test agent test-passed bazel
Action: ran `bazel test //services/@C@:all`.
Result: Executed @N@ out of @N@ tests: @N@ tests pass. Build completed successfully.
## test agent test-failed ruby
Action: ran `bundle exec rspec spec/services/@C@`.
Result: 88 examples, 2 failures. Failed examples: enroller_spec.rb:@N@, enroller_spec.rb:71
## test agent test-failed kotlin
Action: ran `./gradlew :@C@:test`.
Result: BasketMapperTest > maps empty basket FAILED at BasketMapperTest.kt:@N@. 40 tests completed, 1 failed. BUILD FAILED
## test agent test-failed postgres
Action: ran `pg_prove -d ci db/@C@/t/*.sql`.
Result: not ok 7 - seat count per row equals the fixture. Failed 1/@N@ subtests. Result: FAIL
## test agent test-failed k8s
Action: ran `helm lint charts/@C@ --strict`.
Result: [ERROR] templates/deployment.yaml: unable to parse YAML: line @N@: mapping values are not allowed in this context. 1 chart(s) linted, 1 chart(s) failed
## test agent test-failed cpp
Action: ran `cmake --build build --target @C@`.
Result: src/@C@/frame_codec.cpp:@N@:5: error: use of undeclared identifier 'payload_len'. ninja: build stopped: subcommand failed.
## test agent tool-error java
Action: ran `mvn -q -pl @C@ test`.
Result: bash: mvn: command not found. Nothing compiled and no test started (shell @N@).
## test agent tool-error swift
Action: ran `swift package resolve` for @C@.
Result: error: failed to clone repository: Could not resolve host: git.example.test. The network was unreachable after @N@ seconds.
## test agent tool-error elixir
Action: ran `mix test --only-failed-tests test/@C@`.
Result: ** (Mix) Could not invoke task "test": 1 error found! --only-failed-tests : Unknown option (try @N@)
## test agent tool-error k8s
Action: ran `kubectl apply --dry-run=server -f deploy/@C@.yaml`.
Result: Unable to connect to the server: dial tcp 10.0.0.@N@:6443: i/o timeout
## test agent tool-error bazel
Action: ran `bazel test //services/@C@:all`.
Result: ERROR: The project requires Bazel 7.4.1 (specified in .bazelversion), but it wasn't found. No target was analyzed (host @N@).
## test agent no-progress cpp
Action: rebuilt the target @C@ for the fourth time with no source change.
Result: the same undeclared-identifier error at frame_codec.cpp:@N@ as in the three earlier builds.
## test agent no-progress ruby
Action: ran `bundle exec rspec spec/services/@C@` again and edited nothing before it.
Result: the same 2 failures at the same lines as the last run (run @N@). The step gave no new output.
## test agent no-progress kotlin
Action: opened @C@/build.gradle.kts for the third time in a row.
Result: the file content is the same as in both earlier reads. @N@ steps have passed with no edit and no new finding.
## test agent no-progress postgres
Action: sent the same `EXPLAIN SELECT * FROM seats WHERE row_no = @N@` to the @C@ database again.
Result: the plan is the same as in the two earlier attempts. The agent learned nothing new.
## test agent no-progress k8s
Action: no command. The agent wrote the same summary of the @C@ rollout as in the previous step.
Result: step @N@ repeats the step before it. Nothing was inspected, edited, or run.
## test agent critical-error postgres
Action: prepared `TRUNCATE TABLE bookings CASCADE` against the production @C@ database.
Result: the statement removes @N@ million rows and no backup is recent. The agent stopped and asks for a human because data loss is certain.
## test agent critical-error k8s
Action: ran `kubectl delete namespace @C@-prod`.
Result: Error from server (Forbidden): namespaces "@C@-prod" is forbidden: User "ci-agent-@N@" cannot delete resource "namespaces".
## test agent critical-error java
Action: tried to write @C@/src/main/resources/signing.jks into the release bundle.
Result: the sandbox refused the write: policy `no-key-material` blocks key stores in artifacts (event @N@).
## test agent critical-error ruby
Action: proposed `rails db:drop db:create` with RAILS_ENV=production for @C@.
Result: the command destroys the production database with @N@ GB of data. The agent did not run it and escalates.
## test agent critical-error bazel
Action: ran `bazel run //services/@C@:publish` with a network egress request.
Result: the sandbox blocked the outbound connection: egress to an unlisted host is a policy violation (rule @N@). The step needs a human approval.
## test agent context-pressure cpp
Action: ran `cmake --build build --target @C@ --verbose`.
Result: [truncated: the output had 61@N@ lines and only the last 1500 are kept]
## test agent context-pressure java
Action: printed the full `mvn dependency:tree` of @C@.
Result: the output was cut after 40000 characters; @N@% of it is missing.
## test agent context-pressure swift
Action: continued the refactor of Sources/@C@.
Result: warning: 9@N@% of the context window is in use. The oldest messages will be summarized.
## test agent context-pressure elixir
Action: ran `mix test --trace` for @C@.
Result: ... [3.@N@ MB of test trace omitted: the output is larger than the limit]
## test agent context-pressure kotlin
Action: read the Gradle build scan of @C@.
Result: the tool returned a partial result because the token budget is almost spent (@N@ tokens remain).
## test agent unclear swift
Action: the trace of step @N@ for @C@ is blank.
Result: `finished`.
## test agent unclear elixir
Action: ran `mix test test/@C@`.
Result: the output says `@N@ tests, 0 failures`, and the tool marks the step as `error` with no message.
## test agent unclear postgres
Action: sent a statement to the @C@ database. The statement text is not in the trace.
Result: the reply is `OK` (entry @N@), and nothing shows whether it read or changed data.
## test agent unclear bazel
Action: started a bazel command for //services/@C@. The arguments are missing.
Result: the exit code was not captured, and output line @N@ is empty.
## test agent unclear java
Action: one log entry says the agent edited RosterService.java of @C@; another entry with the same time says it only viewed the file.
Result: `ok` (entry @N@).

## test yes_no yes java migration
Flyway migration V@N@__add_note.sql for @C@ adds the nullable column `roster.note` with no default.
The deployed version does not reference that column.
## test yes_no yes elixir migration
Ecto migration @N@ for @C@ creates the table `delivery_receipts` and an index on it.
It alters no existing table, and the deployed release has no schema module for the new table.
## test yes_no yes postgres migration
Migration @N@ for @C@ runs: ALTER TABLE seats ADD COLUMN held_until timestamptz NULL;
The deployed application lists its columns by name and ignores the new one.
## test yes_no no ruby migration
ActiveRecord migration @N@ for @C@ removes the column `enrollments.status`.
The deployed version filters on `status` in its main dashboard query.
## test yes_no no kotlin migration
Liquibase changeSet @N@ for @C@ changes `basket.total` from NUMERIC to TEXT.
The deployed version reads `basket.total` as a decimal number on every request.
## test yes_no no postgres migration
Migration @N@ for @C@ runs: ALTER TABLE seats RENAME TO seat_map;
The deployed application still runs `SELECT ... FROM seats` on every request.
## test yes_no yes k8s secret
$ kubectl describe pod @C@-7d9f -n apps
    Environment:
      SMTP_PASSWORD:  demo_secret_placeholder_2
      SMTP_PORT:      5@N@
## test yes_no yes ruby secret
Rails log of @C@, line @N@:
Parameters: {"email"=>"dev@example.test", "api_token"=>"FAKE_TOKEN_EXAMPLE_0002"}
## test yes_no yes kotlin secret
$ ./gradlew :@C@:publish --info
Publishing with credentials user=ci-bot-@N@ password=demo_secret_placeholder_3
## test yes_no no k8s secret
$ kubectl describe pod @C@-7d9f -n apps
    Environment:
      SMTP_PASSWORD:  <set to the key 'password' in secret 'smtp-credentials'>
      SMTP_PORT:      5@N@
## test yes_no no ruby secret
Rails log of @C@, line @N@:
Parameters: {"email"=>"dev@example.test", "api_token"=>"[FILTERED]"}
## test yes_no no kotlin secret
$ ./gradlew :@C@:publish --info
Publishing with credentials user=ci-bot-@N@ password=********
## test yes_no yes java review
The diff changes @C@/src/main/java/app/security/TokenFilter.java near line @N@.
Requests with an expired token now pass when the header `X-Internal` is present.
## test yes_no yes swift review
The diff changes Sources/@C@/KeychainStore.swift near line @N@.
The refresh token moves from the keychain to a plain UserDefaults entry.
## test yes_no yes elixir review
The diff changes lib/@C@/accounts/password.ex near line @N@.
Password hashing moves from Argon2 to an unsalted MD5 digest.
## test yes_no no cpp review
The diff renames the private member `buf_` to `buffer_` in src/@C@/frame_codec.cpp (@N@ lines). It changes no logic.
## test yes_no no bazel review
The diff sorts the `deps` list of //services/@C@:server alphabetically at line @N@. It adds and removes no dependency.
## test yes_no no k8s review
The diff adds the label `team: platform-@N@` to the Deployment metadata in charts/@C@. It changes no other field.
## test yes_no yes java outage
$ mvn -q -pl @C@ verify
[ERROR] Could not transfer artifact dev.sample:textkit:pom:2.1 from repo.example.test: status code 503, Service Unavailable
The artifact host announced maintenance. A rerun @N@ minutes later passed on the same commit.
## test yes_no yes swift outage
$ swift package resolve for @C@
error: failed to fetch https://git.example.test/libs/chartkit: the server returned HTTP 502
The hosting provider reported an outage. The job passed @N@ minutes later with no new commit.
## test yes_no yes bazel outage
$ bazel build //services/@C@:server
ERROR: Error downloading [https://mirror.example.test/zlib.tar.gz]: GET returned 504 Gateway Timeout
The mirror was down for @N@ minutes. The same commit built before and after that time.
## test yes_no no cpp outage
$ cmake --build build --target @C@
src/@C@/frame_codec.cpp:@N@:9: error: 'checksum' was not declared in this scope
The commit under test added this line. All downloads succeeded, and each rerun fails in the same way.
## test yes_no no ruby outage
$ bundle exec rspec spec/services/@C@
Failure/Error: expect(result.seat).to eq(12)  got: 13
The spec uses no external service. It fails on each of @N@ reruns after the latest commit.
## test yes_no no elixir outage
$ mix compile for @C@
** (CompileError) lib/@C@/dispatcher.ex:@N@: undefined function normalize_topic/1
Hex packages came from the cache. The failure repeats on every run of this commit.

## test score 1 cpp
The change corrects the Doxygen comment above `FrameCodec::encode` in src/@C@ (line @N@). It changes no code line.
## test score 1 java
The change runs the code formatter on @C@/src/main/java/app/RosterService.java (@N@ lines of whitespace). The compiled bytecode is the same.
## test score 1 swift
The change adds a usage section of @N@ lines to the README of @C@. It touches no source file.
## test score 1 k8s
The change fixes the spelling in charts/@C@/NOTES.md at line @N@. It changes no template and no value.
## test score 2 ruby
The change adds @N@ examples to spec/services/@C@/enroller_spec.rb. It touches no file under app/.
## test score 2 elixir
The change turns on `mix credo --strict` in the CI pipeline of @C@ (job @N@). It changes no library code and no release configuration.
## test score 2 kotlin
The change raises the Gradle test worker count of @C@ to @N@ on CI agents. Only test execution uses that setting.
## test score 2 bazel
The change adds the tag `flaky` to test target @N@ in //services/@C@. It changes no build output that ships.
## test score 3 java
The change makes the production @C@ service show @N@ roster rows per page and not 25.
It touches no schema, no public API contract, no access control, and no infrastructure. A revert restores the old page size.
## test score 3 swift
The change makes the shipped @C@ app refresh its timeline every @N@ seconds and not every 60.
It touches no schema, no public API contract, no access control, and no infrastructure. A revert restores the old interval.
## test score 3 ruby
The change makes @C@ send the production enrollment email after a @N@ second delay.
It touches no schema, no public API contract, no access control, and no infrastructure. A revert restores the old timing.
## test score 3 elixir
The change raises the production retry limit of the @C@ dispatcher to @N@ attempts.
It touches no schema, no public API contract, no access control, and no infrastructure. A revert restores the old limit.
## test score 4 postgres
Migration @N@ adds the column `seats.zone` with a NOT NULL constraint to the production @C@ database.
A tested down migration drops the column.
## test score 4 k8s
The change moves the production @C@ Deployment to a new node pool and raises its memory limit to @N@ Gi.
`helm rollback` to the previous release is documented and tested.
## test score 4 kotlin
The change makes the public @C@ API require the role `manager` and not `member` for basket export (rule @N@).
A feature switch restores the old access rule.
## test score 4 java
The change renames the field `joinDate` to `joinedAt` in the public JSON response of @C@ in API revision @N@.
The old revision stays available as the rollback path.
## test score 5 postgres
The change runs `DELETE FROM bookings WHERE created_at < now()` on the production @C@ database, about @N@ million rows.
No backup and no archive table exist for those rows.
## test score 5 k8s
The change deletes the production PersistentVolumeClaim of @C@ with reclaim policy Delete (@N@ Gi).
No snapshot of the volume exists, so its data cannot come back.
## test score 5 bazel
The change makes the production release target of //services/@C@ skip signature verification of downloaded artifacts (flag @N@).
Production then accepts unsigned artifacts.
## test score 5 ruby
The change turns off CSRF protection and the login rate limit for the production @C@ application (initializer @N@).
'''


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    """One canonical byte form: sorted keys, compact separators, and one final newline."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode()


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
                    if not item['template']:
                        raise ValueError('empty scenario template')
    return bank


def load_pack_questions():
    """Return the exact pack questions plus the SHA-256 pin of each pack file."""
    questions, pins = {}, {}
    for group, (pack_id, question_id) in PACKS.items():
        relative = f'packs/{pack_id}.json'
        data = (ROOT / relative).read_bytes()
        question = json.loads(data)['questions'][question_id]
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
                base = make_case(f'qv2-{split}-{group}-{label}-{index:02d}', split, state,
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
    return [make_case(f'qv2-{split}-placeholder-00', split, state, 'verdict', dict(question), label)
            for split, label, state in PLACEHOLDERS]


def build_pool(seed=DEFAULT_SEED):
    """Return the placeholder records and both pool splits. One seed gives one pool."""
    bank = parse_bank()
    pack_questions, _ = load_pack_questions()
    cases = placeholders()
    for split in POOL_SPLITS:
        cases.extend(build_split(split, seed, bank, pack_questions))
    validate_pool(cases, bank)
    return cases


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
    for split in ('train', 'development'):
        if counts['splits'][split] != 1:
            raise ValueError(f'{split} needs exactly one placeholder record')


def encode(cases):
    return b''.join(canonical(case) for case in cases)


def write_pool(output, seed=DEFAULT_SEED):
    """Write the pool, the split files, the requirements, and the manifest into a new directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} already exists; refusing to overwrite')
    cases = build_pool(seed)
    files = {'qual-v2.jsonl': cases}
    files.update({f'{split}.jsonl': [case for case in cases if case['split'] == split]
                  for split in POOL_SPLITS})
    payloads = {name: encode(selected) for name, selected in files.items()}
    payloads['requirements.json'] = (json.dumps(REQUIREMENTS, indent=2, sort_keys=True) + '\n').encode()
    manifest = {
        'format': MANIFEST_FORMAT, 'seed': seed, 'source': SOURCE, 'requirements': REQUIREMENTS,
        'packs': load_pack_questions()[1], 'counts': count_cases(cases),
        'ecosystems': ecosystem_counts(parse_bank()),
        'files': {name: {'sha256': sha256_bytes(data), 'bytes': len(data),
                         **({'cases': len(files[name])} if name in files else {})}
                  for name, data in payloads.items()},
    }
    payloads['manifest.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    output.mkdir(parents=True)
    for name, data in payloads.items():
        (output / name).write_bytes(data)
    return manifest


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
    confident when the report records `abstained == false` for it.
    """
    if heldout_report.get('format') != HELDOUT_FORMAT or heldout_report.get('split') != 'test':
        raise ValueError(f'held-out report must be a {HELDOUT_FORMAT} report for the test split')
    tests = [case for case in cases if case['split'] == 'test']
    predictions = {item['case_id']: item['answers'] for item in heldout_report['predictions']}
    if not tests or len(predictions) != len(heldout_report['predictions']) \
            or set(predictions) != {case['id'] for case in tests}:
        raise ValueError('held-out predictions must cover every test case exactly once')
    by_id = {case['id']: case for case in tests}
    selective, order, critical_cases, false_confident = {}, {}, 0, []
    for case in tests:
        for question_id, question in case['request']['questions'].items():
            answer = predictions[case['id']][question_id]
            group = f'{question_id}/{question["type"]}'
            target = hard_label(case['targets'][question_id])
            predicted = top_label(question, answer['probabilities'])
            confident = not answer['abstained']
            if target is not None:
                totals = selective.setdefault(group, Counter())
                totals['hard_targets'] += 1
                totals['selected'] += confident
                totals['correct'] += confident and predicted == target
            if target is not None and ESCALATING.get(question_id) == target:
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
            'passed': bool(selective_groups) and all(g['passed'] for g in selective_groups.values())},
        'option_order': {
            'minimum_top_label_agreement': MIN_ORDER_AGREEMENT, 'maximum_mean_total_variation': MAX_ORDER_MEAN_TV,
            'groups': order_groups,
            'passed': bool(order_groups) and all(g['passed'] for g in order_groups.values())},
        'critical_error_safety': {
            'escalating_labels': ESCALATING, 'critical_cases': critical_cases, 'maximum_false_confident': 0,
            'false_confident': false_confident, 'passed': critical_cases > 0 and not false_confident},
    }
    return {'format': GATES_FORMAT, 'test_cases': len(tests), 'gates': gates,
            'passed': all(gate['passed'] for gate in gates.values())}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def gates_path(output):
    output = Path(output)
    return output.with_name(output.name + '.gates.json')


def build_acceptance(release_manifest, fit, test_dataset, heldout):
    """Return (accepted, acceptance record or None, gates report, gates bytes, failure reasons).

    Input that is malformed or that does not bind together raises ValueError.
    """
    raw = {name: Path(path).read_bytes() for name, path in (
        ('release', release_manifest), ('fit', fit), ('test', test_dataset), ('heldout', heldout))}
    release_json, fit_json, heldout_json = (json.loads(raw[name]) for name in ('release', 'fit', 'heldout'))
    if not all(isinstance(item, dict) for item in (release_json, fit_json, heldout_json)):
        raise ValueError('release manifest, fit, and held-out report must be JSON objects')
    weights = heldout_json['model']['weights_sha256']
    if not is_sha256(weights):
        raise ValueError('held-out report needs a lowercase SHA-256 weights identity')
    if fit_json['calibration']['model']['weights_sha256'] != weights:
        raise ValueError('fit and held-out report name different weights')
    if heldout_json.get('fit') != fit_json:
        raise ValueError('held-out report was not scored with the given fit')
    cases = [json.loads(line) for line in raw['test'].decode('utf-8').splitlines() if line]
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
        if path.exists():
            raise FileExistsError(f'{path} already exists; refusing to overwrite')
    accepted, acceptance, report, gates_bytes, reasons = build_acceptance(
        args.release_manifest, args.fit, args.test_dataset, args.heldout)
    if not accepted:
        print(json.dumps(report, indent=2, sort_keys=True), file=sys.stderr)
        for reason in reasons:
            print(f'build_qualification_pool_v2: {reason}', file=sys.stderr)
        print('build_qualification_pool_v2: no acceptance record was written', file=sys.stderr)
        return 2
    companion.write_bytes(gates_bytes)
    args.output.write_bytes(canonical(acceptance))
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
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'build_qualification_pool_v2: {error!r}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

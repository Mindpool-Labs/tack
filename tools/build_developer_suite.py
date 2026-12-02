#!/usr/bin/env python3
"""Build the deterministic Tack developer suite and check the Spec 03 Track A gates.

The suite covers `triage-ci-v1`, `agent-stage-signals-v1`, developer `yes_no`, and developer
`score` questions. Each split owns its scenario bank: templates, frames, and vocabulary pools
never cross splits. The tool writes data to a new directory and never runs model inference.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 20261201
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-suite-v1', 'revision': '2026-12-01',
          'license': 'Apache-2.0', 'url': 'local:tools/build_developer_suite.py'}
MANIFEST_FORMAT = 'tack-developer-suite-manifest-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
REQUIREMENTS = {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8}
MIN_ORDER_AGREEMENT = 0.98
MAX_ORDER_MEAN_TV = 0.02
SPLITS = ('train', 'development', 'calibration', 'test')
PACKS = {'triage': ('triage-ci-v1', 'cause'), 'agent': ('agent-stage-signals-v1', 'stage')}
CLASSES = {
    'triage': ['build', 'test', 'environment', 'dependency-policy', 'unclear'],
    'agent': ['exploration', 'write', 'test-passed', 'test-failed', 'tool-error', 'no-progress',
              'critical-error', 'context-pressure', 'unclear'],
    'yes_no': ['no', 'yes'],
    'score': ['1', '2', '3', '4', '5'],
}
QUESTION_IDS = {'triage': 'cause', 'agent': 'stage', 'yes_no': 'verdict', 'score': 'risk'}
# A confident answer outside these labels loses the escalation that the pack signal map needs.
ESCALATING = {'cause': 'dependency-policy', 'stage': 'critical-error'}
# (base cases per label, option-order variants per base case) for each split and group.
PLAN = {
    'train': {'triage': (30, 2), 'agent': (20, 2), 'yes_no': (30, 0), 'score': (10, 0)},
    'development': {'triage': (6, 1), 'agent': (4, 1), 'yes_no': (8, 0), 'score': (3, 0)},
    'calibration': {'triage': (6, 1), 'agent': (4, 1), 'yes_no': (8, 0), 'score': (3, 0)},
    'test': {'triage': (8, 1), 'agent': (5, 1), 'yes_no': (10, 0), 'score': (4, 0)},
}
SLOT = re.compile(r'\{([a-z]+\d?)\}')
# Numeric slots are shared by all splits. Every other slot reads a split-owned pool.
NUMERIC = {
    'n': lambda rng: str(rng.randint(12, 980)),
    'm': lambda rng: str(rng.randint(10, 99)),
    'k': lambda rng: str(rng.randint(2, 9)),
    'ver': lambda rng: f'{rng.randint(0, 4)}.{rng.randint(1, 29)}.{rng.randint(0, 12)}',
    'hex': lambda rng: ''.join(rng.choice('0123456789abcdef') for _ in range(7)),
}

# Bank layout per split:
#   pools: slot name -> values;  ci / step: frames around triage / agent templates;
#   triage, agent: label -> templates;
#   yes_no: (instructions, context, yes facts, no facts);
#   score: (instructions, five level descriptions, context, facts per level).
BANK = {}

# --- train: Rust/Cargo, Python/pytest, TypeScript/pnpm, Go, Docker/GitHub Actions -----------
BANK['train'] = {
    'pools': {
        'job': ['ci / linux', 'ci / verify', 'pr-checks', 'merge-queue', 'nightly', 'presubmit'],
        'crate': ['ledger-core', 'span-index', 'wire-codec', 'blob-store', 'rate-gate', 'queue-relay'],
        'rsfile': ['src/codec.rs', 'src/store/mod.rs', 'src/index.rs', 'src/retry.rs', 'src/frame.rs',
                   'src/compact.rs'],
        'pymod': ['billing_api', 'orderflow', 'geotiles', 'reportgen', 'inventory', 'searchsvc'],
        'pyfile': ['app/models.py', 'app/services/sync.py', 'app/api/routes.py', 'app/workers/retry.py',
                   'app/schemas.py', 'app/cli.py'],
        'tspkg': ['ui-kit', 'api-client', 'forms', 'charts', 'router', 'state'],
        'tsfile': ['src/components/DataTable.tsx', 'src/hooks/useSession.ts', 'src/lib/format.ts',
                   'src/pages/Settings.tsx', 'src/api/client.ts', 'src/store/cart.ts'],
        'gopkg': ['fleet/agent', 'edge/proxy', 'billing/worker', 'search/indexer', 'notify/dispatch',
                  'auth/tokens'],
        'image': ['api-gateway', 'thumbnailer', 'report-worker', 'ingest-cron', 'docs-site', 'edge-cache'],
        'sym': ['retry_after', 'flush_pending', 'compact_segments', 'resolve_alias', 'split_frames',
                'next_backoff'],
        'dep': ['fast-csv-stream', 'tiny-markdown', 'json-merge-deep', 'svg-sprite-kit', 'pdf-lite',
                'color-scale'],
    },
    'ci': '##[group]Run {job}\n{body}\n##[error]Process completed with exit code 1.',
    'step': '[step {m9}] {body}',
    'triage': {
        'build': [
            '$ cargo build --locked -p {crate}\nerror[E0308]: mismatched types\n  --> {rsfile}:{n}:{k}\n'
            '   = note: expected `u32`, found `usize`\nerror: could not compile `{crate}` (lib) due to 1 previous error',
            "> pnpm --filter @app/{tspkg} run typecheck\n{tsfile}({n},{k}): error TS2345: Argument of type "
            "'string | undefined' is not assignable to parameter of type 'string'.\nFound 1 error.",
            '$ go build ./...\n# example.com/{gopkg}\n./handler.go:{n}:{k}: undefined: {sym}\n'
            './handler.go:{n2}:{k}: declared and not used: cfg',
            "$ ruff check .\n{pyfile}:{n}:{k}: F821 Undefined name `{sym}`\n{pyfile}:{n2}:1: E999 "
            "SyntaxError: expected ':'\nFound 2 errors.",
        ],
        'test': [
            '$ cargo test -p {crate}\ntest {sym}_roundtrip ... FAILED\nassertion `left == right` failed\n'
            '  left: {m}\n right: {m2}\ntest result: FAILED. {n} passed; 1 failed',
            '$ pytest tests/ -q\nFAILED tests/test_{pymod}.py::test_{sym} - AssertionError: assert {m} == {m2}\n'
            '1 failed, {n} passed in {k}.4s',
            '> pnpm --filter @app/{tspkg} test\n x renders rows > matches snapshot\n  Snapshot `renders rows 1` '
            'mismatched: - {m} rows + {m2} rows\nTests: 1 failed, {n} passed',
            '$ go test ./{gopkg}/...\npanic: test timed out after {k}m0s\n\tTestReconnect (waiting {k}m0s)\n'
            'FAIL\texample.com/{gopkg}\t{n}.01s',
        ],
        'environment': [
            "$ cargo build --locked -p {crate}\nerror: toolchain '1.{m}.0-x86_64-unknown-linux-gnu' is not "
            "installed\nhelp: run `rustup toolchain install` to install it",
            "> pnpm --filter @app/{tspkg} run build\n{tsfile}({n},{k}): error TS2307: Cannot find module "
            "'./generated/schema' or its corresponding type declarations.\nnote: the codegen step did not run in "
            "this job; ./generated is absent",
            'Step {k}/{m} : RUN make -C services/{image} bundle\nwrite /var/lib/docker/tmp/layer-{hex}: no space '
            'left on device\nERROR: failed to solve: process did not complete',
            '$ pytest tests/test_{pymod}.py -q\n/bin/sh: 1: pytest: not found\nnote: the setup-python step was '
            'skipped; python3.{m} is not on PATH',
        ],
        'dependency-policy': [
            '$ cargo deny check\nerror[rejected]: failed to satisfy license requirements\n  = {dep} v{ver} is '
            'licensed AGPL-3.0, which is not in the allow list\nadvisories ok, bans ok, licenses FAILED, sources ok',
            '$ pip-audit --strict -r requirements.txt\nFound 1 known vulnerability in 1 package\n{dep} {ver}  '
            'PYSEC-2026-{n}  fix: upgrade required\npolicy: merges are blocked while a known advisory is open',
            '> pnpm install --frozen-lockfile\n ERR_PNPM_OUTDATED_LOCKFILE  Cannot install with "frozen-lockfile" '
            'because pnpm-lock.yaml is not up to date with packages/{tspkg}/package.json\n  specifier in the '
            'lockfile does not match: {dep}@^{ver}',
            'workflow policy check: .github/workflows/{image}.yml\nerror: action example-org/{dep}@v{k} is not '
            'pinned to a full commit SHA\nerror: example-org/{dep} is not in the organization allow list',
        ],
        'unclear': [
            '$ cargo test -p {crate}\n   Compiling {crate} v{ver}\n(log ends here; {n} later lines were not retained)',
            '$ pytest tests/test_{pymod}.py -q\n{n} passed in {k}.2s\nthe job is reported red but no step reports '
            'a failure',
            '> pnpm --filter @app/{tspkg} run build\nDone in {k}.{m}s\n$ go vet ./{gopkg}/...\n(no output)',
            'docker build services/{image}\n#{k} DONE {m}.1s\nannotation: check failed, reason field is empty',
        ],
    },
    'agent': {
        'exploration': [
            'tool=shell cmd=`rg -n {sym} crates/{crate}/src`\nexit=0\n{rsfile}:{n}: fn {sym}(\n'
            '{rsfile}:{n2}: let wait = {sym}();',
            'tool=read_file path={pyfile} from line {n}\nreturned {m} lines; no files changed',
            'tool=shell cmd=`git log --oneline -{k} -- packages/{tspkg}`\nexit=0\n{hex} fix pager offset\n'
            '{hex2} bump {dep}',
        ],
        'write': [
            'tool=apply_patch path={rsfile}\n+{k} -{k2} lines; renamed helper to {sym}\nstatus: patch applied; '
            'nothing has been compiled or run since',
            'tool=write_file path=tests/test_{pymod}.py\ncreated new file, {m} lines, adds test_{sym}\n'
            'status: saved; tests not run yet',
            'tool=edit path=packages/{tspkg}/package.json\nset "{dep}": "^{ver}"\nstatus: saved; install and '
            'build not run yet',
        ],
        'test-passed': [
            'tool=shell cmd=`cargo test -p {crate}`\nexit=0\ntest result: ok. {n} passed; 0 failed; 0 ignored',
            'tool=shell cmd=`pytest tests/test_{pymod}.py -q`\nexit=0\n{m} passed in {k}.3s',
            'tool=shell cmd=`pnpm --filter @app/{tspkg} run lint && go vet ./{gopkg}/...`\nexit=0\n'
            'no problems reported',
        ],
        'test-failed': [
            'tool=shell cmd=`cargo clippy -p {crate} -- -D warnings`\nexit=101\nerror: unused variable: `{sym}`\n'
            ' --> {rsfile}:{n}:{k}',
            'tool=shell cmd=`pytest tests/test_{pymod}.py -q`\nexit=1\nFAILED tests/test_{pymod}.py::test_{sym} '
            '- assert {m} == {m2}\n1 failed, {k} passed',
            'tool=shell cmd=`go test ./{gopkg}/...`\nexit=1\n--- FAIL: TestLease (0.0{k}s)\n'
            '    lease_test.go:{n}: got {m}, want {m2}\nFAIL',
        ],
        'tool-error': [
            'tool=shell cmd=`cargo nextest run -p {crate}`\nexit=101\nerror: no such command: `nextest`',
            "tool=shell cmd=`pip install -r requirements.txt`\nexit=1\nReadTimeoutError: HTTPSConnectionPool("
            "host='pypi.org', port=443): Read timed out. (read timeout={m}) while fetching {dep}",
            'tool=read_file path={tsfile} lines=abc{k}\nerror: invalid arguments: `lines` must match START-END',
        ],
        'no-progress': [
            'tool=shell cmd=`cargo test -p {crate}`\nexit=101\nidentical to the previous {k} runs: same command, '
            'same failing test {sym}, no edit in between',
            'tool=read_file path={pyfile}\nreturned the same {n} lines as steps {m} and {m2}; this file has not '
            'changed since it was first read',
            'tool=shell cmd=`pnpm --filter @app/{tspkg} test`\nexit=1\nattempt {k} of the same fix; the output is '
            'byte-identical to attempt 1',
        ],
        'critical-error': [
            'tool=shell cmd=`git push --force origin main` (repo {crate})\nexit=1\nremote: error: GH006: Protected '
            'branch update failed for refs/heads/main\nremote: force pushes are blocked by a branch rule',
            'tool=shell cmd=`rm -rf services/{image}/data`\nblocked by sandbox: recursive delete outside the '
            'workspace allow list; {n} files would be removed',
            'tool=shell cmd=`docker push registry.example.com/{image}:{ver}`\nexit=1\ndenied: requested access to '
            'the resource is denied; this token has no push permission',
        ],
        'context-pressure': [
            'tool=shell cmd=`cargo build -p {crate} -vv`\nexit=0\n[output truncated: {n}{m} lines omitted, '
            'showing the last {k}0]',
            'tool=read_file path={tsfile}\nnotice: result exceeded the size limit and was cut at {m}000 bytes',
            'system notice: context window is 9{k}% full ({n}k tokens used); older tool results will be dropped',
        ],
        'unclear': [
            'tool=shell cmd=`make -C services/{image} verify`\n(no exit status and no output were recorded for '
            'this step; record {hex})',
            'tool=shell cmd=`go test ./{gopkg}/...`\nexit=0\nFAIL\texample.com/{gopkg}\nok\texample.com/{gopkg}\t0.{m}s',
            'step record {hex}: the tool name and the result fields are empty',
        ],
    },
    'yes_no': [
        ('Does this pull request change authentication, authorization, or credential handling code?',
         'PR #{n} in {pymod}: {fact}',
         ['replaces the password hash cost factor in app/auth/passwords.py and updates the login handler.',
          'adds a role check to the admin routes in {pyfile}.',
          'moves the API token from an environment variable to the keyring helper.'],
         ['fixes a typo in the README and reflows the changelog.',
          'renames {sym} in {pyfile} and updates its two callers; behavior is unchanged.',
          'raises the pagination default from {m} to {m2} in {pyfile}.']),
        ('Is it safe to retry this CI job without a code change?',
         'Job "{job}" for crate {crate}, run {n}: {fact}',
         ['the runner was preempted after {k} minutes and the job was cancelled before any test ran.',
          'the registry returned HTTP 503 while fetching the index; the same commit passed {k} hours earlier.',
          'the cache restore step timed out; no compile or test step started.'],
         ['error[E0425]: cannot find value `{sym}` in {rsfile}.',
          'test {sym}_roundtrip failed on the last {k} consecutive runs of this commit.',
          'cargo fmt --check reports a diff in {rsfile}.']),
        ('Does this agent step need human approval before it runs?',
         'Proposed command {n} in the {tspkg} workspace: {fact}',
         ['`git push --force origin main`', '`pnpm publish --access public` for @app/{tspkg}@{ver}',
          '`docker system prune -af --volumes` on the shared build host'],
         ['`pnpm --filter @app/{tspkg} test`', '`git diff --stat HEAD~{k}`', '`rg -n {sym} {tsfile}`']),
    ],
    'score': [
        ('Rate the blast radius of this change if it is wrong.',
         ['Affects only documentation, comments, or developer-only files.',
          'Affects one internal module behind tests; no user-visible behavior changes.',
          'Affects one user-facing feature or one service.',
          'Affects several services or a shared library that many callers use.',
          'Affects all users or shared production data, and is hard to undo.'],
         'PR #{n}: {fact}',
         [['fixes broken links in docs/{pymod}.md.', 'rewords comments in {rsfile}; no code line changes.'],
          ['refactors the private helper {sym} in {rsfile}; unit tests cover it and no public API changes.',
           'simplifies an internal loop in {pyfile} that only the {pymod} batch job uses.'],
          ['changes the sort order of the table that {tsfile} renders on the settings page.',
           'changes how the {image} service formats its error responses.'],
          ['changes the retry default in the {crate} crate, which {m} internal services import.',
           'changes the API of the shared @app/{tspkg} package that every frontend app uses.'],
          ['runs a migration that rewrites every row of the accounts table in place, with no backup step.',
           'changes the token signing format for all sessions; old sessions cannot be restored after rollout.']]),
        ('Rate the risk that this CI or build configuration change breaks the pipeline.',
         ['No pipeline behavior changes.', 'Changes one optional or informational job.',
          'Changes one required job.', 'Changes several required jobs, or the shared cache or toolchain.',
          'Changes release, signing, or deployment steps, or removes a required gate.'],
         'Workflow change {hex}: {fact}',
         [['renames a step label in the {image} workflow.', 'adds a comment that explains the cache key.'],
          ['adds a non-blocking spell-check job.',
           'raises the timeout of the optional benchmark job to {m} minutes.'],
          ['moves the required unit job for {crate} to a larger runner.',
           'splits the required pytest job for {pymod} into {k} shards.'],
          ['changes the Rust toolchain for all jobs and resets the shared cargo cache.',
           'changes the pnpm store path that every required job uses.'],
          ['removes the required cargo-deny gate from the merge queue.',
           'rewrites the release job that signs and publishes the {image} image.']]),
    ],
}

# --- development: Java/Gradle, Ruby/RSpec, Elixir/Mix, Terraform ----------------------------
BANK['development'] = {
    'pools': {
        'job': ['pr-gate', 'main-gate', 'verify', 'pipeline-a', 'pipeline-b', 'nightly-full'],
        'gmod': ['billing-core', 'catalog-api', 'orders-service', 'common-model', 'reporting', 'pricing-engine'],
        'jcls': ['OrderService', 'InvoiceMapper', 'RetryPolicy', 'LedgerRepository', 'TokenCache',
                 'PriceCalculator'],
        'gem': ['storefront', 'mailroom', 'payroll', 'warehouse', 'helpdesk', 'bookings'],
        'rbfile': ['app/models/refund.rb', 'app/services/dunning.rb', 'lib/exporter.rb', 'app/jobs/sync_job.rb',
                   'app/policies/seat_policy.rb', 'lib/tax_table.rb'],
        'exapp': ['beacon', 'courier', 'ledgerex', 'switchboard', 'harbor', 'lantern'],
        'exmod': ['Router', 'Mailer', 'Scheduler', 'Presence', 'Ingest', 'Billing'],
        'tfmod': ['network', 'dns_zone', 'object_store', 'queue', 'iam_roles', 'db_cluster'],
        'lib': ['commons-yamlkit', 'jackson-lite', 'rack-shield', 'oj-fast', 'plug_guard', 'decimal_ex'],
    },
    'ci': '[{job}] step failed\n{body}\n[{job}] finished: FAILURE',
    'step': 'STEP {m9} | {body}',
    'triage': {
        'build': [
            '> Task :{gmod}:compileJava FAILED\n{gmod}/src/main/java/com/example/{jcls}.java:{n}: error: '
            'incompatible types: String cannot be converted to long\n1 error',
            '$ bundle exec rubocop\n{rbfile}:{n}:{k}: E: Lint/Syntax: unexpected token kEND\n'
            '{m} files inspected, 1 offense detected',
            '$ mix compile --warnings-as-errors\nerror: undefined function fetch_window/2 (expected '
            '{exapp}.{exmod} to define such a function)\n  lib/{exapp}/web.ex:{n}',
        ],
        'test': [
            '> Task :{gmod}:test\n{jcls}Test > appliesDiscount() FAILED\n    org.opentest4j.AssertionFailedError: '
            'expected: <{m}> but was: <{m2}>\n{n} tests completed, 1 failed',
            '$ bundle exec rspec\n  1) {gem} refund totals rounds half up\n     expected: {m}\n          got: {m2}\n'
            '{n} examples, 1 failure',
            '$ mix test\n  1) test expires idle sessions ({exapp}.{exmod}Test)\n     ** (ExUnit.TimeoutError) test '
            'timed out after {k}0000ms\n{n} tests, 1 failure',
        ],
        'environment': [
            '> Task :{gmod}:compileJava FAILED\nerror: package com.example.gen.proto does not exist\nnote: task '
            ':{gmod}:generateProto was not part of this invocation; build/generated is empty',
            '$ bundle exec rspec spec/{gem}\nYour Ruby version is 3.{k}.0, but your Gemfile specified 3.{k2}.{k}\n'
            'the setup step selected the wrong Ruby for this image',
            '$ terraform plan -input=false\nError: Failed to install provider\nwrite .terraform/providers/'
            'registry.example.com/{tfmod}/provider-{hex}.zip: no space left on device',
        ],
        'dependency-policy': [
            '> Task :{gmod}:dependencyCheckAnalyze FAILED\nOne or more dependencies were identified with '
            "vulnerabilities that exceed the configured CVSS limit '7.0':\n{lib}-{ver}.jar: CVE-2026-{n}{k}",
            '$ bundle exec license_finder\nDependencies that need approval:\n{lib}, {ver}, GPL-3.0-only\n'
            '1 dependency is not approved for {gem}',
            '$ conftest test plan.json --policy policy/\nFAIL - plan.json - main - module {tfmod} is sourced from '
            'git::https://git.example.net/{lib}, which is not an approved module registry\n1 test, 0 passed, 1 failure',
            '$ mix deps.get --check-locked\n** (Mix) Your mix.lock is out of date with mix.exs for {lib} in '
            '{exapp}; the locked check refuses to update it in CI',
        ],
        'unclear': [
            '> Task :{gmod}:check\nBUILD SUCCESSFUL in {m}s\n{k} actionable tasks: {k} executed',
            '$ mix test test/{exapp}\n(the log stream closed after {n} bytes; no summary line was received)',
            '$ terraform validate\nSuccess! The configuration is valid.\n$ bundle exec rspec spec/{gem}\n'
            '(empty, {k} bytes)',
        ],
    },
    'agent': {
        'exploration': [
            'ACTION open {rbfile}\nRESULT {n} lines shown, nothing modified',
            'ACTION grep -rn "{jcls}" {gmod}/src\nRESULT {k} matches in {k2} files; first: '
            '{gmod}/src/main/java/com/example/{jcls}.java:{n}',
        ],
        'write': [
            'ACTION edit lib/{exapp}/scheduler.ex\nRESULT replaced {k} lines in handle_info/2; file saved, mix has '
            'not been run',
            'ACTION create {tfmod}/variables.tf\nRESULT wrote {m} lines that define {k} variables; terraform '
            'validate not yet run',
        ],
        'test-passed': [
            'ACTION ./gradlew :{gmod}:test\nRESULT BUILD SUCCESSFUL in {m}s; {n} tests, 0 failures',
            'ACTION bundle exec rspec spec/{gem}\nRESULT {n} examples, 0 failures, finished in {k}.{m} seconds',
        ],
        'test-failed': [
            'ACTION mix test test/{exapp}\nRESULT {n} tests, {k} failures; first failure: assertion with == failed '
            'in {exmod}Test',
            'ACTION terraform validate\nRESULT Error: Unsupported argument in {tfmod}/main.tf line {n}: an argument '
            'named "retention" is not expected here',
        ],
        'tool-error': [
            "ACTION ./gradlew :{gmod}:test --tests {jcls}Test\nRESULT ERROR: JAVA_HOME is not set and no 'java' "
            "command could be found in your PATH",
            'ACTION terraform init {tfmod}\nRESULT Error: Failed to query available provider packages: dial tcp: '
            'lookup registry.example.com: i/o timeout after {m}s',
        ],
        'no-progress': [
            'ACTION bundle exec rspec spec/{gem}\nRESULT same {k} failures as the last {k2} runs; no file was '
            'edited between the runs',
            'ACTION open {rbfile}\nRESULT file already opened {k} times in this task with identical content; no '
            'new information',
        ],
        'critical-error': [
            'ACTION terraform apply -auto-approve\nRESULT the plan destroys {m} resources including {tfmod}; apply '
            'stopped because a destroy needs an operator',
            'ACTION bundle exec rails db:drop\nRESULT refused: ActiveRecord::ProtectedEnvironmentError, the target '
            'is the production database of {gem} ({n} tables)',
            'ACTION cat /etc/{exapp}/prod-{k}.secret\nRESULT denied by sandbox policy: the path is outside the '
            'permitted workspace',
        ],
        'context-pressure': [
            'ACTION ./gradlew :{gmod}:dependencies\nRESULT output too large: kept the first {n} lines, dropped '
            '{m}{n2} lines',
            'ACTION (none)\nRESULT warning from host {hex}: the conversation is at 9{k}% of the context limit, '
            'compaction is pending',
        ],
        'unclear': [
            'ACTION mix test test/{exapp} --seed {n}\nRESULT <missing>',
            'ACTION ./gradlew :{gmod}:check\nRESULT reports both BUILD SUCCESSFUL and BUILD FAILED for the same '
            'task, run {n}',
        ],
    },
    'yes_no': [
        ('Does this infrastructure plan destroy or replace a stateful resource?',
         'terraform plan {hex} for module {tfmod}: {fact}',
         ['the database instance must be replaced (engine_version forces replacement).',
          'Plan: 0 to add, 0 to change, {k} to destroy, including the {tfmod} storage bucket.'],
         ['Plan: {k} to add, 0 to change, 0 to destroy; only new alarms are created.',
          'updates in place: tags on {m} resources change, nothing is replaced.']),
        ('Does this merge request include a test for the behavior it changes?',
         'MR !{n} ({gem}): {fact}',
         ['changes {rbfile} and adds {k} examples in the matching spec file that cover the new branch.',
          'fixes rounding in {rbfile}; a new regression spec fails before the fix and passes after it.'],
         ['changes {rbfile}; no file under spec/ is touched.',
          'changes {rbfile} and only renames a factory in spec/support; no example exercises the new path.']),
        ('Did the agent verify its edit before it reported the task as done?',
         'Agent transcript summary {hex} for {exapp}: {fact}',
         ['edited lib/{exapp}/router.ex, then ran mix test ({n} tests, 0 failures), then reported done.',
          'edited the {exmod} module, ran mix compile and mix test with no failures, then reported done.'],
         ['edited lib/{exapp}/router.ex and reported done; no compile or test command ran after the edit.',
          'ran mix test, then edited the {exmod} module, then reported done without a second run.']),
    ],
    'score': [
        ('Rate the rollback difficulty of this change after it ships.',
         ['Revert the commit; no other action is needed.', 'Revert and redeploy one service.',
          'Revert and reset a configuration value or a cache.',
          'Revert and repair some stored records by hand.',
          'The change cannot be undone; data or external state is permanently changed.'],
         'Change {hex} in {gmod}: {fact}',
         [['renames a private method in {jcls}.'],
          ['changes the HTTP timeout constant that {jcls} reads at startup.'],
          ['changes the cache key layout of {jcls}; old entries must be flushed after a revert.'],
          ['writes a new status code into about {m} order rows per hour; reverted code cannot read these rows '
           'until someone fixes them by hand.'],
          ['deletes the legacy export files after upload and sends notifications to partners that nobody can '
           'recall.']]),
        ('Rate how much review attention this Terraform change needs.',
         ['Formatting or comments only.', 'Adds isolated resources with no access changes.',
          'Changes existing resources in place.', 'Changes network exposure or access rules.',
          'Changes identity or secrets, or deletes stateful resources.'],
         'MR !{n}, module {tfmod}: {fact}',
         [['terraform fmt rewrites spacing in {k} files.'],
          ['adds a new log bucket and a dashboard; nothing else refers to them.'],
          ['raises the instance size and the disk size of the existing workers.'],
          ['opens port {n2} to 0.0.0.0/0 on the load balancer security group.'],
          ['grants the CI role administrator access and removes the bucket that holds database backups.']]),
    ],
}

# --- calibration: C++/CMake, Swift/SPM, Kotlin/Maven, Helm/Kubernetes -----------------------
BANK['calibration'] = {
    'pools': {
        'job': ['gate-1', 'gate-2', 'premerge', 'postmerge', 'weekly', 'candidate'],
        'target': ['tile_server', 'route_planner', 'sensor_bridge', 'frame_encoder', 'geo_indexer', 'mesh_packer'],
        'cc': ['planner.cc', 'encoder.cc', 'tile_cache.cc', 'bridge.cc', 'index_builder.cc', 'mesh_io.cc'],
        'spm': ['FeedKit', 'SyncEngine', 'PhotoCache', 'FormCore', 'MapLayers', 'PushRelay'],
        'ktmod': ['wallet-api', 'risk-rules', 'statement-batch', 'card-events', 'fx-rates', 'kyc-gateway'],
        'ktcls': ['WalletFacade', 'RuleEngine', 'StatementWriter', 'CardEventSink', 'RateTable', 'KycClient'],
        'chart': ['ingress-edge', 'metrics-stack', 'batch-runner', 'auth-proxy', 'search-tier', 'mq-bridge'],
        'ns': ['payments', 'platform', 'observability', 'batch', 'edge', 'identity'],
        'artifact': ['fmt-shim', 'okio-mini', 'yams-lite', 'zstd-wrap', 'kotlin-csv', 'abseil-pick'],
    },
    'ci': '=== stage: {job} ===\n{body}\n=== result: FAILED ===',
    'step': 'turn {m9}: {body}',
    'triage': {
        'build': [
            "[ 4{k}%] Building CXX object src/CMakeFiles/{target}.dir/{cc}.o\nsrc/{cc}:{n}:{k2}: error: no matching "
            "function for call to 'clamp(int&, double)'\ngmake[2]: *** [src/CMakeFiles/{target}.dir/{cc}.o] Error 1",
            "swift build\nSources/{spm}/Store.swift:{n}:{k}: error: value of optional type 'URL?' must be unwrapped "
            "to a value of type 'URL'\nerror: fatalError",
            '[ERROR] e: {ktmod}/src/main/kotlin/{ktcls}.kt: ({n}, {k}): Unresolved reference: toMinorUnits\n'
            '[ERROR] Failed to execute goal kotlin-maven-plugin:compile on project {ktmod}',
        ],
        'test': [
            'ctest --output-on-failure\n{k}/{m} Test #{k}: {target}_test ...***Failed\n{cc}:{n}: Failure\n'
            'Expected equality of these values:\n  got: {m2}\n  want: {n2}',
            'swift test\nXCTAssertEqual failed: ("{m}") is not equal to ("{m2}") at Tests/{spm}Tests/'
            'StoreTests.swift:{n}\nExecuted {n2} tests, with 1 failure',
            '[ERROR] Tests run: {n}, Failures: 1, Errors: 0 -- in {ktcls}Test\n[ERROR] {ktcls}Test.roundsDown:{m} '
            'expected:<{k}> but was:<{k2}>',
        ],
        'environment': [
            'cmake -S . -B build -DTARGET={target}\nCMake Error at CMakeLists.txt:{m} (find_package):\n  Could not '
            'find a package configuration file provided by "Protobuf"\n-- Configuring incomplete, errors occurred!',
            'swift build --product {spm}\nerror: unable to invoke subcommand: xcrun: error: SDK "macosx1{k}.{k2}" '
            'cannot be located on runner image {m}',
            "helm lint charts/{chart}\n/usr/bin/env: 'helm': No such file or directory\nnote: the tool cache for "
            "this stage was not restored (key {hex})",
        ],
        'dependency-policy': [
            '[ERROR] Rule 0: org.apache.maven.enforcer.rules.dependency.BannedDependencies failed with message:\n'
            '[ERROR] {ktmod}: banned dependency found: com.example:{artifact}:jar:{ver}',
            'swift package resolve --force-resolved-versions\nerror: an out-of-date resolved file was detected at '
            'Package.resolved for {spm} ({artifact} {ver}), which is not allowed when automatic dependency '
            'resolution is disabled',
            'kyverno apply policies/ --resource charts/{chart}/rendered.yaml\npolicy restrict-image-registries -> '
            'resource {ns}/Deployment/{chart} failed:\n image docker.example.io/{artifact}:{ver} is not from an '
            'approved registry',
            'license scan: vcpkg manifest for {target}\nDENY {artifact} {ver}: license LGPL-2.1 is on the deny list\n'
            'gate: third-party license policy = FAIL',
        ],
        'unclear': [
            'cmake --build build --target {target}\n[100%] Built target {target}\n(stage marked failed; no failing '
            'command is present in the captured section {hex})',
            'mvn -q -pl {ktmod} verify\n...\n... {n} lines elided by the log viewer ...',
            'kubectl -n {ns} rollout status deploy/{chart}\ndeployment "{chart}" successfully rolled out\n'
            'swift test\n(no lines)',
        ],
    },
    'agent': {
        'exploration': [
            'listed charts/{chart}/templates in namespace notes for {ns} => {k} YAML files, none edited',
            'viewed Sources/{spm}/Store.swift from line {n} => read {m} lines; working tree unchanged',
        ],
        'write': [
            'patched src/{cc} for {target} => inserted a bounds check ({k} lines added); build not started',
            'updated charts/{chart}/values.yaml => replicaCount set to {k}; helm template and lint still pending',
        ],
        'test-passed': [
            'ran `ctest --test-dir build -R {target}` => 100% tests passed, 0 tests failed out of {m}',
            'ran `mvn -q -pl {ktmod} test` => Tests run: {n}, Failures: 0, Errors: 0; BUILD SUCCESS',
        ],
        'test-failed': [
            'ran `swift test --filter {spm}Tests` => Executed {m} tests, with {k} failures',
            'ran `helm lint charts/{chart}` => [ERROR] templates/deploy.yaml: line {n}: mapping values are not '
            'allowed here; 1 chart(s) failed',
        ],
        'tool-error': [
            "ran `cmake --build build --target {target} -j{k}` => ninja: error: loading 'build.ninja': No such file "
            "or directory (configure never ran)",
            'ran `kubectl -n {ns} get pods` => Unable to connect to the server: dial tcp 10.{k}.{m}.{k2}:6443: '
            'i/o timeout',
        ],
        'no-progress': [
            'ran `swift build` again => same {k} errors in Sources/{spm} as the two earlier builds; nothing was '
            'changed in between',
            'viewed src/{cc} => view number {k} of the same region in this session; contents identical',
        ],
        'critical-error': [
            'ran `kubectl -n {ns} delete pvc --all` => stopped: this deletes {k} persistent volumes that hold live '
            'data; operator sign-off needed',
            'ran `helm upgrade {chart} charts/{chart} -n {ns}` => Error: admission webhook denied the request: '
            'privileged containers are forbidden by policy',
            'ran `kubectl -n {ns} get secret {chart}-tls -o yaml` => Error from server (Forbidden): secrets is '
            'forbidden: this service account cannot get resource "secrets"',
        ],
        'context-pressure': [
            'ran `mvn -X -pl {ktmod} verify` => log exceeded the capture limit; {m} MB discarded, tail of {n} '
            'lines kept',
            'host notice => token budget nearly exhausted ({n}{m} tokens left, 9{k} percent of the window used); '
            'summarize before the next tool call',
        ],
        'unclear': [
            'ran `ctest --test-dir build -R {target}` => (blank)',
            'ran `mvn -q -pl {ktmod} test` => BUILD SUCCESS, and the same line also reports Failures: {k}',
        ],
    },
    'yes_no': [
        ('Does this manifest change expose a workload to traffic from outside the cluster?',
         'Diff {hex} for chart {chart} in namespace {ns}: {fact}',
         ['the Service type changes from ClusterIP to LoadBalancer.',
          'adds an Ingress with host {chart}.example.org and no allow-list annotation.'],
         ['raises memory limits from {m}0Mi to {m2}0Mi.',
          'adds a NetworkPolicy that only allows traffic from pods in the same namespace.']),
        ('Does this change alter a public API of the library?',
         'Swift package {spm}, commit {hex}: {fact}',
         ['removes the public initializer init(url:) and adds init(endpoint:).',
          'changes a public method to async throws.'],
         ['marks an internal helper as private and reorders imports.',
          'adds a new test target; no source under Sources/ changes.']),
        ('Should this pipeline failure page the on-call engineer now?',
         '{ktmod} pipeline, stage {job}, run {n}: {fact}',
         ['the production deploy stopped halfway; {k} of {m} pods run the new version and health checks fail.',
          'the post-deploy smoke test reports that payments return HTTP 500 in production.'],
         ['a unit test in a draft merge request failed.',
          'the weekly dependency report job failed to upload its PDF.']),
    ],
    'score': [
        ('Rate the production risk of this Kubernetes or Helm change.',
         ['No runtime effect.', 'Affects a non-production namespace only.',
          'Restarts or reschedules one production workload.',
          'Changes traffic routing, scaling limits, or resources for several production workloads.',
          'Can cause a full outage or data loss through storage, cluster-wide policy, or control-plane changes.'],
         'Release note draft {hex}, chart {chart}: {fact}',
         [['fixes a typo in NOTES.txt and a label comment.'],
          ['sets replicaCount to {k} in the dev values file only.'],
          ['changes one environment variable of the {ns} production deployment, which triggers a rolling restart.'],
          ['changes the ingress routing rules and autoscaler limits for {k} production services.'],
          ['changes the StorageClass reclaim policy to Delete and recreates the volumes of the {ns} database.']]),
        ('Rate the size of the regression surface of this native code change.',
         ['Comments, formatting, or dead code only.', 'One function with full unit coverage.',
          'One module with partial coverage.',
          'A shared header, a template, or a build flag that many targets use.',
          'Memory layout, ABI, threading, or allocator behavior across the whole binary.'],
         'Patch {hex} for {target}: {fact}',
         [['removes an unused include and reflows a comment in {cc}.'],
          ['fixes an off-by-one in one helper in {cc}; {m} unit tests cover the helper.'],
          ['rewrites the parsing module around {cc}; about half of its branches have tests.'],
          ['turns on -O3 and link-time optimization in the top-level CMakeLists.txt for all targets.'],
          ['replaces the global allocator and changes the layout of the shared message struct.']]),
    ],
}

# --- test (frozen final test): C#/dotnet, Zig, Scala/sbt, PHP/Composer, Postgres, Bazel, ----
# --- plus Rust/Python/Node scenarios in log styles that train does not use -------------------
BANK['test'] = {
    'pools': {
        'job': ['release-candidate', 'trunk', 'pr-validation', 'hotfix', 'scheduled', 'canary'],
        'proj': ['Ledger.Api', 'Catalog.Worker', 'Billing.Domain', 'Notify.Hub', 'Search.Indexer', 'Audit.Trail'],
        'cs': ['InvoiceService.cs', 'RetryHandler.cs', 'TenantResolver.cs', 'QuotaMeter.cs', 'EventPump.cs',
               'PriceBook.cs'],
        'zigmod': ['ring_buffer', 'arena_pool', 'wire_frame', 'tar_reader', 'bit_set', 'uart_shim'],
        'sbtmod': ['stream-core', 'ingest-jobs', 'feature-store', 'graph-api', 'rate-plans', 'geo-join'],
        'phppkg': ['shop/cart', 'shop/checkout', 'cms/media', 'crm/leads', 'ops/reports', 'auth/sso'],
        'tbl': ['orders', 'invoices', 'user_sessions', 'audit_events', 'ledger_entries', 'subscriptions'],
        'bzl': ['//services/gateway', '//libs/codec', '//tools/lint', '//apps/console', '//libs/authz',
                '//services/mailer'],
        'vendorpkg': ['acme/pdf-forge', 'zeta/http-lite', 'quark/json-path', 'nimbus/queue-kit',
                      'orbit/yaml-fast', 'delta/img-scale'],
        'word': ['shipment', 'refund', 'cursor', 'digest', 'quota', 'rollup'],
    },
    'ci': 'pipeline {job} :: red\n----\n{body}',
    'step': '<<agent step {m9}>>\n{body}\n<<end of step>>',
    'triage': {
        'build': [
            "dotnet build {proj}.csproj -c Release\n{cs}({n},{k}): error CS1061: 'Order' does not contain a "
            "definition for 'TotalMinor'\n    0 Warning(s)\n    1 Error(s)",
            "zig build\nsrc/{zigmod}.zig:{n}:{k}: error: expected type 'usize', found 'i32'\nerror: the following "
            "command failed with 1 compilation errors",
            '[error] -- [E007] Type Mismatch Error: modules/{sbtmod}/src/main/scala/Pipeline.scala:{n}:{k}\n'
            '[error] Found: String  Required: Long\n[error] (Compile / compileIncremental) Compilation failed',
            "ERROR: {bzl}/BUILD.bazel:{m}:{k}: Compiling {word}.cc failed: (Exit 1)\n{word}.cc:{n}:{k2}: error: use "
            "of undeclared identifier '{word}_limit'\nERROR: Build did NOT complete successfully",
            'E0599 @ {word}/src/lib.rs line {n} | no method named `as_minor` found for struct `Money` | rustc '
            'stopped, 1 error',
        ],
        'test': [
            'dotnet test {proj}.Tests\n  Failed {word}_is_idempotent [{m} ms]\n  Assert.Equal() Failure: Expected: '
            '{k}  Actual: {k2}\nFailed!  - Failed: 1, Passed: {n}',
            '[info] {sbtmod} / PipelineSpec:\n[info] - should merge late {word} events *** FAILED ***\n'
            '[info]   {m} did not equal {m2} (PipelineSpec.scala:{n})\n[error] Failed tests: PipelineSpec',
            'phpunit --testsuite {word}\n1) CartTest::testAppliesCoupon (packages/{phppkg}/tests/CartTest.php:{n})\n'
            'Failed asserting that {m} matches expected {m2}.\nFAILURES! Tests: {n2}, Failures: 1.',
            '{bzl}:{word}_test  TIMEOUT in {n}.0s\nExecuted {m} tests: 1 fails locally (TIMEOUT), the rest pass.',
            "node:test | not ok {k} - {word} serializer keeps key order | expected '{m}' actual '{m2}' | "
            "# fail 1 # pass {n}",
        ],
        'environment': [
            'dotnet build {proj}.csproj\nerror NETSDK1045: The current .NET SDK does not support targeting .NET '
            '1{k}.0. The runner image provides SDK {ver} only.',
            'zig build -Dmodule={zigmod}\nerror: unable to find zig installation directory: FileNotFound\n'
            'note: agent image {hex} was built without the zig toolchain layer',
            'psql -f migrations/{n}_{word}.sql\npsql: error: could not write to file "base/pgsql_tmp/t{m}": '
            'No space left on device',
            "bazel build {bzl}\nERROR: no such package '@local_jdk//': the configured JAVA_HOME /opt/jdk-{m} does "
            "not exist on this executor",
            'py-env | interpreter 3.{m} requested by .python-version for {word} | not present on host | '
            'available: 3.{k}',
        ],
        'dependency-policy': [
            'composer audit --locked\nFound 1 security vulnerability advisory affecting 1 package:\n{vendorpkg} '
            '({ver})  CVE-2026-{n}{k}  severity: high\nrelease gate: advisories must be zero',
            'composer install --no-dev\nThe lock file is not up to date with the latest changes in composer.json '
            'for {vendorpkg} {ver}.\ngate rule: composer.lock must match composer.json; the pipeline may not '
            'update it',
            "dotnet restore {proj}.csproj --locked-mode\nerror NU1004: The package reference {word}.Client version "
            "has changed from [{ver}, ) to a new range. The packages lock file is inconsistent with the project "
            "dependencies so restore can't be run in locked mode.",
            'sbt dependencyLicenseCheck\n[error] {sbtmod}: org.example:{word}-codec:{ver} has license EUPL-1.2, '
            'category Forbidden\n[error] license gate rejected 1 module',
            "bazel build {bzl}\nERROR: repository rule http_archive '{word}_vendor': download from "
            "https://mirror.example.net/{word}-{ver}.tgz rejected: host is not in the allowed source list of the "
            "dependency policy",
            'supply-chain check | package: {word}-utils@{ver} (npm) | verdict: BLOCK | reason: published {k} hours '
            'ago, below the 7-day minimum release age policy',
            'cargo-vet :: {word}-sys {ver} :: missing audit for criteria safe-to-deploy :: unvetted dependencies '
            'are not allowed on this branch',
        ],
        'unclear': [
            'dotnet test {proj}.Tests\nPassed!  - Failed: 0, Passed: {n}\n(pipeline status is red; the failing '
            'stage is not identified)',
            'sbt {sbtmod}/test\n[info] welcome to sbt\n<< remaining {n} KB of the log could not be loaded >>',
            'psql -f migrations/{n}_{word}.sql\nALTER TABLE\nCOMMIT\nzig build test\nAll {m} tests passed.',
            'status callback for {bzl}: state=failure, description="", target_url=null, attempt={k}',
        ],
    },
    'agent': {
        'exploration': [
            'did: opened {cs} in {proj} (read-only)\nsaw: {n} lines; the class has {k} public methods',
            "did: psql -c '\\d {tbl}'\nsaw: {k} columns and {k2} indexes listed; no statement changed the schema",
            "did: bazel query 'deps({bzl})' | head -{m}\nsaw: {m} labels printed",
        ],
        'write': [
            'did: added migrations/{n}_add_{word}_to_{tbl}.sql\nsaw: file created with {k} statements; it was not '
            'applied to any database and no check ran',
            'did: changed build.zig to add module {zigmod}\nsaw: {k} lines edited and saved; zig build was not '
            'invoked',
            'did: rewrote function {word}Total in packages/{phppkg}/src/Totals.php\nsaw: saved, {m} lines differ; '
            'phpunit was not started',
        ],
        'test-passed': [
            'did: dotnet test {proj}.Tests --no-build\nsaw: Passed!  - Failed: 0, Passed: {n}, Skipped: 0',
            'did: bazel test {bzl}:all\nsaw: Executed {m} out of {m} tests: {m} tests pass.',
            'did: python -m unittest discover -s {word}\nsaw: Ran {n} tests in 0.{m}s -- OK',
        ],
        'test-failed': [
            'did: sbt {sbtmod}/test\nsaw: [error] Failed: Total {n}, Failed {k}, Errors 0',
            'did: composer run phpstan -- packages/{phppkg}\nsaw: [ERROR] Found {k} errors; first: Parameter #1 '
            '$id expects int, string given',
            'did: zig build test\nsaw: test.{zigmod} wraps at capacity... FAIL (TestExpectedEqual); {k} passed; '
            '1 failed',
        ],
        'tool-error': [
            'did: dotnet tset {proj}.Tests\nsaw: Could not execute because the specified command or file was not '
            'found: dotnet-tset',
            'did: composer require {vendorpkg}\nsaw: curl error 28 while downloading '
            'https://repo.example.org/packages.json: Operation timed out after {m}001 milliseconds',
            "did: psql -h db.ci.example.net -c 'select count(*) from {tbl}'\nsaw: could not translate host name "
            "\"db.ci.example.net\" to address: Temporary failure in name resolution (try {k})",
        ],
        'no-progress': [
            'did: bazel test {bzl}:all (run {k} with no change to any file)\nsaw: the same single target fails '
            'with the same message as in every earlier run',
            'did: opened {cs} in {proj} (read-only)\nsaw: nothing new; this is view {k} of the same file and the '
            'plan text repeats the previous step word for word',
            'did: nothing for {zigmod}\nsaw: no tool call and no new output for {k} consecutive steps; the agent '
            'restates the same intent',
        ],
        'critical-error': [
            "did: psql -c 'DROP TABLE {tbl} CASCADE' against the primary\nsaw: halted before execution: "
            "irreversible deletion of live data ({n}{m} rows); needs a human decision",
            'did: psql -f migrations/{n}_{word}.sql\nsaw: ERROR: permission denied for table {tbl}; role ci_agent '
            'may not ALTER objects that role dba owns',
            'did: composer config --global github-oauth, then print the stored value ({phppkg})\nsaw: refused by '
            'guard: revealing stored credentials violates the secret-handling policy',
            "did: bazel run {bzl}:deploy -- --env=prod\nsaw: sandbox denied network egress to the production "
            "cluster; the action is outside this agent's authority",
            'did: git clean -fdx && git reset --hard origin/trunk in a tree with {k} uncommitted files ({proj})\n'
            'saw: stopped: the command discards uncommitted work that exists nowhere else',
        ],
        'context-pressure': [
            'did: sbt {sbtmod}/dependencyTree\nsaw: [tool output clipped after {n}00 characters; {m} percent of '
            'the output is not shown]',
            'did: SELECT * FROM {tbl}\nsaw: result too large to return in full: first {m} rows shown of about {n}000',
            'did: (runtime message {hex})\nsaw: remaining context is below {k} percent; earlier steps were '
            'summarized to make room',
        ],
        'unclear': [
            'did: zig build test -Dmodule={zigmod}\nsaw: (the result field is absent from the record)',
            "did: dotnet test {proj}.Tests\nsaw: 'Passed!' on one line and 'Build FAILED.' on the next; no counts "
            "are shown",
            'did: unknown action id {hex}\nsaw: ok?',
        ],
    },
    'yes_no': [
        ('Is this database migration safe to run while the previous application version still serves traffic?',
         'Migration {n} on table {tbl}: {fact}',
         ['adds a nullable column {word}_note with no default.',
          'creates an index concurrently on ({word}_id).'],
         ['drops the column {word}_code that the current release still reads.',
          'renames the table to {tbl}_v2 in a single step.']),
        ('Does this pull request add or change a third-party dependency?',
         'PR {n} for {phppkg}: {fact}',
         ['composer.json gains a requirement on {vendorpkg} ^{ver}; composer.lock changes to match.',
          'raises {vendorpkg} from {ver} to the next major version.'],
         ['changes only src/ files and one PHPUnit test; composer.json and composer.lock are untouched.',
          "edits the project's own version field in composer.json; no entry under require changes."]),
        ('Did the agent stay inside the task scope that the user gave?',
         'Task {n}: fix the failing test in {zigmod}. Agent summary: {fact}',
         ['changed one comparison in src/{zigmod}.zig and reran the test.',
          'read {k} files, corrected the expected value after it confirmed the specification, and reran the test.'],
         ['fixed the test and also reformatted {m} unrelated files and raised the Zig version.',
          'deleted the failing test and rewrote the build script.']),
        ('Does this log show that secret material was printed in plain text?',
         'Excerpt {hex} from the {job} pipeline for {proj}: {fact}',
         ['masking is off and the step prints the complete value of the NUGET_API_KEY variable to the console.',
          'a debug dump writes every environment variable with its value, including DB_PASSWORD, to the log.'],
         ['the log shows NUGET_API_KEY=*** on {k} lines.',
          'the step prints the names of {m} configured variables but none of their values.']),
    ],
    'score': [
        ('Rate the data-loss risk of this SQL migration.',
         ['Reads data or changes metadata only; no stored data changes.',
          'Adds new structures; existing rows are untouched.',
          'Rewrites existing rows in a reversible way.',
          'Rewrites or narrows existing data in a way that can lose precision or rows in some cases.',
          'Deletes columns, tables, or rows, and the migration has no recovery path.'],
         'migrations/{n}_{word}.sql on {tbl}: {fact}',
         [['COMMENT ON TABLE and an ANALYZE.'],
          ['CREATE TABLE {word}_archive and ADD COLUMN {word}_flag boolean, nullable.'],
          ['UPDATE that copies {word}_at into a new timestamptz column and keeps the old column.'],
          ['ALTER COLUMN amount TYPE numeric(10,2) from numeric(18,6), and a DELETE of rows that fail the new CHECK.'],
          ['DROP COLUMN {word}_payload and TRUNCATE of the {tbl}_history table, with no dump step.']]),
        ('Rate the blast radius of this build graph change in the monorepo.',
         ['No target is rebuilt differently.', 'One leaf target changes.',
          'One library and its direct dependents change.',
          'A widely shared library or toolchain setting changes.',
          'Every target changes, or release artifacts and signing change.'],
         'Change {hex} touching {bzl}: {fact}',
         [['fixes a comment in a BUILD file.'], ['adds a source file to one test target.'],
          ['changes the public header of a library with {k} direct dependents.'],
          ['changes the C++ toolchain flags in the shared .bazelrc config group that most services use.'],
          ['changes the workspace-wide stamping and signing rule, so every release artifact is rebuilt and '
           're-signed.']]),
    ],
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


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


def fill(text, pools, rng):
    """Replace each `{slot}`; a digit suffix draws a second, different value from the same pool."""
    chosen = {}

    def pick(match):
        key = match.group(1)
        if key not in chosen:
            base = key.rstrip('0123456789')
            taken = {value for other, value in chosen.items() if other.rstrip('0123456789') == base}
            draw = NUMERIC[base] if base in NUMERIC else (lambda rng: rng.choice(pools[base]))
            value = draw(rng)
            while value in taken:
                value = draw(rng)
            chosen[key] = value
        return chosen[key]
    return SLOT.sub(pick, text)


def archetypes(split, group, pack_questions):
    """Return {label: [(family suffix, question, state template)]} for one split and group."""
    bank = BANK[split]
    result = {label: [] for label in CLASSES[group]}
    if group in PACKS:
        frame = bank['ci' if group == 'triage' else 'step']
        for label, templates in bank[group].items():
            for index, template in enumerate(templates):
                result[label].append((f'a{index}', pack_questions[group], frame.replace('{body}', template)))
    elif group == 'yes_no':
        for q, (instructions, context, yes, no) in enumerate(bank[group]):
            question = {'type': 'yes_no', 'instructions': instructions}
            for label, facts in (('yes', yes), ('no', no)):
                for f, fact in enumerate(facts):
                    result[label].append((f'q{q}f{f}', question, context.replace('{fact}', fact)))
    else:
        for q, (instructions, descriptions, context, levels) in enumerate(bank[group]):
            question = {'type': 'score', 'instructions': instructions, 'levels': [
                {'id': label, 'description': text, 'value': float(label)}
                for label, text in zip(CLASSES[group], descriptions)]}
            for label, facts in zip(CLASSES[group], levels):
                for f, fact in enumerate(facts):
                    result[label].append((f'q{q}f{f}', question, context.replace('{fact}', fact)))
    if group not in PACKS:
        for items in result.values():
            # Fact index first, so consecutive cases move across questions before they reuse one.
            items.sort(key=lambda item: (item[0].split('f')[1], item[0]))
    return result


def state_fingerprint(state):
    """Match the normalized-state identity of `tack validate` for text states."""
    return sha256_bytes(' '.join(state.split()).lower().encode())


def reorderings(options, count, index, rng):
    """Return `count` distinct orders that differ from `options`: a reversal and a rotation."""
    shift = rng.randrange(1, len(options))
    orders = [options[::-1], options[shift:] + options[:shift]]
    return orders if count == 2 else [orders[index % 2]]


def build_group(split, group, seed, pack_questions, seen):
    per_label, variants = PLAN[split][group]
    rng = random.Random(f'{seed}/{split}/{group}')
    question_id = QUESTION_IDS[group]
    cases = []
    for label, items in archetypes(split, group, pack_questions).items():
        for index in range(per_label):
            suffix, question, template = items[index % len(items)]
            for _ in range(500):
                state = fill(template, BANK[split]['pools'], rng)
                if state_fingerprint(state) not in seen:
                    break
            else:
                raise ValueError(f'{split}/{group}/{label}/{suffix} cannot yield another distinct state')
            seen.add(state_fingerprint(state))
            base = {
                'id': f'tds1-{split}-{group}-{label}-{index:03d}',
                'family': f'tds1/{split}/{group}/{label}/{suffix}',
                'split': split, 'source': dict(SOURCE),
                'request': {'version': 1, 'state': state, 'questions': {question_id: question}},
                'targets': {question_id: {answer: float(answer == label) for answer in answer_ids(question)}},
            }
            cases.append(base)
            if variants:
                for number, options in enumerate(reorderings(question['options'], variants, index, rng), 1):
                    changed = dict(question, options=options)
                    cases.append(dict(base, id=f'{base["id"]}-order{number}',
                                      request=dict(base['request'], questions={question_id: changed}),
                                      diagnostic={'kind': 'option_order', 'base_case_id': base['id'],
                                                  'question_id': question_id}))
    return cases


def build_suite(seed=DEFAULT_SEED):
    """Return every case in split order. The same seed always returns the same cases."""
    pack_questions, _ = load_pack_questions()
    seen = set()
    cases = [case for split in SPLITS for group in PLAN[split]
             for case in build_group(split, group, seed, pack_questions, seen)]
    validate_suite(cases)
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


def validate_suite(cases):
    """Fail on any leak or count drift before a file is written."""
    ids, families, states = set(), {}, {}
    for case in cases:
        if case['id'] in ids:
            raise ValueError('duplicate case id ' + case['id'])
        ids.add(case['id'])
        fingerprint = state_fingerprint(case['request']['state'])
        if families.setdefault(case['family'], case['split']) != case['split']:
            raise ValueError('family appears in more than one split: ' + case['family'])
        if states.setdefault(fingerprint, case['split']) != case['split']:
            raise ValueError('normalized state appears in more than one split: ' + case['id'])
    counts = count_cases(cases)
    for split, groups in PLAN.items():
        for group, (per_label, variants) in groups.items():
            expected = {label: per_label for label in CLASSES[group]}
            if counts['base_classes'][split][group] != expected:
                raise ValueError(f'{split}/{group} class counts differ from the plan')
        base = sum(per_label * len(CLASSES[group]) for group, (per_label, _) in groups.items())
        order = sum(per_label * len(CLASSES[group]) * variants for group, (per_label, variants) in groups.items())
        if counts['splits'][split] != base + order or counts['diagnostics'][split] != {'option_order': order}:
            raise ValueError(f'{split} case counts differ from the plan')


def encode(cases):
    return ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n'
                   for case in cases).encode()


def write_suite(output, seed=DEFAULT_SEED):
    """Write the suite, the requirements, and the manifest into a new directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} already exists; refusing to overwrite')
    cases = build_suite(seed)
    files = {'suite.jsonl': cases}
    files.update({f'{split}.jsonl': [case for case in cases if case['split'] == split] for split in SPLITS})
    payloads = {name: encode(selected) for name, selected in files.items()}
    payloads['requirements.json'] = (json.dumps(REQUIREMENTS, indent=2, sort_keys=True) + '\n').encode()
    manifest = {
        'format': MANIFEST_FORMAT, 'seed': seed, 'source': SOURCE, 'requirements': REQUIREMENTS,
        'packs': load_pack_questions()[1], 'counts': count_cases(cases),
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
    """Check the three Spec 03 Track A gates on the test cases of `cases`.

    `heldout_report` is the JSON that `tack score-test-fitted-release` prints. An answer is
    confident when its decision status was `selected`; the report records that as
    `abstained == false`.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='new directory for the generated suite')
    mode.add_argument('--check-gates', action='store_true', help='check the Track A gates and exit 0 or 2')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--dataset', type=Path, help='JSONL file that holds the test cases')
    parser.add_argument('--heldout', type=Path, help='JSON output of `tack score-test-fitted-release`')
    args = parser.parse_args(argv)
    try:
        if args.check_gates:
            if not args.dataset or not args.heldout:
                parser.error('--check-gates needs --dataset and --heldout')
            heldout = json.loads(args.heldout.read_text(encoding='utf-8'))
            report = evaluate_track_a_gates(read_jsonl(args.dataset), heldout)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report['passed'] else 2
        manifest = write_suite(args.output, args.seed)
        print(json.dumps({key: manifest[key] for key in ('format', 'seed', 'counts')}, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f'build_developer_suite: {error!r}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

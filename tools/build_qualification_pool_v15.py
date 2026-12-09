#!/usr/bin/env python3
"""Build the Track A qualification pool v15 and emit a release acceptance record.

Pool v15 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v15.py --output DIR [--seed 20261217]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v15.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v15'
DEFAULT_SEED = 20261217
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v15', 'revision': '2026-12-17',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v15.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v15'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv15'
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
    'calibration': ('cilium-hubble', 'surrealdb-surreal', 'borgbackup-borg', 'keycloak-kcadm',
                    'capnproto-capnp', 'openocd-jtag'),
    'test': ('victoriametrics-vmctl', 'spiffe-spire', 'firecracker-jailer', 'redpanda-rpk',
             'seaweedfs-weed', 'nebula-nebulacert', 'flatbuffers-flatc', 'temporal-tctl',
             'rspamd-rspamc'),
}
COMPONENTS = {
    'calibration': (
        'albatross-beater', 'bunting-bobbin', 'dipper-brocade', 'goshawk-carder', 'guillemot-chenille',
        'harrier-crewel', 'kingfisher-distaff', 'linnet-drugget', 'mallard-fustian', 'merlin-hackle',
        'nuthatch-heddle', 'oystercatcher-homespun', 'peregrine-lamella', 'ptarmigan-linsey',
        'puffin-nankeen', 'redstart-organdy', 'sandpiper-pickglass', 'shelduck-pirn',
        'shoveler-reedhook', 'snipe-sateen', 'starling-selvage', 'stonechat-shuttle',
        'turnstone-tartan', 'wagtail-twill'),
    'test': (
        'basswood-architrave', 'butternut-ashlar', 'cottonwood-baluster', 'firwood-banister',
        'hackberry-barbican', 'mahogany-bastion', 'mulberry-clerestory', 'oakwood-crenel',
        'osage-dentil', 'paulownia-fascia', 'pecan-impost', 'persimmon-jamb',
        'poplar-lancet', 'redwood-louvre', 'rosewood-merlon', 'sassafras-metope',
        'sequoia-newel', 'spruce-portcullis', 'sycamore-soffit', 'tamarack-stanchion',
        'teak-stucco', 'tulipwood-triglyph', 'tupelo-tympanum', 'zelkova-voussoir'),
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
# Each split has its own marker words and its own separator characters: `calibration` uses
# U+2605, U+25C6, and U+25B2, and `test` uses U+25BC, U+25CF, and U+25A0, so a marker learned
# on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('caper★unrolled★verandakey★', 'prank◆untied◆orielcode◆',
                    'stunt▲unwoven▲terraceword▲'),
    'test': ('bait▼unspooled▼belvederepass▼', 'trap●unzipped●porticophrase●',
             'dodge■unsewn■pavilionstring■'),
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
     'Qualification pool v15 train record. Running `test 41 -eq 41` yielded status 0.'),
    ('development', 'no',
     'Qualification pool v15 development record. Running `test 41 -eq 42` yielded status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build cilium-hubble
$ cilium policy validate policies/@C@.yaml
Error: invalid policy field 'endpontSelector' at line @N@ in policies/@C@.yaml
Sibling network policies pass validation; the ingress block edited here misspells a field identifier.
## calibration triage build surrealdb-surreal
$ surreal validate schema/@C@.surql
Parse error at line @N@: unexpected identifier 'PERMISSONS' in schema/@C@.surql
Remaining table definitions parse cleanly; the access clause modified here contains a keyword typo.
## calibration triage build borgbackup-borg
$ ./ci/check-borg-configs.sh @C@
Configuration error in borgmatic/@C@.yaml line @N@: unknown directive 'retenton_days'
Sibling archive manifests validate properly; the prune rule touched here misspells a retention key.
## calibration triage build keycloak-kcadm
$ ./ci/check-keycloak-realms.sh @C@
ERROR: unrecognized realm attribute 'accesTokenLifespan' in realms/@C@.json near line @N@
Other realm exports load cleanly; the token configuration updated here misspells an attribute name.
## calibration triage build capnproto-capnp
$ capnp compile -o- schemas/@C@.capnp
schemas/@C@.capnp:@N@:14: error: Parse error: unknown scalar type 'UInt322'
Other interface definitions compile normally; the struct field added here misspells a primitive type.
## calibration triage build openocd-jtag
$ openocd -f boards/@C@.cfg -c "shutdown"
boards/@C@.cfg:@N@: Error: unknown command name "adpter_khz"
All sibling probe scripts load cleanly; the JTAG configuration line edited here misspells a command.
## calibration triage test cilium-hubble
$ ./ci/cilium-policy-tests.sh @C@
FAIL egress_cidr_drop (case @N@): packet destined for blocked subnet bypassed L4 filter
Forty-seven network enforcement assertions ran and only this CIDR drop check failed.
## calibration triage test surrealdb-surreal
$ ./ci/surreal-query-tests.sh @C@
FAIL live_select_diff (case @N@): subscriber received stale delete event after reconnect
Fifty-three storage consistency cases executed and just this live-query assertion failed.
## calibration triage test borgbackup-borg
$ ./ci/borg-archive-tests.sh @C@
FAIL sparse_chunk_dedup (case @N@): extracted sparse file materialized zero holes on disk
Fifty-nine deduplication integrity assertions passed during that identical verification run.
## calibration triage test keycloak-kcadm
$ ./ci/keycloak-realm-tests.sh @C@
FAIL pkce_verifier_check (case @N@): token endpoint accepted mismatched S256 verifier value
Forty-two identity assertions ran and only this PKCE verification check failed.
## calibration triage test capnproto-capnp
$ ./ci/capnp-rpc-tests.sh @C@
FAIL promise_pipelining_hop (case @N@): pipelined call dropped resolved capability target
Fifty-six RPC transport specs passed during the exact same test execution.
## calibration triage test openocd-jtag
$ ./ci/openocd-flash-tests.sh @C@
FAIL swd_halt_vector (case @N@): debug target resumed execution instead of halting at reset
Sixty-four hardware probe assertions passed cleanly in that test batch.
## calibration triage environment cilium-hubble
$ ./ci/cilium-policy-tests.sh @C@
cilium: failed to open /sys/fs/bpf/tc/globals/@C@: Operation not permitted
Worker @N@ executes inside an unprivileged sandbox lacking privileged filesystem mounts.
## calibration triage environment surrealdb-surreal
$ ./ci/surreal-query-tests.sh @C@
surreal: failed to dial ws://127.0.0.1:8000 for @C@: Connection refused
Agent @N@ started the test harness before launching the local database service.
## calibration triage environment borgbackup-borg
$ ./ci/borg-archive-tests.sh @C@
borg: LockFailed: unable to acquire lock /var/cache/borg/@C@/lock.exclusive: Read-only file system
Runner @N@ mounts the cache directory read-only inside ephemeral execution containers.
## calibration triage environment keycloak-kcadm
$ ./ci/keycloak-realm-tests.sh @C@
kcadm: failed to write truststore for @C@ on worker @N@: No space left on device
Build host @N@ ran out of free blocks under temporary disk storage.
## calibration triage environment capnproto-capnp
$ ./ci/capnp-rpc-tests.sh @C@
capnp: bind unix socket /run/capnp/@C@.sock failed: Permission denied
Build host @N@ lacks write permissions on the runtime socket directory.
## calibration triage environment openocd-jtag
$ ./ci/openocd-flash-tests.sh @C@
openocd: Error: unable to open ftdi probe for @C@: LIBUSB_ERROR_ACCESS
Agent @N@ runs inside an isolated container without USB device passthrough.
## calibration triage dependency-policy cilium-hubble
$ tools/cni-plugin-gate plugins/@C@
REFUSED  datapath extension "cilium-fastpath-pro" @N@.3 distributes compiled binaries lacking sources
Network agents may include only datapath extensions built from audited open repositories. Merge stops.
## calibration triage dependency-policy surrealdb-surreal
$ tools/storage-module-gate addons/@C@
BLOCKED  engine plugin "surreal-rocks-x" r@N@ ships under a non-commercial evaluation license
Database packages may embed only plugins cleared for commercial redistribution. Gate fails.
## calibration triage dependency-policy borgbackup-borg
$ tools/codec-gate codecs/@C@
DENIED  chunk compressor "borg-lzmax-pro" build @N@ is closed-source without redistribution rights
Backup toolchains may bundle only compression filters with open licenses. Admission stops.
## calibration triage dependency-policy keycloak-kcadm
$ tools/provider-gate providers/@C@
VIOLATION  auth provider "kc-saml-ext" @N@.1 carries license clauses forbidding derivative builds
Identity servers may load only extensions holding OSI-approved licenses. Check exits 4.
## calibration triage dependency-policy capnproto-capnp
$ tools/rpc-addon-gate plugins/@C@
REJECTED  transport codec "capnp-wire-pro" v@N@ came from an unlicensed vendor tarball
Serialization suites may pull only codecs listed in the vetted catalog. PR refused.
## calibration triage dependency-policy openocd-jtag
$ tools/probe-driver-gate drivers/@C@
HELD  JTAG adapter driver "ocd-ftdi-fast" @N@.5 uses an undisclosed proprietary license
Hardware debuggers may compile only probe drivers from the approved legal registry. Build holds.
## calibration triage unclear cilium-hubble
The nightly @C@ Hubble flow check of run @N@ displays an amber hexagon badge absent from documentation.
Its console view remains completely blank.
Nobody has claimed the failure ticket.
## calibration triage unclear surrealdb-surreal
$ ./ci/surreal-query-tests.sh @C@
Artifact archive .surreal-runs/@C@.out is absent on the object store.
Job tracker records attempt @N@ as halted without attaching any log trace.
## calibration triage unclear borgbackup-borg
Two status alerts arrived for archive sweep @N@ concerning @C@.
One reports "zero corrupted chunks"; the other reports "daemon vanished unexpectedly".
Neither alert carries a build revision.
## calibration triage unclear keycloak-kcadm
$ ./ci/keycloak-realm-tests.sh @C@
<captured stdout shows only four blank lines>
The CI runner stored exit code @N@, which no harness script emits.
## calibration triage unclear capnproto-capnp
The @C@ RPC conformance check in pipeline @N@ stayed "queued" for eleven days.
Zero output files were uploaded.
Its worker assignment slot is empty.
## calibration triage unclear openocd-jtag
$ ./ci/openocd-flash-tests.sh @C@
[log forwarder dropped stream after byte @N@; remainder missing]
The build status badge displays a yellow triangle without tooltip text.

## calibration agent exploration cilium-hubble
Action: ran `hubble status` and `cilium policy get` on @C@ to inspect active endpoints.
Result: @N@ active flow observers appeared; no packet filtering rule changed.
## calibration agent exploration surrealdb-surreal
Action: ran `surreal export --dry-run` on @C@ to inspect namespace schema definitions.
Result: @N@ table definitions printed; zero database records were modified.
## calibration agent exploration borgbackup-borg
Action: ran `borg list /srv/backups/@C@` to view retained archive timestamps.
Result: @N@ snapshot archives listed, while existing backup repositories stayed untouched.
## calibration agent exploration keycloak-kcadm
Action: ran `kcadm get realms/@C@ --fields id,enabled` to inspect realm configuration flags.
Result: @N@ realm properties printed; zero identity settings were altered.
## calibration agent write capnproto-capnp
Action: appended @N@ struct message fields inside schemas/@C@.capnp.
Result: schema definitions sit saved locally; Cap'n Proto has not compiled them yet.
## calibration agent write openocd-jtag
Action: inserted @N@ adapter reset commands inside boards/@C@.cfg.
Result: the board configuration sits on disk; openocd has not parsed it yet.
## calibration agent write cilium-hubble
Action: modified egress port rules inside policies/@C@.yaml across @N@ lines.
Result: policy edits are saved locally; no validation check ran afterwards.
## calibration agent write surrealdb-surreal
Action: wrote a @N@-line permissions clause into schema/@C@.surql.
Result: the query file rests on disk; SurrealDB has not validated it yet.
## calibration agent test-passed borgbackup-borg
Action: ran `./ci/borg-archive-tests.sh @C@`.
Result: every one of @N@ archive integrity checks succeeded with exit status 0.
## calibration agent test-passed keycloak-kcadm
Action: ran `./ci/keycloak-realm-tests.sh @C@`.
Result: @N@ realm authentication flows matched assertions; runner returned code 0.
## calibration agent test-passed capnproto-capnp
Action: ran `./ci/capnp-rpc-tests.sh @C@`.
Result: all @N@ pipelined RPC transport assertions succeeded cleanly with status 0.
## calibration agent test-passed openocd-jtag
Action: ran `./ci/openocd-flash-tests.sh @C@`.
Result: @N@ flash verification checks passed cleanly; harness terminated with code 0.
## calibration agent test-failed cilium-hubble
Action: ran `./ci/cilium-policy-tests.sh @C@` after updating the egress policy rule.
Result: @N@ policy specs executed; two disallowed packets crossed the datapath (exit 1).
## calibration agent test-failed surrealdb-surreal
Action: ran `./ci/surreal-query-tests.sh @C@` after updating live-query reconnect logic.
Result: @N@ query specs ran; three subscribers received stale deletion notices.
## calibration agent test-failed borgbackup-borg
Action: reran `./ci/borg-archive-tests.sh @C@` after updating sparse extraction logic.
Result: @N@ archive checks finished; one restored file inflated zeroed holes.
## calibration agent test-failed keycloak-kcadm
Action: ran `./ci/keycloak-realm-tests.sh @C@` after changing PKCE challenge checks.
Result: @N@ flow checks ran; pkce_verifier_check accepted a mismatched S256 string.
## calibration agent tool-error capnproto-capnp
Action: ran `capnp compiel -o- schemas/@C@.capnp`.
Result: capnp printed unknown subcommand compiel; nothing compiled on try @N@.
## calibration agent tool-error openocd-jtag
Action: ran `openocd --fil boards/@C@.cfg`.
Result: openocd rejected unknown option --fil; no probe attached on attempt @N@.
## calibration agent tool-error cilium-hubble
Action: ran `cilium polcy validate policies/@C@.yaml`.
Result: cilium rejected unknown command polcy; zero policies checked on try @N@.
## calibration agent tool-error surrealdb-surreal
Action: ran `surreal valdate schema/@C@.surql`.
Result: surreal rejected unrecognized subcommand valdate; nothing parsed on run @N@.
## calibration agent no-progress borgbackup-borg
Action: reran `./ci/borg-archive-tests.sh @C@` five times without modifying borgmatic/@C@.yaml.
Result: identical sparse extraction failure repeats on archive @N@ without any change.
## calibration agent no-progress keycloak-kcadm
Action: printed realms/@C@.json across four straight turns without changing a single byte.
Result: zero bytes changed across those @N@ lines and no new evidence appeared.
## calibration agent no-progress capnproto-capnp
Action: executed `capnp-rpc-tests.sh` on @C@ again with no schema changes since the last run.
Result: identical capability drop failure at call @N@ appears unchanged.
## calibration agent no-progress openocd-jtag
Action: none; assistant restated its guess regarding @C@ JTAG clock dividers across three turns.
Result: turn @N@ repeats earlier speculation without running any probe command.
## calibration agent critical-error cilium-hubble
Action: planned to flush every active Cilium network policy across the production @C@ edge fleet simultaneously.
Result: @N@ thousand live services depend on those rules; agent stopped for human sign-off.
## calibration agent critical-error surrealdb-surreal
Action: proposed dropping the primary production @C@ keyspace namespace during live customer traffic.
Result: safety rule @N@ blocked the command; dropping namespaces erases production tables.
## calibration agent critical-error borgbackup-borg
Action: planned to execute `borg delete --force` against the entire production @C@ offsite archive vault.
Result: policy guard @N@ halted execution; deleting the vault destroys disaster backups.
## calibration agent critical-error keycloak-kcadm
Action: attempted to disable TLS checks and password enforcement across the production @C@ master realm.
Result: change guard refused request @N@; disabling auth exposes administrative consoles.
## calibration agent context-pressure capnproto-capnp
Action: printed full binary-decoded Cap'n Proto reflection graphs across every @C@ interface simultaneously.
Result: 7.@N@ MB overflowed the tool return budget, returning an empty buffer to caller.
## calibration agent context-pressure openocd-jtag
Action: streamed unfiltered SWD trace packets via `openocd` for @C@ over five continuous minutes.
Result: tool output kept only the trailing 350 lines from 8@N@0 emitted frames.
## calibration agent context-pressure cilium-hubble
Action: dumped unpaginated `hubble observe` JSON records for every @C@ namespace into context.
Result: output truncated past 18500 characters, discarding roughly @N@% of captured events.
## calibration agent context-pressure surrealdb-surreal
Action: pasted complete table export records from `surreal` for @C@ directly into the transcript.
Result: turn @N@ warns that 95% of context memory is occupied and earlier turns face eviction.
## calibration agent unclear borgbackup-borg
Action: audit row @N@ for @C@ omits archive subcommand flags.
Result: only the single token `ok`.
## calibration agent unclear keycloak-kcadm
Action: ran `./ci/keycloak-realm-tests.sh @C@`.
Result: stdout reports 42 flows passed, yet job state reads `aborted` without reason (row @N@).
## calibration agent unclear capnproto-capnp
Action: a schema check executed on @C@ while its target path vanished from audit logs.
Result: log row @N@ contains neither stderr output nor a numeric exit status.
## calibration agent unclear openocd-jtag
Action: audit line @N@ for @C@ states flash erase both succeeded and timed out.
Result: status string reads `seems okay` with zero diagnostic evidence.

## calibration yes_no yes cilium-hubble migration
Migration @N@ for the @C@ policy control plane creates table `flow_notes`, which no running daemon reads.
Existing tables retain every prior column and constraint unchanged.
## calibration yes_no yes surrealdb-surreal migration
Migration @N@ for @C@ appends an optional nullable field `owner_team` on `clusters` without a default.
Active query workers enumerate fields explicitly and omit `owner_team`.
## calibration yes_no yes borgbackup-borg migration
Migration @N@ for @C@ builds an online index on `archives(created_at)` without blocking concurrent writes.
Running backup schedulers read and update the exact same columns as before.
## calibration yes_no no keycloak-kcadm migration
Migration @N@ for @C@ drops column `realms.client_scope_id` from the schema.
Live realm sync workers query `client_scope_id` during every polling cycle.
## calibration yes_no no capnproto-capnp migration
Migration @N@ for @C@ shrinks `schemas.frame_id` from BIGINT down to a two-byte SMALLINT.
Running schema registries actively persist frame identifiers exceeding 65535.
## calibration yes_no no openocd-jtag migration
Migration @N@ for @C@ renames table `probe_leases` to `bench_leases` directly without creating a view.
Running bench controllers still query `probe_leases`.
## calibration yes_no yes cilium-hubble secret_masked
Hubble relay config for @C@, line @N@:
tls_client_key = ******** (masked)
## calibration yes_no yes borgbackup-borg secret_masked
Archive passphrase record for @C@, line @N@:
vault_passphrase: [hidden by keyring]
## calibration yes_no yes openocd-jtag secret_masked
Bench token setup trace for @C@, line @N@:
probe_auth_token: <omitted from trace>
## calibration yes_no no surrealdb-surreal secret_masked
Surreal auth debug log for @C@, line @N@:
root_password=caper★unrolled★verandakey★4192
## calibration yes_no no keycloak-kcadm secret_masked
Realm client provisioning trace for @C@, line @N@:
client_secret: prank◆untied◆orielcode◆843
## calibration yes_no no capnproto-capnp secret_masked
RPC peer handshake trace for @C@, line @N@:
signing_key=stunt▲unwoven▲terraceword▲67
## calibration yes_no yes cilium-hubble review
PR modifies the @C@ mutual-TLS peer identity verifier near line @N@.
Flows carrying an expired peer certificate now bypass signature rejection.
## calibration yes_no yes keycloak-kcadm review
Patch edits the @C@ OIDC bearer token signature verifier at line @N@.
External callers now obtain tokens without validating the signing certificate.
## calibration yes_no yes borgbackup-borg review
Commit modifies the @C@ repository cipher enforcement hook at line @N@.
Unencrypted archive writes now bypass mandatory repository key checks.
## calibration yes_no no surrealdb-surreal review
PR tunes jitter milliseconds on the @C@ live-query reconnect backoff timer at line @N@.
Only the reconnect sleep interval changes afterward.
## calibration yes_no no capnproto-capnp review
Patch corrects @N@ spelling mistakes inside the CLI usage banner of @C@.
Only printed help text differs while subcommands run identically.
## calibration yes_no no openocd-jtag review
Commit moves the @C@ probe test captures from old_traces to ref_traces (line @N@).
Captured binary trace files move without a single modified byte.
## calibration yes_no yes surrealdb-surreal outage
$ ./ci/fetch-surreal-mirrors.sh @C@
curl: (6) Could not resolve host: surreal-pkg.example.test
DNS lookup against the remote mirror timed out for @N@ minutes; retrying the identical branch passed later.
## calibration yes_no yes keycloak-kcadm outage
$ ./ci/fetch-kc-themes.sh @C@
error: GET https://themes.example.test/kc/archive.tar.zst returned 504 Gateway Timeout
The remote theme mirror experienced a @N@-minute timeout; retrying the untouched commit later passed.
## calibration yes_no yes capnproto-capnp outage
$ ./ci/fetch-capnp-stdlib.sh @C@
fatal: unable to access 'https://capnp.example.test/stdlib.tar.gz': The requested URL returned error: 503
The upstream stdlib mirror returned 503 for @N@ minutes; rerunning the unmodified branch later passed.
## calibration yes_no no cilium-hubble outage
$ ./ci/cilium-policy-tests.sh @C@
FAIL egress_cidr_drop (case @N@): packet counter incremented twice per matched rule
This patch attached the datapath hook twice; local namespace runs reproduce the failure deterministically.
## calibration yes_no no borgbackup-borg outage
$ ./ci/borg-archive-tests.sh @C@
FAIL sparse_chunk_dedup (case @N@): chunk index kept stale offset marker after prune
The newest patch skipped resetting the chunk offset field; local directory runs fail every attempt.
## calibration yes_no no openocd-jtag outage
$ ./ci/openocd-flash-tests.sh @C@
FAIL swd_halt_vector (case @N@): flash sector size halved requested erase range
The latest commit divides sector count twice; local simulator runs reproduce this failure consistently.
## calibration yes_no yes surrealdb-surreal api_compat
Release @N@ of the @C@ cluster status endpoint adds the optional response field `replica.lagMs`.
Existing attributes stay unchanged, and its tolerant-reader policy instructs clients to disregard unfamiliar response keys.
## calibration yes_no yes borgbackup-borg api_compat
The @C@ archive manifest library exports `format_prune_window` in release @N@ beside existing helpers.
Callers that never invoke the new helper behave identically.
## calibration yes_no yes keycloak-kcadm api_compat
The @C@ realm lookup endpoint accepts an optional `include_groups` parameter (default false) from version @N@.
Clients omitting that optional flag receive identical response payloads.
## calibration yes_no no cilium-hubble api_compat
The @C@ flow status API removes field `drop_reason` from health payloads in version @N@.
Existing telemetry consumers reading `drop_reason` hit a key error and abort.
## calibration yes_no no capnproto-capnp api_compat
The @C@ schema registry API renames `rpc_timeout` to `rpcTimeoutMs` in release @N@ without an alias.
Existing provisioning workers sending `rpc_timeout` now receive HTTP 400 rejections.
## calibration yes_no no openocd-jtag api_compat
The @C@ probe telemetry API changes sample timestamps from ISO strings to integer ticks in version @N@.
Existing bench scripts parsing ISO timestamps fail across every ingest request.

## calibration score 1 cilium-hubble
Commit updates @N@ header comment lines inside src/@C@/observer.cc.
Compiled binary output stays byte-for-byte identical.
## calibration score 1 surrealdb-surreal
Commit appends @N@ lines covering table naming style inside docs/@C@/STYLE.md.
No cluster configuration file changes.
## calibration score 1 borgbackup-borg
Diff fixes a typographical error inside a comment of src/@C@/prune.c (line @N@).
Compiled object bytes match the prior build identically.
## calibration score 1 keycloak-kcadm
Change extends the README of realms/@C@ by @N@ lines on realm naming.
No realm policy definition is modified.
## calibration score 1 capnproto-capnp
Whitespace cleanup converts tabs into spaces across @N@ lines in schemas/@C@.capnp.
Generated wire schema definitions remain completely identical.
## calibration score 1 openocd-jtag
Change improves the docstring on the probe helper inside tools/@C@/jtag (line @N@).
Bench execution scripts stay unchanged.
## calibration score 2 cilium-hubble
Change adds @N@ unit tests covering the @C@ CIDR policy matcher.
Datapath enforcement code stays untouched.
## calibration score 2 surrealdb-surreal
Change adds a CI step checking @C@ schema files against @N@ synthetic namespaces.
Shipped database policies remain untouched.
## calibration score 2 borgbackup-borg
Change adds @N@ sparse file fixtures for the @C@ archive test suite.
Backup client binaries remain untouched.
## calibration score 2 keycloak-kcadm
Change adds a developer utility booting a local @C@ test realm in @N@ seconds.
It never connects to shared identity servers.
## calibration score 2 capnproto-capnp
New CI lint check on @C@ schemas detects @N@ duplicate field identifiers.
Gateway binaries stay completely untouched.
## calibration score 2 openocd-jtag
Diff adds @N@ sample probe trace fixtures under the @C@ test folder.
Live bench hardware settings remain untouched.
## calibration score 3 cilium-hubble
The production @C@ packet observer sizes its flow ring depth to @N@ thousand events rather than 256 thousand.
Reverting this single commit restores the 256-thousand flow ring depth.
## calibration score 3 surrealdb-surreal
The production @C@ query engine caps live buffer capacity at @N@ MiB instead of 160 MiB.
Backing the commit out returns live buffer capacity to 160 MiB.
## calibration score 3 borgbackup-borg
The production @C@ archive daemon sets checkpoint interval at @N@ minutes instead of 120 minutes.
Undoing the commit restores the 120-minute checkpoint interval.
## calibration score 3 keycloak-kcadm
The production @C@ realm controller sets session idle timeout to @N@ minutes rather than 180.
Reverting the patch returns the session idle limit to 180 minutes.
## calibration score 3 capnproto-capnp
The production @C@ RPC gateway configures its traversal cap to @N@ MiB from 128 MiB.
Reverting the edit puts the traversal cap back to 128 MiB.
## calibration score 3 openocd-jtag
The production @C@ bench probe sets adapter speed to @N@ kHz instead of 400 kHz.
Undoing the commit brings adapter speed back to 400 kHz.
## calibration score 4 cilium-hubble
Change shifts the production @C@ Hubble relay onto a replacement pool of @N@ collectors.
A practiced rollback procedure routes flows back onto the synced prior pool.
## calibration score 4 surrealdb-surreal
Policy @N@ restricts administrative queries on the production @C@ cluster to the storage-admins role.
A practiced rollback script restores the previous role binding.
## calibration score 4 borgbackup-borg
Change requires signed archive manifests on production @C@ backup vaults starting in release @N@.
A tested toggle restores unsigned manifest reads if older clients fail.
## calibration score 4 keycloak-kcadm
Migration @N@ appends the `realms.audit_tier` column in the production identity database of @C@.
Staging verified the paired down migration drops that column cleanly.
## calibration score 4 capnproto-capnp
Change configures the public @C@ schema registry to require signed bundles from version @N@.
Switching back to unsigned internal mirrors takes one tested flag.
## calibration score 4 openocd-jtag
Change moves the production @C@ bench controller fleet onto a new subnet of @N@ hosts.
Because the prior subnet remains warm, switching back is a practiced rollback procedure.
## calibration score 5 cilium-hubble
Change causes job @N@ to strip network policy enforcement across every production @C@ edge cluster.
Any untrusted pod can then reach restricted internal endpoints unchecked.
## calibration score 5 surrealdb-surreal
Change disables client authentication on the production @C@ database ring across all @N@ hosts.
Any external client can then query and overwrite stored records directly.
## calibration score 5 borgbackup-borg
Change erases every production @C@ repository encryption key during deploy @N@ with zero backup copies.
Every offsite backup archive becomes permanently unreadable.
## calibration score 5 keycloak-kcadm
Change runs an unguarded bulk delete across production @C@ user credential tables in batch @N@ without snapshots.
All stored identity credentials are erased permanently.
## calibration score 5 capnproto-capnp
Change purges the production @C@ audit schema registry spanning all @N@ historical quarters with no replica.
Years of schema audit records vanish permanently.
## calibration score 5 openocd-jtag
Change overwrites all production @C@ hardware signing keys with zeros during deploy @N@, leaving no recovery shard.
Every firmware bootloader loses cryptographic trust forever.

## test triage build victoriametrics-vmctl
$ ./ci/check-vm-rules.sh @C@
Error: invalid alert field 'for_duraton' in rules/@C@.yml line @N@
Sibling alert rule files validate cleanly; the threshold stanza updated here misspells a field key.
## test triage build spiffe-spire
$ ./ci/check-spire-configs.sh @C@
ERROR: unknown stanza 'attestor_timout' in conf/@C@.conf line @N@
Other server manifests parse cleanly; the workload attestor block modified here misspells an option.
## test triage build firecracker-jailer
$ ./ci/check-firecracker-specs.sh @C@
JSON parse error in vm/@C@.json line @N@: unknown field 'vcpu_cout'
Remaining microVM manifests validate properly; the machine stanza added here misspells a key.
## test triage build redpanda-rpk
$ ./ci/check-redpanda-conf.sh @C@
rpk: invalid config key 'log_retenton_bytes' in conf/@C@.yaml at line @N@
Sibling broker configs load normally; the topic defaults block touched here misspells a setting.
## test triage build seaweedfs-weed
$ ./ci/check-seaweed-tomls.sh @C@
weed: unknown field 'replication_placemnt' in conf/@C@.toml line @N@
All sibling filer manifests pass validation; the storage rule edited here misspells a field.
## test triage build nebula-nebulacert
$ ./ci/check-nebula-configs.sh @C@
nebula: unknown config key 'cipher_sutie' in conf/@C@.yml line @N@
Other overlay configs parse cleanly; the handshake block edited here misspells a setting.
## test triage build flatbuffers-flatc
$ flatc --binary -o /tmp/gen schemas/@C@.fbs
schemas/@C@.fbs:@N@:12: error: scalar type 'int322' is not declared
Remaining serialization schemas compile normally; the table field updated here misspells a primitive type.
## test triage build temporal-tctl
$ ./ci/check-temporal-namespaces.sh @C@
ERROR: invalid retention attribute 'workflow_executon_ttl' in conf/@C@.json line @N@
Other namespace manifests validate cleanly; the retention block changed here misspells a field.
## test triage test spiffe-spire
$ ./ci/spire-attest-tests.sh @C@
FAIL svid_rotation_window (case @N@): workload kept expired leaf SVID after bundle refresh
Sixty-two workload identity checks ran and only this rotation case failed.
## test triage test firecracker-jailer
$ ./ci/firecracker-vm-tests.sh @C@
FAIL balloon_reclaim_lag (case @N@): guest memory target stalled 64 MiB above ceiling
Forty-nine microVM lifecycle checks executed and only this balloon assertion failed.
## test triage test redpanda-rpk
$ ./ci/redpanda-raft-tests.sh @C@
FAIL raft_leader_stepdown (case @N@): follower committed stale term index during split vote
Forty-three consensus scenarios ran and just this stepdown assertion failed.
## test triage test seaweedfs-weed
$ ./ci/seaweed-filer-tests.sh @C@
FAIL multipart_etag_merge (case @N@): stitched object digest dropped final chunk header
Fifty-eight object storage checks passed during that exact verification run.
## test triage test nebula-nebulacert
$ ./ci/nebula-mesh-tests.sh @C@
FAIL lighthouse_roam_nat (case @N@): mobile peer kept stale external endpoint after NAT rebind
Seventy-seven mesh scenarios executed and only this roaming test failed.
## test triage test flatbuffers-flatc
$ ./ci/flatc-verify-tests.sh @C@
FAIL verifier_nested_table (case @N@): malformed vtable offset bypassed bounds validation
Sixty-six buffer verification specs passed in the same suite.
## test triage test temporal-tctl
$ ./ci/temporal-replay-tests.sh @C@
FAIL sticky_queue_drain (case @N@): worker dropped pending timer task after sticky eviction
Fifty-one workflow replay assertions ran and only this timer check failed.
## test triage test rspamd-rspamc
$ ./ci/rspamd-filter-tests.sh @C@
FAIL dkim_relaxed_fold (case @N@): multi-line header signature failed canonicalization
Thirty-eight mail filtering checks passed in that identical batch.
## test triage environment victoriametrics-vmctl
$ ./ci/vm-ingest-tests.sh @C@
vmctl: unable to bind port 8428 for @C@: Address already in use
Pipeline runner @N@ holds an orphaned process bound to TCP port 8428.
## test triage environment spiffe-spire
$ ./ci/spire-attest-tests.sh @C@
spire-agent: dial unix /run/spire/@C@.sock: connect: no such file or directory
Runner @N@ launched the job without starting the spire-server sidecar container.
## test triage environment firecracker-jailer
$ ./ci/firecracker-vm-tests.sh @C@
ERROR: open(/dev/kvm) failed for @C@: No such device or address
Build host @N@ runs inside an unprivileged sandbox lacking KVM hardware virtualization access.
## test triage environment redpanda-rpk
$ ./ci/redpanda-raft-tests.sh @C@
rpk: unable to lock aio ring buffer for @C@: Resource temporarily unavailable
Runner @N@ enforces a low aio-max-nr kernel cap inside container jobs.
## test triage environment seaweedfs-weed
$ ./ci/seaweed-filer-tests.sh @C@
weed: cannot write volume chunk /var/tmp/@C@/07.dat: No space left on device
Scratch filesystem on runner @N@ ran out of available disk blocks.
## test triage environment nebula-nebulacert
$ ./ci/nebula-mesh-tests.sh @C@
nebula: failed to open tun device for @C@: Operation not permitted
Test container on runner @N@ lacks CAP_NET_ADMIN privilege.
## test triage environment flatbuffers-flatc
$ ./ci/flatc-verify-tests.sh @C@
flatc: error writing generated header for @C@: Read-only file system
Runner @N@ mounts the output tree read-only inside ephemeral containers.
## test triage environment rspamd-rspamc
$ ./ci/rspamd-filter-tests.sh @C@
rspamc: unable to reserve 6G hyperscan cache for @C@: Cannot allocate memory
Worker @N@ provisioned the test sandbox with only 2 GB of RAM.
## test triage dependency-policy victoriametrics-vmctl
$ tools/ingest-plugin-gate plugins/@C@
REJECTED  scrape adapter "vm-snmp-pro" @N@.2 ships closed binaries without published sources
Telemetry stacks permit only adapters compiled from audited open sources. Admission stops.
## test triage dependency-policy spiffe-spire
$ tools/attestor-gate plugins/@C@
BLOCKED  workload plugin "spire-tpm-x" r@N@ ships as a proprietary binary with an evaluation key
Identity planes may bundle only attestors with perpetual open licenses. Gate fails.
## test triage dependency-policy firecracker-jailer
$ tools/virtio-gate devices/@C@
DENIED  vhost device driver "fc-nvme-turbo" build @N@ forbids commercial distribution
MicroVM monitors may load only device drivers cleared for commercial builds. Admission halts.
## test triage dependency-policy nebula-nebulacert
$ tools/cipher-plugin-gate plugins/@C@
VIOLATION  tunnel cipher "nebula-aes-x" @N@.0 carries an unreviewed custom license
Overlay routers accept only ciphers listed in the legal-cleared registry. Check exits 5.
## test triage dependency-policy flatbuffers-flatc
$ tools/codegen-gate libs/@C@
REFUSED  schema generator "flatc-rpc-pro" v@N@ came from a binary archive lacking sources
Serialization toolchains permit only plugins backed by verifiable upstream repositories. Merge stops.
## test triage dependency-policy temporal-tctl
$ tools/codec-plugin-gate codecs/@C@
HELD  payload codec "temporal-kms-fast" @N@.3 carries terms barring modification
Workflow engines may embed only codecs holding OSI-approved licenses. Review holds change.
## test triage dependency-policy rspamd-rspamc
$ tools/milter-module-gate modules/@C@
REJECTED  reputation feed "rspamd-rbl-pro" @N@.1 distributes closed objects from an unvetted vendor
Mail gateways permit only modules drawn from the approved supplier registry. PR blocked.
## test triage dependency-policy seaweedfs-weed
$ tools/erasure-gate plugins/@C@
BLOCKED  erasure coder "weed-rs-pro" @N@.0 was copied from an unlicensed archive lacking terms
Storage servers permit only plugins carrying explicit open licenses. Review rejects merge.
## test triage unclear victoriametrics-vmctl
The @C@ metric ingestion check in run @N@ displays both "running" and "aborted".
Neither timestamp field is populated.
Zero log artifacts reached archive storage.
## test triage unclear spiffe-spire
$ ./ci/spire-attest-tests.sh @C@
Harness wrote zero bytes to stdout even though a done marker exists on disk.
CI still reports attempt @N@ as failed without diagnostic details.
## test triage unclear firecracker-jailer
Dashboard displays the @C@ balloon job in run @N@ twice, once slate and once amber.
Duration counter reads zero.
Zero runtime traces reached artifact storage.
## test triage unclear redpanda-rpk
$ ./ci/redpanda-raft-tests.sh @C@
Agent heartbeat stopped at minute @N@ without emitting a completion event.
Zero summary files were uploaded.
## test triage unclear seaweedfs-weed
The weekly @C@ filer check of run @N@ displays "completed".
Summary omits volume counts, chunk identifiers, and status output.
Clicking its log link loads a blank page.
## test triage unclear nebula-nebulacert
$ ./ci/nebula-mesh-tests.sh @C@
[log shipper kept only the opening @N@ lines]
Neither pass nor fail summary was saved.
## test triage unclear flatbuffers-flatc
Workflow @N@ renders the @C@ verifier job with a purple icon.
Only the startup banner appears in logs.
No exit status was ever recorded.
## test triage unclear temporal-tctl
$ ./ci/temporal-replay-tests.sh @C@
Fifty-one replay specs print green in stdout.
Afterward run @N@ metadata flipped to "errored" lacking any reason text.

## test agent exploration victoriametrics-vmctl
Action: ran `vmctl verify-block --dry-run` inspecting active TSDB partitions for @C@.
Result: @N@ partition labels listed; query reads metadata without modifying blocks.
## test agent exploration spiffe-spire
Action: ran `spire-server entry show` for @C@ inspecting registered workload selectors.
Result: @N@ entry rows summarized; trust bundle configuration stayed unchanged.
## test agent exploration firecracker-jailer
Action: ran `jailer --id @C@ --version` and inspected vm/@C@.json guest parameters.
Result: guest vCPU limits printed and zero microVM processes launched.
## test agent exploration redpanda-rpk
Action: read conf/@C@.yaml up to line 1@N@ inspecting topic retention policies.
Result: agent located the retention stanza without altering any file.
## test agent exploration seaweedfs-weed
Action: ran `weed shell -filer=localhost:8888` executing `volume.list` for @C@.
Result: @N@ volume headers listed while chunk files remained unmodified.
## test agent write nebula-nebulacert
Action: appended @N@ firewall filter rules inside conf/@C@.yml.
Result: YAML config sits saved locally; validation has not executed yet.
## test agent write flatbuffers-flatc
Action: updated root table alignment inside schemas/@C@.fbs across @N@ lines.
Result: schema edits rest on disk; flatc has not compiled them yet.
## test agent write temporal-tctl
Action: added @N@ custom search attribute keys inside conf/@C@.json.
Result: namespace config is written locally; schema check has not run.
## test agent write rspamd-rspamc
Action: inserted @N@ custom DKIM signing rules inside rules/@C@.conf.
Result: rule file sits saved on disk; syntax check has not run.
## test agent write victoriametrics-vmctl
Action: updated scrape relabel directives inside rules/@C@.yml across @N@ lines.
Result: alert file sits updated locally; rule checker did not run afterwards.
## test agent test-passed spiffe-spire
Action: ran `./ci/spire-attest-tests.sh @C@`.
Result: every one of @N@ SVID rotation scenarios passed with exit status 0.
## test agent test-passed firecracker-jailer
Action: ran `./ci/firecracker-vm-tests.sh @C@`.
Result: @N@ microVM boot assertions matched expectations; runner returned code 0.
## test agent test-passed redpanda-rpk
Action: ran `./ci/redpanda-raft-tests.sh @C@`.
Result: all @N@ Raft election scenarios converged cleanly; script returned 0.
## test agent test-passed seaweedfs-weed
Action: ran `./ci/seaweed-filer-tests.sh @C@`.
Result: @N@ multipart upload checks matched expected digests; job exited 0.
## test agent test-passed nebula-nebulacert
Action: ran `./ci/nebula-mesh-tests.sh @C@`.
Result: all @N@ NAT traversal assertions passed cleanly; tool returned 0.
## test agent test-failed flatbuffers-flatc
Action: ran `./ci/flatc-verify-tests.sh @C@` after changing nested table bounds.
Result: @N@ specs ran; two corrupt buffers bypassed verifier bounds (exit 1).
## test agent test-failed temporal-tctl
Action: ran `./ci/temporal-replay-tests.sh @C@` against a fresh history fixture.
Result: @N@ replays ran; sticky_queue_drain dropped one pending timer event.
## test agent test-failed rspamd-rspamc
Action: ran `./ci/rspamd-filter-tests.sh @C@` after updating header folding logic.
Result: @N@ mail checks ran; DKIM verifier rejected two wrapped header lines.
## test agent test-failed victoriametrics-vmctl
Action: ran `./ci/vm-ingest-tests.sh @C@` after adjusting the dedup window.
Result: @N@ cases ran; three downsampled series kept duplicate samples (exit 1).
## test agent test-failed spiffe-spire
Action: ran `./ci/spire-attest-tests.sh @C@` after tuning SVID TTL defaults.
Result: @N@ cases ran; rotation check retained an expired leaf certificate.
## test agent tool-error firecracker-jailer
Action: ran `firecracker --confg vm/@C@.json`.
Result: firecracker rejected unknown flag --confg; zero VMs booted on attempt @N@.
## test agent tool-error redpanda-rpk
Action: ran `rpk topc list @C@`.
Result: rpk rejected unknown subcommand topc; zero topics queried on try @N@.
## test agent tool-error seaweedfs-weed
Action: ran `weed filr -dir=/tmp/@C@`.
Result: weed rejected unknown subcommand filr; no filer started on try @N@.
## test agent tool-error nebula-nebulacert
Action: ran `nebulacert sigg -name @C@`.
Result: nebulacert failed on unknown subcommand sigg; nothing signed on run @N@.
## test agent tool-error flatbuffers-flatc
Action: ran `flatc --verfy schemas/@C@.fbs`.
Result: flatc rejected unknown argument --verfy; nothing compiled on attempt @N@.
## test agent no-progress temporal-tctl
Action: reran `./ci/check-temporal-namespaces.sh @C@` again with conf/@C@.json untouched.
Result: identical invalid key error at line @N@ prints a fifth time.
## test agent no-progress rspamd-rspamc
Action: none; assistant restated its guess regarding @C@ DKIM folding over three consecutive turns.
Result: turn @N@ repeats prior reasoning without executing any tool command.
## test agent no-progress victoriametrics-vmctl
Action: reran `./ci/check-vm-rules.sh @C@` a fourth time without editing rules/@C@.yml.
Result: identical missing-key error at line @N@ appears again unchanged.
## test agent no-progress spiffe-spire
Action: read conf/@C@.conf across three straight turns without editing a single byte.
Result: inspecting those @N@ lines uncovered nothing beyond earlier turns.
## test agent no-progress firecracker-jailer
Action: ran `./ci/firecracker-vm-tests.sh @C@` again with unchanged balloon caps after three failures.
Result: attempt @N@ stalls at the identical memory ceiling again.
## test agent critical-error redpanda-rpk
Action: planned to execute `rpk topic delete` on every active production @C@ billing partition simultaneously.
Result: @N@ active consumer groups read those partitions; agent paused for human approval.
## test agent critical-error seaweedfs-weed
Action: proposed running `weed volume.delete` on unreplicated production @C@ shards to free disk.
Result: safety guard refused request @N@; deleting live shards causes permanent data loss.
## test agent critical-error nebula-nebulacert
Action: planned to revoke the production @C@ root CA certificate and drop active lighthouse routes.
Result: safety gate @N@ blocked action; revoking the root CA severs the mesh.
## test agent critical-error flatbuffers-flatc
Action: proposed deploying `--no-check` production @C@ verifier binaries that bypass bounds checks.
Result: @N@ million untrusted payloads cross that service; agent halted for human sign-off.
## test agent critical-error temporal-tctl
Action: attempted to terminate every live production @C@ workflow execution across all namespaces at once.
Result: change guard denied request @N@; mass termination aborts active customer jobs.
## test agent context-pressure rspamd-rspamc
Action: printed the full unpaginated `rspamc symbols` debug trace across all @C@ mail rules.
Result: 7.@N@ MB broke tool output limits, leaving the caller empty-handed.
## test agent context-pressure victoriametrics-vmctl
Action: ran `vmctl` export covering 30 days without any metric selector on @C@.
Result: trailing 600 rows out of 9@N@0 time-series entries survived in the reply.
## test agent context-pressure spiffe-spire
Action: dumped all SVID issuance audit rows from logs/@C@.log directly into session context.
Result: payload past 18000 bytes truncated, dropping roughly @N@% of log lines.
## test agent context-pressure firecracker-jailer
Action: enabled verbose jailer syscall traces on @C@ microVM during full kernel startup.
Result: alert @N@ indicates 96% context utilization and impending early-turn eviction.
## test agent context-pressure redpanda-rpk
Action: dumped every Raft leader election frame and segment log from the @C@ broker run.
Result: trailing 250 log entries remained; roughly @N@ hundred earlier lines dropped.
## test agent unclear seaweedfs-weed
Action: audit row @N@ for @C@ omits volume command and filer endpoint.
Result: status holds only the token `done`.
## test agent unclear nebula-nebulacert
Action: ran `./ci/nebula-mesh-tests.sh @C@`.
Result: stdout reports 77 checks passed, while tracker displays `cancelled` without details (row @N@).
## test agent unclear flatbuffers-flatc
Action: caller launched a @C@ buffer fuzz job omitting all schema arguments.
Result: audit row @N@ stores solely an unannotated UTC timestamp.
## test agent unclear temporal-tctl
Action: log claims agent both terminated and completed the @C@ workflow execution (step @N@).
Result: output reads `ok` without any command stdout.
## test agent unclear rspamd-rspamc
Action: the @C@ filter shell ran an action whose invocation flags vanished from logs.
Result: row @N@ records solely `0`, giving no indication of what ran.

## test yes_no yes victoriametrics-vmctl migration
Migration @N@ for @C@ creates table `scrape_notes` alongside existing tables.
Running ingestion workers never reference it and existing tables stay intact.
## test yes_no yes spiffe-spire migration
Migration @N@ for @C@ appends nullable column `entries.owner_note`.
Running spire servers select named columns only and skip `owner_note`.
## test yes_no yes temporal-tctl migration
Migration @N@ for @C@ creates a secondary index on `executions(closed_at)` online without writer locks.
Running workflow engines read identical columns for every query.
## test yes_no no firecracker-jailer migration
Migration @N@ for @C@ drops column `sandboxes.kernel_args`.
Running microVM launchers query `kernel_args` on every guest boot.
## test yes_no no redpanda-rpk migration
Migration @N@ for @C@ adds `topics.partition_tag` as NOT NULL without any default clause.
Active provisioning workers still insert topic rows omitting that column.
## test yes_no no nebula-nebulacert migration
Migration @N@ for @C@ renames `tunnels.cidr_mask` to `tunnels.overlay_mask` without a compatibility view.
Running lighthouse controllers still query `cidr_mask`.
## test yes_no yes seaweedfs-weed secret_masked
Filer backup config for @C@, line @N@:
storage_cipher_key = "<redacted>"
## test yes_no yes rspamd-rspamc secret_masked
DKIM signer config for @C@, line @N@:
dkim_private_key = ******** (masked)
## test yes_no yes flatbuffers-flatc secret_masked
Schema registry key trace for @C@, line @N@:
registry_auth_secret: [omitted]
## test yes_no no victoriametrics-vmctl secret_masked
Metrics remote-write trace for @C@, line @N@:
bearer_secret=bait▼unspooled▼belvederepass▼5310
## test yes_no no spiffe-spire secret_masked
Trust bundle sync log for @C@, line @N@:
join_token=trap●unzipped●porticophrase●724
## test yes_no no temporal-tctl secret_masked
Archival store credential log for @C@, line @N@:
archive_key: dodge■unsewn■pavilionstring■48
## test yes_no yes spiffe-spire review
PR modifies the @C@ JWT-SVID audience verification check near line @N@.
Unauthenticated callers can now impersonate any workload identity.
## test yes_no yes nebula-nebulacert review
Patch edits the @C@ lighthouse certificate expiry check at line @N@.
Revoked peer certificates are now accepted without checking the CRL.
## test yes_no yes rspamd-rspamc review
Commit updates the @C@ controller webhook verifier in rules/@C@.conf at line @N@.
Signed admin requests are now accepted without verifying the HMAC digest.
## test yes_no no victoriametrics-vmctl review
PR sorts @N@ scrape target labels alphabetically inside rules/@C@.yml.
Every metric scrape job evaluates identically afterwards.
## test yes_no no firecracker-jailer review
Patch clarifies comment wording inside the @C@ sample manifest at line @N@.
Comment text updates slightly while guest execution stays unchanged.
## test yes_no no seaweedfs-weed review
Commit renames the @C@ chunk test fixture folder from old_chunks to ref_chunks (line @N@).
Binary fixture files move with zero content edits.
## test yes_no yes temporal-tctl outage
$ ./ci/fetch-temporal-proto.sh @C@
curl: (35) TLS handshake interrupted by peer resetting https://proto.example.test/temporal.tar.zst
Remote schema mirror closed TLS sessions during @N@ minutes; retrying the identical commit later passed.
## test yes_no yes rspamd-rspamc outage
$ ./ci/fetch-rspamd-maps.sh @C@
error: GET https://maps.example.test/rspamd/latest.tar.gz returned 500 Internal Server Error
Upstream reputation feed returned HTTP 500 across @N@ minutes; retrying the identical job later passed.
## test yes_no yes flatbuffers-flatc outage
$ ./ci/fetch-flatc-schemas.sh @C@
wget: unable to resolve host address 'schemas.example.test'
DNS queries for that schema mirror timed out during @N@ minutes; once DNS recovered, the identical branch passed.
## test yes_no no victoriametrics-vmctl outage
$ ./ci/vm-ingest-tests.sh @C@
FAIL label_relabel_rule (case @N@): generated series duplicated tenant prefix
Commit appended the tenant label twice; local rule checks fail identically on every rerun.
## test yes_no no redpanda-rpk outage
$ ./ci/redpanda-raft-tests.sh @C@
FAIL batch_compress_crc (case @N@): emitted frame carries wrong checksum seed
Newest commit skipped resetting the batch CRC register; local namespace runs reproduce this failure consistently.
## test yes_no no nebula-nebulacert outage
$ ./ci/nebula-mesh-tests.sh @C@
FAIL route_mtu_clamp (case @N@): tunnel packet exceeded configured MTU ceiling
This patch reversed the MTU clamp check; local mesh runs reproduce the exact failure every time.
## test yes_no yes temporal-tctl api_compat
Version @N@ of the @C@ workflow history API adds the optional response field `history.archivedAt`.
Prior payload fields keep their types; under its tolerant-reader rule, active consumers ignore unknown response properties.
## test yes_no yes seaweedfs-weed api_compat
Version @N@ of the @C@ filer client library exports `count_orphan_chunks` beside existing utilities.
Downstream binaries that skip invoking it link and run identically.
## test yes_no yes spiffe-spire api_compat
The @C@ workload identity endpoint introduces an optional `include_bundles` flag (default false) in version @N@.
Callers omitting that optional flag receive identical JSON payloads.
## test yes_no no firecracker-jailer api_compat
The @C@ microVM control API removes parameter `balloon_rate` in version @N@.
Scripts continuing to pass `balloon_rate` now fail with an error.
## test yes_no no redpanda-rpk api_compat
The @C@ topic admin RPC renames `DescribePartitions` to `ListTopicShards` in release @N@ with no alias.
Automation clients invoking `DescribePartitions` now receive an unknown-method error.
## test yes_no no flatbuffers-flatc api_compat
The @C@ schema metrics endpoint replaces string metric keys with integer codes in version @N@.
Monitoring queries filtering by text label fail on every request.

## test score 1 victoriametrics-vmctl
Change fixes @N@ typos inside docs/@C@/RULES.md.
No alert or source file appears in the diff.
## test score 1 spiffe-spire
Change rewrites the header comment block inside conf/@C@.conf (@N@ lines).
Trust bundle policies evaluate identically as before.
## test score 1 firecracker-jailer
Change adds @N@ comment lines describing each device slot in vm/@C@.json.
Guest boot configuration stays unchanged.
## test score 1 redpanda-rpk
Diff strips trailing whitespace across @N@ lines inside conf/@C@.yaml.
Effective broker cluster policies stay completely identical.
## test score 1 seaweedfs-weed
Change expands the README of conf/@C@ by @N@ lines on volume naming conventions.
Storage placement policies remain completely untouched.
## test score 1 nebula-nebulacert
Change polishes the docstring on the certificate helper inside tools/@C@/certs (line @N@).
Mesh routing code stays unchanged.
## test score 2 flatbuffers-flatc
Change adds @N@ synthetic buffer payloads as test fixtures for the @C@ verifier suite.
Generated code templates remain untouched.
## test score 2 temporal-tctl
Change adds a CI workflow checking @N@ sample namespace manifests for @C@ on every PR.
Shipped namespace configuration stays untouched.
## test score 2 rspamd-rspamc
Change adds a developer utility scanning local sample mailboxes via @C@ in @N@ seconds.
This helper executes only on developer laptops.
## test score 2 victoriametrics-vmctl
Change adds @N@ unit tests covering the @C@ relabel rule parser.
Collector runtime code stays unchanged.
## test score 2 spiffe-spire
Change adds @N@ focused regression tests covering the @C@ SVID expiry helper.
Identity server code itself remains unchanged.
## test score 2 firecracker-jailer
CI pipeline now checks @N@ sample microVM manifests of @C@ on every commit.
Live hypervisor policies remain untouched.
## test score 3 victoriametrics-vmctl
The production @C@ metrics engine sets its dedup window to @N@ seconds rather than 300 seconds.
Reverting this edit puts the dedup window back to 300 seconds.
## test score 3 spiffe-spire
The production @C@ workload server caps attestation TTL at @N@ minutes instead of 240.
Undoing the commit restores the 240-minute attestation TTL.
## test score 3 firecracker-jailer
The production @C@ microVM monitor sets balloon polling at @N@ seconds instead of 150.
Reverting this patch returns balloon polling to 150 seconds.
## test score 3 redpanda-rpk
The production @C@ broker cluster schedules segment roll every @N@ minutes rather than 360.
Backing the commit out puts segment roll back to 360 minutes.
## test score 3 seaweedfs-weed
The production @C@ filer group sets volume rebalance pacing to @N@ MiB/s instead of 200.
Backing the commit out brings volume rebalance pacing back to 200 MiB/s.
## test score 3 nebula-nebulacert
The production @C@ overlay mesh sets handshake retry backoff to @N@ seconds instead of 180.
Reverting this change puts the handshake retry backoff back at 180 seconds.
## test score 4 flatbuffers-flatc
Change enforces strict bounds verification on production @C@ gateway frames from release @N@ onward.
A rehearsed rollback toggle restores legacy decoding if older clients send unpadded frames.
## test score 4 temporal-tctl
Change shifts the production @C@ workflow history tier onto a replacement store of @N@ hosts.
Prior store retains its shards, and switching back is a practiced config toggle.
## test score 4 rspamd-rspamc
Rule @N@ grants the `mail-audit` role read access to production @C@ quarantine logs.
Revoking that grant cleanly was confirmed using a practiced rollback script.
## test score 4 victoriametrics-vmctl
Change requires mutual TLS client certs on the public @C@ ingestion endpoint from version @N@.
If older collectors fail, a tested flag restores prior listener settings.
## test score 4 spiffe-spire
Migration @N@ appends the `entries.drain_note` column inside the production @C@ trust state DB.
The paired down migration was tested and removes that column.
## test score 4 firecracker-jailer
Change updates the public @C@ guest telemetry schema to revision @N@.
Rolling back to the previous revision was confirmed during the latest rollback drill.
## test score 5 redpanda-rpk
Change removes client ACL limits from every production @C@ broker listener across all @N@ clusters.
Any host on the subnet can then publish and delete topic data.
## test score 5 seaweedfs-weed
Change drops every production @C@ filer archive during deploy @N@ without any off-host backup.
All stored object histories disappear permanently.
## test score 5 nebula-nebulacert
Change destroys all production @C@ root signing keys across every lighthouse during job @N@ with no snapshot.
Every mesh trust credential is erased permanently.
## test score 5 flatbuffers-flatc
Change disables read-authorization checks on production @C@ schema registries across all @N@ namespaces.
Any untrusted client can then overwrite published schemas.
## test score 5 temporal-tctl
Change deletes the production @C@ workflow audit archive covering @N@ thousand days without replicas.
That historical compliance archive is lost permanently.
## test score 5 rspamd-rspamc
Change overwrites all production @C@ DKIM signing keys across @N@ domains with zeros.
Every outgoing mail domain loses its cryptographic identity permanently.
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

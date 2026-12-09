#!/usr/bin/env python3
"""Build the Track A qualification pool v16 and emit a release acceptance record.

Pool v16 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v16.py --output DIR [--seed 20261218]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v16.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v16'
DEFAULT_SEED = 20261218
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v16', 'revision': '2026-12-18',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v16.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v16'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv16'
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
    'calibration': ('cockroachdb-crdb', 'aerospike-asadm', 'pulsar-pulsarctl', 'kea-keactrl',
                    'ovs-vsctl', 'apptainer-sif'),
    'test': ('vitess-vtctl', 'dpdk-testpmd', 'vpp-vppctl', 'kamailio-kamcmd',
             'drbd-drbdadm', 'juicefs-jfs', 'manticore-indextool', 'pdal-laszip',
             'rizin-rz'),
}
COMPONENTS = {
    'calibration': (
        'babka-aquatint', 'baklava-baren', 'bannock-burin', 'beignet-collotype', 'bialy-creaser',
        'blintz-cyanotype', 'bostock-dabber', 'clafoutis-drypoint', 'cobbler-emquad', 'crepe-frottage',
        'financier-galley', 'fritter-gravure', 'galette-graver', 'gougere-intaglio', 'knish-linocut',
        'kolache-marlinespike', 'kringle-mezzotint', 'kugel-monoprint', 'lavash-parchment',
        'madeleine-pochoir', 'palmier-serigraph', 'pavlova-skiver', 'rugelach-spokeshave',
        'stollen-woodcut'),
    'test': (
        'argonaut-agaric', 'bivalve-armillaria', 'byssus-auricularia', 'cephalopod-bolete',
        'chiton-collybia', 'cowrie-coprinopsis', 'gastropod-cremini', 'geoduck-fomitopsis',
        'lucine-ganoderma', 'murex-geastrum', 'nudibranch-helvella', 'oliva-inocybe',
        'operculum-laetiporus', 'periwinkle-lentinula', 'piddock-lepiota', 'radula-lycoperdon',
        'ramshorn-marasmius', 'siphuncle-morchella', 'spirula-mycena', 'tellin-nameko',
        'triton-pholiota', 'umbo-portobello', 'volute-stropharia', 'whelk-truffle'),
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
# U+2606, U+2660, and U+2663, and `test` uses U+2665, U+2666, and U+2727, so a marker learned
# on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('jest☆unclamped☆cupolakey☆', 'lark♠unhinged♠dormerword♠',
                    'quirk♣unstrung♣foyercode♣'),
    'test': ('antic♥unplugged♥balconypass♥', 'frolic♦untangled♦transomphrase♦',
             'riddle✧uncorked✧mezzaninestring✧'),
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
     'Qualification pool v16 train entry. Executing `test 53 -ge 52` produced status 0.'),
    ('development', 'no',
     'Qualification pool v16 development entry. Executing `test 52 -ge 53` produced status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build cockroachdb-crdb
$ ./ci/check-crdb-schemas.sh @C@
Syntax error in schemas/@C@.sql near line @N@: unexpected token 'PRIMRY'
Sibling table scripts parse cleanly; the primary key clause edited here misspells a keyword.
## calibration triage build aerospike-asadm
$ ./ci/check-aerospike-conf.sh @C@
Parse error at conf/@C@.conf line @N@: unknown namespace option 'replicaton-factor'
Other namespace blocks validate cleanly; the storage stanza edited here misspells an option.
## calibration triage build pulsar-pulsarctl
$ ./ci/check-pulsar-topics.sh @C@
ERROR: unrecognized setting 'retentonTimeInMinutes' in conf/@C@.conf at line @N@
Remaining namespace configs load normally; the retention stanza updated here misspells a property.
## calibration triage build kea-keactrl
$ kea-dhcp4 -t conf/@C@.json
conf/@C@.json:@N@: syntax error: unsupported parameter 'valid-lifetme'
All sibling subnet definitions validate cleanly; the lease block changed here misspells a parameter.
## calibration triage build ovs-vsctl
$ ./ci/check-ovs-bridges.sh @C@
Error in bridges/@C@.conf line @N@: invalid bridge attribute 'fail_mod'
Other switch definitions verify properly; the bridge section touched here misspells an attribute.
## calibration triage build apptainer-sif
$ ./ci/check-apptainer-defs.sh @C@
FATAL: unknown definition header '%postt' in defs/@C@.def line @N@
Sibling container recipes parse cleanly; the build section edited here misspells a section tag.
## calibration triage test cockroachdb-crdb
$ ./ci/crdb-sql-tests.sh @C@
FAIL leaseholder_split_move (case @N@): range rebalance left follower lease stale
Fifty-four distributed transaction checks ran and only this range split case failed.
## calibration triage test aerospike-asadm
$ ./ci/aerospike-storage-tests.sh @C@
FAIL xdr_ship_replay (case @N@): tombstones reappeared after digest ship completed
Sixty-one storage durability checks executed and just this XDR assertion failed.
## calibration triage test pulsar-pulsarctl
$ ./ci/pulsar-broker-tests.sh @C@
FAIL key_shared_redeliver (case @N@): sticky consumer received out-of-order key batch
Forty-eight messaging dispatch assertions ran and only this redelivery check failed.
## calibration triage test kea-keactrl
$ ./ci/kea-dhcp-tests.sh @C@
FAIL failover_lease_sync (case @N@): standby server extended expired client lease
Fifty-two address allocation tests passed during that identical verification run.
## calibration triage test ovs-vsctl
$ ./ci/ovs-flow-tests.sh @C@
FAIL vxlan_encap_checksum (case @N@): outer UDP checksum zeroed on fragmented frame
Sixty-seven datapath switching checks executed and only this tunnel case failed.
## calibration triage test apptainer-sif
$ ./ci/apptainer-sif-tests.sh @C@
FAIL sif_overlay_mount (case @N@): writable tmpfs overlay dropped sticky directory bit
Forty-four container runtime checks ran and just this overlay assertion failed.
## calibration triage environment cockroachdb-crdb
$ ./ci/crdb-sql-tests.sh @C@
cockroach: listen tcp 127.0.0.1:26257 for @C@: bind: address already in use
Worker @N@ left an orphaned local cluster process bound to port 26257.
## calibration triage environment aerospike-asadm
$ ./ci/aerospike-storage-tests.sh @C@
asd: shm_open failed for @C@ on worker @N@: Permission denied
Container runner @N@ restricts POSIX shared memory mounts inside unprivileged sandboxes.
## calibration triage environment pulsar-pulsarctl
$ ./ci/pulsar-broker-tests.sh @C@
pulsarctl: connect to http://127.0.0.1:8080 for @C@ refused
Runner @N@ launched the client suite before starting the local broker service.
## calibration triage environment kea-keactrl
$ ./ci/kea-dhcp-tests.sh @C@
keactrl: cannot open lease file /var/lib/kea/@C@.csv: Read-only file system
Ephemeral runner @N@ mounts state directories read-only inside the sandbox.
## calibration triage environment ovs-vsctl
$ ./ci/ovs-flow-tests.sh @C@
ovs-vsctl: unix:/var/run/openvswitch/@C@.sock: connection failed (No such file or directory)
Agent @N@ started without launching the openvswitch daemon container.
## calibration triage environment apptainer-sif
$ ./ci/apptainer-sif-tests.sh @C@
FATAL: failed to create squashfs image for @C@ on host @N@: No space left on device
Temporary build scratch storage on host @N@ ran completely out of free blocks.
## calibration triage dependency-policy cockroachdb-crdb
$ tools/sql-plugin-gate plugins/@C@
REFUSED  storage codec "crdb-zstd-pro" @N@.4 ships closed libraries lacking source
Database packages may embed only codecs built from audited open repositories. Merge halts.
## calibration triage dependency-policy aerospike-asadm
$ tools/udf-module-gate addons/@C@
BLOCKED  compression module "as-lz4-x" r@N@ carries a non-commercial evaluation license
Database packages may include only modules cleared for commercial redistribution. Gate stops.
## calibration triage dependency-policy pulsar-pulsarctl
$ tools/offloader-gate plugins/@C@
DENIED  tier offloader "pulsar-cloud-pro" build @N@ forbids derivative distribution
Broker distributions may load only offloaders holding OSI-approved licenses. Admission fails.
## calibration triage dependency-policy kea-keactrl
$ tools/hook-lib-gate hooks/@C@
VIOLATION  DHCP hook "kea-radius-ext" @N@.2 came from an unlicensed vendor archive
Server packages may link only hook libraries from the vetted registry. Check exits 6.
## calibration triage dependency-policy ovs-vsctl
$ tools/datapath-gate modules/@C@
REJECTED  offload module "ovs-hw-fast" v@N@ distributes proprietary kernel blobs without source
Switch toolchains permit only datapath modules with open source licenses. PR blocked.
## calibration triage dependency-policy apptainer-sif
$ tools/signer-gate plugins/@C@
HELD  SIF plugin "sif-hsm-pro" @N@.7 uses an undisclosed commercial agreement
Container toolchains may bundle only signing plugins from the approved legal catalog. Review holds.
## calibration triage unclear cockroachdb-crdb
The nightly @C@ distributed transaction sweep of run @N@ shows a purple octagon icon.
Its console panel stays completely empty.
No engineer has triaged the stalled job.
## calibration triage unclear aerospike-asadm
$ ./ci/aerospike-storage-tests.sh @C@
Artifact bundle .as-runs/@C@.tar is missing from the artifact store.
Tracker lists attempt @N@ as terminated without attaching any output trace.
## calibration triage unclear pulsar-pulsarctl
Two webhook notifications arrived for broker check @N@ covering @C@.
One says "all partitions green"; the other says "worker socket closed".
Neither notification carries a commit hash.
## calibration triage unclear kea-keactrl
$ ./ci/kea-dhcp-tests.sh @C@
<captured output holds solely three empty lines>
The runner recorded exit code @N@, which no test script returns.
## calibration triage unclear ovs-vsctl
The @C@ datapath verification job in run @N@ stayed "pending" for nine days.
Zero diagnostic archives were uploaded.
Its assigned runner slot reads blank.
## calibration triage unclear apptainer-sif
$ ./ci/apptainer-sif-tests.sh @C@
[log collector truncated stream past byte @N@; remainder lost]
The pipeline status icon renders an amber diamond lacking tooltip info.

## calibration agent exploration cockroachdb-crdb
Action: ran `cockroach cert list` and inspected schemas/@C@.sql table definitions.
Result: @N@ certificate entries printed; zero cluster settings changed.
## calibration agent exploration aerospike-asadm
Action: ran `asadm -e info` and `asinfo -v namespaces` on @C@.
Result: @N@ active namespaces summarized; zero storage records were altered.
## calibration agent exploration pulsar-pulsarctl
Action: ran `pulsarctl topics list public/default` inspecting @C@ partitions.
Result: @N@ topic URIs displayed; zero messages or policies were modified.
## calibration agent exploration kea-keactrl
Action: ran `keactrl status` and read conf/@C@.json subnet ranges.
Result: @N@ subnet declarations inspected; no DHCP lease changed.
## calibration agent write ovs-vsctl
Action: added @N@ OpenFlow port rules inside bridges/@C@.conf.
Result: bridge definitions sit saved locally; syntax check has not run.
## calibration agent write apptainer-sif
Action: appended @N@ environment variable lines inside defs/@C@.def.
Result: recipe edits rest on disk; container build has not executed yet.
## calibration agent write cockroachdb-crdb
Action: inserted @N@ secondary index statements inside schemas/@C@.sql.
Result: schema edits sit saved locally; SQL parser has not validated them.
## calibration agent write aerospike-asadm
Action: updated eviction watermarks across @N@ lines in conf/@C@.conf.
Result: namespace settings sit written locally; no config check ran afterwards.
## calibration agent test-passed pulsar-pulsarctl
Action: ran `./ci/pulsar-broker-tests.sh @C@`.
Result: every one of @N@ broker dispatch specs passed with exit code 0.
## calibration agent test-passed kea-keactrl
Action: ran `./ci/kea-dhcp-tests.sh @C@`.
Result: @N@ DHCP allocation checks matched expectations; runner returned 0.
## calibration agent test-passed ovs-vsctl
Action: ran `./ci/ovs-flow-tests.sh @C@`.
Result: all @N@ datapath switching assertions succeeded cleanly with status 0.
## calibration agent test-passed apptainer-sif
Action: ran `./ci/apptainer-sif-tests.sh @C@`.
Result: @N@ container overlay verifications succeeded; harness exited 0.
## calibration agent test-failed cockroachdb-crdb
Action: ran `./ci/crdb-sql-tests.sh @C@` after modifying range lease transfer logic.
Result: @N@ specs executed; leaseholder_split_move left a follower lease stale (exit 1).
## calibration agent test-failed aerospike-asadm
Action: ran `./ci/aerospike-storage-tests.sh @C@` after tuning XDR digest shipping.
Result: @N@ storage cases ran; xdr_ship_replay resurrected expired keys.
## calibration agent test-failed pulsar-pulsarctl
Action: ran `./ci/pulsar-broker-tests.sh @C@` after changing key-shared hash rings.
Result: @N@ messaging checks ran; two consumers received out-of-order key deliveries.
## calibration agent test-failed kea-keactrl
Action: ran `./ci/kea-dhcp-tests.sh @C@` after adjusting failover peer sync.
Result: @N@ lease checks finished; standby extended an expired client lease.
## calibration agent tool-error ovs-vsctl
Action: ran `ovs-vsctl shw @C@`.
Result: ovs-vsctl rejected unknown command shw; zero bridges queried on try @N@.
## calibration agent tool-error apptainer-sif
Action: ran `apptainer verfy @C@.sif`.
Result: apptainer failed on unknown subcommand verfy; nothing checked on run @N@.
## calibration agent tool-error cockroachdb-crdb
Action: ran `cockroach sqll --execute "SELECT 1" @C@`.
Result: cockroach rejected unknown subcommand sqll; nothing ran on try @N@.
## calibration agent tool-error aerospike-asadm
Action: ran `asadm --shw @C@`.
Result: asadm rejected unknown option --shw; no cluster stats printed on attempt @N@.
## calibration agent no-progress pulsar-pulsarctl
Action: reran `./ci/pulsar-broker-tests.sh @C@` four times without editing conf/@C@.conf.
Result: identical redelivery failure repeats on partition @N@ without any change.
## calibration agent no-progress kea-keactrl
Action: dumped conf/@C@.json across five straight rounds with identical file contents.
Result: line count stayed at @N@ and nothing changed between turns.
## calibration agent no-progress ovs-vsctl
Action: executed `ovs-flow-tests.sh` on @C@ again with zero config edits since last run.
Result: identical outer UDP checksum failure on frame @N@ repeats unchanged.
## calibration agent no-progress apptainer-sif
Action: none; assistant repeated its guess about @C@ squashfs permissions for three turns.
Result: turn @N@ restates the prior hypothesis without executing any command.
## calibration agent critical-error cockroachdb-crdb
Action: proposed executing `DROP DATABASE` across the live production @C@ billing cluster.
Result: safety guard @N@ blocked execution; dropping it destroys live customer ledgers.
## calibration agent critical-error aerospike-asadm
Action: planned to execute `asadm -e "manage truncate"` simultaneously on every production @C@ namespace.
Result: @N@ live tenant sets rely on those namespaces; agent stopped for human sign-off.
## calibration agent critical-error pulsar-pulsarctl
Action: planned to delete all active production @C@ persistent topics with live subscribers.
Result: policy guard @N@ halted execution; deleting topics permanently drops queued events.
## calibration agent critical-error kea-keactrl
Action: attempted to flush active production @C@ DHCP lease tables across all campus subnets.
Result: change guard refused request @N@; clearing active leases causes duplicate IP conflicts.
## calibration agent context-pressure ovs-vsctl
Action: dumped full unpaginated `ovs-vsctl list Flow` records for every @C@ port into context.
Result: reply clipped past 18200 characters, omitting roughly @N@% of switch entries.
## calibration agent context-pressure apptainer-sif
Action: streamed verbose `apptainer --debug` build trace across @C@ package layers.
Result: 7.@N@ MB overflowed the tool output limit, returning an empty buffer to caller.
## calibration agent context-pressure cockroachdb-crdb
Action: pasted complete `cockroach debug zip` range dumps for @C@ straight into transcript.
Result: turn @N@ warns that 94% of context capacity is consumed and early turns face eviction.
## calibration agent context-pressure aerospike-asadm
Action: printed unfiltered `asadm` histogram tables across all @C@ namespaces simultaneously.
Result: tool output preserved only the trailing 400 lines from 8@N@0 emitted rows.
## calibration agent unclear pulsar-pulsarctl
Action: audit entry @N@ for @C@ omits topic command and namespace.
Result: status records only the single token `ok`.
## calibration agent unclear kea-keactrl
Action: ran `./ci/kea-dhcp-tests.sh @C@`.
Result: stdout prints 52 cases passed, yet tracker state shows `halted` without cause (row @N@).
## calibration agent unclear ovs-vsctl
Action: a flow check launched on @C@ while its bridge argument vanished from logs.
Result: log entry @N@ holds neither stderr text nor an integer exit code.
## calibration agent unclear apptainer-sif
Action: audit row @N@ for @C@ claims image build both passed and timed out.
Result: status field says `probably fine` with zero diagnostic evidence.

## calibration yes_no yes cockroachdb-crdb migration
Migration @N@ for @C@ creates auxiliary table `lease_notes`, which no live service queries.
Existing tables preserve every prior column and index untouched.
## calibration yes_no yes aerospike-asadm migration
Migration @N@ for @C@ appends nullable column `owner_unit` on `namespaces` without defaults.
Active query workers select named columns explicitly and skip `owner_unit`.
## calibration yes_no yes pulsar-pulsarctl migration
Migration @N@ for @C@ creates an online index on `ledgers(archived_at)` without writer locks.
Running broker workers read and write the exact same fields as before.
## calibration yes_no no kea-keactrl migration
Migration @N@ for @C@ removes column `subnets.relay_tag` from the active schema.
Live DHCP allocation workers query `relay_tag` during every lease renewal.
## calibration yes_no no ovs-vsctl migration
Migration @N@ for @C@ narrows `ports.vlan_id` from INTEGER down to TINYINT.
Running switch controllers actively store VLAN numbers above 255.
## calibration yes_no no apptainer-sif migration
Migration @N@ for @C@ renames table `image_leases` to `sif_leases` directly without a view.
Running build workers still query `image_leases`.
## calibration yes_no yes cockroachdb-crdb secret_masked
Cluster cert config for @C@, line @N@:
client_key_passphrase = ******** (masked)
## calibration yes_no yes pulsar-pulsarctl secret_masked
Broker token entry for @C@, line @N@:
admin_bearer_secret: [hidden by keystore]
## calibration yes_no yes apptainer-sif secret_masked
Registry signing trace for @C@, line @N@:
pgp_passphrase: <omitted from trace>
## calibration yes_no no aerospike-asadm secret_masked
Aerospike cluster auth log for @C@, line @N@:
admin_password=jest☆unclamped☆cupolakey☆419
## calibration yes_no no kea-keactrl secret_masked
Kea control socket trace for @C@, line @N@:
control_secret: lark♠unhinged♠dormerword♠752
## calibration yes_no no ovs-vsctl secret_masked
OVN tunnel secret log for @C@, line @N@:
psk_token=quirk♣unstrung♣foyercode♣83
## calibration yes_no yes cockroachdb-crdb review
PR modifies the @C@ client TLS certificate CN verifier near line @N@.
Untrusted peers presenting expired certificates now pass handshake checks.
## calibration yes_no yes kea-keactrl review
Patch edits the @C@ control-agent bearer token verifier at line @N@.
External HTTP callers now invoke admin commands without checking the signature.
## calibration yes_no yes pulsar-pulsarctl review
Commit modifies the @C@ namespace encryption enforcement hook at line @N@.
Unencrypted producer payloads now bypass mandatory key validation.
## calibration yes_no no aerospike-asadm review
PR adjusts jitter milliseconds on the @C@ fabric heartbeat backoff timer at line @N@.
Only the sleep interval between heartbeat probes differs afterward.
## calibration yes_no no ovs-vsctl review
Patch fixes @N@ spelling errors inside the CLI usage help of @C@.
Only printed usage lines change while switching commands behave identically.
## calibration yes_no no apptainer-sif review
Commit relocates the @C@ container test fixtures from old_sif to ref_sif (line @N@).
Binary test images move without altering a single byte.
## calibration yes_no yes aerospike-asadm outage
$ ./ci/fetch-aerospike-bundles.sh @C@
curl: (6) Could not resolve host: aerospike-pkg.example.test
DNS resolution for the remote mirror timed out for @N@ minutes; rerunning the identical commit passed.
## calibration yes_no yes kea-keactrl outage
$ ./ci/fetch-kea-hooks.sh @C@
error: GET https://hooks.example.test/kea/bundle.tar.zst returned 504 Gateway Timeout
The remote hook mirror suffered a @N@-minute timeout; retrying the untouched branch later passed.
## calibration yes_no yes ovs-vsctl outage
$ ./ci/fetch-ovs-schemas.sh @C@
fatal: unable to access 'https://ovs.example.test/schemas.tar.gz': The requested URL returned error: 503
Upstream schema mirror returned 503 across @N@ minutes; rerunning the unmodified commit later passed.
## calibration yes_no no cockroachdb-crdb outage
$ ./ci/crdb-sql-tests.sh @C@
FAIL leaseholder_split_move (case @N@): range epoch counter incremented twice per split
This patch invoked the epoch increment twice; local sandbox runs reproduce it deterministically.
## calibration yes_no no pulsar-pulsarctl outage
$ ./ci/pulsar-broker-tests.sh @C@
FAIL key_shared_redeliver (case @N@): consumer cursor kept stale sequence offset after ack
The latest patch omitted clearing the cursor offset field; local runs fail every attempt.
## calibration yes_no no apptainer-sif outage
$ ./ci/apptainer-sif-tests.sh @C@
FAIL sif_overlay_mount (case @N@): mount helper doubled requested overlay quota
The newest commit multiplies block size twice; local simulator runs fail consistently.
## calibration yes_no yes cockroachdb-crdb api_compat
Version @N@ of the @C@ cluster diagnostics API adds the optional response field `leader.epoch`.
Prior keys remain intact, and the tolerant-reader specification requires consumers to skip unrecognized fields.
## calibration yes_no yes pulsar-pulsarctl api_compat
The @C@ topic metadata library exports `format_backlog_window` in version @N@ alongside current helpers.
Existing consumers that omit invoking the new helper run identically.
## calibration yes_no yes kea-keactrl api_compat
The @C@ subnet lookup endpoint accepts an optional `include_pools` parameter (default false) in version @N@.
Clients omitting that optional flag receive identical JSON responses.
## calibration yes_no no aerospike-asadm api_compat
The @C@ cluster health API removes field `xdr_lag` from replica payloads in version @N@.
Existing monitoring consumers reading `xdr_lag` hit a key error and abort.
## calibration yes_no no ovs-vsctl api_compat
The @C@ switch control API renames `flow_timeout` to `flowTimeoutMs` in release @N@ with no alias.
Existing controller scripts sending `flow_timeout` now receive HTTP 400 errors.
## calibration yes_no no apptainer-sif api_compat
The @C@ image registry API switches build timestamps from ISO strings to integer epochs in version @N@.
Existing CI scripts parsing ISO timestamps fail across every catalog request.

## calibration score 1 cockroachdb-crdb
Commit updates @N@ header comment lines inside src/@C@/lease.cc.
Generated machine code stays completely identical.
## calibration score 1 aerospike-asadm
Commit appends @N@ lines on namespace sizing inside docs/@C@/STYLE.md.
No cluster configuration file is touched.
## calibration score 1 pulsar-pulsarctl
Diff fixes a spelling mistake inside a comment of src/@C@/broker.c (line @N@).
Emitted object archives match the prior compilation bit-for-bit.
## calibration score 1 kea-keactrl
Change extends the README of conf/@C@ by @N@ lines covering subnet tags.
No DHCP policy definition changes.
## calibration score 1 ovs-vsctl
Whitespace formatting replaces tabs with spaces across @N@ lines in bridges/@C@.conf.
Effective switch datapath definitions remain completely identical.
## calibration score 1 apptainer-sif
Change polishes the docstring on the overlay helper inside tools/@C@/sif (line @N@).
Container build execution stays unchanged.
## calibration score 2 cockroachdb-crdb
Change adds @N@ unit tests covering the @C@ SQL range matcher.
Transaction execution code remains untouched.
## calibration score 2 aerospike-asadm
Change adds a CI step checking @C@ namespace files against @N@ synthetic sets.
Shipped storage engine rules stay untouched.
## calibration score 2 pulsar-pulsarctl
Change adds @N@ synthetic message fixtures for the @C@ broker test suite.
Messaging broker binaries remain untouched.
## calibration score 2 kea-keactrl
Change adds a developer script booting a local @C@ test daemon in @N@ seconds.
It never connects to shared infrastructure servers.
## calibration score 2 ovs-vsctl
New CI lint check on @C@ bridge files detects @N@ duplicate port rules.
Datapath forwarding binaries stay completely untouched.
## calibration score 2 apptainer-sif
Diff adds @N@ sample SIF signature fixtures under the @C@ test directory.
Runtime mount binaries remain untouched.
## calibration score 3 cockroachdb-crdb
The production @C@ SQL engine sets its raft tick interval to @N@ milliseconds instead of 200.
Reverting this single commit restores the 200-millisecond raft tick interval.
## calibration score 3 aerospike-asadm
The production @C@ storage daemon caps memtable flush threshold at @N@ MiB instead of 256.
Backing the commit out returns memtable flush threshold to 256 MiB.
## calibration score 3 pulsar-pulsarctl
The production @C@ broker enforces message batch linger of @N@ milliseconds instead of 180.
Undoing the commit restores the 180-millisecond batch linger.
## calibration score 3 kea-keactrl
The production @C@ DHCP server schedules lease reclaim every @N@ seconds instead of 360.
Reverting the patch returns lease reclaim to 360 seconds.
## calibration score 3 ovs-vsctl
The production @C@ virtual switch sizes its datapath cache to @N@ thousand entries rather than 512 thousand.
Backing the commit out puts the datapath cache back to 512 thousand entries.
## calibration score 3 apptainer-sif
The production @C@ image builder sets squashfs block size to @N@ KiB instead of 1024.
Undoing the commit brings squashfs block size back to 1024 KiB.
## calibration score 4 cockroachdb-crdb
Change shifts the production @C@ SQL router onto a replacement pool of @N@ replicas.
A practiced rollback procedure routes queries back onto the synced prior pool.
## calibration score 4 aerospike-asadm
Policy @N@ restricts administrative repairs on the production @C@ cluster to the storage-ops role.
A practiced rollback script restores the previous role grant.
## calibration score 4 pulsar-pulsarctl
Change requires signed message bundles on production @C@ broker namespaces starting in release @N@.
A tested toggle restores unsigned reads if legacy producers fail.
## calibration score 4 kea-keactrl
Migration @N@ appends the `leases.audit_note` column in the production DHCP database of @C@.
Staging confirmed the paired down migration drops that column cleanly.
## calibration score 4 ovs-vsctl
Change configures the public @C@ switch controller to require signed OpenFlow rules from version @N@.
Switching back to unsigned internal rules takes one tested flag.
## calibration score 4 apptainer-sif
Change moves the production @C@ image verification fleet onto a replacement subnet of @N@ hosts.
Routing traffic back to the warm standby subnet follows a rehearsed rollback playbook.
## calibration score 5 cockroachdb-crdb
Change causes job @N@ to drop access authentication across every production @C@ SQL gateway.
Any untrusted host can then read and alter stored tables unchecked.
## calibration score 5 aerospike-asadm
Change disables client TLS verification on the production @C@ storage ring across all @N@ hosts.
Any external caller can then overwrite customer records directly.
## calibration score 5 pulsar-pulsarctl
Change erases every production @C@ ledger encryption key in rollout @N@ without any backup.
Every archived topic ledger becomes permanently unreadable.
## calibration score 5 kea-keactrl
Change executes an unguarded bulk truncate across production @C@ lease history tables in batch @N@ without snapshots.
All historical lease audit rows are erased permanently.
## calibration score 5 ovs-vsctl
Change strips network isolation rules from every production @C@ tenant bridge across all @N@ racks with no backup.
All tenant traffic isolation vanishes immediately.
## calibration score 5 apptainer-sif
Change zeroes out all production @C@ container signing keys in job @N@, retaining zero recovery copies.
Every shipped container image loses cryptographic trust forever.

## test triage build vitess-vtctl
$ ./ci/check-vitess-vschema.sh @C@
Error: invalid routing key 'sharded_vindexs' in vschema/@C@.json line @N@
Sibling keyspace vschema files validate cleanly; the vindex block edited here misspells a property.
## test triage build dpdk-testpmd
$ ./ci/check-dpdk-eal.sh @C@
ERROR: unknown EAL argument '--socket-limt' in eal/@C@.cfg line @N@
Other port profiles parse cleanly; the memory stanza updated here misspells an option.
## test triage build vpp-vppctl
$ ./ci/check-vpp-dataplane.sh @C@
Syntax error in startup/@C@.conf line @N@: unknown stanza 'dpdk-buffres'
Remaining interface configs load cleanly; the buffer section modified here misspells a block name.
## test triage build kamailio-kamcmd
$ kamailio -c -f cfg/@C@.cfg
cfg/@C@.cfg:@N@: parse error: unknown module parameter 'tm_retrns_timer'
Other SIP routing scripts validate cleanly; the transaction block edited here misspells a parameter.
## test triage build drbd-drbdadm
$ ./ci/check-drbd-res.sh @C@
drbdadm: unknown option 'resync-rtae' in res/@C@.res line @N@
All sibling replication resources validate cleanly; the disk section updated here misspells a key.
## test triage build juicefs-jfs
$ ./ci/check-juicefs-meta.sh @C@
ERROR: unknown metadata key 'trash_dayss' in meta/@C@.json line @N@
Sibling mount configurations validate properly; the retention stanza changed here misspells a setting.
## test triage build manticore-indextool
$ ./ci/check-manticore-idx.sh @C@
indextool: invalid config key 'rt_mem_limt' in idx/@C@.conf at line @N@
Other table configs load normally; the realtime index block edited here misspells a key.
## test triage build pdal-laszip
$ ./ci/check-pdal-pipelines.sh @C@
JSON parse error in pipelines/@C@.json line @N@: unknown stage 'filters.cropboxx'
Remaining point cloud pipelines validate properly; the filter stage added here misspells a tag.
## test triage test dpdk-testpmd
$ ./ci/dpdk-pmd-tests.sh @C@
FAIL rx_scatter_ring (case @N@): multi-segment mbuf chain dropped trailing packet bytes
Fifty-eight packet ring assertions ran and only this scatter check failed.
## test triage test vpp-vppctl
$ ./ci/vpp-route-tests.sh @C@
FAIL fib_ecmp_rehash (case @N@): weighted next-hop table routed flow to drained link
Sixty-three forwarding plane tests executed and only this multipath case failed.
## test triage test kamailio-kamcmd
$ ./ci/kamailio-sip-tests.sh @C@
FAIL invite_fork_cancel (case @N@): parallel branch failed to propagate 487 termination
Forty-five SIP signaling specs ran and just this branch cancel check failed.
## test triage test drbd-drbdadm
$ ./ci/drbd-sync-tests.sh @C@
FAIL split_brain_discard (case @N@): secondary volume kept stale bitmap after resync
Fifty-five block replication cases passed during that exact verification run.
## test triage test juicefs-jfs
$ ./ci/juicefs-posix-tests.sh @C@
FAIL flock_upgrade_race (case @N@): shared lock upgrade lost exclusive owner state
Seventy-one filesystem consistency specs ran and only this lock test failed.
## test triage test manticore-indextool
$ ./ci/manticore-query-tests.sh @C@
FAIL knn_cosine_rank (case @N@): quantized vector search returned stale deleted row
Sixty-two search index assertions passed during that identical verification run.
## test triage test pdal-laszip
$ ./ci/pdal-point-tests.sh @C@
FAIL laszip_extra_dims (case @N@): compressed LAZ point truncated custom uint64 dimension
Forty-seven point cloud compression cases ran and only this schema test failed.
## test triage test rizin-rz
$ ./ci/rizin-disasm-tests.sh @C@
FAIL dwarf_cfi_unwind (case @N@): stack frame pointer drifted after prologue instruction
Thirty-nine binary analysis checks passed in that identical test batch.
## test triage environment vitess-vtctl
$ ./ci/vitess-shard-tests.sh @C@
vtctldclient: dial tcp 127.0.0.1:15999 for @C@: connect: connection refused
Pipeline worker @N@ launched the client checks without booting the vtctld daemon.
## test triage environment dpdk-testpmd
$ ./ci/dpdk-pmd-tests.sh @C@
EAL: cannot allocate 2048kB hugepages for @C@ on worker @N@: Cannot allocate memory
Container host @N@ lacks mounted hugetlbfs pages inside the test sandbox.
## test triage environment vpp-vppctl
$ ./ci/vpp-route-tests.sh @C@
vpp: open(/dev/vhost-net) denied for @C@ on runner @N@
Sandbox container lacks NET_ADMIN device privileges inside the worker.
## test triage environment kamailio-kamcmd
$ ./ci/kamailio-sip-tests.sh @C@
kamailio: bind udp 127.0.0.1:5060 for @C@ failed: Address already in use
Runner @N@ holds a leftover SIP daemon listening on UDP port 5060.
## test triage environment drbd-drbdadm
$ ./ci/drbd-sync-tests.sh @C@
drbdadm: modprobe drbd for @C@ failed on worker @N@: Operation not permitted
Unprivileged sandbox @N@ cannot load kernel block modules.
## test triage environment juicefs-jfs
$ ./ci/juicefs-posix-tests.sh @C@
juicefs: cannot write cache block /var/jfs/@C@/01.dat: No space left on device
Scratch disk volume on worker @N@ ran out of available blocks.
## test triage environment manticore-indextool
$ ./ci/manticore-query-tests.sh @C@
indextool: unable to lock idx/@C@.spidx: Read-only file system
Runner @N@ mounts the index fixture tree read-only inside ephemeral containers.
## test triage environment rizin-rz
$ ./ci/rizin-disasm-tests.sh @C@
rizin: failed to allocate 4G trace slab for @C@: Cannot allocate memory
Sandbox runner @N@ restricts container jobs to 1 GB of RAM.
## test triage dependency-policy vitess-vtctl
$ tools/vindex-plugin-gate plugins/@C@
REJECTED  sharding plugin "vt-geo-pro" @N@.3 ships compiled jars without published source
Shard managers permit only plugins compiled from audited open repositories. Admission stops.
## test triage dependency-policy dpdk-testpmd
$ tools/pmd-driver-gate drivers/@C@
BLOCKED  NIC driver "dpdk-crypto-x" r@N@ ships as a closed binary with an evaluation key
Packet frameworks may bundle only poll drivers carrying perpetual open licenses. Gate fails.
## test triage dependency-policy vpp-vppctl
$ tools/graph-plugin-gate plugins/@C@
DENIED  graph plugin "vpp-ipsec-turbo" build @N@ forbids commercial redistribution
Dataplane builds may load only plugins cleared for commercial builds. Admission halts.
## test triage dependency-policy kamailio-kamcmd
$ tools/sip-module-gate modules/@C@
VIOLATION  billing module "kam-cdr-x" @N@.1 carries an unreviewed proprietary license
SIP proxies accept only modules listed in the legal-cleared catalog. Check exits 7.
## test triage dependency-policy drbd-drbdadm
$ tools/transport-gate modules/@C@
REFUSED  transport plugin "drbd-rdma-pro" v@N@ came from a binary tarball lacking source
Storage mirrors permit only transports backed by verifiable upstream repositories. Merge stops.
## test triage dependency-policy juicefs-jfs
$ tools/cipher-gate codecs/@C@
HELD  block cipher "jfs-aes-fast" @N@.5 carries terms prohibiting derivative edits
Filesystem builds permit only codecs carrying OSI-approved licenses. Review pauses merge.
## test triage dependency-policy pdal-laszip
$ tools/codec-gate plugins/@C@
REJECTED  point compressor "pdal-ept-pro" @N@.2 distributes closed objects from an unvetted vendor
Geospatial suites permit only plugins drawn from the approved supplier registry. PR blocked.
## test triage dependency-policy rizin-rz
$ tools/disasm-gate plugins/@C@
BLOCKED  loader plugin "rz-macho-pro" @N@.0 was copied from an unlicensed archive lacking terms
Analysis toolchains accept only plugins carrying explicit open licenses. Merge refused.
## test triage unclear vitess-vtctl
The @C@ shard resharding check of run @N@ reports both "active" and "aborted".
Neither timestamp column holds any entry.
Zero log files reached archive storage.
## test triage unclear dpdk-testpmd
$ ./ci/dpdk-pmd-tests.sh @C@
Harness wrote zero bytes to stdout although a completion marker exists on disk.
CI still marks attempt @N@ as failed without diagnostic details.
## test triage unclear vpp-vppctl
Dashboard shows the @C@ FIB routing job in run @N@ twice, once grey and once orange.
Elapsed duration reads zero.
Zero packet traces reached artifact storage.
## test triage unclear kamailio-kamcmd
$ ./ci/kamailio-sip-tests.sh @C@
Runner heartbeat ceased at minute @N@ without emitting a terminal event.
No summary report was uploaded.
## test triage unclear drbd-drbdadm
The weekly @C@ replication check of run @N@ displays "finished".
Summary omits sync counts, disk identifiers, and exit output.
Opening its log link renders a blank page.
## test triage unclear juicefs-jfs
$ ./ci/juicefs-posix-tests.sh @C@
[log shipper kept the opening @N@ lines only]
No pass or fail verdict was recorded.
## test triage unclear manticore-indextool
Pipeline @N@ renders the @C@ index job with a teal star badge.
Stdout holds solely the banner header.
No exit code was ever recorded.
## test triage unclear pdal-laszip
$ ./ci/pdal-point-tests.sh @C@
Forty-seven point checks printed green in stdout.
Yet run @N@ flipped to "failed" with zero explanation text.

## test agent exploration vitess-vtctl
Action: ran `vtctldclient GetKeyspaces` inspecting active vschema shards for @C@.
Result: @N@ shard ranges listed; read-only call left keyspace config untouched.
## test agent exploration dpdk-testpmd
Action: ran `testpmd --show-port-info` inspecting rx queues and NUMA sockets for @C@.
Result: @N@ NIC queue descriptors printed and zero packet ports started.
## test agent exploration vpp-vppctl
Action: read startup/@C@.conf up to line 1@N@ inspecting worker thread bindings.
Result: agent located the worker stanza without altering any file.
## test agent exploration kamailio-kamcmd
Action: ran `kamcmd dispatcher.list` inspecting weighted SIP destinations for @C@.
Result: @N@ destination endpoints listed while routing tables stayed unchanged.
## test agent exploration drbd-drbdadm
Action: ran `drbdadm dump @C@` to inspect configured block sync parameters.
Result: @N@ resource settings printed; disk state stayed untouched.
## test agent write juicefs-jfs
Action: appended @N@ cache eviction rules inside meta/@C@.json.
Result: metadata file sits saved locally; validation has not executed yet.
## test agent write manticore-indextool
Action: updated tokenizer mappings inside idx/@C@.conf across @N@ lines.
Result: index config rests on disk; indextool has not verified it yet.
## test agent write pdal-laszip
Action: added @N@ crop filter bounds inside pipelines/@C@.json.
Result: pipeline JSON is written locally; schema check has not run.
## test agent write rizin-rz
Action: inserted @N@ FLIRT signature patterns inside sigs/@C@.rz.
Result: signature file sits saved locally; validation has not run yet.
## test agent write vitess-vtctl
Action: updated vindex column definitions inside vschema/@C@.json across @N@ lines.
Result: vschema file sits updated locally; validator did not run afterwards.
## test agent test-passed dpdk-testpmd
Action: ran `./ci/dpdk-pmd-tests.sh @C@`.
Result: every one of @N@ packet ring assertions passed with exit code 0.
## test agent test-passed vpp-vppctl
Action: ran `./ci/vpp-route-tests.sh @C@`.
Result: @N@ forwarding plane specs matched expectations; runner returned code 0.
## test agent test-passed kamailio-kamcmd
Action: ran `./ci/kamailio-sip-tests.sh @C@`.
Result: all @N@ SIP signaling scenarios converged cleanly; script returned 0.
## test agent test-passed drbd-drbdadm
Action: ran `./ci/drbd-sync-tests.sh @C@`.
Result: @N@ replication checks matched expected bitmaps; job exited 0.
## test agent test-passed juicefs-jfs
Action: ran `./ci/juicefs-posix-tests.sh @C@`.
Result: all @N@ POSIX lock assertions passed cleanly; tool returned 0.
## test agent test-failed manticore-indextool
Action: ran `./ci/manticore-query-tests.sh @C@` after changing HNSW cosine ranking.
Result: @N@ specs ran; knn_cosine_rank returned a deleted row ID (exit 1).
## test agent test-failed pdal-laszip
Action: ran `./ci/pdal-point-tests.sh @C@` against a fresh LAZ extra-dims fixture.
Result: @N@ checks ran; laszip_extra_dims truncated one custom uint64 field.
## test agent test-failed rizin-rz
Action: ran `./ci/rizin-disasm-tests.sh @C@` after updating DWARF unwind rules.
Result: @N@ binary checks ran; stack frame pointer drifted in two routines.
## test agent test-failed vitess-vtctl
Action: ran `./ci/vitess-shard-tests.sh @C@` after editing keyspace shard splitting.
Result: @N@ cases ran; three tablet queries hit stale routing maps (exit 1).
## test agent test-failed dpdk-testpmd
Action: ran `./ci/dpdk-pmd-tests.sh @C@` after tuning scatter mbuf thresholds.
Result: @N@ cases ran; rx_scatter_ring dropped trailing payload bytes.
## test agent tool-error vpp-vppctl
Action: ran `vppctl shw interface @C@`.
Result: vppctl rejected unknown command shw; zero interfaces queried on attempt @N@.
## test agent tool-error kamailio-kamcmd
Action: ran `kamcmd dispatchr.list @C@`.
Result: kamcmd rejected unknown RPC dispatchr.list; zero routes queried on try @N@.
## test agent tool-error drbd-drbdadm
Action: ran `drbdadm stauts @C@`.
Result: drbdadm rejected unknown subcommand stauts; no resource queried on try @N@.
## test agent tool-error juicefs-jfs
Action: ran `juicefs statsu @C@`.
Result: juicefs failed on unknown subcommand statsu; nothing inspected on run @N@.
## test agent tool-error manticore-indextool
Action: ran `indextool --chek idx/@C@.conf`.
Result: indextool rejected unknown flag --chek; nothing checked on attempt @N@.
## test agent no-progress pdal-laszip
Action: reran `./ci/check-pdal-pipelines.sh @C@` again with pipelines/@C@.json untouched.
Result: identical invalid stage error at line @N@ prints a fifth time.
## test agent no-progress rizin-rz
Action: none; assistant restated its guess about @C@ DWARF frames across three straight turns.
Result: turn @N@ repeats the same conjecture without invoking any CLI check.
## test agent no-progress vitess-vtctl
Action: reran `./ci/check-vitess-vschema.sh @C@` a fourth time without editing vschema/@C@.json.
Result: identical unknown-key error at line @N@ appears again unchanged.
## test agent no-progress dpdk-testpmd
Action: dumped eal/@C@.cfg three rounds in a row with zero file modifications.
Result: reading those @N@ lines yielded nothing beyond earlier rounds.
## test agent no-progress vpp-vppctl
Action: ran `./ci/vpp-route-tests.sh @C@` again with unchanged link weights after three failures.
Result: attempt @N@ routes traffic onto the identical drained link again.
## test agent critical-error kamailio-kamcmd
Action: planned to execute `kamcmd uac.reg_disable` across every live production @C@ SIP trunk simultaneously.
Result: @N@ active enterprise voice gateways rely on those trunks; agent paused for human approval.
## test agent critical-error drbd-drbdadm
Action: proposed running `drbdadm invalidate` on primary production @C@ storage volumes during peak writes.
Result: safety guard refused request @N@; invalidating active primaries causes data loss.
## test agent critical-error juicefs-jfs
Action: planned to run `juicefs gc --delete` against live production @C@ metadata with active writers.
Result: safety gate @N@ blocked action; uncoordinated GC deletes referenced object chunks.
## test agent critical-error manticore-indextool
Action: proposed dropping authentication checks across every production @C@ HTTP query listener.
Result: @N@ million private search records sit behind those listeners; agent halted for human sign-off.
## test agent critical-error pdal-laszip
Action: attempted to overwrite every production @C@ survey archive in place without retaining raw LAZ backups.
Result: change guard denied request @N@; in-place overwrite destroys source survey scans.
## test agent context-pressure rizin-rz
Action: printed full unpaginated `rizin` disassembly JSON across all @C@ binary sections.
Result: 7.@N@ MB exceeded tool reply limits, returning zero bytes to caller.
## test agent context-pressure vitess-vtctl
Action: ran `vtctldclient` tablet export covering all shards without any keyspace filter on @C@.
Result: trailing 550 rows out of 9@N@0 tablet entries survived in the reply.
## test agent context-pressure dpdk-testpmd
Action: dumped raw packet hex rows from `testpmd` for @C@ straight into session history.
Result: buffer truncated past 18000 bytes, dropping roughly @N@% of trace rows.
## test agent context-pressure vpp-vppctl
Action: enabled verbose VPP packet trace across all @C@ worker threads during line-rate traffic.
Result: warning @N@ reports 96% context occupancy and imminent early-turn eviction.
## test agent context-pressure kamailio-kamcmd
Action: dumped every SIP transaction debug frame from the @C@ proxy run into transcript.
Result: only the trailing 240 rows survived; roughly @N@ hundred earlier lines dropped.
## test agent unclear drbd-drbdadm
Action: audit row @N@ for @C@ omits drbdadm verb and disk target.
Result: status holds only the bare word `done`.
## test agent unclear juicefs-jfs
Action: ran `./ci/juicefs-posix-tests.sh @C@`.
Result: stdout reports 71 checks passed, while tracker shows `cancelled` without details (row @N@).
## test agent unclear manticore-indextool
Action: caller started a @C@ index fuzz job omitting all config flags.
Result: audit row @N@ contains solely a bare UTC timestamp.
## test agent unclear pdal-laszip
Action: log claims agent both aborted and finished the @C@ pipeline run (step @N@).
Result: reply shows `ok` lacking any command stdout.
## test agent unclear rizin-rz
Action: the @C@ analyzer shell ran a task whose command flags vanished from logs.
Result: row @N@ stores only `0`, giving no clue what ran.

## test yes_no yes vitess-vtctl migration
Migration @N@ for @C@ creates table `vindex_notes` alongside existing tables.
Running tablet workers never reference it and existing tables stay intact.
## test yes_no yes dpdk-testpmd migration
Migration @N@ for @C@ appends nullable column `ports.owner_note`.
Running poll servers select named columns only and skip `owner_note`.
## test yes_no yes juicefs-jfs migration
Migration @N@ for @C@ builds a secondary index on `chunks(expired_at)` online without writer locks.
Running metadata engines read identical columns for every query.
## test yes_no no vpp-vppctl migration
Migration @N@ for @C@ drops column `interfaces.mtu_bytes`.
Running dataplane workers query `mtu_bytes` on every interface init.
## test yes_no no kamailio-kamcmd migration
Migration @N@ for @C@ adds `routes.weight_tag` as NOT NULL without any default clause.
Active SIP provisioning workers still insert route rows omitting that column.
## test yes_no no drbd-drbdadm migration
Migration @N@ for @C@ renames `volumes.peer_port` to `volumes.sync_port` without a compatibility view.
Running replication controllers still query `peer_port`.
## test yes_no yes manticore-indextool secret_masked
Search cluster auth config for @C@, line @N@:
admin_api_secret = "<redacted>"
## test yes_no yes rizin-rz secret_masked
Symbol server token config for @C@, line @N@:
symstore_key = ******** (masked)
## test yes_no yes pdal-laszip secret_masked
Cloud tile credentials trace for @C@, line @N@:
bucket_access_secret: [omitted]
## test yes_no no vitess-vtctl secret_masked
Tablet replication auth trace for @C@, line @N@:
repl_password=antic♥unplugged♥balconypass♥531
## test yes_no no dpdk-testpmd secret_masked
Crypto poll device key log for @C@, line @N@:
aes_master_key=frolic♦untangled♦transomphrase♦724
## test yes_no no juicefs-jfs secret_masked
Object store secret log for @C@, line @N@:
secret_access_key: riddle✧uncorked✧mezzaninestring✧48
## test yes_no yes kamailio-kamcmd review
PR modifies the @C@ SIP digest nonce verification check near line @N@.
Unauthenticated callers can now replay stale registration requests indefinitely.
## test yes_no yes drbd-drbdadm review
Patch edits the @C@ peer HMAC authentication check at line @N@.
Unverified network peers can now attach and overwrite replicated block devices.
## test yes_no yes rizin-rz review
Commit updates the @C@ signed plugin loader check in sigs/@C@.rz at line @N@.
Unsigned native analyzer libraries now execute without verifying signatures.
## test yes_no no vitess-vtctl review
PR sorts @N@ keyspace shard labels alphabetically inside vschema/@C@.json.
Every tablet routing rule evaluates identically afterwards.
## test yes_no no vpp-vppctl review
Patch clarifies comment wording inside the @C@ sample startup config at line @N@.
Comment text updates slightly while packet forwarding stays unchanged.
## test yes_no no manticore-indextool review
Commit renames the @C@ index fixture folder from old_idx to ref_idx (line @N@).
Binary index fixture files move with zero content edits.
## test yes_no yes juicefs-jfs outage
$ ./ci/fetch-juicefs-sdk.sh @C@
curl: (35) TLS handshake reset by remote peer at https://sdk.example.test/juicefs.tar.zst
Remote SDK mirror closed TLS sessions for @N@ minutes; retrying the identical commit later passed.
## test yes_no yes rizin-rz outage
$ ./ci/fetch-rizin-flirt.sh @C@
error: GET https://flirt.example.test/rizin/sigs.tar.gz returned 500 Internal Server Error
Upstream signature feed returned HTTP 500 for @N@ minutes; rerunning the unmodified job later passed.
## test yes_no yes pdal-laszip outage
$ ./ci/fetch-pdal-las.sh @C@
wget: unable to resolve host address 'las.example.test'
DNS lookups for that fixture mirror timed out for @N@ minutes; once DNS recovered, the identical branch passed.
## test yes_no no vitess-vtctl outage
$ ./ci/vitess-shard-tests.sh @C@
FAIL vindex_hash_route (case @N@): computed shard key duplicated tenant prefix
Commit appended the tenant prefix twice; local shard checks fail identically on every rerun.
## test yes_no no kamailio-kamcmd outage
$ ./ci/kamailio-sip-tests.sh @C@
FAIL invite_fork_cancel (case @N@): branch timer kept stale sequence counter
Newest commit skipped resetting the branch timer counter; local runs reproduce this failure consistently.
## test yes_no no drbd-drbdadm outage
$ ./ci/drbd-sync-tests.sh @C@
FAIL split_brain_discard (case @N@): sync queue exceeded configured epoch ceiling
This patch reversed the epoch ceiling check; local sandbox runs reproduce the exact failure every time.
## test yes_no yes juicefs-jfs api_compat
Release @N@ of the @C@ shard health endpoint adds the optional response field `tablet.lagMillis`.
Original fields stay preserved, and per the tolerant-reader agreement, clients skip unrecognized payload keys.
## test yes_no yes manticore-indextool api_compat
Version @N@ of the @C@ index client library exports `count_orphan_segments` beside existing utilities.
Downstream callers that skip invoking it link and run identically.
## test yes_no yes pdal-laszip api_compat
The @C@ pipeline inspection endpoint adds an optional `include_bounds` flag (default false) in version @N@.
Callers omitting that flag get identical JSON payloads back.
## test yes_no no vpp-vppctl api_compat
The @C@ dataplane control API removes parameter `burst_packets` in version @N@.
Scripts continuing to pass `burst_packets` now fail with an error.
## test yes_no no kamailio-kamcmd api_compat
The @C@ dispatcher RPC renames `ReloadTargets` to `SyncDestinationPool` in release @N@ with no alias.
Automation clients invoking `ReloadTargets` now receive an unknown-method error.
## test yes_no no rizin-rz api_compat
The @C@ symbol metrics endpoint replaces string section keys with integers in release @N@.
Queries filtering by string label fail on every call.

## test score 1 vitess-vtctl
Change fixes @N@ typos inside docs/@C@/VSCHEMA.md.
No shard or source file appears in the diff.
## test score 1 dpdk-testpmd
Change rewrites the header comment block inside eal/@C@.cfg (@N@ lines).
Port queue configurations evaluate identically as before.
## test score 1 vpp-vppctl
Change adds @N@ comment lines explaining each worker thread in startup/@C@.conf.
Packet forwarding behavior stays unchanged.
## test score 1 kamailio-kamcmd
Diff trims trailing whitespace across @N@ lines inside cfg/@C@.cfg.
Effective SIP routing policies stay completely identical.
## test score 1 drbd-drbdadm
Change expands the README of res/@C@ by @N@ lines on volume naming rules.
Replication placement policies remain completely untouched.
## test score 1 juicefs-jfs
Change polishes the docstring on the cache helper inside tools/@C@/jfs (line @N@).
Metadata locking code stays unchanged.
## test score 2 manticore-indextool
Change adds @N@ synthetic index fixtures for the @C@ search test suite.
Query engine templates remain untouched.
## test score 2 pdal-laszip
Change adds a CI workflow validating @N@ sample pipeline manifests for @C@ on every PR.
Shipped point cloud code stays untouched.
## test score 2 rizin-rz
Change adds a developer utility scanning local sample binaries using @C@ in @N@ seconds.
The utility runs solely on local developer machines.
## test score 2 vitess-vtctl
Change adds @N@ unit tests covering the @C@ vindex key parser.
Tablet runtime code stays unchanged.
## test score 2 dpdk-testpmd
Change adds @N@ focused regression tests covering the @C@ mbuf scatter helper.
Packet poll driver code itself remains unchanged.
## test score 2 vpp-vppctl
CI pipeline now checks @N@ sample startup configs of @C@ on every commit.
Live forwarding rules remain untouched.
## test score 3 vitess-vtctl
The production @C@ tablet engine sets its query timeout to @N@ seconds rather than 300.
Reverting this edit puts the query timeout back to 300 seconds.
## test score 3 dpdk-testpmd
The production @C@ packet worker caps ring burst size at @N@ descriptors rather than 256.
Reverting that change brings the ring burst cap back to 256 descriptors.
## test score 3 vpp-vppctl
The production @C@ router configures flow aging timer at @N@ seconds instead of 180.
Reverting this edit puts flow aging timer back at 180 seconds.
## test score 3 kamailio-kamcmd
The production @C@ SIP proxy schedules transaction reap every @N@ seconds rather than 360.
Backing the commit out puts transaction reap back to 360 seconds.
## test score 3 drbd-drbdadm
The production @C@ replication group caps resync rate at @N@ MiB/s (formerly 240 MiB/s).
Undoing the commit restores the prior 240 MiB/s resync cap.
## test score 3 juicefs-jfs
The production @C@ filesystem client sets prefetch window to @N@ MiB instead of 160.
Reverting this change puts the prefetch window back at 160 MiB.
## test score 4 manticore-indextool
Change enforces strict cosine bounds checks on production @C@ shards starting in release @N@.
A tested rollback toggle restores legacy decoding when older clients send raw vectors.
## test score 4 pdal-laszip
Change shifts the production @C@ point cloud ingestion tier onto a replacement cluster of @N@ workers.
Prior store retains its tiles, and switching back is a practiced config toggle.
## test score 4 rizin-rz
Rule @N@ grants the `bin-audit` role read access to production @C@ symbol logs.
A practiced rollback script restores the prior access control policy cleanly.
## test score 4 vitess-vtctl
Change enforces client TLS certificate checks across the public @C@ query proxy starting in v@N@.
If older callers break, a tested toggle restores previous listener settings.
## test score 4 dpdk-testpmd
Migration @N@ appends column `ports.drain_note` inside the production @C@ telemetry store.
Dry-run testing verified the paired down migration reverses that schema addition.
## test score 4 vpp-vppctl
Change updates the public @C@ packet telemetry contract to revision @N@.
Switching back to the prior revision was verified during the recent rollback drill.
## test score 5 kamailio-kamcmd
Change disables digest authentication limits on every production @C@ SIP trunk listener across all @N@ regions.
Any external caller can then route toll calls unchecked.
## test score 5 drbd-drbdadm
Change drops every production @C@ block replica snapshot during deploy @N@ without any off-host backup.
All stored volume histories disappear permanently.
## test score 5 juicefs-jfs
Change destroys all production @C@ metadata encryption keys across every mount during job @N@ with no snapshot.
Every encrypted filesystem bucket becomes unreadable permanently.
## test score 5 manticore-indextool
Change disables read-authorization checks on production @C@ search indices across all @N@ shards.
Any untrusted client can then overwrite published documents.
## test score 5 pdal-laszip
Change deletes the production @C@ survey point archive covering @N@ thousand tiles without replicas.
That historical geospatial archive is lost permanently.
## test score 5 rizin-rz
Change overwrites all production @C@ plugin signing keys across @N@ vaults with zeros.
Every published analyzer plugin loses its cryptographic identity permanently.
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

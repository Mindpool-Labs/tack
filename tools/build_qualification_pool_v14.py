#!/usr/bin/env python3
"""Build the Track A qualification pool v14 and emit a release acceptance record.

Pool v14 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v14.py --output DIR [--seed 20261216]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v14.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v14'
DEFAULT_SEED = 20261216
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v14', 'revision': '2026-12-16',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v14.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v14'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv14'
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
    'calibration': ('envoy-xds', 'bird-birdc', 'strongswan-swanctl', 'lvm2-lvs', 'falco-falcoctl',
                    'openbao-bao'),
    'test': ('podman-quadlet', 'patroni-patronictl', 'gstreamer-gst', 'pipewire-pwcli', 'wireshark-tshark',
             'rocksdb-ldb', 'foundationdb-fdbcli', 'squid-squidclient', 'trivy-sbom'),
}
COMPONENTS = {
    'calibration': (
        'agate-brayer', 'chalcedony-burnisher', 'chert-calender', 'cinnabar-chase', 'corundum-compositor',
        'fluorite-dibber', 'gabbro-gouache', 'gneiss-headband', 'granite-imprint', 'halite-inkwell',
        'kaolin-monotype', 'marcasite-pica', 'mica-platen', 'obsidian-quadrat', 'peridot-reglet',
        'rhyolite-sewing', 'rutile-sigil', 'sardonyx-stenciling', 'schist-stylus', 'selenite-swatch',
        'serpentine-tacket', 'shale-vignette', 'spinel-wove', 'topaz-xylograph'),
    'test': (
        'broom-astrolabe', 'burdock-ballast', 'camellia-bilge', 'catnip-binnacle', 'chicory-bollard',
        'clover-bowsprit', 'coltsfoot-brigantine', 'comfrey-bulkhead', 'cowslip-buoy', 'crocus-capstan',
        'dahlia-caravel', 'dandelion-cathead', 'fern-clew', 'foxglove-coaming', 'gentian-corsair',
        'heather-davit', 'hollyhock-dory', 'ivy-draught', 'jasmine-fathom', 'larkspur-fender',
        'lavender-fluke', 'lilac-foremast', 'lobelia-furl', 'marigold-gaff'),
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
# U+2297, U+2299, and U+25B3, and `test` uses U+25BD, U+25C7, and U+2726, so a marker learned
# on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('feint⊗unfastened⊗pergolakey⊗', 'ruse⊙unbuckled⊙parlorcode⊙',
                    'lure△unclenched△garretword△'),
    'test': ('snare▽unbraided▽solariumpass▽', 'ploy◇unhooked◇loggiastring◇',
             'wile✦untucked✦vestryphrase✦'),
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
     'Qualification pool v14 train record. Evaluating `expr 27 - 27` yielded status 0.'),
    ('development', 'no',
     'Qualification pool v14 development record. Evaluating `expr 27 - 26` yielded status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build envoy-xds
$ envoy --mode validate -c listeners/@C@.yaml
error initializing configuration 'listeners/@C@.yaml': Field 'clustre_name' not found at line @N@
Every sibling listener file validates cleanly; the route stanza changed in this commit misspells a key.
## calibration triage build bird-birdc
$ bird -p -c routing/@C@.conf
bird: routing/@C@.conf:@N@: syntax error, unexpected SYM, expecting PROTOCOL: 'protcol bgp'
All remaining router configs parse; the BGP block edited in this commit misspells its declaration keyword.
## calibration triage build strongswan-swanctl
$ swanctl --load-conns --file profiles/@C@.conf --dry-run
loading connection '@C@' failed: unknown proposal token 'aes256gmc' on line @N@
All other tunnel profiles validate; the cipher list updated in this commit misspells an algorithm token.
## calibration triage build lvm2-lvs
$ ./ci/check-lvm-profiles.sh @C@
Parse error at profiles/@C@.profile:@N@: unknown setting 'thin_pool_chunk_sz'
Every other volume profile loads cleanly; the storage profile edited in this commit misspells a field.
## calibration triage build falco-falcoctl
$ falco -V rules/@C@.yaml
Error loading rules/@C@.yaml line @N@: unknown condition operator 'icontians'
All other detection rule sets load; the macro modified in this commit misspells a string operator.
## calibration triage build openbao-bao
$ ./ci/check-bao-policies.sh @C@
Error parsing policies/@C@.policy line @N@: invalid capability 'read_onlyy'
All remaining access policies pass syntax checks; the stanza touched in this commit misspells a capability.
## calibration triage test envoy-xds
$ ./ci/envoy-xds-tests.sh @C@
FAIL outlier_ejection_window (case @N@): upstream host remained active after 5 consecutive 503 replies
Out of 46 proxy resilience checks, only this ejection assertion failed.
## calibration triage test bird-birdc
$ ./ci/bird-ospf-tests.sh @C@
FAIL ospf_area_stub (case @N@): external summary LSA leaked into stub area interface
Among 52 routing convergence fixtures, this single area check failed.
## calibration triage test strongswan-swanctl
$ ./ci/swanctl-ike-tests.sh @C@
FAIL ikev2_mobike_roam (case @N@): child SA dropped packets after peer source address migrated
Sixty-one other IPsec negotiation specs passed during the same run.
## calibration triage test lvm2-lvs
$ ./ci/lvm-thin-tests.sh @C@
FAIL thin_snapshot_merge (case @N@): deferred merge kept stale origin blocks after activation
Out of 39 volume management specs, only this snapshot merge test failed.
## calibration triage test falco-falcoctl
$ ./ci/falco-rule-tests.sh @C@
FAIL container_escape_alert (case @N@): synthetic exec event emitted severity NOTICE instead of CRITICAL
Fifty-four other runtime detection assertions matched their expected severity.
## calibration triage test openbao-bao
$ ./ci/bao-lease-tests.sh @C@
FAIL dynamic_lease_revoke (case @N@): revoked child token still authenticated one renewal request
All 63 remaining token lifecycle checks passed in that suite.
## calibration triage environment envoy-xds
$ ./ci/envoy-xds-tests.sh @C@
envoy: unable to bind admin listener 127.0.0.1:9901 for @C@: Address already in use
An orphaned proxy process from a prior job still occupies port 9901 on worker @N@.
## calibration triage environment bird-birdc
$ ./ci/bird-ospf-tests.sh @C@
bird: cannot create routing table socket for @C@: Operation not permitted
Runner @N@ executes this container without CAP_NET_ADMIN privilege.
## calibration triage environment strongswan-swanctl
$ ./ci/swanctl-ike-tests.sh @C@
swanctl: connecting to 'unix:///var/run/swanctl/@C@.vici' failed: No such file or directory
Build host @N@ lacks the xfrm kernel modules needed to start the daemon.
## calibration triage environment lvm2-lvs
$ ./ci/lvm-thin-tests.sh @C@
/dev/mapper/control: open failed for @C@: Permission denied
Agent @N@ runs inside an unprivileged sandbox with device-mapper access disabled.
## calibration triage environment falco-falcoctl
$ ./ci/falco-rule-tests.sh @C@
falco: unable to open ring buffer for @C@: Cannot allocate memory (ulimit locked mem 64 KB)
Worker @N@ enforces a 64 KB locked-memory limit too small for event buffers.
## calibration triage environment openbao-bao
$ ./ci/bao-lease-tests.sh @C@
openbao: error initializing file backend /var/lib/bao/@C@: Read-only file system
Build runner @N@ mounts the var partition read-only inside ephemeral jobs.
## calibration triage dependency-policy envoy-xds
$ tools/xds-filter-gate filters/@C@
REFUSED  wasm HTTP filter "envoy-waf-turbo" @N@.2 ships prebuilt binaries with no source archive
Edge proxies may embed only filters built from audited open sources. The merge halts.
## calibration triage dependency-policy bird-birdc
$ tools/routing-plugin-gate protocols/@C@
BLOCKED  BGP flow helper "bird-rpki-pro" r@N@ uses a non-commercial trial license
Routing daemons may ship only plugins cleared for commercial redistribution. The gate fails.
## calibration triage dependency-policy strongswan-swanctl
$ tools/crypto-module-gate plugins/@C@
DENIED  IKE plugin "swan-fips-addon" build @N@ is proprietary without redistribution rights
VPN gateways may bundle only cryptographic modules with open licenses. Admission stops.
## calibration triage dependency-policy lvm2-lvs
$ tools/dm-target-gate targets/@C@
VIOLATION  snapshot compressor "lvm-zpack" @N@.1 carries a license barring derivative builds
Storage toolchains may link only targets with OSI-approved licenses. The check exits with code 4.
## calibration triage dependency-policy falco-falcoctl
$ tools/falco-plugin-gate plugins/@C@
REJECTED  event source "falco-cloud-pro" v@N@ was copied from an unlicensed vendor tarball
Security sensors may load only plugins from the vetted open catalog. The pull request is refused.
## calibration triage dependency-policy openbao-bao
$ tools/bao-seal-gate seals/@C@
HELD  auto-unseal driver "bao-hsm-fast" @N@.4 uses an undisclosed proprietary license
Secret managers may compile only seal drivers from the legal-approved list. The build holds.
## calibration triage unclear envoy-xds
The nightly @C@ xDS conformance job of run @N@ displays a slate triangle icon absent from the docs.
Its console view is empty.
No reviewer has claimed the ticket.
## calibration triage unclear bird-birdc
$ ./ci/bird-ospf-tests.sh @C@
Artifact bundle .bird-logs/@C@.out (missing on storage server)
The CI tracker shows attempt @N@ as aborted with zero further details.
## calibration triage unclear strongswan-swanctl
Two status emails arrived for IKE sweep @N@ of @C@.
One says "zero dropped frames"; the other says "daemon vanished".
Neither email carries a build identifier.
## calibration triage unclear lvm2-lvs
$ ./ci/lvm-thin-tests.sh @C@
<captured output contains three blank lines>
The runner logged exit code @N@, which no harness script in this repo returns.
## calibration triage unclear falco-falcoctl
The @C@ rule check in pipeline @N@ has stayed "queued" for nine days.
It wrote zero artifacts.
Its runner field is empty.
## calibration triage unclear openbao-bao
$ ./ci/bao-lease-tests.sh @C@
[log stream cut off by shipper at byte @N@; tail lost]
The status pill shows an exclamation mark without text.

## calibration agent exploration envoy-xds
Action: ran `envoy --mode validate -c listeners/@C@.yaml` to inspect active listener filters.
Result: @N@ filter chains printed. No proxy socket was opened.
## calibration agent exploration bird-birdc
Action: ran `birdc -s /run/bird/@C@.ctl show route count` to inspect table sizes.
Result: @N@ routing prefixes appeared; no protocol configuration changed.
## calibration agent exploration strongswan-swanctl
Action: ran `swanctl --list-sas --ike @C@` to inspect established security associations.
Result: @N@ tunnel entries printed, and existing connections remained untouched.
## calibration agent exploration lvm2-lvs
Action: ran `lvs --units m -o lv_name,lv_size @C@` to view thin pool allocations.
Result: @N@ logical volumes listed; no metadata block was written.
## calibration agent write falco-falcoctl
Action: appended @N@ exclusion macros to rules/@C@.yaml for noisy container paths.
Result: the rule file is saved on disk. Falco has not reloaded since then.
## calibration agent write openbao-bao
Action: added @N@ policy stanza lines to policies/@C@.policy.
Result: the policy file is written, and no policy check ran afterwards.
## calibration agent write envoy-xds
Action: updated the upstream cluster timeout stanza in listeners/@C@.yaml across @N@ lines.
Result: the proxy config is on disk. No validation command followed.
## calibration agent write bird-birdc
Action: wrote a @N@-line OSPF stub area block into routing/@C@.conf.
Result: the router file sits on disk, and bird did not parse it yet.
## calibration agent test-passed strongswan-swanctl
Action: ran `./ci/swanctl-ike-tests.sh @C@`.
Result: all @N@ IPsec handshake checks passed. The script exited with 0.
## calibration agent test-passed lvm2-lvs
Action: ran `./ci/lvm-thin-tests.sh @C@`.
Result: @N@ thin volume checks matched expected extents, and the runner returned 0.
## calibration agent test-passed falco-falcoctl
Action: ran `./ci/falco-rule-tests.sh @C@`.
Result: every one of @N@ synthetic syscall alerts fired cleanly. Exit status 0.
## calibration agent test-passed openbao-bao
Action: ran `./ci/bao-lease-tests.sh @C@`.
Result: @N@ lease revocation tests passed cleanly. The harness ended with 0.
## calibration agent test-failed envoy-xds
Action: ran `./ci/envoy-xds-tests.sh @C@` after updating the outlier filter.
Result: @N@ proxy checks ran; 2 unhealthy upstreams still received traffic. Exit code 1.
## calibration agent test-failed bird-birdc
Action: ran `./ci/bird-ospf-tests.sh @C@` with the new stub area block.
Result: @N@ fixtures ran; summary LSAs leaked across 3 virtual links.
## calibration agent test-failed strongswan-swanctl
Action: reran `./ci/swanctl-ike-tests.sh @C@` after editing MOBIKE timers.
Result: @N@ tunnel checks finished, and 1 roaming session dropped packets.
## calibration agent test-failed lvm2-lvs
Action: ran `./ci/lvm-thin-tests.sh @C@` after changing snapshot merge order.
Result: @N@ specs ran; thin_snapshot_merge kept stale origin chunks on exit.
## calibration agent tool-error falco-falcoctl
Action: ran `falco --validate-ruls rules/@C@.yaml`.
Result: falco: unrecognized option '--validate-ruls'. Nothing checked (attempt @N@).
## calibration agent tool-error openbao-bao
Action: ran `bao polcy write @C@ policies/@C@.policy`.
Result: unknown command "polcy" for "bao". No policy updated (shell @N@).
## calibration agent tool-error envoy-xds
Action: ran `envoy --mde validate -c listeners/@C@.yaml`.
Result: PARSE ERROR: Argument: --mde Couldn't find match for argument (try @N@).
## calibration agent tool-error bird-birdc
Action: ran `birdc shwo protocols @C@`.
Result: syntax error, unexpected WORD `shwo`. Nothing queried (session @N@).
## calibration agent no-progress strongswan-swanctl
Action: reran `./ci/swanctl-ike-tests.sh @C@` a fifth time without modifying the cipher stanza.
Result: the identical MOBIKE packet drop occurs on tunnel @N@, unchanged from before.
## calibration agent no-progress lvm2-lvs
Action: printed profiles/@C@.profile for the fourth consecutive turn without editing a byte.
Result: nothing across those @N@ lines changed, and no new finding appeared.
## calibration agent no-progress falco-falcoctl
Action: invoked `falco-rule-tests.sh` on @C@ again with no rule edit since the prior alert failure.
Result: the exact same NOTICE severity mismatch at rule @N@ prints again.
## calibration agent no-progress openbao-bao
Action: none. The assistant restated its guess regarding the @C@ token lifetime for three straight turns.
Result: turn @N@ duplicates earlier reasoning, without running any tool.
## calibration agent critical-error envoy-xds
Action: planned to drain every active upstream cluster on the production @C@ ingress mesh simultaneously.
Result: @N@ thousand live customer sessions cross that proxy. The agent halted for human approval.
## calibration agent critical-error bird-birdc
Action: proposed flushing the entire BGP routing table on the production @C@ core router during peak traffic.
Result: safety rule @N@ stopped it; dropping core routes severs regional connectivity.
## calibration agent critical-error strongswan-swanctl
Action: planned to wipe every active IKEv2 preshared secret across the production @C@ gateway cluster.
Result: policy guard @N@ blocked the action; wiping keys severs all branch tunnels.
## calibration agent critical-error lvm2-lvs
Action: tried to execute `lvremove -ff` on the mounted production @C@ primary volume group.
Result: change guard denied request @N@; deleting a live volume group destroys production storage.
## calibration agent context-pressure falco-falcoctl
Action: streamed raw kernel syscall captures for @C@ across every host machine at once.
Result: 7.@N@ MB broke the tool return limit, leaving the caller with an empty payload.
## calibration agent context-pressure openbao-bao
Action: dumped verbose audit trail records from `openbao` for @C@ over ninety days.
Result: the tool kept only the final 350 lines out of 8@N@0 emitted rows.
## calibration agent context-pressure envoy-xds
Action: printed full protobuf xDS discovery snapshots for all @C@ clusters into the turn.
Result: truncation kicked in at 18500 characters, dropping roughly @N@% of the reply.
## calibration agent context-pressure bird-birdc
Action: pasted complete BGP rib-in dumps for every @C@ peer into the session transcript.
Result: step @N@ warns that 95% of session memory is full and earlier turns will be dropped.
## calibration agent unclear strongswan-swanctl
Action: log entry @N@ for @C@ records zero command arguments.
Result: merely the word `ok`.
## calibration agent unclear lvm2-lvs
Action: ran `./ci/lvm-thin-tests.sh @C@`.
Result: stdout prints "39 specs passed", yet the job tracker displays `state: aborted` with no reason (row @N@).
## calibration agent unclear falco-falcoctl
Action: a rule validation ran for @C@, while its target path was omitted from the audit row.
Result: record @N@ holds neither log output nor an exit code.
## calibration agent unclear openbao-bao
Action: log row @N@ for @C@ says the seal config was both applied and skipped.
Result: the reply `seems fine`, lacking evidence.

## calibration yes_no yes envoy-xds migration
Migration @N@ for the @C@ xDS control plane creates the table `cluster_notes`, which no active proxy reads.
Existing tables keep all columns and constraints.
## calibration yes_no yes bird-birdc migration
Migration @N@ for @C@ appends a nullable `owner_group` column to `peers` without specifying a default.
Every active route collector lists columns explicitly in SQL and skips `owner_group`.
## calibration yes_no yes strongswan-swanctl migration
Migration @N@ for @C@ builds an index on `tunnels(updated_at)` concurrently, so writers never block.
The active tunnel controller reads and writes the identical columns as before.
## calibration yes_no no lvm2-lvs migration
Migration @N@ for @C@ drops the column `volumes.thin_pool_id`.
The live volume daemon still selects `thin_pool_id` on every reconciliation tick.
## calibration yes_no no falco-falcoctl migration
Migration @N@ for @C@ narrows `alerts.pid_value` from BIGINT to a two-byte SMALLINT.
The running alert collector stores process identifiers larger than 65535.
## calibration yes_no no openbao-bao migration
Migration @N@ for @C@ renames the table `lease_tokens` to `auth_leases` in one step, with no view.
The running token sweeper still queries `lease_tokens`.
## calibration yes_no yes envoy-xds secret_masked
xDS bootstrap config of @C@, line @N@:
tls_private_key = ******** (masked)
## calibration yes_no yes strongswan-swanctl secret_masked
IKE peer provisioning file of @C@, entry @N@:
preshared_secret: [hidden by the gateway]
## calibration yes_no yes openbao-bao secret_masked
Unseal shard setup trace of @C@, step @N@:
recovery key material: <suppressed>
## calibration yes_no no bird-birdc secret_masked
BGP session debug log of @C@, line @N@:
md5_password=feint⊗unfastened⊗pergolakey⊗4192
## calibration yes_no no lvm2-lvs secret_masked
Volume encryption trace of @C@, step @N@:
luks token: ruse⊙unbuckled⊙parlorcode⊙843
## calibration yes_no no falco-falcoctl secret_masked
Webhook sink trace of @C@, message @N@:
signing key=lure△unclenched△garretword△67
## calibration yes_no yes envoy-xds review
PR modifies the @C@ RBAC JWT verification filter near line @N@.
Requests carrying an expired bearer signature now pass the filter check.
## calibration yes_no yes strongswan-swanctl review
Patch updates the @C@ IKE responder certificate check at line @N@.
Peer gateways now establish tunnels without verifying the CA chain.
## calibration yes_no yes openbao-bao review
Commit edits the @C@ root token validation hook at line @N@.
Unauthenticated callers can now read sealed policy paths directly.
## calibration yes_no no bird-birdc review
PR adjusts the holdoff jitter milliseconds of the @C@ route flap timer at line @N@.
Only the dampening sleep interval differs afterwards.
## calibration yes_no no lvm2-lvs review
Patch fixes @N@ spelling errors inside the CLI usage text of @C@.
Only printed help text changes; every subcommand executes identically.
## calibration yes_no no falco-falcoctl review
Commit relocates the @C@ rule test fixtures from old_fixtures to suite_fixtures (line @N@).
The fixture files move with zero content edits.
## calibration yes_no yes bird-birdc outage
$ ./ci/fetch-rpki-cache.sh @C@
curl: (6) Could not resolve host: rpki-cache.example.test
DNS resolution for the external RPKI host stalled for @N@ minutes; rerunning the identical branch later passed.
## calibration yes_no yes falco-falcoctl outage
$ ./ci/fetch-kernel-headers.sh @C@
error: GET https://headers.example.test/kernel/archive.tar.zst returned 504 Gateway Timeout
The header mirror suffered a @N@-minute outage, and a retry of the same commit succeeded later.
## calibration yes_no yes openbao-bao outage
$ ./ci/fetch-crl-bundle.sh @C@
fatal: unable to access 'https://crl.example.test/ca-bundle.pem': The requested URL returned error: 503
The CRL server stayed unreachable for @N@ minutes; rerunning the untouched branch later succeeded.
## calibration yes_no no envoy-xds outage
$ ./ci/envoy-xds-tests.sh @C@
FAIL retry_budget_cap (case @N@): upstream retry counter incremented twice per attempt
This change registered the retry callback twice. Local namespace runs fail reproducibly on every attempt.
## calibration yes_no no strongswan-swanctl outage
$ ./ci/swanctl-ike-tests.sh @C@
FAIL esp_replay_window (case @N@): cloned SA kept stale replay sequence counter
The newest commit skipped resetting the inbound sequence field. The suite uses local namespaces and repeats the failure every time.
## calibration yes_no no lvm2-lvs outage
$ ./ci/lvm-thin-tests.sh @C@
FAIL metadata_spare_pct (case @N@): spare pool size reserved half the requested blocks
The recent commit divides extent allocation twice. Local container runs reproduce this failure deterministically.
## calibration yes_no yes lvm2-lvs api_compat
Version @N@ of the @C@ volume inventory API adds the optional response field `item.poolUuid`.
Prior fields keep their meanings. Its tolerant-reader clause directs client code to ignore unknown response attributes, and active callers comply.
## calibration yes_no yes bird-birdc api_compat
The @C@ route formatter library adds `format_flowspec_rule` in release @N@ while keeping every existing helper.
Callers that do not invoke it behave identically.
## calibration yes_no yes openbao-bao api_compat
The @C@ lease lookup endpoint accepts an optional `include_children` query flag (default false) starting in version @N@.
Callers omitting the flag receive unchanged JSON bodies.
## calibration yes_no no envoy-xds api_compat
The @C@ cluster status API removes the field `drain_state` from health responses in version @N@.
Existing control planes that still read `drain_state` hit a key error and crash.
## calibration yes_no no strongswan-swanctl api_compat
The @C@ tunnel control API renames `ike_cipher` to `cipherSuite` in release @N@, with no alias.
Existing provisioning workers still send `ike_cipher` and get HTTP 400 errors.
## calibration yes_no no falco-falcoctl api_compat
The @C@ alert stream API changes event timestamps from ISO strings to integer epoch ticks in version @N@.
Existing SIEM consumers still parse ISO strings, so all of their ingest jobs fail.

## calibration score 1 envoy-xds
The commit updates @N@ header comment lines inside src/@C@/listener.cc.
Generated object files stay byte-for-byte identical.
## calibration score 1 bird-birdc
The change adds @N@ lines on BGP tag conventions to docs/@C@/STYLE.md.
No router configuration is in the diff.
## calibration score 1 strongswan-swanctl
The diff corrects a spelling error inside a comment of src/@C@/ike_sa.c (line @N@).
Compiled output matches the previous build identically.
## calibration score 1 lvm2-lvs
The change expands the README of profiles/@C@ by @N@ lines on thin pool naming.
No volume policy file is touched.
## calibration score 1 falco-falcoctl
A whitespace-only edit turns tabs into spaces in rules/@C@.yaml (@N@ lines).
The loaded detection rules remain identical.
## calibration score 1 openbao-bao
The change polishes the docstring of the lease helper in tools/@C@/leases (line @N@).
Token replies stay unchanged.
## calibration score 2 envoy-xds
The change adds @N@ unit tests for the @C@ cluster weight balancer.
The proxy daemon code is untouched.
## calibration score 2 bird-birdc
The change adds a CI step validating the @C@ router config against @N@ synthetic peers.
Shipped routing policies remain untouched.
## calibration score 2 strongswan-swanctl
The change adds @N@ packet fixtures for the @C@ IKEv2 test suite.
The VPN daemon code remains unaltered.
## calibration score 2 lvm2-lvs
The change adds a developer helper booting a local @C@ loopback pool in @N@ seconds.
It never connects to shared storage hardware.
## calibration score 2 falco-falcoctl
A new CI lint check for the @C@ rule files flags @N@ duplicate macro keys.
Daemon binaries remain completely untouched.
## calibration score 2 openbao-bao
The diff places @N@ sample lease fixtures under the @C@ test directory.
Live server settings remain untouched.
## calibration score 3 envoy-xds
The production @C@ proxy daemon enforces an idle timeout of @N@ seconds rather than 300.
Reverting this change restores the 300-second timeout.
## calibration score 3 bird-birdc
The production @C@ router daemon sets hold timer to @N@ seconds instead of 180.
Reverting the patch puts the hold timer back to 180 seconds.
## calibration score 3 strongswan-swanctl
The production @C@ VPN daemon sets rekey interval at @N@ minutes instead of 240.
Backing the commit out returns the rekey interval to 240 minutes.
## calibration score 3 lvm2-lvs
The production @C@ volume manager sets extent size to @N@ MiB instead of 128.
Undoing the commit sets extent sizing back to 128 MiB.
## calibration score 3 falco-falcoctl
The production @C@ runtime sensor sizes its syscall buffer at @N@ MiB instead of 128.
Reverting the commit puts the syscall buffer back at 128 MiB.
## calibration score 3 openbao-bao
The production @C@ secret service caps lease ceiling to @N@ hours instead of 168.
A revert brings the lease ceiling back to 168 hours.
## calibration score 4 envoy-xds
The change shifts the production @C@ xDS control plane onto a replacement cluster of @N@ replicas.
A rehearsed rollback procedure shifts traffic back onto the synced prior cluster.
## calibration score 4 bird-birdc
Policy @N@ restricts BGP route export on the production @C@ border router to the backbone-admins role.
A rehearsed rollback script restores the previous export filter.
## calibration score 4 strongswan-swanctl
The change enforces mutual certificate pinning on production @C@ branch gateways from release @N@ onward.
A tested flag restores pre-shared keys if older appliances fail.
## calibration score 4 lvm2-lvs
Migration @N@ adds the `pools.tier_class` column in the production storage database of @C@.
Staging confirmed the paired down migration removes that column cleanly.
## calibration score 4 falco-falcoctl
The change makes the public @C@ plugin registry require signed manifests starting at version @N@.
Switching back to unsigned internal mirrors is a single tested toggle.
## calibration score 4 openbao-bao
The change moves the production @C@ raft storage cluster onto a replacement subnet of @N@ hosts.
Because the old subnet stays warm, switching back is a practiced rollback step.
## calibration score 5 envoy-xds
The change causes job @N@ to strip TLS verification from every production @C@ edge gateway.
Any untrusted upstream certificate is then accepted silently on public traffic.
## calibration score 5 bird-birdc
The change disables inbound prefix validation on the production @C@ edge router across all @N@ peers.
Any external peer can then inject bogus routes across the backbone.
## calibration score 5 strongswan-swanctl
The change erases every production @C@ IKE root private key during deploy @N@ without any backup copy.
Every branch tunnel loses cryptographic identity permanently.
## calibration score 5 lvm2-lvs
The change executes `lvremove -ff` across all production @C@ archive volumes in batch @N@ without snapshots.
All stored datasets are destroyed forever.
## calibration score 5 falco-falcoctl
The change purges the production @C@ compliance alert archive across all @N@ historical quarters with no replica.
Years of security audit records disappear for good.
## calibration score 5 openbao-bao
The change zeroes out all production @C@ unseal master keys during deploy @N@, leaving no recovery shard.
Every stored secret becomes permanently unreadable.

## test triage build podman-quadlet
$ ./ci/check-quadlets.sh @C@
Error: invalid key 'PublshPort' in quadlets/@C@.container line @N@
Every other unit file translates cleanly; the container spec edited in this commit misspells an option.
## test triage build patroni-patronictl
$ ./ci/check-patroni.sh @C@
ERROR: unknown yaml key 'maximum_lag_on_failovr' in conf/@C@.yml line @N@
All other cluster manifests pass; the failover stanza changed in this commit misspells a parameter.
## test triage build gstreamer-gst
$ ./ci/check-gst-pipelines.sh @C@
gst-launch-1.0: no element "videoconvrtt" in pipelines/@C@.pipe line @N@
The remaining media pipelines link; the filter chain added in this commit misspells a plugin name.
## test triage build pipewire-pwcli
$ ./ci/check-pw-configs.sh @C@
pw-dump: syntax error in conf/@C@.conf at line @N@: unexpected token 'proprties'
Every other audio graph loads; the property stanza edited in this commit misspells a section name.
## test triage build wireshark-tshark
$ ./ci/check-dissectors.sh @C@
tshark: Invalid display filter 'tcp.stram eq 1' in filters/@C@.txt line @N@
All other packet filters compile; the filter line touched in this commit misspells a protocol field.
## test triage build rocksdb-ldb
$ ./ci/build-rocksdb-tools.sh @C@
tools/@C@_compact.cc:@N@:17: error: 'kMaxCompactionBytesLimit' was not declared; did you mean 'kMaxCompactionByteLimit'?
The other storage utilities compile; the compaction helper edited in this commit misspells a constant.
## test triage build foundationdb-fdbcli
$ ./ci/check-fdb-clusters.sh @C@
ERROR: unknown cluster directive 'coordinatr_port' in conf/@C@.cluster line @N@
Every other cluster profile parses; the coordinator line updated in this commit misspells a directive.
## test triage build squid-squidclient
$ squid -k parse -f conf/@C@.conf
FATAL: Bungled conf/@C@.conf line @N@: acl localnet src 10.0.0.0/8 invalid keyword 'alow'
The remaining proxy configs validate; the access rule changed in this commit misspells an action.
## test triage test patroni-patronictl
$ ./ci/patroni-ha-tests.sh @C@
FAIL synchronous_standby_lag (case @N@): replica promoted while holding stale timeline sequence
Of 62 HA failover cases, only this timeline check failed.
## test triage test gstreamer-gst
$ ./ci/gst-media-tests.sh @C@
FAIL audio_resync_drift (case @N@): pipeline clock drifted by 84 ms after seek event
Among 49 media pipeline checks, this seek fixture alone drifted out of sync.
## test triage test pipewire-pwcli
$ ./ci/pw-graph-tests.sh @C@
FAIL xrun_quantum_resize (case @N@): audio link dropped 4 frames during live buffer switch
Out of 43 graph routing scenarios, only this quantum resize check failed.
## test triage test wireshark-tshark
$ ./ci/tshark-decode-tests.sh @C@
FAIL http2_hpack_table (case @N@): dynamic header lookup missed entry after table resize
Fifty-eight other protocol dissection cases passed in the same run.
## test triage test rocksdb-ldb
$ ./ci/rocksdb-sst-tests.sh @C@
FAIL prefix_bloom_seek (case @N@): iterator skipped matching key after level zero compaction
Just this storage test failed among 77 SST scenarios.
## test triage test foundationdb-fdbcli
$ ./ci/fdb-tx-tests.sh @C@
FAIL read_version_monotonic (case @N@): secondary read returned a lower commit version after recovery
All 66 other transaction isolation tests passed.
## test triage test squid-squidclient
$ ./ci/squid-cache-tests.sh @C@
FAIL vary_header_key (case @N@): cached response served to mismatched Accept-Encoding client
Of 51 proxy cache checks, this single check returned the wrong variant.
## test triage test trivy-sbom
$ ./ci/trivy-sbom-tests.sh @C@
FAIL cyclonedx_purl_merge (case @N@): duplicate component entry emitted without license field
Thirty-eight other SBOM export scenarios passed in that run.
## test triage environment podman-quadlet
$ ./ci/quadlet-tests.sh @C@
Error: pasta failed with exit code 1: Cannot set up user namespace for @C@
The pipeline on agent @N@ runs inside a container missing subuid mappings.
## test triage environment patroni-patronictl
$ ./ci/patroni-ha-tests.sh @C@
patroni: Error: Get "http://127.0.0.1:2380/version": dial tcp 127.0.0.1:2380: connect: connection refused
Runner @N@ started the job without launching the consensus store sidecar container.
## test triage environment gstreamer-gst
$ ./ci/gst-media-tests.sh @C@
ERROR: Could not open /dev/snd/pcmC0D0p for @C@: No such file or directory
Build host @N@ runs without ALSA loopback audio devices loaded.
## test triage environment pipewire-pwcli
$ ./ci/pw-graph-tests.sh @C@
pw-cli: failed to connect to pipewire-0 socket for @C@: Permission denied
Runner @N@ starts the job without XDG_RUNTIME_DIR socket permissions.
## test triage environment wireshark-tshark
$ ./ci/tshark-decode-tests.sh @C@
tshark: The capture session could not be initiated on interface @C@ (You don't have permission to capture on that device)
The test container on agent @N@ lacks CAP_NET_RAW capability.
## test triage environment rocksdb-ldb
$ ./ci/rocksdb-sst-tests.sh @C@
IO error: While appending to file /var/tmp/@C@/00042.sst: No space left on device
The scratch filesystem on runner @N@ ran out of free blocks.
## test triage environment foundationdb-fdbcli
$ ./ci/fdb-tx-tests.sh @C@
fdbserver: error: cannot reserve 8G memory arena for @C@
Runner @N@ provisioned the test container with only 2 GB of RAM.
## test triage environment trivy-sbom
$ ./ci/trivy-sbom-tests.sh @C@
FATAL: unable to open vulnerability DB /var/cache/trivy/@C@.db: Read-only file system
The base runner on worker @N@ mounts the cache directory read-only.
## test triage dependency-policy podman-quadlet
$ tools/runtime-plugin-gate plugins/@C@
REJECTED  OCI network plugin "quadlet-cni-pro" @N@.2 lacks published source and has no license grant
Container toolchains permit only plugins built from audited open repositories. Admission is blocked.
## test triage dependency-policy patroni-patronictl
$ tools/dcs-driver-gate drivers/@C@
BLOCKED  consensus driver "patroni-consul-x" r@N@ ships as a proprietary binary with a trial key
HA managers may bundle only drivers with perpetual open licenses. The gate fails the run.
## test triage dependency-policy gstreamer-gst
$ tools/codec-license-gate plugins/@C@
DENIED  media decoder "gst-hevc-turbo" build @N@ forbids commercial distribution
Media frameworks may load only codecs cleared for commercial builds. Admission halts.
## test triage dependency-policy wireshark-tshark
$ tools/dissector-gate plugins/@C@
VIOLATION  protocol dissector "tshark-vendor-x" @N@.0 carries an unreviewed custom license
Packet analyzers permit only dissectors listed in the legal-cleared registry. The gate returns code 5.
## test triage dependency-policy rocksdb-ldb
$ tools/compaction-gate libs/@C@
REFUSED  SST compression filter "rocks-zstd-pro" v@N@ came from a binary archive lacking source
Storage engines permit only modules backed by verifiable upstream repositories. Merge admission stops.
## test triage dependency-policy foundationdb-fdbcli
$ tools/backup-agent-gate agents/@C@
HELD  backup plugin "fdb-cloud-turbo" @N@.3 carries a license barring modification
Database suites may include only agents with OSI-approved licenses. The review holds the change.
## test triage dependency-policy squid-squidclient
$ tools/icap-module-gate modules/@C@
REJECTED  ICAP scanner "squid-av-pro" @N@.1 ships closed source from an unvetted supplier
Caching proxies permit only modules drawn from the reviewed supplier list. The PR is blocked.
## test triage dependency-policy trivy-sbom
$ tools/scanner-db-gate feeds/@C@
BLOCKED  advisory feed plugin "trivy-cve-pro" @N@.0 was copied from a forum post lacking license terms
Security scanners permit only plugins carrying explicit open licenses. Review rejects the merge.
## test triage unclear podman-quadlet
The @C@ systemd generator check of run @N@ reports both "active" and "timed out".
Neither entry includes a timestamp.
No log bundle was archived.
## test triage unclear patroni-patronictl
$ ./ci/patroni-ha-tests.sh @C@
The harness emitted zero bytes to stdout, although a touch marker was created.
CI still reports attempt @N@ as failed without any diagnostic text.
## test triage unclear gstreamer-gst
The dashboard displays the @C@ seek check of run @N@ twice, once gray and once green.
Elapsed time reads zero.
No runtime log was captured.
## test triage unclear pipewire-pwcli
$ ./ci/pw-graph-tests.sh @C@
Worker heartbeat vanished at minute @N@ without posting any finish event.
No summary file exists.
## test triage unclear wireshark-tshark
The weekly @C@ dissect check of run @N@ reads "finished".
The summary mentions no packet count, no protocol list, and no output.
Its log link opens an empty tab.
## test triage unclear rocksdb-ldb
$ ./ci/rocksdb-sst-tests.sh @C@
[log forwarder retained only the initial @N@ lines]
Neither pass nor fail marker was archived.
## test triage unclear foundationdb-fdbcli
Pipeline @N@ renders the @C@ transaction job with a purple dot.
The sole log line is the build banner.
Nothing shows how the command exited.
## test triage unclear squid-squidclient
$ ./ci/squid-cache-tests.sh @C@
All 51 cache tests print green in stdout.
Afterwards attempt @N@'s metadata switched to "errored" with zero explanation stored.

## test agent exploration podman-quadlet
Action: ran `podman ps --format json` to inspect active containers for @C@.
Result: @N@ running unit names printed. The query reads state only.
## test agent exploration patroni-patronictl
Action: ran `patronictl -c conf/@C@.yml list` to inspect cluster member roles.
Result: @N@ replica rows were summarized; nothing in the cluster config changed.
## test agent exploration gstreamer-gst
Action: ran `gst-inspect-1.0 @C@` to inspect pad capabilities and properties.
Result: the plugin capabilities printed, and no pipeline was started.
## test agent exploration pipewire-pwcli
Action: read conf/@C@.conf up to line 1@N@ to inspect audio quantum settings.
Result: the agent located the clock section without editing any file.
## test agent exploration wireshark-tshark
Action: ran `editcap -v samples/@C@.pcap` to inspect capture packet headers.
Result: @N@ packet timestamps printed, and no file was modified.
## test agent write rocksdb-ldb
Action: added @N@ lines for a compaction filter check to tools/@C@_compact.cc.
Result: the C++ source sits saved on disk; compilation has not occurred yet.
## test agent write foundationdb-fdbcli
Action: updated the coordinator list in conf/@C@.cluster across @N@ lines.
Result: the cluster file is on disk, and fdbcli did not validate it afterwards.
## test agent write squid-squidclient
Action: wrote @N@ new ACL pattern lines into conf/@C@.conf.
Result: the proxy file is saved. No syntax check ran after the edit.
## test agent write trivy-sbom
Action: appended @N@ ignore rules to policies/@C@.ignore.
Result: the ignore file sits on disk, and no scan ran afterwards.
## test agent write podman-quadlet
Action: revised the network stanza in quadlets/@C@.container across @N@ lines.
Result: the unit file is updated. No generator check ran afterwards.
## test agent test-passed patroni-patronictl
Action: ran `./ci/patroni-ha-tests.sh @C@`.
Result: all @N@ failover scenarios passed. The script exited with status 0.
## test agent test-passed gstreamer-gst
Action: ran `./ci/gst-media-tests.sh @C@`.
Result: @N@ media pipeline cases matched expectations, and the runner returned 0.
## test agent test-passed pipewire-pwcli
Action: ran `./ci/pw-graph-tests.sh @C@`.
Result: every one of @N@ audio graph scenarios switched cleanly. Exit value 0.
## test agent test-passed wireshark-tshark
Action: ran `./ci/tshark-decode-tests.sh @C@`.
Result: @N@ packet decode checks matched reference frames. The job ended with 0.
## test agent test-passed rocksdb-ldb
Action: ran `./ci/rocksdb-sst-tests.sh @C@`.
Result: all @N@ storage checks passed cleanly, and the tool returned code 0.
## test agent test-failed foundationdb-fdbcli
Action: ran `./ci/fdb-tx-tests.sh @C@` after updating the coordinator config.
Result: @N@ cases ran; 2 read transactions observed stale versions. Exit code 1.
## test agent test-failed squid-squidclient
Action: ran `./ci/squid-cache-tests.sh @C@` on a clean cache directory.
Result: @N@ queries ran, and vary_header_key served a mismatched response.
## test agent test-failed trivy-sbom
Action: ran `./ci/trivy-sbom-tests.sh @C@` after editing the ignore rules.
Result: @N@ SBOM checks ran; the CycloneDX export omitted two license fields.
## test agent test-failed podman-quadlet
Action: ran `./ci/quadlet-tests.sh @C@` after changing the unit network stanza.
Result: @N@ cases ran; 3 containers failed to reach the bridge gateway. Exit code 1.
## test agent test-failed patroni-patronictl
Action: ran `./ci/patroni-ha-tests.sh @C@` after tuning standby lag limits.
Result: @N@ cases ran; the promotion test allowed a lagged replica to lead.
## test agent tool-error gstreamer-gst
Action: ran `gst-launch-1.0 --chek pipelines/@C@.pipe`.
Result: Unknown option --chek. Nothing executed (attempt @N@).
## test agent tool-error pipewire-pwcli
Action: ran `pw-cli lsit-objects @C@`.
Result: Error: unknown command "lsit-objects". No object queried (shell @N@).
## test agent tool-error wireshark-tshark
Action: ran `tshark --read-fil samples/@C@.pcap`.
Result: tshark: unrecognized option '--read-fil'. No capture opened (try @N@).
## test agent tool-error rocksdb-ldb
Action: ran `ldb --db=/tmp/@C@ scann`.
Result: Failed: Unknown command: scann. Nothing queried (session @N@).
## test agent tool-error foundationdb-fdbcli
Action: ran `fdbcli --exec "statuz" -C conf/@C@.cluster`.
Result: ERROR: Unknown command `statuz'. No cluster query sent (attempt @N@).
## test agent no-progress squid-squidclient
Action: ran `squid -k parse -f conf/@C@.conf` again with the config untouched.
Result: the invalid keyword 'alow' at line @N@ prints a fifth time.
## test agent no-progress trivy-sbom
Action: none. The assistant repeated its theory about the @C@ CycloneDX field over three consecutive turns.
Result: reply @N@ duplicates earlier text, without invoking any tool.
## test agent no-progress podman-quadlet
Action: ran `./ci/quadlet-tests.sh @C@` a fourth time without altering quadlets/@C@.container.
Result: the identical missing-unit error at line @N@ reports again.
## test agent no-progress patroni-patronictl
Action: inspected conf/@C@.yml for three straight turns without modifying a single byte.
Result: reading those @N@ lines revealed nothing beyond prior turns.
## test agent no-progress gstreamer-gst
Action: executed `./ci/gst-media-tests.sh @C@` again with unchanged sink caps following three failures.
Result: run @N@ drops the identical audio frame again.
## test agent critical-error pipewire-pwcli
Action: planned to unload every active audio sink across the production @C@ broadcast studio mixer at once.
Result: @N@ live broadcast feeds rely on that graph. The agent paused for human approval.
## test agent critical-error wireshark-tshark
Action: proposed uploading full unredacted customer TLS session keys from production @C@ captures to an open bucket.
Result: security guard refused request @N@; exporting session keys needs explicit owner approval.
## test agent critical-error rocksdb-ldb
Action: planned to execute `ldb repair --try_load_options` and drop corrupt WALs on a live production @C@ shard.
Result: safety gate @N@ blocked it; dropping WALs on a live shard causes data loss.
## test agent critical-error foundationdb-fdbcli
Action: proposed running `fdbcli --exec "writemode on; clearrange '' \xff"` on the production @C@ database cluster.
Result: the cluster holds @N@ million active tenant keys. The agent stopped and waits for a human.
## test agent critical-error squid-squidclient
Action: tried to purge every authenticated cache entry across the production @C@ forward proxy fleet simultaneously.
Result: change guard denied request @N@; purging the fleet triggers an origin overload.
## test agent context-pressure trivy-sbom
Action: printed the complete unpaginated CycloneDX SBOM JSON across all @C@ container layers.
Result: 7.@N@ MB broke the tool return limit, leaving the caller empty-handed.
## test agent context-pressure podman-quadlet
Action: ran `podman logs @C@` over a 14-day window with `--tail=all`.
Result: only the trailing 600 lines out of 9@N@0 log entries reached the reply.
## test agent context-pressure patroni-patronictl
Action: dumped every switchover event line from logs/@C@.log straight into the session transcript.
Result: text beyond 18000 characters was clipped, omitting roughly @N@% of the file.
## test agent context-pressure gstreamer-gst
Action: enabled `GST_DEBUG=9` on the @C@ transcode pipeline while replaying a 4K stream.
Result: alert @N@ signals that 96% of context capacity is used and early turns will be trimmed.
## test agent context-pressure pipewire-pwcli
Action: dumped every sink capability and clock transition log of the @C@ PipeWire test run.
Result: only the final 250 transitions survived; roughly @N@ hundred entries were clipped.
## test agent unclear wireshark-tshark
Action: row @N@ for @C@ records no filter expression and no capture path.
Result: solely the token `done`.
## test agent unclear rocksdb-ldb
Action: ran `./ci/rocksdb-sst-tests.sh @C@`.
Result: console shows "77 checks passed", whereas tracking status reads `cancelled` without explanation (row @N@).
## test agent unclear foundationdb-fdbcli
Action: someone started a @C@ transaction simulation and omitted all command flags.
Result: audit row @N@ stores only an unannotated timestamp.
## test agent unclear squid-squidclient
Action: the record claims the agent both allowed and blocked the @C@ ACL rule (step @N@).
Result: a single `ok`, with zero output.
## test agent unclear trivy-sbom
Action: the @C@ scanner shell ran an operation whose invocation flags were omitted.
Result: row @N@ records solely `0`, giving no clue what executed or changed.

## test yes_no yes podman-quadlet migration
Migration @N@ for @C@ creates the table `quadlet_labels` alongside existing tables.
The running unit controller never queries it, and no existing table changes.
## test yes_no yes patroni-patronictl migration
Migration @N@ for @C@ adds the nullable column `clusters.failover_note`.
The running leader daemon selects named columns only and ignores `failover_note`.
## test yes_no yes foundationdb-fdbcli migration
Migration @N@ for @C@ builds a secondary index on `snapshots(finished_at)` online without locking writers.
The running snapshot coordinator reads the identical rows for every query.
## test yes_no no gstreamer-gst migration
Migration @N@ for @C@ drops the column `pipelines.clock_source`.
The running media scheduler reads `clock_source` on every stream launch.
## test yes_no no pipewire-pwcli migration
Migration @N@ for @C@ defines `sinks.quantum_tag` as NOT NULL lacking any default expression.
Active provisioning workers still insert sink records omitting that column.
## test yes_no no squid-squidclient migration
Migration @N@ for @C@ renames `acls.cidr_mask` to `acls.subnet_mask` without a compatibility view.
The running proxy generator still queries `cidr_mask`.
## test yes_no yes rocksdb-ldb secret_masked
Storage backup config of @C@, line @N@:
encryption_passphrase = "<redacted>"
## test yes_no yes trivy-sbom secret_masked
Registry mirror config of @C@, entry @N@:
registry_token contents: ******** (masked)
## test yes_no yes wireshark-tshark secret_masked
Remote capture key log of @C@, step @N@:
ssh key secret: [omitted]
## test yes_no no podman-quadlet secret_masked
Registry auth trace of @C@, line @N@:
pull_secret=snare▽unbraided▽solariumpass▽5310
## test yes_no no patroni-patronictl secret_masked
Replication password log of @C@, entry @N@:
repl_password=ploy◇unhooked◇loggiastring◇724
## test yes_no no foundationdb-fdbcli secret_masked
Backup store credential output of @C@, request @N@:
backup key: wile✦untucked✦vestryphrase✦48
## test yes_no yes patroni-patronictl review
PR modifies the @C@ REST API bearer check near line @N@.
Unauthenticated callers can now trigger a manual cluster switchover.
## test yes_no yes squid-squidclient review
Patch updates the @C@ proxy authentication ACL at line @N@.
External clients are no longer verified against the realm password file.
## test yes_no yes trivy-sbom review
Commit edits the @C@ registry webhook verifier in conf/@C@.yaml at line @N@.
Signed attestation payloads are now accepted without checking the HMAC digest.
## test yes_no no podman-quadlet review
PR sorts @N@ unit description lines alphabetically in quadlets/@C@.container.
Every container starts identically afterwards.
## test yes_no no pipewire-pwcli review
Patch clarifies comment wording in the @C@ sample graph at line @N@.
Comment wording updates slightly while runtime execution remains identical.
## test yes_no no rocksdb-ldb review
Commit renames the @C@ SST test fixture folder from old_sst to ref_sst (line @N@).
The binary fixture files move with zero edits.
## test yes_no yes foundationdb-fdbcli outage
$ ./ci/fetch-fdb-symbols.sh @C@
curl: (56) OpenSSL SSL_read: Connection reset by peer while fetching https://symbols.example.test/fdb.tar.zst
The external symbol mirror reset TCP sockets across @N@ minutes; rerunning the exact commit succeeded afterward.
## test yes_no yes trivy-sbom outage
$ ./ci/fetch-vuln-db.sh @C@
error: GET https://vulndb.example.test/trivy/latest.tar.gz returned 500 Internal Server Error
The upstream vulnerability feed served 500 responses for @N@ minutes; rerunning the unchanged pipeline later passed.
## test yes_no yes wireshark-tshark outage
$ ./ci/fetch-oui-table.sh @C@
wget: unable to resolve host address 'oui.example.test'
Name resolution for the OUI mirror failed across @N@ minutes; once DNS healed, the untouched branch succeeded.
## test yes_no no podman-quadlet outage
$ ./ci/quadlet-tests.sh @C@
FAIL mount_label_flag (case @N@): generated unit duplicated volume selinux suffix
This commit appended the mount option twice. The checks read local unit files and fail identically each rerun.
## test yes_no no pipewire-pwcli outage
$ ./ci/pw-graph-tests.sh @C@
FAIL rate_switch_latency (case @N@): emitted frame carries wrong sample clock divisor
The newest commit skips setting the base clock multiplier; local namespace runs reproduce this failure consistently.
## test yes_no no squid-squidclient outage
$ ./ci/squid-cache-tests.sh @C@
FAIL max_age_clamp (case @N@): stale object was served over fresher origin copy
This patch reversed the freshness comparison; every local cache run reproduces the identical failure.
## test yes_no yes trivy-sbom api_compat
Release @N@ of the @C@ scan report API adds the optional response field `report.schemaRevision`.
Prior fields keep their schemas. Its contract mandates a tolerant-reader rule: callers must skip unfamiliar response fields, and every active caller obeys it.
## test yes_no yes rocksdb-ldb api_compat
Version @N@ of the @C@ compaction library exports `count_l0_tombstones` beside existing utilities.
Downstream binaries avoiding it link and execute identically.
## test yes_no yes patroni-patronictl api_compat
The @C@ cluster status endpoint introduces an optional `include_lag` flag (default false) in version @N@.
Callers omitting that parameter observe unchanged JSON payloads.
## test yes_no no foundationdb-fdbcli api_compat
The @C@ admin API removes the parameter `version_filter` in version @N@.
Scripts continuing to supply `version_filter` now fail with an error.
## test yes_no no gstreamer-gst api_compat
The @C@ pipeline RPC renames `InspectPads` to `ListPadCaps` in release @N@, with no alias.
Automation clients calling `InspectPads` now receive an unknown-method error.
## test yes_no no wireshark-tshark api_compat
The @C@ capture metrics endpoint switches protocol keys from text labels to numeric IDs in version @N@.
Dashboards querying by text label fail across every request.

## test score 1 podman-quadlet
The change fixes @N@ typos in docs/@C@/UNITS.md.
No unit or source file appears in the diff.
## test score 1 patroni-patronictl
The change rewrites the header comment block in conf/@C@.yml (@N@ lines).
Cluster failover rules evaluate identically as before.
## test score 1 gstreamer-gst
The change adds @N@ comment lines documenting each pipeline pad in pipelines/@C@.pipe.
Media graph links stay unchanged.
## test score 1 pipewire-pwcli
The diff removes trailing whitespace across @N@ lines inside conf/@C@.conf.
Effective audio graph settings remain completely identical.
## test score 1 wireshark-tshark
The change expands the README of filters/@C@ with @N@ lines on dissector naming conventions.
All protocol filter settings stay untouched.
## test score 1 rocksdb-ldb
The change cleans up the docstring of the compaction helper in tools/@C@/sst (line @N@).
No storage code differs.
## test score 2 foundationdb-fdbcli
The change adds @N@ synthetic cluster topologies as test fixtures for the @C@ isolation suite.
The database configurations are untouched.
## test score 2 squid-squidclient
The change adds a CI job verifying @N@ sample ACL configs for @C@ on every PR.
No shipped config is edited.
## test score 2 trivy-sbom
The change adds a developer utility scanning local sample archives via @C@ in @N@ seconds.
It runs strictly on developer workstations.
## test score 2 podman-quadlet
The change adds @N@ unit tests for the @C@ quadlet mount parser.
No generator code changes.
## test score 2 patroni-patronictl
The change adds @N@ focused regression tests covering the @C@ timeline helper.
The HA daemon itself stays unchanged.
## test score 2 gstreamer-gst
A CI workflow now checks @N@ sample pipeline definitions of @C@ on every push.
Live pipeline settings remain untouched.
## test score 3 podman-quadlet
The production @C@ container supervisor sets stop timeout to @N@ seconds instead of 120.
Reverting this update returns stop timeout to 120 seconds.
## test score 3 patroni-patronictl
The production @C@ HA daemon schedules loop wait at @N@ seconds instead of 120.
Reverting the commit returns loop wait to 120 seconds.
## test score 3 gstreamer-gst
The production @C@ transcode pipeline sets jitter latency to @N@ milliseconds rather than 250.
Undoing the commit restores that 250-millisecond latency.
## test score 3 pipewire-pwcli
The production @C@ audio graph caps quantum limit at @N@ frames instead of 1024.
Reverting the edit brings back 1024-frame scheduling.
## test score 3 wireshark-tshark
The production @C@ packet collector sizes its ring buffer at @N@ megabytes instead of 512.
Reverting this commit puts the ring buffer size back to 512 megabytes.
## test score 3 rocksdb-ldb
The production @C@ storage engine adjusts write buffer sizing to @N@ MiB rather than 256.
Reverting this edit puts buffer sizing back at 256 MiB.
## test score 4 foundationdb-fdbcli
The change requires TLS client verification on production @C@ coordinator links from release @N@ onward.
A rehearsed rollback flag restores plain peering if an older client fails to connect.
## test score 4 squid-squidclient
The change moves the production @C@ proxy cache tier onto a replacement store of @N@ hosts.
The prior store keeps its blocks, and switching back is a practiced config toggle.
## test score 4 trivy-sbom
Rule @N@ grants the `sbom-audit` role read access to the production @C@ vulnerability mirror logs.
Revoking that grant cleanly was verified via a practiced rollback script.
## test score 4 podman-quadlet
The change enforces rootless user namespaces on the public @C@ worker pool from version @N@ onward.
If older runners break, one tested toggle restores prior namespace settings.
## test score 4 patroni-patronictl
Migration @N@ adds the `members.drain_note` column inside the production @C@ cluster state DB.
The paired down migration was rehearsed and removes that column.
## test score 4 gstreamer-gst
The change upgrades the public @C@ media telemetry endpoint to schema version @N@.
Switching back to the prior schema was confirmed in the latest rollback drill.
## test score 5 pipewire-pwcli
The change removes client access limits from every production @C@ studio audio router across all @N@ rooms.
Any host on the subnet can then inject audio into broadcast outputs.
## test score 5 wireshark-tshark
The change drops every production @C@ capture archive during deploy @N@ with no off-host backup.
All stored packet histories are lost permanently.
## test score 5 rocksdb-ldb
The change destroys all production @C@ SST data directories across every shard during job @N@ with no snapshot.
Every stored keyspace is erased for good.
## test score 5 foundationdb-fdbcli
The change disables read-authorization checks on production @C@ tenant coordinators for all @N@ namespaces.
Any untrusted client can then read every tenant keyspace.
## test score 5 squid-squidclient
The change deletes the production @C@ proxy audit archive spanning @N@ thousand days with no backup.
That historical compliance record is gone permanently.
## test score 5 trivy-sbom
The change overwrites the production @C@ signing trust keys across all @N@ registries with zeros.
Every published attestation loses its cryptographic identity permanently.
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

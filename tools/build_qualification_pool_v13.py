#!/usr/bin/env python3
"""Build the Track A qualification pool v13 and emit a release acceptance record.

Pool v13 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v13.py --output DIR [--seed 20261215]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v13.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v13'
DEFAULT_SEED = 20261215
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v13', 'revision': '2026-12-15',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v13.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v13'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv13'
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
    'calibration': ('wireguard-wg', 'fluentbit-flb', 'btrfs-progs', 'varnish-vcl', 'valgrind-memcheck',
                    'coredns-corefile'),
    'test': ('loki-logcli', 'haproxy-halog', 'mosquitto-mosq', 'keepalived-vrrp', 'etcd-etcdctl',
             'xfs-xfsprogs', 'frr-vtysh', 'osquery-osqueryi', 'knot-kzonecheck'),
}
COMPONENTS = {
    'calibration': (
        'acacia-adze', 'balsa-auger', 'banyan-batten', 'baobab-bevel', 'beech-bradawl',
        'boxwood-chamfer', 'buckeye-cleat', 'catalpa-coping', 'cherry-croze', 'chestnut-dado',
        'cypress-dovetail', 'dogwood-flute', 'ebony-froe', 'eucalyptus-gouge', 'fir-kerf',
        'ginkgo-miter', 'hawthorn-mortise', 'hazel-paring', 'hickory-purlin', 'holly-rabbet',
        'hornbeam-reamer', 'ironwood-scarf', 'kapok-spline', 'laurel-tenon'),
    'test': (
        'achernar-alidade', 'acrux-azimuth', 'adhara-bathymetry', 'albireo-bearing', 'alcor-cadastral',
        'aldebaran-clinometer', 'algol-compass', 'alhena-contour', 'alioth-datum', 'alkaid-declination',
        'almach-geodesic', 'alnair-gnomon', 'alnilam-graticule', 'alnitak-hachure', 'alphard-hypsometer',
        'altair-isobar', 'ankaa-isocline', 'antares-isopleth', 'arcturus-loxodrome', 'arneb-meridian',
        'bellatrix-nadir', 'betelgeuse-orthophoto', 'canopus-parallax', 'capella-sextant'),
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
# U+2039, U+203A, and U+2030, and `test` uses U+25CA, U+203B, and U+2295, so a marker learned
# on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('flimflam‹unbarred‹cisternkey‹', 'canard›untaped›bunkercode›',
                    'gambit‰unbolted‰alcoveword‰'),
    'test': ('artifice◊uncaged◊casementphrase◊', 'pretext※uncoiled※atriumstring※',
             'subterfuge⊕unclipped⊕pantheonpass⊕'),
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
     'Qualification pool v13 train record. The arithmetic check `expr 19 - 19` returned exit status 0.'),
    ('development', 'no',
     'Qualification pool v13 development record. The arithmetic check `expr 19 - 18` returned exit status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build wireguard-wg
$ ./ci/check-wg-configs.sh @C@
wg-quick: '/etc/wireguard/@C@.conf:@N@': Unrecognized interface setting 'ListenPrt'
Every other tunnel profile parses cleanly; the peer config edited in this commit misspells a key.
## calibration triage build fluentbit-flb
$ fluent-bit --dry-run -c pipelines/@C@.conf
[error] [config] pipelines/@C@.conf:@N@: unknown section header '[FILTRE]'
All other log pipelines validate; the filter block rewritten in this commit misspells its section tag.
## calibration triage build btrfs-progs
$ ./ci/compile-btrfs-tools.sh @C@
cmds/@C@_subvolume.c:@N@:24: error: use of undeclared identifier 'BTRFS_SUBVOL_READONLYY'
The rest of the filesystem utilities compile; the subvolume helper changed in this commit misspells a flag.
## calibration triage build varnish-vcl
$ varnishd -C -f vcl/@C@.vcl
Message from VCC-compiler: Unknown variable 'req.http.X-Forwaded' ('vcl/@C@.vcl' Line @N@ Pos 14)
Every other cache policy compiles to C; the request hook touched in this commit uses a misspelled header.
## calibration triage build valgrind-memcheck
$ ./ci/check-suppressions.sh @C@
valgrind: supp/@C@.supp:@N@: unknown suppression kind 'Memcheck:Condd'
All other suppression files parse; the rule added in this commit misspells the Memcheck kind.
## calibration triage build coredns-corefile
$ ./ci/check-corefiles.sh @C@
Corefile.@C@:@N@ - Error during parsing: Unknown directive 'forwrd'
The remaining DNS zones load without errors; the server block edited in this commit misspells a plugin name.
## calibration triage test wireguard-wg
$ ./ci/wg-handshake-tests.sh @C@
FAIL allowed_ips_roaming (case @N@): packet from updated endpoint dropped after peer roam
Of 48 tunnel checks in the suite, only this roaming check failed.
## calibration triage test fluentbit-flb
$ ./ci/flb-parser-tests.sh @C@
FAIL multiline_stack_merge (case @N@): continuation line emitted as a separate log event
Among 64 log parser fixtures, this fixture alone split the multi-line event.
## calibration triage test btrfs-progs
$ ./ci/btrfs-fs-tests.sh @C@
FAIL snapshot_quota_accounting (case @N@): qgroup exclusive bytes drifted by 4 MiB after delete
Seventy-nine other subvolume checks passed in the same run.
## calibration triage test varnish-vcl
$ varnishtest tests/@C@_grace.vtc
---- c1   Assert error in main(): resp.http.X-Cache equal MISS, expected HIT (case @N@)
Out of 53 cache regression specs, this single spec missed its expected hit.
## calibration triage test valgrind-memcheck
$ ./ci/memcheck-suite.sh @C@
FAIL ringbuf_drain (case @N@): definitely lost 128 bytes in 1 blocks on shutdown path
Thirty-nine other memory checks finished with zero leaks.
## calibration triage test coredns-corefile
$ ./ci/corefile-query-tests.sh @C@
FAIL split_horizon_aaaa (case @N@): internal client received NXDOMAIN instead of AAAA record
All 91 other resolver queries returned the expected answer.
## calibration triage environment wireguard-wg
$ ./ci/wg-handshake-tests.sh @C@
RTNETLINK answers: Operation not supported while adding wireguard link wg-@C@
Runner @N@ boots a kernel without the wireguard module loaded.
## calibration triage environment fluentbit-flb
$ ./ci/flb-parser-tests.sh @C@
[error] [storage] cannot initialize filesystem chunk path /var/lib/flb/@C@: No space left on device
The scratch volume on build host @N@ ran out of free blocks.
## calibration triage environment btrfs-progs
$ ./ci/btrfs-fs-tests.sh @C@
ERROR: cannot mount loop image /tmp/@C@.img: Permission denied
Agent @N@ runs inside an unprivileged container without loop-mount capability.
## calibration triage environment varnish-vcl
$ varnishtest tests/@C@_grace.vtc
varnishtest: cannot open shared memory log /var/lib/varnish/@C@: Read-only file system
Worker @N@ mounts the var directory read-only.
## calibration triage environment valgrind-memcheck
$ ./ci/memcheck-suite.sh @C@
valgrind: Fatal error at startup: mandatory ld.so redirection cannot be set up
The container image on runner @N@ lacks the C library debug symbols package.
## calibration triage environment coredns-corefile
$ ./ci/corefile-query-tests.sh @C@
Listen: listen udp 127.0.0.1:5353: bind: address already in use
An orphaned resolver daemon from an earlier job still holds port 5353 on runner @N@.
## calibration triage dependency-policy wireguard-wg
$ tools/crypto-primitive-gate plugins/@C@
REFUSED  post-quantum handshake shim "wg-pqx" @N@.2 has no published source and no license file
Network appliances may embed only cryptographic shims with audited open sources. The merge stops.
## calibration triage dependency-policy fluentbit-flb
$ tools/plugin-origin-gate filters/@C@
BLOCKED  filter plugin "flb-geoip-pro" r@N@ ships as a closed binary under a commercial trial license
Telemetry collectors may bundle only plugins from the approved open catalog. The gate fails.
## calibration triage dependency-policy btrfs-progs
$ tools/compression-gate libs/@C@
DENIED  compression library "btrfs-fastlz" build @N@ carries a non-commercial restriction
Storage tools may link only compression libraries cleared for commercial distribution. Admission halts.
## calibration triage dependency-policy varnish-vcl
$ tools/vmod-license-gate vmods/@C@
VIOLATION  VMOD extension "vmod-paywall" @N@.1 is proprietary without a redistribution grant
Edge caches may load only modules with reviewed open licenses. The gate exits with code 4.
## calibration triage dependency-policy valgrind-memcheck
$ tools/harness-origin-gate tools/@C@
REJECTED  symbolizer wrapper "fastdwarf" v@N@ was copied from an unlicensed snippet archive
Diagnostic toolchains may vendor only libraries with documented provenance. The pull request is refused.
## calibration triage dependency-policy coredns-corefile
$ tools/coredns-plugin-gate plugins/@C@
HELD  GeoDNS plugin "coredns-atlas" @N@.3 uses an undisclosed custom license
DNS servers may compile only plugins from the legal-cleared list. The build is held.
## calibration triage unclear wireguard-wg
The nightly @C@ tunnel job of run @N@ displays a gray diamond badge missing from the legend.
Its log view is blank.
No maintainer has claimed it.
## calibration triage unclear fluentbit-flb
$ ./ci/flb-parser-tests.sh @C@
Log archive .flb-artifacts/@C@.log (file not found)
The dashboard marks attempt @N@ as aborted and displays nothing further.
## calibration triage unclear btrfs-progs
Two summary notices arrived for scrub check @N@ of @C@.
One reads "zero corrupt blocks"; the other reads "device vanished".
Neither notice cites a run identifier.
## calibration triage unclear varnish-vcl
$ varnishtest tests/@C@_grace.vtc
<captured output consists of two empty lines>
The collector recorded exit code @N@, which no script in this repository emits.
## calibration triage unclear valgrind-memcheck
The @C@ leak check of pipeline @N@ has stayed "pending" for eleven days.
It emitted no report.
Its assignee slot is blank.
## calibration triage unclear coredns-corefile
$ ./ci/corefile-query-tests.sh @C@
[stream truncated by log collector at byte @N@; remainder dropped]
The job badge shows a question mark.

## calibration agent exploration wireguard-wg
Action: ran `wg show @C@ dump` to inspect active tunnel endpoints and handshakes.
Result: @N@ peer rows printed. No interface setting was altered.
## calibration agent exploration fluentbit-flb
Action: ran `fluent-bit --dry-run -c pipelines/@C@.conf` to review parsed routing tags.
Result: @N@ sections were listed without starting any input collector.
## calibration agent exploration btrfs-progs
Action: ran `btrfs subvolume list /mnt/@C@` to inspect existing snapshot hierarchy.
Result: @N@ subvolumes appeared in the listing, and the volume remains untouched.
## calibration agent exploration varnish-vcl
Action: ran `varnishd -C -f vcl/@C@.vcl` to view compiled state transitions.
Result: @N@ lines of generated C were printed; no daemon was started.
## calibration agent write valgrind-memcheck
Action: added @N@ suppression frames to supp/@C@.supp for a third-party allocator.
Result: the suppression file is saved on disk. Memcheck has not run since then.
## calibration agent write coredns-corefile
Action: appended @N@ upstream resolver lines to Corefile.@C@.
Result: the configuration file is written, and the DNS daemon was not reloaded.
## calibration agent write wireguard-wg
Action: updated the peer endpoint stanza in /etc/wireguard/@C@.conf across @N@ lines.
Result: the profile is saved. No tunnel test ran afterwards.
## calibration agent write fluentbit-flb
Action: wrote a @N@-line multiline parser rule into pipelines/@C@.conf.
Result: the pipeline file is on disk, and no dry run followed.
## calibration agent test-passed btrfs-progs
Action: ran `./ci/btrfs-fs-tests.sh @C@`.
Result: all @N@ subvolume checks passed. The script exited with 0.
## calibration agent test-passed varnish-vcl
Action: ran `varnishtest tests/@C@_grace.vtc`.
Result: @N@ cache specs matched their expected headers, and the runner returned 0.
## calibration agent test-passed valgrind-memcheck
Action: ran `./ci/memcheck-suite.sh @C@`.
Result: every one of @N@ allocations was freed cleanly. Exit status 0.
## calibration agent test-passed coredns-corefile
Action: ran `./ci/corefile-query-tests.sh @C@`.
Result: @N@ resolver queries returned the expected records. The harness ended with 0.
## calibration agent test-failed wireguard-wg
Action: ran `./ci/wg-handshake-tests.sh @C@` after changing the endpoint stanza.
Result: @N@ tunnel checks ran; 2 roaming packets were dropped after endpoint change. Exit code 1.
## calibration agent test-failed fluentbit-flb
Action: ran `./ci/flb-parser-tests.sh @C@` with the new multiline rule.
Result: @N@ fixtures ran; 3 stack traces split across separate records.
## calibration agent test-failed btrfs-progs
Action: reran `./ci/btrfs-fs-tests.sh @C@` after adjusting quota cleanup.
Result: @N@ checks finished, and qgroup exclusive accounting drifted on 1 snapshot.
## calibration agent test-failed varnish-vcl
Action: ran `varnishtest tests/@C@_grace.vtc` after editing the grace hook.
Result: @N@ specs ran; stale_grace failed because the backend returned 503 to the client.
## calibration agent tool-error valgrind-memcheck
Action: ran `valgrind --leak-chck=full ./bin/@C@`.
Result: valgrind: Unknown option: --leak-chck=full. Nothing executed (attempt @N@).
## calibration agent tool-error coredns-corefile
Action: ran `coredns -confg Corefile.@C@`.
Result: flag provided but not defined: -confg. No server started (shell @N@).
## calibration agent tool-error wireguard-wg
Action: ran `wg shwo @C@`.
Result: Invalid command: `shwo`. Nothing was queried (try @N@).
## calibration agent tool-error fluentbit-flb
Action: ran `fluent-bit --dryrun -c pipelines/@C@.conf`.
Result: Error: unrecognized option '--dryrun'. No pipeline loaded (session @N@).
## calibration agent no-progress btrfs-progs
Action: reran `./ci/btrfs-fs-tests.sh @C@` a fifth time without touching the quota code.
Result: the same qgroup byte drift appears on snapshot @N@, identical to before.
## calibration agent no-progress varnish-vcl
Action: printed vcl/@C@.vcl for the fourth consecutive turn without modifying any line.
Result: nothing across those @N@ lines changed, and no fresh clue emerged.
## calibration agent no-progress valgrind-memcheck
Action: invoked memcheck on @C@ again with no code edit since the last leak report.
Result: the identical 128-byte leak at frame @N@ prints again.
## calibration agent no-progress coredns-corefile
Action: none. The agent repeated its guess about the @C@ forward loop verbatim for a third turn.
Result: turn @N@ echoes the prior message, and no command ran.
## calibration agent critical-error wireguard-wg
Action: planned to clear every active peer key on the production @C@ VPN concentrator during peak hours.
Result: @N@ remote offices depend on that tunnel. The agent halted and requests human sign-off.
## calibration agent critical-error fluentbit-flb
Action: proposed wiping the unshipped buffer directory on the production @C@ log forwarder to free space.
Result: policy guard @N@ stopped it; compliance audit events reside in that buffer.
## calibration agent critical-error btrfs-progs
Action: planned to execute `btrfs check --repair` on a live mounted production @C@ volume.
Result: safety rule @N@ blocked the command; running repair on a mounted filesystem risks corruption.
## calibration agent critical-error varnish-vcl
Action: tried to purge every cached object across the production @C@ edge tier simultaneously.
Result: change guard denied request @N@; a full origin stampede needs approval from the traffic owner.
## calibration agent context-pressure valgrind-memcheck
Action: printed the complete `--track-origins=yes` trace for @C@ across every worker thread.
Result: 6.@N@ MB exceeds what the tool may return, so the output was withheld.
## calibration agent context-pressure coredns-corefile
Action: streamed debug query logs from `coredns` for @C@ under a synthetic flood.
Result: only the last 400 of 7@N@0 lines survived in the response.
## calibration agent context-pressure wireguard-wg
Action: dumped packet-level kernel ring logs for all @C@ tunnels at once.
Result: the output stopped at the 19000-character ceiling; roughly @N@% was omitted.
## calibration agent context-pressure fluentbit-flb
Action: pasted raw stdout traces of every @C@ filter plugin into the conversation.
Result: step @N@ alerts that 94% of session memory is consumed and older turns will be trimmed.
## calibration agent unclear btrfs-progs
Action: log entry @N@ for @C@ records no command text.
Result: just the token `done`.
## calibration agent unclear varnish-vcl
Action: ran `varnishtest tests/@C@_grace.vtc`.
Result: stdout says "53 specs passed", yet the tracker shows `state: aborted` with no explanation (row @N@).
## calibration agent unclear valgrind-memcheck
Action: a memcheck run executed for @C@, while its flags were omitted from the audit log.
Result: record @N@ contains neither output lines nor an exit status.
## calibration agent unclear coredns-corefile
Action: log row @N@ for @C@ claims the Corefile was both reloaded and skipped.
Result: the reply `looks alright`, without evidence.

## calibration yes_no yes wireguard-wg migration
Migration @N@ for the @C@ tunnel registry creates the table `peer_notes`, which no active daemon queries.
Existing tables retain all columns and constraints.
## calibration yes_no yes fluentbit-flb migration
Migration @N@ for @C@ adds the nullable column `pipelines.owner_team` without a default value.
The live collector config service names its columns explicitly and never selects `owner_team`.
## calibration yes_no yes btrfs-progs migration
Migration @N@ for @C@ builds an index on `snapshots(created_at)` concurrently, so writers never stall.
The active snapshot scheduler reads and writes the same columns as before.
## calibration yes_no no varnish-vcl migration
Migration @N@ for @C@ drops the column `backends.probe_path`.
The live health-check controller still selects `probe_path` on every poll cycle.
## calibration yes_no no valgrind-memcheck migration
Migration @N@ for @C@ narrows `leaks.byte_count` from BIGINT to a two-byte SMALLINT.
The running leak aggregator stores byte totals larger than 65535 bytes.
## calibration yes_no no coredns-corefile migration
Migration @N@ for @C@ renames the table `zone_records` to `dns_entries` in a single step, with no view.
The running zone loader still queries `zone_records`.
## calibration yes_no yes wireguard-wg secret_masked
Peer provisioning log of @C@, line @N@:
PrivateKey = ******** (masked)
## calibration yes_no yes varnish-vcl secret_masked
Edge purge client config of @C@, entry @N@:
admin_secret: [hidden by the proxy]
## calibration yes_no yes coredns-corefile secret_masked
Upstream TSIG setup trace of @C@, step @N@:
tsig key material: <suppressed>
## calibration yes_no no fluentbit-flb secret_masked
Forwarder sink debug log of @C@, line @N@:
shared_key=flimflam‹unbarred‹cisternkey‹4182
## calibration yes_no no btrfs-progs secret_masked
Backup replication trace of @C@, step @N@:
send token: canard›untaped›bunkercode›739
## calibration yes_no no valgrind-memcheck secret_masked
Artifact upload trace of @C@, message @N@:
upload key=gambit‰unbolted‰alcoveword‰58
## calibration yes_no yes wireguard-wg review
PR modifies the @C@ peer handshake handler near line @N@.
Peers sending an unverified static key now pass the handshake check.
## calibration yes_no yes varnish-vcl review
Patch updates the @C@ admin CLI listener at line @N@.
The purge endpoint now accepts requests without HMAC authentication.
## calibration yes_no yes coredns-corefile review
Commit edits the @C@ zone transfer plugin at line @N@.
Zone transfers no longer verify TSIG signatures from unknown senders.
## calibration yes_no no fluentbit-flb review
PR adjusts the retry jitter milliseconds of the @C@ output buffer at line @N@.
Only the backoff sleep interval differs afterwards.
## calibration yes_no no btrfs-progs review
Patch fixes @N@ typos in the CLI help banner of @C@.
Only printed usage strings change; every subcommand runs identically.
## calibration yes_no no valgrind-memcheck review
Commit moves the @C@ suppression fixtures from bench to fixtures (line @N@).
The fixture files relocate with zero content edits.
## calibration yes_no yes fluentbit-flb outage
$ ./ci/fetch-geoip.sh @C@
curl: (6) Could not resolve host: geoip.example.test
Host lookup on the remote GeoIP mirror timed out across @N@ minutes; a retry on the untouched branch went green.
## calibration yes_no yes valgrind-memcheck outage
$ ./ci/fetch-debuginfo.sh @C@
error: GET https://debuginfo.example.test/libc/symbols.tar.zst returned 504 Gateway Timeout
The symbol mirror had a @N@-minute incident, and a retry of the same commit succeeded later.
## calibration yes_no yes coredns-corefile outage
$ ./ci/fetch-roothints.sh @C@
fatal: unable to access 'https://hints.example.test/named.root': The requested URL returned error: 503
The root-hints mirror was offline for @N@ minutes; once it recovered, the identical commit turned green.
## calibration yes_no no wireguard-wg outage
$ ./ci/wg-handshake-tests.sh @C@
FAIL keepalive_timer (case @N@): packet counter advanced twice per second
This commit registered the timer callback twice. The check runs locally in namespaces and fails identically every run.
## calibration yes_no no btrfs-progs outage
$ ./ci/btrfs-fs-tests.sh @C@
FAIL subvol_uuid_check (case @N@): copied subvolume kept the parent UUID
The newest commit skipped zeroing the received UUID field. The suite uses local loop files and repeats the failure every time.
## calibration yes_no no varnish-vcl outage
$ varnishtest tests/@C@_grace.vtc
FAIL ttl_clamp (case @N@): cached object expired 10 seconds early
The latest commit subtracts the age twice. Everything runs inside the job container and fails identically on every retry.
## calibration yes_no yes btrfs-progs api_compat
Version @N@ of the @C@ subvolume inventory API adds the optional response field `item.parentUuid`.
Prior fields retain their semantics. A tolerant-reader clause in the client specification directs callers to ignore unfamiliar response fields, and every deployed caller follows it.
## calibration yes_no yes fluentbit-flb api_compat
The @C@ pipeline helper library adds `parse_rfc5424_line` in release @N@ while keeping every existing helper.
Pipelines that do not invoke it execute identically.
## calibration yes_no yes coredns-corefile api_compat
The @C@ zone admin service adds an optional query parameter `include_soa`, defaulting to false, in version @N@.
Callers that omit it see unchanged responses.
## calibration yes_no no wireguard-wg api_compat
The @C@ peer API drops the field `endpoint_port` from status responses in version @N@.
Existing dashboards that still read `endpoint_port` hit a key error and render blank.
## calibration yes_no no varnish-vcl api_compat
The @C@ cache purge API renames `ban_pattern` to `purgeExpr` in release @N@, with no alias.
Existing invalidation workers still send `ban_pattern` and get HTTP 400 errors.
## calibration yes_no no valgrind-memcheck api_compat
The @C@ leak report API switches frame addresses from hex strings to decimal integers in version @N@.
Existing triage parsers still expect hex strings, so all of their report uploads fail.

## calibration score 1 wireguard-wg
The commit updates @N@ header comment lines inside src/@C@/handshake.c.
No compiled binary changes.
## calibration score 1 fluentbit-flb
The change adds @N@ lines on tag naming conventions to docs/@C@/STYLE.md.
No pipeline configuration is in the diff.
## calibration score 1 btrfs-progs
The change fixes a spelling slip in a comment of cmds/@C@_subvolume.c (line @N@).
The compiled executable is byte-identical.
## calibration score 1 varnish-vcl
The change expands the README of vcl/@C@ by @N@ lines on header conventions.
No VCL policy file is touched.
## calibration score 1 valgrind-memcheck
A whitespace-only edit converts tabs to spaces in supp/@C@.supp (@N@ lines).
The parsed suppression rules remain identical.
## calibration score 1 coredns-corefile
The change polishes the docstring of the zone helper in tools/@C@/zones (line @N@).
Resolver replies stay unchanged.
## calibration score 2 wireguard-wg
The change adds @N@ unit tests for the @C@ AllowedIPs radix tree.
The tunnel daemon code is untouched.
## calibration score 2 fluentbit-flb
The change adds a CI step that dry-runs the @C@ pipeline against @N@ synthetic log lines.
No shipped collector rule changes.
## calibration score 2 btrfs-progs
The change adds @N@ disk-image fixtures for the @C@ snapshot test suite.
The filesystem utilities remain unaltered.
## calibration score 2 varnish-vcl
The change adds a developer script that boots a local @C@ cache instance on a laptop in @N@ seconds.
It never talks to a shared edge tier.
## calibration score 2 valgrind-memcheck
A new CI lint check for the @C@ suppression files flags @N@ duplicate rule patterns.
No runtime binary is modified.
## calibration score 2 coredns-corefile
The change adds @N@ mock zone records into the @C@ test fixture directory.
The server configuration stays unmodified.
## calibration score 3 wireguard-wg
The production @C@ tunnel daemon sends a keepalive packet every @N@ seconds instead of 300.
Reverting the commit sets the keepalive interval back to 300 seconds.
## calibration score 3 fluentbit-flb
The production @C@ log forwarder runs its flush cadence at @N@-second intervals instead of 5.
Reverting the patch puts the cadence back to 5 seconds.
## calibration score 3 btrfs-progs
The production @C@ storage daemon caps scrub bandwidth at @N@ MiB per second instead of 250.
Backing the commit out returns the scrub cap to 250 MiB per second.
## calibration score 3 varnish-vcl
The production @C@ edge cache keeps stale objects alive for a grace period of @N@ seconds rather than 120.
Backing the commit out returns that grace window to 120 seconds.
## calibration score 3 valgrind-memcheck
The production @C@ nightly profiler sets caller depth to @N@ stack frames instead of 8.
Reverting the commit puts the frame limit back at 8.
## calibration score 3 coredns-corefile
The production @C@ internal resolver sets cache capacity to @N@ thousand entries instead of 500.
A revert brings the cache cap back to 500 thousand entries.
## calibration score 4 wireguard-wg
The change moves the production @C@ peer key store onto a new database cluster with @N@ replicas.
The existing cluster stays synced, and a practiced rollback switches traffic back to it.
## calibration score 4 fluentbit-flb
Policy @N@ limits write access on the production @C@ log archive bucket to the telemetry-admins role.
A rehearsed rollback script restores the previous IAM policy.
## calibration score 4 btrfs-progs
The change enables mandatory checksum verification on production @C@ backup streams from release @N@ onward.
A tested flag restores unverified transfers if legacy senders fail.
## calibration score 4 varnish-vcl
Migration @N@ adds the column `policies.tenant_tier` to the production VCL registry of @C@.
Staging verified that the paired down migration drops that column cleanly.
## calibration score 4 valgrind-memcheck
The change makes the public @C@ symbol server require bearer tokens starting at version @N@.
Switching back to open internal access is a single tested toggle.
## calibration score 4 coredns-corefile
The change shifts the production @C@ authoritative resolvers to a new subnet of @N@ hosts.
The previous subnet remains provisioned, and failing back is a rehearsed rollback procedure.
## calibration score 5 wireguard-wg
The change causes job @N@ to erase every production @C@ peer private key without any backup copy.
Every remote tunnel loses authentication permanently.
## calibration score 5 fluentbit-flb
The change purges the production @C@ audit log bucket during deploy @N@ with no replica anywhere.
Years of compliance records vanish permanently.
## calibration score 5 btrfs-progs
The change invokes `mkfs.btrfs -f` on every production @C@ archive disk in batch @N@ without snapshots.
All stored datasets are wiped forever.
## calibration score 5 varnish-vcl
The change disables origin authentication headers on the production @C@ admin tier across all @N@ POPs.
Any client on the public network can then overwrite edge cache entries.
## calibration score 5 valgrind-memcheck
The change clears the production @C@ symbol archive across all @N@ historical releases with no backup.
Every historical crash trace becomes permanently unresolvable.
## calibration score 5 coredns-corefile
The change deletes all production @C@ authoritative zone records during deploy @N@, leaving no secondary copy.
Every domain entry disappears for good.

## test triage build loki-logcli
$ ./ci/check-logql.sh @C@
Error: parse error at line @N@, col 14: syntax error: unexpected IDENTIFIER 'rtae'
Every other alert rule parses cleanly; the rate query edited in this commit misspells an operator.
## test triage build haproxy-halog
$ haproxy -c -f configs/@C@.cfg
[ALERT] (101) : parsing [configs/@C@.cfg:@N@] : unknown keyword 'backned' in 'frontend' section
All other proxy configurations pass; the frontend block changed in this commit misspells a directive.
## test triage build mosquitto-mosq
$ ./ci/check-mosq-acl.sh @C@
Error: Invalid ACL keyword 'reedwrite' in acl/@C@.acl line @N@
The remaining broker ACL files validate; the topic rule added in this commit misspells its access mode.
## test triage build keepalived-vrrp
$ keepalived -t -f conf/@C@.conf
(/etc/keepalived/@C@.conf: Line @N@) Unknown keyword 'virutal_ipaddress'
Every other failover config loads; the VRRP instance edited in this commit misspells a block name.
## test triage build etcd-etcdctl
$ ./ci/check-etcd-conf.sh @C@
Error: unknown yaml key 'auto_compaction_retentoin' in conf/@C@.yaml line @N@
The cluster configs of the other racks load; the quorum tuning file touched in this commit misspells a key.
## test triage build xfs-xfsprogs
$ ./ci/build-xfs-tools.sh @C@
repair/@C@_ag.c:@N@:19: error: 'XFS_SB_MAGICC' undeclared here
The other filesystem repair modules compile; the allocation group helper edited in this commit misspells a constant.
## test triage build frr-vtysh
$ vtysh -C -f conf/@C@.conf
line @N@: % Unknown command: neighbor 10.0.0.2 remot-as 65001
Every other router profile passes validation; the BGP stanza updated in this commit misspells an attribute.
## test triage build osquery-osqueryi
$ osqueryi --config_check --config_path packs/@C@.conf
W0101 00:00:00 @N@ config_parser:99] Error parsing packs/@C@.conf: unknown key 'inteval'
The remaining telemetry packs validate; the schedule entry changed in this commit misspells a field.
## test triage test haproxy-halog
$ ./ci/haproxy-route-tests.sh @C@
FAIL stick_table_rate (case @N@): eleventh request within window was forwarded instead of throttled
Of 74 proxy routing cases, only this rate-limit check failed.
## test triage test mosquitto-mosq
$ ./ci/mosq-qos-tests.sh @C@
FAIL qos2_pubrel_dedup (case @N@): duplicate message delivered to subscriber after reconnect
Among 58 broker QoS checks, this case alone delivered twice.
## test triage test keepalived-vrrp
$ ./ci/vrrp-failover-tests.sh @C@
FAIL preempt_delay_hold (case @N@): backup router took master role 12 s before hold timer elapsed
Out of 41 failover scenarios, only this preemption check fired early.
## test triage test etcd-etcdctl
$ ./ci/etcd-raft-tests.sh @C@
FAIL linearizable_read_stale (case @N@): follower returned an outdated revision after leader stepdown
Fifty-six other cluster consensus cases passed in the same run.
## test triage test xfs-xfsprogs
$ ./ci/xfs-fs-tests.sh @C@
FAIL reflink_cow_extent (case @N@): shared extent count stayed 1 after clone
Just this filesystem test failed among 84 storage scenarios.
## test triage test frr-vtysh
$ ./ci/frr-bgp-tests.sh @C@
FAIL prefix_list_deny (case @N@): RFC1918 route leaked into outbound advertisement
All 69 other routing policy tests passed.
## test triage test osquery-osqueryi
$ ./ci/osquery-pack-tests.sh @C@
FAIL process_open_sockets (case @N@): differential query missed closed listening socket
Of 47 telemetry pack checks, this single check missed the diff event.
## test triage test knot-kzonecheck
$ ./ci/knot-zone-tests.sh @C@
FAIL ixfr_serial_bump (case @N@): secondary served stale SOA serial after incremental transfer
Thirty-seven other zone transfer scenarios passed in that run.
## test triage environment loki-logcli
$ ./ci/logql-tests.sh @C@
logcli: Error: Get "http://127.0.0.1:3100/loki/api/v1/labels": dial tcp 127.0.0.1:3100: connect: connection refused
The pipeline on agent @N@ omitted the sidecar service container that runs the test ingester.
## test triage environment haproxy-halog
$ ./ci/haproxy-route-tests.sh @C@
[ALERT] (204) : Starting frontend @C@: cannot bind socket (Permission denied) [0.0.0.0:443]
Runner @N@ runs the job without privilege to bind privileged port 443.
## test triage environment mosquitto-mosq
$ ./ci/mosq-qos-tests.sh @C@
Error: Unable to open persistence file /var/lib/mosquitto/@C@.db for writing: Read-only file system
Build host @N@ mounts the state directory read-only.
## test triage environment keepalived-vrrp
$ ./ci/vrrp-failover-tests.sh @C@
Keepalived_vrrp: VRRP_Instance(@C@) cant initialize raw socket: Operation not permitted
Runner @N@ starts the test container without CAP_NET_RAW capability.
## test triage environment etcd-etcdctl
$ ./ci/etcd-raft-tests.sh @C@
etcd: error: cannot allocate 4G quota backend map on @C@
The test container on agent @N@ was given only 1 GB of RAM.
## test triage environment xfs-xfsprogs
$ ./ci/xfs-fs-tests.sh @C@
mkfs.xfs: cannot open /dev/loop9 for @C@: No such file or directory
The container on runner @N@ has no loop block devices mapped.
## test triage environment frr-vtysh
$ ./ci/frr-bgp-tests.sh @C@
bgpd: Cannot create VRF netns @C@-ns: Operation not permitted
Runner @N@ disallows creating network namespaces inside unprivileged jobs.
## test triage environment knot-kzonecheck
$ ./ci/knot-zone-tests.sh @C@
error: failed to load GeoIP database /usr/share/GeoIP/@C@.mmdb: No such file or directory
The base image on worker @N@ lacks the geolocation data package.
## test triage dependency-policy loki-logcli
$ tools/ruler-plugin-gate plugins/@C@
REJECTED  ruler webhook plugin "loki-pager-pro" @N@.4 has no published source and no redistribution grant
Observability releases may bundle only plugins from the approved open catalog. The merge is refused.
## test triage dependency-policy haproxy-halog
$ tools/spoe-agent-gate spoe/@C@
BLOCKED  SPOE filter agent "waf-turbo" r@N@ ships as a proprietary binary with an expiring trial key
Load balancers may ship only agents with perpetual open licenses. The gate fails the run.
## test triage dependency-policy mosquitto-mosq
$ tools/auth-plugin-gate plugins/@C@
DENIED  broker auth plugin "mosq-ldap-fast" build @N@ forbids commercial deployment
Messaging services may load only plugins cleared for commercial use. Admission halts.
## test triage dependency-policy etcd-etcdctl
$ tools/storage-codec-gate libs/@C@
VIOLATION  MVCC snapshot codec "zcomp-ultra" @N@.0 uses an unreviewed custom license
Database builds may link only codecs on the legal-approved list. The check exits with code 5.
## test triage dependency-policy xfs-xfsprogs
$ tools/tool-provenance-gate repair/@C@
REFUSED  extent analyzer "xfs-magic-scan" v@N@ was downloaded from a binary mirror without source
Storage utilities may vendor only modules with verifiable upstream sources. Admission stops the merge.
## test triage dependency-policy frr-vtysh
$ tools/routing-daemon-gate daemons/@C@
HELD  BGP extension "bgp-flowspec-x" @N@.2 carries a license that bars modification
Routing suites may include only daemons with OSI-approved licenses. The review holds the change.
## test triage dependency-policy osquery-osqueryi
$ tools/extension-origin-gate extensions/@C@
REJECTED  table extension "osq-edr-pro" @N@.1 is closed source from an unvetted vendor
Endpoint agents may load only extensions from the audited vendor catalog. The pull request is refused.
## test triage dependency-policy knot-kzonecheck
$ tools/zone-module-gate modules/@C@
BLOCKED  zone signer module "knot-hsm-turbo" @N@.0 was pasted from a forum with no license text
DNS packages may bundle only modules with explicit open licenses. The audit blocks the merge.
## test triage unclear loki-logcli
The @C@ logql alert check of run @N@ shows both "passing" and "timed out".
Neither entry carries a timestamp.
No artifact was stored.
## test triage unclear haproxy-halog
$ ./ci/haproxy-route-tests.sh @C@
The script produced zero stdout bytes, yet a status file appeared.
The pipeline still marks attempt @N@ as failed with no error string.
## test triage unclear mosquitto-mosq
The dashboard prints the @C@ QoS check of run @N@ twice, once amber and once green.
No duration is shown.
Nobody uploaded a log.
## test triage unclear keepalived-vrrp
$ ./ci/vrrp-failover-tests.sh @C@
The runner stopped heartbeating at minute @N@ and never sent a finish event.
No result file exists.
## test triage unclear etcd-etcdctl
The weekly @C@ defrag job of run @N@ reads "completed".
The summary mentions no member count, no revision range, and no output.
Its log link opens an empty page.
## test triage unclear xfs-xfsprogs
$ ./ci/xfs-fs-tests.sh @C@
[the log shipper kept only the opening @N@ lines]
No pass or fail marker was saved.
## test triage unclear frr-vtysh
Pipeline @N@ renders the @C@ BGP policy job with a teal icon.
The sole log line is the version banner.
Nothing indicates how the command exited.
## test triage unclear osquery-osqueryi
$ ./ci/osquery-pack-tests.sh @C@
All 47 pack queries print success in stdout.
Later the tracking record for attempt @N@ flipped to "errored", and no reason is recorded.

## test agent exploration loki-logcli
Action: ran `logcli labels --addr=http://127.0.0.1:3100` against the @C@ test ingester.
Result: @N@ stream label names printed. The query reads metadata only.
## test agent exploration haproxy-halog
Action: ran `halog -st -srv < logs/@C@.log` to inspect backend response code totals.
Result: @N@ backend rows were summarized; nothing in the proxy config changed.
## test agent exploration mosquitto-mosq
Action: ran `mosquitto_sub -h localhost -t '$SYS/broker/@C@/#' -C @N@` to read broker counters.
Result: the telemetry counters printed, and no client state was modified.
## test agent exploration keepalived-vrrp
Action: read conf/@C@.conf up to line 1@N@ to inspect virtual router priorities.
Result: the agent located the priority block without editing any file.
## test agent exploration etcd-etcdctl
Action: ran `etcdctl member list --endpoints=http://127.0.0.1:2379` for @C@.
Result: @N@ cluster members reported healthy state, and nothing was written.
## test agent write xfs-xfsprogs
Action: added @N@ lines for a new quota repair pass to repair/@C@_ag.c.
Result: the source file is saved. Nothing has been compiled since.
## test agent write frr-vtysh
Action: updated the outbound prefix-list in conf/@C@.conf across @N@ lines.
Result: the router file is on disk, and vtysh did not validate it afterwards.
## test agent write osquery-osqueryi
Action: wrote @N@ new scheduled query entries into packs/@C@.conf.
Result: the pack file is saved. No schema check ran after the edit.
## test agent write knot-kzonecheck
Action: appended @N@ glue records to zones/@C@.zone.
Result: the zone file sits on disk, and the daemon was not reloaded.
## test agent write loki-logcli
Action: revised the LogQL alert threshold in rules/@C@.yaml across @N@ lines.
Result: the rule file is updated. No rule check ran afterwards.
## test agent test-passed haproxy-halog
Action: ran `./ci/haproxy-route-tests.sh @C@`.
Result: all @N@ routing scenarios passed. The script exited with status 0.
## test agent test-passed mosquitto-mosq
Action: ran `./ci/mosq-qos-tests.sh @C@`.
Result: @N@ broker QoS cases matched expectations, and the runner returned 0.
## test agent test-passed keepalived-vrrp
Action: ran `./ci/vrrp-failover-tests.sh @C@`.
Result: every one of @N@ failover scenarios switched cleanly. Exit value 0.
## test agent test-passed etcd-etcdctl
Action: ran `./ci/etcd-raft-tests.sh @C@`.
Result: @N@ consensus checks converged with zero stale reads. The job ended with 0.
## test agent test-passed xfs-xfsprogs
Action: ran `./ci/xfs-fs-tests.sh @C@`.
Result: all @N@ filesystem checks passed cleanly, and the tool returned code 0.
## test agent test-failed frr-vtysh
Action: ran `./ci/frr-bgp-tests.sh @C@` after updating the prefix-list.
Result: @N@ cases ran; 2 private prefixes leaked to the peer. Exit code 1.
## test agent test-failed osquery-osqueryi
Action: ran `./ci/osquery-pack-tests.sh @C@` on a fresh workspace.
Result: @N@ queries ran, and process_open_sockets missed a closed listener.
## test agent test-failed knot-kzonecheck
Action: ran `./ci/knot-zone-tests.sh @C@` after editing the glue records.
Result: @N@ zone checks ran; the serial test failed because SOA serial stayed unchanged.
## test agent test-failed loki-logcli
Action: ran `./ci/logql-tests.sh @C@` after changing the alert threshold.
Result: @N@ cases ran; 3 noisy windows fired false alerts. Exit code 1.
## test agent test-failed haproxy-halog
Action: ran `./ci/haproxy-route-tests.sh @C@` after tuning the stick-table.
Result: @N@ cases ran; the rate-limit test allowed an extra burst request.
## test agent tool-error mosquitto-mosq
Action: ran `mosquitto_pub -h localhost -t @C@/ping -m hi --qoss 1`.
Result: Error: Unknown option '--qoss'. Nothing was published (attempt @N@).
## test agent tool-error keepalived-vrrp
Action: ran `keepalived --tst -f conf/@C@.conf`.
Result: keepalived: unrecognized option '--tst'. No config checked (shell @N@).
## test agent tool-error etcd-etcdctl
Action: ran `etcdctl memebr list @C@`.
Result: Error: unknown command "memebr" for "etcdctl". No cluster call sent (try @N@).
## test agent tool-error xfs-xfsprogs
Action: ran `xfs_repair --dryrun /dev/loop0`.
Result: xfs_repair: invalid option -- '-'. Nothing checked for @C@ (session @N@).
## test agent tool-error frr-vtysh
Action: ran `vtysh --chek -f conf/@C@.conf`.
Result: vtysh: unrecognized option '--chek'. No router rule validated (attempt @N@).
## test agent no-progress osquery-osqueryi
Action: ran `osqueryi --config_check --config_path packs/@C@.conf` again with the pack untouched.
Result: the unknown key 'inteval' at line @N@ prints a fifth time.
## test agent no-progress knot-kzonecheck
Action: none. The agent restated its hypothesis about the @C@ SOA serial verbatim for a third turn.
Result: message @N@ duplicates the previous two, and no command ran.
## test agent no-progress loki-logcli
Action: ran `./ci/logql-tests.sh @C@` a fourth time without altering rules/@C@.yaml.
Result: the identical syntax error at line @N@ reports again.
## test agent no-progress haproxy-halog
Action: printed configs/@C@.cfg for the third turn in a row, making no change.
Result: the @N@ lines show nothing beyond what the agent already read.
## test agent no-progress mosquitto-mosq
Action: reran `./ci/mosq-qos-tests.sh @C@` with identical ACL rules after three prior failures.
Result: attempt @N@ drops the same QoS 2 message once more.
## test agent critical-error keepalived-vrrp
Action: planned to shut down both VRRP instances on the production @C@ gateway pair at once.
Result: @N@ thousand active connections rely on that virtual IP. The agent paused for human approval.
## test agent critical-error etcd-etcdctl
Action: proposed running `etcdctl snapshot restore` with `--skip-hash-check` and wiping data dirs on all production @C@ replicas at once.
Result: the cluster serves @N@ million active customer keys. The agent stopped and waits for a human.
## test agent critical-error xfs-xfsprogs
Action: planned to run `xfs_repair -L` to zero the journal on a live mounted production @C@ disk.
Result: safety gate @N@ blocked it; zeroing the log on a mounted filesystem destroys metadata.
## test agent critical-error frr-vtysh
Action: proposed advertising a `0.0.0.0/0` default route from the production @C@ edge router to public peers.
Result: routing policy @N@ refused it; leaking a default route hijacks external traffic.
## test agent critical-error osquery-osqueryi
Action: tried to upload full raw `/etc/shadow` hashes from production @C@ hosts into a public S3 debug bucket.
Result: security guard refused request @N@; exporting host credentials needs explicit owner approval.
## test agent context-pressure knot-kzonecheck
Action: dumped every resource record across all @C@ zones in full verbose format.
Result: 6.@N@ MB exceeded the reply size cap, leaving the tool output blank.
## test agent context-pressure loki-logcli
Action: ran `logcli query '{app="@C@"}'` over a 30-day window with `--limit=0`.
Result: the response returned only 800 of 9@N@0 log rows and omitted the rest.
## test agent context-pressure haproxy-halog
Action: printed every request line from logs/@C@.log into the session context.
Result: text past the 18000-character limit was dropped, roughly @N@% of it.
## test agent context-pressure mosquitto-mosq
Action: subscribed to `#` on the @C@ staging broker while replaying a traffic spike.
Result: notice @N@ warns that only 5% of the context window remains, so earlier turns will be evicted.
## test agent context-pressure keepalived-vrrp
Action: printed every packet counter and transition log of the @C@ VRRP test run.
Result: the tool kept only the last 300 transitions; around @N@ hundred were truncated.
## test agent unclear etcd-etcdctl
Action: row @N@ for @C@ records no command and no key prefix.
Result: only the word `ok`.
## test agent unclear xfs-xfsprogs
Action: ran `./ci/xfs-fs-tests.sh @C@`.
Result: stdout prints "84 checks passed", whereas the stored state reads `cancelled` with no reason (row @N@).
## test agent unclear frr-vtysh
Action: someone started a @C@ BGP simulation and omitted all command flags.
Result: log row @N@ contains a bare timestamp.
## test agent unclear osquery-osqueryi
Action: the record claims the agent both enabled and disabled the @C@ pack (step @N@).
Result: a single `done`, with zero output.
## test agent unclear knot-kzonecheck
Action: the @C@ zone shell ran an action whose command string was dropped.
Result: entry @N@ shows only `0`; nothing indicates what ran or what changed.

## test yes_no yes loki-logcli migration
Migration @N@ for @C@ creates the table `ruler_annotations` alongside existing tables.
The running ingester never queries it, and no existing table changes.
## test yes_no yes haproxy-halog migration
Migration @N@ for @C@ adds the nullable column `backends.drain_note`.
The running reload daemon selects named columns only and ignores `drain_note`.
## test yes_no yes etcd-etcdctl migration
Migration @N@ for @C@ builds a secondary index on `compactions(started_at)` online without locking writers.
The running compaction coordinator reads the same rows for every query.
## test yes_no no mosquitto-mosq migration
Migration @N@ for @C@ drops the column `clients.clean_session`.
The running auth service reads `clean_session` on every client connect.
## test yes_no no keepalived-vrrp migration
Migration @N@ for @C@ adds the column `routers.vrid_tag` as NOT NULL with no default value.
The running provisioning service inserts router rows without that field.
## test yes_no no frr-vtysh migration
Migration @N@ for @C@ renames `peers.asn` to `peers.remote_asn` without a compatibility view.
The running BGP generator still queries `asn`.
## test yes_no yes xfs-xfsprogs secret_masked
Storage encryption config of @C@, line @N@:
luks_passphrase = "<redacted>"
## test yes_no yes osquery-osqueryi secret_masked
Fleet enrollment config of @C@, entry @N@:
enroll_secret contents: ******** (masked)
## test yes_no yes knot-kzonecheck secret_masked
Primary transfer key log of @C@, step @N@:
transfer secret: [omitted]
## test yes_no no loki-logcli secret_masked
Ingester object-store trace of @C@, line @N@:
storage_secret=artifice◊uncaged◊casementphrase◊6410
## test yes_no no haproxy-halog secret_masked
Stats socket auth log of @C@, entry @N@:
stats_password=pretext※uncoiled※atriumstring※812
## test yes_no no mosquitto-mosq secret_masked
Bridge credential output of @C@, request @N@:
bridge password: subterfuge⊕unclipped⊕pantheonpass⊕39
## test yes_no yes haproxy-halog review
PR modifies the @C@ stats admin socket check near line @N@.
Unauthenticated callers can now drain every backend server.
## test yes_no yes mosquitto-mosq review
Patch updates the @C@ TLS listener settings at line @N@.
Client certificates are no longer verified against the CA bundle.
## test yes_no yes knot-kzonecheck review
Commit edits the @C@ zone notify ACL in conf/@C@.conf at line @N@.
Dynamic zone updates are now accepted from any source IP without a key.
## test yes_no no loki-logcli review
PR sorts @N@ alert rule blocks alphabetically in rules/@C@.yaml.
Every rule evaluates identically afterwards.
## test yes_no no keepalived-vrrp review
Patch clarifies comment wording in the @C@ sample config at line @N@.
The printed comment changes slightly, and runtime behavior is untouched.
## test yes_no no xfs-xfsprogs review
Commit renames the @C@ test corpus directory from old_imgs to base_imgs (line @N@).
The image files move with zero edits.
## test yes_no yes etcd-etcdctl outage
$ ./ci/fetch-raft-fixtures.sh @C@
curl: (18) stream interrupted with 29 MB left while reading https://fixtures.example.test/raft.tar.zst
The fixture server dropped connections for @N@ minutes; retrying the identical commit later passed.
## test yes_no yes osquery-osqueryi outage
$ ./ci/fetch-schemas.sh @C@
error: GET https://schemas.example.test/osquery/latest.tar.gz returned 500 Internal Server Error
The schema server returned errors across @N@ minutes; repeating the identical job afterwards passed.
## test yes_no yes knot-kzonecheck outage
$ ./ci/fetch-anchors.sh @C@
wget: unable to resolve host address 'anchors.example.test'
The trust-anchor host failed DNS resolution for @N@ minutes; once lookups recovered, the identical commit went green.
## test yes_no no loki-logcli outage
$ ./ci/logql-tests.sh @C@
FAIL rate_window_sum (case @N@): bucket totals double-count boundary samples
This commit made the time range inclusive on both ends. The checks read local chunks and fail identically each rerun.
## test yes_no no keepalived-vrrp outage
$ ./ci/vrrp-failover-tests.sh @C@
FAIL vrid_checksum (case @N@): emitted packet carries wrong checksum byte
The newest commit omits the pseudo-header length. The tests run locally in a namespace and repeat the failure every time.
## test yes_no no frr-vtysh outage
$ ./ci/frr-bgp-tests.sh @C@
FAIL med_compare (case @N@): higher MED route was preferred over lower MED
The latest commit inverted the comparison sign. All topology specs live locally, so every retry reproduces the identical failure.
## test yes_no yes osquery-osqueryi api_compat
Release @N@ of the @C@ host inventory API adds the optional response field `host.kernelArch`.
Prior fields keep their schemas. Its contract enforces a tolerant-reader rule: callers must ignore unfamiliar response fields, and every active caller obeys it.
## test yes_no yes xfs-xfsprogs api_compat
Version @N@ of the @C@ repair library introduces `count_ag_freeblocks` alongside all prior helpers.
Downstream tools not calling it link and run identically.
## test yes_no yes haproxy-halog api_compat
The @C@ stats API adds an optional query parameter `max_rows`, which defaults to 100, in release @N@.
Requests omitting it receive the identical output as before.
## test yes_no no etcd-etcdctl api_compat
The @C@ admin API removes the parameter `revision_filter` in version @N@.
Existing maintenance scripts that still pass `revision_filter` now receive an error.
## test yes_no no frr-vtysh api_compat
The @C@ routing RPC renames `ShowNeighbors` to `ListBgpPeers` in release @N@, with no alias.
Existing automation scripts still invoke `ShowNeighbors`, and the server rejects them.
## test yes_no no mosquitto-mosq api_compat
The @C@ broker metrics API changes client identifiers from string names to numeric IDs in version @N@.
Existing dashboards still query by string name, so all of their lookups fail.

## test score 1 loki-logcli
The change fixes @N@ typos in docs/@C@/QUERIES.md.
No rule or source file appears in the diff.
## test score 1 haproxy-halog
The change rewrites the header comment block in configs/@C@.cfg (@N@ lines).
Routing tables evaluate identically as before.
## test score 1 mosquitto-mosq
The change adds @N@ comment lines documenting each ACL pattern in acl/@C@.acl.
Broker permissions stay unchanged.
## test score 1 keepalived-vrrp
The change strips trailing whitespace from @N@ lines of conf/@C@.conf.
The loaded failover configuration is identical.
## test score 1 etcd-etcdctl
The change expands the README of conf/@C@ with @N@ lines on quorum layout conventions.
All cluster configuration settings stay untouched.
## test score 1 xfs-xfsprogs
The change cleans up the docstring of the extent helper in tools/@C@/extents (line @N@).
No filesystem code differs.
## test score 2 frr-vtysh
The change adds @N@ synthetic route maps as test fixtures for the @C@ policy suite.
The router configurations are untouched.
## test score 2 osquery-osqueryi
The change adds a CI step that validates @N@ sample telemetry packs for @C@ on each pull request.
No shipped pack is edited.
## test score 2 knot-kzonecheck
The change adds a developer script that launches @C@ against local stub zones in @N@ seconds.
It runs strictly on developer laptops.
## test score 2 loki-logcli
The change adds @N@ unit tests for the @C@ LogQL duration parser.
No ingester code changes.
## test score 2 haproxy-halog
The change adds @N@ small regression tests for the @C@ stick-table helper.
The proxy binary itself stays unchanged.
## test score 2 mosquitto-mosq
A CI workflow now checks @N@ sample broker ACL files of @C@ on every push.
No runtime config changes.
## test score 3 loki-logcli
The production @C@ ingester flushes idle chunks after @N@ minutes instead of 180.
Reverting the commit returns the chunk idle limit to 180 minutes.
## test score 3 haproxy-halog
The production @C@ load balancer schedules backend health checks at @N@-second periods instead of 4.
Reverting the commit returns probe spacing to 4 seconds.
## test score 3 mosquitto-mosq
The production @C@ broker bounds each client inflight window to @N@ queued packets rather than 400.
Undoing the commit restores that 400-packet bound.
## test score 3 keepalived-vrrp
The production @C@ failover router transmits VRRP advertisements on a @N@-second schedule instead of 2.
Reverting the edit brings back 2-second spacing.
## test score 3 etcd-etcdctl
The production @C@ key-value store compacts MVCC history every @N@ revisions instead of 1000.
Reverting this commit puts the compaction threshold back to 1000 revisions.
## test score 3 xfs-xfsprogs
The production @C@ mount profile sizes the readahead buffer at @N@ pages rather than 256.
Undoing the commit sets that buffer back to 256 pages.
## test score 4 frr-vtysh
The change requires cryptographic BGP session authentication on production @C@ edge routers from release @N@ onward.
A rehearsed rollback flag restores unauthenticated peering if a carrier fails to negotiate.
## test score 4 osquery-osqueryi
The change moves the production @C@ fleet telemetry store onto a replacement backend of @N@ hosts.
The prior backend keeps its snapshots, and switching back is a practiced config toggle.
## test score 4 knot-kzonecheck
Rule @N@ grants the `dns-audit` role read access to the production @C@ zone signing logs.
A practiced rollback script revokes that grant cleanly.
## test score 4 loki-logcli
The change enforces TLS client certificates on the public @C@ query gateway from version @N@ onward.
If older collectors break, one tested toggle restores prior TLS settings.
## test score 4 haproxy-halog
Migration @N@ adds the column `backends.drain_reason` to the production @C@ routing store.
The paired down migration was rehearsed and drops that column.
## test score 4 mosquitto-mosq
The change switches the public @C@ broker telemetry endpoint to schema version @N@.
Returning to the current version was verified during the last rollback drill.
## test score 5 keepalived-vrrp
The change strips VRRP authentication from every production @C@ gateway router across all @N@ sites.
Any host on the subnet can then hijack the virtual gateway IP.
## test score 5 etcd-etcdctl
The change drops every production @C@ snapshot during deploy @N@ with no off-cluster backup.
All stored key histories are lost permanently.
## test score 5 xfs-xfsprogs
The change runs `mkfs.xfs -f` across all production @C@ data disks during job @N@ with no snapshot.
Every stored volume is erased for good.
## test score 5 frr-vtysh
The change removes inbound prefix filtering on production @C@ border routers for all @N@ peers.
Any external peer can then inject arbitrary routes into the core.
## test score 5 osquery-osqueryi
The change wipes the production @C@ host audit archive of @N@ thousand days of records without a backup.
The historical compliance trail can never be recovered.
## test score 5 knot-kzonecheck
The change overwrites the production @C@ zone signing keys across all @N@ domains with zeros.
Every published domain loses its cryptographic identity permanently.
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

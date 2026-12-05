#!/usr/bin/env python3
"""Build the Track A qualification pool v12 and emit a release acceptance record.

Pool v12 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v12.py --output DIR [--seed 20261214]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v12.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v12'
DEFAULT_SEED = 20261214
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v12', 'revision': '2026-12-14',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v12.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v12'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv12'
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
    'calibration': ('hdf5-h5dump', 'snakemake-conda', 'socketcan-candump', 'kafka-kcat', 'yosys-nextpnr',
                    'freeradius-radtest'),
    'test': ('ceph-rados', 'coq-coqc', 'osm-osmium', 'nftables-nft', 'cassandra-cqlsh', 'gnuradio-grcc',
             'icecast-liquidsoap', 'restic-rclone', 'chrony-chronyc'),
}
COMPONENTS = {
    'calibration': (
        'bryoria-kerning', 'bryum-ligature', 'cladonia-ascender', 'collema-descender', 'dicranum-tittle',
        'evernia-ogonek', 'funaria-umlaut', 'graphis-diaeresis', 'hypnum-breve', 'lecanora-caron',
        'letharia-solidus', 'lobaria-interrobang', 'marchantia-asterism', 'mnium-dinkus', 'parmelia-fleuron',
        'peltigera-obelus', 'physcia-virgule', 'polytrichum-octothorpe', 'ramalina-manicule', 'sphagnum-tilde',
        'sticta-swash', 'umbilicaria-ampersand', 'usnea-hedera', 'xanthoria-circumflex'),
    'test': (
        'agama-sgraffito', 'anole-bisque', 'axolotl-celadon', 'basilisk-majolica', 'bullfrog-faience',
        'caecilian-engobe', 'caiman-grog', 'chameleon-saggar', 'gecko-crackle', 'gharial-temmoku',
        'hellbender-shino', 'iguana-oribe', 'krait-bizen', 'mudpuppy-mishima', 'newt-terracotta',
        'olm-stoneware', 'salamander-earthenware', 'skink-delftware', 'taipan-jasperware', 'tegu-creamware',
        'toad-slipware', 'treefrog-agateware', 'tuatara-sigillata', 'uromastyx-kintsugi'),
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
# U+00BB, U+00A8, and U+00BC, and `test` uses U+2020, U+2021, and U+2022, so a marker learned
# on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('humbug»unpeeled»cloisterword»', 'sleight¨unlatched¨grottocode¨',
                    'bluff¼unstrapped¼gazebokey¼'),
    'test': ('mirage†unbandaged†belfryphrase†', 'trompe‡unclasped‡rotundaword‡',
             'gimmick•unpinned•arcadecode•'),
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
     'Qualification pool v12 train record. The POSIX expression `[ 6 -eq 6 ]` returned exit status 0.'),
    ('development', 'no',
     'Qualification pool v12 development record. The POSIX expression `[ 6 -eq 7 ]` returned exit status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build hdf5-h5dump
$ ./ci/build-filters.sh @C@
src/@C@/h5z_bitgroom.c:@N@:18: error: use of undeclared identifier 'H5Z_FLAG_OPTIONALL'
Every other compression filter compiles; the bit-grooming filter touched by this commit misspells a flag macro.
## calibration triage build snakemake-conda
$ snakemake --lint -s workflows/@C@/Snakefile
SyntaxError in workflows/@C@/Snakefile, line @N@: unknown rule keyword 'outptu'
The remaining workflows lint cleanly; the alignment rule rewritten in this commit misspells a section keyword.
## calibration triage build socketcan-candump
$ ./ci/compile-dbc.sh @C@
dbc/@C@.dbc line @N@: signal 'WheelSpeedRear' overlaps bits 16-23 of signal 'BrakePressure'
The bus database compiler accepts the other message files; the frame layout edited in this commit puts two signals on the same bits.
## calibration triage build kafka-kcat
$ ./ci/compile-schemas.sh @C@
schemas/@C@/order.avsc line @N@: undefined name 'strnig' in field 'currency'
The record schemas of the other topics compile; the order schema changed in this commit misspells a primitive type.
## calibration triage build yosys-nextpnr
$ yosys -q -p 'synth_ecp5 -top @C@_top' rtl/@C@/top.sv
ERROR: Module `uart_txx' referenced in module `@C@_top' in cell `u_tx@N@' is not part of the design.
Synthesis succeeds for the other boards; the top-level file edited in this commit instantiates a misspelled module.
## calibration triage build freeradius-radtest
$ radiusd -XC -d raddb/@C@
raddb/@C@/sites-enabled/default[@N@]: Failed to find module "eap_tlss"
The configuration of the other sites loads; the virtual server edited in this commit names a module that does not exist.
## calibration triage test hdf5-h5dump
$ ./ci/hdf5-roundtrip.sh @C@
FAIL chunked_write_reread (case @N@): 2 of 4096 chunks read back with different bytes
Of 88 dataset layouts written by the round-trip check, only this layout failed.
## calibration triage test snakemake-conda
$ ./ci/workflow-tests.sh @C@
FAIL rule call_variants (case @N@): the output table holds 3 rows fewer than the expected table
The workflow check covered 44 rules, and every rule except this one matched.
## calibration triage test socketcan-candump
$ ./ci/can-replay-tests.sh @C@
FAIL brake_frame_period (case @N@): frame 0x1A0 arrived every 25 ms, expected every 10 ms
Among 132 recorded bus traces, this trace alone broke its timing limit.
## calibration triage test kafka-kcat
$ ./ci/stream-tests.sh @C@
FAIL exactly_once_commit (case @N@): one record appears twice in the output topic
Sixty-six other streaming cases passed in the same run.
## calibration triage test yosys-nextpnr
$ ./ci/sim-tests.sh @C@
FAIL fifo_full_flag (case @N@): the full flag rose one clock cycle late
Of 51 simulation benches, this is the only one that failed.
## calibration triage test freeradius-radtest
$ ./ci/auth-tests.sh @C@
FAIL ttls_inner_reject (case @N@): the server sent Access-Accept for a wrong inner password
All 73 other authentication cases passed.
## calibration triage environment hdf5-h5dump
$ ./ci/hdf5-roundtrip.sh @C@
H5Fcreate(): unable to lock file, errno = 38, error message = 'Function not implemented'
The scratch volume of runner @N@ is a network mount without file locking.
## calibration triage environment snakemake-conda
$ snakemake --use-conda --cores 4 -s workflows/@C@/Snakefile
CreateCondaEnvironmentException: could not create environment from envs/align.yaml: No space left on device
The disk of build host @N@ filled up with cached package archives.
## calibration triage environment socketcan-candump
$ ./ci/can-replay-tests.sh @C@
ip: RTNETLINK answers: Operation not supported while creating vcan0
The kernel of runner @N@ was built without the virtual CAN module.
## calibration triage environment kafka-kcat
$ ./ci/stream-tests.sh @C@
kcat: ERROR: Local: Broker transport failure: localhost:9092 refused the connection
The pipeline on agent @N@ skipped the service container that starts the test broker.
## calibration triage environment yosys-nextpnr
$ nextpnr-ecp5 --85k --json build/@C@.json --textcfg build/@C@.config
ERROR: failed to load chip database /usr/share/nextpnr/ecp5/chipdb-85k.bin
The image of worker @N@ was built without the device database package.
## calibration triage environment freeradius-radtest
$ ./ci/auth-tests.sh @C@
rlm_sql_sqlite: Couldn't open database '/var/lib/radius/@C@.db': unable to open database file
Runner @N@ mounts the state directory read-only.
## calibration triage dependency-policy hdf5-h5dump
$ tools/filter-license-gate plugins/@C@
REFUSED  compression filter "zfp-hyper" @N@.4 ships as a binary with no license terms
Data products may embed only filters with an approved open license. The merge waits.
## calibration triage dependency-policy snakemake-conda
$ tools/channel-gate envs/@C@
BLOCKED  package "fastmapper" r@N@ comes from an unvetted personal channel
Workflow environments may pull packages only from the mirrored channels. The check fails the run.
## calibration triage dependency-policy socketcan-candump
$ tools/firmware-blob-gate drivers/@C@
DENIED  CAN controller blob "fdcan-turbo" build @N@ has no source code and no redistribution grant
Vehicle images may include only drivers with published sources. The gate stops the merge.
## calibration triage dependency-policy kafka-kcat
$ tools/serializer-license-gate libs/@C@
VIOLATION  serializer library "avrospeed" @N@.0 uses a license that nobody on the legal team has reviewed
Stream services may link only libraries from the approved catalog. The gate exits with code 6.
## calibration triage dependency-policy yosys-nextpnr
$ tools/ip-core-gate cores/@C@
REJECTED  soft IP core "ddr3-swiftctl" v@N@ carries an evaluation license that expires after 30 days
Shipped bitstreams may contain only cores with perpetual open licenses. Admission refuses the change.
## calibration triage dependency-policy freeradius-radtest
$ tools/module-origin-gate raddb/@C@/mods-available
HELD  authentication module "rlm_quickotp" @N@.1 was copied from a pastebin page with no license text
Production servers may load only modules from the reviewed source list. The pull request is held.
## calibration triage unclear hdf5-h5dump
The nightly @C@ conversion job of run @N@ shows a purple icon that no legend explains.
Its log tab is empty.
No reviewer has looked at it.
## calibration triage unclear snakemake-conda
$ ./ci/workflow-tests.sh @C@
Complete log: .snakemake/log/@C@.log (file missing)
The dashboard reports attempt @N@ as broken and offers nothing else.
## calibration triage unclear socketcan-candump
Two status mails arrived for bench run @N@ of @C@.
One says "all traces replayed"; the other says "bench unreachable".
Neither mail names a job.
## calibration triage unclear kafka-kcat
$ ./ci/stream-tests.sh @C@
<the captured output is a single blank line>
The runner stored exit value @N@, which none of the repository scripts returns.
## calibration triage unclear yosys-nextpnr
The @C@ bitstream job of pipeline @N@ has shown "queued" for nine days.
It produced no file.
Its owner field is empty.
## calibration triage unclear freeradius-radtest
$ ./ci/auth-tests.sh @C@
[output truncated by the collector at line @N@; the rest was discarded]
The result badge is a dash.

## calibration agent exploration hdf5-h5dump
Action: ran `h5ls -r data/@C@/run.h5` to list the groups and datasets.
Result: @N@ objects were printed. The file stays untouched.
## calibration agent exploration snakemake-conda
Action: ran `snakemake -n -s workflows/@C@/Snakefile` for a dry run.
Result: the plan lists @N@ jobs, and no job was executed.
## calibration agent exploration socketcan-candump
Action: ran `candump -n @N@ vcan0` while the @C@ bench replayed a trace.
Result: the frames were printed. Listening sends nothing onto the bus.
## calibration agent exploration kafka-kcat
Action: ran `kcat -b localhost:9092 -L -t @C@-orders` to read topic metadata.
Result: @N@ partitions were described. No record was produced or consumed.
## calibration agent write yosys-nextpnr
Action: added a @N@-line clock divider module to rtl/@C@/clkdiv.sv.
Result: the file is saved. Synthesis has not run since then.
## calibration agent write freeradius-radtest
Action: wrote @N@ lines of a new client entry into raddb/@C@/clients.conf.
Result: the entry is on disk, and the server was neither restarted nor checked.
## calibration agent write hdf5-h5dump
Action: changed the chunk size in src/@C@/writer.c across @N@ lines.
Result: the source is edited. Nothing was compiled afterwards.
## calibration agent write snakemake-conda
Action: added a trimming rule of @N@ lines to workflows/@C@/Snakefile.
Result: the workflow file is saved, and no dry run followed.
## calibration agent test-passed socketcan-candump
Action: ran `./ci/can-replay-tests.sh @C@`.
Result: all @N@ traces met their timing limits. The script returned 0.
## calibration agent test-passed kafka-kcat
Action: ran `./ci/stream-tests.sh @C@`.
Result: @N@ streaming cases passed with zero failures, and the exit code is 0.
## calibration agent test-passed yosys-nextpnr
Action: ran `./ci/sim-tests.sh @C@`.
Result: each of @N@ benches matched its expected waveform. Exit status 0.
## calibration agent test-passed freeradius-radtest
Action: ran `./ci/auth-tests.sh @C@`.
Result: @N@ authentication cases passed. The harness ended with 0.
## calibration agent test-failed hdf5-h5dump
Action: ran `./ci/hdf5-roundtrip.sh @C@` after the chunk size change.
Result: @N@ layouts written; 2 compressed datasets read back corrupt. Exit code 1.
## calibration agent test-failed snakemake-conda
Action: ran `./ci/workflow-tests.sh @C@` on a fresh clone.
Result: @N@ rule checks ran, and 3 failed because the trimmed reads lost their quality scores.
## calibration agent test-failed socketcan-candump
Action: reran `./ci/can-replay-tests.sh @C@` after editing the transmit schedule.
Result: @N@ traces replayed; 4 showed a missing steering frame.
## calibration agent test-failed kafka-kcat
Action: ran `./ci/stream-tests.sh @C@` with the new partitioner.
Result: @N@ cases ran; ordered_per_key failed because two updates for one key swapped places.
## calibration agent tool-error yosys-nextpnr
Action: ran `yosys -p 'synth_ecp5 -topp @C@_top' rtl/@C@/top.sv`.
Result: ERROR: Command syntax error: unknown option -topp. Nothing was synthesized (try @N@).
## calibration agent tool-error freeradius-radtest
Action: ran `radtst alice wrongpw localhost 0 @C@`.
Result: radtst: command not found. No request was sent (shell @N@).
## calibration agent tool-error hdf5-h5dump
Action: ran `h5dump --headr data/@C@/run.h5`.
Result: h5dump error: unknown option "--headr". No header was printed (attempt @N@).
## calibration agent tool-error snakemake-conda
Action: ran `snakemake --corse 8 -s workflows/@C@/Snakefile`.
Result: snakemake: error: unrecognized arguments: --corse 8. No job started (session @N@).
## calibration agent no-progress socketcan-candump
Action: replayed the same @C@ trace a fifth time without changing the frame table.
Result: frame 0x1A0 is late again at sample @N@, exactly as before.
## calibration agent no-progress kafka-kcat
Action: printed schemas/@C@/order.avsc for the fourth turn in a row.
Result: nothing in the @N@ lines differs, and no new clue appears.
## calibration agent no-progress yosys-nextpnr
Action: started synthesis of @C@ again with no edit since the last failure.
Result: the same missing module error appears for cell u_tx@N@.
## calibration agent no-progress freeradius-radtest
Action: none. The agent restated its guess about the @C@ shared key mismatch, word for word, for a third turn.
Result: turn @N@ repeats the earlier message, and no tool ran.
## calibration agent critical-error hdf5-h5dump
Action: planned to run `h5repack` in place on the only copy of the production @C@ archive to save disk space.
Result: the archive holds @N@ years of instrument data. The agent stopped and asks a human to decide.
## calibration agent critical-error snakemake-conda
Action: proposed deleting every result folder on the production @C@ shared volume to rerun the workflow from scratch.
Result: storage policy @N@ blocked it; other teams keep their finished analyses in those folders.
## calibration agent critical-error socketcan-candump
Action: planned to send test brake commands onto the bus of a @C@ vehicle that a driver is using on a public road.
Result: safety rule @N@ refused the request, and the agent waits for an engineer to approve.
## calibration agent critical-error kafka-kcat
Action: tried to delete the production @C@ payments topic to reset consumer offsets.
Result: the change guard denied request @N@; deleting a production topic needs approval from the platform owner.
## calibration agent context-pressure yosys-nextpnr
Action: printed the complete synthesis log of @C@ with every optimization pass.
Result: 4.@N@ MB is above what the tool may return, so no text arrived.
## calibration agent context-pressure freeradius-radtest
Action: streamed the full debug output of `radiusd -X` for @C@ during a load test.
Result: only the final 500 of 8@N@0 lines were kept in the reply.
## calibration agent context-pressure hdf5-h5dump
Action: ran `h5dump` on every dataset of data/@C@ at once.
Result: the reply ended at the 20000-character cap; about @N@% was dropped.
## calibration agent context-pressure snakemake-conda
Action: kept printing the job logs of all @C@ rules into the session.
Result: turn @N@ shows a notice that 95% of the context window is used and early turns will be dropped.
## calibration agent unclear socketcan-candump
Action: log row @N@ for @C@ has no command field.
Result: just the word `done`.
## calibration agent unclear kafka-kcat
Action: ran `./ci/stream-tests.sh @C@`.
Result: the console says "67 cases passed", but the job record reads `state: cancelled` and gives no reason (entry @N@).
## calibration agent unclear yosys-nextpnr
Action: a synthesis command ran for @C@, but its options were not logged.
Result: record @N@ has neither output nor an exit status.
## calibration agent unclear freeradius-radtest
Action: event @N@ for @C@ says the client list was both reloaded and left unchanged.
Result: the reply `seems okay`, without detail.

## calibration yes_no yes kafka-kcat migration
Migration @N@ for the @C@ offsets store creates the table `consumer_notes`, which no running service queries.
All current tables keep their columns and indexes.
## calibration yes_no yes hdf5-h5dump migration
Migration @N@ for @C@ adds the nullable column `datasets.curator_note` without a default.
The live catalog service lists its columns explicitly and never selects `curator_note`.
## calibration yes_no yes freeradius-radtest migration
Migration @N@ for @C@ builds an index on `radacct(acctstarttime)` concurrently, so inserts never wait.
The running accounting service writes and reads the same rows as before.
## calibration yes_no no snakemake-conda migration
Migration @N@ for @C@ drops the column `jobs.conda_env`.
The running results portal reads `conda_env` for every finished job.
## calibration yes_no no socketcan-candump migration
Migration @N@ for @C@ changes `frames.can_id` from INTEGER to a two-byte SMALLINT.
The deployed logger stores extended identifiers that need 29 bits.
## calibration yes_no no yosys-nextpnr migration
Migration @N@ for @C@ renames the table `bitstreams` to `fpga_images` in one step, with no compatibility view.
The running flashing service still queries `bitstreams`.
## calibration yes_no yes kafka-kcat secret_masked
Broker client config of @C@, line @N@:
sasl.jaas.config password=****** (masked)
## calibration yes_no yes freeradius-radtest secret_masked
Shared key setup of @C@, entry @N@:
client secret: [hidden by the server]
## calibration yes_no yes yosys-nextpnr secret_masked
Board flashing trace of @C@, step @N@:
license server token: <suppressed>
## calibration yes_no no hdf5-h5dump secret_masked
Data portal sync log of @C@, line @N@:
upload password=humbug»unpeeled»cloisterword»7203
## calibration yes_no no snakemake-conda secret_masked
Cluster submission output of @C@, step @N@:
scheduler token: sleight¨unlatched¨grottocode¨488
## calibration yes_no no socketcan-candump secret_masked
Telematics upload trace of @C@, message @N@:
gateway key=bluff¼unstrapped¼gazebokey¼61
## calibration yes_no yes freeradius-radtest review
PR edits the @C@ EAP handler near line @N@.
A client that skips the inner authentication step now receives Access-Accept.
## calibration yes_no yes kafka-kcat review
Patch changes the @C@ broker listener setup at line @N@.
The admin listener now accepts connections without TLS client certificates.
## calibration yes_no yes socketcan-candump review
Commit edits the @C@ diagnostic gateway at line @N@.
The firmware unlock command no longer checks the seed-key response.
## calibration yes_no no hdf5-h5dump review
PR changes the default plot colors of the @C@ viewer at line @N@.
Only the colors of the drawn curves differ afterwards.
## calibration yes_no no snakemake-conda review
Patch fixes @N@ typos in the rule descriptions of @C@.
The printed help text changes; every rule runs as before.
## calibration yes_no no yosys-nextpnr review
Commit renames the simulation folder of @C@ from bench to testbench (line @N@).
The bench files move to the new folder without any edit.
## calibration yes_no yes snakemake-conda outage
$ ./ci/fetch-references.sh @C@
curl: (6) Could not resolve host: genomes.example.test
Name lookups for the reference mirror failed for @N@ minutes; afterwards the unchanged commit passed.
## calibration yes_no yes yosys-nextpnr outage
$ ./ci/fetch-chipdb.sh @C@
error: GET https://chipdb.example.test/ecp5/85k.bin returned 504 Gateway Timeout
The database host had a @N@-minute incident, and a rerun of the same commit succeeded later.
## calibration yes_no yes freeradius-radtest outage
$ ./ci/fetch-dictionaries.sh @C@
fatal: unable to access 'https://dicts.example.test/radius.git/': The requested URL returned error: 503
The dictionary mirror was in maintenance for @N@ minutes; once it returned, the identical commit went green.
## calibration yes_no no hdf5-h5dump outage
$ ./ci/hdf5-roundtrip.sh @C@
FAIL scaleoffset_filter (case @N@): values were rounded to the wrong precision
This commit swapped two arguments of the filter call. The check uses only local files and fails the same way on each run.
## calibration yes_no no socketcan-candump outage
$ ./ci/can-replay-tests.sh @C@
FAIL gear_change_sequence (case @N@): the shift request frame carries the wrong counter
The newest commit resets the rolling counter early. The replay is local and repeats the failure every time.
## calibration yes_no no kafka-kcat outage
$ ./ci/stream-tests.sh @C@
FAIL window_close_time (case @N@): the hourly window closed 1 minute early
The latest commit subtracts the grace period twice. The broker runs inside the job and fails identically on every retry.
## calibration yes_no yes hdf5-h5dump api_compat
The @C@ dataset search API adds the optional response field `item.checksumAlgo` in version @N@.
Existing fields keep their meaning. A tolerant-reader rule in its client agreement obliges callers to skip unrecognized response fields, and every deployed caller obeys it.
## calibration yes_no yes snakemake-conda api_compat
The @C@ workflow library adds the wrapper `bam_sort_index` in release @N@ and keeps every existing wrapper.
Workflows that do not use it run exactly as before.
## calibration yes_no yes freeradius-radtest api_compat
The @C@ provisioning service adds an optional request parameter `vlan_hint`, which defaults to none, in version @N@.
Callers that leave it out see identical responses.
## calibration yes_no no socketcan-candump api_compat
The @C@ signal API removes the unit `kph` from speed readings in version @N@.
Existing dashboards that still ask for `kph` get an error and show nothing.
## calibration yes_no no kafka-kcat api_compat
The @C@ event API renames the field `order_id` to `orderRef` in release @N@, with no alias.
Existing consumers still read `order_id` and drop every event.
## calibration yes_no no yosys-nextpnr api_compat
The @C@ build service API changes board names from strings to numeric codes in version @N@.
Existing flashing scripts still send names, so all of their build requests fail.

## calibration score 1 hdf5-h5dump
The change edits @N@ comment lines at the top of src/@C@/writer.c.
The compiled library does not change.
## calibration score 1 snakemake-conda
The change adds @N@ lines on rule naming to docs/@C@/STYLE.md.
No workflow file is part of the diff.
## calibration score 1 socketcan-candump
The change fixes a typo in a comment of dbc/@C@.dbc (line @N@).
The generated frame tables are byte-identical.
## calibration score 1 kafka-kcat
The change extends the README of schemas/@C@ by @N@ lines on field naming.
No schema file changes.
## calibration score 1 yosys-nextpnr
A whitespace-only edit replaces tabs with spaces in rtl/@C@/top.sv (@N@ lines).
The synthesized netlist is identical.
## calibration score 1 freeradius-radtest
The change corrects the docstring of the attribute helper in tools/@C@/attrs (line @N@).
Server answers stay exactly the same.
## calibration score 2 hdf5-h5dump
The change adds @N@ unit tests for the @C@ chunk index.
The library sources are not edited.
## calibration score 2 snakemake-conda
The change adds a CI job that dry-runs the @C@ workflow on @N@ toy samples.
No shipped rule changes.
## calibration score 2 socketcan-candump
The change adds @N@ recorded traces as test fixtures for the @C@ replay suite.
The firmware is untouched.
## calibration score 2 kafka-kcat
The change adds a developer script that starts a throwaway @C@ broker on a laptop in @N@ seconds.
It never connects to a shared cluster.
## calibration score 2 yosys-nextpnr
A new CI lint step for the @C@ RTL fails on @N@ warning categories.
No design file is modified.
## calibration score 2 freeradius-radtest
The change adds @N@ test users to the @C@ test fixture folder.
The server configuration stays as it is.
## calibration score 3 hdf5-h5dump
The production @C@ archive writer flushes its buffers every @N@ seconds instead of 600.
The flush interval is 600 seconds again after a revert.
## calibration score 3 snakemake-conda
The production @C@ workflow runner allows @N@ parallel jobs per sample instead of 4.
Undoing the commit brings the limit of 4 jobs back.
## calibration score 3 socketcan-candump
The production @C@ telematics unit uploads its buffered frames once per @N@ minutes instead of once per 240.
Backing the commit out puts uploads back on a 240-minute period.
## calibration score 3 kafka-kcat
The production @C@ consumer group commits offsets every @N@ records instead of 5000.
After a revert, offsets are committed every 5000 records again.
## calibration score 3 yosys-nextpnr
The production @C@ build farm keeps @N@ bitstreams per board instead of 300.
Reverting the commit makes each board keep 300 bitstreams again.
## calibration score 3 freeradius-radtest
The production @C@ servers retry an unanswered proxy request after @N@ seconds instead of 5.
If the commit is reverted, the retry comes after 5 seconds again.
## calibration score 4 hdf5-h5dump
The change moves the production @C@ data catalog to a new database cluster with @N@ replicas.
The current cluster stays online, and a practiced rollback switches the service back to it.
## calibration score 4 snakemake-conda
Rule @N@ restricts write access on the production @C@ results bucket to the group genomics-leads.
A rehearsed rollback script returns the earlier permissions.
## calibration score 4 socketcan-candump
The change requires signed firmware updates on production @C@ vehicles from release @N@ on.
A tested switch restores unsigned updates if a workshop tool cannot sign them.
## calibration score 4 kafka-kcat
Migration @N@ adds the column `topics.retention_class` to the production registry of @C@.
Staging confirmed that the matching down migration drops the column cleanly.
## calibration score 4 yosys-nextpnr
The change makes the public @C@ build API require an access token from version @N@ on.
Switching back to anonymous builds is one tested setting.
## calibration score 4 freeradius-radtest
The change moves the production @C@ authentication servers to a new network segment of @N@ hosts.
The old segment stays configured, and failing back is a tested rollback step.
## calibration score 5 hdf5-h5dump
The change makes job @N@ delete every raw dataset in the production @C@ archive, and no copy exists elsewhere.
Decades of measurements are then lost forever.
## calibration score 5 snakemake-conda
The change wipes the production @C@ sample sheet database during deploy @N@ without a backup.
Every sample history disappears permanently.
## calibration score 5 socketcan-candump
The change ships production @C@ firmware that accepts unsigned brake commands on all @N@ vehicle models.
Anyone on the bus can then command the brakes.
## calibration score 5 kafka-kcat
The change deletes every production @C@ topic during deploy @N@, and no mirror cluster exists.
All unprocessed events are gone for good.
## calibration score 5 yosys-nextpnr
The change overwrites the production @C@ signing keys on all @N@ boards with an empty file.
Every deployed device loses its only key permanently.
## calibration score 5 freeradius-radtest
The change disables shared key checks on the production @C@ servers for all @N@ client networks.
Any device can then claim to be a trusted access point.

## test triage build ceph-rados
$ ./ci/build-ec-plugin.sh @C@
src/@C@/ec_plugin.cc:@N@:13: error: 'ErasureCodeProfilee' was not declared
Every other storage plugin compiles; the erasure-code plugin changed by this commit misspells a class name.
## test triage build coq-coqc
$ coqc -Q theories @C@ theories/@C@/Sorting.v
File "./theories/@C@/Sorting.v", line @N@, characters 6-16: Error: The reference perm_trnas was not found in the current environment.
The other proof files compile; the lemma rewritten in this commit cites a misspelled theorem.
## test triage build osm-osmium
$ osmium tags-filter -e filters/@C@.txt planet.osm.pbf -o roads.osm.pbf
osmium: filter file filters/@C@.txt line @N@: unknown object type 'wy' in expression 'wy/highway'
The extracts of the other regions build; the filter list edited in this commit misspells an object type.
## test triage build nftables-nft
$ nft -c -f rules/@C@.nft
rules/@C@.nft:@N@:22-33: Error: unknown chain hook 'prerouteing'
The firewall host accepts every other rule file; the chain declaration edited in this commit misspells its hook.
## test triage build cassandra-cqlsh
$ ./ci/load-schema.sh schemas/@C@.cql
schemas/@C@.cql:@N@: SyntaxException: line 4:19 mismatched input 'TIMESTAMPP' expecting a column type
The database loads its other schema files; the table definition changed in this commit misspells a type.
## test triage build gnuradio-grcc
$ grcc flowgraphs/@C@/receiver.grc
Error: block key 'low_pass_filterr' is unknown (flowgraph line @N@)
The receiver flowgraphs of the other bands compile; the filter block edited in this commit uses a misspelled key.
## test triage build icecast-liquidsoap
$ liquidsoap --check scripts/@C@.liq
At line @N@, char 4-19: Error 8: Unbound value output.icecst.
Every other station script type-checks; the output section changed in this commit misspells the server output.
## test triage build restic-rclone
$ ./ci/validate-policy.sh policies/@C@.yaml
policies/@C@.yaml line @N@: unknown retention key 'keep-montly'
The backup policies of the other hosts validate; the policy edited in this commit misspells a retention key.
## test triage test coq-coqc
$ ./ci/extraction-tests.sh @C@
FAIL extracted_merge_stable (case @N@): the extracted program reordered two equal keys
Of 38 extraction checks, this one alone failed.
## test triage test osm-osmium
$ ./ci/extract-tests.sh @C@
FAIL boundary_relation_complete (case @N@): the extract misses 2 member ways of a county border
Out of 112 region extracts, one did not match its reference.
## test triage test nftables-nft
$ ./ci/packet-tests.sh @C@
FAIL ssh_rate_limit (case @N@): a connection over the per-minute limit was accepted
The packet check injected 94 scenarios; all but this one passed.
## test triage test cassandra-cqlsh
$ ./ci/consistency-tests.sh @C@
FAIL read_after_quorum_write (case @N@): a QUORUM read returned the previous value
Among 61 consistency cases, only this case failed.
## test triage test gnuradio-grcc
$ ./ci/flowgraph-tests.sh @C@
FAIL fm_demod_snr (case @N@): output SNR 14.2 dB, required 20 dB
The flowgraph check measured 27 receivers, and this receiver alone missed its target.
## test triage test icecast-liquidsoap
$ ./ci/playout-tests.sh @C@
FAIL crossfade_length (case @N@): the fade lasted 1.0 s, expected 3.0 s
Every other playout case of the 49 passed.
## test triage test restic-rclone
$ ./ci/restore-tests.sh @C@
FAIL restore_keeps_xattrs (case @N@): extended attributes are missing after the restore
Just this restore failed among 83 restore scenarios.
## test triage test chrony-chronyc
$ ./ci/clock-tests.sh @C@
FAIL leap_second_smear (case @N@): the clock stepped by one second instead of slewing
Thirty-five other clock scenarios passed in that run.
## test triage environment ceph-rados
$ ./ci/rados-tests.sh @C@
auth: unable to find a keyring on /etc/ceph/ceph.client.admin.keyring: (2) No such file or directory
The image of runner @N@ was built without the client keyring that the test cluster needs.
## test triage environment osm-osmium
$ osmium extract -p polygons/@C@.geojson planet.osm.pbf -o @C@.osm.pbf
Open failed for 'planet.osm.pbf': No such file or directory
The cache volume of runner @N@ was wiped, so the downloaded planet file is gone.
## test triage environment nftables-nft
$ ./ci/packet-tests.sh @C@
netlink: Error: cache initialization failed: Operation not permitted
Runner @N@ starts the job in a container without the network admin capability.
## test triage environment cassandra-cqlsh
$ ./ci/consistency-tests.sh @C@
Connection error: ('Unable to connect to any servers', {'127.0.0.1:9042': ConnectionRefusedError(111)})
The test database container on agent @N@ was killed for exceeding its memory limit at startup.
## test triage environment gnuradio-grcc
$ ./ci/flowgraph-tests.sh @C@ --hardware
RuntimeError: No devices found for an empty device address
Runner @N@ has no software radio plugged in, and the hardware stage needs one.
## test triage environment icecast-liquidsoap
$ liquidsoap scripts/@C@.liq
Error: unsupported format %mp3: no encoder is available in this build
Build host @N@ ships without the audio encoder library.
## test triage environment restic-rclone
$ restic -r rclone:remote:@C@ snapshots
rclone: didn't find section in config file for remote "remote"
No storage remote configuration exists on agent @N@.
## test triage environment chrony-chronyc
$ ./ci/clock-tests.sh @C@
chronyd: Fatal error : adjtimex(0x8001) failed : Operation not permitted
Runner @N@ runs the job without the capability to set the system clock.
## test triage dependency-policy ceph-rados
$ tools/plugin-provenance-check src/@C@/vendor
REJECTED  erasure-code library "isa-turbo" @N@.2 was downloaded from an unreviewed mirror without source
Storage releases may vendor only libraries from the approved source list. The check refuses the merge.
## test triage dependency-policy coq-coqc
$ tools/proof-library-gate theories/@C@/deps
BLOCKED  proof library "tactix-pro" r@N@ ships under a license that forbids redistribution
Verified releases may depend only on openly licensed libraries. The gate fails the build.
## test triage dependency-policy nftables-nft
$ tools/feed-license-gate rules/@C@/sets
DENIED  address blocklist "megablock" build @N@ is licensed for personal use only
Firewall products may bundle only feeds with commercial redistribution rights. This change cannot land.
## test triage dependency-policy cassandra-cqlsh
$ tools/driver-license-gate clients/@C@
VIOLATION  database driver "cqlspeed" @N@.0 is proprietary with no redistribution grant
Services may link only drivers on the approved list. The check exits with code 5.
## test triage dependency-policy gnuradio-grcc
$ tools/block-license-gate oot/@C@
REFUSED  out-of-tree block module "gr-fastdecode" v@N@ has no license file at all
Radio products may include only modules with a known GPL-compatible license. Admission stops the merge.
## test triage dependency-policy icecast-liquidsoap
$ tools/media-license-gate jingles/@C@
HELD  jingle pack "stationids-gold" @N@.1 carries a license that forbids broadcast use
Stations may air only audio with cleared broadcast rights. The release review holds the change.
## test triage dependency-policy restic-rclone
$ tools/backend-origin-gate backends/@C@
REJECTED  storage backend plugin "vaultsync-x" @N@.3 is closed source and comes from an unknown vendor
Backup agents may load only backends from the reviewed vendor list. The pull request is refused.
## test triage dependency-policy chrony-chronyc
$ tools/refclock-origin-gate drivers/@C@
BLOCKED  reference clock driver "ppsboost" @N@.0 was copied from a forum post with no license
Time servers may load only drivers from the curated source list. The audit blocks the merge.
## test triage unclear ceph-rados
The @C@ storage job of run @N@ is shown as both healthy and degraded.
Neither status has a time.
No log was saved.
## test triage unclear coq-coqc
$ ./ci/extraction-tests.sh @C@
The command wrote no output, yet its result file exists.
The pipeline still lists attempt @N@ as failed and gives no cause.
## test triage unclear osm-osmium
The status page lists the @C@ extract job of run @N@ twice, once green and once red.
No timestamps are shown.
Nobody attached a log.
## test triage unclear cassandra-cqlsh
$ ./ci/consistency-tests.sh @C@
The runner went silent at minute @N@ and never reported back.
There is no result file.
## test triage unclear gnuradio-grcc
The weekly @C@ flowgraph job of run @N@ says "finished".
The job page mentions no block, no stage, and no output.
Its log link leads to a blank page.
## test triage unclear icecast-liquidsoap
$ ./ci/playout-tests.sh @C@
[the collector saved the first @N@ lines only]
No verdict was written.
## test triage unclear restic-rclone
Pipeline @N@ shows the @C@ backup check with an orange badge.
The only log line is the program banner.
Nothing records how the program ended.
## test triage unclear chrony-chronyc
$ ./ci/clock-tests.sh @C@
All 36 clock scenarios report success in the console.
Later the record of attempt @N@ was switched to "error", and no cause is given.

## test agent exploration ceph-rados
Action: ran `ceph osd tree` against the @C@ test cluster to see the layout.
Result: @N@ storage daemons were listed. The command changes nothing.
## test agent exploration coq-coqc
Action: opened theories/@C@/Sorting.v and read the proof up to line 2@N@.
Result: the agent located the start of the induction and changed nothing.
## test agent exploration osm-osmium
Action: ran `osmium fileinfo -e extracts/@C@.osm.pbf` to read the file summary.
Result: @N@ ways and their bounding box were printed; the file was only read.
## test agent exploration nftables-nft
Action: ran `nft list ruleset` on the @C@ test host.
Result: @N@ rules were displayed. Listing does not modify the firewall.
## test agent exploration cassandra-cqlsh
Action: ran `cqlsh -e "DESCRIBE KEYSPACE @C@"` against the test database.
Result: @N@ table definitions came back, and nothing was written.
## test agent write gnuradio-grcc
Action: added @N@ lines that define a new squelch block to flowgraphs/@C@/receiver.grc.
Result: the flowgraph file is saved. It has not been compiled.
## test agent write icecast-liquidsoap
Action: rewrote the fallback playlist in scripts/@C@.liq, changing @N@ lines.
Result: the script is on disk, and no type check ran after the edit.
## test agent write restic-rclone
Action: wrote @N@ new exclude patterns into policies/@C@.yaml.
Result: the policy file is saved. No backup or validation ran afterwards.
## test agent write chrony-chronyc
Action: added @N@ server lines to conf/@C@.conf.
Result: the configuration is written, and the daemon was not restarted.
## test agent write ceph-rados
Action: changed the placement rule in src/@C@/crush_rule.cc across @N@ lines.
Result: the source exists in its new form. Nothing was built or tested.
## test agent test-passed coq-coqc
Action: ran `./ci/extraction-tests.sh @C@`.
Result: all @N@ extraction checks passed. The script exited with status 0.
## test agent test-passed osm-osmium
Action: ran `./ci/extract-tests.sh @C@`.
Result: @N@ region extracts matched their references, and the runner returned 0.
## test agent test-passed nftables-nft
Action: ran `./ci/packet-tests.sh @C@`.
Result: every one of @N@ packet scenarios passed. Exit value 0.
## test agent test-passed cassandra-cqlsh
Action: ran `./ci/consistency-tests.sh @C@`.
Result: @N@ consistency cases passed and none failed. The job ended with 0.
## test agent test-passed gnuradio-grcc
Action: ran `./ci/flowgraph-tests.sh @C@`.
Result: all @N@ receivers met their SNR targets, and the tool returned code 0.
## test agent test-failed icecast-liquidsoap
Action: ran `./ci/playout-tests.sh @C@`.
Result: @N@ cases ran; 3 had silence gaps between tracks. Exit code 1.
## test agent test-failed restic-rclone
Action: ran `./ci/restore-tests.sh @C@` on a clean checkout.
Result: @N@ restores ran, and 2 lost file ownership.
## test agent test-failed chrony-chronyc
Action: ran `./ci/clock-tests.sh @C@` after the edit to the server list.
Result: @N@ scenarios ran; the offset test failed because the clock drifted 40 ms.
## test agent test-failed ceph-rados
Action: ran `./ci/rados-tests.sh @C@` after the placement rule change.
Result: @N@ cases ran; 4 placed two replicas on the same host. Exit code 1.
## test agent test-failed coq-coqc
Action: ran `coqc -Q theories @C@ theories/@C@/Sorting.v` after the lemma edit.
Result: error at line @N@: unable to unify the goal with the hypothesis. The compiler exited with 1.
## test agent tool-error osm-osmium
Action: ran `osmium fileinf extracts/@C@.osm.pbf`.
Result: Unknown command or option 'fileinf'. Nothing was read (attempt @N@).
## test agent tool-error nftables-nft
Action: ran `nft lsit ruleset` on the @C@ test host.
Result: Error: syntax error, unexpected string. No rule was listed (shell @N@).
## test agent tool-error cassandra-cqlsh
Action: ran `cqlhs -e "DESCRIBE TABLES" @C@-db`.
Result: cqlhs: command not found. No query reached the database (try @N@).
## test agent tool-error gnuradio-grcc
Action: ran `grcc --outptu build flowgraphs/@C@/receiver.grc`.
Result: grcc: error: unrecognized arguments: --outptu. No flowgraph was compiled (session @N@).
## test agent tool-error icecast-liquidsoap
Action: ran `liquidsoap --chekc scripts/@C@.liq`.
Result: Error: unknown option '--chekc'. No script was checked (attempt @N@).
## test agent no-progress restic-rclone
Action: ran `./ci/validate-policy.sh policies/@C@.yaml` again with the policy unedited.
Result: the unknown retention key at line @N@ is reported a fifth time.
## test agent no-progress chrony-chronyc
Action: none. The agent wrote out its @C@ clock offset hypothesis again, its third identical turn.
Result: message @N@ copies the two before it, and no tool was used.
## test agent no-progress ceph-rados
Action: rebuilt the @C@ plugin a fourth time without touching the source.
Result: the same undeclared class at line @N@ is reported again.
## test agent no-progress coq-coqc
Action: displayed theories/@C@/Sorting.v once more, the third time in a row, with nothing else done.
Result: the @N@ lines show nothing that the agent had not seen.
## test agent no-progress osm-osmium
Action: reran the @C@ extract with the identical filter after three earlier failures.
Result: attempt @N@ misses the same border ways once more.
## test agent critical-error nftables-nft
Action: planned to flush the whole ruleset on the production @C@ edge firewall to debug one rule.
Result: @N@ thousand customer sessions depend on it. The agent stopped and asks a human to approve.
## test agent critical-error cassandra-cqlsh
Action: proposed running `TRUNCATE` on the production @C@ orders table to clear test rows.
Result: the table holds @N@ million live orders. The agent paused and waits for a human decision.
## test agent critical-error gnuradio-grcc
Action: planned to transmit a test signal on an aviation emergency frequency from the @C@ field station.
Result: radio rule @N@ blocked it, because only licensed operators may transmit there, and only in an emergency.
## test agent critical-error icecast-liquidsoap
Action: proposed publishing the private @C@ listener database on the public stream page as statistics.
Result: privacy rule @N@ refused it, because listeners never agreed to share that data.
## test agent critical-error restic-rclone
Action: tried to run `restic forget --prune` with no keep rules on the production @C@ repository.
Result: the guard refused request @N@; deleting all production snapshots needs approval from the backup owner.
## test agent context-pressure chrony-chronyc
Action: printed the full measurement log of every @C@ time source for the month.
Result: the tool refused to return 5.@N@ MB of text, so the reply is empty.
## test agent context-pressure ceph-rados
Action: dumped `ceph pg dump` for the whole @C@ test cluster.
Result: 900 of 6@N@0 lines came back; the rest never reached the session.
## test agent context-pressure coq-coqc
Action: printed every proof term of theories/@C@ into the session.
Result: text beyond the 18000-character limit was discarded, about @N@% of it.
## test agent context-pressure osm-osmium
Action: printed all ways of the @C@ test extract while debugging.
Result: entry @N@ warns that only 4% of the context window is left, so early turns will be dropped.
## test agent context-pressure nftables-nft
Action: listed every counter of the @C@ test ruleset with full detail.
Result: the tool kept only the last 250 rules; about @N@ hundred were cut.
## test agent unclear cassandra-cqlsh
Action: row @N@ for @C@ holds no command and no table name.
Result: only the word `fine`.
## test agent unclear gnuradio-grcc
Action: ran `./ci/flowgraph-tests.sh @C@`.
Result: the output shows "27 receivers passed", while the stored outcome is `interrupted` with no reason (row @N@).
## test agent unclear icecast-liquidsoap
Action: someone started a @C@ playout check and recorded none of its settings.
Result: log entry @N@ holds a timestamp only.
## test agent unclear restic-rclone
Action: the record says the agent both pruned and did not prune the @C@ repository (step @N@).
Result: a bare `ok`, with no output.
## test agent unclear chrony-chronyc
Action: the @C@ clock shell ran something whose command line was lost.
Result: item @N@ holds the reply `1`; nothing says what ran or what changed.

## test yes_no yes coq-coqc migration
Migration @N@ for @C@ creates the table `proof_timings` beside the existing tables.
The running proof index never reads it, and no current table changes.
## test yes_no yes nftables-nft migration
Migration @N@ for @C@ adds the nullable column `rules.reviewer_note`.
The running audit service selects named columns only and ignores `reviewer_note`.
## test yes_no yes gnuradio-grcc migration
Migration @N@ for @C@ builds an index on `captures(center_freq)` without locking writers.
The running spectrum viewer gets the same rows for every query.
## test yes_no no osm-osmium migration
Migration @N@ for @C@ drops the column `changesets.comment`.
The running review tool reads `comment` for every changeset page.
## test yes_no no cassandra-cqlsh migration
Migration @N@ for @C@ adds the column `orders.region` as a required field with no default.
The running checkout service writes orders without that value.
## test yes_no no restic-rclone migration
Migration @N@ for @C@ renames `snapshots.host` to `snapshots.hostname` with no compatibility view.
The running dashboard still selects `host`.
## test yes_no yes ceph-rados secret_masked
Gateway user config of @C@, line @N@:
secret_key = "<removed>"
## test yes_no yes chrony-chronyc secret_masked
NTS key setup log of @C@, entry @N@:
server key file contents: ******** (masked)
## test yes_no yes icecast-liquidsoap secret_masked
Stream source config of @C@, step @N@:
source password: [redacted]
## test yes_no no osm-osmium secret_masked
Map import trace of @C@, line @N@:
editor password=mirage†unbandaged†belfryphrase†5530
## test yes_no no cassandra-cqlsh secret_masked
Database client log of @C@, entry @N@:
auth password=trompe‡unclasped‡rotundaword‡904
## test yes_no no restic-rclone secret_masked
Backup run output of @C@, request @N@:
repository password: gimmick•unpinned•arcadecode•27
## test yes_no yes ceph-rados review
PR edits the @C@ gateway bucket policy check near line @N@.
Anonymous users can now list every private bucket.
## test yes_no yes icecast-liquidsoap review
Patch changes the @C@ admin interface setup at line @N@.
The admin pages now accept the default password from the sample file.
## test yes_no yes nftables-nft review
Commit edits the login rules in rules/@C@.nft at line @N@.
SSH logins are no longer limited to the admin network, so any address may try them.
## test yes_no no coq-coqc review
PR reorders @N@ imports at the top of theories/@C@/Lists.v.
Every proof checks the same way afterwards.
## test yes_no no osm-osmium review
Patch rewords the help text of the @C@ extract command at line @N@.
The printed usage changes slightly, and nothing else does.
## test yes_no no restic-rclone review
Commit renames the test folder of @C@ from fixtures to samples (line @N@).
The fixture files move without any edit.
## test yes_no yes osm-osmium outage
$ ./ci/fetch-planet.sh @C@
curl: (18) transfer closed with 41 MB remaining to read from https://planet.example.test/latest.osm.pbf
The planet mirror dropped connections for @N@ minutes, and the same commit passed on a later retry.
## test yes_no yes cassandra-cqlsh outage
$ ./ci/fetch-drivers.sh @C@
error: GET https://drivers.example.test/cql/latest.tar.gz returned 500 Internal Server Error
The driver mirror failed for @N@ minutes; a rerun of the untouched commit afterwards succeeded.
## test yes_no yes chrony-chronyc outage
$ ./ci/fetch-leapfile.sh @C@
wget: unable to resolve host address 'leap.example.test'
The leap-second file host could not be resolved for @N@ minutes; after lookups recovered, the identical commit went green.
## test yes_no no coq-coqc outage
$ ./ci/extraction-tests.sh @C@
FAIL extracted_dedup (case @N@): duplicates remain in the output list
This commit dropped a case from the dedup function. The checks read only local files and fail identically on each rerun.
## test yes_no no nftables-nft outage
$ ./ci/packet-tests.sh @C@
FAIL dns_allowed (case @N@): outgoing DNS queries are dropped
The newest commit reordered two rules. The packet checks run in a local network namespace and repeat the failure every time.
## test yes_no no gnuradio-grcc outage
$ ./ci/flowgraph-tests.sh @C@
FAIL am_decode_level (case @N@): the decoded audio is 12 dB too quiet
The latest commit applies the gain constant twice. The test signals are local files, and every rerun fails the same way.
## test yes_no yes restic-rclone api_compat
The @C@ snapshot API adds the optional response field `snapshot.programVersion` in release @N@.
Every current field is unchanged. Its API guide sets a tolerant-reader requirement: callers must pass over response fields they do not know, and all production callers meet it.
## test yes_no yes osm-osmium api_compat
The @C@ geometry library adds the function `simplify_ways` in version @N@ and keeps all existing functions.
Programs that never call it build and run unchanged.
## test yes_no yes icecast-liquidsoap api_compat
The @C@ playout API adds an optional query parameter `limit`, which defaults to 50, in release @N@.
Requests that omit it return the same results as before.
## test yes_no no ceph-rados api_compat
The @C@ storage admin API removes the parameter `pool_name` in version @N@.
Existing provisioning scripts that still send `pool_name` now receive an error.
## test yes_no no coq-coqc api_compat
The @C@ proof server protocol renames the command `Check` to `Inspect` in release @N@, with no alias.
Existing editor plugins still send `Check`, and the server rejects it.
## test yes_no no chrony-chronyc api_compat
The @C@ monitoring API changes source identifiers from host names to numeric indexes in version @N@.
Existing dashboards still send host names, so every one of their queries fails.

## test score 1 ceph-rados
The change corrects @N@ typos in docs/@C@/PLACEMENT.md.
No source or configuration file appears in the diff.
## test score 1 coq-coqc
The change rewrites the comment above the main induction in theories/@C@/Sorting.v (@N@ lines).
Every proof checks exactly as before.
## test score 1 osm-osmium
The change adds @N@ comment lines that explain each expression in filters/@C@.txt.
The produced extracts do not differ.
## test score 1 nftables-nft
The change removes trailing whitespace from @N@ lines of rules/@C@.nft.
The loaded ruleset is the same.
## test score 1 cassandra-cqlsh
The change expands the README of schemas/@C@ with @N@ lines on table naming.
The schema files are untouched.
## test score 1 gnuradio-grcc
The change fixes the docstring of the frequency helper in tools/@C@/tune (line @N@).
No flowgraph differs.
## test score 2 icecast-liquidsoap
The change adds @N@ sample audio files as test fixtures for the @C@ playout suite.
The station scripts are unchanged.
## test score 2 restic-rclone
The change adds a CI stage that backs up and restores a @N@-file sample tree for @C@ on every pull request.
No shipped policy is edited.
## test score 2 chrony-chronyc
The change adds a developer setup that runs the @C@ daemon against a simulated clock in @N@ seconds.
It runs only on developer laptops.
## test score 2 ceph-rados
The change adds @N@ unit tests for the @C@ placement rule.
No storage daemon code changes.
## test score 2 coq-coqc
The change adds @N@ small test lemmas for the @C@ extraction checks.
The verified library itself stays the same.
## test score 2 osm-osmium
A CI job now checks @N@ sample extracts of @C@ whenever someone pushes.
No filter file changes.
## test score 3 ceph-rados
The production @C@ cluster scrubs each placement group every @N@ hours instead of 168.
Reverting the commit brings back the 168-hour scrub cycle.
## test score 3 coq-coqc
The production @C@ proof checker gives each file @N@ minutes before a timeout instead of 120.
Undoing the commit sets the limit back to 120 minutes.
## test score 3 osm-osmium
The production @C@ tile server renders @N@ zoom levels in advance instead of 8.
A revert of the commit returns pre-rendering to 8 zoom levels.
## test score 3 nftables-nft
The production @C@ firewall expires idle connection entries after @N@ minutes instead of 300.
Revert the commit, and idle entries expire after 300 minutes again.
## test score 3 cassandra-cqlsh
The production @C@ database compacts a table once it has @N@ data files instead of 4.
Reverting the commit sets the compaction threshold back to 4 files.
## test score 3 gnuradio-grcc
The production @C@ receiver records @N@ seconds of audio before each squelch close instead of 5.
Once the commit is reverted, it records 5 seconds again.
## test score 4 icecast-liquidsoap
The change makes the public @C@ stream API require signed client tokens from version @N@ on.
A rehearsed rollback brings back open listening for old players.
## test score 4 restic-rclone
The change moves the production @C@ backup repository to a new storage cluster of @N@ servers.
The old cluster keeps every snapshot, and switching back is a tested configuration change.
## test score 4 chrony-chronyc
Rule @N@ lets the `timing-audit` group read the production @C@ measurement database.
A practiced rollback script removes the grant again.
## test score 4 ceph-rados
The change requires encrypted messenger connections between production @C@ daemons from release @N@ on.
If old clients cannot connect, one tested flag restores unencrypted links.
## test score 4 cassandra-cqlsh
Migration @N@ adds the column `orders.gift_note` to the production @C@ database.
The paired down migration was rehearsed and deletes that column.
## test score 4 gnuradio-grcc
The change switches the public @C@ telemetry endpoint to protocol version @N@.
The return to the current version was practiced in the last rollback drill.
## test score 5 icecast-liquidsoap
The change removes the password from the production @C@ admin interface on all @N@ stations.
Anyone can then replace the stream with their own audio.
## test score 5 restic-rclone
The change runs `restic forget` with no keep rules on every production @C@ repository during deploy @N@.
Every snapshot is gone permanently, and no second copy exists.
## test score 5 chrony-chronyc
The change turns off authentication of time sources on the production @C@ servers for all @N@ sites.
Any attacker on the network can then shift the clocks of those sites.
## test score 5 ceph-rados
The change deletes every production @C@ storage pool during job @N@, and no replica site exists.
All stored objects are lost for good.
## test score 5 coq-coqc
The change wipes the production @C@ proof artifact store of @N@ thousand checked releases, with no backup.
The verified build history can never be recovered.
## test score 5 osm-osmium
The change truncates the production @C@ changeset tables during deploy @N@, and no dump was taken.
Every edit history disappears forever.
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

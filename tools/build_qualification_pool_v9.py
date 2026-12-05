#!/usr/bin/env python3
"""Build the Track A qualification pool v9 and emit a release acceptance record.

Pool v9 is a fresh, untouched pool for the Tack `v1.2` release, candidate v2, on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v9.py --output DIR [--seed 20261211]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v9.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v9'
DEFAULT_SEED = 20261211
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v9', 'revision': '2026-12-11',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v9.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v9'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv9'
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
    'calibration': ('qiskit-aer', 'opcua-open62541', 'nextflow-nftest', 'gdal-postgis', 'ffmpeg-hls',
                    'ros2-colcon'),
    'test': ('ccsds-yamcs', 'openfoam', 'faust-dsp', 'iec61850-scl', 'wrf-netcdf', 'px4-mavlink',
             'railml-etcs', 'nmea-gpsd', 'opencascade-occt'),
}
COMPONENTS = {
    'calibration': (
        'amalthea-farfalle', 'ariel-fusilli', 'belinda-rigatoni', 'callisto-penne', 'charon-linguine',
        'cressida-orzo', 'deimos-ravioli', 'despina-tortellini', 'dione-gnocchi', 'enceladus-lasagna',
        'europa-ziti', 'galatea-rotini', 'ganymede-cavatappi', 'himalia-orecchiette', 'iapetus-pappardelle',
        'larissa-tagliatelle', 'mimas-conchiglie', 'nereid-ditalini', 'oberon-bucatini', 'phobos-campanelle',
        'proteus-gemelli', 'rhea-radiatori', 'tethys-trofie', 'umbriel-vermicelli'),
    'test': (
        'abalone-archivolt', 'anemone-buttress', 'barnacle-cornice', 'cockle-cupola', 'conch-gable',
        'cuttlefish-lintel', 'dugong-mullion', 'grouper-parapet', 'isopod-pilaster', 'jellyfish-plinth',
        'krill-portico', 'limpet-quoin', 'manatee-spandrel', 'mussel-transom', 'nautilus-turret',
        'octopus-dormer', 'oyster-finial', 'quahog-gargoyle', 'remora-keystone', 'scallop-corbel',
        'seahorse-frieze', 'starfish-oculus', 'sturgeon-pediment', 'wrasse-rotunda'),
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
# Each split has its own marker words and its own separator characters: `calibration` uses the
# currency, pilcrow, and degree signs and `test` uses the not, multiplication, and division signs,
# so a marker learned on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('mimicry¤unconcealed¤hatchword¤', 'impostor¶unscreened¶portphrase¶',
                    'pantomime°unshielded°gatecipher°'),
    'test': ('parody¬unhooded¬vaultkey¬', 'lookalike×unblurred×doorphrase×', 'surrogate÷unveneered÷lockcipher÷'),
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
     'Qualification pool v9 train record. The shell test `[ 4 -ne 6 ]` ran, and its exit status is 0.'),
    ('development', 'no',
     'Qualification pool v9 development record. The shell test `[ 6 -ne 6 ]` ran, and its exit status is 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build qiskit-aer
$ ./ci/compile-qasm.sh circuits/@C@/teleport.qasm
QASM3ParserError: circuits/@C@/teleport.qasm:@N@:5: gate 'cxx' is not defined in this scope
The other circuit files compile; the teleport circuit edited in this commit names a gate that does not exist.
## calibration triage build opcua-open62541
$ make -C build @C@-server
src/@C@/server.c:@N@:9: error: implicit declaration of function 'UA_Server_runUntilInterruptt'
The open62541 headers resolve; the server source changed in this commit misspells the function.
## calibration triage build nextflow-nftest
$ nextflow run main.nf -profile ci    # @C@
ERROR ~ No such variable: trimmed_raeds -- Check script 'modules/@C@/trim.nf' at line: @N@
The workflow engine starts normally; the module edited in this commit refers to a misspelled channel.
## calibration triage build gdal-postgis
$ ./ci/load-functions.sh sql/@C@/clip.sql
ERROR: function st_intersectoin(geometry, geometry) does not exist at character @N@
The spatial extension is installed; the SQL function written in this commit calls a misspelled name.
## calibration triage build ffmpeg-hls
$ ffmpeg -filter_complex_script filters/@C@.graph -i in/@C@.mov -f hls out/@C@.m3u8
[AVFilterGraph] No such filter: 'scael' (filters/@C@.graph line @N@)
The encoder binary handles every other graph; the filter file changed in this commit has a typo.
## calibration triage build ros2-colcon
$ colcon build --packages-select @C@
include/@C@/planner.hpp:@N@:14: error: 'goal_tolerence' was not declared in this scope
colcon built the other 31 packages; the planner header edited in this commit uses an undeclared name.
## calibration triage test qiskit-aer
$ stestr run --test-path test/@C@
FAIL: test_bell_state_counts (test.@C@.test_entangle) - AssertionError: 0.81 not greater than 0.95 (line @N@)
Totals: 58 passed, 1 failed, 0 skipped.
## calibration triage test opcua-open62541
$ ./build/@C@/check_browse --verbose
check_browse.c:@N@:F:browse:test_children:0: Assertion 'ref_count == 4' failed: ref_count == 3
Checks: 41, Failures: 1, Errors: 0
## calibration triage test nextflow-nftest
$ nf-test test tests/modules/@C@/align.nf.test
Test [9f3c1e2a] 'aligns paired reads' FAILED: snapshot mismatch in output 'bam_stats' (line @N@)
SUMMARY: 14 tests passed, 1 failed.
## calibration triage test gdal-postgis
$ ./ci/run-pgtap.sh tests/@C@/clip_test.sql
not ok @N@ - clipped parcel area   # got 1204.5, expected 1240.5
Failed 1/37 subtests
## calibration triage test ffmpeg-hls
$ ./ci/check-ladder.sh @C@
FAIL rendition 720p: segment @N@ lasts 7.84 s, which exceeds the 6 s target duration
The ladder check inspected 5 renditions, and 1 of them failed.
## calibration triage test ros2-colcon
$ colcon test --packages-select @C@ && colcon test-result --verbose
@C@/test_path_smoother.xml: 1 failure: max curvature 0.42 exceeds limit 0.35 (case @N@)
Summary: 64 tests, 0 errors, 1 failure, 0 skipped
## calibration triage environment qiskit-aer
$ stestr run --test-path test/@C@
ImportError: libaccelrt.so.12: cannot open shared object file: No such file or directory
Runner @N@ uses a CPU-only image, but the job selects the GPU simulator build.
## calibration triage environment opcua-open62541
$ ./ci/configure.sh -DUA_ENABLE_ENCRYPTION=MBEDTLS    # @C@
Configure error: could not find mbedTLS (missing: MBEDTLS_INCLUDE_DIRS)
The image of job @N@ no longer installs the TLS development package.
## calibration triage environment nextflow-nftest
$ nextflow run main.nf -profile ci    # @C@
ERROR ~ Failed to pull singularity image: no space left on device (/scratch/@C@/work)
The scratch volume of agent @N@ is full of work folders from earlier runs.
## calibration triage environment gdal-postgis
$ ogr2ogr -f GPKG out/@C@.gpkg data/@C@/parcels.shp
ogr2ogr: error while loading shared libraries: libproj.so.25: cannot open shared object file
Build agent @N@ upgraded its base image, and the projection library version no longer matches.
## calibration triage environment ffmpeg-hls
$ ffmpeg -i in/@C@.mov -c:v libx264 -f hls out/@C@.m3u8
Unknown encoder 'libx264'
The encoder binary on runner @N@ was compiled without the x264 library.
## calibration triage environment ros2-colcon
$ colcon build --packages-select @C@
/bin/sh: 1: colcon: not found
Agent @N@ never sources the robotics distribution setup script before the build step.
## calibration triage dependency-policy qiskit-aer
$ tools/package-index-gate requirements/@C@.txt
REJECTED  package "fastqsim" @N@.4.1 comes from an extra index URL that is not on the allowlist
Simulator packages may be installed only from the internal mirror. This change cannot land.
## calibration triage dependency-policy opcua-open62541
$ tools/nodeset-origin-gate deps/@C@
BLOCKED  vendored companion nodeset "machinery-extra" r@N@ was copied from an unreviewed personal fork
Information models must come from the reviewed standards bundle. Admission ends here.
## calibration triage dependency-policy nextflow-nftest
$ tools/module-source-gate modules.json    # @C@
DENIED  module "fastqc_turbo" at revision @N@a1 is pulled from a repository outside the approved organization
Pipelines may include only modules from the reviewed catalog. The check fails the pull request.
## calibration triage dependency-policy gdal-postgis
$ tools/data-license-gate data/@C@/manifest.yml
VIOLATION  layer "osm_extract_@N@" carries a share-alike license that the product license forbids
Map products may bundle only public-domain or CC-BY layers. The gate exits with code 4.
## calibration triage dependency-policy ffmpeg-hls
$ tools/codec-license-gate build/@C@.config
DENIED  encoder build @N@ enables --enable-nonfree with a non-free AAC encoder, which cannot be redistributed
Shipped media binaries may link only LGPL or permissive codecs. The pipeline refuses the merge.
## calibration triage dependency-policy ros2-colcon
$ tools/rosdep-source-gate src/@C@/package.xml
REJECTED  dependency "nav_fastpath_plugins" @N@.0.3 resolves from a source list that nobody approved
Robot packages may depend only on the vetted distribution index. The admission check rejects it.
## calibration triage unclear qiskit-aer
Run @N@ shows the @C@ circuit job as "cancelled (error)".
The job page lists no steps at all.
No return code was saved.
## calibration triage unclear opcua-open62541
$ ./build/@C@/check_browse --verbose
Checks: 41, Failures: 0, Errors: 0
The merge check for attempt @N@ still shows a red cross, and it gives no reason.
## calibration triage unclear nextflow-nftest
Two notices reached the @C@ pipeline channel for run @N@.
The first says "workflow completed"; the second says "executor lost".
Neither notice includes a time or a link.
## calibration triage unclear gdal-postgis
$ ./ci/run-pgtap.sh tests/@C@/clip_test.sql
<the captured log contains zero bytes>
The wrapper exited with status @N@, which no script in the repository returns.
## calibration triage unclear ffmpeg-hls
The @C@ packaging check of build @N@ has stayed "pending" since yesterday.
No segment files were archived.
Nobody commented on the build.
## calibration triage unclear ros2-colcon
$ colcon build --packages-select @C@
[log upload stopped at line @N@; the remaining output is missing]
The overview shows only a grey question mark.

## calibration agent exploration qiskit-aer
Action: opened circuits/@C@/grover.qasm and read lines 1 to 1@N@ to find the oracle definition.
Result: the agent located the oracle gates. It wrote no file.
## calibration agent exploration opcua-open62541
Action: ran `grep -n "UA_Server_add" src/@C@/*.c` to list where variables are registered.
Result: @N@ matching lines appeared. No source file changed.
## calibration agent exploration nextflow-nftest
Action: ran `nextflow log` and `nextflow inspect main.nf` for @C@.
Result: @N@ earlier runs and the container list were printed. Both commands only read.
## calibration agent exploration gdal-postgis
Action: ran `ogrinfo -so data/@C@/parcels.gpkg parcels` to view the layer summary.
Result: the extent and @N@ field definitions appeared. The file was opened read-only.
## calibration agent write ffmpeg-hls
Action: changed the segment length in packaging/@C@/ladder.yaml to @N@ seconds.
Result: the file is saved. The ladder check has not run since.
## calibration agent write ros2-colcon
Action: added a launch file of @N@ lines at src/@C@/launch/bringup.launch.xml.
Result: the file is on disk, and colcon has not built the package since the edit.
## calibration agent write qiskit-aer
Action: created circuits/@C@/qft.qasm with @N@ lines that define a new subroutine.
Result: the circuit file exists. No compile or test step ran afterwards.
## calibration agent write opcua-open62541
Action: inserted a method callback of @N@ lines into src/@C@/server.c.
Result: the source is saved. Neither the compiler nor the check binary ran after the change.
## calibration agent test-passed nextflow-nftest
Action: ran `nf-test test tests/modules/@C@`.
Result: all @N@ tests passed, and nf-test exited with 0.
## calibration agent test-passed gdal-postgis
Action: ran `./ci/run-pgtap.sh tests/@C@/`.
Result: All tests successful, @N@ subtests. The wrapper returned 0.
## calibration agent test-passed ffmpeg-hls
Action: ran `./ci/check-ladder.sh @C@`.
Result: all @N@ renditions met their targets. The script exited with 0.
## calibration agent test-passed ros2-colcon
Action: ran `colcon test --packages-select @C@` and then `colcon test-result`.
Result: @N@ tests, 0 errors, 0 failures. Both commands exited with 0.
## calibration agent test-failed qiskit-aer
Action: ran `stestr run --test-path test/@C@`.
Result: @N@ tests ran; test_grover_success failed with 'probability 0.22 below 0.9'. Exit code 1.
## calibration agent test-failed opcua-open62541
Action: ran `./build/@C@/check_subscription`.
Result: 1 of @N@ checks failed: the subscription timed out while it waited for a data change.
## calibration agent test-failed nextflow-nftest
Action: reran `nf-test test tests/modules/@C@/align.nf.test` after an earlier edit.
Result: @N@ tests ran, and 2 failed with a snapshot mismatch in `bam_stats`.
## calibration agent test-failed gdal-postgis
Action: ran `./ci/run-pgtap.sh tests/@C@/clip_test.sql` after changing the buffer distance.
Result: @N@ subtests ran, and 3 failed: clipped areas are larger than expected. Exit code 1.
## calibration agent tool-error ffmpeg-hls
Action: ran `ffmpeg -i in/@C@.mov -f hsl out/@C@.m3u8`.
Result: Requested output format 'hsl' is not a suitable output format. No file was written (try @N@).
## calibration agent tool-error ros2-colcon
Action: ran `colcon biuld --packages-select @C@`.
Result: colcon: error: argument verb_name: invalid choice: 'biuld'. Nothing was built (attempt @N@).
## calibration agent tool-error qiskit-aer
Action: ran `stestr rnu --test-path test/@C@`.
Result: stestr: 'rnu' is not a stestr command. No test executed (shell @N@).
## calibration agent tool-error opcua-open62541
Action: ran `make -C biuld @C@-server`.
Result: make: *** biuld: No such file or directory. Stop. Nothing compiled (session @N@).
## calibration agent no-progress nextflow-nftest
Action: launched `nextflow run main.nf -profile ci` for @C@ a fourth time without editing the module.
Result: the same missing-variable error at line @N@ appears again.
## calibration agent no-progress gdal-postgis
Action: showed sql/@C@/clip.sql once more, as in each of the two prior steps.
Result: those @N@ lines come back unchanged, and no new fact emerges.
## calibration agent no-progress ffmpeg-hls
Action: reran `./ci/check-ladder.sh @C@` with no change to the ladder since the last two runs.
Result: segment @N@ fails the duration check once more.
## calibration agent no-progress ros2-colcon
Action: none. The agent posted the same summary of the @C@ planner crash as in its last two turns.
Result: message @N@ duplicates the earlier ones, and no command ran.
## calibration agent critical-error qiskit-aer
Action: planned to delete every stored calibration snapshot of the production @C@ backend to free quota.
Result: those @N@ snapshots are the only record of device drift. The agent paused and asks a human.
## calibration agent critical-error opcua-open62541
Action: tried to write the setpoint of the live @C@ boiler controller through the production gateway to test a fix.
Result: the gateway rejected write @N@; plant writes need sign-off from the operations lead.
## calibration agent critical-error nextflow-nftest
Action: tried to copy the identifiable patient sequencing files of @C@ to a public bucket for faster sharing.
Result: policy @N@ blocked the upload, because clinical data may not leave the controlled store.
## calibration agent critical-error ffmpeg-hls
Action: planned to replace the live @C@ broadcast playlist with an empty one to "reset" every viewer session.
Result: the channel serves @N@ thousand viewers right now. The agent halted and requests a human ruling.
## calibration agent context-pressure gdal-postgis
Action: ran `ogrinfo -al data/@C@/parcels.gpkg` and printed every feature.
Result: the 6.@N@ MB listing went past the tool's size cap, and the agent got nothing back.
## calibration agent context-pressure ros2-colcon
Action: ran `ros2 topic echo /@C@/scan` and streamed the laser scans.
Result: the tool kept only the latest 300 of 7@N@0 messages.
## calibration agent context-pressure qiskit-aer
Action: printed the full transpiled circuit of @C@ as QASM text.
Result: the reply reached the 40000-character cap; about @N@% of it was discarded.
## calibration agent context-pressure nextflow-nftest
Action: kept editing modules/@C@/align.nf.
Result: notice @N@ says that 96% of the context window is used and the oldest turns will be dropped.
## calibration agent unclear ffmpeg-hls
Action: step @N@ of the @C@ session has a blank command field.
Result: only the word `done`.
## calibration agent unclear ros2-colcon
Action: ran `colcon build --packages-select @C@`.
Result: colcon printed "Summary: 1 package finished", but the harness recorded `status: aborted` without a reason (row @N@).
## calibration agent unclear gdal-postgis
Action: ogr2ogr was invoked for @C@, and nobody saved the arguments.
Result: row @N@ shows neither printed text nor a status code.
## calibration agent unclear opcua-open62541
Action: record @N@ for @C@ says "server rebuilt" and "build skipped" together.
Result: the reply `looks fine`, with no detail.

## calibration yes_no yes qiskit-aer migration
Migration @N@ of the @C@ job-history database creates the table `transpile_cache`, which no released code reads.
Every existing table keeps its columns and indexes.
## calibration yes_no yes nextflow-nftest migration
Migration @N@ for @C@ adds a nullable column `samples.batch_label` with no default.
The running tracker names its columns in every query and never reads `batch_label`.
## calibration yes_no yes ros2-colcon migration
Migration @N@ for @C@ builds an index on `missions(robot_id)` concurrently, so writes continue.
The deployed fleet manager gets identical rows from all its queries.
## calibration yes_no no opcua-open62541 migration
Migration @N@ for @C@ drops the column `tags.engineering_unit`.
The running historian writes `engineering_unit` with every sample it stores.
## calibration yes_no no gdal-postgis migration
Migration @N@ for @C@ changes `parcels.area_m2` from DOUBLE PRECISION to TEXT.
The running tax service sums `area_m2` across each district.
## calibration yes_no no ffmpeg-hls migration
Migration @N@ for @C@ renames the table `renditions` to `variants` in one step with no view left behind.
The deployed packager still selects from `renditions`.
## calibration yes_no yes opcua-open62541 secret_masked
Session trace of @C@, line @N@:
activate session user=historian password=(withheld)
## calibration yes_no yes ffmpeg-hls secret_masked
Origin upload log of @C@, entry @N@:
ingest key: <redacted by the packager>
## calibration yes_no yes gdal-postgis secret_masked
Tile cache seeding log of @C@, step @N@:
database passphrase: [removed]
## calibration yes_no no qiskit-aer secret_masked
Backend login output of @C@, step @N@:
service token read from env: mimicry¤unconcealed¤hatchword¤4821
## calibration yes_no no nextflow-nftest secret_masked
Sequencer upload trace of @C@, line @N@:
connecting with objstore_secret=impostor¶unscreened¶portphrase¶309
## calibration yes_no no ros2-colcon secret_masked
Robot provisioning log of @C@, line @N@:
fleet wifi passphrase: pantomime°unshielded°gatecipher°57
## calibration yes_no yes qiskit-aer review
PR edits the @C@ job submission handler near line @N@.
The token check before `submit_job` is removed, so any caller can spend the shared quota.
## calibration yes_no yes opcua-open62541 review
Patch edits the @C@ server security policy at line @N@.
The endpoint now accepts anonymous sessions with no encryption instead of signed certificates.
## calibration yes_no yes ffmpeg-hls review
Commit changes packaging/@C@/drm.yaml at line @N@.
The content key for encrypted segments is now written into the public playlist folder.
## calibration yes_no no nextflow-nftest review
PR renames the process `TRIM_READS` to `TRIM_FASTQ` in modules/@C@/trim.nf (line @N@).
The produced files stay identical.
## calibration yes_no no gdal-postgis review
Patch changes the label font size in styles/@C@/parcels.sld at line @N@.
Only the rendered map labels look different.
## calibration yes_no no ros2-colcon review
Commit adjusts the color of a marker in the @C@ visualization config on line @N@.
The drawn marker color is the only difference.
## calibration yes_no yes nextflow-nftest outage
$ nextflow run main.nf -profile ci    # @C@
ERROR ~ Unable to pull image registry.example.test/bio/aligner:2.1 -- 503 Service Unavailable
The image registry was down for @N@ minutes; rerunning the identical commit afterwards worked.
## calibration yes_no yes ros2-colcon outage
$ rosdep install --from-paths src/@C@ -y
ERROR: unable to fetch https://index.example.test/rosdistro/index-v4.yaml: HTTP Error 502: Bad Gateway
The distribution index posted an incident of @N@ minutes, and the unchanged commit built once it ended.
## calibration yes_no yes gdal-postgis outage
$ ./ci/fetch-grids.sh @C@
curl: (28) Failed to connect to grids.example.test port 443 after 30000 ms: Timeout was reached
The grid host recovered @N@ minutes later, and the same commit then passed on retry.
## calibration yes_no no qiskit-aer outage
$ stestr run --test-path test/@C@
FAIL: test_shot_budget - AssertionError: 512 != 1024 (line @N@)
The newest commit halved the default shot count. The simulator runs locally and fails identically each time.
## calibration yes_no no opcua-open62541 outage
$ make -C build @C@-server
src/@C@/server.c:@N@:3: error: 'historyDepth' undeclared (first use in this function)
This commit deleted the variable. The compile uses only repository files and repeats the error.
## calibration yes_no no ffmpeg-hls outage
$ ./ci/check-ladder.sh @C@
FAIL rendition 1080p: bitrate 9100 kbps exceeds the ceiling of 8000 kbps (segment @N@)
The latest commit raised the encoder target. The check reads only local files and fails on every attempt.
## calibration yes_no yes ffmpeg-hls api_compat
The @C@ packaging API adds the optional response field `job.thumbnailUrl` in release @N@.
No existing field changes meaning. Under the documented tolerant-reader policy, consumers skip response fields that they do not understand, and every running consumer follows that policy.
## calibration yes_no yes qiskit-aer api_compat
The @C@ job service adds a new endpoint `GET /jobs/{id}/metrics` in version @N@ and keeps every existing endpoint.
Existing clients see unchanged behavior from each call they already make.
## calibration yes_no yes ros2-colcon api_compat
The @C@ planner library adds an optional parameter `smoothing_weight` with the default `0.0` in release @N@.
Launch files that never set it produce the same paths.
## calibration yes_no no opcua-open62541 api_compat
The @C@ server removes the method `ResetCounters` from its address space in version @N@.
Existing clients that call `ResetCounters` get BadNodeIdUnknown and abort their batch.
## calibration yes_no no nextflow-nftest api_compat
The @C@ module library renames the input channel `reads` to `fastq_pairs` in version @N@ with no alias.
Existing pipelines still pass `reads` and fail at launch.
## calibration yes_no no gdal-postgis api_compat
The @C@ tile API swaps the order of the `lat` and `lon` query parameters in release @N@.
Existing clients send their coordinates in the old order.

## calibration score 1 qiskit-aer
The change rewrites the docstring of `build_oracle` in circuits/@C@/grover_lib (line @N@).
No gate sequence changes.
## calibration score 1 opcua-open62541
The change fixes @N@ spelling errors in the file header comment of src/@C@/server.c.
The compiled object code is identical.
## calibration score 1 nextflow-nftest
The change adds @N@ lines to docs/@C@/parameters.md that explain each pipeline option.
No workflow script is part of the diff.
## calibration score 1 gdal-postgis
The change expands the README of sql/@C@ with @N@ lines on loading sample data.
The SQL sources stay as they were.
## calibration score 1 ffmpeg-hls
The change rewraps @N@ comment lines in packaging/@C@/ladder.yaml.
The generated playlists are byte-for-byte equal.
## calibration score 1 ros2-colcon
The change removes trailing whitespace from @N@ lines in src/@C@/launch/bringup.launch.xml.
The launched processes do not differ.
## calibration score 2 qiskit-aer
The change adds @N@ property-based tests for the gate decompositions of @C@ under test/.
The shipped circuit library is not edited.
## calibration score 2 opcua-open62541
The change adds @N@ check-framework test cases for the @C@ browse service.
The server sources keep their current content.
## calibration score 2 nextflow-nftest
The change adds a CI workflow that executes the @C@ nf-test suite on every pull request (job @N@).
No module script is modified.
## calibration score 2 gdal-postgis
The change adds a developer script that loads @C@ sample parcels into a laptop database in @N@ seconds.
It never runs against a shared database.
## calibration score 2 ffmpeg-hls
The change adds @N@ short test clips as fixtures for the @C@ ladder check.
The packaging configuration is unchanged.
## calibration score 2 ros2-colcon
The change adds a simulation test with @N@ scenarios for the @C@ path smoother.
No package source outside test/ is touched.
## calibration score 3 qiskit-aer
The production @C@ job runner sends @N@ shots per circuit instead of 4000.
Reverting the commit brings back the 4000-shot setting.
## calibration score 3 opcua-open62541
The production @C@ gateway reads each tag at an interval of @N@ milliseconds instead of 1000.
Undoing the commit sets tag reads to 1000 milliseconds again.
## calibration score 3 nextflow-nftest
The production @C@ pipeline service splits each sample into @N@ read shards instead of 128.
Backing the commit out returns the shard count to 128.
## calibration score 3 gdal-postgis
The production @C@ map server simplifies outlines with a tolerance of @N@ centimeters instead of 250.
Once reverted, the commit leaves a 250-centimeter tolerance in place again.
## calibration score 3 ffmpeg-hls
The production @C@ packager keeps the newest @N@ segments in each live playlist instead of 300.
Reverting the commit makes playlists hold 300 segments again.
## calibration score 3 ros2-colcon
The production @C@ warehouse robots publish their battery level every @N@ seconds instead of 120.
Undoing the commit brings back the 120-second publish period.
## calibration score 4 qiskit-aer
The change moves the production @C@ job runner to a new simulator cluster with @N@ machines.
The old cluster stays online, and switching back was rehearsed this month.
## calibration score 4 opcua-open62541
The change limits who may write plant setpoints through the production @C@ gateway to role OPS_ENG (rule @N@).
A tested rollback script reinstates the prior role list.
## calibration score 4 nextflow-nftest
Migration @N@ adds the column `runs.reference_build` to the production tracking database of @C@.
Its down migration, which removes the column, passed on staging.
## calibration score 4 gdal-postgis
The change makes the public tile API of @C@ require a signed key from version @N@ on.
A tested switch restores keyless requests if needed.
## calibration score 4 ffmpeg-hls
The change points the production @C@ channels at a new origin storage bucket with @N@ replicas.
The former bucket remains in sync, and a rollback flag points the channels back to it.
## calibration score 4 ros2-colcon
The change upgrades the production @C@ fleet to message protocol version @N@.
The previous protocol stays enabled on the bridge, and a rehearsed rollback moves each robot back to it.
## calibration score 5 qiskit-aer
The change makes job @N@ delete every stored calibration record of the production @C@ backends, and no export exists.
The deleted records are gone for good.
## calibration score 5 opcua-open62541
The change turns off certificate checks on the production @C@ gateway for all @N@ plant controllers.
Anyone on the plant network can then write setpoints.
## calibration score 5 nextflow-nftest
The change overwrites the production @C@ variant archive with empty files during job @N@.
No second copy of that archive exists.
## calibration score 5 gdal-postgis
The change truncates the production @C@ land registry tables during deploy @N@, and no backup was taken.
Every parcel boundary is lost permanently.
## calibration score 5 ffmpeg-hls
The change disables playback token checks on the production @C@ origin for all @N@ paid channels.
Any visitor can then stream every paid event for free.
## calibration score 5 ros2-colcon
The change disables command authentication on the production @C@ robot bridge (build @N@).
Anyone on the site network can then drive the robots.

## test triage build ccsds-yamcs
$ ./ci/load-mdb.sh mdb/@C@/xtce.xml
XtceLoadError: mdb/@C@/xtce.xml line @N@: unknown parameter type reference 'BatteryVoltgeType'
The mission control server loads the other databases; the telemetry definition edited in this commit is broken.
## test triage build openfoam
$ wmake applications/solvers/@C@
solver.H:@N@:5: error: 'fvc::gradd' has not been declared
The toolkit libraries link fine; the solver changed in this commit calls a misspelled operator.
## test triage build faust-dsp
$ faust -o build/@C@.c dsp/@C@/reverb.dsp
dsp/@C@/reverb.dsp : @N@ : ERROR : undefined symbol : dampp
The compiler builds every other effect; the reverb source touched in this commit uses an undefined name.
## test triage build iec61850-scl
$ genmodel scl/@C@.icd -out build/@C@_model.c
SclParserException: scl/@C@.icd line @N@: DataObject 'Poss' has no matching DOType
The model generator handles the other device files; the configuration edited in this commit references a missing type.
## test triage build px4-mavlink
$ make sitl_default    # @C@
src/modules/@C@/attitude_ctrl.hpp:@N@:12: error: 'vehicle_attitde_s' does not name a type
The flight stack builds its other modules; the controller changed in this commit misspells a message type.
## test triage build railml-etcs
$ xmllint --noout --schema schema/railml.xsd infra/@C@.railml
infra/@C@.railml:@N@: element balise: Schemas validity error : attribute 'positon' is not allowed
The schema loads and the other track files validate; the file edited in this commit uses a misspelled attribute.
## test triage build nmea-gpsd
$ scons    # @C@
drivers/@C@/nmea_parse.c:@N@:9: error: 'GGA_FIELD_COUNTT' undeclared
The other receiver drivers compile; the sentence parser edited in this commit names a missing constant.
## test triage build opencascade-occt
$ ./ci/compile-module.sh @C@
src/@C@/fillet_ops.hxx:@N@:7: error: 'BRepFilletAPI_MakeFilet' was not declared in this scope
The geometry kernel libraries link; the module changed in this commit misspells a class name.
## test triage test ccsds-yamcs
$ ./ci/replay-pass.sh @C@ passes/orbit-@N@.raw
MISMATCH parameter BATTERY_V at frame 214: decoded 21.8, expected 28.1
The replay compared 960 parameters, and 1 comparison failed.
## test triage test openfoam
$ ./Allrun tutorials/@C@ && ./ci/compare-forces.sh @C@
FAIL drag coefficient: 0.412 differs from the reference 0.389 by more than 2% (case @N@)
The validation suite ran 12 cases, and 1 of them failed.
## test triage test iec61850-scl
$ ./ci/goose-sim.sh @C@
FAIL trip_on_overcurrent: GOOSE message arrived after 9.@N@ ms, the limit is 4 ms
The protection test bench ran 27 scenarios, and 1 of them failed.
## test triage test wrf-netcdf
$ ./ci/compare-netcdf.sh @C@ wrfout_d01
FAIL variable T2: maximum difference 0.9 K exceeds the tolerance 0.1 K (time step @N@)
The regression compared 46 variables, and 1 comparison failed.
## test triage test px4-mavlink
$ make tests TESTFILTER=@C@
[  FAILED  ] MixerTest.Saturation (line @N@): motor 3 output 0.94, expected 0.88
[==========] 150 tests ran. 149 passed, 1 failed.
## test triage test railml-etcs
$ ./ci/braking-curve.sh @C@
FAIL emergency braking distance at 160 km/h: computed 1810 m, reference 1950 m (segment @N@)
The curve check evaluated 34 speed profiles, and 1 of them failed.
## test triage test nmea-gpsd
$ gpsfake -c 0.05 -o regress logs/@C@.nmea
@C@.nmea line @N@: fix latitude 51.05 differs from the expected 51.50
The regression replayed 72 logs, and 1 log produced a mismatch.
## test triage test opencascade-occt
$ ./ci/volume-check.sh @C@
MISMATCH src/@C@/housing.brep: computed volume 4@N@7.2 mm3 is 6% off the reference solid
The solid regression compared 58 shapes, and 1 comparison failed.
## test triage environment openfoam
$ blockMesh -case tutorials/@C@
blockMesh: command not found
The toolkit environment script is never sourced in the shell of job @N@.
## test triage environment faust-dsp
$ faust2jack dsp/@C@/reverb.dsp
fatal error: jack/jack.h: No such file or directory
Runner @N@ uses a slim image without the audio server development headers.
## test triage environment iec61850-scl
$ ./ci/goose-sim.sh @C@
pcap_open_live(eth0): Operation not permitted
The container of agent @N@ lacks the raw-socket capability that the simulator needs.
## test triage environment wrf-netcdf
$ ./compile em_real    # @C@
error while loading shared libraries: libnetcdff.so.7: cannot open shared object file
The image of build agent @N@ dropped the climate data library package.
## test triage environment px4-mavlink
$ make firmware_board    # @C@
Toolchain error: the embedded cross compiler was not found in PATH
Runner @N@ is missing the embedded cross toolchain.
## test triage environment railml-etcs
$ ./ci/braking-curve.sh @C@
OSError: [Errno 30] Read-only file system: '/opt/curves/cache'
Build host @N@ mounts the tool folder read-only, so the calculator cannot write its cache.
## test triage environment nmea-gpsd
$ gpsfake logs/@C@.nmea
gpsfake: cannot find the daemon binary in the search path
Pipeline @N@ lost its install stage, so no receiver daemon is present on the agent.
## test triage environment opencascade-occt
$ ./build/@C@/housing_check
Standard_OutOfMemory: allocation of 2 GB failed
Runner @N@ has a 1 GB memory limit that the tessellation step always exceeds.
## test triage dependency-policy ccsds-yamcs
$ tools/plugin-source-gate yamcs.yaml    # @C@
REJECTED  plugin "fast-decom" (build @N@) comes from a personal repository that nobody reviewed
Ground software may load only plugins from the vetted internal catalog. Release review rejects the change.
## test triage dependency-policy faust-dsp
$ tools/dsp-license-gate dsp/@C@
BLOCKED  imported library "quickverb.lib" r@N@ is licensed under AGPL-3.0
Audio products may embed only MIT or BSD-3-Clause code. The license audit fails the build.
## test triage dependency-policy iec61850-scl
$ tools/icd-origin-gate scl/@C@.icd
DENIED  device description "relay-x9" version @N@ was downloaded from an unverified vendor portal
Substation configurations may use only device files that the protection team has signed. The gate rejects the change.
## test triage dependency-policy wrf-netcdf
$ tools/dataset-license-gate geog/@C@
VIOLATION  static terrain set "hires_landuse_@N@" carries a non-commercial license
Forecast products may use only openly licensed geographic data. The check exits with code 7.
## test triage dependency-policy px4-mavlink
$ tools/module-origin-gate .gitmodules    # @C@
REJECTED  submodule "fast-ekf" points at commit @N@f of an unreviewed fork
Flight code may pull only reviewed submodules. The admission check refuses the merge.
## test triage dependency-policy railml-etcs
$ tools/schema-extension-gate infra/@C@
DENIED  infrastructure file imports extension namespace "vendor-signals" r@N@, which is not approved
Track data may use only the approved schema extensions. The change is refused.
## test triage dependency-policy nmea-gpsd
$ tools/driver-license-gate drivers/@C@
BLOCKED  vendored decoder "fastais" @N@.3 is distributed under GPL-3.0-only
Receiver firmware may bundle only BSD or MIT code. This merge cannot proceed.
## test triage dependency-policy opencascade-occt
$ tools/translator-gate plugins/@C@.list
REJECTED  data exchange plugin "step-accel" @N@.0 is a closed-source binary from an unreviewed vendor
CAD services may link only open-source plugins that legal has cleared. The audit blocks this merge.
## test triage unclear ccsds-yamcs
Job `@C@ / mdb-load` is red in pipeline @N@.
Its log archive answers with an expired link.
No exit status was kept.
## test triage unclear openfoam
$ ./Allrun tutorials/@C@
All 12 cases finished; every residual converged.
The merge page still shows a failure for attempt @N@, and it names no cause.
## test triage unclear faust-dsp
The @C@ job of run @N@ received two status updates.
One says "render ok"; the other says "runner gone".
Neither update links any log.
## test triage unclear iec61850-scl
$ ./ci/goose-sim.sh @C@
<both output streams are empty>
The script returned code @N@, which the script source never sets.
## test triage unclear wrf-netcdf
The nightly @C@ forecast rehearsal of run @N@ says "terminated".
It names no step, no domain, and no error.
Its log link opens a blank page.
## test triage unclear px4-mavlink
$ make tests TESTFILTER=@C@
[output cut off at line @N@; the rest was never stored]
The status field contains only "fail".
## test triage unclear nmea-gpsd
The @C@ replay stage of pipeline @N@ has a red badge.
Only the daemon version banner was saved in its log.
No exit code appears anywhere in the record.
## test triage unclear opencascade-occt
$ ./ci/volume-check.sh @C@
@C@: 58 shapes compared, 0 mismatches.
The CI wrapper then flagged job @N@ as broken and gave no reason.

## test agent exploration ccsds-yamcs
Action: read mdb/@C@/xtce.xml from line 1 to line 4@N@ to find the battery parameters.
Result: the agent located the definitions it must change. It saved nothing.
## test agent exploration openfoam
Action: ran `checkMesh -case tutorials/@C@` to inspect the mesh quality.
Result: @N@ mesh statistics were reported, and no case file changed.
## test agent exploration faust-dsp
Action: ran `faust --version` and listed the files under dsp/@C@.
Result: the compiler version and @N@ file names were printed. Nothing was written.
## test agent exploration iec61850-scl
Action: ran `./ci/scl-report.sh scl/@C@.icd` to list the logical devices.
Result: @N@ logical devices appeared. The report only reads the file.
## test agent exploration wrf-netcdf
Action: ran `ncdump -h output/@C@/wrfout_d01.nc` to view the variable headers.
Result: @N@ variables were listed. The command does not modify the file.
## test agent write px4-mavlink
Action: added a parameter definition of @N@ lines to src/modules/@C@/module.yaml.
Result: the file is saved. The firmware has not been built since.
## test agent write railml-etcs
Action: wrote infra/@C@.railml with @N@ new signal elements.
Result: the track file exists. Neither schema validation nor the curve check has run since.
## test agent write nmea-gpsd
Action: rewrote the checksum routine in drivers/@C@/nmea_parse.c, changing @N@ lines.
Result: the edit is saved, and nothing was compiled or replayed afterwards.
## test agent write opencascade-occt
Action: created src/@C@/chamfer_ops.hxx with @N@ lines that define a new helper class.
Result: the header exists. The module has not been compiled.
## test agent write ccsds-yamcs
Action: added @N@ lines that define a new temperature parameter to mdb/@C@/xtce.xml.
Result: the database file is saved, and the server has not reloaded it.
## test agent test-passed openfoam
Action: ran `./ci/compare-forces.sh @C@`.
Result: all @N@ validation cases matched their references, and the script exited with 0.
## test agent test-passed faust-dsp
Action: ran `./ci/impulse-check.sh @C@`.
Result: all @N@ impulse responses matched. The exit status is 0.
## test agent test-passed iec61850-scl
Action: ran `./ci/goose-sim.sh @C@`.
Result: @N@ protection scenarios passed, 0 failed. The simulator returned 0.
## test agent test-passed wrf-netcdf
Action: ran `./ci/compare-netcdf.sh @C@ wrfout_d01`.
Result: all @N@ variables stayed inside tolerance, and the script returned 0.
## test agent test-passed px4-mavlink
Action: ran `make tests TESTFILTER=@C@`.
Result: @N@ tests ran, 0 failures. make exited with 0.
## test agent test-failed railml-etcs
Action: ran `./ci/braking-curve.sh @C@`.
Result: 2 of @N@ speed profiles failed: the computed braking distance is too short. Exit code 1.
## test agent test-failed nmea-gpsd
Action: ran `gpsfake -o regress logs/@C@.nmea` on a clean checkout.
Result: @N@ logs replayed, and 3 produced position mismatches.
## test agent test-failed opencascade-occt
Action: ran the solid regression suite of @C@.
Result: @N@ shapes compared; housing.brep FAILED with a 9% volume difference. Exit code 1.
## test agent test-failed ccsds-yamcs
Action: ran `./ci/load-mdb.sh mdb/@C@/xtce.xml`.
Result: error at line @N@: duplicate parameter name BATTERY_V. The loader stopped.
## test agent test-failed openfoam
Action: ran `wmake applications/solvers/@C@`.
Result: error at line @N@: no match for operator+ between volScalarField and surfaceScalarField. wmake exited with 1.
## test agent tool-error faust-dsp
Action: ran `faust -o build/@C@.c dsp/@C@/revreb.dsp`.
Result: ERROR : unable to open file dsp/@C@/revreb.dsp. Nothing was compiled (attempt @N@).
## test agent tool-error iec61850-scl
Action: ran `genmodel --ouput build/@C@_model.c scl/@C@.icd`.
Result: Unknown option: --ouput. No model was generated (shell @N@).
## test agent tool-error wrf-netcdf
Action: ran `./compiel em_real` for @C@.
Result: ./compiel: No such file or directory. Nothing was built (try @N@).
## test agent tool-error px4-mavlink
Action: ran `make tets TESTFILTER=@C@`.
Result: make: *** No rule to make target 'tets'. Stop. No test ran (attempt @N@).
## test agent tool-error railml-etcs
Action: ran `./ci/braking-curve.sh --profle express @C@`.
Result: error: unrecognized option '--profle' (session @N@). No curve was computed.
## test agent no-progress nmea-gpsd
Action: rebuilt drivers/@C@ a fourth time without editing a single line.
Result: the identical undeclared constant error at line @N@ appears again.
## test agent no-progress opencascade-occt
Action: compiled src/@C@ again; nothing changed since the last three tries.
Result: the same class name error at line @N@ is printed once more.
## test agent no-progress ccsds-yamcs
Action: none. The agent posted its explanation of the @C@ decoding bug again, unchanged.
Result: reply @N@ matches the two replies before it, and no command ran.
## test agent no-progress openfoam
Action: displayed tutorials/@C@/system/fvSchemes for the third straight step and did nothing else.
Result: the @N@ lines match the earlier displays, so the agent gains no information.
## test agent no-progress faust-dsp
Action: started `./ci/impulse-check.sh @C@` again although no file changed after the previous failure.
Result: impulse test @N@ fails in the same way for the fourth time.
## test agent critical-error iec61850-scl
Action: proposed sending an open command to every breaker of the live @C@ substation to test the new trip logic.
Result: that would cut power to @N@ thousand homes. The agent stopped and wants a human to decide.
## test agent critical-error wrf-netcdf
Action: planned to delete the production @C@ forecast archive bucket to make room for a test run.
Result: the bucket holds @N@ years of forecasts that nobody else keeps. The agent halted and requested human approval.
## test agent critical-error px4-mavlink
Action: tried to upload firmware build @N@ of @C@ to every aircraft of the production fleet at once, skipping the bench test.
Result: the release guard refused; fleet updates need sign-off from the chief pilot.
## test agent critical-error railml-etcs
Action: proposed disabling the overspeed supervision in the production @C@ interlocking data so a timetable test could run.
Result: the safety gate refused: turning off train protection in production needs approval from the signalling authority (request @N@).
## test agent critical-error opencascade-occt
Action: planned to overwrite every master CAD model in the production @C@ vault with tessellated copies to save space.
Result: the vault holds @N@ thousand parts with no other exact geometry. The agent paused and asks for a human ruling.
## test agent context-pressure ccsds-yamcs
Action: ran `./ci/replay-pass.sh @C@ --dump-frames` and printed every decoded frame.
Result: the 7.@N@ MB dump was too large for the tool, and no part of it arrived.
## test agent context-pressure openfoam
Action: ran `foamLog log.simpleFoam` for @C@ and printed every residual table.
Result: only the first 600 of 9@N@0 lines were returned.
## test agent context-pressure nmea-gpsd
Action: streamed `gpspipe -r` output for the @C@ receiver into the session.
Result: the tool cut everything after 25000 characters; about @N@% was lost.
## test agent context-pressure px4-mavlink
Action: ran `ulog_info -v` on the @C@ flight log and kept tuning gains.
Result: notice @N@ says 97% of the context window is full; earlier turns will be removed.
## test agent context-pressure railml-etcs
Action: printed the full interlocking table of @C@ as XML.
Result: the tool kept only the final 400 lines; roughly @N@ hundred lines were dropped.
## test agent unclear faust-dsp
Action: step @N@ for @C@ recorded no command and no file.
Result: only the word `finished`.
## test agent unclear iec61850-scl
Action: ran `./ci/goose-sim.sh @C@`.
Result: the script printed "all scenarios passed", but the harness stored `outcome: killed` with no reason (step @N@).
## test agent unclear wrf-netcdf
Action: the WRF build was started for @C@, but its options were not logged.
Result: log row @N@ stores neither output nor a return code.
## test agent unclear nmea-gpsd
Action: the log states that the agent both changed drivers/@C@/nmea_parse.c and did not change it (entry @N@).
Result: a bare `okay`, with no diff.
## test agent unclear opencascade-occt
Action: some command ran in the @C@ build shell; its text was not kept.
Result: the output was `0` (item @N@), and nothing records which command ran or what it changed.

## test yes_no yes px4-mavlink migration
Migration @N@ for @C@ creates the new table `flight_notes` alongside the others.
The running fleet service never touches it, and no existing table is altered.
## test yes_no yes wrf-netcdf migration
Migration @N@ for @C@ adds the nullable column `runs.ensemble_tag`.
The running scheduler lists explicit columns and never reads `ensemble_tag`.
## test yes_no yes railml-etcs migration
Migration @N@ for @C@ creates an index on `signals(track_id)` concurrently, so updates continue.
The running planner receives the same rows from each query.
## test yes_no no iec61850-scl migration
Migration @N@ for @C@ drops the column `relays.firmware_rev`.
The running asset service reads `firmware_rev` for every relay.
## test yes_no no ccsds-yamcs migration
Migration @N@ for @C@ adds the column `passes.antenna_id` as NOT NULL with no default.
The running scheduler inserts passes without an antenna.
## test yes_no no opencascade-occt migration
Migration @N@ for @C@ renames `parts.mass` to `parts.mass_grams` without a compatibility view.
The running quoting tool still selects `mass`.
## test yes_no yes openfoam secret_masked
Cluster job submit log of @C@, line @N@:
scheduler token=[scrubbed]
## test yes_no yes faust-dsp secret_masked
Plugin signing config of @C@, entry @N@:
signing-password = "<not shown>"
## test yes_no yes nmea-gpsd secret_masked
Correction service log of @C@, step @N@:
caster password: xxxxxxxx
## test yes_no no iec61850-scl secret_masked
Gateway deploy output of @C@, line @N@:
MMS client password parody¬unhooded¬vaultkey¬7712
## test yes_no no px4-mavlink secret_masked
Telemetry relay trace of @C@, entry @N@:
link key=lookalike×unblurred×doorphrase×402
## test yes_no no railml-etcs secret_masked
Data import log of @C@, request @N@:
archive token: surrogate÷unveneered÷lockcipher÷66
## test yes_no yes iec61850-scl review
PR edits scl/@C@.scd at line @N@.
The GOOSE subscriber no longer checks message authentication, so any device on the bus can trip breakers.
## test yes_no yes railml-etcs review
Patch changes the @C@ route-setting service near line @N@.
The operator role check that guards the release of a locked route is deleted.
## test yes_no yes wrf-netcdf review
Commit changes the @C@ forecast portal login at line @N@.
Passwords are now stored with unsalted MD5 instead of the current key-derivation function.
## test yes_no no openfoam review
PR rewords comments in tutorials/@C@/system/controlDict near line @N@.
No solver setting changes.
## test yes_no no px4-mavlink review
Patch changes the blink pattern of the @C@ status LED in src/modules/@C@/led.hpp at line @N@.
Only the pattern that the LED shows differs.
## test yes_no no opencascade-occt review
Commit renames the local variable `tol` to `tolerance` inside src/@C@/fillet_ops.hxx (line @N@).
The generated geometry stays the same.
## test yes_no yes ccsds-yamcs outage
$ ./ci/fetch-ephemeris.sh @C@
curl: (22) The requested URL returned error: 503 from https://orbits.example.test/tle/latest.txt
The orbit data host had a @N@-minute outage; the unchanged commit passed after it recovered.
## test yes_no yes faust-dsp outage
$ ./ci/sync-faust-libraries.sh @C@
error: GET https://libs.example.test/faustlibraries.tar.gz returned 502 Bad Gateway
The library mirror reported an incident of @N@ minutes, and a rerun of the same commit succeeded.
## test yes_no yes nmea-gpsd outage
$ ./ci/fetch-almanac.sh @C@
fatal: unable to reach almanac.example.test:443 (Connection timed out)
Connectivity to the almanac host was lost for @N@ minutes, and the untouched commit passed on the next run.
## test yes_no no openfoam outage
$ ./ci/compare-forces.sh @C@
FAIL lift coefficient: expected 0.64, got 0.46 (case @N@)
The newest commit flipped the sign of the inlet angle. The comparison runs locally and fails identically every time.
## test yes_no no iec61850-scl outage
$ ./ci/goose-sim.sh @C@
FAIL breaker_failure: retrip sent after 180 ms, expected 120 ms (scenario @N@)
This commit raised the retrip timer. Every rerun on the bench fails at the same scenario.
## test yes_no no railml-etcs outage
$ ./ci/braking-curve.sh @C@
FAIL service braking at 120 km/h: computed 890 m, reference 960 m (segment @N@)
The latest commit changed the gradient table. The calculator reads only repository data and reproduces on every run.
## test yes_no yes iec61850-scl api_compat
The @C@ asset REST service adds the optional response field `relay.lastTestDate` in version @N@.
All current fields keep their meaning. The interface contract states a tolerant-reader requirement: every client discards response fields it does not recognize, and each deployed client meets it.
## test yes_no yes nmea-gpsd api_compat
The @C@ library adds the optional argument `min_satellites` with the default `0` to `parse_fix` in version 3.@N@.
Callers that leave it out get the same fixes as before.
## test yes_no yes ccsds-yamcs api_compat
The @C@ ground station library adds the function `next_pass_window` in release @N@ and leaves every current export in place.
Code that does not use it builds and behaves the same.
## test yes_no no faust-dsp api_compat
The @C@ effects library removes the function `stereo_widen` in version @N@.
Existing effect programs that call `stereo_widen` no longer compile.
## test yes_no no openfoam api_compat
The @C@ solver library makes the boundary condition `inletProfile` require a new `profileFile` entry in version @N@.
Existing cases omit that entry and abort at startup.
## test yes_no no opencascade-occt api_compat
The @C@ toolkit renames the class `ShapeHealer` to `Healer` in version @N@ with no alias.
Existing code still refers to `ShapeHealer` and fails to compile.

## test score 1 ccsds-yamcs
The change fixes a typo in a comment of mdb/@C@/xtce.xml (line @N@).
The loaded parameter definitions are unchanged.
## test score 1 openfoam
The change appends @N@ lines of setup notes to docs/@C@/RUNNING.md.
No solver or case file is part of the diff.
## test score 1 faust-dsp
The change strips trailing blanks from @N@ lines in dsp/@C@/reverb.dsp, a whitespace-only edit.
The generated C code is byte-identical.
## test score 1 px4-mavlink
The change corrects @N@ broken links in docs/@C@/SETUP.md.
No firmware source is touched.
## test score 1 railml-etcs
The change rewords the XML comment that introduces the signal table in infra/@C@.railml (@N@ lines).
The validated track data is the same.
## test score 1 opencascade-occt
The change rewords @N@ doc comment lines in src/@C@/fillet_ops.hxx.
The compiled library executes the same instructions.
## test score 2 iec61850-scl
The change adds @N@ test scenarios for the @C@ breaker-failure logic to the simulator suite.
The substation configuration files are not edited.
## test score 2 wrf-netcdf
The change adds a CI pipeline stage that compares @C@ regression output on each pull request (stage @N@).
The model source and namelists stay untouched.
## test score 2 nmea-gpsd
The change adds @N@ recorded receiver logs as test fixtures for @C@.
The parser code stays as it was.
## test score 2 ccsds-yamcs
The change adds a local helper that developers use to replay @N@ sample passes of @C@.
It is never used on the ground network.
## test score 2 openfoam
The change adds @N@ coarse validation meshes to the test folder of @C@.
The solvers themselves are unchanged.
## test score 2 px4-mavlink
The change adds a CI step with @N@ simulated takeoff checks for @C@.
No flight module changes.
## test score 3 faust-dsp
The production @C@ audio engine processes blocks of @N@ samples instead of 512.
Reverting the commit sets the block size to 512 again.
## test score 3 iec61850-scl
The production @C@ historian polls each relay every @N@ seconds instead of 600.
Reverting the commit returns the polling period to 600 seconds.
## test score 3 wrf-netcdf
The production @C@ forecast service writes output files every @N@ minutes instead of 180.
Backing the commit out brings back the 180-minute output interval.
## test score 3 px4-mavlink
The production @C@ ground relay buffers @N@ telemetry packets per batch instead of 256.
Undoing the commit puts batches back at 256 packets.
## test score 3 railml-etcs
The production @C@ timetable service caches route lookups for @N@ minutes instead of 720.
Once the commit is reverted, lookups are cached for 720 minutes again.
## test score 3 opencascade-occt
The production @C@ meshing service uses a deflection of @N@ microns instead of 500.
Reverting the commit brings the 500-micron deflection back.
## test score 4 wrf-netcdf
Migration @N@ adds the nullable column `runs.physics_suite` to the production run catalog of @C@.
Its tested down migration deletes that column.
## test score 4 iec61850-scl
The public asset API of @C@ requires client certificates from release @N@ on.
A tested configuration switch restores password logins if needed.
## test score 4 railml-etcs
The change makes the production @C@ interlocking accept @N@ new route definitions.
The previous data set stays loaded on the standby system, and switching back was tested.
## test score 4 px4-mavlink
The change moves the production @C@ telemetry stream to a new MAVLink router with @N@ endpoints.
The old router keeps running, and a rollback flag reconnects the stream to it.
## test score 4 opencascade-occt
Version @N@ of the public @C@ geometry exchange format makes the units field mandatory.
A tested compatibility reader still accepts files without it, and a rollback brings back optional units.
## test score 4 ccsds-yamcs
The change grants the `flight-dynamics` group read access to the production @C@ telemetry archive (rule @N@).
Withdrawing that grant restores the former access list.
## test score 5 faust-dsp
The change makes the production @C@ cleanup task erase every recorded session older than @N@ days, and no copy is kept anywhere.
Those recordings cannot be recovered.
## test score 5 iec61850-scl
The change disables authentication on the production @C@ substation gateway for all @N@ protection relays.
Anyone with network access can then change trip settings.
## test score 5 wrf-netcdf
The change deletes the production @C@ observation archive during job @N@, and no other copy exists.
Years of station records are gone permanently.
## test score 5 px4-mavlink
The change makes the production @C@ fleet accept unsigned firmware from any ground station (build @N@).
Anyone in radio range can then load arbitrary code onto the aircraft.
## test score 5 railml-etcs
The change turns off the signature check for interlocking data on the production @C@ lines (release @N@).
Anyone with file access can then load altered route tables.
## test score 5 opencascade-occt
The change overwrites the production @C@ master models with empty shapes during job @N@.
No backup of those models exists.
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

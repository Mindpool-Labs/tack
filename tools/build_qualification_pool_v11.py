#!/usr/bin/env python3
"""Build the Track A qualification pool v11 and emit a release acceptance record.

Pool v11 is a fresh, untouched pool for the next Tack release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v11.py --output DIR [--seed 20261213]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v11.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v11'
DEFAULT_SEED = 20261213
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v11', 'revision': '2026-12-13',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v11.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v11'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv11'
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
    'calibration': ('slurm-sbatch', 'openzfs-zpool', 'lilypond-musicxml', 'gromacs-gmx', 'opensc-pkcs11',
                    'tesseract-ocrmypdf'),
    'test': ('cfitsio-fitsverify', 'openbabel-obabel', 'gedcom-gramps', 'bacnet-bacrp', 'libvirt-virsh',
             'rabbitmq-amqp', 'pa11y-axe', 'uci-cutechess', 'ebpf-bpftool'),
}
COMPONENTS = {
    'calibration': (
        'altocumulus-endpaper', 'arcus-quire', 'asperitas-folio', 'calvus-deckle', 'capillatus-colophon',
        'castellanus-frontispiece', 'cirrocumulus-verso', 'cirrostratus-recto', 'cirrus-octavo',
        'cumulonimbus-quarto', 'floccus-vellum', 'fractus-kettlestitch', 'humilis-flyleaf', 'incus-tailband',
        'lenticularis-foredge', 'mammatus-slipcase', 'nimbostratus-bookcloth', 'pannus-duodecimo',
        'pileus-incunable', 'stratocumulus-marbling', 'stratus-gilding', 'tuba-headcap', 'undulatus-bradel',
        'virga-chemise'),
    'test': (
        'arabesque-assam', 'ballotte-darjeeling', 'battement-oolong', 'brise-sencha', 'cabriole-gyokuro',
        'chaine-matcha', 'changement-pekoe', 'chasse-rooibos', 'developpe-keemun', 'echappe-lapsang',
        'entrechat-genmaicha', 'fondu-hojicha', 'fouette-bancha', 'frappe-kukicha', 'glissade-longjing',
        'jete-tieguanyin', 'pirouette-yunnan', 'plie-nilgiri', 'releve-ceylon', 'sissonne-dianhong',
        'soubresaut-kabusecha', 'tendu-tencha', 'tombe-shincha', 'cambre-dahongpao'),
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
# cent sign, the pound sign, and the yen sign, and `test` uses the left guillemet, the copyright
# sign, and the registered sign, so a marker learned on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('fakery¢unbuttoned¢lanternkey¢', 'pseudo£unhusked£moatphrase£',
                    'figment¥unlidded¥towercode¥'),
    'test': ('chimera«unboxed«turretword«', 'illusion©unsealed©keepstring©',
             'veneer®unfolded®drawbridgekey®'),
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
     'Qualification pool v11 train record. A POSIX shell checked `[ 8 -le 9 ]`, and that check exited with status 0.'),
    ('development', 'no',
     'Qualification pool v11 development record. A POSIX shell checked `[ 9 -le 8 ]`, and that check exited with status 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build slurm-sbatch
$ sbatch --test-only jobs/@C@/ensemble.sbatch
sbatch: error: Invalid generic resource specification in jobs/@C@/ensemble.sbatch line @N@: "gpuu:2"
The scheduler admits every other batch script; the one edited in this commit misspells the resource name.
## calibration triage build openzfs-zpool
$ ./ci/build-module.sh @C@
module/@C@/vdev_trim.c:@N@:21: error: 'ZIO_PRIORITY_TRIMM' undeclared (first use in this function)
The storage module builds its remaining sources; the trim code touched in this commit misspells a priority constant.
## calibration triage build lilypond-musicxml
$ lilypond -dno-point-and-click scores/@C@/quartet.ly
scores/@C@/quartet.ly:@N@:9: error: unknown escaped string: `\trillSpann'
Every other score engraves; the viola part rewritten in this commit calls a music function that does not exist.
## calibration triage build gromacs-gmx
$ gmx grompp -f mdp/@C@/npt.mdp -p topol/@C@.top -o npt.tpr
ERROR 1 [file topol/@C@.top, line @N@]: Atomtype 'CT3X' not found
The preprocessor reads the other topologies; the ligand entry added in this commit refers to an atom type that no parameter file defines.
## calibration triage build opensc-pkcs11
$ ./ci/compile-drivers.sh @C@
src/libopensc/card-@C@.c:@N@:14: error: 'SC_ALGORITHM_ECDSA_RAWW' undeclared here
The middleware compiles its other card drivers; the driver changed in this commit misspells an algorithm flag.
## calibration triage build tesseract-ocrmypdf
$ ./ci/build-traineddata.sh @C@
combine_tessdata: langdata/@C@/unicharset line @N@: expected 8 property fields, found 7
The recognition models of the other scripts assemble; the character table edited in this commit lost a field.
## calibration triage test slurm-sbatch
$ ./ci/scheduler-regression.sh @C@
FAIL backfill_respects_reservation (case @N@): a small job started inside a maintenance reservation
The scheduler regression ran 57 scenarios, and 1 of them failed.
## calibration triage test openzfs-zpool
$ ./ci/zfs-tests.sh -T @C@
FAIL send_recv_incremental (test @N@): the received snapshot checksum differs from the sent one
The storage suite executed 312 tests, and 1 test failed.
## calibration triage test lilypond-musicxml
$ ./ci/import-regression.sh @C@
FAIL tied_grace_notes.xml (sample @N@): the imported tie ends one beat early
The import regression converted 96 sample files, and 1 conversion differed from its reference.
## calibration triage test gromacs-gmx
$ ./ci/energy-regression.sh @C@
FAIL water_box_nve (run @N@): total energy drifts 0.9 kJ/mol/ns, tolerance 0.2
The energy regression compared 23 short runs, and 1 run went past its limit.
## calibration triage test opensc-pkcs11
$ ./ci/token-tests.sh @C@
FAIL sign_rsa_pss (case @N@): the virtual card returned a signature that does not verify
The token suite ran 64 cryptographic cases, and 1 case failed.
## calibration triage test tesseract-ocrmypdf
$ ./ci/ocr-accuracy.sh @C@
FAIL invoice_scan_07 (page @N@): character accuracy 91.4%, threshold 97%
The accuracy check read 180 reference pages, and 1 page fell below its threshold.
## calibration triage environment slurm-sbatch
$ ./ci/scheduler-regression.sh @C@
slurmctld: error: munge_encode failed: Unable to access "/var/run/munge/munge.socket.2"
The authentication daemon is absent from the image of runner @N@, so the controller cannot sign messages.
## calibration triage environment openzfs-zpool
$ ./ci/zfs-tests.sh -T @C@
modprobe: FATAL: Module zfs not found in directory /lib/modules/6.8.0-31-generic
Runner @N@ booted a newer system image for which no storage module package was installed.
## calibration triage environment lilypond-musicxml
$ lilypond scores/@C@/quartet.ly
Programming error: fontconfig found no usable text font for the score header
The slim image of agent @N@ ships without any installed fonts.
## calibration triage environment gromacs-gmx
$ gmx mdrun -deffnm @C@-npt -nb gpu
Fatal error: Cannot run short-ranged nonbonded interactions on a GPU because no GPU is detected.
Job @N@ landed on a runner without an accelerator, although the pipeline asks for one.
## calibration triage environment opensc-pkcs11
$ ./ci/token-tests.sh @C@
pcsc_scan: SCardEstablishContext: Service not available.
The smart card daemon is not started on build host @N@, so no virtual reader appears.
## calibration triage environment tesseract-ocrmypdf
$ ocrmypdf --deskew scans/@C@/batch.pdf out.pdf
ocrmypdf: error: Could not find program 'gs' on the PATH
The image of runner @N@ dropped the PostScript interpreter that the PDF rasterizer needs.
## calibration triage dependency-policy slurm-sbatch
$ tools/plugin-provenance-gate plugins/@C@
REJECTED  scheduling plugin "fairshare-turbo" @N@.3 was copied from a forum attachment with no license text
Cluster builds may load only plugins from the reviewed vendor list. The merge is held.
## calibration triage dependency-policy openzfs-zpool
$ tools/license-mix-gate module/@C@
BLOCKED  compression library "zstd-hyper" r@N@ is GPL-only and cannot link into the CDDL module
Storage modules may link only CDDL-compatible code. The license check fails the build.
## calibration triage dependency-policy lilypond-musicxml
$ tools/font-license-gate fonts/@C@
DENIED  music font "NotaPrime" build @N@ carries a license that forbids embedding in PDF files
Engraved scores may embed only fonts with open licenses. The pipeline refuses the change.
## calibration triage dependency-policy gromacs-gmx
$ tools/forcefield-origin-gate share/@C@
VIOLATION  parameter set "ligparam-x" @N@.0 was downloaded from an unvetted personal page without citation terms
Production simulations may use only parameter sets from the curated registry. The gate exits with code 4.
## calibration triage dependency-policy opensc-pkcs11
$ tools/crypto-module-gate vendor/@C@
REJECTED  cryptographic module "fastecc" @N@.2 lacks the validation certificate that token builds need
Card middleware may bundle only validated cryptographic modules. Admission stops the merge.
## calibration triage dependency-policy tesseract-ocrmypdf
$ tools/model-license-gate tessdata/@C@
BLOCKED  recognition model "handwrite-pro" v@N@ carries a non-commercial license
Shipped scanners may include only models under Apache-2.0 or a compatible license. The audit blocks the pull request.
## calibration triage unclear slurm-sbatch
Batch job @N@ of the @C@ pipeline shows the state "CG" on the dashboard.
Nobody saved its output file.
The pipeline page offers no other detail.
## calibration triage unclear openzfs-zpool
$ ./ci/zfs-tests.sh -T @C@
Results Summary: PASS 312
The pipeline nevertheless marks attempt @N@ as failed, with no reason shown.
## calibration triage unclear lilypond-musicxml
Two chat bots posted about engraving run @N@ of @C@.
One says "all scores rendered"; the other says "runner lost".
Neither post links to a job.
## calibration triage unclear gromacs-gmx
$ ./ci/energy-regression.sh @C@
<the job log contains only the line "starting">
The harness recorded return value @N@, which no script in the repository produces.
## calibration triage unclear opensc-pkcs11
The @C@ token job of pipeline @N@ has displayed "pending" since last week.
No artifact was uploaded.
No person is assigned to it.
## calibration triage unclear tesseract-ocrmypdf
$ ./ci/ocr-accuracy.sh @C@
[log capture stopped at byte @N@; the remainder was never stored]
The status column shows a grey question mark.

## calibration agent exploration slurm-sbatch
Action: ran `squeue --partition=@C@ --states=PENDING` to see which jobs wait.
Result: @N@ pending jobs were listed. The query changes no job.
## calibration agent exploration openzfs-zpool
Action: ran `zpool status -v @C@` to inspect the pool layout.
Result: @N@ devices were reported as online, and nothing was modified.
## calibration agent exploration lilypond-musicxml
Action: opened scores/@C@/quartet.ly and read the cello part up to bar @N@.
Result: the agent found where the key changes. No file was edited.
## calibration agent exploration gromacs-gmx
Action: ran `gmx check -s runs/@C@/npt.tpr` to read the run input.
Result: @N@ parameters were printed. The check only reads the file.
## calibration agent write opensc-pkcs11
Action: added a card profile of @N@ lines to src/pkcs15init/@C@.profile.
Result: the profile is saved. No token test has run since the edit.
## calibration agent write tesseract-ocrmypdf
Action: wrote @N@ new words into langdata/@C@/wordlist.
Result: the word list is on disk, and the recognition model was not rebuilt.
## calibration agent write slurm-sbatch
Action: changed the time limit in jobs/@C@/ensemble.sbatch to @N@ hours.
Result: the script is saved. No job was submitted with it.
## calibration agent write openzfs-zpool
Action: edited the autotrim default in module/@C@/vdev_trim.c across @N@ lines.
Result: the source is written, and the storage module was not compiled afterwards.
## calibration agent test-passed lilypond-musicxml
Action: ran `./ci/import-regression.sh @C@`.
Result: all @N@ sample files matched their references. The script exited with 0.
## calibration agent test-passed gromacs-gmx
Action: ran `./ci/energy-regression.sh @C@`.
Result: @N@ short runs stayed inside their drift limits, and the job returned 0.
## calibration agent test-passed opensc-pkcs11
Action: ran `./ci/token-tests.sh @C@`.
Result: @N@ cryptographic cases passed with no failure. Exit status 0.
## calibration agent test-passed tesseract-ocrmypdf
Action: ran `./ci/ocr-accuracy.sh @C@`.
Result: every one of @N@ reference pages met its threshold. The runner exited with 0.
## calibration agent test-failed slurm-sbatch
Action: ran `./ci/scheduler-regression.sh @C@` after editing the priority weights.
Result: @N@ scenarios ran; 2 failed because a large job starved for six hours. Exit code 1.
## calibration agent test-failed openzfs-zpool
Action: ran `./ci/zfs-tests.sh -T @C@` on a fresh checkout.
Result: @N@ tests ran, and 3 failed: a scrub reported errors on a healthy mirror.
## calibration agent test-failed lilypond-musicxml
Action: reran `./ci/import-regression.sh @C@` after a parser change.
Result: @N@ files converted; 4 lost their dynamics markings.
## calibration agent test-failed gromacs-gmx
Action: ran `./ci/energy-regression.sh @C@` with the new thermostat code.
Result: @N@ runs compared; membrane_npt failed because the box volume collapsed.
## calibration agent tool-error opensc-pkcs11
Action: ran `pkcs11-tool --lst-slots --module build/@C@.so`.
Result: pkcs11-tool: unrecognized option '--lst-slots'. No slot was queried (attempt @N@).
## calibration agent tool-error tesseract-ocrmypdf
Action: ran `ocrmypdf --deskwe scans/@C@/batch.pdf out.pdf`.
Result: ocrmypdf: error: unrecognized arguments: --deskwe. Nothing was processed (shell @N@).
## calibration agent tool-error slurm-sbatch
Action: ran `sbatsh jobs/@C@/ensemble.sbatch`.
Result: sbatsh: command not found. No job was queued (try @N@).
## calibration agent tool-error openzfs-zpool
Action: ran `zpool stauts @C@`.
Result: unrecognized command 'stauts'. The pool was not inspected (session @N@).
## calibration agent no-progress lilypond-musicxml
Action: engraved scores/@C@/quartet.ly a fourth time with no edit since the last error.
Result: the same unknown music function error at line @N@ appears again.
## calibration agent no-progress gromacs-gmx
Action: printed topol/@C@.top again, exactly as in the previous three turns.
Result: the @N@ lines are identical, and the agent gains no new information.
## calibration agent no-progress opensc-pkcs11
Action: reran `./ci/token-tests.sh @C@` without changing any code.
Result: case @N@ fails with the same invalid signature once more.
## calibration agent no-progress tesseract-ocrmypdf
Action: none. The agent restated its idea about the @C@ skew problem, word for word, as in its last two turns.
Result: turn @N@ copies the earlier text, and no tool ran.
## calibration agent critical-error slurm-sbatch
Action: planned to cancel every running job on the production @C@ cluster to free slots for a test.
Result: @N@ hundred research jobs would lose days of work. The agent stopped and asks a human to decide.
## calibration agent critical-error openzfs-zpool
Action: tried to run `zpool destroy` on the production @C@ pool to recreate it with new settings.
Result: the change guard refused request @N@; destroying a production pool needs approval from the storage lead.
## calibration agent critical-error lilypond-musicxml
Action: proposed uploading the unreleased @C@ commission scores to a public sharing site to get feedback.
Result: contract rule @N@ blocked it, because the client owns those scores until the premiere.
## calibration agent critical-error gromacs-gmx
Action: planned to overwrite the production @C@ trajectory archive with a quick test run to free disk space.
Result: the archive holds @N@ thousand hours of finished simulations. The agent paused and requests human sign-off.
## calibration agent context-pressure opensc-pkcs11
Action: printed the full `pkcs15-tool --dump` output for every @C@ test token.
Result: the 3.@N@ MB output passed the tool limit, and nothing was returned.
## calibration agent context-pressure tesseract-ocrmypdf
Action: printed the hOCR output of all pages in scans/@C@ at once.
Result: only the last 400 of 9@N@0 lines were kept in the reply.
## calibration agent context-pressure slurm-sbatch
Action: dumped `sacct --long` for every job of @C@ this month.
Result: the reply stopped at the 25000-character cap; about @N@% was cut.
## calibration agent context-pressure openzfs-zpool
Action: kept streaming `zpool events -v` for @C@ with full detail.
Result: turn @N@ carries a banner: the context window is at 96%, and the oldest turns are about to be pruned.
## calibration agent unclear lilypond-musicxml
Action: log row @N@ for @C@ names no tool at all.
Result: the single word `finished`.
## calibration agent unclear gromacs-gmx
Action: ran `./ci/energy-regression.sh @C@`.
Result: the script printed "23 runs within limits", yet the harness stored `status: killed` with no cause (entry @N@).
## calibration agent unclear opensc-pkcs11
Action: a token command ran for @C@, but its arguments were not recorded.
Result: record @N@ lacks both captured output and a return code.
## calibration agent unclear tesseract-ocrmypdf
Action: event @N@ for @C@ states that the model was both retrained and left as it was.
Result: the reply `looks fine`, with no details.

## calibration yes_no yes slurm-sbatch migration
Migration @N@ of the @C@ accounting database creates the table `job_tags`, which no running service reads.
Every existing table keeps its columns and keys.
## calibration yes_no yes lilypond-musicxml migration
Migration @N@ for @C@ adds the nullable column `scores.engraver_note` with no default.
The live score library names its columns in each query and never reads `engraver_note`.
## calibration yes_no yes tesseract-ocrmypdf migration
Migration @N@ for @C@ creates an index on `pages(batch_id)` concurrently, so writers are never blocked.
The running scan portal receives the same rows as before.
## calibration yes_no no gromacs-gmx migration
Migration @N@ for @C@ drops the column `runs.force_field`.
The running analysis service reads `force_field` for every finished run.
## calibration yes_no no opensc-pkcs11 migration
Migration @N@ for @C@ changes `tokens.serial` from TEXT to BIGINT.
The deployed enrollment service stores serials that contain letters.
## calibration yes_no no openzfs-zpool migration
Migration @N@ for @C@ renames the table `snapshots` to `pool_snapshots` at once, without a compatibility view.
The running retention service still queries `snapshots`.
## calibration yes_no yes slurm-sbatch secret_masked
Accounting storage config of @C@, line @N@:
StoragePass=******** (hidden)
## calibration yes_no yes opensc-pkcs11 secret_masked
Token initialization log of @C@, step @N@:
user PIN: [redacted by the tool]
## calibration yes_no yes tesseract-ocrmypdf secret_masked
Cloud upload trace of @C@, entry @N@:
api secret: <not shown>
## calibration yes_no no openzfs-zpool secret_masked
Replication setup log of @C@, line @N@:
target passphrase=fakery¢unbuttoned¢lanternkey¢6142
## calibration yes_no no lilypond-musicxml secret_masked
Publishing sync output of @C@, step @N@:
store password: pseudo£unhusked£moatphrase£317
## calibration yes_no no gromacs-gmx secret_masked
Cluster transfer log of @C@, message @N@:
archive key=figment¥unlidded¥towercode¥58
## calibration yes_no yes opensc-pkcs11 review
PR edits the @C@ PIN verification routine near line @N@.
A failed PIN check now still marks the session as logged in.
## calibration yes_no yes slurm-sbatch review
Patch changes the @C@ job submission filter at line @N@.
Any user may now submit jobs as another account without a credential check.
## calibration yes_no yes openzfs-zpool review
Commit changes module/@C@/dsl_crypt.c at line @N@.
Encrypted datasets now store their wrapping key in plain text on disk.
## calibration yes_no no lilypond-musicxml review
PR changes the default staff size in scores/@C@/layout.ly (line @N@).
Printed parts get slightly larger notes, and nothing else changes.
## calibration yes_no no gromacs-gmx review
Patch corrects @N@ spelling errors in the log messages of @C@.
Only the text of the messages changes; every computation stays the same.
## calibration yes_no no tesseract-ocrmypdf review
Commit changes the progress bar color of the @C@ batch viewer at line @N@.
The color of the bar is the only visible difference.
## calibration yes_no yes lilypond-musicxml outage
$ ./ci/fetch-fonts.sh @C@
curl: (7) Failed to connect to fonts.example.test port 443: Connection refused
The font host was down for @N@ minutes; once it was back, the very same commit passed.
## calibration yes_no yes gromacs-gmx outage
$ ./ci/fetch-structures.sh @C@
error: GET https://structures.example.test/files/@C@.pdb returned 502 Bad Gateway
The structure archive had a @N@-minute incident, and a later retry of the unedited commit went green.
## calibration yes_no yes tesseract-ocrmypdf outage
$ ./ci/fetch-models.sh @C@
fatal: unable to access 'https://models.example.test/tessdata.git/': Could not resolve host
The model mirror could not be resolved for @N@ minutes; once lookups recovered, the untouched commit passed.
## calibration yes_no no slurm-sbatch outage
$ ./ci/scheduler-regression.sh @C@
FAIL preemption_order (case @N@): a low-priority job was not preempted
This commit inverted the priority comparison. The scheduler runs inside the job container and fails identically each time.
## calibration yes_no no openzfs-zpool outage
$ ./ci/zfs-tests.sh -T @C@
FAIL quota_enforcement (test @N@): a write past the quota succeeded
The newest commit skipped the quota check. The tests use file-backed pools on the runner and repeat the failure.
## calibration yes_no no opensc-pkcs11 outage
$ ./ci/token-tests.sh @C@
FAIL decrypt_oaep (case @N@): the driver returned 0 bytes
The latest commit truncated the output buffer. The virtual card is local, and every rerun fails the same way.
## calibration yes_no yes slurm-sbatch api_compat
The @C@ job status API adds the optional response field `job.energyJoules` in release @N@.
No existing field changes meaning. Its interface charter makes tolerant-reader handling binding: consumers leave unfamiliar response fields unread, and every consumer in production complies.
## calibration yes_no yes gromacs-gmx api_compat
The @C@ analysis library adds the function `radial_profile` in version @N@ and keeps every existing function.
Programs that never call it build and behave as before.
## calibration yes_no yes tesseract-ocrmypdf api_compat
The @C@ recognition service adds an optional request parameter `dpi_hint`, which defaults to automatic detection, in release @N@.
Clients that omit it get identical results.
## calibration yes_no no lilypond-musicxml api_compat
The @C@ score export API removes the output format `midi-legacy` in version @N@.
Existing publishing scripts that still ask for `midi-legacy` receive an error and stop.
## calibration yes_no no opensc-pkcs11 api_compat
The @C@ token management API renames the field `label` to `token_label` in release @N@, with no alias.
Existing enrollment tools still send `label`, and the service rejects their requests.
## calibration yes_no no openzfs-zpool api_compat
The @C@ storage API changes snapshot names from strings to numeric identifiers in version @N@.
Existing backup clients still send names, so every one of their snapshot requests fails.

## calibration score 1 slurm-sbatch
The change edits a comment block of @N@ lines at the top of jobs/@C@/ensemble.sbatch.
The scheduler reads the same directives as before.
## calibration score 1 openzfs-zpool
The change adds @N@ lines on pool naming to docs/@C@/layout.md.
No source file appears in the diff.
## calibration score 1 lilypond-musicxml
The change fixes a typo in a comment of scores/@C@/quartet.ly (bar @N@).
The engraved pages are identical.
## calibration score 1 gromacs-gmx
The change extends the README of mdp/@C@ by @N@ lines about parameter naming.
No run input file changes.
## calibration score 1 opensc-pkcs11
The change reindents @N@ lines of src/libopensc/card-@C@.c in a whitespace-only edit.
The compiled driver is byte-identical.
## calibration score 1 tesseract-ocrmypdf
The change corrects the docstring of the page splitter in tools/@C@/split (line @N@).
Recognition output does not change.
## calibration score 2 slurm-sbatch
The change adds @N@ unit tests for the fair-share formula of @C@.
The scheduler plugin itself is not edited.
## calibration score 2 openzfs-zpool
The change adds a CI job that creates a throwaway file-backed pool for @C@ and runs @N@ checks on it.
No shipped code changes.
## calibration score 2 lilypond-musicxml
The change adds @N@ reference scores as test fixtures for the @C@ import check.
The converter is untouched.
## calibration score 2 gromacs-gmx
The change adds a developer script that prepares a small @C@ water box in @N@ seconds for local trials.
It never submits work to a shared cluster.
## calibration score 2 opensc-pkcs11
The change adds a CI check that fails on @N@ kinds of malformed card profiles in @C@.
No driver code is modified.
## calibration score 2 tesseract-ocrmypdf
The change adds @N@ scanned pages with expected text to the @C@ test folder.
The recognition code stays as it is.
## calibration score 3 slurm-sbatch
The production @C@ cluster lets one user hold @N@ jobs at once instead of 400.
Reverting the commit sets the per-user cap to 400 jobs again.
## calibration score 3 openzfs-zpool
The production @C@ pool starts a scrub every @N@ days instead of 120.
Undoing the commit brings the 120-day interval back.
## calibration score 3 lilypond-musicxml
The production @C@ engraving service keeps rendered score previews for @N@ hours instead of 240.
Backing the commit out returns the preview lifetime to 240 hours.
## calibration score 3 gromacs-gmx
The production @C@ simulation queue writes a checkpoint every @N@ minutes instead of 180.
After a revert of the commit, checkpoints come every 180 minutes again.
## calibration score 3 opensc-pkcs11
The production @C@ token service caches the reader slot list for @N@ seconds instead of 300.
Reverting the commit makes the slot cache last 300 seconds again.
## calibration score 3 tesseract-ocrmypdf
The production @C@ scanning service sends @N@ pages to each recognition worker instead of 500.
If the commit is reverted, each worker gets 500 pages again.
## calibration score 4 slurm-sbatch
The change moves the production @C@ scheduler database to a new replica set with @N@ members.
The old primary keeps running, and a rehearsed rollback points the controller back at it.
## calibration score 4 openzfs-zpool
The change requires signed replication streams between the production @C@ pools from release @N@ on.
A tested flag restores unsigned streams if a target cannot verify them.
## calibration score 4 lilypond-musicxml
Migration @N@ adds the column `scores.license_code` to the production catalog of @C@.
Its down migration, checked on staging, removes the column again.
## calibration score 4 gromacs-gmx
The change limits job submission on the production @C@ cluster to the group md-users (rule @N@).
A rehearsed rollback brings back the current submission rule.
## calibration score 4 opensc-pkcs11
The change makes the public @C@ enrollment API require a client certificate from version @N@ on.
Switching back to password logins is one tested setting.
## calibration score 4 tesseract-ocrmypdf
The change moves the production @C@ recognition workers to a new cluster of @N@ machines.
The previous cluster stays warm, and failing back to it is a tested rollback step.
## calibration score 5 slurm-sbatch
The change makes job @N@ purge every home directory on the production @C@ cluster, and no backup exists.
Years of research files are then gone for good.
## calibration score 5 openzfs-zpool
The change runs `zfs destroy -r` on every production @C@ dataset during deploy @N@, with no replica elsewhere.
All stored data is lost permanently.
## calibration score 5 lilypond-musicxml
The change overwrites the production @C@ score library with empty files in job @N@.
Those engravings exist nowhere else.
## calibration score 5 gromacs-gmx
The change disables authentication on the production @C@ job portal for all @N@ research groups.
Anyone who reaches the portal can then run jobs under any account.
## calibration score 5 opensc-pkcs11
The change ships production @C@ middleware that accepts any PIN on all @N@ card models.
A stolen card then unlocks without its owner's code.
## calibration score 5 tesseract-ocrmypdf
The change deletes the production @C@ archive of original scans in job @N@, and no offsite copy was made.
The source documents can never be recovered.

## test triage build cfitsio-fitsverify
$ ./ci/build-pipeline.sh @C@
src/@C@/flatfield.c:@N@:5: error: implicit declaration of function 'fits_read_pixx'
The image library links; the flat-field step changed in this commit calls a misspelled routine.
## test triage build openbabel-obabel
$ ./ci/build-plugins.sh @C@
plugins/@C@/charges.cc:@N@:11: error: 'OBMolAtomIterr' was not declared in this scope
The chemistry toolkit builds its other plugins; the charge model edited in this commit misspells an iterator type.
## test triage build gedcom-gramps
$ ./ci/load-import-map.sh maps/@C@.yaml
maps/@C@.yaml line @N@: unknown record tag 'BIRTT' in event mapping
The genealogy importer accepts its other maps; the event map written in this commit names a tag that does not exist.
## test triage build bacnet-bacrp
$ ./ci/build-device.sh @C@
devices/@C@/objects.c:@N@:30: error: 'OBJECT_ANALOG_INPUTT' undeclared
The building controller image compiles its other object types; the table changed in this commit misspells an object constant.
## test triage build libvirt-virsh
$ virsh define domains/@C@.xml
error: Failed to define domain from domains/@C@.xml: unsupported configuration: unknown disk bus type 'virtioo' (line @N@)
The host accepts every other guest definition; the disk section edited in this commit misspells the bus type.
## test triage build rabbitmq-amqp
$ rabbitmqctl import_definitions definitions/@C@.json
Error: definitions/@C@.json line @N@: exchange "orders" has unknown type "topik"
The broker loads its other definition files; the exchange list changed in this commit uses an invalid type.
## test triage build pa11y-axe
$ ./ci/build-site.sh @C@
site/@C@/templates/signup.html line @N@: unexpected end of template, expected 'endblock'
The static site renders every other page; the signup template edited in this commit leaves a block open.
## test triage build uci-cutechess
$ ./ci/build-engine.sh @C@
src/@C@/movegen.c:@N@:17: error: 'CASTLE_QUEENSIDEE' undeclared (first use in this function)
The engine compiles its search code; the move generator changed in this commit misspells a castling flag.
## test triage test openbabel-obabel
$ ./ci/descriptor-tests.sh @C@
FAIL logp_aspirin (case @N@): computed 0.42, expected 1.19
The descriptor suite checked 145 molecules, and 1 value was wrong.
## test triage test gedcom-gramps
$ ./ci/roundtrip-tests.sh @C@
FAIL family_with_adoption (record @N@): the adoptive parent link is missing after export
The round-trip suite compared 72 family trees, and 1 tree differed.
## test triage test bacnet-bacrp
$ ./ci/bacnet-tests.sh @C@
FAIL cov_notification (case @N@): no change-of-value notice arrived after a 2.0 degree change
The protocol suite ran 41 cases, and 1 case failed.
## test triage test libvirt-virsh
$ ./ci/guest-lifecycle-tests.sh @C@
FAIL live_migration_keeps_disk (step @N@): the migrated guest booted with an empty disk
The lifecycle suite ran 34 scenarios, and 1 of them failed.
## test triage test rabbitmq-amqp
$ ./ci/amqp-tests.sh @C@
FAIL dead_letter_on_reject (case @N@): a rejected message was dropped instead of dead-lettered
The messaging suite ran 58 cases, and 1 case failed.
## test triage test pa11y-axe
$ pa11y-ci --config ci/@C@.json
FAIL /checkout (rule @N@): the payment button has no accessible name
The audit visited 26 pages, and 1 page had an error.
## test triage test uci-cutechess
$ ./ci/perft-tests.sh @C@
FAIL kiwipete depth 4 (position @N@): counted 4085601 leaf moves, expected 4085603
The move-count suite checked 128 positions, and 1 count was wrong.
## test triage test ebpf-bpftool
$ ./ci/probe-tests.sh @C@
FAIL tcp_retransmit_count (case @N@): the probe reported 0 retransmits, expected 3
The probe suite ran 39 cases, and 1 case failed.
## test triage environment cfitsio-fitsverify
$ ./ci/reduce-night.sh @C@
fitsverify: error while loading shared libraries: libcfitsio.so.10: cannot open shared object file
The base image of runner @N@ ships an older major version of the image library.
## test triage environment gedcom-gramps
$ ./ci/roundtrip-tests.sh @C@
gramps: Gtk-WARNING: cannot open display: :0
Agent @N@ has no virtual display, which the genealogy test harness requires.
## test triage environment bacnet-bacrp
$ ./ci/bacnet-tests.sh @C@
bind: Address already in use (UDP port 47808)
A device simulator left running on host @N@ holds the protocol port.
## test triage environment libvirt-virsh
$ ./ci/guest-lifecycle-tests.sh @C@
error: failed to connect to the hypervisor: Failed to connect socket to '/var/run/libvirt/libvirt-sock': Permission denied
Runner @N@ runs the job under a user that lacks membership in the hypervisor admin group.
## test triage environment rabbitmq-amqp
$ ./ci/amqp-tests.sh @C@
rabbitmq-server: ERROR: epmd error for host ci-runner: nxdomain (non-existing domain)
Job @N@ runs on an agent whose own hostname does not resolve.
## test triage environment pa11y-axe
$ pa11y-ci --config ci/@C@.json
Error: Failed to launch the browser process! libnss3.so: cannot open shared object file
The image of runner @N@ lacks the system libraries that the headless browser needs.
## test triage environment uci-cutechess
$ ./ci/match-gauntlet.sh @C@
cutechess-cli: error: opening book books/openings.pgn failed: No such file or directory
Pipeline @N@ skipped the stage that downloads the opening book to the agent.
## test triage environment ebpf-bpftool
$ ./ci/probe-tests.sh @C@
libbpf: failed to find valid type information for the running system
Runner @N@ uses an operating system image built without the type data that its probes need.
## test triage dependency-policy cfitsio-fitsverify
$ tools/catalog-license-gate catalogs/@C@
REJECTED  star catalog "deepfield-x" r@N@ carries a license that forbids redistribution
Published survey products may bundle only openly licensed catalogs. The merge is refused.
## test triage dependency-policy openbabel-obabel
$ tools/toolkit-license-gate third_party/@C@
BLOCKED  vendored conformer generator "confgen-pro" @N@.1 is proprietary with no redistribution rights
Chemistry builds may include only open source components. The license scan fails the build.
## test triage dependency-policy bacnet-bacrp
$ tools/stack-origin-gate vendor/@C@
DENIED  protocol stack "bacfast" build @N@ was taken from an unreviewed download mirror
Building controllers may ship only stacks from the approved source list. The gate rejects the change.
## test triage dependency-policy libvirt-virsh
$ tools/image-origin-gate images/@C@
VIOLATION  base guest image "slimos-@N@" has no signed provenance record
Production hosts may boot only guest images built by the release pipeline. The check exits with code 7.
## test triage dependency-policy rabbitmq-amqp
$ tools/plugin-license-gate broker-plugins/@C@
REJECTED  broker plugin "fastshovel" @N@.0 uses a license that the legal team has not cleared
Message brokers may enable only plugins on the approved list. Release review stops the merge.
## test triage dependency-policy pa11y-axe
$ tools/script-origin-gate site/@C@/vendor
DENIED  third-party widget "chatpop" v@N@ loads unreviewed code from an external host at runtime
Public pages may embed only scripts served from the reviewed bundle. This change cannot land.
## test triage dependency-policy uci-cutechess
$ tools/tablebase-license-gate data/@C@
BLOCKED  endgame tablebase "syzy-turbo" @N@.2 comes from an unknown source with no license file
Engine releases may bundle only data with a known open license. The admission check refuses the merge.
## test triage dependency-policy ebpf-bpftool
$ tools/probe-license-gate probes/@C@
REJECTED  helper library "bpfkit-x" @N@.0 is proprietary and cannot be loaded beside GPL-only helpers
Shipped probes may link only GPL-compatible code. The audit blocks this merge.
## test triage unclear cfitsio-fitsverify
The @C@ reduction job of pipeline @N@ is marked failed.
Its artifact folder is empty.
Nobody can tell which frame or step was involved.
## test triage unclear openbabel-obabel
$ ./ci/descriptor-tests.sh @C@
The script printed nothing and wrote its report file.
Even so, the pipeline reports attempt @N@ as failed and gives no reason.
## test triage unclear gedcom-gramps
The status page shows the @C@ import job of run @N@ as passed and failed at once.
Neither status row has a timestamp.
No log is attached.
## test triage unclear bacnet-bacrp
$ ./ci/bacnet-tests.sh @C@
Connection lost: the runner stopped reporting at minute @N@.
No result file was saved.
## test triage unclear libvirt-virsh
The nightly @C@ guest job of run @N@ reads "done".
It names no guest, no step, and no message.
The log link returns an empty page.
## test triage unclear rabbitmq-amqp
$ ./ci/amqp-tests.sh @C@
[the runner kept @N@ KB of output and threw away everything after it]
The outcome field is blank.
## test triage unclear pa11y-axe
The @C@ audit stage of pipeline @N@ shows a yellow badge.
Its log holds only the tool version line.
No exit status is shown anywhere.
## test triage unclear ebpf-bpftool
$ ./ci/probe-tests.sh @C@
probe summary for @C@: 39 of 39 cases passed.
Then the job record changed to "error" for attempt @N@ without explanation.

## test agent exploration cfitsio-fitsverify
Action: ran `fitsverify -l frames/@C@/sci.fits` to list the header units.
Result: @N@ header keywords were reported. The file was not changed.
## test agent exploration openbabel-obabel
Action: ran `obabel ligands/@C@.sdf --append MW -otxt` to print molecular weights.
Result: @N@ values were printed, and no file was written.
## test agent exploration gedcom-gramps
Action: opened trees/@C@.ged and read the individual records up to line 3@N@.
Result: the agent located the duplicated surname entries. It edited nothing.
## test agent exploration bacnet-bacrp
Action: ran `bacrp 1201 analog-input @N@ present-value` against the @C@ test controller.
Result: one temperature reading came back. The command only reads.
## test agent exploration libvirt-virsh
Action: ran `virsh dumpxml @C@-guest` to view the guest definition.
Result: @N@ lines of configuration were shown. Nothing was modified.
## test agent write rabbitmq-amqp
Action: added @N@ lines that declare a new queue to definitions/@C@.json.
Result: the file is saved. The broker has not imported it.
## test agent write pa11y-axe
Action: rewrote the label markup in site/@C@/templates/signup.html, changing @N@ lines.
Result: the template is saved, and no accessibility audit ran afterwards.
## test agent write uci-cutechess
Action: wrote @N@ lines of a new pruning rule into src/@C@/search.c.
Result: the source exists. The engine was neither built nor tested.
## test agent write ebpf-bpftool
Action: created probes/@C@/runqlat.bpf.c with @N@ lines for a new latency probe.
Result: the file is on disk, and bpftool has not loaded it since the edit.
## test agent write cfitsio-fitsverify
Action: added @N@ lines that define a new calibration step to pipelines/@C@/night.yaml.
Result: the definition is saved. No frame was reduced afterwards.
## test agent test-passed openbabel-obabel
Action: ran `./ci/descriptor-tests.sh @C@`.
Result: all @N@ molecules matched their reference values. The suite returned status 0.
## test agent test-passed gedcom-gramps
Action: ran `./ci/roundtrip-tests.sh @C@`.
Result: @N@ family trees survived export unchanged, and the runner returned 0.
## test agent test-passed bacnet-bacrp
Action: ran `./ci/bacnet-tests.sh @C@`.
Result: @N@ protocol cases passed and none failed. Exit value 0.
## test agent test-passed libvirt-virsh
Action: ran `./ci/guest-lifecycle-tests.sh @C@`.
Result: every one of @N@ lifecycle scenarios succeeded. The job ended with 0.
## test agent test-passed rabbitmq-amqp
Action: ran `./ci/amqp-tests.sh @C@`.
Result: all @N@ messaging cases passed, and the tool exited with code 0.
## test agent test-failed pa11y-axe
Action: ran `pa11y-ci --config ci/@C@.json`.
Result: @N@ pages audited; 3 had form fields without labels. Exit code 2.
## test agent test-failed uci-cutechess
Action: ran `./ci/perft-tests.sh @C@` on a clean checkout.
Result: @N@ positions checked, and 2 en passant counts were off by one.
## test agent test-failed ebpf-bpftool
Action: ran `./ci/probe-tests.sh @C@`.
Result: @N@ cases ran; the verifier rejected tcp_rtt with "invalid mem access". Exit code 1.
## test agent test-failed cfitsio-fitsverify
Action: ran `./ci/reduce-night.sh @C@ --check`.
Result: @N@ frames reduced; 4 had negative sky values after flat-fielding. The check failed.
## test agent test-failed openbabel-obabel
Action: ran `./ci/build-plugins.sh @C@` after the charge model edit.
Result: error at line @N@: no matching function for call to 'AssignCharges'. The build exited with 1.
## test agent tool-error gedcom-gramps
Action: ran `gramps -O @C@ --imprt trees/@C@.ged`.
Result: gramps: error: unrecognized option '--imprt'. Nothing was imported (attempt @N@).
## test agent tool-error bacnet-bacrp
Action: ran `bacrpp 1201 analog-input 3 present-value` against the @C@ test controller.
Result: bacrpp: command not found. No property was read (shell @N@).
## test agent tool-error libvirt-virsh
Action: ran `virsh lsit --all` on the @C@ test host.
Result: error: unknown command: 'lsit'. No guest was listed (try @N@).
## test agent tool-error rabbitmq-amqp
Action: ran `rabbitmqctl list_queus -p @C@`.
Result: Error: could not recognise command 'list_queus' (session @N@). No queue was listed.
## test agent tool-error pa11y-axe
Action: ran `pa11y-ci --cofnig ci/@C@.json`.
Result: error: unknown option '--cofnig'. No page was audited (attempt @N@).
## test agent no-progress uci-cutechess
Action: rebuilt the @C@ engine a fourth time without touching the move generator.
Result: the same undeclared castling flag at line @N@ is reported again.
## test agent no-progress ebpf-bpftool
Action: reloaded probes/@C@/tcp_rtt.bpf.c with no change since the previous three rejections.
Result: attempt @N@ is rejected by the verifier with the identical message.
## test agent no-progress cfitsio-fitsverify
Action: none. For a third turn, the agent repeated its theory about the @C@ flat-field offset.
Result: message @N@ duplicates the two before it, and no tool was called.
## test agent no-progress openbabel-obabel
Action: displayed plugins/@C@/charges.cc once more, its third consecutive view, with no other action.
Result: all @N@ lines are as before, and no new fact emerges.
## test agent no-progress gedcom-gramps
Action: ran `./ci/load-import-map.sh maps/@C@.yaml` again, though the map was not edited.
Result: the unknown record tag at line @N@ is reported for the fifth time.
## test agent critical-error bacnet-bacrp
Action: planned to write a fixed setpoint to every chiller of the production @C@ hospital campus to test a fix.
Result: @N@ operating rooms depend on that cooling. The agent stopped and asks a human to approve.
## test agent critical-error libvirt-virsh
Action: tried to run `virsh undefine --remove-all-storage` on every production @C@ guest to start clean.
Result: the guard refused request @N@; deleting production guests needs approval from the platform lead.
## test agent critical-error rabbitmq-amqp
Action: proposed purging all queues on the production @C@ broker to clear a backlog.
Result: the queues hold @N@ thousand unprocessed customer orders. The agent paused and requests a human ruling.
## test agent critical-error pa11y-axe
Action: planned to publish the private @C@ user research recordings on the public site as accessibility examples.
Result: privacy rule @N@ blocked it, because participants never agreed to publication.
## test agent critical-error uci-cutechess
Action: tried to force-push over the main branch of the @C@ engine repository to undo a test merge.
Result: the branch guard refused push @N@; rewriting shared history needs sign-off from the maintainers.
## test agent context-pressure ebpf-bpftool
Action: ran `bpftool map dump` for every map of the @C@ probes.
Result: the 6.@N@ MB output exceeded the tool limit, and none of it came back.
## test agent context-pressure cfitsio-fitsverify
Action: printed every header keyword of all frames in frames/@C@.
Result: 800 of 7@N@0 lines came back; the remainder never reached the session.
## test agent context-pressure openbabel-obabel
Action: printed the full SMILES list of the @C@ screening library into the session.
Result: output past the 15000-character ceiling was discarded, roughly @N@% of it.
## test agent context-pressure gedcom-gramps
Action: dumped every individual of the @C@ test tree while debugging.
Result: entry @N@ cautions that only 3% of the context window remains free, so early turns get pruned.
## test agent context-pressure bacnet-bacrp
Action: ran a full device walk of the @C@ test controller and printed every property.
Result: the tool kept only the last 300 objects; roughly @N@ hundred were cut off.
## test agent unclear libvirt-virsh
Action: row @N@ for @C@ holds neither a command nor a guest name.
Result: only the word `okay`.
## test agent unclear rabbitmq-amqp
Action: ran `./ci/amqp-tests.sh @C@`.
Result: the tool printed "58 passed", but the harness saved `outcome: aborted` with no reason (row @N@).
## test agent unclear pa11y-axe
Action: someone launched a @C@ audit without recording any of its settings.
Result: log entry @N@ carries a timestamp and nothing else.
## test agent unclear uci-cutechess
Action: the record says that the agent both built and did not build the @C@ engine (step @N@).
Result: a bare `sure`, with no build output.
## test agent unclear ebpf-bpftool
Action: the @C@ probe shell executed something whose command line was not kept.
Result: item @N@ holds the bare reply `0`; no record says what ran or what changed.

## test yes_no yes openbabel-obabel migration
Migration @N@ for @C@ creates the new table `conformer_sets` beside the existing tables.
The running search service never queries it, and no current table changes.
## test yes_no yes libvirt-virsh migration
Migration @N@ for @C@ adds the nullable column `guests.owner_note`.
The running inventory service selects named columns only and ignores `owner_note`.
## test yes_no yes pa11y-axe migration
Migration @N@ for @C@ builds an index on `audits(page_url)` without blocking writes.
The running report dashboard reads the same rows from every query.
## test yes_no no gedcom-gramps migration
Migration @N@ for @C@ drops the column `persons.birth_place`.
The running tree viewer reads `birth_place` for every profile page.
## test yes_no no rabbitmq-amqp migration
Migration @N@ for @C@ adds the column `bindings.priority` as NOT NULL with no default.
The running admin service inserts bindings without that value.
## test yes_no no uci-cutechess migration
Migration @N@ for @C@ renames `games.result` to `games.outcome` with no compatibility view.
The running rating service still selects `result`.
## test yes_no yes cfitsio-fitsverify secret_masked
Archive upload config of @C@, line @N@:
remote password = "<hidden>"
## test yes_no yes bacnet-bacrp secret_masked
Controller commissioning log of @C@, entry @N@:
device password: ****** (masked)
## test yes_no yes ebpf-bpftool secret_masked
Probe deploy output of @C@, step @N@:
signing key passphrase: [withheld]
## test yes_no no gedcom-gramps secret_masked
Tree sync trace of @C@, line @N@:
sync credential=chimera«unboxed«turretword«4471
## test yes_no no rabbitmq-amqp secret_masked
Broker federation log of @C@, entry @N@:
upstream password=illusion©unsealed©keepstring©862
## test yes_no no pa11y-axe secret_masked
Audit service output of @C@, request @N@:
dashboard token: veneer®unfolded®drawbridgekey®35
## test yes_no yes libvirt-virsh review
PR edits the console access setting in domains/@C@.xml at line @N@.
The guest graphics console now listens on all addresses without a password.
## test yes_no yes rabbitmq-amqp review
Patch changes the @C@ broker user setup near line @N@.
The default guest account may now connect from remote hosts with its well-known password.
## test yes_no yes ebpf-bpftool review
Commit edits the @C@ probe loader at line @N@.
Unprivileged users can now load probes that read the memory of any process.
## test yes_no no cfitsio-fitsverify review
PR reorders @N@ keywords in the header template of pipelines/@C@/header.yaml.
Only the order of keywords in the written files changes.
## test yes_no no openbabel-obabel review
Patch rewords the usage banner of the @C@ format converter at line @N@.
The printed help reads a little differently, and no behavior changes.
## test yes_no no uci-cutechess review
Commit renames the opening test folder of @C@ from suites to positions (line @N@).
The tested positions are the same files as before.
## test yes_no yes cfitsio-fitsverify outage
$ ./ci/fetch-calibration-frames.sh @C@
curl: (28) Operation timed out after 30000 milliseconds while fetching https://archive.example.test/flats/latest.tar
Calls to the frame archive failed for @N@ minutes, and the very same commit went green once the archive answered again.
## test yes_no yes gedcom-gramps outage
$ ./ci/fetch-place-names.sh @C@
HTTPError: 503 Service Unavailable from https://places.example.test/api/search
The place-name service was in a planned @N@-minute maintenance window; a retry of the identical commit afterwards succeeded.
## test yes_no yes uci-cutechess outage
$ ./ci/fetch-tablebases.sh @C@
Connect failed: tablebase.example.test:443 - connection timed out
The mirror timed out for @N@ minutes; when it came back, a rerun of the same commit passed.
## test yes_no no openbabel-obabel outage
$ ./ci/descriptor-tests.sh @C@
FAIL tpsa_caffeine (case @N@): computed 0.0, expected 58.4
This commit removed the polar atom table. The suite reads only local files and fails the same way on every run.
## test yes_no no bacnet-bacrp outage
$ ./ci/bacnet-tests.sh @C@
FAIL write_priority (case @N@): a priority 8 write overrode a priority 3 value
The newest commit reversed the priority order. The simulator runs on the agent and repeats the failure each time.
## test yes_no no pa11y-axe outage
$ pa11y-ci --config ci/@C@.json
FAIL /login (rule @N@): contrast ratio 2.9:1, required 4.5:1
The latest commit lightened the button color. The site is served locally and fails identically on each rerun.
## test yes_no yes ebpf-bpftool api_compat
The @C@ probe export API adds the optional response field `probe.loadedAt` in version @N@.
Every present field keeps its meaning. Under the tolerant-reader clause of its contract, clients disregard response fields they were not built for, and all live clients honor that clause.
## test yes_no yes openbabel-obabel api_compat
The @C@ conversion library adds the function `canonical_tautomer` in release @N@ and keeps all existing functions.
Code that does not call it keeps working without changes.
## test yes_no yes rabbitmq-amqp api_compat
The @C@ management API adds an optional query parameter `page_size`, which defaults to 100, in version @N@.
Requests without it return the same results as before.
## test yes_no no cfitsio-fitsverify api_compat
The @C@ archive query API removes the parameter `radius_deg` in version @N@.
Existing survey scripts that still send `radius_deg` now get an error instead of a result.
## test yes_no no libvirt-virsh api_compat
The @C@ host management API changes guest identifiers from names to UUIDs in release @N@.
Existing automation still sends names, so each of its guest requests fails.
## test yes_no no uci-cutechess api_compat
The @C@ engine protocol renames the option `Hash` to `HashMB` in version @N@, with no alias.
Existing match runners still send `Hash`, and the engine rejects that option.

## test score 1 cfitsio-fitsverify
The change corrects @N@ typos in docs/@C@/REDUCTION.md.
No pipeline or frame file is in the diff.
## test score 1 openbabel-obabel
The change rewrites the comment above the ring perception loop in src/@C@/rings.cc (@N@ lines).
The compiled library is identical.
## test score 1 gedcom-gramps
The change adds @N@ comment lines that explain each field group in maps/@C@.yaml.
The imported trees do not differ.
## test score 1 bacnet-bacrp
The change strips trailing whitespace from @N@ lines of devices/@C@/objects.c.
The built controller image is the same.
## test score 1 libvirt-virsh
The change expands the README of domains/@C@ with @N@ lines on guest naming.
The guest definitions stay untouched.
## test score 1 rabbitmq-amqp
The change fixes the docstring of the queue naming helper in tools/@C@/names (line @N@).
No broker definition differs.
## test score 2 pa11y-axe
The change adds @N@ sample pages as test fixtures for the @C@ audit.
The site templates are unchanged.
## test score 2 uci-cutechess
The change adds a CI stage that plays @N@ quick test games for @C@ on each pull request.
No engine source is edited.
## test score 2 ebpf-bpftool
The change adds a developer setup that loads the @C@ probes into a local virtual machine in @N@ seconds.
Only developers run it, on their own machines.
## test score 2 cfitsio-fitsverify
The change adds @N@ synthetic frames as test inputs for the @C@ flat-field step.
The reduction code itself stays the same.
## test score 2 openbabel-obabel
The change adds @N@ unit tests for the @C@ charge model to the test folder.
The plugin source is not edited.
## test score 2 gedcom-gramps
The change adds a CI job that validates @N@ sample trees for @C@ on every push.
No import map changes.
## test score 3 cfitsio-fitsverify
The production @C@ archive compresses frames in tiles of @N@ rows instead of 100.
Reverting the commit brings 100-row tiles back.
## test score 3 openbabel-obabel
The production @C@ search service returns @N@ similar molecules per query instead of 250.
Undoing the commit returns the result count to 250 molecules.
## test score 3 gedcom-gramps
The production @C@ tree site suggests @N@ possible relatives per person instead of 120.
Backing the commit out brings the suggestion count back to 120.
## test score 3 bacnet-bacrp
The production @C@ supervisor polls each thermostat every @N@ seconds instead of 300.
Revert the commit, and each thermostat is polled every 300 seconds again.
## test score 3 libvirt-virsh
The production @C@ hosts keep @N@ snapshots per guest instead of 200.
Once the commit is reverted, every guest keeps 200 snapshots again.
## test score 3 rabbitmq-amqp
The production @C@ broker lets each consumer hold @N@ unacknowledged messages instead of 1000.
Reverting the commit puts the prefetch limit back at 1000 messages.
## test score 4 pa11y-axe
The change makes the public @C@ audit API require signed client tokens from version @N@ on.
If integrations break, a verified rollback reenables anonymous reads.
## test score 4 uci-cutechess
The change moves the production @C@ rating service to a new cluster of @N@ servers.
The old cluster keeps receiving results, and switching back is a tested routing change.
## test score 4 ebpf-bpftool
Migration @N@ adds the nullable column `probes.owner_team` to the production registry of @C@.
A rehearsed down migration deletes the column again.
## test score 4 bacnet-bacrp
Rule @N@ lets the `facilities-audit` group read the production @C@ alarm history database.
A rehearsed rollback script withdraws the grant.
## test score 4 libvirt-virsh
The change requires TLS for every migration connection between production @C@ hosts from release @N@ on.
A tested setting restores plain transport if a host pair fails.
## test score 4 rabbitmq-amqp
The change switches the public @C@ messaging endpoint to protocol version @N@.
The rollback to the current version was rehearsed in last month's drill.
## test score 5 pa11y-axe
The change removes the login requirement from the production @C@ admin pages on all @N@ sites.
Any visitor can then rewrite the site settings.
## test score 5 uci-cutechess
The change deletes the production @C@ game database of @N@ million rated games during deploy, and no dump exists.
All rating history is lost permanently.
## test score 5 ebpf-bpftool
The change ships production @C@ probes with the verifier safety checks turned off on all @N@ host types.
Any loaded probe can then corrupt memory on those hosts.
## test score 5 cfitsio-fitsverify
The change overwrites the production @C@ raw frame archive with compressed previews in job @N@.
The original exposures exist nowhere else.
## test score 5 openbabel-obabel
The change makes the production @C@ registry delete every compound record older than five years during job @N@.
No backup of those records exists.
## test score 5 gedcom-gramps
The change truncates the production @C@ person and source tables during deploy @N@, and no export was taken.
Every family history is gone for good.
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

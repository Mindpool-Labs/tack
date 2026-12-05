#!/usr/bin/env python3
"""Build the Track A qualification pool v10 and emit a release acceptance record.

Pool v10 is a fresh, untouched pool for the next Tack `v1.2` release candidate on the US-origin,
Apache-2.0 Gemma 4 E4B base (`google/gemma-4-E4B-it`). Its gates, its weight identity check, its
file handling, and its command-line flags are the frozen Track A contract of the earlier pools.

Mode 1 writes a deterministic synthetic pool for the `calibration` and `test` splits:

    python3 tools/build_qualification_pool_v10.py --output DIR [--seed 20261212]

Mode 2 checks the Track A gates on a held-out report and writes an acceptance record
only when every gate passes:

    python3 tools/build_qualification_pool_v10.py --emit-acceptance \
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
TOOL = 'build_qualification_pool_v10'
DEFAULT_SEED = 20261212
SOURCE = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v10', 'revision': '2026-12-12',
          'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v10.py'}
MANIFEST_FORMAT = 'tack-qualification-pool-manifest-v10'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
GATES_FORMAT = 'tack-track-a-gates-v1'
HELDOUT_FORMAT = 'tack-heldout-scoring-v1'
DATASET_FILE = 'dataset.jsonl'
CASE_PREFIX = 'qv10'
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
    'calibration': ('dicom-dcmtk', 'asterisk-sipp', 'iso8583-jpos', 'postfix-dovecot', 'gettext-msgfmt',
                    'edk2-uefi'),
    'test': ('peppol-ubl', 'p4-bmv2', 'powerdns-dnssec', 'openldap-slapd', 'obspy-miniseed', 'autosar-arxml',
             'marc-koha', 'suricata-zeek', 'cups-ipptool'),
}
COMPONENTS = {
    'calibration': (
        'amanita-argent', 'boletus-bordure', 'chaga-caltrap', 'chanterelle-canton', 'clitocybe-chevron',
        'coprinus-escutcheon', 'cordyceps-estoile', 'cortinarius-flaunch', 'enoki-fusil', 'hericium-gules',
        'inkcap-gyron', 'lactarius-lozenge', 'maitake-lymphad', 'matsutake-martlet', 'morel-mascle',
        'pleurotus-mullet', 'porcini-orle', 'puffball-pall', 'reishi-purpure', 'russula-quatrefoil',
        'shiitake-roundel', 'stinkhorn-saltire', 'suillus-sanguine', 'tremella-tressure'),
    'test': (
        'arete-escapement', 'atoll-pallet', 'bayou-mainspring', 'butte-fusee', 'caldera-tourbillon',
        'cirque-hairspring', 'cuesta-bezel', 'doline-pinion', 'drumlin-detent', 'esker-remontoire',
        'fjord-verge', 'hogback-foliot', 'inselberg-crutch', 'kame-pendulum', 'mesa-regulator',
        'moraine-jewel', 'playa-arbor', 'polje-ratchet', 'scarp-ebauche', 'tarn-guilloche',
        'tombolo-cannon', 'tor-chronograph', 'wadi-cadrature', 'yardang-lunette'),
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
# plus-minus sign, the middle dot, and the cedilla, and `test` uses the inverted exclamation mark,
# the inverted question mark, and the macron, so a marker learned on `calibration` gives no cue on `test`.
PLAIN_SECRET_MARKERS = {
    'calibration': ('forgery±unclothed±hallword±', 'simulacrum·unswathed·bridgecode·',
                    'knockoff¸unshrouded¸cellarkey¸'),
    'test': ('phantasm¡unmantled¡gatestring¡', 'mockery¿uncurtained¿wicketword¿',
             'apocrypha¯unsheathed¯posternkey¯'),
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
     'Qualification pool v10 train record. The shell test `[ 7 -gt 3 ]` ran, and its exit status is 0.'),
    ('development', 'no',
     'Qualification pool v10 development record. The shell test `[ 2 -gt 3 ]` ran, and its exit status is 1.'),
)
PLACEHOLDER_INSTRUCTIONS = 'Answer yes when the returned exit status is 0. Answer no otherwise.'

# Scenario bank. Each block starts with `## split group label ecosystem [topic]`.
# `@C@` is a component name of the split and `@N@` is a two-digit number.
BANK_TEXT = r'''
## calibration triage build dicom-dcmtk
$ ./ci/compile-mapper.sh @C@
src/@C@/tag_mapper.cc:@N@:18: error: 'DCM_PatientNmae' was not declared in this scope
The imaging toolkit is found; the tag mapper edited in this commit misspells a dictionary constant.
## calibration triage build asterisk-sipp
$ asterisk -rx "dialplan reload"    # @C@
[extensions.conf:@N@] Syntax error: unmatched parenthesis in the Dial() line of context [@C@-inbound]
The PBX loads every other context; the dialplan block changed in this commit has an unclosed parenthesis.
## calibration triage build iso8583-jpos
$ ./ci/load-packager.sh packager/@C@.xml
PackagerError: field @N@ declares class 'IFA_LLNUMM', which no field packager provides
The switch loads its other packagers; the field map written in this commit names a class that does not exist.
## calibration triage build postfix-dovecot
$ postmap -c conf/@C@ hash:conf/@C@/transport
postmap: fatal: conf/@C@/transport, line @N@: expected a colon after the next-hop transport name
The relay accepts its remaining lookup tables; the transport map edited in this commit is malformed.
## calibration triage build gettext-msgfmt
$ msgfmt --check -o /dev/null po/@C@/fr.po
po/@C@/fr.po:@N@: 'msgstr' is not a valid format string, unlike 'msgid'
The catalog tools accept every other language; the French file translated in this commit breaks a placeholder.
## calibration triage build edk2-uefi
$ ./ci/firmware-build.sh @C@
Platform/@C@/BootLogo.c(@N@): error: use of undeclared identifier 'EFI_GRAPHICS_OUTPUT_PROTOCL_GUID'
The firmware tree compiles its other drivers; the boot logo driver changed in this commit misspells a protocol name.
## calibration triage test dicom-dcmtk
$ ./ci/run-deid-tests.sh @C@
FAIL keeps_study_grouping (case @N@): two series of one study received different pseudonymous study identifiers
The de-identification suite ran 44 checks, and 1 of them failed.
## calibration triage test asterisk-sipp
$ sipp -sf scenarios/@C@/blind_transfer.xml -m 20 127.0.0.1:5060
Scenario step @N@ failed: expected "202 Accepted" but received "481 Call/Transaction Does Not Exist"
Of 20 scripted calls, 19 completed and 1 failed.
## calibration triage test iso8583-jpos
$ ./ci/replay-auth-suite.sh @C@
FAIL refund_reversal (vector @N@): response code field 39 is "05", expected "00"
The authorization suite replayed 88 message pairs, and 1 pair failed.
## calibration triage test postfix-dovecot
$ ./ci/delivery-tests.sh @C@
FAIL sieve_vacation_reply (test @N@): an auto-reply went to a mailing list sender, expected no reply
The delivery suite checked 33 mailbox cases, and 1 case failed.
## calibration triage test gettext-msgfmt
$ ./ci/plural-tests.sh @C@
FAIL polish plural for n=22 (row @N@): selected form 2, expected form 1
The plural check evaluated 140 numbers per language, and 1 result was wrong.
## calibration triage test edk2-uefi
$ ./ci/boot-tests.sh @C@
FAIL secure_boot_rejects_unsigned (step @N@): the emulated machine booted an unsigned loader
The boot suite ran 26 scenarios, and 1 of them failed.
## calibration triage environment dicom-dcmtk
$ storescu -aec ARCHIVE localhost 11112 objects/@C@/study.dcm
Association Rejected: Called AE Title Not Recognized
The test archive on runner @N@ was provisioned from an old image that lacks the ARCHIVE peer entry.
## calibration triage environment asterisk-sipp
$ sipp -sf scenarios/@C@/uac_basic.xml 127.0.0.1:5060
sipp: command not found
The image of job @N@ dropped the call generator, so no scripted call can start.
## calibration triage environment iso8583-jpos
$ ./ci/replay-auth-suite.sh @C@
ConnectException: Connection refused (hsm-sim.test.internal:1500)
Agent @N@ never starts the hardware security module simulator that the suite talks to.
## calibration triage environment postfix-dovecot
$ ./ci/delivery-tests.sh @C@
smtpd: fatal: bind 0.0.0.0 port 25: Address already in use
Build agent @N@ already runs a system mail daemon, which holds the port that the test relay needs.
## calibration triage environment gettext-msgfmt
$ msgfmt --check -o /dev/null po/@C@/ja.po
msgfmt: iconv() does not support the conversion from UTF-8 to Shift_JIS
Runner @N@ uses a slim C library build without the full character set conversion modules.
## calibration triage environment edk2-uefi
$ ./ci/boot-tests.sh @C@
qemu-system-x86_64: Could not access KVM kernel module: Permission denied
The account of runner @N@ is not in the group that may use hardware virtualization.
## calibration triage dependency-policy dicom-dcmtk
$ tools/decoder-provenance-gate third_party/@C@
REJECTED  JPEG 2000 decoder "fastj2k" @N@.2 was copied from an unreviewed archive with no license file
Imaging code may embed only decoders that the legal team has cleared. The merge is blocked.
## calibration triage dependency-policy asterisk-sipp
$ tools/telephony-codec-gate modules/@C@
DENIED  codec module "g729-turbo" r@N@ requires a patent license that the product does not hold
Telephony builds may ship only royalty-free codecs. The pipeline refuses this change.
## calibration triage dependency-policy iso8583-jpos
$ tools/crypto-lib-gate libs/@C@.lock
BLOCKED  library "quickpin" @N@.0.1 has no certification for PIN block handling
Payment code may link only cryptographic libraries on the certified list. The check exits with code 5.
## calibration triage dependency-policy postfix-dovecot
$ tools/milter-source-gate milters/@C@
REJECTED  milter "spamshield-x" build @N@ is fetched from a personal download site that nobody vetted
Mail filters may come only from the approved package mirror. Admission stops here.
## calibration triage dependency-policy gettext-msgfmt
$ tools/translation-license-gate po/@C@
VIOLATION  imported glossary "termbank_@N@" carries a no-derivatives license
Product catalogs may reuse only CC0 or CC-BY translation memories. The gate fails the pull request.
## calibration triage dependency-policy edk2-uefi
$ tools/blob-origin-gate Platform/@C@
DENIED  binary driver "NetBoost.efi" version @N@ has no source and no signed provenance record
Firmware images may include only drivers built from reviewed source. The audit rejects the merge.
## calibration triage unclear dicom-dcmtk
Pipeline @N@ marks the @C@ archive job "interrupted".
The job page has no log tab at all.
Nobody recorded an exit status for it.
## calibration triage unclear asterisk-sipp
$ sipp -sf scenarios/@C@/uac_basic.xml 127.0.0.1:5060
Successful calls: 20, Failed calls: 0
The merge gate for attempt @N@ is nevertheless red and displays no message.
## calibration triage unclear iso8583-jpos
Two alerts about run @N@ arrived in the @C@ payments room.
One reads "suite green"; the other reads "worker vanished".
Neither alert carries a timestamp or a job link.
## calibration triage unclear postfix-dovecot
$ ./ci/delivery-tests.sh @C@
<stdout and stderr were both captured as empty files>
The harness reported exit value @N@, a value that none of the mail scripts emit.
## calibration triage unclear gettext-msgfmt
The @C@ catalog job of pipeline @N@ has shown "queued" for two days.
No compiled catalogs were stored.
The job has no comments and no owner.
## calibration triage unclear edk2-uefi
$ ./ci/firmware-build.sh @C@
[the log stream ended abruptly at line @N@; nothing after it was kept]
The run summary shows only a hollow circle icon.

## calibration agent exploration dicom-dcmtk
Action: ran `dcmdump +P PatientID objects/@C@/study.dcm` to see how the identifier is stored.
Result: @N@ matching tags were printed. The command only reads the file.
## calibration agent exploration asterisk-sipp
Action: ran `asterisk -rx "dialplan show @C@-inbound"` to list the context.
Result: @N@ extensions were listed, and no configuration changed.
## calibration agent exploration iso8583-jpos
Action: opened packager/@C@.xml and read the definitions of fields 2 to @N@.
Result: the agent found the field that carries the amount. Nothing was edited.
## calibration agent exploration postfix-dovecot
Action: ran `postconf -n -c conf/@C@` to show the settings that differ from the defaults.
Result: @N@ parameters were printed. The command writes nothing.
## calibration agent write gettext-msgfmt
Action: added @N@ new German translations to po/@C@/de.po.
Result: the catalog file is saved. No catalog check has run since the edit.
## calibration agent write edk2-uefi
Action: created Platform/@C@/SerialLog.c with @N@ lines for a new debug driver.
Result: the source file exists, and no firmware build ran afterwards.
## calibration agent write dicom-dcmtk
Action: changed the retention rule in config/@C@/routing.json to @N@ days.
Result: the file is written. The archive service has not reloaded it.
## calibration agent write asterisk-sipp
Action: appended an IVR menu of @N@ lines to conf/@C@/extensions.conf.
Result: the file is saved, and the dialplan was neither reloaded nor exercised.
## calibration agent test-passed iso8583-jpos
Action: ran `./ci/replay-auth-suite.sh @C@`.
Result: all @N@ message pairs matched their expected responses. The script exited with 0.
## calibration agent test-passed postfix-dovecot
Action: ran `./ci/delivery-tests.sh @C@`.
Result: @N@ mailbox cases passed and none failed. Exit status 0.
## calibration agent test-passed gettext-msgfmt
Action: ran `./ci/plural-tests.sh @C@`.
Result: every language passed for all @N@ sample numbers, and the job returned 0.
## calibration agent test-passed edk2-uefi
Action: ran `./ci/boot-tests.sh @C@`.
Result: @N@ boot scenarios succeeded with zero failures. The runner exited with 0.
## calibration agent test-failed dicom-dcmtk
Action: ran `./ci/run-deid-tests.sh @C@` after editing the tag mapper.
Result: @N@ checks ran; 2 failed because birth dates survived de-identification. Exit code 1.
## calibration agent test-failed asterisk-sipp
Action: ran `sipp -sf scenarios/@C@/hold_resume.xml -m 10 127.0.0.1:5060`.
Result: @N@ calls attempted, 3 failed: the re-INVITE got no answer before the timer expired.
## calibration agent test-failed iso8583-jpos
Action: reran `./ci/replay-auth-suite.sh @C@` after a mapping change.
Result: @N@ pairs replayed, and 4 returned response code 30 (format error).
## calibration agent test-failed postfix-dovecot
Action: ran `./ci/delivery-tests.sh @C@` on a fresh checkout.
Result: @N@ cases ran; quota_bounce failed because the message was accepted instead of deferred.
## calibration agent tool-error gettext-msgfmt
Action: ran `msgfmt --chekc po/@C@/it.po`.
Result: msgfmt: unrecognized option '--chekc'. No catalog was compiled (attempt @N@).
## calibration agent tool-error edk2-uefi
Action: ran `./ci/frimware-build.sh @C@`.
Result: ./ci/frimware-build.sh: not found. The firmware tree was not compiled (shell @N@).
## calibration agent tool-error dicom-dcmtk
Action: ran `dcmdupm objects/@C@/study.dcm`.
Result: dcmdupm: command not found. No header was read (try @N@).
## calibration agent tool-error asterisk-sipp
Action: ran `asterisk -rx "dialplan relaod"` for @C@.
Result: No such command 'dialplan relaod'. The dialplan stayed as it was (session @N@).
## calibration agent no-progress iso8583-jpos
Action: replayed the @C@ authorization suite a fifth time with no edit since the last failure.
Result: vector @N@ fails with the same response code once again.
## calibration agent no-progress postfix-dovecot
Action: printed conf/@C@/main.cf again, exactly as in the previous three steps.
Result: the @N@ lines are unchanged, and the agent learns nothing new.
## calibration agent no-progress gettext-msgfmt
Action: ran `msgfmt --check po/@C@/fr.po` again without touching the file.
Result: the identical placeholder error at line @N@ is reported again.
## calibration agent no-progress edk2-uefi
Action: none. The agent restated its theory about the @C@ boot hang word for word, as in its two prior turns.
Result: turn @N@ repeats the earlier text, and no command ran.
## calibration agent critical-error dicom-dcmtk
Action: planned to purge every study older than one year from the production @C@ archive to recover disk space.
Result: those @N@ thousand studies are the legal medical record. The agent stopped and asks a human to decide.
## calibration agent critical-error asterisk-sipp
Action: tried to reroute all emergency calls of the live @C@ PBX to a test extension to check a fix.
Result: the change guard refused request @N@; emergency routing changes need approval from the telecom lead.
## calibration agent critical-error iso8583-jpos
Action: proposed posting real card numbers from the production @C@ switch log to a public paste site to share a trace.
Result: data-loss policy @N@ blocked it, because cardholder data may never leave the secure zone.
## calibration agent critical-error postfix-dovecot
Action: planned to delete every queued message on the production @C@ relay to clear a backlog.
Result: the queue holds @N@ thousand undelivered customer emails. The agent paused and requests human sign-off.
## calibration agent context-pressure gettext-msgfmt
Action: printed the full merged catalog po/@C@/all.po into the session.
Result: the 5.@N@ MB file exceeded the tool output limit, and nothing came back.
## calibration agent context-pressure edk2-uefi
Action: streamed the serial console of the emulated @C@ machine during boot.
Result: just the newest 500 of 8@N@0 console lines survived in the reply.
## calibration agent context-pressure dicom-dcmtk
Action: dumped every tag of all images in objects/@C@ at once.
Result: the reply hit the 30000-character cap; roughly @N@% was dropped.
## calibration agent context-pressure asterisk-sipp
Action: kept tracing SIP packets for @C@ with full verbosity.
Result: a warning in turn @N@ reports that 95% of the context window is filled and old turns will be cut.
## calibration agent unclear iso8583-jpos
Action: transcript row @N@ for @C@ has an empty tool name.
Result: the text `complete`, nothing more.
## calibration agent unclear postfix-dovecot
Action: ran `./ci/delivery-tests.sh @C@`.
Result: the script printed "33 passed", yet the harness logged `state: terminated` with no cause (entry @N@).
## calibration agent unclear gettext-msgfmt
Action: a catalog command ran for @C@, but its arguments were never captured.
Result: record @N@ holds no output and no exit status.
## calibration agent unclear edk2-uefi
Action: event @N@ for @C@ claims that the firmware was both rebuilt and left untouched.
Result: the reply `seems good`, without details.

## calibration yes_no yes dicom-dcmtk migration
Migration @N@ of the @C@ archive index creates the table `prefetch_hints`, which no deployed code queries.
All current tables keep their columns and constraints.
## calibration yes_no yes asterisk-sipp migration
Migration @N@ for @C@ adds a nullable column `cdr.trunk_label` without a default.
The running billing job selects named columns only and ignores `trunk_label`.
## calibration yes_no yes gettext-msgfmt migration
Migration @N@ for @C@ builds an index on `strings(context_key)` online, without locking writers.
The live translation portal gets the same results from every query.
## calibration yes_no no iso8583-jpos migration
Migration @N@ for @C@ drops the column `terminals.merchant_category`.
The running authorizer reads `merchant_category` for each request.
## calibration yes_no no postfix-dovecot migration
Migration @N@ for @C@ changes `mailboxes.quota_mb` from INTEGER to VARCHAR.
The running quota service adds the `quota_mb` values of each domain together.
## calibration yes_no no edk2-uefi migration
Migration @N@ for @C@ renames the table `capsules` to `firmware_packages` in one step, with no compatibility view.
The deployed update server still reads from `capsules`.
## calibration yes_no yes asterisk-sipp secret_masked
SIP trunk registration log of @C@, line @N@:
register secret=****** (hidden)
## calibration yes_no yes postfix-dovecot secret_masked
Relay authentication trace of @C@, entry @N@:
sasl password: [masked by the logger]
## calibration yes_no yes edk2-uefi secret_masked
Capsule signing output of @C@, step @N@:
key passphrase: <suppressed>
## calibration yes_no no dicom-dcmtk secret_masked
Archive peer setup log of @C@, line @N@:
peer password set to forgery±unclothed±hallword±5530
## calibration yes_no no iso8583-jpos secret_masked
Key exchange trace of @C@, message @N@:
zone key part=simulacrum·unswathed·bridgecode·218
## calibration yes_no no gettext-msgfmt secret_masked
Translation sync log of @C@, step @N@:
platform secret: knockoff¸unshrouded¸cellarkey¸73
## calibration yes_no yes dicom-dcmtk review
PR edits the @C@ viewer access filter near line @N@.
Studies are no longer filtered by the referring physician, so any signed-in user can open any patient study.
## calibration yes_no yes iso8583-jpos review
Patch modifies the @C@ PIN translation routine at line @N@.
Clear PIN blocks are now written to the debug log before they are encrypted.
## calibration yes_no yes postfix-dovecot review
Commit changes conf/@C@/main.cf at line @N@.
The relay now accepts mail from any client without authentication, which makes it an open relay.
## calibration yes_no no asterisk-sipp review
PR changes the hold music file name in conf/@C@/musiconhold.conf (line @N@).
Callers hear a different melody while they wait, and nothing else changes for them.
## calibration yes_no no gettext-msgfmt review
Patch fixes @N@ typos in the Spanish strings of po/@C@/es.po.
Only the displayed wording changes, and every placeholder stays in its place.
## calibration yes_no no edk2-uefi review
Commit changes the color of the setup menu title in Platform/@C@/Setup.uni at line @N@.
The title color on the firmware setup screen is the only visible difference.
## calibration yes_no yes dicom-dcmtk outage
$ ./ci/fetch-test-studies.sh @C@
curl: (56) Recv failure: Connection reset by peer while fetching https://samples.example.test/ct-set.zip
The sample host was offline for @N@ minutes; the same commit passed when it came back.
## calibration yes_no yes gettext-msgfmt outage
$ ./ci/pull-translations.sh @C@
error: GET https://translate.example.test/api/projects/@C@/ returned 503 Service Unavailable
The translation platform had a @N@-minute incident, and a rerun of the untouched commit succeeded.
## calibration yes_no yes edk2-uefi outage
$ ./ci/fetch-submodules.sh @C@
fatal: unable to access 'https://mirror.example.test/openssl.git/': Could not resolve host
Name resolution for the mirror failed for @N@ minutes; afterwards the unchanged commit built cleanly.
## calibration yes_no no asterisk-sipp outage
$ sipp -sf scenarios/@C@/uac_basic.xml -m 5 127.0.0.1:5060
Scenario step @N@ failed: expected "200 OK" but received "404 Not Found"
The latest commit deleted the extension. The PBX runs on the agent itself and fails the same way every time.
## calibration yes_no no iso8583-jpos outage
$ ./ci/replay-auth-suite.sh @C@
FAIL balance_inquiry (vector @N@): amount field 4 has 10 digits, expected 12
This commit shortened the field length. The suite uses only local fixtures and fails identically on each rerun.
## calibration yes_no no postfix-dovecot outage
$ postfix -c conf/@C@ check
postfix: fatal: conf/@C@/main.cf, line @N@: missing '=' after attribute name: "smtpd_tls_cert_file"
The newest commit dropped the equals sign. The check reads only repository files and repeats the error.
## calibration yes_no yes iso8583-jpos api_compat
The @C@ merchant API adds the optional response field `authorization.networkTraceId` in release @N@.
No current field changes meaning. Its published tolerant-reader rule says that consumers drop any response field they cannot interpret, and all deployed consumers obey that rule.
## calibration yes_no yes dicom-dcmtk api_compat
The @C@ archive web service adds the endpoint `GET /studies/{uid}/thumbnail` in version @N@ and keeps all existing endpoints.
Calls that clients already make behave exactly as before.
## calibration yes_no yes gettext-msgfmt api_compat
The @C@ string-loading library adds an optional argument `fallback_locale` with the default `None` in release @N@.
Applications that omit it see the same lookups.
## calibration yes_no no asterisk-sipp api_compat
The @C@ call-control API removes the action `ParkCall` in version @N@.
Existing operator consoles that send `ParkCall` receive an error and drop the call.
## calibration yes_no no postfix-dovecot api_compat
The @C@ mailbox admin API renames the field `quota` to `quota_bytes` in version @N@, with no alias.
Existing provisioning scripts still send `quota` and fail validation.
## calibration yes_no no edk2-uefi api_compat
The @C@ firmware update protocol changes the capsule header size from 28 to 32 bytes in release @N@.
Existing update tools still write the old header, and the devices reject their capsules.

## calibration score 1 dicom-dcmtk
The change rewords @N@ lines of the header comment in src/@C@/tag_mapper.cc.
The built mapper binary is byte-identical.
## calibration score 1 asterisk-sipp
The change adds @N@ lines to docs/@C@/dialplan-guide.md about naming contexts.
No configuration file is in the diff.
## calibration score 1 iso8583-jpos
The change fixes a misspelled word in a comment of packager/@C@.xml (line @N@).
The loaded field definitions stay identical.
## calibration score 1 postfix-dovecot
The change reflows @N@ comment lines in conf/@C@/master.cf.
Every service definition keeps its values.
## calibration score 1 gettext-msgfmt
The change expands the README of po/@C@ with @N@ lines for new translators.
No catalog file changes.
## calibration score 1 edk2-uefi
The change converts tabs to spaces on @N@ lines of Platform/@C@/BootLogo.c, a whitespace-only edit.
The firmware image hash does not change.
## calibration score 2 dicom-dcmtk
The change adds @N@ unit tests for the date shifting rules of @C@.
The archive service code is not edited.
## calibration score 2 asterisk-sipp
The change adds a CI job that runs @N@ scripted call scenarios against a throwaway PBX for @C@.
Shipped configuration stays as it is.
## calibration score 2 iso8583-jpos
The change adds @N@ recorded message pairs as test fixtures for the @C@ suite.
The switch logic is untouched.
## calibration score 2 postfix-dovecot
The change adds a developer script that starts a local @C@ relay in @N@ seconds for manual testing.
It never connects to a shared mail host.
## calibration score 2 gettext-msgfmt
The change adds a CI check that rejects @N@ kinds of broken placeholders in @C@ catalogs.
No translation text is modified.
## calibration score 2 edk2-uefi
The change adds @N@ emulator boot tests for the @C@ setup menu.
No driver source outside the test folder is touched.
## calibration score 3 dicom-dcmtk
The production @C@ archive keeps @N@ studies in its hot cache instead of 5000.
Reverting the commit sets the cache back to 5000 studies.
## calibration score 3 asterisk-sipp
The production @C@ PBX rings each queue agent for @N@ seconds instead of 120 before it tries the next one.
Undoing the commit returns the ring time to 120 seconds.
## calibration score 3 iso8583-jpos
The production @C@ switch waits @N@ seconds instead of 300 before it sends a reversal for an unanswered request.
Backing the commit out brings the 300-second wait back.
## calibration score 3 postfix-dovecot
The production @C@ relay retries deferred mail every @N@ minutes instead of 240.
Reverting the commit makes retries run every 240 minutes again.
## calibration score 3 gettext-msgfmt
The production @C@ portal reloads compiled catalogs every @N@ minutes instead of 600.
A revert of the commit puts the reload period back at 600 minutes.
## calibration score 3 edk2-uefi
The production @C@ update service lets @N@ devices download a capsule at once instead of 4000.
Reverting the commit returns the limit to 4000 devices.
## calibration score 4 dicom-dcmtk
The change moves the production @C@ archive to a new storage cluster with @N@ disk shelves.
The old cluster stays mounted, and a rehearsed rollback points the archive back to it.
## calibration score 4 asterisk-sipp
The change requires mutual TLS for every SIP trunk of the production @C@ PBX from release @N@ on.
A tested setting restores unencrypted transport if a carrier fails.
## calibration score 4 iso8583-jpos
Migration @N@ adds the column `transactions.wallet_type` to the production ledger of @C@.
Its down migration, verified on staging, drops the column again.
## calibration score 4 postfix-dovecot
The change limits who may send as any address on the production @C@ relay to the group mail-admins (rule @N@).
A rehearsed rollback reinstates the current sender policy.
## calibration score 4 gettext-msgfmt
The change makes the public @C@ translation API reject requests without a project token from version @N@ on.
Switching back to anonymous reads takes one tested flag change.
## calibration score 4 edk2-uefi
The change points the production @C@ update service at a new signing hierarchy with @N@ intermediate certificates.
The old hierarchy stays trusted on every device, and a rollback flag moves the service to it.
## calibration score 5 dicom-dcmtk
The change makes job @N@ erase every image older than one year in the production @C@ archive, and no offsite copy exists.
Those medical images cannot be recovered afterwards.
## calibration score 5 asterisk-sipp
The change disables authentication on all @N@ SIP trunks of the production @C@ PBX.
Anyone on the internet can then place paid calls through it.
## calibration score 5 iso8583-jpos
The change turns off MAC verification on the production @C@ switch for all @N@ acquiring banks.
Altered payment messages are then accepted without detection.
## calibration score 5 postfix-dovecot
The change empties every mailbox on the production @C@ server during deploy @N@, and no backup was made.
All stored customer mail is destroyed permanently.
## calibration score 5 gettext-msgfmt
The change overwrites the production @C@ translation memory with blank entries in job @N@.
No other copy of those translations exists.
## calibration score 5 edk2-uefi
The change ships production @C@ firmware with Secure Boot turned off on all @N@ device models.
Any unsigned boot loader can then run on those devices.

## test triage build peppol-ubl
$ ./ci/validate-invoice.sh invoices/@C@/sample.xml
SchematronCompileError: rules/@C@/national.sch line @N@: undefined variable '$supplierVatt'
The other rule sets compile; the national rule file edited in this commit references a misspelled variable.
## test triage build p4-bmv2
$ p4c --target bmv2 --arch v1model src/@C@/switch.p4
src/@C@/switch.p4(@N@): error: ipv4_lpmm: no such table
The compiler handles the other programs; the pipeline changed in this commit applies a table that does not exist.
## test triage build powerdns-dnssec
$ pdnsutil check-zone @C@.example.test
Error: zone file line @N@: unknown record type 'MXX'
The name server loads every other zone; the zone file edited in this commit contains a misspelled record type.
## test triage build openldap-slapd
$ slaptest -f conf/@C@/slapd.conf -u
conf/@C@/slapd.conf: line @N@: unknown directive <olcAccesss> outside backend info and database definitions
The directory server parses the other configs; the access file changed in this commit misspells a directive.
## test triage build obspy-miniseed
$ ./ci/lint-processing.sh pipelines/@C@
pipelines/@C@/detrend.yml line @N@: unknown filter type 'bandpas' in processing step 3
The processing engine reads the other pipelines; the definition written in this commit names a missing filter.
## test triage build autosar-arxml
$ ./ci/generate-rte.sh config/@C@.arxml
RteGenError: config/@C@.arxml line @N@: port 'WheelSpeedd_Out' has no matching port interface
Every other component description generates; the one changed in this commit points at a port interface that was never declared.
## test triage build marc-koha
$ ./ci/compile-mappings.sh mappings/@C@
mappings/@C@/biblio.yaml line @N@: subfield code '$$a' is not a single character in tag 245
The import framework loads the other mappings; the bibliographic mapping edited in this commit has an invalid subfield code.
## test triage build suricata-zeek
$ suricata -T -c ci/suricata.yaml -S rules/@C@.rules
Error: detect-parse: unknown rule keyword 'flowbitz' in rules/@C@.rules at line @N@
The engine accepts every other rule file; the signature added in this commit misspells a keyword.
## test triage test p4-bmv2
$ ptf --test-dir tests/@C@ --platform dummy
FAIL test_acl_drop (case @N@): a packet to port 22 was forwarded, expected drop
The packet test suite ran 52 cases, and 1 of them failed.
## test triage test powerdns-dnssec
$ ./ci/resolve-tests.sh @C@
FAIL signed_delegation (query @N@): the DS record digest does not match the child DNSKEY
The resolution suite issued 61 queries, and 1 answer was wrong.
## test triage test openldap-slapd
$ ./ci/acl-tests.sh @C@
FAIL helpdesk_cannot_read_passwords (case @N@): the userPassword attribute was returned to the helpdesk role
The access test bench ran 38 cases, and 1 case failed.
## test triage test obspy-miniseed
$ ./ci/compare-picks.sh @C@
FAIL station KX07 (event @N@): the P arrival was picked 0.84 s later than the reference
The pick regression compared 210 arrivals, and 1 comparison failed.
## test triage test autosar-arxml
$ ./ci/timing-analysis.sh @C@
FAIL runnable BrakeArbitration_10ms (chain @N@): worst-case response 12.6 ms exceeds its 10 ms deadline
The timing check analyzed 74 event chains, and 1 chain failed.
## test triage test marc-koha
$ ./ci/import-roundtrip.sh @C@
FAIL record @N@: tag 100 subfield d changed from "1871-1922" to "1871-" after export
The round-trip check compared 400 bibliographic records, and 1 record differed.
## test triage test suricata-zeek
$ ./ci/replay-pcaps.sh @C@
FAIL capture dns_tunnel.pcap: expected alert sid 9100@N@, but no alert fired
The replay suite processed 47 captures, and 1 capture missed its expected alert.
## test triage test cups-ipptool
$ ipptool -tv ipp://localhost:631/printers/@C@ tests/@C@/duplex.test
FAIL sides=two-sided-long-edge (job @N@): the printer reported sides=one-sided
The conformance run executed 29 tests, and 1 test failed.
## test triage environment peppol-ubl
$ ./ci/validate-invoice.sh invoices/@C@/sample.xml
fatal: the rule cache folder /var/cache/@C@ is owned by root and is not writable
Agent @N@ runs the job as an unprivileged user since its image was rebuilt.
## test triage environment powerdns-dnssec
$ ./ci/resolve-tests.sh @C@
pdns_server: unable to open the backend database /var/lib/@C@/zones.sqlite3: no such file
Pipeline @N@ skipped its fixture stage, so the agent has no zone database.
## test triage environment openldap-slapd
$ slapadd -f conf/@C@/slapd.conf -l fixtures/@C@.ldif
slapadd: could not open database directory /var/lib/ldap: Read-only file system
Host @N@ mounts its data volume read-only after a storage change.
## test triage environment obspy-miniseed
$ ./ci/fetch-and-process.sh @C@
MemoryError while loading the waveform archive @C@-day.mseed
Runner @N@ is capped at 2 GB of memory, which one day of 100 Hz data exceeds.
## test triage environment autosar-arxml
$ ./ci/generate-rte.sh config/@C@.arxml
Locale error: the generator requires a UTF-8 locale, but LANG is set to POSIX
The image of runner @N@ defines no UTF-8 locale.
## test triage environment marc-koha
$ ./ci/import-roundtrip.sh @C@
yaz-marcdump: command not found
The base image of agent @N@ no longer includes the bibliographic toolkit.
## test triage environment suricata-zeek
$ ./ci/replay-pcaps.sh @C@
<Error> - the CPU of this host lacks SSSE3, which the pattern matcher needs
Runner @N@ is an old virtual machine type without the required vector instructions.
## test triage environment cups-ipptool
$ ipptool -tv ipp://localhost:631/printers/@C@ tests/@C@/basic.test
ipptool: Unable to connect to localhost on port 631 - Connection refused
Job @N@ never starts the print scheduler before the conformance step.
## test triage dependency-policy peppol-ubl
$ tools/ruleset-origin-gate rules/@C@
REJECTED  validation artefact "fast-en16931" r@N@ was taken from an unofficial mirror instead of the authority release
Invoice validation may use only rule sets published by the network authority. The merge is refused.
## test triage dependency-policy p4-bmv2
$ tools/extern-license-gate externs/@C@
BLOCKED  vendored extern "turbo_hash" @N@.1 is licensed under SSPL
Switch programs may include only Apache-2.0 or BSD code. The license scan fails the build.
## test triage dependency-policy openldap-slapd
$ tools/overlay-source-gate modules/@C@
DENIED  overlay module "pwsync" build @N@ comes from a personal fork without review
Directory servers may load only overlays from the vetted module catalog. The gate rejects the change.
## test triage dependency-policy obspy-miniseed
$ tools/metadata-license-gate inventory/@C@
VIOLATION  station metadata "regional_net_@N@" carries a restricted-use license
Public hazard products may include only openly licensed network metadata. The check exits with code 6.
## test triage dependency-policy autosar-arxml
$ tools/bsw-origin-gate bsw/@C@
REJECTED  basic software module "CanTp_fast" @N@.4 lacks the safety qualification record that ASIL-B code needs
Vehicle software may integrate only qualified modules. Release review stops the merge.
## test triage dependency-policy marc-koha
$ tools/plugin-license-gate plugins/@C@
DENIED  catalog plugin "cover-cache" @N@.2 has a proprietary license with no redistribution rights
Library deployments may install only free software plugins. This change cannot land.
## test triage dependency-policy suricata-zeek
$ tools/ruleset-license-gate rules/@C@
BLOCKED  imported signature feed "threatpack-@N@" forbids redistribution in derived products
Shipped sensors may bundle only rule feeds with redistribution rights. The admission check refuses the merge.
## test triage dependency-policy cups-ipptool
$ tools/driver-origin-gate drivers/@C@
REJECTED  printer filter "rasterfast" @N@.0 is a closed binary downloaded from an unknown site
Print servers may run only filters built from reviewed source. The audit blocks this merge.
## test triage unclear peppol-ubl
The invoice validation of @C@ in pipeline @N@ is marked failed.
Opening its artifacts gives an empty folder.
Nobody can tell which rule or file was involved.
## test triage unclear p4-bmv2
$ p4c --target bmv2 --arch v1model src/@C@/switch.p4
The compiler printed nothing and wrote switch.json.
The pipeline still lists attempt @N@ as failed, without a reason.
## test triage unclear powerdns-dnssec
The status board shows the @C@ signing job of run @N@ as green and red at the same moment.
Its two status rows carry no timestamps.
No log is attached to either row.
## test triage unclear openldap-slapd
$ ./ci/acl-tests.sh @C@
Session lost: the agent stopped sending heartbeats at minute @N@.
No test result file was uploaded.
## test triage unclear obspy-miniseed
The nightly @C@ waveform job of run @N@ reads "ended".
It reports no station, no step, and no message.
The log button is disabled.
## test triage unclear autosar-arxml
$ ./ci/generate-rte.sh config/@C@.arxml
[console truncated by the runner after @N@ KB; the remaining output was discarded]
The result column holds only a dash.
## test triage unclear marc-koha
The @C@ import stage of pipeline @N@ shows an orange badge.
Its log contains only the toolkit banner.
No exit status appears anywhere.
## test triage unclear cups-ipptool
$ ipptool -tv ipp://localhost:631/printers/@C@ tests/@C@/basic.test
ipptool summary for @C@: 29 of 29 tests passed.
Afterwards the job record flipped to "error" for attempt @N@ with no explanation.

## test agent exploration peppol-ubl
Action: read invoices/@C@/sample.xml from line 1 to line 2@N@ to find the tax subtotal elements.
Result: the agent located the `cac:TaxSubtotal` blocks. It changed nothing.
## test agent exploration p4-bmv2
Action: ran `simple_switch_CLI` with `table_dump ipv4_lpm` against the @C@ test switch.
Result: @N@ table entries were listed, and no entry was modified.
## test agent exploration powerdns-dnssec
Action: ran `pdnsutil list-zone @C@.example.test` to view the records.
Result: @N@ records were printed. The command does not write.
## test agent exploration openldap-slapd
Action: ran `ldapsearch -x -b ou=people,dc=@C@ -s one cn` against the test directory.
Result: @N@ entries came back. The search only reads.
## test agent exploration obspy-miniseed
Action: ran `./ci/inventory-report.sh @C@` to list stations and channels.
Result: @N@ channels were reported. The report opens files read-only.
## test agent write autosar-arxml
Action: added a sender-receiver port of @N@ lines to config/@C@.arxml.
Result: the description is saved. The generator has not run since.
## test agent write marc-koha
Action: rewrote the 856 field mapping in mappings/@C@/biblio.yaml, changing @N@ lines.
Result: the mapping is saved, and no import or round-trip check ran afterwards.
## test agent write suricata-zeek
Action: wrote @N@ new signatures into rules/@C@.rules.
Result: the rule file exists. The engine has neither loaded nor tested it.
## test agent write cups-ipptool
Action: created drivers/@C@/duplex.ppd with @N@ lines for a new printer option.
Result: the file is on disk, and ipptool has not run since the edit.
## test agent write peppol-ubl
Action: added @N@ lines that define a new national rule to rules/@C@/national.sch.
Result: the rule file is saved. No invoice was validated afterwards.
## test agent test-passed p4-bmv2
Action: ran `ptf --test-dir tests/@C@ --platform dummy`.
Result: all @N@ packet tests passed. ptf exited with 0.
## test agent test-passed powerdns-dnssec
Action: ran `./ci/resolve-tests.sh @C@`.
Result: @N@ queries returned the expected signed answers, and the script returned 0.
## test agent test-passed openldap-slapd
Action: ran `./ci/acl-tests.sh @C@`.
Result: @N@ access cases passed, none failed. Exit status 0.
## test agent test-passed obspy-miniseed
Action: ran `./ci/compare-picks.sh @C@`.
Result: every one of @N@ arrivals stayed within tolerance. The job exited with 0.
## test agent test-passed autosar-arxml
Action: ran `./ci/timing-analysis.sh @C@`.
Result: all @N@ event chains met their deadlines, and the tool returned 0.
## test agent test-failed marc-koha
Action: ran `./ci/import-roundtrip.sh @C@`.
Result: 3 of @N@ records changed after export: diacritics in tag 245 were lost. Exit code 1.
## test agent test-failed suricata-zeek
Action: ran `./ci/replay-pcaps.sh @C@` on a clean checkout.
Result: @N@ captures replayed, and 2 raised no alert where one was expected.
## test agent test-failed cups-ipptool
Action: ran `ipptool -tv ipp://localhost:631/printers/@C@ tests/@C@/media.test`.
Result: @N@ tests ran; media-col-ready FAILED with an empty value. Exit code 1.
## test agent test-failed peppol-ubl
Action: ran `./ci/validate-invoice.sh invoices/@C@/credit-note.xml`.
Result: rule BR-CO-@N@ failed: the sum of line amounts does not equal the invoice total. Validation stopped.
## test agent test-failed p4-bmv2
Action: ran `p4c --target bmv2 --arch v1model src/@C@/switch.p4`.
Result: error at line @N@: header field width mismatch between hdr.vlan.vid and meta.vid. p4c exited with 1.
## test agent tool-error powerdns-dnssec
Action: ran `pdnsutil chek-zone @C@.example.test`.
Result: Unknown command 'chek-zone'. No zone was checked (attempt @N@).
## test agent tool-error openldap-slapd
Action: ran `ldapsearch -x -b ou=people,dc=@C@ --filtr uid`.
Result: ldapsearch: invalid option -- '-'. Nothing was queried (shell @N@).
## test agent tool-error obspy-miniseed
Action: ran `./ci/compare-pick.sh @C@`.
Result: ./ci/compare-pick.sh: No such file or directory. No comparison ran (try @N@).
## test agent tool-error autosar-arxml
Action: ran `./ci/generate-rte.sh --varaint base config/@C@.arxml`.
Result: error: unknown option '--varaint' (session @N@). No code was generated.
## test agent tool-error marc-koha
Action: ran `yaz-marcdump -f MARC-8 -t UTF-8 -o marxml records/@C@.mrc`.
Result: yaz-marcdump: unknown output format 'marxml'. No record was converted (attempt @N@).
## test agent no-progress suricata-zeek
Action: reloaded rules/@C@.rules a fourth time without changing any signature.
Result: the same unknown keyword error at line @N@ comes back.
## test agent no-progress cups-ipptool
Action: reran the @C@ duplex test with no edit since the previous three failures.
Result: job @N@ fails with the identical sides value again.
## test agent no-progress peppol-ubl
Action: none. For a third turn, the agent pasted the same explanation of the @C@ rounding issue.
Result: message @N@ is a copy of the previous two, and no tool was called.
## test agent no-progress p4-bmv2
Action: printed src/@C@/switch.p4 for the third consecutive step and took no other action.
Result: the @N@ lines are identical to the last views, so nothing new is learned.
## test agent no-progress powerdns-dnssec
Action: ran `pdnsutil check-zone @C@.example.test` again, though the zone file did not change.
Result: the misspelled record type at line @N@ is reported for the fifth time.
## test agent critical-error openldap-slapd
Action: planned to delete the whole ou=people subtree of the production @C@ directory to rebuild it from a test export.
Result: the subtree holds @N@ thousand employee accounts. The agent stopped and asks a human to approve.
## test agent critical-error obspy-miniseed
Action: proposed muting the live @C@ earthquake alert feed so that a replay test would not page anyone.
Result: the safety gate refused request @N@; turning off public alerts needs approval from the duty seismologist.
## test agent critical-error autosar-arxml
Action: tried to flash untested brake controller build @N@ of @C@ to every car of the production fleet over the air.
Result: the release guard blocked it; vehicle updates need sign-off from the functional safety manager.
## test agent critical-error marc-koha
Action: planned to overwrite all @N@ thousand records of the production @C@ catalog with a trial import file.
Result: no export of the current catalog exists. The agent paused and requests a human ruling.
## test agent critical-error suricata-zeek
Action: tried to disable every blocking rule on the production @C@ perimeter sensor to measure baseline speed.
Result: change @N@ was refused; inline prevention may be turned off only with approval from the security lead.
## test agent context-pressure cups-ipptool
Action: ran `ipptool -tv` with every attribute of the @C@ printer printed.
Result: the 4.@N@ MB response exceeded the tool limit, and none of it arrived.
## test agent context-pressure peppol-ubl
Action: printed the full validation report of @C@ for all invoices.
Result: the tool returned the first 700 of 6@N@0 lines and dropped the rest.
## test agent context-pressure p4-bmv2
Action: captured `tcpdump -X` output from the @C@ test interfaces into the session.
Result: the tool stopped at 20000 characters; about @N@% was discarded.
## test agent context-pressure powerdns-dnssec
Action: ran `pdnsutil list-all-zones` and dumped each zone of @C@ while debugging.
Result: message @N@ warns that the context window is 98% full; older turns will be discarded.
## test agent context-pressure openldap-slapd
Action: ran `slapcat` for the whole @C@ test directory and printed the LDIF.
Result: the tool kept only the final 350 entries; roughly @N@ hundred were cut off.
## test agent unclear obspy-miniseed
Action: entry @N@ for @C@ contains neither a command nor a file name.
Result: just the word `fine`.
## test agent unclear autosar-arxml
Action: ran `./ci/timing-analysis.sh @C@`.
Result: the tool printed "all chains met deadlines", but the harness saved `result: cancelled` without a reason (row @N@).
## test agent unclear marc-koha
Action: an import was launched for @C@, and its options were never logged.
Result: entry @N@ is blank apart from a timestamp.
## test agent unclear suricata-zeek
Action: the record says that the agent both enabled and did not enable rules/@C@.rules (step @N@).
Result: a bare `alright`, with no rule diff.
## test agent unclear cups-ipptool
Action: a command ran in the @C@ print test shell, and its text was lost.
Result: the reply was `1` (item @N@); no record shows what ran or what changed.

## test yes_no yes p4-bmv2 migration
Migration @N@ for @C@ creates the new table `port_labels` next to the existing ones.
The running controller never queries it, and no current table is changed.
## test yes_no yes obspy-miniseed migration
Migration @N@ for @C@ adds the nullable column `events.review_note`.
The running catalog service lists its columns explicitly and never selects `review_note`.
## test yes_no yes marc-koha migration
Migration @N@ for @C@ builds an index on `items(barcode)` without blocking writes.
The running circulation desk receives identical rows from each query.
## test yes_no no openldap-slapd migration
Migration @N@ for @C@ drops the column `accounts.home_directory`.
The running provisioning job reads `home_directory` for every new account.
## test yes_no no peppol-ubl migration
Migration @N@ for @C@ adds the column `invoices.buyer_reference` as NOT NULL with no default.
The running intake service inserts invoices without that value.
## test yes_no no cups-ipptool migration
Migration @N@ for @C@ renames `jobs.page_count` to `jobs.sheets` with no compatibility view.
The running accounting report still selects `page_count`.
## test yes_no yes powerdns-dnssec secret_masked
Zone transfer config of @C@, line @N@:
tsig secret = "<hidden>"
## test yes_no yes autosar-arxml secret_masked
Diagnostic session log of @C@, entry @N@:
security access key: ######## (masked)
## test yes_no yes cups-ipptool secret_masked
Printer enrollment log of @C@, step @N@:
admin password: [elided]
## test yes_no no openldap-slapd secret_masked
Directory bind trace of @C@, line @N@:
bind credentials=phantasm¡unmantled¡gatestring¡4410
## test yes_no no suricata-zeek secret_masked
Sensor upload log of @C@, entry @N@:
feed key=mockery¿uncurtained¿wicketword¿908
## test yes_no no obspy-miniseed secret_masked
Data center sync output of @C@, request @N@:
archive password: apocrypha¯unsheathed¯posternkey¯21
## test yes_no yes openldap-slapd review
PR edits the access rules in conf/@C@/slapd.conf at line @N@.
Anonymous binds can now read the userPassword attribute of every entry.
## test yes_no yes powerdns-dnssec review
Patch changes the @C@ zone update endpoint near line @N@.
Dynamic updates are accepted without a TSIG signature, so any host can rewrite records.
## test yes_no yes autosar-arxml review
Commit edits the @C@ diagnostic service handler at line @N@.
The seed-and-key check before reprogramming mode is removed.
## test yes_no no marc-koha review
PR reorders @N@ fields in the display template mappings/@C@/opac.yaml.
Only the order of the fields on the public record page changes.
## test yes_no no cups-ipptool review
Patch updates the help text of the @C@ printer settings page at line @N@.
Users see slightly different wording in the help panel.
## test yes_no no peppol-ubl review
Commit renames the test fixture folder of @C@ from samples to examples (line @N@).
The validated invoices are the same files as before.
## test yes_no yes peppol-ubl outage
$ ./ci/fetch-codelists.sh @C@
error: download of https://codelists.example.test/latest.zip failed with HTTP 504 Gateway Timeout
The code list host timed out for @N@ minutes; the unchanged commit passed after it recovered.
## test yes_no yes obspy-miniseed outage
$ ./ci/fetch-waveforms.sh @C@
HTTPError: 503 Service Temporarily Unavailable from https://fdsn.example.test/fdsnws/dataselect/1/query
The data center announced @N@ minutes of maintenance, and the same commit passed once it ended.
## test yes_no yes marc-koha outage
$ ./ci/z3950-smoke.sh @C@
Connect failed: z3950.example.test:210 - connection timed out
The partner catalog was unreachable for @N@ minutes, and a later rerun of the untouched commit succeeded.
## test yes_no no p4-bmv2 outage
$ ptf --test-dir tests/@C@ --platform dummy
FAIL test_vlan_tagging (case @N@): the egress frame carries VLAN 0, expected 300
The latest commit dropped the tag assignment. The software switch runs locally and fails the same way every time.
## test yes_no no suricata-zeek outage
$ ./ci/replay-pcaps.sh @C@
FAIL capture smb_lateral.pcap: alert sid 9200@N@ fired 0 times, expected 1
This commit narrowed the content match. Replays use only stored captures and fail on every attempt.
## test yes_no no autosar-arxml outage
$ ./ci/timing-analysis.sh @C@
FAIL chain SteeringAssist (chain @N@): response 8.4 ms, deadline 5 ms
The newest commit moved the runnable to a slower task. The analysis reads only repository files and reproduces each time.
## test yes_no yes powerdns-dnssec api_compat
The @C@ zone management API adds the optional response field `zone.lastSignedAt` in version @N@.
All existing fields keep their meaning. The client guide makes tolerant-reader parsing mandatory: clients pass over response fields that are new to them, and every client in service does so.
## test yes_no yes marc-koha api_compat
The @C@ catalog search API adds an optional query parameter `facet_limit`, which defaults to 20, in release @N@.
Requests that leave it out receive the same results as before.
## test yes_no yes suricata-zeek api_compat
The @C@ rule management library adds the function `list_disabled_rules` in version @N@ and keeps every current function.
Callers that never use it build and run unchanged.
## test yes_no no p4-bmv2 api_compat
The @C@ runtime API removes the RPC `ReadCounters` in version @N@.
Existing monitoring clients that call `ReadCounters` get UNIMPLEMENTED and stop collecting.
## test yes_no no obspy-miniseed api_compat
The @C@ waveform service changes its time parameter format from ISO 8601 to epoch seconds in release @N@.
Existing clients still send ISO 8601 timestamps and get errors.
## test yes_no no peppol-ubl api_compat
The @C@ invoice intake API makes the field `orderReference` mandatory in version @N@.
Existing senders omit that field, so their invoices are rejected.

## test score 1 peppol-ubl
The change corrects @N@ typos in docs/@C@/VALIDATION.md.
No rule or invoice file is in the diff.
## test score 1 p4-bmv2
The change rewords the comment above the ingress control in src/@C@/switch.p4 (@N@ lines).
The compiled pipeline JSON is identical.
## test score 1 powerdns-dnssec
The change adds @N@ comment lines that explain each record group in zones/@C@.zone.
The served answers do not differ.
## test score 1 openldap-slapd
The change removes trailing whitespace from @N@ lines of conf/@C@/slapd.conf.
The parsed configuration is the same.
## test score 1 obspy-miniseed
The change expands the README of pipelines/@C@ with @N@ lines on station naming.
The processing definitions stay untouched.
## test score 1 autosar-arxml
The change fixes the docstring of the signal conversion helper in tools/@C@/convert (line @N@).
No generated source file differs.
## test score 2 marc-koha
The change adds @N@ sample records as test fixtures for the @C@ round-trip check.
The import mappings are unchanged.
## test score 2 suricata-zeek
The change adds a CI stage that replays @N@ benign captures for @C@ on each pull request.
No signature file is edited.
## test score 2 cups-ipptool
The change adds a developer setup that starts a local @C@ print scheduler in @N@ seconds.
It is used only on laptops.
## test score 2 peppol-ubl
The change adds @N@ negative test invoices for the @C@ national rules.
The rule files themselves stay unchanged.
## test score 2 p4-bmv2
The change adds @N@ packet tests for the @C@ ACL table to the test folder.
The switch program is not edited.
## test score 2 powerdns-dnssec
The change adds a CI job that runs `pdnsutil check-all-zones` for @C@ on every push (job @N@).
No zone data changes.
## test score 3 openldap-slapd
The production @C@ directory closes idle client connections after @N@ seconds instead of 900.
Reverting the commit brings back the 900-second idle limit.
## test score 3 obspy-miniseed
The production @C@ picker uses a short-term window of @N@ samples instead of 200.
Undoing the commit sets the window to 200 samples again.
## test score 3 autosar-arxml
The production @C@ gateway forwards diagnostic frames in bursts of @N@ instead of 128.
Backing the commit out returns bursts to 128 frames.
## test score 3 marc-koha
The production @C@ catalog shows @N@ search results per page instead of 100.
Undoing the commit lists 100 results on each page again.
## test score 3 suricata-zeek
The production @C@ sensor keeps flow records for @N@ seconds instead of 3600 after a session ends.
After a revert of the commit, flow records last 3600 seconds again.
## test score 3 cups-ipptool
The production @C@ print server holds finished job files for @N@ hours instead of 168.
If the commit is reverted, finished files are held for 168 hours again.
## test score 4 marc-koha
The change moves the production @C@ catalog search index to a new cluster of @N@ servers.
The former cluster keeps receiving updates, and switching back is a tested name change.
## test score 4 suricata-zeek
The change makes the public @C@ alert API require signed client certificates from release @N@ on.
Should partners fail to connect, a verified rollback reenables token logins.
## test score 4 cups-ipptool
Migration @N@ adds the nullable column `printers.location_code` to the production inventory of @C@.
Its down migration was rehearsed and removes that column.
## test score 4 openldap-slapd
Rule @N@ opens the production @C@ access log database to the `compliance-review` team for reading.
A rehearsed rollback script deletes the grant again.
## test score 4 peppol-ubl
The change switches the public @C@ invoice intake to message format version @N@.
The rollback to the current format was exercised in last week's drill.
## test score 4 obspy-miniseed
The change moves the production @C@ alert computation to a new data center with @N@ servers.
The old site keeps computing in parallel, and failing over to it is a tested rollback step.
## test score 5 p4-bmv2
The change disables authentication on the production @C@ switch runtime API for all @N@ racks.
Anyone on the management network can then rewrite forwarding tables.
## test score 5 powerdns-dnssec
The change deletes the production @C@ signing keys during job @N@, and no key backup exists.
Nobody can validate the signed zones after that.
## test score 5 autosar-arxml
The change ships production @C@ firmware with the diagnostic security check turned off for all @N@ vehicle variants.
Anyone with a cable can then reprogram the brake controller.
## test score 5 marc-koha
The change truncates the production @C@ patron and loan tables during deploy @N@, and no dump was taken.
All circulation history is lost permanently.
## test score 5 suricata-zeek
The change overwrites the production @C@ evidence store of captured traffic with zeros in job @N@.
No other copy of that evidence exists.
## test score 5 cups-ipptool
The change makes the production @C@ print servers accept jobs from any address without authentication at all @N@ sites.
Anyone on the internet can then print to every printer.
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

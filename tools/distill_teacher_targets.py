#!/usr/bin/env python3
"""Build a teacher-distilled Tack training JSONL for Spec 03 Track B.

    python3 tools/distill_teacher_targets.py \
        --teacher-release RELEASE_DIR --teacher-acceptance acceptance.json \
        --tack-bin target/release/tack --input suite-v6-train.jsonl \
        --output suite-v6-distilled-train.jsonl --manifest-out suite-v6-distilled-train.manifest.json \
        [--alpha 0.7] [--temperature 1.5] [--device metal]

The tool reads `train` cases only. A record of any other split stops the run before the
teacher is loaded. The teacher is a quantized release (`release.json` + `model.gguf`). By
default it must have a `tack-release-acceptance-v1` record that binds the exact
`release.json` bytes and the release weight identity.

The teacher scores the cases with `tack score-development-release`. That subcommand loads
the release once per call and scores every case of the `development` split. The Rust
admission limit is 1,000 requests per call, so the tool scores the cases in chunks of at
most 1,000. Each chunk is a private scratch copy whose `split` field is `development`.
The scratch copy exists only as scoring input and is deleted afterwards.

For each question, with teacher probabilities p and original targets y:

    q = softmax(log(max(p, 1e-12)) / T)
    w = alpha * q + (1 - alpha) * y,  then w / sum(w)

The output keeps every case field and replaces only `targets[question_id]` with w.
A provenance manifest records the input, output, and teacher digests.
Exit codes: 0 success, 1 invalid input, a teacher that is not accepted, or a scoring failure.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_qualification_pool_v4 as hardened  # noqa: E402  (audited I/O and release identity)
import check_development_admission as admission  # noqa: E402
import model_assets  # noqa: E402

TOOL = 'distill_teacher_targets'
MANIFEST_FORMAT = 'tack-distilled-targets-manifest-v1'
ACCEPTANCE_FORMAT = 'tack-release-acceptance-v1'
SCORING_FORMAT = 'tack-development-scoring-v1'
SCORING_SUBCOMMAND = 'score-development-release'
SCORE_FORMATS = {'marker-choice': 'tack-marker-choice-v1', 'sequence-logsum': 'tack-answer-sequence-logsum-v1'}
DEVICES = ('cpu', 'metal')
RELEASE_MANIFEST_FILE = 'release.json'
RELEASE_WEIGHTS_FILE = 'model.gguf'
# These limits mirror `admit_development` in crates/tack-runtime/src/checkpoint.rs.
MAX_REQUESTS_PER_CALL = 1_000
MAX_ANSWERS_PER_CALL = 50_000
MAX_SMALL_INPUT_BYTES = 1 * 1024 * 1024
MAX_DATASET_BYTES = 256 * 1024 * 1024
MAX_SCORING_OUTPUT_BYTES = 256 * 1024 * 1024
MAX_TACK_BINARY_BYTES = 1 << 30
PROBABILITY_FLOOR = 1e-12
INPUT_TOLERANCE = 1e-8
TEACHER_TOLERANCE = 1e-6
OUTPUT_TOLERANCE = 1e-12
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0
DEFAULT_TIMEOUT_SECONDS = 4 * 3600
# The fields that `tack_core::Case` accepts. It denies unknown fields.
RUST_CASE_FIELDS = ('id', 'family', 'split', 'source', 'request', 'targets', 'diagnostic')
# `tack-release-acceptance-v1`: exact fields and Track A floors from crates/tack-runtime/src/acceptance.rs.
ACCEPTANCE_DIGESTS = ('release_manifest_sha256', 'weights_sha256', 'fit_sha256', 'test_cases_sha256',
                      'heldout_report_sha256', 'track_a_gates_sha256')
ACCEPTANCE_FIELDS = frozenset(('format', 'track_a_summary') + ACCEPTANCE_DIGESTS)
SUMMARY_FIELDS = frozenset(('point_estimate_pilot_passed', 'test_cases', 'min_group_selective_accuracy',
                            'min_group_coverage', 'min_option_order_agreement', 'max_option_order_mean_tv',
                            'critical_error_false_confident'))
MIN_TRACK_A_TEST_CASES = 100
MIN_TRACK_A_SELECTIVE_ACCURACY = 0.95
MIN_TRACK_A_COVERAGE = 0.80
MIN_TRACK_A_OPTION_ORDER_AGREEMENT = 0.98
MAX_TRACK_A_OPTION_ORDER_MEAN_TV = 0.02


class TeacherNotAccepted(ValueError):
    """The teacher acceptance record is missing, does not validate, or names other bytes."""


# --- strict JSON ------------------------------------------------------------------------

def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'JSON number {text[:32]!r} is not finite')
    return value


def _reject_constant(name):
    raise ValueError(f'JSON constant {name} is not allowed')


def parse_json(data):
    """Strict UTF-8 JSON. A duplicate key, NaN, or Infinity is an error."""
    if isinstance(data, (bytes, bytearray)):
        data = bytes(data).decode('utf-8')
    return json.loads(data, object_pairs_hook=model_assets.unique_object, parse_float=_finite_float,
                      parse_constant=_reject_constant)


def parse_jsonl(data):
    rows = [parse_json(line) for line in data.decode('utf-8').split('\n') if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError('every JSONL line must be a JSON object')
    return rows


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --- file checks ------------------------------------------------------------------------

def require_regular_file(path, name):
    """The final path component must be a regular file and never a symlink."""
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f'{name} {path} is a symlink')
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'{name} {path} is not a regular file')
    return info


def require_directory(path, name):
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'{name} {path} must be a directory and not a symlink')


def sha256_file(path, limit):
    """Hash a regular file through one O_NOFOLLOW descriptor."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, 'O_CLOEXEC', 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f'{path} is not a regular file of at most {limit} bytes')
        digest, total = hashlib.sha256(), 0
        while True:
            chunk = os.read(descriptor, 1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f'{path} is larger than {limit} bytes')
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(descriptor)


# --- teacher provenance -----------------------------------------------------------------

def validate_acceptance_record(record):
    """Mirror `ReleaseAcceptanceV1::validate`. Unknown or missing fields are errors."""
    if not isinstance(record, dict) or set(record) != ACCEPTANCE_FIELDS:
        raise TeacherNotAccepted('teacher acceptance must have exactly the tack-release-acceptance-v1 fields')
    if record['format'] != ACCEPTANCE_FORMAT:
        raise TeacherNotAccepted('teacher acceptance has an unsupported format')
    if not all(hardened.is_sha256(record[key]) for key in ACCEPTANCE_DIGESTS):
        raise TeacherNotAccepted('teacher acceptance needs lowercase SHA-256 digests')
    summary = record['track_a_summary']
    if not isinstance(summary, dict) or set(summary) != SUMMARY_FIELDS:
        raise TeacherNotAccepted('teacher acceptance track_a_summary has the wrong fields')
    if summary['point_estimate_pilot_passed'] is not True:
        raise TeacherNotAccepted('teacher acceptance needs a passed point-estimate pilot')
    for key in ('test_cases', 'critical_error_false_confident'):
        if type(summary[key]) is not int or summary[key] < 0:
            raise TeacherNotAccepted(f'teacher acceptance {key} must be a non-negative integer')
    if summary['test_cases'] < MIN_TRACK_A_TEST_CASES:
        raise TeacherNotAccepted('teacher acceptance needs at least 100 test cases')
    floors = (('min_group_selective_accuracy', MIN_TRACK_A_SELECTIVE_ACCURACY, 1.0),
              ('min_group_coverage', MIN_TRACK_A_COVERAGE, 1.0),
              ('min_option_order_agreement', MIN_TRACK_A_OPTION_ORDER_AGREEMENT, 1.0),
              ('max_option_order_mean_tv', 0.0, MAX_TRACK_A_OPTION_ORDER_MEAN_TV))
    for key, low, high in floors:
        value = summary[key]
        if not is_number(value) or not math.isfinite(value) or not low <= value <= high:
            raise TeacherNotAccepted(f'teacher acceptance {key} must be in [{low}, {high}]')
    if summary['critical_error_false_confident'] != 0:
        raise TeacherNotAccepted('teacher acceptance allows no false-confident critical error')


def load_teacher(release_dir, acceptance_path, allow_unaccepted):
    """Return the teacher provenance. Raise TeacherNotAccepted unless the teacher is accepted
    or `allow_unaccepted` is set."""
    release_dir = Path(release_dir)
    require_directory(release_dir, 'teacher release')
    manifest_path, weights_path = release_dir / RELEASE_MANIFEST_FILE, release_dir / RELEASE_WEIGHTS_FILE
    require_regular_file(manifest_path, 'teacher release manifest')
    release_bytes = hardened.read_regular_file(manifest_path, MAX_SMALL_INPUT_BYTES)
    release = parse_json(release_bytes)
    weights_sha256 = hardened.release_weights_identity(release)
    weights_info = require_regular_file(weights_path, 'teacher weights')
    if weights_info.st_size != release['weights']['size']:
        raise ValueError('teacher model.gguf size differs from the release manifest weights pin')
    teacher = {'release_manifest_sha256': hardened.sha256_bytes(release_bytes),
               'weights_sha256': weights_sha256, 'weights_bytes': weights_info.st_size,
               'quantization_format': release['quantization_format'],
               'acceptance_sha256': None, 'quality_accepted': False, 'acceptance_failure': None}
    try:
        if acceptance_path is None:
            raise TeacherNotAccepted('no teacher acceptance record was given')
        require_regular_file(acceptance_path, 'teacher acceptance')
        acceptance_bytes = hardened.read_regular_file(acceptance_path, MAX_SMALL_INPUT_BYTES)
        teacher['acceptance_sha256'] = hardened.sha256_bytes(acceptance_bytes)
        record = parse_json(acceptance_bytes)
        validate_acceptance_record(record)
        if record['release_manifest_sha256'] != teacher['release_manifest_sha256']:
            raise TeacherNotAccepted('teacher acceptance release_manifest_sha256 does not match release.json')
        if record['weights_sha256'] != weights_sha256:
            raise TeacherNotAccepted('teacher acceptance weights_sha256 does not match the release weights')
        teacher['fit_sha256'] = record['fit_sha256']
        teacher['quality_accepted'] = True
    except TeacherNotAccepted as failure:
        if not allow_unaccepted:
            raise
        teacher['acceptance_failure'] = str(failure)
    return teacher


# --- input cases ------------------------------------------------------------------------

def check_distribution(name, labels, value, tolerance):
    if not isinstance(value, dict) or set(value) != set(labels) or len(value) != len(labels):
        raise ValueError(f'{name} must have exactly the labels of its question')
    for label in labels:
        item = value[label]
        if not is_number(item) or not math.isfinite(item) or not 0.0 <= item <= 1.0:
            raise ValueError(f'{name} has an invalid probability for {label!r}')
    if abs(math.fsum(value[label] for label in labels) - 1.0) > tolerance:
        raise ValueError(f'{name} does not sum to 1')


def question_labels(name, question):
    if not isinstance(question, dict) or question.get('type') not in ('yes_no', 'choice', 'score'):
        raise ValueError(f'{name} is not a yes_no, choice, or score question')
    if question['type'] != 'yes_no':
        items = question.get('options' if question['type'] == 'choice' else 'levels')
        if not isinstance(items, list) or not items or not all(
                isinstance(item, dict) and isinstance(item.get('id'), str) and item['id'] for item in items):
            raise ValueError(f'{name} needs a list of answers with string ids')
    labels = admission.answer_ids(question)
    if len(set(labels)) != len(labels) or len(labels) < 2:
        raise ValueError(f'{name} needs at least two distinct answer ids')
    return labels


def validate_train_cases(cases):
    """Fail closed unless every record is a well-formed `train` case."""
    if not cases:
        raise ValueError('the input has no case')
    ids = set()
    for index, case in enumerate(cases):
        split = case.get('split')
        if split != 'train':
            raise ValueError(f'input record {index + 1} has split {split!r}; only train cases may be distilled')
        case_id = case.get('id')
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError(f'input record {index + 1} needs a unique nonempty string id')
        ids.add(case_id)
        request, targets = case.get('request'), case.get('targets')
        if not isinstance(request, dict) or not isinstance(request.get('questions'), dict) \
                or not request['questions'] or not isinstance(targets, dict) \
                or set(targets) != set(request['questions']):
            raise ValueError(f'case {case_id} needs one target for each question')
        for question_id, question in request['questions'].items():
            labels = question_labels(f'case {case_id} question {question_id}', question)
            check_distribution(f'case {case_id} target {question_id}', labels, targets[question_id],
                               INPUT_TOLERANCE)
    return cases


# --- soft-target math -------------------------------------------------------------------

def temperature_scale(probabilities, labels, temperature):
    """Return softmax(log(max(p, 1e-12)) / T) over `labels`."""
    if not is_number(temperature) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be a positive finite number')
    logits = []
    for label in labels:
        value = probabilities[label]
        if not is_number(value) or not math.isfinite(value) or value < 0:
            raise ValueError(f'teacher probability for {label!r} must be finite and non-negative')
        logits.append(math.log(max(float(value), PROBABILITY_FLOOR)) / temperature)
    top = max(logits)
    weights = [math.exp(logit - top) for logit in logits]
    total = math.fsum(weights)
    return {label: weight / total for label, weight in zip(labels, weights)}


def normalize_exact(weights, labels):
    """Divide by the sum, then move the rounding residue onto the largest weight."""
    total = math.fsum(weights[label] for label in labels)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError('a distilled distribution has a zero or non-finite sum')
    result = {label: weights[label] / total for label in labels}
    residue = 1.0 - math.fsum(result.values())
    largest = max(labels, key=lambda label: result[label])
    result[largest] += residue
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in result.values()) \
            or abs(math.fsum(result.values()) - 1.0) > OUTPUT_TOLERANCE:
        raise ValueError('a distilled distribution does not normalize')
    return result


def blend(teacher_scaled, truth, labels, alpha):
    """Return alpha * q + (1 - alpha) * y, renormalized to sum to 1 within 1e-12."""
    if not is_number(alpha) or not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError('alpha must be a finite number in [0, 1]')
    mixed = {}
    for label in labels:
        q, y = teacher_scaled[label], truth[label]
        if not all(is_number(v) and math.isfinite(v) and v >= 0.0 for v in (q, y)):
            raise ValueError(f'blend input for {label!r} must be finite and non-negative')
        mixed[label] = alpha * q + (1.0 - alpha) * y
    return normalize_exact(mixed, labels)


def distill_distribution(teacher, truth, labels, alpha, temperature):
    return blend(temperature_scale(teacher, labels, temperature), truth, labels, alpha)


def entropy(distribution):
    return -math.fsum(p * math.log(p) for p in distribution.values() if p > 0.0)


def top_label(labels, probabilities):
    """Ties keep the earlier label in the question order, as the Rust evaluator does."""
    top = labels[0]
    for label in labels:
        if probabilities[label] > probabilities[top]:
            top = label
    return top


def hard_label(target):
    ones = [label for label, value in target.items() if value == 1.0]
    return ones[0] if len(ones) == 1 and all(value in (0.0, 1.0) for value in target.values()) else None


# --- teacher scoring --------------------------------------------------------------------

def chunk_cases(cases, max_requests=MAX_REQUESTS_PER_CALL, max_answers=MAX_ANSWERS_PER_CALL):
    """Split the cases into ordered chunks inside the Rust admission limits: one request per
    case, and the answer labels of every question added together."""
    chunks, current, answers = [], [], 0
    for case in cases:
        size = sum(len(admission.answer_ids(question)) for question in case['request']['questions'].values())
        if size > max_answers:
            raise ValueError(f'case {case["id"]} exceeds the per-call answer limit')
        if current and (len(current) + 1 > max_requests or answers + size > max_answers):
            chunks.append(current)
            current, answers = [], 0
        current.append(case)
        answers += size
    if current:
        chunks.append(current)
    return chunks


def scoring_copy(case):
    """A copy that the Rust scorer admits as a development case. Only scoring sees it.
    Omits cross-case diagnostic references so chunked scoring never fails when a base case
    sits in an earlier chunk; the output retains every original field."""
    copy = {key: json.loads(json.dumps(case[key]))
            for key in RUST_CASE_FIELDS if key in case and key != 'diagnostic'}
    copy['split'] = 'development'
    return copy


def validate_scoring_report(report, chunk, expected):
    """Check one `tack score-development-release` report and return {case id: answers}."""
    if not isinstance(report, dict) or report.get('format') != SCORING_FORMAT \
            or report.get('split') != 'development':
        raise ValueError(f'teacher scoring output must be a {SCORING_FORMAT} report')
    for key in ('weights_sha256', 'score_format', 'device'):
        if report.get(key) != expected[key]:
            raise ValueError(f'teacher scoring {key} {report.get(key)!r} differs from {expected[key]!r}')
    items = report.get('predictions')
    if not isinstance(items, list) or not all(
            isinstance(item, dict) and isinstance(item.get('case_id'), str)
            and isinstance(item.get('answers'), dict) for item in items):
        raise ValueError('teacher predictions must be a list of {case_id, answers} objects')
    predictions = {item['case_id']: item['answers'] for item in items}
    if len(predictions) != len(items) or set(predictions) != {case['id'] for case in chunk}:
        raise ValueError('teacher predictions must cover every case of the chunk exactly once')
    for case in chunk:
        answers, questions = predictions[case['id']], case['request']['questions']
        if set(answers) != set(questions):
            raise ValueError(f'teacher prediction {case["id"]} must answer exactly the questions of its case')
        for question_id, question in questions.items():
            answer = answers[question_id]
            if not isinstance(answer, dict):
                raise ValueError(f'teacher prediction {case["id"]} answer {question_id} is not an object')
            check_distribution(f'teacher prediction {case["id"]} answer {question_id}',
                               admission.answer_ids(question), answer.get('probabilities'), TEACHER_TOLERANCE)
    return {case_id: {qid: answer['probabilities'] for qid, answer in answers.items()}
            for case_id, answers in predictions.items()}


def run_tack(tack_bin, release_dir, dataset, score_format, device, timeout):
    """Run one scoring call. Progress lines on stderr pass through; stdout is bounded and returned."""
    executable = os.path.abspath(os.fspath(tack_bin))
    command = [executable, SCORING_SUBCOMMAND, os.path.abspath(os.fspath(release_dir)),
               os.path.abspath(os.fspath(dataset))]
    if score_format == 'marker-choice':
        command.append('--marker-choice')
    environment = dict(os.environ, TACK_DEVICE=device)
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               env=environment, shell=False)
    chunks = []
    total = 0
    timed_out = False

    def _kill_on_timeout():
        nonlocal timed_out
        timed_out = True
        try:
            process.kill()
        except OSError:
            pass

    import threading
    timer = threading.Timer(timeout, _kill_on_timeout)
    timer.start()
    try:
        assert process.stdout is not None
        while True:
            piece = process.stdout.read(65536)
            if not piece:
                break
            total += len(piece)
            if total > MAX_SCORING_OUTPUT_BYTES:
                process.kill()
                process.wait()
                raise ValueError('teacher scoring output is too large')
            chunks.append(piece)
        returncode = process.wait()
    finally:
        timer.cancel()
        if process.stdout is not None:
            process.stdout.close()
        if process.poll() is None:
            process.kill()
            process.wait()
    if timed_out:
        raise subprocess.TimeoutExpired(command, timeout)
    if returncode != 0:
        raise ValueError(f'{SCORING_SUBCOMMAND} exited with status {returncode}')
    return b''.join(chunks)


def score_with_teacher(cases, tack_bin, release_dir, expected, score_format, device, timeout,
                       chunk_size=MAX_REQUESTS_PER_CALL, runner=run_tack):
    """Score every case with the teacher. Return (probabilities by case id, scoring record)."""
    chunks = chunk_cases(cases, max_requests=chunk_size)
    probabilities, report_digests = {}, []
    scratch = tempfile.mkdtemp(prefix='tack-distill-')
    try:
        os.chmod(scratch, 0o700)
        for index, chunk in enumerate(chunks):
            path = Path(scratch) / f'chunk-{index:04d}.jsonl'
            hardened.write_new_file(path, b''.join(hardened.canonical(scoring_copy(case)) for case in chunk))
            try:
                print(f'{TOOL}: teacher chunk {index + 1}/{len(chunks)} ({len(chunk)} cases), one model load',
                      file=sys.stderr, flush=True)
                output = runner(tack_bin, release_dir, path, score_format, device, timeout)
                probabilities.update(validate_scoring_report(parse_json(output), chunk, expected))
                report_digests.append(hardened.sha256_bytes(output))
            finally:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
    finally:
        shutil.rmtree(scratch)
    return probabilities, {'subcommand': SCORING_SUBCOMMAND, 'score_format': expected['score_format'],
                           'device': device, 'chunks': len(chunks), 'model_loads': len(chunks),
                           'chunk_cases': [len(chunk) for chunk in chunks],
                           'report_sha256': report_digests}


# --- distillation -----------------------------------------------------------------------

def distill_cases(cases, teacher_probabilities, alpha, temperature):
    """Return (distilled cases, statistics). Each case keeps every field except the targets."""
    output, entropies, agreed, hard = [], [], 0, 0
    for case in cases:
        result = json.loads(json.dumps(case))
        for question_id, question in case['request']['questions'].items():
            labels = admission.answer_ids(question)
            teacher = teacher_probabilities[case['id']][question_id]
            if set(teacher) != set(labels):
                raise ValueError(f'teacher labels of case {case["id"]} question {question_id} differ')
            truth = case['targets'][question_id]
            distilled = distill_distribution(teacher, truth, labels, alpha, temperature)
            if list(distilled) != labels or set(distilled) != set(admission.answer_ids(question)):
                raise ValueError(f'distilled labels of case {case["id"]} question {question_id} differ')
            result['targets'][question_id] = distilled
            entropies.append(entropy(distilled))
            label = hard_label(truth)
            if label is not None:
                hard += 1
                agreed += top_label(labels, teacher) == label
        output.append(result)
    stats = {'questions': len(entropies), 'hard_target_questions': hard, 'teacher_top1_agreed': agreed,
             'teacher_top1_agreement_rate': agreed / hard if hard else None,
             'mean_distilled_entropy_nats': math.fsum(entropies) / len(entropies)}
    return output, stats


def encode(cases):
    return b''.join(hardened.canonical(case) for case in cases)


def validate_args(args):
    if not is_number(args.alpha) or not math.isfinite(args.alpha) or not 0.0 <= args.alpha <= 1.0:
        raise ValueError('--alpha must be a finite number in [0, 1]')
    if not math.isfinite(args.temperature) or not MIN_TEMPERATURE <= args.temperature <= MAX_TEMPERATURE:
        raise ValueError(f'--temperature must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]')
    if not 1 <= args.chunk_size <= MAX_REQUESTS_PER_CALL:
        raise ValueError(f'--chunk-size must be in [1, {MAX_REQUESTS_PER_CALL}]')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError('--timeout must be a finite positive number')
    paths = [args.input, args.output, args.manifest_out]
    if len({os.path.abspath(path) for path in paths}) != len(paths):
        raise ValueError('--input, --output, and --manifest-out must be different paths')


def distill(args, runner=run_tack):
    """Run the whole pipeline. Return the manifest. Nothing is written unless every step passes."""
    validate_args(args)
    for path in (args.output, args.manifest_out):
        hardened.refuse_existing(path)
    require_regular_file(args.input, 'input')
    input_bytes = hardened.read_regular_file(args.input, MAX_DATASET_BYTES)
    cases = validate_train_cases(parse_jsonl(input_bytes))
    teacher = load_teacher(args.teacher_release, args.teacher_acceptance, args.allow_unaccepted_teacher)
    tack_bin_abs = Path(os.path.abspath(args.tack_bin))
    require_regular_file(tack_bin_abs, 'tack binary')
    if not os.access(tack_bin_abs, os.X_OK):
        raise ValueError(f'tack binary {tack_bin_abs} is not executable')
    tack_sha256 = sha256_file(tack_bin_abs, MAX_TACK_BINARY_BYTES)
    expected = {'weights_sha256': teacher['weights_sha256'], 'score_format': SCORE_FORMATS[args.score_format],
                'device': args.device}
    probabilities, scoring = score_with_teacher(
        cases, tack_bin_abs, args.teacher_release, expected, args.score_format, args.device, args.timeout,
        chunk_size=args.chunk_size, runner=runner)
    post_release_sha = hardened.sha256_bytes(
        hardened.read_regular_file(args.teacher_release / 'release.json', MAX_SMALL_INPUT_BYTES))
    if post_release_sha != teacher['release_manifest_sha256']:
        raise ValueError('teacher release.json changed during scoring')
    scoring['tack_binary_sha256'] = tack_sha256
    distilled, stats = distill_cases(cases, probabilities, args.alpha, args.temperature)
    output_bytes = encode(distilled)
    manifest = {
        'format': MANIFEST_FORMAT, 'tool': f'local:tools/{TOOL}.py',
        'input': {'sha256': hardened.sha256_bytes(input_bytes), 'bytes': len(input_bytes), 'cases': len(cases)},
        'output': {'sha256': hardened.sha256_bytes(output_bytes), 'bytes': len(output_bytes),
                   'cases': len(distilled)},
        'splits': {'train': len(distilled)},
        'teacher': teacher, 'allow_unaccepted_teacher': bool(args.allow_unaccepted_teacher),
        'scoring': scoring,
        'alpha': args.alpha, 'temperature': args.temperature, 'probability_floor': PROBABILITY_FLOOR,
        'cases': len(distilled), **stats,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    hardened.write_new_files([(Path(args.output), output_bytes), (Path(args.manifest_out), manifest_bytes)])
    return manifest


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--teacher-release', type=Path, required=True,
                        help='release directory with release.json and model.gguf')
    result.add_argument('--teacher-acceptance', type=Path,
                        help='tack-release-acceptance-v1 JSON for the teacher release')
    result.add_argument('--tack-bin', type=Path, required=True, help='the Rust tack binary (checkpoint build)')
    result.add_argument('--input', type=Path, required=True, help='train-only Tack JSONL')
    result.add_argument('--output', type=Path, required=True, help='new distilled JSONL')
    result.add_argument('--manifest-out', type=Path, required=True, help='new provenance manifest JSON')
    result.add_argument('--alpha', type=float, default=0.7, help='teacher weight in [0, 1] (default 0.7)')
    result.add_argument('--temperature', type=float, default=1.5, help='teacher temperature (default 1.5)')
    result.add_argument('--device', choices=DEVICES, default='metal', help='TACK_DEVICE for scoring')
    result.add_argument('--score-format', choices=tuple(SCORE_FORMATS), default='marker-choice',
                        help='teacher scoring format (default marker-choice)')
    result.add_argument('--chunk-size', type=int, default=MAX_REQUESTS_PER_CALL,
                        help=f'cases per scoring call, at most {MAX_REQUESTS_PER_CALL}')
    result.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT_SECONDS,
                        help='seconds allowed for each scoring call')
    result.add_argument('--allow-unaccepted-teacher', action='store_true',
                        help='experiments and tests only: distill from a teacher without a valid acceptance')
    return result


def main(argv=None, runner=run_tack):
    args = parser().parse_args(argv)
    try:
        manifest = distill(args, runner=runner)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError,
            OverflowError, subprocess.SubprocessError) as error:
        print(f'{TOOL}: {error}', file=sys.stderr)
        return 1
    summary = ('format', 'cases', 'questions', 'teacher_top1_agreement_rate', 'mean_distilled_entropy_nats')
    print(json.dumps({key: manifest[key] for key in summary}, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())

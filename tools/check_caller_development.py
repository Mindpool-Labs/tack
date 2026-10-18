"""Run the fixed authored-probe or frozen-sample caller development gate."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time

import model_assets


WORKTREE_ROOT = Path(__file__).absolute().parents[1]
ROOT = Path(__file__).resolve().parents[1]
PROBES_PATH = Path('/var/folders/br/szcn62t51ys1l08_sld3254c0000gn/T/tack-larger-caller-a7izplo5/probes.json')
SAMPLE_PATH = ROOT / 'data/caller-development-pilot-v2.jsonl'
PROBES_SHA256 = '0fd99f8c28c2ed03c4f47cefa20f555445bfaf3c952f67e2449884f54ce5edb3'
SAMPLE_SHA256 = '3e4b4255e0c94d75b7a935029bda63c4b8110ad4c42621fa01a357bcc46171dd'
DEFAULT_BINARY_SHA256 = '83b80a7179bc781c2d4f6370ece64bad2b9f52646c9eeee0210936902671af7a'
DEFAULT_MODEL = 'qwen3-4b-instruct-2507'
EXPECTED_ADAPTER = {'format': 'tack-qwen3-lora-v1', 'rank': 8, 'alpha': 16.0,
                    'targets': ['q_proj', 'v_proj']}
MAX_PROBE_BYTES = 1_048_576
MAX_SAMPLE_BYTES = 16_777_216
MAX_EXPORT_MANIFEST_BYTES = 1_048_576
MAX_BINARY_BYTES = 536_870_912
MAX_NATIVE_OUTPUT = 64 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reject_constant(value):
    raise ValueError('nonfinite JSON number: ' + value)


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), 'JSON number is outside the finite range')
    return number


def parse_json(raw):
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8')
    return json.loads(raw, object_pairs_hook=model_assets.unique_object,
                      parse_constant=reject_constant, parse_float=finite_float)


def read_regular(path, limit):
    """Read a bounded regular file with no symlink or FIFO following."""
    path = Path(path)
    nofollow = getattr(os, 'O_NOFOLLOW', None)
    nonblock = getattr(os, 'O_NONBLOCK', None)
    require(nofollow is not None and nonblock is not None,
            'safe no-follow and non-blocking file access is unavailable')
    flags = os.O_RDONLY | nofollow | nonblock
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode), 'input must be a regular file')
        require(info.st_size <= limit, 'input exceeds size limit')
        chunks = bytearray()
        while len(chunks) <= limit:
            part = os.read(descriptor, min(65_536, limit + 1 - len(chunks)))
            if not part:
                break
            chunks.extend(part)
        require(len(chunks) <= limit, 'input exceeds size limit')
        require(len(chunks) == info.st_size, 'input changed or was truncated while reading')
        return bytes(chunks)
    finally:
        os.close(descriptor)


def hash_regular(path, limit):
    path = Path(path)
    nofollow = getattr(os, 'O_NOFOLLOW', None)
    nonblock = getattr(os, 'O_NONBLOCK', None)
    require(nofollow is not None and nonblock is not None,
            'safe no-follow and non-blocking file access is unavailable')
    descriptor = os.open(path, os.O_RDONLY | nofollow | nonblock)
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode), 'hashed path must be a regular file')
        require(info.st_size <= limit, 'hashed file exceeds size limit')
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(descriptor, 1_048_576)
            if not chunk:
                break
            total += len(chunk)
            require(total <= limit, 'hashed file exceeds size limit')
            digest.update(chunk)
        require(total == info.st_size, 'hashed file changed or was truncated while reading')
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def sha256_file(path):
    return hash_regular(path, MAX_BINARY_BYTES)


def require_hash(path, expected, label, limit=MAX_BINARY_BYTES):
    actual = hash_regular(path, limit)
    require(actual == expected, label + ' SHA-256 differs')
    return actual


def require_new_output(path):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'output already exists')
    return path


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probes', 'sample'))
    parser.add_argument('binary', type=Path)
    parser.add_argument('export', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-weights-sha256', required=True)
    parser.add_argument('--expected-training-data-sha256', required=True)
    parser.add_argument('--expected-training-manifest-sha256', required=True)
    parser.add_argument('--expected-binary-sha256', default=DEFAULT_BINARY_SHA256)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    return parser


def validate_digest(value, label):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
            label + ' must be a lowercase SHA-256 digest')


def fixed_input(mode):
    if mode == 'probes':
        return PROBES_PATH, PROBES_SHA256, MAX_PROBE_BYTES
    return SAMPLE_PATH, SAMPLE_SHA256, MAX_SAMPLE_BYTES


def validate_probes(data):
    records = parse_json(data)
    require(isinstance(records, list) and len(records) == 4, 'authored probes must contain four records')
    expected_ids = {'structured-state-base', 'changed-state', 'changed-criteria', 'option-order'}
    require({record.get('id') for record in records if isinstance(record, dict)} == expected_ids,
            'authored probe IDs differ')
    for record in records:
        require(isinstance(record, dict) and set(record) == {'id', 'input', 'expected'},
                'invalid authored probe record')
        require(set(record['expected']) == {'choice', 'score', 'yes_no'}, 'invalid probe expected answers')
        source = record['input']
        require(isinstance(source, dict) and set(source) == {'request', 'controls'},
                'invalid authored probe input')
        request = source['request']
        require(isinstance(request, dict) and type(request.get('version')) is int and request.get('version') == 1 and
                isinstance(request.get('state'), dict) and isinstance(request.get('questions'), dict) and
                set(request.get('questions', {})) == {'choice', 'score', 'yes_no'},
                'invalid authored probe request')
        require(all(isinstance(request['questions'][mode], dict) and
                    request['questions'][mode].get('type') == mode
                    for mode in ('choice', 'score', 'yes_no')),
                'authored probe question modes differ')
        controls = source['controls']
        require(isinstance(controls, dict) and set(controls) == {'choice', 'score', 'yes_no'},
                'invalid authored probe controls')
        for control in controls.values():
            require(isinstance(control, dict) and set(control) == {'minimum_top_probability', 'minimum_margin'} and
                    all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                        for value in control.values()), 'invalid authored probe threshold')
    return records


def parse_jsonl(data):
    text = data.decode('utf-8')
    lines = text.split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    require(bool(lines), 'sample dataset is empty')
    return [parse_json(line) for line in lines]


def validate_sample(data):
    cases = parse_jsonl(data)
    require(len(cases) == 96, 'sample dataset must contain 96 cases')
    require(all(isinstance(case, dict) and case.get('split') == 'development' for case in cases),
            'sample dataset must contain development rows only')
    require(len({case.get('id') for case in cases}) == 96, 'sample case IDs must be unique')
    for case in cases:
        request = case.get('request')
        targets = case.get('targets')
        require(isinstance(request, dict) and isinstance(request.get('questions'), dict) and
                len(request['questions']) == 1 and isinstance(targets, dict) and
                set(targets) == set(request['questions']),
                'sample records must contain one question and its target')
        question = next(iter(request['questions'].values()))
        require(isinstance(question, dict) and question.get('type') in ('choice', 'score', 'yes_no'),
                'sample question type is invalid')
    counts = Counter(next(iter(case['request']['questions'].values()))['type'] for case in cases)
    require(counts == {'choice': 32, 'score': 32, 'yes_no': 32},
            'sample dataset must contain 32 questions per decision mode')
    return cases


def check_identity(identity, args, training_manifest_raw):
    manifest = model_assets.load_manifest()
    require(args.model in manifest['models'], 'model is not pinned')
    pin = manifest['models'][args.model]
    require(isinstance(identity, dict), 'trained identity must be a JSON object')
    require(identity.get('base_model') == args.model and
            identity.get('base_revision') == pin['revision'] and
            identity.get('base_weights_sha256') == model_assets.weights_sha256(pin),
            'trained base identity differs from pinned model')
    require(identity.get('weights_sha256') == args.expected_weights_sha256,
            'trained weights identity differs from expected digest')
    require(identity.get('data_sha256') == args.expected_training_data_sha256,
            'trained data identity differs from expected digest')
    manifest_digest = hashlib.sha256(training_manifest_raw).hexdigest()
    require(identity.get('training_manifest_sha256') == args.expected_training_manifest_sha256 == manifest_digest,
            'training manifest identity differs from expected digest')
    require(identity.get('quality_accepted') is False, 'trained export must remain quality-unaccepted')
    require(identity.get('adapter') == EXPECTED_ADAPTER, 'trained adapter must be rank 8 alpha 16 q_proj/v_proj')
    record = parse_json(training_manifest_raw)
    require(isinstance(record, dict) and record.get('format') == 'tack-lora-training-v1' and
            record.get('base_model') == args.model and
            record.get('base_revision') == pin['revision'] and
            record.get('base_weights_sha256') == model_assets.weights_sha256(pin) and
            record.get('data_sha256') == args.expected_training_data_sha256 and
            record.get('quality_accepted') is False and
            record.get('adapter') == EXPECTED_ADAPTER,
            'training manifest does not match frozen training identity')
    return identity


CANONICAL_ROOT = Path('/Users/rajum/Development/Org/MindpoolLabs/Opensource/tack')


def sandbox_profile():
    roots = tuple(dict.fromkeys((CANONICAL_ROOT, WORKTREE_ROOT, ROOT)))
    denies = ' '.join(f'(deny file-read* (subpath "{root}/data/{relative}"))'
                      for root in roots
                      for relative in ('evaluation/fresh-v1', 'fits'))
    return f'(version 1) (allow default) (deny network*) {denies}'


def native_env():
    env = dict(os.environ)
    env.update(TACK_DEVICE='metal', RAYON_NUM_THREADS='4', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TOKENIZERS_PARALLELISM='false')
    return env


class NativeCommandError(ValueError):
    pass


def _save_native_capture(capture_dir, capture_name, stdout, stderr, status):
    capture_dir = Path(capture_dir)
    (capture_dir / (capture_name + '.stdout')).write_bytes(stdout)
    (capture_dir / (capture_name + '.stderr')).write_bytes(stderr)
    (capture_dir / (capture_name + '.status.json')).write_text(
        json.dumps(status, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def run_native(binary, *arguments, timeout=900, capture_dir, capture_name):
    """Run one sandboxed command and save bounded evidence before returning or raising."""
    command = ['/usr/bin/sandbox-exec', '-p', sandbox_profile(), str(Path(binary).resolve()),
               *map(str, arguments)]
    captured = {'stdout': bytearray(), 'stderr': bytearray()}
    totals = {'stdout': 0, 'stderr': 0}
    process = None
    selector = None
    timed_out = False
    failure = None
    returncode = None
    try:
        process = subprocess.Popen(command, cwd='/private/tmp', env=native_env(),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   bufsize=0, start_new_session=True)
        selector = selectors.DefaultSelector()
        for name, stream in (('stdout', process.stdout), ('stderr', process.stderr)):
            selector.register(stream, selectors.EVENT_READ, name)
        deadline = time.monotonic() + timeout
        drain_deadline = None
        while selector.get_map() or process.poll() is None:
            now = time.monotonic()
            if not timed_out and now >= deadline:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (AttributeError, OSError):
                    process.kill()
                drain_deadline = now + 2
            if timed_out and drain_deadline is not None and now >= drain_deadline:
                for key in list(selector.get_map().values()):
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                break
            wait = 0.05 if timed_out else max(0, min(0.1, deadline - now))
            for key, _ in selector.select(wait):
                name = key.data
                try:
                    chunk = os.read(key.fileobj.fileno(), 65_536)
                except OSError as error:
                    failure = failure or str(error)
                    chunk = b''
                if not chunk:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                totals[name] += len(chunk)
                room = max(0, MAX_NATIVE_OUTPUT - len(captured[name]))
                if room:
                    captured[name].extend(chunk[:room])
        returncode = process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        timed_out = True
        failure = failure or 'process did not exit after timeout termination'
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (AttributeError, OSError):
                process.kill()
            try:
                returncode = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                returncode = process.poll()
    except (OSError, ValueError) as error:
        failure = str(error)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (AttributeError, OSError):
                process.kill()
            try:
                returncode = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                returncode = process.poll()
        else:
            returncode = process.poll() if process is not None else None
    finally:
        if selector is not None:
            selector.close()
        if process is not None:
            for stream in (process.stdout, process.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
        stdout = bytes(captured['stdout'])
        stderr = bytes(captured['stderr'])
        overflow = any(totals[name] > MAX_NATIVE_OUTPUT for name in totals)
        status = {'command': command, 'returncode': returncode, 'timed_out': timed_out,
                  'stdout_bytes': totals['stdout'], 'stderr_bytes': totals['stderr'],
                  'stdout_truncated': totals['stdout'] > len(stdout),
                  'stderr_truncated': totals['stderr'] > len(stderr),
                  'overflow': overflow, 'failure': failure}
        _save_native_capture(capture_dir, capture_name, stdout, stderr, status)
    result = subprocess.CompletedProcess(command, returncode, stdout, stderr)
    result.capture_status = status
    if timed_out:
        raise NativeCommandError(f'native command timed out; evidence saved as {capture_name}')
    if failure:
        raise NativeCommandError(f'native command failed to start or capture; evidence saved as {capture_name}: {failure}')
    return result


def require_native_success(result):
    status = result.capture_status
    if status['overflow']:
        raise NativeCommandError('native output exceeded capture limit; bounded evidence was saved')
    require(result.returncode == 0,
            f"native command exit code {result.returncode}: {result.stderr.decode('utf-8', errors='replace')}")
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')) + '\n', encoding='utf-8')


def require_matching_report(recomputed, scored):
    left = {key: value for key, value in recomputed.items() if key != 'input_sha256'}
    right = {key: value for key, value in scored.items() if key != 'input_sha256'}
    require(json.dumps(left, sort_keys=True, allow_nan=False) ==
            json.dumps(right, sort_keys=True, allow_nan=False),
            'native evaluation report differs from scoring report')


def probe_gate(results, first, last):
    correct = sum(row['correct'] for row in results)
    require(set(first) == set(last), 'first and last choice labels differ')
    tv = sum(abs(first[label] - last[label]) for label in first) / 2
    same_top = results[0]['selected']['choice'] == results[-1]['selected']['choice']
    return {'correct': correct, 'questions': 12, 'choice_order_tv': tv,
            'same_choice_top_label': same_top,
            'passed': correct == 12 and tv <= 0.02 and same_top}


def selected_label(decision):
    status = decision.get('status')
    if not isinstance(status, dict):
        raise ValueError('decision status must be an object')
    return status.get('label') if status.get('status') == 'selected' else None


def validate_decision_output(value, trained):
    require(value.get('device') == 'metal' and value.get('precision') == 'f32' and
            value.get('calibrated') is False and value.get('weights_sha256') == trained['weights_sha256'] and
            value.get('prepared', {}).get('trained') == trained,
            'decision runtime or trained identity differs')
    require(set(value.get('decisions', {})) == {'choice', 'score', 'yes_no'},
            'decision modes differ')
    for decision in value['decisions'].values():
        probabilities = decision.get('probabilities')
        require(isinstance(probabilities, dict) and len(probabilities) >= 2 and
                all(type(probability) in (int, float) and math.isfinite(probability) and
                    0 <= probability <= 1 for probability in probabilities.values()),
                'decision probabilities must be finite and bounded')
        require(abs(sum(probabilities.values()) - 1) <= 1e-10,
                'decision probabilities must sum to one')


def sample_gate(cases, predictions):
    require(len(cases) == 96 and len(predictions) == 96, 'sample gate needs 96 ordered records')
    require([prediction.get('case_id') for prediction in predictions] == [case['id'] for case in cases],
            'prediction case IDs or order differ from development selection')
    correct = Counter()
    totals = Counter()
    ties = Counter()
    for case, prediction in zip(cases, predictions):
        questions = case['request']['questions']
        targets = case['targets']
        require(set(prediction.get('answers', {})) == set(questions), 'prediction question IDs differ')
        for qid, question in questions.items():
            kind = question['type']
            answer = prediction['answers'][qid]
            probabilities = answer.get('probabilities')
            gold = targets[qid]
            require(answer.get('abstained') is False, 'sample predictions must not abstain')
            require(isinstance(probabilities, dict) and set(probabilities) == set(gold),
                    'prediction labels differ from target labels')
            require(all(type(probability) in (int, float) and math.isfinite(probability) and
                        0 <= probability <= 1 for probability in probabilities.values()) and
                    abs(sum(probabilities.values()) - 1) <= 1e-10,
                    'sample probabilities must be finite valid distributions')
            maximum = max(probabilities.values())
            top = [label for label, probability in probabilities.items() if probability == maximum]
            ties[kind] += int(len(top) != 1)
            totals[kind] += 1
            correct[kind] += int(len(top) == 1 and gold[top[0]] == 1)
    require(totals == {'choice': 32, 'score': 32, 'yes_no': 32},
            'sample predictions must contain 32 questions per mode')
    passed = all(correct[mode] >= 30 for mode in ('choice', 'score', 'yes_no'))
    return {'correct_unique_top': dict(correct), 'ties': dict(ties), 'totals': dict(totals),
            'passed': passed}


def run(args):
    validate_digest(args.expected_weights_sha256, 'expected weights SHA-256')
    validate_digest(args.expected_training_data_sha256, 'expected training data SHA-256')
    validate_digest(args.expected_training_manifest_sha256, 'expected training manifest SHA-256')
    validate_digest(args.expected_binary_sha256, 'expected binary SHA-256')
    require_new_output(args.output)
    require(args.binary.is_file() and not args.binary.is_symlink() and os.access(args.binary, os.X_OK),
            'native binary is missing, linked, or not executable')
    require_hash(args.binary, args.expected_binary_sha256, 'binary')
    input_path, input_digest, input_limit = fixed_input(args.mode)
    raw_input = read_regular(input_path, input_limit)
    require(hashlib.sha256(raw_input).hexdigest() == input_digest, 'fixed development input SHA-256 differs')
    validated = validate_probes(raw_input) if args.mode == 'probes' else validate_sample(raw_input)
    export_manifest = args.export / 'training.json'
    raw_manifest = read_regular(export_manifest, MAX_EXPORT_MANIFEST_BYTES)
    require(hashlib.sha256(raw_manifest).hexdigest() == args.expected_training_manifest_sha256,
            'training manifest SHA-256 differs')

    with tempfile.TemporaryDirectory(prefix='tack-caller-development-') as directory:
        snapshot_dir = Path(directory)
        input_snapshot = snapshot_dir / ('probes.json' if args.mode == 'probes' else 'sample.jsonl')
        input_snapshot.write_bytes(raw_input)
        output = args.output
        output.mkdir(parents=True, exist_ok=False)

        def native(name, *command, timeout=900):
            result = run_native(args.binary, *command, timeout=timeout,
                                capture_dir=output, capture_name=name)
            return require_native_success(result)

        if args.mode == 'sample':
            validation = parse_json(native('validate', 'validate', input_snapshot, timeout=30).stdout)
            require(validation.get('splits') == {'development': 96},
                    'native sample validation did not confirm 96 development cases only')
        identity_result = native('verify-trained', 'verify-trained', args.export, timeout=300)
        identity = check_identity(parse_json(identity_result.stdout), args, raw_manifest)
        require_hash(args.binary, args.expected_binary_sha256, 'binary')
        require_hash(input_path, input_digest, 'fixed input', input_limit)
        require_hash(export_manifest, args.expected_training_manifest_sha256, 'training manifest', MAX_EXPORT_MANIFEST_BYTES)

        started = time.monotonic()
        if args.mode == 'probes':
            results = []
            choice_distributions = []
            for index, probe in enumerate(validated):
                source = snapshot_dir / f'{index}-input.json'
                source.write_text(json.dumps(probe['input'], ensure_ascii=False, allow_nan=False,
                                             separators=(',', ':')), encoding='utf-8')
                result = native(f'decide-{index}', 'decide-trained', args.export, source)
                value = parse_json(result.stdout)
                validate_decision_output(value, identity)
                selected = {name: selected_label(decision) for name, decision in value['decisions'].items()}
                correct = sum(selected[name] == expected for name, expected in probe['expected'].items())
                results.append({'id': probe['id'], 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                                'prediction_sha256': hashlib.sha256(result.stdout).hexdigest(),
                                'expected': probe['expected'], 'selected': selected,
                                'correct': correct, 'decisions': value['decisions']})
                choice_distributions.append(value['decisions']['choice']['probabilities'])
                require_hash(args.binary, args.expected_binary_sha256, 'binary')
                require_hash(input_path, input_digest, 'fixed input', input_limit)
                require_hash(export_manifest, args.expected_training_manifest_sha256, 'training manifest', MAX_EXPORT_MANIFEST_BYTES)
            gate = probe_gate(results, choice_distributions[0], choice_distributions[-1])
            report = {'format': 'tack-authored-caller-probes-v1', 'model': args.model,
                      'trained': identity, 'weights_sha256': identity['weights_sha256'],
                      **gate, 'calibrated': False, 'network_denied': True,
                      'elapsed_seconds': time.monotonic() - started, 'results': results}
        else:
            cases = validated
            score_result = native('score-development-trained', 'score-development-trained', args.export,
                                  input_snapshot, timeout=1800)
            require_hash(args.binary, args.expected_binary_sha256, 'binary')
            require_hash(input_path, input_digest, 'fixed input', input_limit)
            require_hash(export_manifest, args.expected_training_manifest_sha256, 'training manifest', MAX_EXPORT_MANIFEST_BYTES)
            scored = parse_json(score_result.stdout)
            require(scored.get('model') == args.model and scored.get('revision') == identity['base_revision'] and
                    scored.get('weights_sha256') == identity['weights_sha256'] and scored.get('trained') == identity and
                    scored.get('device') == 'metal' and scored.get('cpu_backend') == 'metal' and
                    scored.get('precision') == 'f32' and scored.get('calibrated') is False and
                    scored.get('prefix_cache_reused') is True,
                    'sample scoring runtime or trained identity differs')
            predictions = scored.get('predictions')
            gate = sample_gate(cases, predictions)
            prediction_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'),
                                                  allow_nan=False) + '\n' for row in predictions).encode()
            prediction_path = snapshot_dir / 'predictions.jsonl'
            prediction_path.write_bytes(prediction_bytes)
            evaluation_result = native('evaluate', 'evaluate', input_snapshot, prediction_path, timeout=60)
            require_hash(args.binary, args.expected_binary_sha256, 'binary')
            require_hash(input_path, input_digest, 'fixed input', input_limit)
            require_hash(export_manifest, args.expected_training_manifest_sha256, 'training manifest', MAX_EXPORT_MANIFEST_BYTES)
            recomputed = parse_json(evaluation_result.stdout)
            require_matching_report(recomputed, scored['report'])
            require(recomputed.get('input_sha256') == {
                'data': input_digest, 'predictions': hashlib.sha256(prediction_bytes).hexdigest()},
                'native evaluation input digests differ')
            require(scored['report'].get('input_sha256') == {'data': input_digest, 'predictions': None},
                    'native scoring data digest differs')
            (output / 'predictions.jsonl').write_bytes(prediction_bytes)
            report = {'format': 'tack-caller-development-sample-v1', 'model': args.model,
                      'trained': identity, 'weights_sha256': identity['weights_sha256'],
                      'binary_sha256': args.expected_binary_sha256, 'source_data_sha256': input_digest,
                      'scoring_output_sha256': hashlib.sha256(score_result.stdout).hexdigest(),
                      'prediction_bytes_sha256': hashlib.sha256(prediction_bytes).hexdigest(),
                      'digests': recomputed['digests'], 'input_sha256': recomputed['input_sha256'],
                      'groups': recomputed['groups'], 'diagnostics': recomputed['diagnostics'],
                      **gate, 'elapsed_seconds': time.monotonic() - started,
                      'network_denied': True, 'score_exit': 0, 'evaluate_exit': 0}

        require_hash(args.binary, args.expected_binary_sha256, 'binary')
        require_hash(input_path, input_digest, 'fixed input', input_limit)
        require_hash(export_manifest, args.expected_training_manifest_sha256, 'training manifest', MAX_EXPORT_MANIFEST_BYTES)
        write_json(output / 'summary.json', report)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True))
        return 0 if gate['passed'] else 2


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ValueError, KeyError, TypeError, OSError, RecursionError,
            subprocess.SubprocessError, UnicodeError) as error:
        print('caller development check failed: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

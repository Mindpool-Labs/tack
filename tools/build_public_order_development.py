"""Build a read-only development-only public option-order measurement set."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


INPUT = Path('/private/tmp/tack-public20-joint-eval-20261017-01/development-1583.jsonl')
INPUT_SHA256 = 'd3c7b737e2c0fd49d673160028b7313e4cd07c19618bdd5bf9b9f6c179c076b7'
SEED = 'tack-public-order-development-v1'
MAX_INPUT_BYTES = 134_217_728
MAX_BINARY_BYTES = 1_073_741_824


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON object key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('invalid JSON number: ' + value)


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def read_regular(path, limit):
    flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) |
             getattr(os, 'O_NONBLOCK', 0))
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('input must be a bounded regular file')
        chunks, size = [], 0
        while True:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > limit:
                raise ValueError('input exceeds byte limit')
        return b''.join(chunks)
    finally:
        os.close(fd)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _records(raw):
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError('input exceeds byte limit')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as error:
        raise ValueError('input is not UTF-8') from error
    lines = text.splitlines()
    if not lines:
        raise ValueError('input has no records')
    records = [strict_json(line) for line in lines]
    if any(not isinstance(row, dict) for row in records):
        raise ValueError('each input line must be a JSON object')
    if any(row.get('split') != 'development' for row in records):
        raise ValueError('input must contain development records only')
    return records


def canonical_jsonl(cases):
    return ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False) + '\n'
                   for case in cases).encode('utf-8')


def _base_rank(case_id):
    return hashlib.sha256((SEED + '\0' + case_id).encode('utf-8')).hexdigest()


def select_bases(records, category_count=77):
    ids = [row.get('id') for row in records]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError('development case IDs must be unique nonempty strings')
    by_category = {}
    shared_options = None
    shared_source = None
    for row in records:
        source = row.get('source')
        if not isinstance(source, dict) or (source.get('kind'), source.get('dataset')) != ('public', 'banking77'):
            continue
        request = row.get('request')
        if not isinstance(request, dict) or request.get('version') != 1 or set(request.get('questions', {})) != {'decision'}:
            raise ValueError('public choice cases need one decision question')
        question = request['questions']['decision']
        if question.get('type') != 'choice' or row.get('diagnostic') is not None:
            raise ValueError('public base cases must be nondiagnostic choices')
        options = question.get('options')
        if not isinstance(options, list) or len(options) != category_count:
            raise ValueError('public choice cases must share the expected category options')
        if any(not isinstance(option, dict) or set(option) != {'id', 'description'} or
               not all(isinstance(option.get(key), str) and option[key] for key in ('id', 'description'))
               for option in options):
            raise ValueError('invalid public choice option')
        option_map = {option['id']: option['description'] for option in options}
        if len(option_map) != category_count:
            raise ValueError('public option IDs must be unique')
        if shared_options is None:
            shared_options = option_map
            shared_source = source
        elif option_map != shared_options or source != shared_source:
            raise ValueError('public choice options and source must be shared')
        targets = row.get('targets', {}).get('decision')
        if (not isinstance(targets, dict) or set(targets) != set(option_map) or
                any(type(value) not in (int, float) or value not in (0, 1) for value in targets.values()) or
                sum(targets.values()) != 1):
            raise ValueError('public choice target must be one-hot over the shared options')
        category = next(label for label, value in targets.items() if value == 1)
        if not isinstance(row.get('family'), str) or not isinstance(request.get('state'), str):
            raise ValueError('invalid public case family or state')
        by_category.setdefault(category, []).append(row)
    if shared_options is None or len(by_category) != category_count or set(by_category) != set(shared_options):
        raise ValueError('expected one public development category for every option')
    bases = {}
    for category, choices in by_category.items():
        bases[category] = min(choices, key=lambda row: (_base_rank(row['id']), row['id']))
    return bases


def _variant(base, kind, options):
    question = base['request']['questions']['decision']
    clone = json.loads(json.dumps(base, ensure_ascii=False, allow_nan=False))
    clone['id'] = 'public-order-development:' + kind + ':' + hashlib.sha256(
        base['id'].encode('utf-8')).hexdigest()[:24]
    clone['request']['questions']['decision']['options'] = options
    clone['diagnostic'] = {'kind': 'option_order', 'base_case_id': base['id'],
                           'question_id': 'decision'}
    return clone


def compose(records, category_count=77):
    bases = select_bases(records, category_count)
    cases = []
    provenance = {}
    for category, base in sorted(bases.items()):
        options = base['request']['questions']['decision']['options']
        width = len(options)
        reverse = list(reversed(options))
        rotate = options[width // 2:] + options[:width // 2]
        cases.append(base)
        cases.extend((_variant(base, 'reverse', reverse), _variant(base, 'left-rotate-half', rotate)))
        provenance[category] = {'base_case_id': base['id'], 'base_sha256': digest(canonical_jsonl([base]))}
    if len({case['id'] for case in cases}) != len(cases):
        raise ValueError('generated case IDs are not unique')
    return cases, provenance


def _native_validate(binary, path):
    result = subprocess.run([str(binary.resolve()), 'validate', str(path)],
                            capture_output=True, text=True, timeout=120)
    return result.returncode, result.stderr


def build_pool(raw, *, expected_input_sha256=INPUT_SHA256, binary=None,
               binary_bytes=None, validate_native=None, category_count=77):
    input_sha = digest(raw)
    if input_sha != expected_input_sha256:
        raise ValueError('input SHA-256 mismatch')
    records = _records(raw)
    cases, bases = compose(records, category_count)
    data = canonical_jsonl(cases)
    binary_sha = None
    if binary is not None:
        before = read_regular(binary, MAX_BINARY_BYTES)
        binary_sha = digest(before)
        with tempfile.TemporaryDirectory(prefix='tack-public-order-dev-') as temporary:
            path = Path(temporary) / 'development.jsonl'
            path.write_bytes(data)
            code, stderr = _native_validate(binary, path) if validate_native is None else validate_native(path)
            if code != 0:
                raise ValueError('native development validation failed: ' + str(stderr))
        if digest(read_regular(binary, MAX_BINARY_BYTES)) != binary_sha:
            raise ValueError('native binary changed during validation')
    elif validate_native is not None:
        with tempfile.TemporaryDirectory(prefix='tack-public-order-dev-') as temporary:
            path = Path(temporary) / 'development.jsonl'
            path.write_bytes(data)
            code, stderr = validate_native(path)
            if code != 0:
                raise ValueError('native development validation failed: ' + str(stderr))
        binary_sha = digest(binary_bytes or b'')
    else:
        raise ValueError('native binary is required')
    return {'cases': cases, 'canonical_bytes': data,
            'manifest': {'format': 'tack-public-order-development-v1',
                'input_sha256': input_sha, 'generator_sha256': digest(read_regular(Path(__file__), MAX_INPUT_BYTES)),
                'test_sha256': digest(read_regular(Path(__file__).parent / 'tests/test_public_order_development.py', MAX_INPUT_BYTES)),
                'binary_sha256': binary_sha, 'seed': SEED,
                'ranking': 'sha256(seed + NUL + base_case_id), ascending, case_id tie-break',
                'variants': ['reverse', 'left-rotate-half'], 'base_groups': bases,
                'base_count': len(bases), 'variant_count': 2 * len(bases), 'record_count': len(cases),
                'quality_accepted': False, 'training_permitted': False, 'accepted': False,
                'limitations': 'Development-only deterministic option-order measurement set; no outcome data used.'}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_regular(args.input, MAX_INPUT_BYTES)
        result = build_pool(raw, binary=args.binary)
        print(json.dumps({'counts': {'base': result['manifest']['base_count'],
                                     'variants': result['manifest']['variant_count'],
                                     'records': result['manifest']['record_count']},
                          'input_sha256': result['manifest']['input_sha256'],
                          'cases_sha256': digest(result['canonical_bytes']),
                          'binary_sha256': result['manifest']['binary_sha256']}, sort_keys=True))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print('public development order build failed: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

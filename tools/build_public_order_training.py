"""Build a train-only public option-order derivative of the admitted pool."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


ROOT = Path('/Users/rajum/Development/Org/MindpoolLabs/Opensource/tack')
INPUT = ROOT / 'data/evaluation/fresh-v1/cases.jsonl'
ADMISSION = ROOT / 'data/evaluation/fresh-v1/admission-manifest.json'
INPUT_SHA256 = 'd480ebb47c65a0337e369c519c8b3f3b3de8b9313b109d2342be871948e6f649'
ADMISSION_SHA256 = '0555eacf4d4116c7ae1ce30285a1186a177a8c90299bb3397d59252539869ee9'
SEED = 'tack-public-choice-order-training-v1'
SPLITS = ('train', 'development', 'calibration', 'test')
COUNTS = {'train': 3275, 'development': 1583, 'calibration': 783, 'test': 784}
PUBLIC_TRAIN_COUNT = 2147
MAX_BYTES = 512 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique_object(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError('duplicate JSON object key')
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError('invalid JSON number: ' + value)


def _finite_float(value):
    number = float(value)
    require(math.isfinite(number), 'JSON number is not finite')
    return number


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
                      parse_float=_finite_float)


def read_regular(path, limit=MAX_BYTES):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
                'input must be a bounded regular file')
        chunks, size = [], 0
        while True:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            require(size <= limit, 'input exceeds byte limit')
        require(size == info.st_size, 'file changed or exceeded byte limit')
        return b''.join(chunks)
    finally:
        os.close(fd)


def _parse_records(raw):
    require(raw and raw.endswith(b'\n'), 'dataset must be nonempty and end with newline')
    records = []
    for line in raw.splitlines(keepends=True):
        require(line.endswith(b'\n') and line[:-1], 'dataset contains a blank or unterminated line')
        record = strict_json(line[:-1])
        require(isinstance(record, dict), 'each dataset line must be an object')
        records.append(record)
    return records


def _verify_input_pins(data_raw, manifest_raw, expected_data_sha256, expected_manifest_sha256):
    require(digest(manifest_raw) == expected_manifest_sha256, 'admission manifest SHA-256 mismatch')
    manifest = strict_json(manifest_raw)
    require(isinstance(manifest, dict) and manifest.get('format') == 'tack-fresh-four-split-pool-v1',
            'unexpected admission manifest format')
    data_sha = digest(data_raw)
    require(data_sha == expected_data_sha256, 'dataset SHA-256 mismatch')
    artifact = manifest.get('artifacts', {}).get('cases.jsonl', {})
    require(manifest.get('dataset_sha256') == data_sha and artifact.get('sha256') == data_sha and
            artifact.get('size_bytes') == len(data_raw), 'admission manifest dataset pin mismatch')
    return manifest


def _public_training(record):
    source = record.get('source')
    return (record.get('split') == 'train' and isinstance(source, dict) and
            (source.get('kind'), source.get('dataset')) == ('public', 'banking77'))


def _option_order(case_id, options):
    ranked = sorted(options, key=lambda option: (
        hashlib.sha256((SEED + '\0' + case_id + '\0' + option['id']).encode('utf-8')).hexdigest(),
        option['id']))
    if ranked == options:
        ranked = ranked[1:] + ranked[:1]
    return ranked


def _check_public_case(record, source, shared_options):
    require(record.get('split') == 'train', 'public BANKING77 records must be in training')
    request = record.get('request')
    require(isinstance(request, dict) and request.get('version') == 1 and
            set(request.get('questions', {})) == {'decision'}, 'public training case must have one decision question')
    question = request['questions']['decision']
    require(question.get('type') == 'choice' and isinstance(question.get('options'), list),
            'public training question must be a choice')
    options = question['options']
    require(len(options) >= 2 and all(isinstance(option, dict) and set(option) == {'id', 'description'} and
            isinstance(option.get('id'), str) and option['id'] and
            isinstance(option.get('description'), str) and option['description'] for option in options),
            'invalid public choice options')
    mapping = {option['id']: option['description'] for option in options}
    require(len(mapping) == len(options), 'public option IDs must be unique')
    if source is None:
        source = record['source']
    else:
        require(record['source'] == source, 'public training source changed across records')
    if shared_options is None:
        shared_options = mapping
    else:
        require(mapping == shared_options, 'public training option definitions differ')
    targets = record.get('targets', {}).get('decision')
    require(isinstance(targets, dict) and set(targets) == set(mapping) and
            all(type(value) in (int, float) and value in (0, 1) for value in targets.values()) and
            sum(targets.values()) == 1, 'public training target must be one-hot over all options')
    require(isinstance(record.get('id'), str) and record['id'] and
            isinstance(record.get('family'), str) and record['family'],
            'public training case needs a stable ID and family')
    return source, shared_options, options


def _encode_record(record):
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode('utf-8')


def _without_options(record):
    result = json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False))
    del result['request']['questions']['decision']['options']
    return result


def derive(data_raw, manifest_raw, *, expected_data_sha256=INPUT_SHA256,
           expected_manifest_sha256=ADMISSION_SHA256, expected_counts=COUNTS,
           expected_public_train_count=PUBLIC_TRAIN_COUNT):
    admission = _verify_input_pins(data_raw, manifest_raw, expected_data_sha256,
                                   expected_manifest_sha256)
    require(admission.get('counts') == expected_counts, 'admission split counts mismatch')
    artifact = admission['artifacts']['cases.jsonl']
    require(artifact.get('case_count') == sum(expected_counts.values()),
            'admission artifact record count mismatch')
    records = _parse_records(data_raw)
    case_ids = [record.get('id') for record in records]
    require(all(isinstance(value, str) and value for value in case_ids) and
            len(set(case_ids)) == len(case_ids), 'dataset contains duplicate or invalid case IDs')
    counts = {split: 0 for split in SPLITS}
    for record in records:
        split = record.get('split')
        require(split in counts, 'dataset contains an unknown split')
        counts[split] += 1
    require(counts == expected_counts and len(records) == sum(expected_counts.values()),
            'dataset split counts mismatch')

    raw_lines = data_raw.splitlines(keepends=True)
    output_lines = []
    public_source = shared_options = None
    changed = 0
    split_before = {split: hashlib.sha256() for split in SPLITS}
    split_after = {split: hashlib.sha256() for split in SPLITS}
    checked_cases = []
    for record, raw_line in zip(records, raw_lines):
        split = record['split']
        split_before[split].update(raw_line)
        if _public_training(record):
            public_source, shared_options, options = _check_public_case(
                record, public_source, shared_options)
            reordered = _option_order(record['id'], options)
            if reordered != options:
                mutated = json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False))
                mutated['request']['questions']['decision']['options'] = reordered
                require(_without_options(record) == _without_options(mutated) and
                        sorted(record['request']['questions']['decision']['options'], key=lambda x: x['id']) ==
                        sorted(mutated['request']['questions']['decision']['options'], key=lambda x: x['id']),
                        'public training mutation changed data beyond option order')
                output_line = _encode_record(mutated)
                changed += 1
                checked_cases.append((record, mutated))
            else:
                output_line = raw_line
        else:
            output_line = raw_line
        output_lines.append(output_line)
        split_after[split].update(output_line)
    require(changed == expected_public_train_count,
            'public training option reorder count mismatch')
    output = b''.join(output_lines)
    split_sha_before = {split: state.hexdigest() for split, state in split_before.items()}
    split_sha_after = {split: state.hexdigest() for split, state in split_after.items()}
    require(all(split_sha_before[split] == split_sha_after[split]
                for split in ('development', 'calibration', 'test')),
            'reserved split bytes changed')
    require(digest(output) == digest(b''.join(output_lines)), 'derived bytes changed during assembly')
    return {'bytes': output, 'manifest': {
        'format': 'tack-public-order-training-v1', 'input_sha256': digest(data_raw),
        'admission_manifest_sha256': digest(manifest_raw),
        'generator_sha256': digest(read_regular(Path(__file__))),
        'test_sha256': digest(read_regular(Path(__file__).parent / 'tests/test_public_order_training.py')),
        'seed': SEED, 'permutation': 'sha256(seed + NUL + case_id + NUL + option_id), ascending; rotate one if identity',
        'input_counts': counts, 'output_counts': counts, 'counts': counts,
        'public_training_count': sum(_public_training(record) for record in records),
        'changed_public_training_cases': changed, 'unchanged_record_count': len(records) - changed,
        'split_raw_sha256_before': split_sha_before, 'split_raw_sha256_after': split_sha_after,
        'binary_sha256': None, 'native_validation_exit_code': None,
        'training_started': False, 'quality_accepted': False,
        'semantic_mutation_check': len(checked_cases) == changed and all(
            _without_options(before) == _without_options(after) and
            sorted(before['request']['questions']['decision']['options'], key=lambda x: x['id']) ==
            sorted(after['request']['questions']['decision']['options'], key=lambda x: x['id'])
            for before, after in checked_cases),
        'limitations': 'Train-only option order derivative. No records were added; no nontraining line bytes changed.'}}


def validate_native(binary, data, runner=subprocess.run):
    binary_raw = read_regular(binary, 2 * 1024 * 1024 * 1024)
    binary_sha = digest(binary_raw)
    with tempfile.TemporaryDirectory(prefix='tack-public-order-train-') as temporary:
        snapshot = Path(temporary) / 'evaluation.jsonl'
        snapshot.write_bytes(data)
        result = runner([str(Path(binary).resolve()), 'validate', str(snapshot)],
                        capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise ValueError('native validation failed: ' + str(result.stderr))
    require(digest(read_regular(binary, 2 * 1024 * 1024 * 1024)) == binary_sha,
            'native binary changed during validation')
    return binary_sha, result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--admission-manifest', type=Path, default=ADMISSION)
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        raw = read_regular(args.input)
        manifest_raw = read_regular(args.admission_manifest, 16 * 1024 * 1024)
        result = derive(raw, manifest_raw)
        binary_sha, code = validate_native(args.binary, result['bytes'])
        result['manifest']['binary_sha256'] = binary_sha
        result['manifest']['native_validation_exit_code'] = code
        print(json.dumps({'counts': result['manifest']['output_counts'],
                          'changed_public_training_cases': result['manifest']['changed_public_training_cases'],
                          'dataset_sha256': digest(result['bytes']), 'binary_sha256': binary_sha},
                         sort_keys=True))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print('public training order build failed: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

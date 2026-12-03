"""Append reviewed-rule training examples to a new dataset; preserve existing records."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import build_dataset
import check_development_admission as admission


def labels(key, count):
    return ['answer-' + hashlib.sha256(f'{key}/{slot}'.encode()).hexdigest()[:12] for slot in range(count)]


def training_cases():
    source = {'kind': 'synthetic', 'dataset': 'tack-synthetic-training-v1',
              'revision': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'license': 'Apache-2.0', 'url': 'local:tools/build_training_extension.py'}
    cases = []

    def add(key, family, state, question, selected):
        cases.append(build_dataset.make_case('training-extension:' + key, family, 'train', source, state, question, selected))

    topics = [
        ('Billing questions', ['Please explain this invoice.', 'Why was I charged twice?', 'I need help with a bill.', 'This payment amount looks wrong.']),
        ('Technical failures', ['The application keeps crashing.', 'The software stops responding.', 'An error prevents the program from opening.', 'The app fails when I start it.']),
        ('Account administration', ['Please close my account.', 'I want to cancel my user account.', 'Help me delete my account.', 'Remove my account from the service.']),
    ]
    for topic, (_, phrases) in enumerate(topics):
        for phrase_index, phrase in enumerate(phrases):
            key = f'route/{topic}/{phrase_index}'
            ids = labels(key, 3)
            options = [{'id': id, 'description': description} for id, (description, _) in zip(ids, topics)]
            for order, permutation in enumerate(itertools.permutations(options)):
                question = {'type': 'choice', 'instructions': 'Select the support category that best matches the request.',
                            'options': list(permutation)}
                add(f'{key}/{order}', 'training-extension-route', {'request': phrase}, question, ids[topic])

    # Negative, equality, and positive margins prevent an equality-only shortcut.
    for threshold in (8, 23, 61):
        for margin in (-7, -1, 0, 1, 9):
            amount = threshold + margin
            for wording, instruction in enumerate([
                f'Is the task eligible? Task size in units must be at least {threshold}.',
                f'Is the task eligible? The minimum task size is {threshold} units; equality is eligible.',
            ]):
                key = f'eligible/{threshold}/{margin}/{wording}'
                add(key, 'training-extension-eligibility', {'Task size in units': amount},
                    {'type': 'yes_no', 'instructions': instruction}, 'yes' if amount >= threshold else 'no')

    for low, high in ((10, 30), (20, 50), (40, 80)):
        for amount in (low - 7, low - 1, low, low + 1, (low + high) // 2, high - 1, high, high + 1, high + 9):
            for wording in range(2):
                key = f'score/{low}/{high}/{amount}/{wording}'
                ids = labels(key, 3)
                descriptions = [f'Load is less than {low} units.',
                                f'Load is at least {low} and less than {high} units.',
                                f'Load is at least {high} units.']
                levels = [{'id': id, 'description': description, 'value': float(value)}
                          for value, (id, description) in enumerate(zip(ids, descriptions))]
                instructions = ['Rate the load using only the supplied numeric scale definitions.',
                                'Match the load to exactly one range in this scale. Use that range\'s label.'][wording]
                selected = 0 if amount < low else (1 if amount < high else 2)
                add(key, 'training-extension-load', {'Load in units': amount},
                    {'type': 'score', 'instructions': instructions, 'levels': levels}, ids[selected])
    return cases


def validate(binary, path):
    result = subprocess.run([str(binary.resolve()), 'validate', str(path)], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('Rust dataset validation failed: ' + result.stderr)
    return json.loads(result.stdout)


def append_training_cases(binary, data, make_added, format_name, *, max_training_questions=None):
    if len(data) > admission.MAX_DATA_BYTES:
        raise ValueError('input exceeds 128 MiB')
    with tempfile.TemporaryDirectory(prefix='tack-training-extension-check-') as temporary:
        snapshot = Path(temporary) / 'cases.jsonl'
        snapshot.write_bytes(data)
        original = validate(binary, snapshot)
        if set(original['splits']) != {'train', 'development', 'calibration', 'test'}:
            raise ValueError('input must contain all four splits')
        existing = admission.parse_records(data)
        added = make_added(existing)
        if not added:
            raise ValueError('no new training cases')
        training_question_count = sum(
            len(case['request']['questions']) for case in existing if case['split'] == 'train') + sum(
            len(case['request']['questions']) for case in added)
        if max_training_questions is not None and training_question_count > max_training_questions:
            raise ValueError(f'training question count exceeds {max_training_questions}')
        tail = ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
                       for case in added).encode()
        combined = data + (b'' if data.endswith(b'\n') else b'\n') + tail
        if len(combined) > admission.MAX_DATA_BYTES:
            raise ValueError('combined dataset exceeds 128 MiB')
        snapshot.write_bytes(combined)
        summary = validate(binary, snapshot)
        # Verify the exact parsed prefix as well as the unchanged source byte prefix.
        records = admission.parse_records(combined)
        if records[:len(existing)] != existing or any(case['split'] != 'train' for case in records[len(existing):]):
            raise ValueError('extension changed existing records or added a non-training record')
        if any(summary['splits'][split] != original['splits'][split] for split in ('development', 'calibration', 'test')):
            raise ValueError('reserved split counts changed')
        return combined, {'format': format_name, 'input_sha256': hashlib.sha256(data).hexdigest(),
                          'sha256': hashlib.sha256(combined).hexdigest(), 'added_training_cases': len(added),
                          'added_modes': dict(Counter(case['request']['questions']['decision']['type'] for case in added)),
                          'splits': summary['splits'], 'source': added[0]['source']}


def extend(binary, data):
    return append_training_cases(binary, data, lambda _existing: training_cases(),
                                 'tack-training-extension-v1')


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Link a complete file on the same filesystem; never replace an existing path.
    with tempfile.TemporaryDirectory(prefix='.tack-training-publish-', dir=path.parent) as temporary:
        completed = Path(temporary) / 'complete.jsonl'
        completed.write_bytes(data)
        os.link(completed, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.dataset.open('rb') as source:
            data = source.read(admission.MAX_DATA_BYTES + 1)
        combined, summary = extend(args.binary, data)
        publish(args.output, combined)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print('training extension failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

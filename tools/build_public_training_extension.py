"""Append bounded, train-only BANKING77 examples to a new dataset."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import build_dataset
import build_training_extension as extension
import check_development_admission as admission


SOURCE = build_dataset.SOURCE
PER_CATEGORY_LIMIT = 20
MAX_ADDITIONS = 1540
CASE_ID_PREFIX = 'banking77-training-extension:'


def pinned_source(directory):
    for name, expected in SOURCE['files'].items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f'missing pinned source file: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'source checksum mismatch: {name}')


def read_categories(directory):
    categories = json.loads((directory / 'categories.json').read_text(encoding='utf-8'))
    if (not isinstance(categories, list) or not categories
            or any(not isinstance(category, str) or not category for category in categories)
            or len(set(categories)) != len(categories)):
        raise ValueError('invalid BANKING77 categories')
    return categories


def csv_reader(path):
    stream = path.open(newline='', encoding='utf-8')
    reader = csv.DictReader(stream)
    if reader.fieldnames != ['text', 'category']:
        stream.close()
        raise ValueError('unexpected BANKING77 CSV schema')
    return stream, reader


def public_training_cases(directory, existing_cases):
    """Select up to twenty new eligible train rows per label, without test labels."""
    pinned_source(directory)
    categories = read_categories(directory)
    existing_ids = {case['id'] for case in existing_cases}
    existing_families = {case['family'] for case in existing_cases}
    if any(case_id.startswith(CASE_ID_PREFIX) for case_id in existing_ids):
        raise ValueError('BANKING77 training extension already exists')

    heldout_hashes = set()
    stream, reader = csv_reader(directory / 'test.csv')
    with stream:
        for row in reader:
            text = row['text']
            if not text.strip():
                raise ValueError('invalid BANKING77 test record')
            heldout_hashes.add(build_dataset.digest(build_dataset.normalize(text)))

    by_category = defaultdict(dict)
    stream, reader = csv_reader(directory / 'train.csv')
    with stream:
        for row in reader:
            text, category = row['text'], row['category']
            if category not in categories or not text.strip():
                raise ValueError('invalid BANKING77 training record')
            normalized = build_dataset.normalize(text)
            group = build_dataset.digest(normalized)
            previous = by_category[category].get(group)
            if previous is not None and previous != text:
                # Same-label duplicate states are equivalent; retain one stable spelling.
                by_category[category][group] = min(previous, text)
            elif previous is None:
                by_category[category][group] = text

    # Detect contradictory labels for a normalized training state before filtering.
    labels_by_group = {}
    for category, rows in by_category.items():
        for group in rows:
            previous = labels_by_group.setdefault(group, category)
            if previous != category:
                raise ValueError('conflicting BANKING77 training labels for normalized state')

    source = {
        'kind': 'public', 'dataset': 'banking77', 'revision': SOURCE['revision'],
        'license': SOURCE['license'], 'url': SOURCE['repository'],
    }
    options = [{'id': label, 'description': label.replace('_', ' ')} for label in categories]
    question = {
        'type': 'choice',
        'instructions': "Select the banking intent that best matches the customer's request.",
        'options': options,
    }
    cases = []
    for category in categories:
        candidates = []
        for group, text in by_category.get(category, {}).items():
            identity = f'banking77:{group}'
            if (build_dataset.training_split(group) != 'train'
                    or group in heldout_hashes
                    or identity in existing_ids
                    or identity in existing_families):
                continue
            candidates.append((group, text))
        for group, text in sorted(candidates)[:PER_CATEGORY_LIMIT]:
            cases.append(build_dataset.make_case(
                CASE_ID_PREFIX + group, f'banking77:{group}', 'train', source,
                text, question, category,
            ))
    if len(cases) > MAX_ADDITIONS:
        raise ValueError('training additions exceed 1540 cases')
    return cases


def extend(binary, data, directory):
    def make_added(existing):
        cases = public_training_cases(directory, existing)
        if len(cases) > MAX_ADDITIONS:
            raise ValueError('training additions exceed 1540 cases')
        return cases

    return extension.append_training_cases(
        binary, data, make_added, 'tack-public-training-extension-v1',
        max_training_questions=2500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--banking77-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.dataset.open('rb') as source:
            data = source.read(admission.MAX_DATA_BYTES + 1)
        combined, summary = extend(args.binary, data, args.banking77_dir)
        extension.publish(args.output, combined)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, OSError, csv.Error, subprocess.SubprocessError) as error:
        print('public training extension failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

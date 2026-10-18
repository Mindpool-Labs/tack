#!/usr/bin/env python3
"""Build the frozen fresh BANKING77 allocation in memory; default CLI is read-only."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = Path('/Users/rajum/Development/Org/MindpoolLabs/Opensource/tack')
INVENTORY_SHA = 'bfeba08fe66b0c7d26c81a026f5fb10392a8b6ee3ffd7224cf9c217104519e7a'
RULES_SHA = '02cec2a1879709d668e04c00a39c8874deec30bf512d88ee812fe97f508375d8'
SOURCE_REVISION = '57ec275d8078af65b7731c2a98be812d844a6d6b'
MAX_BYTES = 128 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def strict_json(raw):
    return json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid JSON constant')))


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                        allow_nan=False) + '\n').encode('utf-8')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES,
                'not a bounded regular file: ' + str(path))
        raw = stream.read(MAX_BYTES + 1)
        require(len(raw) == info.st_size, 'file changed or exceeded bound: ' + str(path))
        return raw


def verify_source_manifest(raw, expected_sha, expected_revision=SOURCE_REVISION,
                           expected_license='CC-BY-4.0'):
    """Verify frozen manifest bytes before parsing or using any source pins."""
    require(digest(raw) == expected_sha, 'source manifest digest mismatch')
    manifest = strict_json(raw)
    require(isinstance(manifest, dict) and isinstance(manifest.get('banking77'), dict),
            'invalid source manifest')
    pin = manifest['banking77']
    require(pin.get('revision') == expected_revision and pin.get('license') == expected_license,
            'source revision or licence mismatch')
    return pin


def snapshot_source_files(source_dir, source_pin, read=read_regular):
    """Read each pinned source once, verify that byte snapshot, and return it."""
    snapshots = {}
    for name, expected in source_pin['files'].items():
        raw = read(Path(source_dir) / name)
        require(digest(raw) == expected, 'source file pin mismatch: ' + name)
        snapshots[name] = raw
    require({'categories.json', 'test.csv', 'train.csv', 'LICENSE'} <= set(snapshots),
            'incomplete pinned source files')
    return snapshots


def parse_source_snapshots(snapshots):
    """Parse only the already-verified byte snapshots."""
    categories = strict_json(snapshots['categories.json'])
    require(isinstance(categories, list), 'categories must be an ordered array')

    def read_csv(name):
        with io.StringIO(snapshots[name].decode('utf-8'), newline='') as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == ['text', 'category'], 'unexpected source CSV header')
            return list(reader)

    return categories, read_csv('test.csv'), [row['text'] for row in read_csv('train.csv')]


def strong(text):
    import unicodedata
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in
                           unicodedata.normalize('NFKC', text).casefold()).split())


def rank(seed, revision, component_id, indices):
    material = seed.encode() + b'\0' + revision.encode() + b'\0' + ','.join(map(str, sorted(indices))).encode()
    return hashlib.sha256(material).hexdigest(), int(component_id)


def allocate(rows, categories, revision=SOURCE_REVISION):
    """Return split-to-component lists; rows carry source indices and audited facts."""
    require(len(categories) == 77 and len(set(categories)) == 77, 'expected 77 unique official categories')
    category_index = {name: i for i, name in enumerate(categories)}
    eligible, first_for_hash = [], {}
    for row in rows:
        require(row['category'] in category_index, 'unknown row category')
        require(type(row['excluded']) is bool, 'invalid exclusion flag')
        if row['excluded']:
            continue
        state_hash = row['strong_state_sha256']
        prior = first_for_hash.get(state_hash)
        if prior is None or row['row_index'] < prior['row_index']:
            first_for_hash[state_hash] = row
    eligible = list(first_for_hash.values())
    by_component = {}
    for row in eligible:
        component = row['component_id']
        by_component.setdefault(component, []).append(row)
    # A component's category vector is derived from retained rows, and is never split.
    components = []
    for component_id, members in by_component.items():
        indices = sorted(row['row_index'] for row in members)
        components.append({'id': component_id, 'members': members, 'indices': indices,
                           'counts': {name: sum(m['category'] == name for m in members) for name in categories}})
    components.sort(key=lambda item: rank('tack-fresh-public-components-v1', revision,
                                          item['id'], item['indices']))
    exceptional = min(categories, key=lambda name: hashlib.sha256(
        ('tack-fresh-calibration-quota-v1\0' + name).encode()).hexdigest())
    remaining = {name: 8 for name in categories}
    remaining[exceptional] = 7
    result = {}
    available = list(components)
    for split, quota in (('calibration', remaining), ('test', {name: 8 for name in categories})):
        selected = []
        keep = []
        for component in available:
            fits = all(component['counts'][name] <= quota[name] for name in categories)
            if fits:
                selected.append(component)
                for name in categories:
                    quota[name] -= component['counts'][name]
            else:
                keep.append(component)
        require(all(value == 0 for value in quota.values()), 'component allocation cannot fill ' + split + ' quotas')
        result[split] = selected
        available = keep
    return result, exceptional, eligible, components, available


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(inventory_path, rules_path, source_dir):
    inv_raw, rules_raw = read_regular(inventory_path), read_regular(rules_path)
    require(digest(inv_raw) == INVENTORY_SHA, 'inventory digest mismatch')
    require(digest(rules_raw) == RULES_SHA, 'rules digest mismatch')
    inventory, rules = strict_json(inv_raw), strict_json(rules_raw)
    inv_tool = ROOT / 'tools/inventory_evaluation_history.py'
    test_tool = ROOT / 'tools/tests/test_inventory_evaluation_history.py'
    for pin, path in zip(rules['producer_tools'], (inv_tool, test_tool)):
        require(pin['path'] == str(path.relative_to(ROOT)) and digest(read_regular(path)) == pin['sha256'],
                'producer tool pin mismatch')
    require(inventory['format'] == 'tack-known-history-inventory' and inventory['version'] == 2,
            'unexpected inventory format')
    require(len(inventory['files']) == 121, 'expected 121 inventory input pins')
    for pin in inventory['files']:
        raw = read_regular(Path(pin['path']))
        require(len(raw) == pin['size_bytes'] and digest(raw) == pin['sha256_raw'],
                'inventory input pin mismatch: ' + pin['path'])
    source_manifest_raw = read_regular(ROOT / 'tools/sources.json')
    rules_source = rules['public_source']
    source_manifest_sha = rules_source['source_manifest_sha256']
    source_pin = verify_source_manifest(source_manifest_raw, source_manifest_sha,
                                        rules_source['revision'], rules_source['license'])
    require(rules_source['dataset'] == 'banking77' and inventory['source'] == source_pin,
            'source manifest does not match frozen inventory and rules')
    source_dir = Path(source_dir)
    source_snapshots = snapshot_source_files(source_dir, source_pin)
    categories, csv_rows, train_texts = parse_source_snapshots(source_snapshots)
    producer = load_module(inv_tool, 'fresh_inventory_helpers')
    rows = []
    audited = inventory['candidate_screen']['rows']
    require(len(csv_rows) == len(audited), 'inventory/source row count mismatch')
    # Recheck inventory state hashes and every exclusion flag from raw text and official train text.
    train_basic = {producer.basic(text) for text in train_texts}
    train_strong = {producer.strong(text) for text in train_texts}
    for index, (rawrow, audit) in enumerate(zip(csv_rows, audited), 1):
        text, category = rawrow['text'], rawrow['category']
        require(text.strip() and category in categories and audit['test_row_index'] == index,
                'invalid or misindexed source row')
        basic_hash = digest(producer.basic(text).encode())
        strong_hash = digest(producer.strong(text).encode())
        require(audit['basic_state_sha256'] == basic_hash and audit['strong_state_sha256'] == strong_hash,
                'inventory state hash mismatch at row ' + str(index))
        require(audit['official_overlap_basic'] == (producer.basic(text) in train_basic) and
                audit['official_overlap_strong'] == (producer.strong(text) in train_strong),
                'official overlap flag mismatch at row ' + str(index))
        excluded = any(audit[key] for key in ('history_basic_exact', 'history_strong_exact',
                     'history_similarity', 'official_overlap_basic', 'official_overlap_strong',
                     'component_tainted', 'duplicate_of_row_index'))
        require(audit['excluded'] == excluded, 'exclusion flag mismatch at row ' + str(index))
        rows.append({'row_index': index, 'text': text, 'category': category,
                     'strong_state_sha256': strong_hash, 'component_id': audit['component_id'],
                     'excluded': excluded, 'history_flags': audit})
    allocation, exceptional, eligible, components, unused = allocate(rows, categories)
    cases, provenance = [], {'rows': {}, 'components': {}, 'source': source_pin,
                            'inventory_sha256': digest(inv_raw), 'rules_sha256': digest(rules_raw)}
    source = {'kind': 'public', 'dataset': 'banking77', 'revision': SOURCE_REVISION,
              'license': 'CC-BY-4.0', 'url': source_pin['repository']}
    options = [{'id': label, 'description': label.replace('_', ' ')} for label in categories]
    question = {'type': 'choice', 'instructions': "Select the banking intent that best matches the customer's request.",
                'options': options}
    for split, selected in allocation.items():
        for component in selected:
            provenance['components'][str(component['id'])] = {
                'split': split, 'row_indices': component['indices'],
                'state_hashes': sorted(member['strong_state_sha256'] for member in component['members'])}
            for row in component['members']:
                ident = 'banking77:' + row['strong_state_sha256']
                cases.append({'id': ident, 'family': 'banking77-component:' + str(component['id']),
                    'split': split, 'source': source,
                    'request': {'version': 1, 'state': row['text'], 'questions': {'decision': question}},
                    'targets': {'decision': {label: float(label == row['category']) for label in categories}}})
                provenance['rows'][ident] = {'row_index': row['row_index'],
                    'strong_state_sha256': row['strong_state_sha256'], 'component_id': component['id'],
                    'split': split}
    require(len(cases) == 1231 and len({case['id'] for case in cases}) == len(cases),
            'selected case count or IDs mismatch')
    return {'cases': cases, 'manifest': {'format': 'tack-fresh-public-pool-provenance-v1',
        'source_revision': SOURCE_REVISION, 'source_files': source_pin['files'],
        'source_manifest_sha256': source_manifest_sha,
        'inventory_sha256': digest(inv_raw), 'rules_sha256': digest(rules_raw),
        'producer_tools': rules['producer_tools'],
        'generator_sha256': digest(read_regular(Path(__file__))),
        'exceptional_calibration_category_sha256': digest(exceptional.encode()),
        'rows': provenance['rows'],
        'components': provenance['components'], 'counts': {'calibration': 615, 'test': 616,
        'unused_components': len(unused), 'eligible_strong_unique_rows': len(eligible),
        'eligible_components': len(components)}}}


def canonical_jsonl(cases):
    return b''.join(encode(case) for case in cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=CANONICAL / 'data/evaluation/fresh-v1/history-inventory.json')
    parser.add_argument('--rules', type=Path, default=CANONICAL / 'data/evaluation/fresh-v1/evaluation-rules.json')
    parser.add_argument('--source-dir', type=Path, default=CANONICAL / 'data/sources/banking77')
    args = parser.parse_args(argv)
    try:
        result = build(args.inventory, args.rules, args.source_dir)
        raw = canonical_jsonl(result['cases'])
        splits = {name: sum(case['split'] == name for case in result['cases'])
                  for name in ('calibration', 'test')}
        print(json.dumps({'case_count': len(result['cases']), 'split_counts': splits,
                          'canonical_jsonl_sha256': digest(raw),
                          'inventory_sha256': result['manifest']['inventory_sha256'],
                          'rules_sha256': result['manifest']['rules_sha256']},
                         sort_keys=True, separators=(',', ':')))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('fresh public pool failed: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

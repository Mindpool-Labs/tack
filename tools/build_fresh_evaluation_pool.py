#!/usr/bin/env python3
"""Compose and natively validate the frozen fresh evaluation pool in memory."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = Path('/Users/rajum/Development/Org/MindpoolLabs/Opensource/tack')
BASELINE = CANONICAL / 'data/cases-public20-development-joint-v1.jsonl'
INVENTORY = CANONICAL / 'data/evaluation/fresh-v1/history-inventory.json'
RULES = CANONICAL / 'data/evaluation/fresh-v1/evaluation-rules.json'
BASELINE_SHA256 = '39d4e45cf965c1061ab9c6468983a02dbc1dfc4a29a296f1ff3ff9ddfe1e6c00'
INVENTORY_SHA256 = 'bfeba08fe66b0c7d26c81a026f5fb10392a8b6ee3ffd7224cf9c217104519e7a'
RULES_SHA256 = '02cec2a1879709d668e04c00a39c8874deec30bf512d88ee812fe97f508375d8'
BASELINE_COUNTS = {'train': 3275, 'development': 1583, 'calibration': 783, 'test': 784}
FRESH_COUNTS = {'train': 3275, 'development': 1583, 'calibration': 783, 'test': 784}
MAX_BYTES = 512 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                        allow_nan=False) + '\n').encode('utf-8')


def read_regular(path, limit=MAX_BYTES):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
                'not a bounded regular file: ' + str(path))
        raw = stream.read(limit + 1)
        require(len(raw) == info.st_size, 'file changed or exceeded bound: ' + str(path))
        return raw


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_jsonl(raw, strict_json):
    require(raw.endswith(b'\n') and raw, 'dataset must be nonempty and end with newline')
    return [strict_json(line) for line in raw.splitlines()]


def state_hashes(state, inventory_helpers):
    return (inventory_helpers.state_identity(state, inventory_helpers.basic),
            inventory_helpers.state_identity(state, inventory_helpers.strong))


def validate_disjoint(cases, inventory, inventory_helpers):
    ids, families, states_by_split = set(), {}, {}
    for case in cases:
        case_id, family, split = case['id'], case['family'], case['split']
        require(case_id not in ids, 'duplicate case ID: ' + case_id)
        ids.add(case_id)
        previous = families.setdefault(family, split)
        require(previous == split, 'family crosses splits: ' + family)
        basic_hash, strong_hash = state_hashes(case['request']['state'], inventory_helpers)
        state_set = states_by_split.setdefault(split, {'basic': set(), 'strong': set()})
        state_set['basic'].add(basic_hash)
        state_set['strong'].add(strong_hash)
    splits = sorted(states_by_split)
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            for kind in ('basic', 'strong'):
                require(not states_by_split[left][kind] & states_by_split[right][kind],
                        kind + ' normalized state crosses splits')

    historical = inventory['historical_case_records']
    historical_ids = {record['id'] for record in historical.values()}
    historical_families = {record['family'] for record in historical.values()}
    historical_basic = {record['basic_state_sha256'] for record in historical.values()}
    historical_strong = {record['strong_state_sha256'] for record in historical.values()}
    # The retained train/development baseline is historical by design. Check only
    # newly generated records against the complete pinned history inventory.
    fresh_splits = ('calibration', 'test')
    for case in cases:
        if case['split'] not in fresh_splits:
            continue
        require(case['id'] not in historical_ids, 'historical case ID collision')
        require(case['family'] not in historical_families, 'historical family collision')
        basic_hash, strong_hash = state_hashes(case['request']['state'], inventory_helpers)
        require(basic_hash not in historical_basic, 'historical basic state collision')
        require(strong_hash not in historical_strong, 'historical strong state collision')


def compose_pool(baseline_raw, public_cases, synthetic_cases, inventory, rules,
                 bindings, expected_baseline_sha256=BASELINE_SHA256,
                 expected_baseline_counts=BASELINE_COUNTS,
                 expected_final_counts=FRESH_COUNTS, inventory_helpers=None,
                 public_manifest=None, synthetic_manifest=None):
    require(digest(baseline_raw) == expected_baseline_sha256, 'baseline digest mismatch')
    if inventory_helpers is None:
        inventory_helpers = load_module(ROOT / 'tools/inventory_evaluation_history.py',
                                        'fresh_inventory_helpers_for_composition')
    strict_json = inventory_helpers.strict_json
    old_cases = parse_jsonl(baseline_raw, strict_json)
    old_counts = {split: sum(case['split'] == split for case in old_cases)
                  for split in ('train', 'development', 'calibration', 'test')}
    require(old_counts == expected_baseline_counts, 'baseline split counts mismatch')
    retained = {split: [case for case in old_cases if case['split'] == split]
                for split in ('train', 'development')}
    fresh = list(public_cases) + list(synthetic_cases)
    all_cases = []
    for split in ('train', 'development', 'calibration', 'test'):
        all_cases.extend(retained.get(split, []))
        all_cases.extend(case for case in fresh if case['split'] == split)
    validate_disjoint(all_cases, inventory, inventory_helpers)
    counts = {split: sum(case['split'] == split for case in all_cases)
              for split in ('train', 'development', 'calibration', 'test')}
    require(counts == expected_final_counts, 'fresh four-split counts mismatch')
    data = b''.join(encode(case) for case in all_cases)
    manifest = {'format': 'tack-fresh-four-split-pool-v1',
        'status': 'pending_independent_review_and_admission',
        'baseline': {'path': str(BASELINE), 'sha256': expected_baseline_sha256,
                     'original_split_counts': old_counts,
                     'retained_splits': ['train', 'development'],
                     'omitted_legacy_splits': ['calibration', 'test'],
                     'legacy_test_consumed': True},
        'inventory_sha256': bindings.get('inventory_sha256'),
        'rules_sha256': bindings.get('rules_sha256'),
        'public_generator': bindings.get('public_generator'),
        'synthetic_generator': bindings.get('synthetic_generator'),
        'source_bindings': bindings.get('source_bindings'),
        'public_pool': public_manifest,
        'synthetic_pool': synthetic_manifest,
        'binary_sha256': bindings.get('binary_sha256'),
        'runtime_sources': bindings.get('runtime_sources'),
        'build_provenance': 'unverified',
        'counts': counts,
        'dataset_sha256': digest(data),
        'native_validation_exit_code': None,
        'quality_claim': False, 'training_permitted': False,
        'admission_claim': False}
    return {'cases': all_cases, 'bytes': data, 'manifest': manifest}


def validate_native(binary, data, expected_binary_sha256, runner=subprocess.run):
    """Run the provided native validator on an ephemeral data file."""
    require(binary_sha256(binary) == expected_binary_sha256,
            'binary digest mismatch before native validation')
    with tempfile.TemporaryDirectory(prefix='tack-fresh-evaluation-') as temporary:
        snapshot = Path(temporary) / 'evaluation.jsonl'
        snapshot.write_bytes(data)
        result = runner([str(Path(binary).resolve()), 'validate', str(snapshot)],
                        capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            detail = result.stderr.decode('utf-8', errors='replace') if isinstance(result.stderr, bytes) else result.stderr
            raise ValueError('native validation failed: ' + detail)
        require(binary_sha256(binary) == expected_binary_sha256,
                'binary changed during native validation; digest binding is invalid')
        return result.returncode


def runtime_source_identity(root=ROOT):
    paths = {root / 'Cargo.toml', root / 'Cargo.lock'}
    for pattern in ('crates/**/Cargo.toml', 'crates/**/*.rs', 'crates/**/build.rs'):
        paths.update(root.glob(pattern))
    files = {str(path.relative_to(root)): digest(read_regular(path)) for path in sorted(paths)
             if path.is_file()}
    serialized = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    return {'files': files, 'sha256': digest(serialized)}


def binary_sha256(path):
    return digest(read_regular(path, limit=2 * 1024 * 1024 * 1024))


def verify_fixed_gate_source(raw, pin):
    require(pin.get('path') == 'tools/check_development_gates.py' and
            digest(raw) == pin.get('sha256'), 'fixed gate source pin mismatch')


def source_file_bindings(root, paths):
    return {key: {'path': relative, 'sha256': digest(read_regular(Path(root) / relative))}
            for key, relative in sorted(paths.items())}


def build(binary, baseline_path=BASELINE, inventory_path=INVENTORY, rules_path=RULES):
    public_builder = load_module(ROOT / 'tools/build_fresh_public_pool.py', 'fresh_public_builder')
    synthetic_builder = load_module(ROOT / 'tools/build_fresh_synthetic_pool.py', 'fresh_synthetic_builder')
    inventory_helpers = load_module(ROOT / 'tools/inventory_evaluation_history.py', 'fresh_inventory_helpers')
    baseline_raw = read_regular(baseline_path)
    inventory_raw, rules_raw = read_regular(inventory_path), read_regular(rules_path)
    require(digest(inventory_raw) == INVENTORY_SHA256, 'inventory digest mismatch')
    require(digest(rules_raw) == RULES_SHA256, 'rules digest mismatch')
    inventory, rules = inventory_helpers.strict_json(inventory_raw), inventory_helpers.strict_json(rules_raw)
    fixed_gate_pin = rules['fixed_gate_source']
    fixed_gate_raw = read_regular(ROOT / fixed_gate_pin['path'])
    verify_fixed_gate_source(fixed_gate_raw, fixed_gate_pin)
    public_result = public_builder.build(inventory_path, rules_path,
        CANONICAL / 'data/sources/banking77')
    synthetic_cases, synthetic_manifest = synthetic_builder.generate()
    binary_hash = binary_sha256(binary)
    source_paths = {
        'public_generator': 'tools/build_fresh_public_pool.py',
        'public_test': 'tools/tests/test_fresh_public_pool.py',
        'synthetic_generator': 'tools/build_fresh_synthetic_pool.py',
        'synthetic_test': 'tools/tests/test_fresh_synthetic_pool.py',
        'composer': 'tools/build_fresh_evaluation_pool.py',
        'composer_test': 'tools/tests/test_fresh_evaluation_pool.py',
        'inventory_helper': 'tools/inventory_evaluation_history.py',
        'inventory_helper_test': 'tools/tests/test_inventory_evaluation_history.py',
    }
    source_bindings = source_file_bindings(ROOT, source_paths)
    source_bindings['fixed_gate_source'] = {
        'path': fixed_gate_pin['path'], 'sha256': digest(fixed_gate_raw)}
    bindings = {'inventory_sha256': digest(inventory_raw), 'rules_sha256': digest(rules_raw),
                'public_generator': {key: source_bindings[key]
                                     for key in ('public_generator', 'public_test')},
                'synthetic_generator': {key: source_bindings[key]
                                        for key in ('synthetic_generator', 'synthetic_test')},
                'source_bindings': source_bindings,
                'binary_sha256': binary_hash, 'runtime_sources': runtime_source_identity()}
    result = compose_pool(baseline_raw, public_result['cases'], synthetic_cases, inventory, rules,
                          bindings, inventory_helpers=inventory_helpers,
                          public_manifest=public_result['manifest'],
                          synthetic_manifest=synthetic_manifest)
    result['manifest']['native_validation_exit_code'] = validate_native(
        binary, result['bytes'], binary_hash)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = build(args.binary)
        print(json.dumps({'counts': result['manifest']['counts'],
                          'dataset_sha256': result['manifest']['dataset_sha256'],
                          'baseline_sha256': result['manifest']['baseline']['sha256'],
                          'inventory_sha256': result['manifest']['inventory_sha256'],
                          'rules_sha256': result['manifest']['rules_sha256'],
                          'binary_sha256': result['manifest']['binary_sha256'],
                          'runtime_sources_sha256': result['manifest']['runtime_sources']['sha256'],
                          'native_validation_exit_code': result['manifest']['native_validation_exit_code']},
                         sort_keys=True, separators=(',', ':')))
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print('fresh evaluation pool failed: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

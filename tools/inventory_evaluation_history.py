#!/usr/bin/env python3
"""Rebuild the bounded local history inventory. No model or history code is run.

The rejected first inventory supplies paths and byte pins only. Every semantic
field is rebuilt from raw inputs. --publish preserves a rejected canonical file
and publishes only a fully checked, deterministic result. Default is read-only.
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unicodedata

ROOT = Path('/Users/rajum/Development/Org/MindpoolLabs/Opensource/tack')
WORK = ROOT / '.worktrees/decision-evaluation'
OUT = ROOT / 'data/evaluation/fresh-v1/history-inventory.json'
SEED = OUT.with_name('history-inventory.rejected-e1233546.json')
SEED_SHA = 'e1233546a23ef66559ce060a323fc53f1934a12eafdeca5ae689fba3f41d0739'
SECOND_SHA = 'bf7f0a01e96b6859d592f4f47952c445a5c0ecf82f07bad75c0fd5c41680747e'
REPORT = Path('/private/tmp/tack-public20-final-test-20261017-01/stdout.log')
REPORT_SHA = 'f12efaa85df2d197aae55a0b8afd07f6d3b315d338f4d17a7b5230160db61b1f'
INPUT_SHA = '39d4e45cf965c1061ab9c6468983a02dbc1dfc4a29a296f1ff3ff9ddfe1e6c00'
TYPED_SHA = '10840f50197680987bc4f433e8e28136874d8bdda286f946328cff93fec19120'
REVISION = '57ec275d8078af65b7731c2a98be812d844a6d6b'
MAX_BYTES = 128 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def strict_json(text):
    def invalid(value):
        raise ValueError('non-finite JSON: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES,
                'not a bounded regular file: ' + str(path))
        value = stream.read(MAX_BYTES + 1)
        require(len(value) == info.st_size, 'input changed or exceeded bound')
        return value


def file_pin(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    sha, size = hashlib.sha256(), 0
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES, 'unbounded file')
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            require(size <= MAX_BYTES, 'file grew beyond bound')
            sha.update(chunk)
        require(size == info.st_size, 'file changed during hashing')
    return {'path': str(path), 'sha256_raw': sha.hexdigest(), 'size_bytes': size}


def verify_pin(pin):
    require(file_pin(pin['path']) == {k: pin[k] for k in
            ('path', 'sha256_raw', 'size_bytes')}, 'input pin mismatch: ' + pin['path'])


def basic(text):
    return ' '.join(text.lower().split())


def strong(text):
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in
                           unicodedata.normalize('NFKC', text).casefold()).split())


def state_identity(state, normalizer):
    if isinstance(state, str):
        return digest(normalizer(state).encode())
    return digest(encode(state).rstrip(b'\n'))


def leaves(state):
    if isinstance(state, str):
        return [state]
    if isinstance(state, dict):
        return [text for value in state.values() for text in leaves(value)]
    if isinstance(state, list):
        return [text for value in state for text in leaves(value)]
    return []


def consumed_tests(records):
    result = {}
    for record in records:
        if record['split'] == 'test':
            entry = {'id': record['id'], 'state_sha256':
                     state_identity(record['request']['state'], strong)}
            require(record['id'] not in result or result[record['id']] == entry,
                    'test ID has conflicting states')
            result[record['id']] = entry
    return [result[key] for key in sorted(result)]


def features(text):
    return (set(text.split()), {text[i:i + 4] for i in range(len(text) - 3)})


def near(left, right):
    for a, b, numerator, denominator in ((left[0], right[0], 4, 5),
                                         (left[1], right[1], 17, 20)):
        if a and b and min(len(a), len(b)) * denominator >= max(len(a), len(b)) * numerator:
            intersection = len(a & b)
            if intersection * denominator >= (len(a) + len(b) - intersection) * numerator:
                return True
    return False


def screen(rows, train_texts, history_texts):
    train_basic = {basic(s) for s in train_texts}
    train_strong = {strong(s) for s in train_texts}
    history_basic = {basic(s) for s in history_texts}
    history_strong = {strong(s) for s in history_texts}
    history_features = [features(s) for s in sorted(history_strong)]
    normalized = [strong(r['text']) for r in rows]
    feats = [features(s) for s in normalized]
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    direct, first, records = [], {}, []
    for i, (row, normalized_state, feat) in enumerate(zip(rows, normalized, feats)):
        simple = basic(row['text'])
        first.setdefault(simple, i + 1)
        match = normalized_state in history_strong or any(near(feat, h) for h in history_features)
        flags = {'history_basic_exact': simple in history_basic,
                 'history_strong_exact': normalized_state in history_strong,
                 'history_similarity': match,
                 'official_overlap_basic': simple in train_basic,
                 'official_overlap_strong': normalized_state in train_strong}
        direct.append(any(flags.values()))
        records.append({'test_row_index': i + 1, 'basic_state_sha256': digest(simple.encode()),
                        'strong_state_sha256': digest(normalized_state.encode()),
                        'duplicate_of_row_index': first[simple] if first[simple] != i + 1 else None,
                        **flags})
    edges = 0
    for i in range(len(rows)):
        for j in range(i):
            if normalized[i] == normalized[j] or near(feats[i], feats[j]):
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
                edges += 1
    tainted = {root(i) for i, flag in enumerate(direct) if flag}
    counts = Counter({r['category']: 0 for r in rows})
    for i, record in enumerate(records):
        record['component_id'] = root(i) + 1
        record['component_tainted'] = root(i) in tainted
        record['exclusion_reasons'] = [k for k in ('history_basic_exact', 'history_strong_exact',
            'history_similarity', 'official_overlap_basic', 'official_overlap_strong') if record[k]]
        if record['component_tainted']:
            record['exclusion_reasons'].append('component_tainted')
        if record['duplicate_of_row_index']:
            record['exclusion_reasons'].append('duplicate_basic_state')
        record['excluded'] = bool(record['exclusion_reasons'])
        if not record['excluded']:
            counts[rows[i]['category']] += 1
    clean = [r for r in records if not r['excluded']]
    sizes = Counter(r['component_id'] for r in clean)
    return {'rows': records, 'eligible_before_strong_exclusions': sum(
        not r['history_basic_exact'] and r['duplicate_of_row_index'] is None for r in records),
        'candidate_graph_edges': edges, 'candidate_connected_components': len({root(i) for i in parent}),
        'clean_rows': len(clean), 'clean_components': len(sizes),
        'largest_clean_component': max(sizes.values(), default=0),
        'per_category_counts': {'category_count': len(counts),
            'minimum_clean_rows_per_category': min(counts.values()),
            'maximum_clean_rows_per_category': max(counts.values())}}


def lineage(train, test, public, normalizer):
    a, b, h = ({normalizer(s) for s in texts} for texts in (train, test, public))
    return {'train_unique': len(a), 'test_unique': len(b), 'official_overlap_groups': len(a & b),
            'official_overlap_rows': sum(normalizer(s) in a for s in test),
            'historical_public_unique': len(h), 'historical_public_cross': len(h & a & b),
            'historical_public_untraceable': len(h - a - b)}


def build():
    require(file_pin(SEED)['sha256_raw'] == SEED_SHA, 'seed bytes changed')
    seed = strict_json(read(SEED))
    pins = seed['files']
    require(len(pins) == 102 and len({p['path'] for p in pins}) == 102, '102 distinct input pins required')
    for pin in pins:
        verify_pin(pin)
    # Bounded discovery covers case, prediction, capture, and manifest inputs.
    discovered = set()
    for directory in (ROOT / 'data', WORK / 'data'):
        discovered.update(str(p) for p in directory.glob('*.jsonl'))
        discovered.update(str(p) for p in directory.glob('training/*/training.json'))
    for entry in Path('/private/tmp').glob('tack-*'):
        if entry.is_file() and entry.suffix in ('.jsonl', '.py'):
            discovered.add(str(entry))
        elif entry.is_dir() and not entry.is_symlink():
            for pattern in ('*.jsonl', '*/*.jsonl', '*-input.json', '*/*-input.json', '*.py', '*/*.py'):
                discovered.update(str(p) for p in entry.glob(pattern))
    original_paths = {p['path'] for p in pins}
    for name in sorted(discovered - original_paths):
        path = Path(name)
        if path.is_relative_to('/private/tmp') and path.suffix == '.py':
            ast.parse(read(path), filename=name)
            pins.append(file_pin(path))
            continue
        require(path.is_relative_to(WORK / 'data/training') and path.name == 'training.json', 'unlisted history input: ' + name)
        canonical = ROOT / 'data/training' / path.parent.name / path.name
        require(str(canonical) in original_paths and read(path) == read(canonical), 'unverified manifest alias')
        pins.append(file_pin(path))
    source = strict_json(read(ROOT / 'tools/sources.json'))['banking77']
    require(source['revision'] == REVISION and source['license'] == 'CC-BY-4.0', 'source revision/license')
    for name, sha in source['files'].items():
        require(file_pin(ROOT / 'data/sources/banking77' / name)['sha256_raw'] == sha, 'public source pin')
    csv_rows = {}
    for split in ('train', 'test'):
        reader = csv.DictReader(io.StringIO(read(ROOT / f'data/sources/banking77/{split}.csv').decode()))
        require(reader.fieldnames == ['text', 'category'], 'CSV schema')
        csv_rows[split] = list(reader)
    train, test = ([r['text'] for r in csv_rows[s]] for s in ('train', 'test'))
    files, history, records, manifests, programs, probes = [], [], {}, [], [], []
    occurrences, public, ids, families, tests, case_paths = 0, [], set(), set(), [], defaultdict(list)
    saved = None
    for old in pins:
        path = Path(old['path'])
        raw = read(path)
        require(digest(raw) == old['sha256_raw'], 'input changed during audit')
        pin = file_pin(path)
        if path.suffix == '.jsonl':
            values = [strict_json(line) for line in raw.splitlines()]
            require(values, 'empty JSONL input')
            if 'request' in values[0]:
                pin.update(role='historical_case_jsonl', schema='case-v1', record_count=len(values))
                case_paths[pin['sha256_raw']].append(str(path))
                refs = []
                for r in values:
                    require(all(k in r for k in ('id', 'family', 'source', 'split', 'request', 'targets')), 'case schema')
                    state = r['request']['state']
                    history.extend(leaves(state))
                    if isinstance(state, str) and r['source']['kind'] == 'public':
                        public.append(state)
                    item = {k: r[k] for k in ('id', 'family', 'source', 'split')}
                    item.update(state_encoding='normalized_utf8' if isinstance(state, str) else 'canonical_json_utf8',
                                basic_state_sha256=state_identity(state, basic), strong_state_sha256=state_identity(state, strong))
                    key = digest(encode(item))
                    records[key] = item
                    refs.append(key)
                    ids.add(r['id'])
                    families.add(r['family'])
                pin['record_refs'] = refs
                occurrences += len(values)
                tests.extend(consumed_tests(values))
            else:
                require(all(set(v) == {'case_id', 'answers'} for v in values), 'prediction schema')
                pin.update(role='prediction_output', schema='prediction-v1', record_count=len(values),
                           case_ids=sorted(v['case_id'] for v in values))
        elif path.suffix == '.py':
            tree = ast.parse(raw, filename=str(path))
            pin.update(role='probe_or_evaluation_generator' if '/private/tmp/' in str(path) else 'source_or_audit_helper', schema='python-AST')
            if pin['role'] == 'probe_or_evaluation_generator':
                literals = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Dict):
                        for key, value in zip(node.keys, node.values):
                            if isinstance(key, ast.Constant) and key.value == 'state':
                                try:
                                    literals.extend(leaves(ast.literal_eval(value)))
                                except (ValueError, TypeError):
                                    raise ValueError('dynamic literal state requires review: ' + str(path))
                history.extend(literals)
                references = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and n.value.endswith('.jsonl')})
                resolved = {}
                for ref in references:
                    matches = sorted(p['path'] for p in pins if p['path'].endswith('/' + ref))
                    if ref == 'smoke.jsonl' and path.name == 'tack-adapter-memory-smoke-prepare.py':
                        # Both the temporary validation snapshot and final output
                        # are written from smoke_data in this retained script.
                        require(b'snapshot.write_bytes(smoke_data)' in raw and b'output.write(smoke_data)' in raw, 'smoke snapshot provenance changed')
                        matches = [str(ROOT / 'data/cases-public20-memory-smoke-v1.jsonl')]
                    require(matches, 'unresolved literal dataset reference: ' + ref)
                    resolved[ref] = matches
                programs.append({'path': str(path), 'ast_parse': 'passed', 'literal_state_leaf_count': len(literals), 'literal_jsonl_path_matches': resolved})
        elif path.name == 'training.json':
            value = strict_json(raw)
            require('data_sha256' in value and 'training_sources' in value, 'manifest schema')
            manifests.append({'path': str(path), 'data_sha256': value['data_sha256'], 'training_sources': value['training_sources']})
            pin.update(role='training_manifest', schema='training-manifest-json')
        elif path.name.endswith('-input.json'):
            value = strict_json(raw)
            history.extend(leaves(value['request']['state']))
            probes.append(value)
            pin.update(role='saved_probe_input', schema='request-and-controls')
        elif path.name == 'probes.json':
            saved = strict_json(raw)
            require(isinstance(saved, list) and all('input' in v for v in saved), 'saved probes schema')
            pin.update(role='probe_generator_input', schema='probes-array')
        else:
            require(path.name in ('LICENSE', 'categories.json', 'sources.json', 'train.csv', 'test.csv'), 'unknown input schema')
            if path.suffix == '.json':
                strict_json(raw)
            pin.update(role='source_or_audit_helper', schema='pinned-source-data')
        files.append(pin)
    require(saved is not None and len(probes) == 20 and len(saved) == 4, 'probe inventory counts')
    require(Counter(encode(p) for p in probes) == Counter({encode(p['input']): 5 for p in saved}), 'saved probes differ from captures')
    for manifest in manifests:
        manifest['dataset_paths'] = sorted(case_paths[manifest['data_sha256']])
        require(manifest['dataset_paths'], 'unresolved training dataset')
        for s in manifest['training_sources']:
            if s['kind'] == 'public':
                require((s['revision'], s['license'], s['url']) == (REVISION, source['license'], source['repository']), 'manifest source tuple')
    summaries = {name: lineage(train, test, public, fn) for name, fn in (('basic-v1', basic), ('strong-v1', strong))}
    expected = [(9999, 3079, 7, 7, 3989, 0, 0), (9972, 3076, 25, 25, 3987, 11, 0)]
    for summary, oracle in zip(summaries.values(), expected):
        require(tuple(summary.values()) == oracle, 'lineage invariant: ' + str(summary))
    role_counts = Counter(p['role'] for p in files)
    require((occurrences, len(public), len(ids), len(families)) == (108562, 74108, 6425, 4052), 'case aggregate invariant')
    require((role_counts['historical_case_jsonl'], len(manifests), len(programs)) == (34, 22, 24), 'file role counts')
    require(len({p['sha256_raw'] for p in files if p['role'] == 'training_manifest'}) == 14, 'unique manifest content count')
    public_manifest_paths = {m['path'] for m in manifests if any(s['kind'] == 'public' for s in m['training_sources'])}
    require(len({p['sha256_raw'] for p in files if p['path'] in public_manifest_paths}) == 10, 'public manifest count')
    test_map = {t['id']: t for t in tests}
    require(all(t == test_map[t['id']] for t in tests), 'cross-file test ID state mismatch')
    require(len(test_map) == 784, 'consumed test count')
    report_pin = file_pin(REPORT)
    require(report_pin['sha256_raw'] == REPORT_SHA, 'failed-report bytes changed')
    report = strict_json(read(REPORT))
    require(report['report']['input_sha256']['data'] == INPUT_SHA and report['report']['digests']['data_sha256'] == TYPED_SHA, 'legacy report digests')
    require({p['case_id'] for p in report['predictions']} == set(test_map), 'legacy report test IDs differ')
    require(INPUT_SHA in case_paths, 'legacy input not inventoried')
    candidates = screen(csv_rows['test'], train, history)
    require(candidates['eligible_before_strong_exclusions'] == 2463, 'basic eligible invariant')
    validate_screen(candidates, csv_rows['test'], train, history)
    return {'format': 'tack-known-history-inventory', 'version': 2, 'files': files,
        'history_roots': [str(ROOT / 'data'), str(WORK / 'data'), '/private/tmp/tack-* bounded depth 2', next(p['path'] for p in files if p['role'] == 'probe_generator_input')],
        'normalization': {'unicode_version': unicodedata.unidata_version, 'basic-v1': "' '.join(s.lower().split())", 'strong-v1': "NFKC then casefold; each non-isalnum character becomes space; split/join", 'structured': 'sorted compact JSON UTF-8 without trailing newline'},
        'source': source, 'lineage': summaries, 'historical_case_records': records,
        'history_counts': {'record_occurrences': occurrences, 'public_occurrences': len(public), 'unique_case_ids': len(ids), 'unique_families': len(families), 'roles': dict(role_counts), 'unique_manifest_contents': 14, 'unique_program_contents': len({p['sha256_raw'] for p in files if p['role'] == 'probe_or_evaluation_generator'})},
        'training_manifests': manifests, 'probe_programs': programs,
        'legacy_test_consumption': {'report': report_pin, 'input_sha256': INPUT_SHA, 'typed_test_digest': TYPED_SHA, 'records': [test_map[k] for k in sorted(test_map)]},
        'candidate_screen': candidates,
        'eligibility_rules': {'normalization': 'basic-v1 eligibility/deduplication; strong-v1 similarity', 'token_jaccard': '>=4/5', 'character_4gram_jaccard': '>=17/20; spaces included', 'graph': 'all official test physical rows; transitive component taint; same strong identity connected', 'split_constraint': 'a component must not cross future calibration/test splits'},
        'limitations': ['Only known local history; deleted, unsaved, external history and model pretraining are unknown.', 'AST inspection does not execute programs or prove absence of dynamic inputs.', 'Mechanical similarity is a screen, not proof of semantic independence.', 'No future split allocation or model acceptance is made.', 'Inventory, rejected inventories, and future rules are excluded from eligibility inputs.'],
        'rejected_attempts': [{'path': str(OUT.with_name('history-inventory.rejected-' + sha[:8] + '.json')), 'sha256_raw': sha} for sha in (SEED_SHA, SECOND_SHA)],
        'discovery_seed': {'path': str(SEED), 'sha256_raw': SEED_SHA, 'use': 'paths and byte pins only; no semantic metadata used'}}


def validate_screen(result, rows, train, history):
    """Recheck mappings and closure independently of the union-find implementation."""
    a, b = {basic(s) for s in train}, {strong(s) for s in train}
    h, hs = {basic(s) for s in history}, {strong(s) for s in history}
    groups, first = defaultdict(list), {}
    for i, (r, raw) in enumerate(zip(result['rows'], rows), 1):
        simple, normalized = basic(raw['text']), strong(raw['text'])
        first.setdefault(simple, i)
        require(r['test_row_index'] == i and r['basic_state_sha256'] == digest(simple.encode()) and r['strong_state_sha256'] == digest(normalized.encode()), 'row identity mapping')
        require((r['official_overlap_basic'], r['official_overlap_strong'], r['history_basic_exact'], r['history_strong_exact']) == (simple in a, normalized in b, simple in h, normalized in hs), 'exact overlap flags')
        require(r['duplicate_of_row_index'] == (first[simple] if first[simple] != i else None), 'duplicate row mapping')
        groups[r['component_id']].append(r)
    for members in groups.values():
        tainted = any(r['history_basic_exact'] or r['history_similarity'] or r['official_overlap_basic'] or r['official_overlap_strong'] for r in members)
        require(all(r['component_tainted'] == tainted and r['excluded'] == (tainted or r['duplicate_of_row_index'] is not None) for r in members), 'component taint closure')
    # Independent adjacency traversal checks union-find membership and edge count.
    normalized = [strong(r['text']) for r in rows]
    feats = [features(s) for s in normalized]
    adjacency = [set() for _ in rows]
    edges = 0
    for i in range(len(rows)):
        for j in range(i):
            similar = normalized[i] == normalized[j] or any(
                a and b and len(a & b) / len(a | b) >= threshold
                for a, b, threshold in ((feats[i][0], feats[j][0], .8), (feats[i][1], feats[j][1], .85)))
            if similar:
                adjacency[i].add(j)
                adjacency[j].add(i)
                edges += 1
    unseen = set(range(len(rows)))
    while unseen:
        start = min(unseen)
        connected, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node not in connected:
                connected.add(node)
                pending.extend(adjacency[node] - connected)
        require({i + 1 for i in connected} == {r['test_row_index'] for r in groups[start + 1]}, 'graph connectivity')
        unseen -= connected
    require(edges == result['candidate_graph_edges'] and len(groups) == result['candidate_connected_components'], 'graph aggregates')
    counts = Counter({r['category']: 0 for r in rows})
    for r, raw in zip(result['rows'], rows):
        if not r['excluded']:
            counts[raw['category']] += 1
    require(sum(counts.values()) == result['clean_rows'], 'clean count')
    clean_sizes = Counter(r['component_id'] for r in result['rows'] if not r['excluded'])
    require(len(clean_sizes) == result['clean_components'] and max(clean_sizes.values(), default=0) == result['largest_clean_component'], 'clean component aggregates')
    require(result['per_category_counts'] == {'category_count': len(counts), 'minimum_clean_rows_per_category': min(counts.values()), 'maximum_clean_rows_per_category': max(counts.values())}, 'category aggregates')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--expect-sha256', help='Required for publication: digest from a prior full read-only run')
    args = parser.parse_args()
    result = build()
    payload = encode(result)
    if args.expect_sha256:
        require(digest(payload) == args.expect_sha256, 'reproduction digest differs')
    require(encode(strict_json(payload)) == payload, 'serialization round trip')
    for pin in result['files']:
        verify_pin(pin)
    if args.publish:
        require(args.expect_sha256 is not None, 'publication requires prior reproduction digest')
        if OUT.exists():
            old = read(OUT)
            if old != payload:
                require(digest(old) == SECOND_SHA, 'unexpected existing canonical inventory')
                rejected = OUT.with_name('history-inventory.rejected-' + digest(old)[:8] + '.json')
                require(not rejected.exists(), 'preservation destination already exists')
                os.link(OUT, rejected, follow_symlinks=False)
                require(read(rejected) == old, 'preservation byte check')
                OUT.unlink()
        if not OUT.exists():
            fd, name = tempfile.mkstemp(prefix='.history-inventory-', dir=OUT.parent)
            try:
                with os.fdopen(fd, 'wb') as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                require(read(name) == payload, 'temporary output differs')
                os.link(name, OUT, follow_symlinks=False)
            finally:
                Path(name).unlink()
        require(read(OUT) == payload and strict_json(read(OUT)) == result, 'published bytes differ')
        for pin in result['files']:
            verify_pin(pin)
    print(json.dumps({'published': args.publish, 'sha256': digest(payload), 'size_bytes': len(payload), 'lineage': result['lineage'], 'candidate_screen': {k: v for k, v in result['candidate_screen'].items() if k != 'rows'}}, sort_keys=True))


if __name__ == '__main__':
    main()

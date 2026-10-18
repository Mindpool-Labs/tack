import hashlib
import importlib.util
import json
import pathlib
import tempfile
import unittest
from unittest import mock

PATH = pathlib.Path(__file__).parents[1] / 'build_fresh_public_pool.py'
SPEC = importlib.util.spec_from_file_location('fresh_pool', PATH)
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


def fixture_rows(categories):
    rows = []
    index = 0
    component = 0
    exceptional = min(categories, key=lambda name: hashlib.sha256(
        ('tack-fresh-calibration-quota-v1\0' + name).encode()).hexdigest())
    # Two rows per component prove selection never splits a component.
    for category in categories:
        for group in range(16):
            component += 1
            for variant in range(1 if category == exceptional else 2):
                index += 1
                rows.append({'row_index': index, 'category': category,
                    'strong_state_sha256': hashlib.sha256(f'{category}:{group}:{variant}'.encode()).hexdigest(),
                    'component_id': component, 'excluded': False})
    return rows


class FreshPoolTests(unittest.TestCase):
    def test_altered_relabelled_manifest_fails_frozen_digest_before_csv_use(self):
        alternate_csv = b'text,category\nalpha,airline\nbeta,airline\n'
        alternate = {'banking77': {'revision': fresh.SOURCE_REVISION,
            'license': 'CC-BY-4.0', 'files': {'test.csv': hashlib.sha256(alternate_csv).hexdigest()}}}
        raw = json.dumps(alternate, sort_keys=True).encode()
        with self.assertRaisesRegex(ValueError, 'source manifest digest mismatch'):
            fresh.verify_source_manifest(raw,
                '70143b206efdb3d5b9fad38e4316987baf24d2dc9eeaa649f1694bff77095353')

    def test_source_bytes_are_verified_once_then_parsed_from_snapshot(self):
        contents = {'categories.json': b'["airline"]',
                    'test.csv': b'text,category\nalpha,airline\n',
                    'train.csv': b'text,category\nbeta,airline\n',
                    'LICENSE': b'license'}
        source_pin = {'files': {name: hashlib.sha256(raw).hexdigest()
                               for name, raw in contents.items()}}
        reads = []

        def read_once(path):
            name = pathlib.Path(path).name
            reads.append(name)
            return contents[name]

        snapshots = fresh.snapshot_source_files(pathlib.Path('/virtual/source'), source_pin,
                                                read=read_once)
        contents['test.csv'] = b'text,category\nforged,airline\n'
        categories, test_rows, train_texts = fresh.parse_source_snapshots(snapshots)
        self.assertEqual(categories, ['airline'])
        self.assertEqual(test_rows, [{'text': 'alpha', 'category': 'airline'}])
        self.assertEqual(train_texts, ['beta'])
        self.assertEqual(sorted(reads), sorted(contents))

    def test_changed_source_snapshot_fails_its_frozen_file_pin(self):
        pin = {'files': {'test.csv': hashlib.sha256(b'text,category\na,b\n').hexdigest()}}
        with self.assertRaisesRegex(ValueError, 'source file pin mismatch: test.csv'):
            fresh.snapshot_source_files(pathlib.Path('/virtual/source'), pin,
                                        read=lambda path: b'text,category\nx,y\n')

    def test_exact_ranked_allocation_and_component_identity(self):
        categories = [f'cat-{i:02}' for i in range(77)]
        rows = fixture_rows(categories)
        selected, exceptional, eligible, components, unused = fresh.allocate(rows, categories)
        self.assertEqual(len(eligible), len(rows))
        self.assertEqual(sum(len(c['members']) for c in selected['calibration']), 8 * 77 - 1)
        self.assertEqual(sum(len(c['members']) for c in selected['test']), 8 * 77)
        self.assertEqual(len(unused), 609)
        for split in ('calibration', 'test'):
            self.assertTrue(any(len(c['members']) == 2 for c in selected[split]))
        expected_exception = min(categories, key=lambda name: hashlib.sha256(
            ('tack-fresh-calibration-quota-v1\0' + name).encode()).hexdigest())
        self.assertEqual(exceptional, expected_exception)
        by_category = {name: [c for c in components if c['members'][0]['category'] == name]
                       for name in categories}
        for name in categories:
            total = sum(len(c['members']) for c in selected['calibration'] if c['members'][0]['category'] == name)
            self.assertEqual(total, 7 if name == exceptional else 8)
            test_total = sum(len(c['members']) for c in selected['test'] if c['members'][0]['category'] == name)
            self.assertEqual(test_total, 8)
            # Fixture IDs and row ordering yield a direct, independent rank oracle.
            ranked = sorted(by_category[name], key=lambda c: hashlib.sha256(
                ('tack-fresh-public-components-v1\0' + fresh.SOURCE_REVISION + '\0' +
                 ','.join(map(str, c['indices']))).encode()).hexdigest())
            cal_limit = 7 if name == exceptional else 8
            cal_ids, test_ids = set(), set()
            quota = cal_limit
            for component in ranked:
                if len(component['members']) <= quota:
                    cal_ids.add(component['id'])
                    quota -= len(component['members'])
            quota = 8
            for component in ranked:
                if component['id'] not in cal_ids and len(component['members']) <= quota:
                    test_ids.add(component['id'])
                    quota -= len(component['members'])
            self.assertEqual({c['id'] for c in selected['calibration'] if c['members'][0]['category'] == name}, cal_ids)
            self.assertEqual({c['id'] for c in selected['test'] if c['members'][0]['category'] == name}, test_ids)

    def test_strong_duplicate_keeps_lowest_row(self):
        categories = [f'cat-{i:02}' for i in range(77)]
        rows = fixture_rows(categories)
        duplicate = dict(rows[1], row_index=99999, component_id='later')
        rows.append(duplicate)
        _, _, eligible, _, _ = fresh.allocate(rows, categories)
        self.assertEqual(len(eligible), len(rows) - 1)
        self.assertNotIn(99999, {r['row_index'] for r in eligible})

    def test_quota_failure_is_closed(self):
        categories = [f'cat-{i:02}' for i in range(77)]
        rows = fixture_rows(categories)
        rows = [r for r in rows if r['category'] != categories[0]]
        with self.assertRaisesRegex(ValueError, 'cannot fill'):
            fresh.allocate(rows, categories)

    def test_jsonl_encoding_is_deterministic(self):
        cases = [{'id': 'x', 'text': 'é'}, {'id': 'y', 'text': 'plain'}]
        expected = b'{"id":"x","text":"\xc3\xa9"}\n{"id":"y","text":"plain"}\n'
        self.assertEqual(fresh.canonical_jsonl(cases), expected)
        self.assertEqual(fresh.canonical_jsonl(cases), fresh.canonical_jsonl(cases))


if __name__ == '__main__':
    unittest.main()

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_public_order_development as order


def case(split='development', suffix='a', diagnostic=None, target=None):
    labels = ['airline', 'card']
    target = target or ('card' if suffix == 'b' else 'airline')
    result = {
        'id': 'base-' + suffix, 'family': 'family-' + suffix, 'split': split,
        'source': {'kind': 'public', 'dataset': 'banking77', 'revision': 'rev',
                   'license': 'CC-BY-4.0', 'url': 'local:fixture'},
        'request': {'version': 1, 'state': 'fixture text ' + suffix,
                    'questions': {'decision': {'type': 'choice', 'instructions': 'Choose one.',
                        'options': [{'id': label, 'description': label} for label in labels]}}},
        'targets': {'decision': {label: float(label == target) for label in labels}},
    }
    if diagnostic:
        result['diagnostic'] = diagnostic
    return result


class PublicOrderDevelopmentTests(unittest.TestCase):
    def test_fifo_reader_rejects_without_blocking(self):
        with tempfile.TemporaryDirectory() as temporary:
            fifo = Path(temporary) / 'input.fifo'
            os.mkfifo(fifo)
            script = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); '
                      'import build_public_order_development as m; m.read_regular(Path(sys.argv[2]), 1024)')
            result = subprocess.run([sys.executable, '-c', script,
                                     str(Path(order.__file__).parent), str(fifo)],
                                    capture_output=True, text=True, timeout=2)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('regular file', result.stderr)

    def test_development_only_two_order_variants_are_deterministic_and_exact(self):
        records = [case(suffix='a'), case(suffix='b')]
        raw = b''.join(json.dumps(row, sort_keys=True).encode() + b'\n' for row in records)
        result = order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                                  binary_bytes=b'native', validate_native=lambda _p: (0, ''),
                                  category_count=2)
        cases = result['cases']
        self.assertEqual(len(cases), 6)
        self.assertEqual(result['canonical_bytes'], order.canonical_jsonl(cases))
        again = order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                                 binary_bytes=b'native', validate_native=lambda _p: (0, ''),
                                 category_count=2)
        self.assertEqual(result['canonical_bytes'], again['canonical_bytes'])
        reversed_raw = b''.join(json.dumps(row, sort_keys=True).encode() + b'\n'
                                for row in reversed(records))
        permuted = order.build_pool(reversed_raw, expected_input_sha256=hashlib.sha256(reversed_raw).hexdigest(),
                                    binary_bytes=b'native', validate_native=lambda _p: (0, ''),
                                    category_count=2)
        self.assertEqual(result['canonical_bytes'], permuted['canonical_bytes'])
        bases = {row['id']: row for row in records}
        for variant in (row for row in cases if row.get('diagnostic')):
            base = bases[variant['diagnostic']['base_case_id']]
            self.assertEqual(variant['request']['state'], base['request']['state'])
            self.assertEqual(variant['request']['questions']['decision']['instructions'],
                             base['request']['questions']['decision']['instructions'])
            self.assertEqual(variant['targets'], base['targets'])
            self.assertEqual(variant['source'], base['source'])
            self.assertEqual(variant['family'], base['family'])
            self.assertEqual(variant['split'], base['split'])
            self.assertEqual({(o['id'], o['description']) for o in variant['request']['questions']['decision']['options']},
                             {(o['id'], o['description']) for o in base['request']['questions']['decision']['options']})
            self.assertNotEqual(variant['request']['questions']['decision']['options'],
                                base['request']['questions']['decision']['options'])

    def test_wrong_split_fails_before_native_validation(self):
        raw = json.dumps(case(split='test')).encode() + b'\n'
        called = []
        with self.assertRaisesRegex(ValueError, 'development'):
            order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                             binary_bytes=b'native', validate_native=lambda _p: called.append(True),
                             category_count=2)
        self.assertEqual(called, [])

    def test_soft_target_and_duplicate_json_are_rejected(self):
        row = case()
        row['targets']['decision']['airline'] = 0.5
        raw = json.dumps(row).encode() + b'\n'
        with self.assertRaises(ValueError):
            order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                             binary_bytes=b'native', validate_native=lambda _p: (0, ''),
                             category_count=2)
        duplicate = b'{"id":"a","id":"b"}\n'
        with self.assertRaises(ValueError):
            order.build_pool(duplicate, expected_input_sha256=hashlib.sha256(duplicate).hexdigest(),
                             binary_bytes=b'native', validate_native=lambda _p: (0, ''),
                             category_count=2)
        rows = [case(suffix='a'), case(suffix='b')]
        rows[1]['id'] = rows[0]['id']
        duplicate_id = b''.join(json.dumps(row).encode() + b'\n' for row in rows)
        with self.assertRaisesRegex(ValueError, 'IDs'):
            order.build_pool(duplicate_id, expected_input_sha256=hashlib.sha256(duplicate_id).hexdigest(),
                             binary_bytes=b'native', validate_native=lambda _p: (0, ''), category_count=2)

    def test_native_failure_and_binary_change_fail_closed(self):
        raw = b''.join(json.dumps(row).encode() + b'\n' for row in (case(suffix='a'), case(suffix='b')))
        validated_path = []
        with self.assertRaisesRegex(ValueError, 'native'):
            order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                             binary_bytes=b'native', validate_native=lambda path: (validated_path.append(path) or (1, 'bad')),
                             category_count=2)
        self.assertTrue(validated_path)
        self.assertFalse(validated_path[0].exists())
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'native'
            binary.write_bytes(b'first')
            def mutate(_path):
                binary.write_bytes(b'second')
                return 0, ''
            with self.assertRaisesRegex(ValueError, 'binary changed'):
                order.build_pool(raw, expected_input_sha256=hashlib.sha256(raw).hexdigest(),
                                 binary=binary, validate_native=mutate, category_count=2)


if __name__ == '__main__':
    unittest.main()

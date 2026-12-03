import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_public_order_training as training


def row(split, ident, *, source=None, target='alpha'):
    source = source or {'kind': 'public', 'dataset': 'banking77', 'revision': 'rev',
                        'license': 'CC-BY-4.0', 'url': 'local:fixture'}
    options = [{'id': label, 'description': 'desc-' + label} for label in ('alpha', 'beta', 'gamma')]
    return {'id': ident, 'family': 'family-' + ident, 'split': split, 'source': source,
            'request': {'version': 1, 'state': 'state ' + ident,
                        'questions': {'decision': {'type': 'choice', 'instructions': 'Choose one.',
                                                  'options': options}}},
            'targets': {'decision': {label: float(label == target) for label in ('alpha', 'beta', 'gamma')}}}


def fixtures():
    records = [row('train', 'public-a'), row('train', 'public-b', target='beta'),
               row('train', 'synthetic', source={'kind': 'synthetic', 'dataset': 'fixture'}),
               row('development', 'public-dev'), row('calibration', 'cal'), row('test', 'test')]
    # Keep whitespace and key order to prove reserved and untouched lines stay byte-identical.
    lines = [json.dumps(case, sort_keys=False, separators=(',', ':')).encode() + b'\n' for case in records]
    lines[3] = json.dumps(records[3], sort_keys=False, separators=(',', ':')).encode() + b'\n'
    lines[4] = b'{"id":"cal", "split":"calibration", "opaque": [1, 2]}\n'
    lines[5] = b'{ "id":"test", "opaque": true, "split": "test"}\n'
    raw = b''.join(lines)
    manifest = {'format': 'tack-fresh-four-split-pool-v1',
                'dataset_sha256': hashlib.sha256(raw).hexdigest(),
                'counts': {'train': 3, 'development': 1, 'calibration': 1, 'test': 1},
                'artifacts': {'cases.jsonl': {'sha256': hashlib.sha256(raw).hexdigest(),
                                               'size_bytes': len(raw), 'case_count': 6}}}
    manifest_raw = json.dumps(manifest, sort_keys=True).encode()
    return records, lines, raw, manifest_raw


class PublicOrderTrainingTests(unittest.TestCase):
    def build(self, raw, manifest_raw, counts=None):
        return training.derive(raw, manifest_raw,
                               expected_data_sha256=hashlib.sha256(raw).hexdigest(),
                               expected_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
                               expected_counts=counts or {'train': 3, 'development': 1,
                                                          'calibration': 1, 'test': 1},
                               expected_public_train_count=2)

    def test_only_public_train_options_change_and_reserved_lines_are_raw_identical(self):
        records, lines, raw, manifest_raw = fixtures()
        result = self.build(raw, manifest_raw)
        output_lines = result['bytes'].splitlines(keepends=True)
        self.assertEqual(len(output_lines), len(lines))
        self.assertEqual(output_lines[2:], lines[2:])
        self.assertEqual(result['manifest']['counts'], {'train': 3, 'development': 1,
                                                        'calibration': 1, 'test': 1})
        transformed = [json.loads(line) for line in output_lines[:2]]
        for before, after in zip(records[:2], transformed):
            old_options = before['request']['questions']['decision']['options']
            new_options = after['request']['questions']['decision']['options']
            expected = sorted(old_options, key=lambda option: (
                hashlib.sha256((training.SEED + '\0' + before['id'] + '\0' + option['id']).encode()).hexdigest(),
                option['id']))
            if expected == old_options:
                expected = expected[1:] + expected[:1]
            self.assertEqual(new_options, expected)
            self.assertEqual({(x['id'], x['description']) for x in old_options},
                             {(x['id'], x['description']) for x in new_options})
            old = json.loads(json.dumps(before))
            old['request']['questions']['decision']['options'] = new_options
            self.assertEqual(old, after)
            self.assertEqual(before['targets'], after['targets'])
        self.assertEqual(raw, b''.join(lines))
        self.assertEqual(result['manifest']['changed_public_training_cases'], 2)

    def test_order_depends_on_case_and_seed_not_gold_and_is_deterministic(self):
        _records, _lines, raw, manifest_raw = fixtures()
        first = self.build(raw, manifest_raw)
        again = self.build(raw, manifest_raw)
        self.assertEqual(first['bytes'], again['bytes'])
        records, lines, _, _ = fixtures()
        changed_gold = json.loads(lines[0])
        changed_gold['targets']['decision'] = {'alpha': 0.0, 'beta': 1.0, 'gamma': 0.0}
        changed_lines = [json.dumps(changed_gold).encode() + b'\n', lines[1], *lines[2:]]
        changed_raw = b''.join(changed_lines)
        manifest = {'format': 'tack-fresh-four-split-pool-v1',
                    'dataset_sha256': hashlib.sha256(changed_raw).hexdigest(),
                    'counts': first['manifest']['counts'],
                    'artifacts': {'cases.jsonl': {'sha256': hashlib.sha256(changed_raw).hexdigest(),
                                                   'size_bytes': len(changed_raw), 'case_count': 6}}}
        manifest_raw2 = json.dumps(manifest).encode()
        second = self.build(changed_raw, manifest_raw2)
        self.assertEqual(json.loads(first['bytes'].splitlines()[0])['request'],
                         json.loads(second['bytes'].splitlines()[0])['request'])

    def test_pins_duplicate_json_duplicate_id_and_missing_target_fail(self):
        with self.assertRaisesRegex(ValueError, 'finite'):
            training.strict_json(b'{"value":1e999}')
        _records, _lines, raw, manifest_raw = fixtures()
        with self.assertRaisesRegex(ValueError, 'dataset SHA'):
            training.derive(raw, manifest_raw, expected_data_sha256='0' * 64,
                            expected_manifest_sha256=hashlib.sha256(manifest_raw).hexdigest())
        duplicate_key = b'{"split":"train","split":"test"}\n'
        bad_manifest = json.dumps({'format': 'tack-fresh-four-split-pool-v1',
            'dataset_sha256': hashlib.sha256(duplicate_key).hexdigest(),
            'counts': {'train': 1, 'development': 0, 'calibration': 0, 'test': 0},
            'artifacts': {'cases.jsonl': {'sha256': hashlib.sha256(duplicate_key).hexdigest(),
                                         'size_bytes': len(duplicate_key), 'case_count': 1}}}).encode()
        with self.assertRaisesRegex(ValueError, 'duplicate JSON'):
            self.build(duplicate_key, bad_manifest, {'train': 1, 'development': 0,
                                                     'calibration': 0, 'test': 0})
        _records, lines, duplicate_raw, _ = fixtures()
        duplicate_rows = [json.loads(line) for line in lines]
        duplicate_rows[1]['id'] = duplicate_rows[0]['id']
        duplicate_raw = b''.join(json.dumps(item).encode() + b'\n' for item in duplicate_rows)
        duplicate_manifest = {'format': 'tack-fresh-four-split-pool-v1',
            'dataset_sha256': hashlib.sha256(duplicate_raw).hexdigest(),
            'counts': {'train': 3, 'development': 1, 'calibration': 1, 'test': 1},
            'artifacts': {'cases.jsonl': {'sha256': hashlib.sha256(duplicate_raw).hexdigest(),
                                         'size_bytes': len(duplicate_raw), 'case_count': 6}}}
        with self.assertRaisesRegex(ValueError, 'duplicate or invalid case IDs'):
            self.build(duplicate_raw, json.dumps(duplicate_manifest).encode())
        rows, lines, raw, _ = fixtures()
        rows[0]['targets']['decision'].pop('gamma')
        malformed = [json.dumps(rows[0]).encode() + b'\n', *lines[1:]]
        malformed_raw = b''.join(malformed)
        manifest = {'format': 'tack-fresh-four-split-pool-v1',
                    'dataset_sha256': hashlib.sha256(malformed_raw).hexdigest(),
                    'counts': {'train': 3, 'development': 1, 'calibration': 1, 'test': 1},
                    'artifacts': {'cases.jsonl': {'sha256': hashlib.sha256(malformed_raw).hexdigest(),
                                                   'size_bytes': len(malformed_raw), 'case_count': 6}}}
        with self.assertRaisesRegex(ValueError, 'target'):
            self.build(malformed_raw, json.dumps(manifest).encode())

    def test_native_failure_cleanup_and_binary_change(self):
        _records, _lines, raw, manifest_raw = fixtures()
        result = self.build(raw, manifest_raw)
        observed = []
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'binary'
            binary.write_bytes(b'native')
            with self.assertRaisesRegex(ValueError, 'native validation'):
                training.validate_native(binary, result['bytes'],
                    runner=lambda _command, **_kwargs: (observed.append(_command[-1]) or
                        subprocess.CompletedProcess([], 1, '', 'failed')))
            self.assertTrue(observed)
            self.assertFalse(Path(observed[0]).exists())
            binary.write_bytes(b'initial')
            def change(_command, **_kwargs):
                binary.write_bytes(b'changed')
                return subprocess.CompletedProcess([], 0, '', '')
            with self.assertRaisesRegex(ValueError, 'changed during'):
                training.validate_native(binary, result['bytes'], runner=change)

    def test_fifo_reader_fails_promptly(self):
        with tempfile.TemporaryDirectory() as temporary:
            fifo = Path(temporary) / 'cases.fifo'
            os.mkfifo(fifo)
            script = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); '
                      'import build_public_order_training as m; m.read_regular(Path(sys.argv[2]), 1024)')
            completed = subprocess.run([sys.executable, '-c', script,
                str(Path(training.__file__).parent), str(fifo)], capture_output=True,
                text=True, timeout=2)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn('regular file', completed.stderr)


if __name__ == '__main__':
    unittest.main()

import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset
import build_training_extension as extension
import check_development_admission as admission


class TrainingContentTests(unittest.TestCase):
    def test_deterministic_training_only_cases_with_neutral_ids_and_all_orders(self):
        cases = extension.training_cases()
        self.assertEqual(cases, extension.training_cases())
        self.assertEqual(len(cases), 156)
        self.assertEqual({case['split'] for case in cases}, {'train'})
        self.assertEqual(len({case['id'] for case in cases}), len(cases))
        orders = {}
        for case in cases:
            question = case['request']['questions']['decision']
            if question['type'] == 'yes_no':
                continue
            items = question.get('options', question.get('levels'))
            self.assertEqual(len({item['id'] for item in items}), 3)
            for item in items:
                self.assertRegex(item['id'], r'^answer-[0-9a-f]{12}$')
            if question['type'] == 'choice':
                orders.setdefault(case['request']['state']['request'], []).append(tuple(item['id'] for item in items))
        self.assertEqual(len(orders), 12)
        for permutations in orders.values():
            self.assertEqual(set(permutations), set(itertools.permutations(permutations[0])))
            self.assertEqual(len(permutations), 6)

    def test_gold_follows_request_descriptions_and_numeric_criteria(self):
        margins = set()
        counts = {}
        for case in extension.training_cases():
            question = case['request']['questions']['decision']
            state = case['request']['state']
            mode = question['type']
            counts[mode] = counts.get(mode, 0) + 1
            if mode == 'choice':
                text = state['request'].lower()
                if any(word in text for word in ('invoice', 'charged', 'bill', 'payment')):
                    description = 'Billing questions'
                elif 'account' in text:
                    description = 'Account administration'
                else:
                    self.assertTrue(any(word in text for word in ('application', 'software', 'program', 'app')))
                    description = 'Technical failures'
                matches = [item['id'] for item in question['options'] if item['description'] == description]
                labels = [item['id'] for item in question['options']]
            elif mode == 'yes_no':
                rule = re.search(r'at least ([0-9]+)|minimum task size is ([0-9]+)', question['instructions'])
                self.assertIsNotNone(rule)
                threshold = int(next(value for value in rule.groups() if value is not None))
                amount = state['Task size in units']
                margins.add(amount - threshold)
                matches = ['yes' if amount >= threshold else 'no']
                labels = ['no', 'yes']
            else:
                amount = state['Load in units']
                matches = []
                for level in question['levels']:
                    description = level['description']
                    bounds = [int(value) for value in re.findall(r'[0-9]+', description)]
                    if 'and less than' in description:
                        accepts = bounds[0] <= amount < bounds[1]
                    elif 'less than' in description:
                        accepts = amount < bounds[0]
                    else:
                        accepts = amount >= bounds[0]
                    if accepts:
                        matches.append(level['id'])
                labels = [level['id'] for level in question['levels']]
                self.assertEqual([level['value'] for level in question['levels']], [0.0, 1.0, 2.0])
            self.assertEqual(len(matches), 1, case['id'])
            self.assertEqual(case['targets']['decision'], {label: float(label == matches[0]) for label in labels}, case['id'])
        self.assertEqual(margins, {-7, -1, 0, 1, 9})
        self.assertEqual(counts, {'choice': 72, 'yes_no': 30, 'score': 54})

    def test_publication_refuses_existing_output_without_partial_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'output.jsonl'
            extension.publish(path, b'complete\n')
            self.assertEqual(path.read_bytes(), b'complete\n')
            with self.assertRaises(FileExistsError):
                extension.publish(path, b'replacement\n')
            self.assertEqual(path.read_bytes(), b'complete\n')
            self.assertEqual(list(Path(temporary).iterdir()), [path])

    def test_size_limits_reject_input_and_combined_data_before_publication(self):
        with patch.object(admission, 'MAX_DATA_BYTES', 1), patch.object(extension, 'validate') as validate:
            with self.assertRaisesRegex(ValueError, 'input exceeds'):
                extension.extend(Path('unused'), b'xx')
            validate.assert_not_called()
        data = ''.join(json.dumps(case) + '\n' for case in build_dataset.synthetic_cases(1)).encode()
        summary = {'splits': dict.fromkeys(('train', 'development', 'calibration', 'test'), 7)}
        with patch.object(admission, 'MAX_DATA_BYTES', len(data)), patch.object(extension, 'validate', return_value=summary) as validate:
            with self.assertRaisesRegex(ValueError, 'combined dataset exceeds'):
                extension.extend(Path('unused'), data)
            self.assertEqual(validate.call_count, 1)
            self.assertFalse(validate.call_args.args[1].exists())

    def test_validation_timeout_removes_the_input_snapshot(self):
        with patch.object(extension, 'validate', side_effect=subprocess.TimeoutExpired('tack', 30)) as validate:
            with self.assertRaises(subprocess.TimeoutExpired):
                extension.extend(Path('unused'), b'input\n')
            self.assertFalse(validate.call_args.args[1].exists())


@unittest.skipUnless(os.environ.get('TACK_TEST_BINARY'), 'set TACK_TEST_BINARY for Rust integration checks')
class TrainingExtensionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.binary = Path(os.environ['TACK_TEST_BINARY'])
        self.cases = build_dataset.synthetic_cases(1)
        self.data = ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True) + '\n' for case in self.cases).encode()

    def test_native_validation_reproducibility_and_exact_record_preservation(self):
        for data in (self.data, self.data.rstrip(b'\n'), self.data.replace(b'\n', b'\r\n')):
            combined, summary = extension.extend(self.binary, data)
            self.assertTrue(combined.startswith(data))
            records = admission.parse_records(combined)
            self.assertEqual(records[:len(self.cases)], self.cases)
            self.assertEqual({case['split'] for case in records[len(self.cases):]}, {'train'})
            self.assertEqual(summary['splits'], {'train': 163, 'development': 7, 'calibration': 7, 'test': 7})
            self.assertEqual(extension.extend(self.binary, data), (combined, summary))

    def test_repeated_extension_fails_instead_of_dropping_duplicate_cases(self):
        combined, _ = extension.extend(self.binary, self.data)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            extension.extend(self.binary, combined)

    def test_missing_development_split_fails_before_extension(self):
        data = ''.join(json.dumps(case) + '\n' for case in self.cases if case['split'] != 'development').encode()
        with self.assertRaisesRegex(ValueError, 'all four splits'):
            extension.extend(self.binary, data)

    def test_invalid_input_does_not_publish_output_or_print_a_partial_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'input.jsonl'
            output = Path(temporary) / 'output.jsonl'
            source.write_bytes(b'{"invalid":true}\n')
            result = subprocess.run([sys.executable, str(Path(extension.__file__)), str(self.binary.resolve()), str(source), '--output', str(output)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, '')
            self.assertFalse(output.exists())
            self.assertNotIn('Traceback', result.stderr)
            self.assertEqual(source.read_bytes(), b'{"invalid":true}\n')


if __name__ == '__main__':
    unittest.main()

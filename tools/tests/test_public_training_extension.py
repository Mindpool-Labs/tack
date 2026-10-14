import csv
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset
import build_public_training_extension as public_extension
import build_training_extension as extension
import check_development_admission as admission


class PublicTrainingFixture:
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.categories = ['alpha_intent', 'beta_intent']
        self.train_rows = [
            {'text': f'Banking training example {category} number {index}', 'category': category}
            for category in self.categories for index in range(160)
        ]
        eligible = next(row for row in self.train_rows
                        if build_dataset.training_split(build_dataset.digest(build_dataset.normalize(row['text']))) == 'train')
        self.test_rows = [{'text': f"  {eligible['text'].upper()}  ", 'category': 'not-a-label'}]
        self._write_source()

    def _write_source(self):
        (self.root / 'categories.json').write_text(json.dumps(self.categories))
        (self.root / 'LICENSE').write_text('fixture CC-BY-4.0 licence\n')
        for name, rows in (('train.csv', self.train_rows), ('test.csv', self.test_rows)):
            with (self.root / name).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=['text', 'category'], lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
        source = {
            'repository': 'https://example.invalid/banking77',
            'revision': 'pinned-test-revision',
            'license': 'CC-BY-4.0',
            'files': {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                      for name in ('LICENSE', 'categories.json', 'test.csv', 'train.csv')},
        }
        self.source = source

    def _cases(self, existing=()):
        with patch.object(public_extension, 'SOURCE', self.source):
            return public_extension.public_training_cases(self.root, list(existing))


class PublicTrainingContentTests(PublicTrainingFixture, unittest.TestCase):
    def test_train_only_selection_is_deterministic_capped_and_provenanced(self):
        cases = self._cases()
        self.assertEqual(cases, self._cases())
        self.assertLessEqual(len(cases), 40)
        self.assertEqual({case['split'] for case in cases}, {'train'})
        self.assertEqual({case['source']['dataset'] for case in cases}, {'banking77'})
        self.assertEqual({case['source']['revision'] for case in cases}, {'pinned-test-revision'})
        self.assertEqual({case['source']['license'] for case in cases}, {'CC-BY-4.0'})
        counts = {category: 0 for category in self.categories}
        for case in cases:
            group = case['family'].split(':', 1)[1]
            self.assertEqual(case['id'], public_extension.CASE_ID_PREFIX + group)
            self.assertEqual(build_dataset.training_split(group), 'train')
            question = case['request']['questions']['decision']
            self.assertEqual(question['type'], 'choice')
            self.assertEqual([item['id'] for item in question['options']], self.categories)
            counts[max(case['targets']['decision'], key=case['targets']['decision'].get)] += 1
        self.assertTrue(all(count <= 20 for count in counts.values()))
        self.assertTrue(all(count == 20 for count in counts.values()))

    def test_builder_declares_2500_question_capacity_and_1540_addition_cap(self):
        self.assertEqual(public_extension.PER_CATEGORY_LIMIT, 20)
        self.assertEqual(public_extension.MAX_ADDITIONS, 1540)
        self.assertEqual(public_extension.MAX_ADDITIONS, 77 * public_extension.PER_CATEGORY_LIMIT)

    def test_existing_id_alone_excludes_selected_candidate(self):
        candidate = self._cases()[0]
        cases = self._cases([{
            'id': candidate['family'], 'family': 'unrelated-family',
            'split': 'development', 'source': {'dataset': 'banking77'},
        }])
        self.assertNotIn(candidate['id'], {case['id'] for case in cases})

    def test_existing_family_alone_excludes_selected_candidate(self):
        candidate = self._cases()[0]
        cases = self._cases([{
            'id': 'unrelated-id', 'family': candidate['family'],
            'split': 'development', 'source': {'dataset': 'banking77'},
        }])
        self.assertNotIn(candidate['id'], {case['id'] for case in cases})

    def test_official_test_identity_alone_excludes_selected_candidate(self):
        candidate = self._cases()[0]
        group = candidate['family'].split(':', 1)[1]
        self.assertIn(candidate, self._cases())
        self.test_rows = [{'text': f"  {candidate['request']['state'].upper()}  ",
                           'category': 'not-a-label'}]
        self._write_source()
        cases = self._cases()
        self.assertNotIn(candidate['id'], {case['id'] for case in cases})
        self.assertNotIn(candidate['family'], {case['family'] for case in cases})
        self.assertEqual(group, build_dataset.digest(build_dataset.normalize(self.test_rows[0]['text'])))

    def test_reversed_rows_and_duplicate_spellings_select_same_cases(self):
        candidate = self._cases()[0]
        group = candidate['family'].split(':', 1)[1]
        selected = next(row for row in self.train_rows
                        if build_dataset.digest(build_dataset.normalize(row['text'])) == group)
        variant = f"  {selected['text'].upper()}  "
        expected_spelling = min(selected['text'], variant)
        self.train_rows.append({
            'text': variant, 'category': selected['category'],
        })
        self._write_source()
        with_duplicate = self._cases()
        selected_result = next(case for case in with_duplicate if case['id'] == candidate['id'])
        self.assertEqual(selected_result['request']['state'], expected_spelling)
        self.train_rows.reverse()
        self._write_source()
        reversed_duplicate = self._cases()
        self.assertEqual(with_duplicate, reversed_duplicate)

    def test_test_labels_do_not_change_selected_training_cases(self):
        first = self._cases()
        self.test_rows = [{'text': row['text'], 'category': 'a-different-untrusted-value'} for row in self.test_rows]
        self._write_source()
        second = self._cases()
        self.assertEqual(first, second)

    def test_conflicting_normalized_training_labels_fail(self):
        self.train_rows.extend([
            {'text': 'same normalized request', 'category': 'alpha_intent'},
            {'text': '  SAME   NORMALIZED REQUEST ', 'category': 'beta_intent'},
        ])
        self._write_source()
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            self._cases()

    def test_every_pinned_source_file_is_hash_checked(self):
        (self.root / 'LICENSE').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self._cases()

    def test_total_training_question_limit_is_enforced(self):
        questions = {f'q-{index}': {'type': 'yes_no', 'instructions': 'question'}
                     for index in range(2500)}
        case = {
            'id': 'existing', 'family': 'existing', 'split': 'train',
            'request': {'questions': questions},
        }
        data = (json.dumps(case) + '\n').encode()
        with patch.object(extension, 'validate', return_value={
            'splits': {'train': 1, 'development': 1, 'calibration': 1, 'test': 1},
        }):
            with self.assertRaisesRegex(ValueError, 'training question count exceeds 2500'):
                with patch.object(public_extension, 'SOURCE', self.source):
                    public_extension.extend(Path('unused'), data, self.root)

    def test_shared_append_helper_keeps_its_previous_uncapped_default(self):
        questions = {f'q-{index}': {'type': 'yes_no', 'instructions': 'question'}
                     for index in range(2000)}
        existing = {
            'id': 'existing', 'family': 'existing', 'split': 'train',
            'request': {'questions': questions},
        }
        addition = {
            'id': 'new', 'family': 'new', 'split': 'train',
            'source': {}, 'request': {'questions': {'decision': {'type': 'yes_no'}}},
        }
        data = (json.dumps(existing) + '\n').encode()
        with patch.object(extension, 'validate', return_value={
            'splits': {'train': 1, 'development': 1, 'calibration': 1, 'test': 1},
        }):
            combined, summary = extension.append_training_cases(
                Path('unused'), data, lambda _existing: [addition], 'test-format')
        self.assertTrue(combined.startswith(data))
        self.assertEqual(summary['added_training_cases'], 1)

    def test_zero_additions_are_rejected(self):
        cases = build_dataset.synthetic_cases(1)
        data = ''.join(json.dumps(case) + '\n' for case in cases).encode()
        with patch.object(extension, 'validate', return_value={
            'splits': {'train': 1, 'development': 1, 'calibration': 1, 'test': 1},
        }):
            with self.assertRaisesRegex(ValueError, 'no new training cases'):
                extension.append_training_cases(
                    Path('unused'), data, lambda _existing: [], 'test-format')

    def test_oversized_input_fails_before_validation(self):
        with patch.object(admission, 'MAX_DATA_BYTES', 1), patch.object(extension, 'validate') as validate:
            with self.assertRaisesRegex(ValueError, 'input exceeds'):
                extension.append_training_cases(
                    Path('unused'), b'xx', lambda _existing: [], 'test-format')
            validate.assert_not_called()


@unittest.skipUnless(os.environ.get('TACK_TEST_BINARY'), 'set TACK_TEST_BINARY for Rust integration checks')
class PublicTrainingExtensionIntegrationTests(PublicTrainingFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.binary = Path(os.environ['TACK_TEST_BINARY'])
        cases = build_dataset.synthetic_cases(1)
        self.data = ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True) + '\n'
                            for case in cases).encode()

    def test_native_validation_preserves_all_original_bytes_and_reserved_counts(self):
        for data in (self.data, self.data.rstrip(b'\n'), self.data.replace(b'\n', b'\r\n')):
            with patch.object(public_extension, 'SOURCE', self.source):
                combined, summary = public_extension.extend(self.binary, data, self.root)
                repeated = public_extension.extend(self.binary, data, self.root)
            self.assertEqual((combined, summary), (repeated[0], repeated[1]))
            self.assertTrue(combined.startswith(data))
            existing = admission.parse_records(data)
            records = admission.parse_records(combined)
            self.assertEqual(records[:len(existing)], existing)
            added = records[len(existing):]
            self.assertTrue(added)
            self.assertTrue(all(case['split'] == 'train' for case in added))
            self.assertLessEqual(len(added), public_extension.MAX_ADDITIONS)
            self.assertLessEqual(sum(len(case['request']['questions']) for case in records
                                     if case['split'] == 'train'), 2500)
            before = extension.validate(self.binary, self._write_input(data))
            after = extension.validate(self.binary, self._write_input(combined))
            self.assertEqual(before['splits']['development'], after['splits']['development'])
            self.assertEqual(before['splits']['calibration'], after['splits']['calibration'])
            self.assertEqual(before['splits']['test'], after['splits']['test'])

    def _write_input(self, data):
        path = self.root / 'validation-input.jsonl'
        path.write_bytes(data)
        return path

    def test_repeat_extension_and_output_overwrite_are_refused(self):
        with patch.object(public_extension, 'SOURCE', self.source):
            combined, _ = public_extension.extend(self.binary, self.data, self.root)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                public_extension.extend(self.binary, combined, self.root)
        output = self.root / 'output.jsonl'
        public_extension.extension.publish(output, combined)
        with self.assertRaises(FileExistsError):
            public_extension.extension.publish(output, b'replacement')
        self.assertEqual(output.read_bytes(), combined)

    def test_command_line_publishes_to_a_new_path(self):
        dataset = self.root / 'input.jsonl'
        output = self.root / 'output.jsonl'
        dataset.write_bytes(self.data)
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = [str(Path(public_extension.__file__)), str(self.binary), str(dataset),
                '--banking77-dir', str(self.root), '--output', str(output)]
        with patch.object(public_extension, 'SOURCE', self.source), patch.object(sys, 'argv', argv):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                result = public_extension.main()
        self.assertEqual(result, 0, stderr.getvalue())
        self.assertEqual(stderr.getvalue(), '')
        self.assertTrue(output.read_bytes().startswith(self.data))
        self.assertEqual(json.loads(stdout.getvalue())['format'], 'tack-public-training-extension-v1')


if __name__ == '__main__':
    unittest.main()

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_adapter_training_dataset as composer
import build_caller_training_extension as caller
import build_dataset
import build_public_training_extension as public
import check_development_admission as admission


class AdapterTrainingDatasetTests(unittest.TestCase):
    def test_composer_keeps_original_caller_generator_revision(self):
        expected = '0641cb4824b332d6c6ac2e516b84df70ba41b583a93fbc5d995d99bf0d58f178'
        self.assertEqual(hashlib.sha256(Path(caller.__file__).read_bytes()).hexdigest(), expected)
        generated = caller.caller_cases('train')
        self.assertEqual(len(generated), 804)
        self.assertTrue(all(case['source']['revision'] == expected for case in generated))

    def test_cli_refuses_existing_output_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / 'missing-input.jsonl'
            output = root / 'existing.jsonl'
            output.write_bytes(b'keep')
            with patch.object(composer.public, 'extend') as public_extend:
                result = composer.main(['binary', str(dataset), '--banking77-dir',
                                        str(root / 'source'), '--output', str(output)])
            self.assertEqual(result, 1)
            self.assertEqual(output.read_bytes(), b'keep')
            public_extend.assert_not_called()

    def test_cli_refuses_symlink_output_before_reading_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / 'target.jsonl'
            target.write_bytes(b'keep')
            output = root / 'output.jsonl'
            try:
                output.symlink_to(target)
            except OSError as error:
                self.skipTest(f'symlink creation is unavailable: {error}')
            with patch.object(composer.public, 'extend') as public_extend:
                result = composer.main(['binary', str(root / 'missing-input.jsonl'),
                                        '--banking77-dir', str(root / 'source'),
                                        '--output', str(output)])
            self.assertEqual(result, 1)
            self.assertEqual(target.read_bytes(), b'keep')
            public_extend.assert_not_called()

    def test_import_does_not_load_torch(self):
        tools = str(Path(composer.__file__).resolve().parent)
        code = ('import sys; sys.path.insert(0, ' + repr(tools) + '); '
                'import build_adapter_training_dataset; '
                'assert "torch" not in sys.modules')
        result = subprocess.run([sys.executable, '-S', '-c', code],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(os.environ.get('TACK_TEST_BINARY'), 'set TACK_TEST_BINARY for native validation')
class AdapterTrainingDatasetNativeTests(unittest.TestCase):
    def test_real_append_accepts_3500_and_jointly_validates_frozen_caller_development(self):
        binary = Path(os.environ['TACK_TEST_BINARY'])
        source = {'kind': 'synthetic', 'dataset': 'adapter-cap-fixture-v1',
                  'revision': 'fixture', 'license': 'Apache-2.0', 'url': 'local:fixture'}
        base = build_dataset.synthetic_cases(1)
        question = {'type': 'yes_no', 'instructions': 'Is this fixture value at least zero?'}
        for index in range(2689):
            base.append(build_dataset.make_case(
                f'adapter-cap:{index}', 'adapter-cap-fixture', 'train', source,
                {'value': index}, question, 'yes'))
        input_bytes = ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True) + '\n'
                              for case in base).encode()
        # Pin the original generator revision without depending on ignored local data.
        frozen_caller_dev = caller.caller_cases('development')
        self.assertTrue(all(case['source']['revision'] ==
                            '0641cb4824b332d6c6ac2e516b84df70ba41b583a93fbc5d995d99bf0d58f178'
                            for case in frozen_caller_dev))
        caller_dev_bytes = ''.join(json.dumps(case, sort_keys=True) + '\n'
                                   for case in frozen_caller_dev).encode()
        with patch.object(composer.public, 'extend', return_value=(input_bytes, {
                'format': 'tack-public-training-extension-v1',
                'input_sha256': hashlib.sha256(input_bytes).hexdigest(),
                'sha256': hashlib.sha256(input_bytes).hexdigest(),
                'added_training_cases': 0, 'added_modes': {},
                'splits': {'train': 2696, 'development': 7,
                           'calibration': 7, 'test': 7},
                'source': {'kind': 'public', 'dataset': 'fixture'}})):
            combined, summary = composer.extend(binary, input_bytes, Path('source'))
        records = admission.parse_records(combined)
        self.assertEqual(summary['splits'], {
            'train': 3500, 'development': 7, 'calibration': 7, 'test': 7})
        self.assertEqual(summary['caller_added_training_cases'], 804)
        self.assertEqual(len([case for case in records if case['id'].startswith(caller.PREFIX)]), 804)
        with tempfile.TemporaryDirectory() as temporary:
            joint = Path(temporary) / 'joint.jsonl'
            joint.write_bytes(combined + caller_dev_bytes)
            validated = caller.validate(binary, joint)
        self.assertEqual(validated['splits'], {
            'train': 3500, 'development': 811, 'calibration': 7, 'test': 7})
        extra = build_dataset.make_case(
            'adapter-cap:overflow', 'adapter-cap-fixture', 'train', source,
            {'value': 2689}, question, 'yes')
        over_limit = input_bytes + (json.dumps(extra) + '\n').encode()
        with patch.object(composer.public, 'extend', return_value=(over_limit, {
                'sha256': hashlib.sha256(over_limit).hexdigest()})):
            with self.assertRaisesRegex(ValueError, 'training question count exceeds 3500'):
                composer.extend(binary, over_limit, Path('source'))
        with patch.object(composer.public, 'extend', return_value=(combined, {
                'format': 'tack-public-training-extension-v1',
                'input_sha256': hashlib.sha256(combined).hexdigest(),
                'sha256': hashlib.sha256(combined).hexdigest(),
                'added_training_cases': 0, 'added_modes': {},
                'splits': {'train': 3500, 'development': 7,
                           'calibration': 7, 'test': 7},
                'source': {'kind': 'public', 'dataset': 'fixture'}})):
            with self.assertRaisesRegex(ValueError, 'caller training extension already exists'):
                composer.extend(binary, combined, Path('source'))


if __name__ == '__main__':
    unittest.main()

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_caller_development as caller
import model_assets


class FakeNativeProcess:
    def __init__(self, returncode, stdout=b'', stderr=b'', timeout=False):
        self.returncode = returncode
        self._timeout = timeout
        self.pid = 9_999_999
        self.stdout = self._reader(stdout)
        self.stderr = self._reader(stderr)

    @staticmethod
    def _reader(data):
        read_fd, write_fd = os.pipe()
        if data:
            os.write(write_fd, data)
        os.close(write_fd)
        return os.fdopen(read_fd, 'rb', buffering=0)

    def poll(self):
        return None if self._timeout and self.returncode is None else self.returncode

    def kill(self):
        self.returncode = -9
        self._timeout = False

    def wait(self, timeout=None):
        return self.returncode


def fixture_args():
    return argparse.Namespace(model=caller.DEFAULT_MODEL, expected_weights_sha256='1' * 64,
                              expected_training_data_sha256='2' * 64,
                              expected_training_manifest_sha256='3' * 64)


def fixture_manifest_raw():
    return json.dumps({'format': 'tack-lora-training-v1'}, separators=(',', ':')).encode()


def fixture_identity(args):
    manifest = model_assets.load_manifest()
    pin = manifest['models'][args.model]
    raw = fixture_manifest_raw()
    return {'base_model': args.model, 'base_revision': pin['revision'],
            'base_weights_sha256': model_assets.weights_sha256(pin),
            'weights_sha256': args.expected_weights_sha256,
            'training_manifest_sha256': hashlib.sha256(raw).hexdigest(),
            'data_sha256': args.expected_training_data_sha256,
            'training_records_sha256': '4' * 64, 'training_tool_sha256': '5' * 64,
            'quality_accepted': False, 'adapter': caller.EXPECTED_ADAPTER}


def sample_case(split, mode, index=0):
    label = 'yes' if mode == 'yes_no' else 'a'
    other = 'no' if label == 'yes' else 'b'
    return {'id': f'{mode}-{index}', 'split': split,
            'request': {'questions': {'q': {'type': mode}}},
            'targets': {'q': {label: 1.0, other: 0.0}}}


def sample_prediction(case, correct=True):
    labels = list(case['targets']['q'])
    gold = next(label for label, value in case['targets']['q'].items() if value == 1)
    other = next(label for label in labels if label != gold)
    return {'case_id': case['id'], 'answers': {'q': {'abstained': False,
            'probabilities': {gold: 0.9 if correct else 0.1, other: 0.1 if correct else 0.9}}}}


class CallerDevelopmentTests(unittest.TestCase):
    def test_native_profile_reaches_subprocess_with_canonical_and_worktree_denies(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / 'tack'
            captures = Path(temp) / 'captures'
            captures.mkdir()
            fake = FakeNativeProcess(returncode=0, stdout=b'{}')
            with patch.object(caller.subprocess, 'Popen', return_value=fake) as popen:
                result = caller.run_native(binary, 'verify-trained', 'export', timeout=2,
                                           capture_dir=captures, capture_name='verify')
            self.assertEqual(result.stdout, b'{}')
            actual_argv = popen.call_args.args[0]
            profile = actual_argv[2]
            for root in (caller.CANONICAL_ROOT, caller.WORKTREE_ROOT, caller.ROOT):
                self.assertIn(f'(deny file-read* (subpath "{root}/data/evaluation/fresh-v1"))', profile)
                self.assertIn(f'(deny file-read* (subpath "{root}/data/fits"))', profile)
            self.assertIn('(deny network*)', profile)

    def test_nonzero_native_output_is_saved_before_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            captures = Path(temp)
            fake = FakeNativeProcess(returncode=7, stdout=b'{bad', stderr=b'native failed')
            with patch.object(caller.subprocess, 'Popen', return_value=fake):
                result = caller.run_native('binary', 'verify-trained', 'export', timeout=2,
                                           capture_dir=captures, capture_name='verify')
            self.assertEqual((captures / 'verify.stdout').read_bytes(), b'{bad')
            self.assertEqual((captures / 'verify.stderr').read_bytes(), b'native failed')
            status = json.loads((captures / 'verify.status.json').read_text())
            self.assertEqual(status['returncode'], 7)
            with self.assertRaisesRegex(ValueError, 'exit code 7'):
                caller.require_native_success(result)

    def test_overflow_saves_bounded_streams_and_marks_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            captures = Path(temp)
            fake = FakeNativeProcess(returncode=0, stdout=b'0123456789', stderr=b'abcdefgh')
            with patch.object(caller, 'MAX_NATIVE_OUTPUT', 4), \
                    patch.object(caller.subprocess, 'Popen', return_value=fake):
                result = caller.run_native('binary', 'evaluate', timeout=2,
                                           capture_dir=captures, capture_name='evaluate')
            self.assertEqual((captures / 'evaluate.stdout').read_bytes(), b'0123')
            self.assertEqual((captures / 'evaluate.stderr').read_bytes(), b'abcd')
            status = json.loads((captures / 'evaluate.status.json').read_text())
            self.assertTrue(status['overflow'])
            self.assertEqual(status['stdout_bytes'], 10)
            with self.assertRaisesRegex(ValueError, 'capture limit'):
                caller.require_native_success(result)

    def test_malformed_and_identity_mismatch_outputs_are_captured_before_validation(self):
        for stdout, failure in ((b'{bad', 'JSON'), (b'{"base_model":"wrong"}', 'base identity')):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temp:
                captures = Path(temp)
                fake = FakeNativeProcess(returncode=0, stdout=stdout)
                with patch.object(caller.subprocess, 'Popen', return_value=fake):
                    result = caller.run_native('binary', 'verify-trained', 'export', timeout=2,
                                               capture_dir=captures, capture_name='verify')
                self.assertEqual((captures / 'verify.stdout').read_bytes(), stdout)
                if failure == 'JSON':
                    with self.assertRaises(ValueError):
                        caller.parse_json(result.stdout)
                else:
                    with self.assertRaisesRegex(ValueError, 'base identity'):
                        caller.check_identity(caller.parse_json(result.stdout), fixture_args(),
                                              fixture_manifest_raw())

    def test_report_mismatch_and_timeout_keep_native_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            captures = Path(temp)
            fake = FakeNativeProcess(returncode=0, stdout=b'{"report":"one"}')
            with patch.object(caller.subprocess, 'Popen', return_value=fake):
                result = caller.run_native('binary', 'evaluate', 'data', 'predictions', timeout=2,
                                           capture_dir=captures, capture_name='evaluate')
            self.assertEqual((captures / 'evaluate.stdout').read_bytes(), result.stdout)
            with self.assertRaisesRegex(ValueError, 'report differs'):
                caller.require_matching_report({'report': 'one'}, {'report': 'two'})

        with tempfile.TemporaryDirectory() as temp:
            captures = Path(temp)
            fake = FakeNativeProcess(returncode=None, stdout=b'partial out', stderr=b'partial err', timeout=True)
            with patch.object(caller.subprocess, 'Popen', return_value=fake):
                with self.assertRaisesRegex(ValueError, 'timed out'):
                    caller.run_native('binary', 'score-development-trained', 'export', 'data', timeout=0,
                                       capture_dir=captures, capture_name='score')
            self.assertEqual((captures / 'score.stdout').read_bytes(), b'partial out')
            self.assertEqual((captures / 'score.stderr').read_bytes(), b'partial err')
            status = json.loads((captures / 'score.status.json').read_text())
            self.assertTrue(status['timed_out'])

    def test_strict_json_rejects_duplicates_nonfinite_and_overflow(self):
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                caller.parse_json(raw)

    def test_bounded_file_reader_rejects_fifo_without_blocking(self):
        with tempfile.TemporaryDirectory() as temp:
            fifo = Path(temp) / 'pipe'
            os.mkfifo(fifo)
            with self.assertRaises((ValueError, OSError)):
                caller.read_regular(fifo, 128)

    def test_sample_input_with_non_development_rows_fails_before_inference(self):
        rows = [sample_case('development', 'choice')]
        rows.append(sample_case('test', 'score'))
        data = b''.join(json.dumps(row, separators=(',', ':')).encode() + b'\n' for row in rows)
        with patch.object(caller, 'run_native') as native:
            with self.assertRaises(ValueError):
                caller.validate_sample(data)
            native.assert_not_called()

    def test_identity_mismatch_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / 'tack'
            binary.write_bytes(b'fixture binary')
            binary.chmod(0o755)
            export = root / 'export'
            export.mkdir()
            manifest = fixture_manifest_raw()
            (export / 'training.json').write_bytes(manifest)
            input_path = root / 'probes.json'
            input_data = b'fixture probes'
            input_path.write_bytes(input_data)
            args = fixture_args()
            args.mode = 'probes'
            args.binary = binary
            args.export = export
            args.output = root / 'captures'
            args.expected_binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
            args.expected_training_manifest_sha256 = hashlib.sha256(manifest).hexdigest()
            result = fixture_identity(args)
            result['weights_sha256'] = 'f' * 64
            stdout = json.dumps(result).encode()

            def native(binary_arg, *command, capture_dir, capture_name, **kwargs):
                self.assertTrue(Path(capture_dir).is_dir())
                status = {'returncode': 0, 'timed_out': False, 'stdout_bytes': len(stdout),
                          'stderr_bytes': 0, 'stdout_truncated': False, 'stderr_truncated': False,
                          'overflow': False, 'failure': None}
                caller._save_native_capture(capture_dir, capture_name, stdout, b'', status)
                completed = caller.subprocess.CompletedProcess([], 0, stdout, b'')
                completed.capture_status = status
                return completed

            with patch.object(caller, 'fixed_input', return_value=(input_path, hashlib.sha256(input_data).hexdigest(), 1024)), \
                    patch.object(caller, 'validate_probes', return_value=[]), \
                    patch.object(caller, 'run_native', side_effect=native) as native_call:
                with self.assertRaisesRegex(ValueError, 'weights identity'):
                    caller.run(args)
                native_call.assert_called_once()
                self.assertTrue((args.output / 'verify-trained.stdout').exists())
                self.assertTrue((args.output / 'verify-trained.status.json').exists())

    def test_wrong_split_sample_fails_before_any_native_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / 'tack'
            binary.write_bytes(b'fixture binary')
            binary.chmod(0o755)
            input_path = root / 'sample.jsonl'
            rows = [sample_case('development', mode, index=i)
                    for mode in ('choice', 'score', 'yes_no') for i in range(32)]
            rows[7]['split'] = 'test'
            wrong = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in rows).encode()
            input_path.write_bytes(wrong)
            args = fixture_args()
            args.mode = 'sample'
            args.binary = binary
            args.export = root / 'missing-export'
            args.output = root / 'captures'
            args.expected_binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
            with patch.object(caller, 'fixed_input', return_value=(input_path, hashlib.sha256(wrong).hexdigest(), 100_000)), \
                    patch.object(caller, 'run_native') as native:
                with self.assertRaisesRegex(ValueError, 'development rows only'):
                    caller.run(args)
                native.assert_not_called()

    def test_sample_threshold_ties_and_abstentions_are_exact(self):
        cases = [sample_case('development', mode, index=i) for mode in ('choice', 'score', 'yes_no') for i in range(32)]
        predictions = [sample_prediction(case, correct=True) for case in cases]
        self.assertTrue(caller.sample_gate(cases, predictions)['passed'])
        one_tie = json.loads(json.dumps(predictions))
        one_tie[0]['answers']['q']['probabilities'] = {'a': 0.5, 'b': 0.5}
        self.assertEqual(caller.sample_gate(cases, one_tie)['correct_unique_top']['choice'], 31)
        self.assertTrue(caller.sample_gate(cases, one_tie)['passed'])
        for mutation in ('wrong', 'tie', 'abstain'):
            changed = json.loads(json.dumps(predictions))
            if mutation == 'wrong':
                for item in changed[:3]:
                    item['answers']['q']['probabilities'] = {'a': 0.1, 'b': 0.9}
            elif mutation == 'tie':
                for item in changed[:3]:
                    item['answers']['q']['probabilities'] = {'a': 0.5, 'b': 0.5}
            else:
                changed[0]['answers']['q']['abstained'] = True
            if mutation == 'abstain':
                with self.assertRaisesRegex(ValueError, 'must not abstain'):
                    caller.sample_gate(cases, changed)
            else:
                result = caller.sample_gate(cases, changed)
                self.assertFalse(result['passed'], mutation)

    def test_binary_change_and_existing_output_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / 'tack'
            binary.write_bytes(b'one')
            before = caller.sha256_file(binary)
            binary.write_bytes(b'two')
            with self.assertRaises(ValueError):
                caller.require_hash(binary, before, 'binary')
            output = Path(temp) / 'out'
            output.mkdir()
            with self.assertRaises(ValueError):
                caller.require_new_output(output)

    def test_probe_gate_preserves_accuracy_order_and_tv_boundaries(self):
        rows = [
            {'id': f'p{i}', 'input_sha256': '0' * 64, 'prediction_sha256': '1' * 64,
             'expected': {'choice': 'a'}, 'selected': {'choice': 'a'}, 'correct': 3, 'decisions': {}}
            for i in range(4)
        ]
        first = {'a': 0.6, 'b': 0.4}
        last = {'a': 0.58, 'b': 0.42}
        self.assertTrue(caller.probe_gate(rows, first, last)['passed'])
        rows[-1]['selected']['choice'] = None
        self.assertFalse(caller.probe_gate(rows, first, last)['passed'])
        self.assertFalse(caller.probe_gate(rows[:-1], first, last)['passed'])

    def test_cli_parser_requires_frozen_identity_inputs(self):
        parser = caller.make_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(['probes', 'bin', 'export', '--output', 'out'])


if __name__ == '__main__':
    unittest.main()

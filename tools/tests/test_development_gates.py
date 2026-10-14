import copy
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
import check_development_gates as gates
import model_assets


class GatePolicyTests(unittest.TestCase):
    def test_device_backend_pairs_are_explicit(self):
        self.assertTrue(gates.valid_device_backend('cpu', 'candle-gemm'))
        self.assertTrue(gates.valid_device_backend('cpu', 'apple-accelerate'))
        self.assertTrue(gates.valid_device_backend('metal', 'metal'))
        for device, backend in [('metal', 'candle-gemm'), ('metal', 'apple-accelerate'),
                                ('cpu', 'metal'), ('cuda', 'cuda')]:
            self.assertFalse(gates.valid_device_backend(device, backend), (device, backend))

    def reports(self):
        groups = {f'development/synthetic/fixture/{mode}': {'questions': 20, 'accuracy': 0.95,
                  'brier': 0.1, 'log_loss': 0.2} for mode in ('choice', 'score', 'yes_no')}
        diagnostics = {key + '/changed_criteria': {'pairs': 10, 'hard_target_pairs': 10, 'both_correct': 0.9}
                       for key in groups}
        diagnostics['development/synthetic/fixture/choice/option_order'] = {
            'pairs': 20, 'top_label_agreement': 0.95, 'mean_total_variation': 0.02}
        report = {'groups': groups, 'diagnostics': diagnostics}
        uniform = copy.deepcopy(report)
        for value in uniform['groups'].values():
            value.update(brier=0.5, log_loss=0.7)
        return report, uniform

    def test_exact_quality_boundaries_pass_and_worse_values_fail(self):
        report, uniform = self.reports()
        self.assertTrue(gates.assess(report, uniform)['pilot_gates_pass'])
        changes = [('groups', 'development/synthetic/fixture/choice', 'accuracy', 0.949999),
                   ('groups', 'development/synthetic/fixture/score', 'brier', 0.5),
                   ('groups', 'development/synthetic/fixture/yes_no', 'log_loss', None),
                   ('diagnostics', 'development/synthetic/fixture/choice/option_order', 'top_label_agreement', 0.949999),
                   ('diagnostics', 'development/synthetic/fixture/choice/option_order', 'mean_total_variation', 0.020001),
                   ('diagnostics', 'development/synthetic/fixture/score/changed_criteria', 'both_correct', 0.899999)]
        for section, key, field, value in changes:
            changed = copy.deepcopy(report)
            changed[section][key][field] = value
            self.assertFalse(gates.assess(changed, uniform)['pilot_gates_pass'], (key, field))

    def test_missing_modes_pairs_and_non_development_groups_are_rejected(self):
        report, uniform = self.reports()
        for section, key in [('groups', 'development/synthetic/fixture/score'),
                             ('diagnostics', 'development/synthetic/fixture/yes_no/changed_criteria')]:
            changed = copy.deepcopy(report)
            del changed[section][key]
            with self.assertRaises(ValueError):
                gates.assess(changed, uniform)
        changed = copy.deepcopy(report)
        changed['groups']['test/public/fixture/choice'] = changed['groups']['development/synthetic/fixture/choice']
        with self.assertRaises(ValueError):
            gates.assess(changed, changed)

    def test_duplicate_keys_and_nonfinite_numbers_fail(self):
        for text in ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}']:
            with self.assertRaises(ValueError):
                gates.parse_json(text)

    def test_trained_identity_requires_verified_export_and_exact_binding(self):
        manifest = model_assets.load_manifest()
        model = 'qwen3-0.6b'
        pin = manifest['models'][model]
        identity = {'base_model': model, 'base_revision': pin['revision'],
                    'base_weights_sha256': pin['files']['model.safetensors']['sha256'],
                    'weights_sha256': '1' * 64, 'training_manifest_sha256': '2' * 64,
                    'data_sha256': '3' * 64, 'training_records_sha256': '4' * 64,
                    'training_tool_sha256': '5' * 64, 'quality_accepted': False}
        scored = {'model': model, 'weights_sha256': identity['weights_sha256'], 'trained': identity}
        with patch.object(gates, 'rust', return_value=identity) as verify:
            result = gates.check_identity(Path('binary'), scored, manifest, Path('export'))
            self.assertEqual(result, identity)
            verify.assert_called_once_with(Path('binary'), 'verify-trained', Path('export'))
            for field in identity:
                changed = copy.deepcopy(scored)
                changed['trained'][field] = True if field == 'quality_accepted' else 'wrong'
                with self.assertRaises(ValueError, msg=field):
                    gates.check_identity(Path('binary'), changed, manifest, Path('export'))
            changed = copy.deepcopy(scored)
            changed['weights_sha256'] = '6' * 64
            with self.assertRaises(ValueError):
                gates.check_identity(Path('binary'), changed, manifest, Path('export'))
            with self.assertRaises(ValueError):
                gates.check_identity(Path('binary'), scored, manifest, None)
        base = {'model': model, 'weights_sha256': pin['files']['model.safetensors']['sha256']}
        self.assertIsNone(gates.check_identity(Path('binary'), base, manifest, None))
        with self.assertRaises(ValueError):
            gates.check_identity(Path('binary'), base, manifest, Path('export'))
        with self.assertRaises(ValueError):
            gates.check_identity(Path('binary'), {**base, 'trained': None}, manifest, None)

    def test_report_comparison_preserves_numeric_and_boolean_types(self):
        self.assertTrue(gates.same_report({'count': 1, 'input_sha256': 'old'}, {'count': 1}))
        self.assertFalse(gates.same_report({'count': 1}, {'count': True}))
        self.assertFalse(gates.same_report({'metric': 1.0}, {'metric': 1}))

    def test_weight_verification_can_exceed_30_seconds_but_remains_bounded(self):
        def native(command, *, capture_output, timeout):
            duration = 60 if command[1] == 'verify-trained' else 31
            if duration > timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            self.assertLessEqual(timeout, 300)
            return subprocess.CompletedProcess(command, 0, b'{"verified":true}', b'')

        with patch.object(gates.subprocess, 'run', side_effect=native):
            self.assertEqual(gates.rust(Path('binary'), 'verify-trained', Path('export')),
                             {'verified': True})
            with self.assertRaises(subprocess.TimeoutExpired):
                gates.rust(Path('binary'), 'validate', Path('data'))


@unittest.skipUnless(os.environ.get('TACK_TEST_BINARY'), 'set TACK_TEST_BINARY for Rust integration checks')
class RustGateIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.binary = Path(os.environ['TACK_TEST_BINARY'])
        self.temporary = tempfile.TemporaryDirectory(prefix='tack-gate-test-')
        self.addCleanup(self.temporary.cleanup)
        directory = Path(self.temporary.name)
        cases = []

        def case(id, mode, target, source='synthetic', split='development'):
            question = {'type': mode, 'instructions': 'Select ' + target}
            if mode == 'choice':
                question['options'] = [{'id': x, 'description': x} for x in ('a', 'b')]
            elif mode == 'score':
                question['levels'] = [{'id': x, 'description': x, 'value': i} for i, x in enumerate(('a', 'b'))]
            labels = ('no', 'yes') if mode == 'yes_no' else ('a', 'b')
            return {'id': id, 'family': id, 'split': split,
                    'source': {'kind': source, 'dataset': source + '-fixture', 'revision': 'fixture', 'license': 'Apache-2.0', 'url': 'local:fixture'},
                    'request': {'version': 1, 'state': id, 'questions': {'q': question}},
                    'targets': {'q': {x: float(x == target) for x in labels}}}

        for mode in ('choice', 'score', 'yes_no'):
            base = case(mode, mode, 'no' if mode == 'yes_no' else 'a')
            cases.append(base)
            changed = copy.deepcopy(base)
            changed['id'] += '-changed'
            changed['request']['questions']['q']['instructions'] = 'Select the other label'
            changed['targets']['q'] = {x: 1.0 - value for x, value in base['targets']['q'].items()}
            changed['diagnostic'] = {'kind': 'changed_criteria', 'base_case_id': base['id'], 'question_id': 'q'}
            cases.append(changed)
            if mode == 'choice':
                ordered = copy.deepcopy(base)
                ordered['id'] += '-ordered'
                ordered['request']['questions']['q']['options'].reverse()
                ordered['diagnostic'] = {'kind': 'option_order', 'base_case_id': base['id'], 'question_id': 'q'}
                cases.append(ordered)
        cases.append(case('public', 'choice', 'a', source='public'))
        selected = directory / 'development.jsonl'
        gates.write_jsonl(selected, cases)
        # This value reproduces the old JSON reader's one-bit precision loss.
        confidence = 0.5697703406660524
        predictions = [{'case_id': item['id'], 'answers': {'q': {'probabilities': {
            label: confidence if value else 1.0 - confidence for label, value in item['targets']['q'].items()}, 'abstained': False}}}
                       for item in cases]
        path = directory / 'predictions.jsonl'
        gates.write_jsonl(path, predictions)
        report = gates.rust(self.binary, 'evaluate', selected, path)
        uniform = gates.core_report(gates.rust(self.binary, 'uniform', selected)['report'])
        for split in ('train', 'calibration', 'test'):
            cases.append(case(split, 'yes_no', 'no', split=split))
        source = directory / 'all.jsonl'
        gates.write_jsonl(source, cases)
        self.data = source.read_bytes()
        report['input_sha256'] = {'data': hashlib.sha256(self.data).hexdigest(), 'predictions': None}
        self.manifest = model_assets.load_manifest()
        model = 'qwen3-0.6b'
        pin = self.manifest['models'][model]
        self.scored = {'format': 'tack-development-scoring-v1', 'split': 'development', 'model': model,
                       'revision': pin['revision'], 'weights_sha256': pin['files']['model.safetensors']['sha256'],
                       'tokenizer_sha256': pin['files']['tokenizer.json']['sha256'],
                       'template_sha256': pin['files']['tokenizer_config.json']['sha256'],
                       'input_format': 'tack-single-question-json-label-v1', 'tokenizer_version': '0.23.2',
                       'score_format': 'tack-answer-sequence-logsum-v1', 'runtime': 'candle-0.11.0', 'device': 'cpu',
                       'precision': 'f32', 'cpu_backend': 'candle-gemm', 'calibrated': False, 'prefix_cache_reused': True,
                       'predictions': predictions, 'report': report, 'uniform_report': uniform}
        self.source = source

    def test_recomputes_authored_results_and_preserves_source_separation(self):
        result = gates.check(self.binary, self.data, self.scored, self.manifest)
        self.assertTrue(result['pilot_gates_pass'])
        self.assertEqual(result['development_cases'], 8)
        self.assertEqual(result['development_sources'], {'synthetic': 7, 'public': 1})
        self.assertEqual(result['digests'], self.scored['report']['digests'])

    def test_optional_confidence_support_binds_development_and_all_modes(self):
        result = gates.check(self.binary, self.data, self.scored, self.manifest,
                             require_confidence_support=True)
        support = result['confidence_support']
        self.assertTrue(result['pilot_gates_pass'])
        self.assertTrue(support['feasible'])
        self.assertEqual(support['split'], 'development')
        self.assertFalse(support['calibrated'])
        self.assertFalse(support['quality_accepted'])
        self.assertEqual(set(support['modes']), {'choice', 'score', 'yes_no'})
        self.assertEqual(support['digests'], result['digests'])
        self.assertEqual(support['requirements'], {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8})
        command = [sys.executable, str(Path(gates.__file__)), str(self.binary.resolve()),
                   str(self.source), '--require-confidence-support']
        checked = subprocess.run(command, input=json.dumps(self.scored), capture_output=True, text=True, timeout=30)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_confidence_gate_rejects_high_confidence_errors_that_pass_old_gates(self):
        cases = gates.admission.parse_records(self.data)
        public = next(case for case in cases if case['id'] == 'public')
        predictions = copy.deepcopy(self.scored['predictions'])
        predictions[-1]['answers']['q']['probabilities'] = {'a': 0.99, 'b': 0.01}
        for index in range(1, 10):
            case = copy.deepcopy(public)
            case['id'] = case['family'] = case['request']['state'] = f'public-{index}'
            cases.append(case)
            predictions.append({'case_id': case['id'], 'answers': {'q': {
                'probabilities': {'a': 0.01 if index == 9 else 0.99, 'b': 0.99 if index == 9 else 0.01},
                'abstained': False}}})
        directory = Path(self.temporary.name)
        source, selected, predicted = [directory / name for name in ('expanded.jsonl', 'expanded-dev.jsonl', 'expanded-pred.jsonl')]
        gates.write_jsonl(source, cases)
        gates.write_jsonl(selected, [case for case in cases if case['split'] == 'development'])
        gates.write_jsonl(predicted, predictions)
        data = source.read_bytes()
        scored = copy.deepcopy(self.scored)
        scored['predictions'] = predictions
        scored['report'] = gates.rust(self.binary, 'evaluate', selected, predicted)
        scored['report']['input_sha256'] = {'data': hashlib.sha256(data).hexdigest(), 'predictions': None}
        scored['uniform_report'] = gates.rust(self.binary, 'uniform', selected)['report']
        self.assertTrue(gates.check(self.binary, data, scored, self.manifest)['pilot_gates_pass'])
        result = gates.check(self.binary, data, scored, self.manifest, require_confidence_support=True)
        self.assertFalse(result['pilot_gates_pass'])
        self.assertFalse(result['confidence_support']['feasible'])
        command = [sys.executable, str(Path(gates.__file__)), str(self.binary.resolve()),
                   str(source), '--require-confidence-support']
        checked = subprocess.run(command, input=json.dumps(scored), capture_output=True, text=True, timeout=30)
        self.assertEqual(checked.returncode, 2, checked.stderr)

    def test_metal_metadata_is_schema_admitted_without_claiming_gpu_execution(self):
        scored = copy.deepcopy(self.scored)
        scored['device'] = 'metal'
        scored['cpu_backend'] = 'metal'
        result = gates.check(self.binary, self.data, scored, self.manifest)
        self.assertEqual(result['device'], 'metal')
        self.assertTrue(result['pilot_gates_pass'])
        for device, backend in [('metal', 'candle-gemm'), ('metal', 'apple-accelerate'),
                                ('cpu', 'metal')]:
            invalid = copy.deepcopy(scored)
            invalid['device'], invalid['cpu_backend'] = device, backend
            with self.assertRaisesRegex(ValueError, 'device/backend pair'):
                gates.check(self.binary, self.data, invalid, self.manifest)

    def test_trained_reports_keep_verified_lineage_and_reject_missing_export(self):
        pin = self.manifest['models'][self.scored['model']]
        identity = {'base_model': self.scored['model'], 'base_revision': pin['revision'],
                    'base_weights_sha256': pin['files']['model.safetensors']['sha256'],
                    'weights_sha256': '1' * 64, 'training_manifest_sha256': '2' * 64,
                    'data_sha256': '3' * 64, 'training_records_sha256': '4' * 64,
                    'training_tool_sha256': '5' * 64, 'quality_accepted': False}
        scored = copy.deepcopy(self.scored)
        scored['trained'] = identity
        scored['weights_sha256'] = identity['weights_sha256']
        native = gates.rust
        def with_verified_export(binary, *args):
            if args[0] == 'verify-trained':
                return identity
            return native(binary, *args)
        with patch.object(gates, 'rust', side_effect=with_verified_export):
            result = gates.check(self.binary, self.data, scored, self.manifest, Path('export'))
        self.assertEqual(result['trained'], identity)
        self.assertEqual(result['digests'], self.scored['report']['digests'])
        self.assertTrue(result['pilot_gates_pass'])
        # Use the real native verifier for the failure path. No weights are loaded.
        with self.assertRaisesRegex(ValueError, 'Rust check failed'):
            gates.check(self.binary, self.data, scored, self.manifest, Path(self.temporary.name))
        with self.assertRaises(ValueError):
            gates.check(self.binary, self.data, scored, self.manifest)

    def test_rejects_changed_metrics_digests_model_identity_and_case_selection(self):
        for change in ('metrics', 'digest', 'model', 'missing', 'test', 'abstention'):
            scored = copy.deepcopy(self.scored)
            if change == 'metrics':
                next(iter(scored['report']['groups'].values()))['accuracy'] = 0.123
            elif change == 'digest':
                scored['report']['digests']['predictions_sha256'] = '0' * 64
            elif change == 'model':
                scored['weights_sha256'] = '0' * 64
            elif change == 'missing':
                scored['predictions'].pop()
            elif change == 'test':
                scored['predictions'][0]['case_id'] = 'test'
            else:
                scored['predictions'][0]['answers']['q']['abstained'] = True
            with self.assertRaises(ValueError, msg=change):
                gates.check(self.binary, self.data, scored, self.manifest)

    def test_cli_distinguishes_failed_quality_from_invalid_evidence(self):
        predictions = copy.deepcopy(self.scored['predictions'])
        for prediction in predictions:
            probabilities = prediction['answers']['q']['probabilities']
            for label in probabilities:
                probabilities[label] = 1.0 / len(probabilities)
        directory = Path(self.temporary.name)
        selected = directory / 'development.jsonl'
        path = directory / 'uniform-predictions.jsonl'
        gates.write_jsonl(path, predictions)
        scored = copy.deepcopy(self.scored)
        scored['predictions'] = predictions
        scored['report'] = gates.rust(self.binary, 'evaluate', selected, path)
        scored['report']['input_sha256'] = self.scored['report']['input_sha256']
        command = [sys.executable, str(Path(gates.__file__)), str(self.binary.resolve()), str(self.source)]
        result = subprocess.run(command, input=json.dumps(scored), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(json.loads(result.stdout)['pilot_gates_pass'])
        scored['report']['input_sha256']['data'] = '0' * 64
        result = subprocess.run(command, input=json.dumps(scored), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, '')

    def test_cli_rejects_boolean_metrics_in_both_reports(self):
        command = [sys.executable, str(Path(gates.__file__)), str(self.binary.resolve()), str(self.source)]
        for section in ('report', 'uniform_report'):
            scored = copy.deepcopy(self.scored)
            metrics = next(iter(scored[section]['groups'].values()))
            metrics['coverage'] = True
            metrics['zero_target_probability'] = False
            result = subprocess.run(command, input=json.dumps(scored), capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1, (section, result.stderr))
            self.assertEqual(result.stdout, '', section)


if __name__ == '__main__':
    unittest.main()

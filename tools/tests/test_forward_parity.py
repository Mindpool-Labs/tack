import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_forward_parity as parity


@unittest.skipUnless(os.environ.get('TACK_TRAINING_TESTS'), 'set TACK_TRAINING_TESTS with pinned libraries')
class AdapterReferenceTests(unittest.TestCase):
    def test_reference_applies_verified_adapter_and_rejects_changed_metadata(self):
        import torch
        import lora
        from transformers import Qwen3Config, Qwen3ForCausalLM
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=16, hidden_size=4, intermediate_size=8,
                                           num_hidden_layers=1, num_attention_heads=1,
                                           num_key_value_heads=1, head_dim=4, attention_dropout=0.0)).eval()
        reference = copy.deepcopy(model)
        modules = lora.attach_lora(model, rank=1, alpha=2.0, seed=17)
        with torch.no_grad():
            for module in modules.values():
                module.lora_A.fill_(0.25)
                module.lora_B.fill_(0.5)
        pin = {'files': {'model.safetensors': {'sha256': 'a' * 64, 'size': 1, 'role': 'weights'}}}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            result = lora.save_adapter(model, folder / lora.ADAPTER_FILE_NAME)
            record = {'format': 'tack-lora-training-v1', 'adapter': result['config'],
                      'files': {lora.ADAPTER_FILE_NAME: result['file_pin']}}
            raw = json.dumps(record).encode()
            (folder / 'training.json').write_bytes(raw)
            trained = {'adapter': result['config'], 'training_manifest_sha256': hashlib.sha256(raw).hexdigest(),
                       'weights_sha256': lora.effective_weights_sha256('a' * 64, result['file_pin']['sha256'], result['config'])}
            parity.apply_reference_adapter(reference, folder, pin, trained)
            tokens = torch.tensor([[1, 2, 3]])
            with torch.inference_mode():
                torch.testing.assert_close(reference(tokens).logits, model(tokens).logits, rtol=0, atol=0)
            self.assertEqual(len([module for module in reference.modules() if isinstance(module, lora.LoRALinear)]), 2)
            (folder / 'training.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                parity.apply_reference_adapter(reference, folder, pin, trained)
            (folder / 'training.json').write_bytes(b'x' * 1_048_577)
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                parity.apply_reference_adapter(reference, folder, pin, trained)


class ForwardParityTests(unittest.TestCase):
    def test_device_backend_pairs_are_explicit(self):
        self.assertTrue(parity.valid_device_backend('cpu', 'candle-gemm'))
        self.assertTrue(parity.valid_device_backend('cpu', 'apple-accelerate'))
        self.assertTrue(parity.valid_device_backend('metal', 'metal'))
        for device, backend in [('metal', 'candle-gemm'), ('metal', 'apple-accelerate'),
                                ('cpu', 'metal'), ('cuda', 'cuda')]:
            self.assertFalse(parity.valid_device_backend(device, backend), (device, backend))

    def test_runtime_identity_checks_selected_device_backend_precision_and_weights(self):
        report = {'runtime': 'candle-0.11.0', 'device': 'metal', 'precision': 'f32',
                  'cpu_backend': 'metal', 'weights_sha256': 'weights'}
        parity.check_runtime_identity(report, 'metal', 'metal', 'weights')
        for field, value in [('device', 'cpu'), ('cpu_backend', 'candle-gemm'),
                             ('precision', 'f16'), ('weights_sha256', 'other')]:
            changed = {**report, field: value}
            with self.assertRaises(ValueError, msg=field):
                parity.check_runtime_identity(changed, 'metal', 'metal', 'weights')
        parity.check_runtime_identity({**report, 'device': 'cpu', 'cpu_backend': 'apple-accelerate'},
                                      'cpu', None, 'weights')

    def test_trained_profile_binds_verified_export_and_requires_explicit_model(self):
        manifest = {'models': {'candidate': {'revision': 'revision', 'files': {
            'model.safetensors': {'sha256': 'base', 'size': 10, 'role': 'weights'}}}}}
        identity = {'base_model': 'candidate', 'base_revision': 'revision',
                    'base_weights_sha256': 'base', 'weights_sha256': 'trained', 'quality_accepted': False}
        with patch.object(parity, 'verify_export', return_value=identity) as verify:
            profiles = parity.asset_profiles(Path('binary'), Path('export'), 'candidate', manifest, True)
            self.assertEqual(profiles, [('candidate', manifest['models']['candidate'], Path('export'), identity)])
            verify.assert_called_once_with(Path('binary'), Path('export'), 'candidate', manifest['models']['candidate'])
            with self.assertRaises(ValueError):
                parity.asset_profiles(Path('binary'), Path('export'), None, manifest, True)
        expected = [str(Path('binary').resolve()), 'check-forward-cached-trained', str(Path('export').resolve()), str(Path('requests').resolve())]
        self.assertEqual(parity.forward_command(Path('binary'), Path('export'), 'candidate', Path('requests'), True, True), expected)
        expected = [str(Path('binary').resolve()), 'check-forward', str(Path('root').resolve()), 'candidate', str(Path('requests').resolve())]
        self.assertEqual(parity.forward_command(Path('binary'), Path('root'), 'candidate', Path('requests'), False, False), expected)

    def test_verify_export_rejects_wrong_base_and_failed_native_verification(self):
        pin = {'revision': 'revision', 'files': {'model.safetensors': {'sha256': 'base', 'size': 10, 'role': 'weights'}}}
        identity = {'base_model': 'candidate', 'base_revision': 'revision',
                    'base_weights_sha256': 'base', 'weights_sha256': 'trained', 'quality_accepted': False}
        result = type('Result', (), {'returncode': 0, 'stdout': json.dumps(identity), 'stderr': ''})()
        with patch.object(parity.subprocess, 'run', return_value=result):
            self.assertEqual(parity.verify_export(Path('binary'), Path('export'), 'candidate', pin), identity)
            for field in ('base_model', 'base_revision', 'base_weights_sha256', 'quality_accepted'):
                bad = copy.deepcopy(identity)
                bad[field] = True if field == 'quality_accepted' else 'wrong'
                result.stdout = json.dumps(bad)
                with self.assertRaises(ValueError, msg=field):
                    parity.verify_export(Path('binary'), Path('export'), 'candidate', pin)
            result.returncode = 1
            result.stdout = ''
            with self.assertRaises(ValueError):
                parity.verify_export(Path('binary'), Path('export'), 'candidate', pin)

    def test_missing_lineage_and_changed_export_block_a_pass(self):
        identity = {'weights_sha256': 'weights', 'training_manifest_sha256': 'manifest'}
        parity.check_prepared_identity({'trained': identity}, identity)
        parity.check_prepared_identity({}, None)
        for prepared in ({}, {'trained': None}, {'trained': {**identity, 'weights_sha256': 'other'}}):
            with self.assertRaises(ValueError):
                parity.check_prepared_identity(prepared, identity)
        with self.assertRaises(ValueError):
            parity.check_prepared_identity({'trained': identity}, None)
        with patch.object(parity, 'verify_export', return_value=identity) as verify:
            parity.verify_unchanged_export(Path('binary'), Path('export'), 'candidate', {}, identity)
            verify.assert_called_once_with(Path('binary'), Path('export'), 'candidate', {})
        with patch.object(parity, 'verify_export', return_value={**identity, 'training_manifest_sha256': 'other'}):
            with self.assertRaisesRegex(ValueError, 'changed during parity'):
                parity.verify_unchanged_export(Path('binary'), Path('export'), 'candidate', {}, identity)

    def test_identity_comparison_preserves_json_types_and_rejects_nonfinite(self):
        self.assertTrue(parity.same_identity({'quality_accepted': False}, {'quality_accepted': False}))
        self.assertFalse(parity.same_identity({'quality_accepted': False}, {'quality_accepted': 0}))
        self.assertFalse(parity.same_identity({'digest': 'a'}, {'digest': 'b'}))
        with self.assertRaises(ValueError):
            parity.same_identity({'x': float('nan')}, {'x': float('nan')})

    def test_json_answer_encoding_preserves_literal_marker_and_escapes(self):
        label = 'Café "\\<|im_end|>\n'
        encoded = parity.encoded_json(label)
        self.assertNotIn('<', encoded)
        self.assertNotIn('>', encoded)
        self.assertEqual(json.loads(encoded), label)

    def test_comparison_gate_rejects_missing_nonfinite_and_wrong_values(self):
        self.assertAlmostEqual(parity.compare_vectors([1.0], [1.00001], 0.0001, 'fixture'), 0.00001)
        for actual, expected in [([], []), ([1.0], []), ([float('nan')], [1.0]), ([1.0], [float('inf')]), ([1.0], [2.0])]:
            with self.assertRaises(ValueError):
                parity.compare_vectors(actual, expected, 0.0001, 'fixture')

    def test_fixtures_keep_repeat_identical_and_variants_explicit(self):
        base, repeated, reordered, changed = parity.fixtures()
        self.assertEqual(repeated['questions']['choice'], base['questions']['choice'])
        self.assertEqual(repeated['state'], base['state'])
        expected = copy.deepcopy(repeated)
        expected['questions']['choice']['options'].reverse()
        self.assertEqual(reordered, expected)
        self.assertEqual(changed['state'], base['state'])
        self.assertNotEqual(changed['questions']['yes_no'], base['questions']['yes_no'])

    def test_wide_fixture_keeps_all_77_labels(self):
        requests = parity.fixtures(wide_labels=True)
        options = requests[-1]['questions']['wide']['options']
        self.assertEqual(len(options), 77)
        self.assertEqual(len({option['id'] for option in options}), 77)
        self.assertEqual(requests[:4], parity.fixtures())

    def test_cache_comparison_rejects_contamination(self):
        reference = {'inputs': [{'prepared': {'tokens': [1]}, 'questions': [{'score': 0.25}]}]}
        parity.compare_cached(reference, copy.deepcopy(reference))
        for change in ['prepared', 'questions']:
            cached = copy.deepcopy(reference)
            cached['inputs'][0][change] = []
            with self.assertRaises(ValueError):
                parity.compare_cached(reference, cached)

    def test_backend_comparison_enforces_fixed_gates_and_identity(self):
        label = {'label_id': 'yes', 'token_ids': [3, 9], 'probability': 0.5,
                 'target_logits': [1.0, 2.0], 'token_log_probabilities': [-1.0, -2.0], 'log_score': -3.0}
        reference = {'inputs': [{'prepared': {'tokens': [1]}, 'questions': [
            {'question_id': 'q', 'top_label': 'yes', 'labels': [label]}]}]}
        parity.compare_backends(reference, copy.deepcopy(reference))
        close = copy.deepcopy(reference)
        close['inputs'][0]['questions'][0]['labels'][0]['probability'] += 0.00001
        parity.compare_backends(reference, close)
        for field, value in [('probability', 0.6), ('target_logits', [1.01, 2.0]),
                             ('token_log_probabilities', [-1.01, -2.0]), ('log_score', -3.01),
                             ('token_ids', [4, 9]), ('label_id', 'other')]:
            wrong = copy.deepcopy(reference)
            wrong['inputs'][0]['questions'][0]['labels'][0][field] = value
            with self.assertRaises(ValueError):
                parity.compare_backends(reference, wrong)
        wrong = copy.deepcopy(reference)
        wrong['inputs'][0]['questions'][0]['top_label'] = 'no'
        with self.assertRaises(ValueError):
            parity.compare_backends(reference, wrong)


if __name__ == '__main__':
    unittest.main()

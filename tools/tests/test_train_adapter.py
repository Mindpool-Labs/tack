"""Focused adapter-training checks; optional training dependencies are gated."""

import contextlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_local
try:
    import lora
    import train_adapter
    TRAINING_IMPORT_ERROR = None
except ImportError as error:
    lora = None
    train_adapter = None
    TRAINING_IMPORT_ERROR = str(error)
TRAINING_AVAILABLE = TRAINING_IMPORT_ERROR is None


class CheckpointedAdapterTrainingMixin:
    @staticmethod
    def tiny_model(device='cpu'):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        return Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, attention_dropout=0.0,
            tie_word_embeddings=True, use_cache=False)).to(device)

    @staticmethod
    def example(weights):
        return [{
            'case_id': 'checkpoint-fixture', 'question_id': 'decision',
            'prompt_ids': [1, 2],
            'answers': [
                {'label_id': 'low', 'ids': [3, 2], 'weight': weights[0]},
                {'label_id': 'high', 'ids': [4, 5, 2], 'weight': weights[1]},
            ],
        }]

    def check_update_matches(self, weights, device='cpu'):
        import torch

        torch.manual_seed(101)
        initial = {name: value.detach().cpu().clone()
                   for name, value in self.tiny_model().state_dict().items()}
        ordinary = self.tiny_model(device)
        checkpointed = self.tiny_model(device)
        ordinary.load_state_dict(initial)
        checkpointed.load_state_dict(initial)
        lora.attach_lora(ordinary, rank=2, alpha=4.0, seed=17)
        lora.attach_lora(checkpointed, rank=2, alpha=4.0, seed=17)
        initial_adapters = lora.adapter_state_dict(ordinary)
        base_before = {name: value.detach().clone()
                       for name, value in checkpointed.named_parameters()
                       if not value.requires_grad}

        def run_and_capture(model, enabled):
            captured = {}
            original_clip = torch.nn.utils.clip_grad_norm_
            names = {id(parameter): name for name, parameter in model.named_parameters()}

            def capture(parameters, *args, **kwargs):
                parameters = list(parameters)
                captured.update({names[id(parameter)]: parameter.grad.detach().cpu().clone()
                                 for parameter in parameters if parameter.grad is not None})
                return original_clip(parameters, *args, **kwargs)

            with patch.object(torch.nn.utils, 'clip_grad_norm_', side_effect=capture):
                result = train_local.train_loop(
                    model, self.example(weights), steps=1, learning_rate=1e-3,
                    seed=23, objective=train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                    gradient_checkpointing=enabled)
            return result, captured

        ordinary_result, ordinary_gradients = run_and_capture(ordinary, False)
        checkpointed_result, checkpointed_gradients = run_and_capture(checkpointed, True)

        self.assertEqual(ordinary_result['steps'], 1)
        self.assertEqual(checkpointed_result['steps'], 1)
        self.assertAlmostEqual(ordinary_result['first_step_nll'],
                               checkpointed_result['first_step_nll'], places=6)
        self.assertEqual(ordinary_gradients.keys(), checkpointed_gradients.keys())
        self.assertTrue(ordinary_gradients)
        for name in ordinary_gradients:
            torch.testing.assert_close(ordinary_gradients[name],
                                       checkpointed_gradients[name],
                                       rtol=2e-4, atol=2e-6, msg=name)
        ordinary_adapters = lora.adapter_state_dict(ordinary)
        checkpointed_adapters = lora.adapter_state_dict(checkpointed)
        self.assertEqual(ordinary_adapters.keys(), checkpointed_adapters.keys())
        for name in ordinary_adapters:
            torch.testing.assert_close(ordinary_adapters[name],
                                       checkpointed_adapters[name],
                                       rtol=2e-4, atol=2e-6, msg=name)
        self.assertTrue(any(not torch.equal(initial_adapters[name], ordinary_adapters[name])
                            for name in ordinary_adapters))
        for name, value in checkpointed.named_parameters():
            if not value.requires_grad:
                torch.testing.assert_close(value, base_before[name], rtol=0, atol=0,
                                           msg=f'base parameter changed: {name}')

    def test_checkpointed_candidate_update_matches_for_hard_target(self):
        self.check_update_matches([1.0, 0.0])

    def test_checkpointed_candidate_update_matches_for_soft_target(self):
        self.check_update_matches([0.75, 0.25])

    def test_checkpointing_rejects_dropout_before_training(self):
        model = self.tiny_model()
        model.config.attention_dropout = 0.1
        lora.attach_lora(model, rank=2, alpha=4.0, seed=17)
        with self.assertRaisesRegex(ValueError, 'attention_dropout=0'):
            train_local.train_loop(
                model, self.example([1.0, 0.0]), steps=1, learning_rate=1e-3,
                seed=23, objective=train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                gradient_checkpointing=True)
        self.assertFalse(model.is_gradient_checkpointing)

    def test_worker_exports_adapter_only_and_keeps_base_file_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'base'
            source_model = self.tiny_model()
            source_model.save_pretrained(base, safe_serialization=True)
            source_hashes = {path.name: train_local.hash_file(path)
                             for path in base.iterdir() if path.is_file()}
            export = root / 'export'
            task = root / 'task.json'
            task.write_text(json.dumps({
                'folder': str(base), 'export': str(export),
                'examples': self.example([0.75, 0.25]), 'steps': 1,
                'learning_rate': 0.001, 'seed': 17, 'device': 'cpu',
                'objective': train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                'rank': 2, 'alpha': 4.0, 'gradient_checkpointing': True,
            }))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                train_adapter.worker(task)
            report = json.loads(output.getvalue())
            self.assertEqual(sorted(path.name for path in export.iterdir()),
                             ['adapter.safetensors'])
            self.assertEqual(source_hashes,
                             {path.name: train_local.hash_file(path)
                              for path in base.iterdir() if path.is_file()})
            self.assertEqual(report['losses']['steps'], 1)
            self.assertGreater(report['measurements']['trainable_parameters'], 0)
            self.assertGreater(report['measurements']['total_parameters'],
                               report['measurements']['trainable_parameters'])
            self.assertGreaterEqual(report['measurements']['elapsed_seconds'], 0.0)
            loaded = self.tiny_model()
            saved = report['adapter']
            modules = lora.load_adapter(loaded, export / 'adapter.safetensors',
                                        saved['file_pin'], saved['config'], seed=17)
            self.assertTrue(modules)
            self.assertTrue(all(parameter.device.type == 'cpu'
                                for parameter in loaded.parameters()))


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_TRAINING_TESTS'),
                     'set TACK_TRAINING_TESTS with pinned Python libraries')
class CheckpointedAdapterTrainingTests(CheckpointedAdapterTrainingMixin,
                                      unittest.TestCase):
    pass


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_TRAINING_TESTS'),
                     'set TACK_TRAINING_TESTS with pinned Python libraries')
class AdapterCliBoundaryTests(unittest.TestCase):
    def test_cli_defaults_and_model_choices(self):
        parser = train_adapter._parser()
        args = parser.parse_args(
            ['binary', 'dataset', 'models', '--model', 'qwen3-4b-instruct-2507',
             '--output', 'export', '--steps', '1', '--max-seconds', '30'])
        self.assertEqual(args.learning_rate, 0.0001)
        self.assertEqual(args.seed, 17)
        self.assertEqual(args.device, 'cpu')
        self.assertEqual(args.objective, 'candidate-distribution')
        self.assertEqual(args.rank, 8)
        self.assertEqual(args.alpha, 16.0)
        self.assertTrue(args.gradient_checkpointing)
        choices = next(action.choices for action in parser._actions
                       if action.dest == 'model')
        self.assertEqual(tuple(choices), train_adapter.MODELS)

    def create_cli_fixture(self, root):
        import hashlib
        from tokenizers import Tokenizer, models

        key = 'qwen3-0.6b'
        revision = 'a' * 40
        binary = root / 'tack'
        binary.write_text('native fixture')
        dataset = root / 'dataset.jsonl'
        source = {'kind': 'synthetic', 'dataset': 'fixture', 'revision': 'v1',
                  'license': 'Apache-2.0', 'url': 'local://fixture'}
        cases = []
        for split in ('train', 'development', 'calibration', 'test'):
            cases.append({'id': f'{split}-case', 'split': split, 'source': source,
                          'request': {'version': 1, 'state': {}, 'questions': {
                              'decision': {'type': 'choice', 'instructions': 'Choose one.',
                                           'options': [{'id': 'a', 'description': 'A'},
                                                       {'id': 'b', 'description': 'B'}]}}},
                          'targets': {'decision': {'a': 1.0, 'b': 0.0}}})
        dataset.write_text(''.join(json.dumps(case) + '\n' for case in cases))
        directory = root / 'models'
        folder = directory / key / revision
        folder.mkdir(parents=True)
        tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
        tokenizer.save(str(folder / 'tokenizer.json'))
        assets = {
            'config.json': b'{"model_type":"qwen3","eos_token_id":2,"max_position_embeddings":32}',
            'tokenizer_config.json': b'{}',
            'model.safetensors': b'pinned fixture weights',
        }
        for name, content in assets.items():
            (folder / name).write_bytes(content)
        pins = {}
        for path in folder.iterdir():
            content = path.read_bytes()
            pins[path.name] = {'size': len(content), 'sha256': hashlib.sha256(content).hexdigest(),
                               'role': 'weights' if path.name == 'model.safetensors' else 'metadata'}
        pin = {'revision': revision, 'files': pins}
        return binary, dataset, directory, key, pin, cases

    def run_mocked_cli(self, native_success, code_changed=False):
        import hashlib

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary, dataset, directory, key, pin, _cases = self.create_cli_fixture(root)
            output = root / 'published'
            events = []
            adapter_bytes = b'fake adapter safetensors bytes'
            adapter_pin = {'size': len(adapter_bytes),
                           'sha256': hashlib.sha256(adapter_bytes).hexdigest()}
            def worker_runner(command, _timeout, stderr=None):
                task = json.loads(Path(command[-1]).read_text())
                export = Path(task['export'])
                export.mkdir()
                (export / lora.ADAPTER_FILE_NAME).write_bytes(adapter_bytes)
                events.append('worker')
                result = {'losses': {'steps': 1, 'first_step_nll': 0.5,
                                     'last_step_nll': 0.4},
                          'adapter': {'config': {'format': lora.ADAPTER_FORMAT,
                                                 'rank': task['rank'],
                                                 'alpha': task['alpha'],
                                                 'targets': list(lora.TARGETS)},
                                      'file_pin': adapter_pin},
                          'measurements': {'trainable_parameters': 4,
                                           'total_parameters': 12,
                                           'elapsed_seconds': 1.0,
                                           'ru_maxrss_bytes': 100,
                                           'mps_current_allocated_bytes': None,
                                           'mps_driver_allocated_bytes': None}}
                return subprocess.CompletedProcess(command, 0, json.dumps(result), '')

            def native_runner(command, **kwargs):
                events.append(command[1])
                if command[1] == 'validate':
                    return subprocess.CompletedProcess(command, 0, json.dumps({
                        'splits': {'train': 1, 'development': 1,
                                   'calibration': 1, 'test': 1}}), '')
                self.assertFalse(output.exists(), 'publication started before native verification')
                if not native_success:
                    return subprocess.CompletedProcess(command, 1, '', 'rejected fixture')
                export = Path(command[2])
                record = json.loads((export / 'training.json').read_text())
                identity = {
                    'base_model': key, 'base_revision': pin['revision'],
                    'base_weights_sha256': train_adapter.model_assets.weights_sha256(pin),
                    'weights_sha256': lora.effective_weights_sha256(
                        train_adapter.model_assets.weights_sha256(pin), adapter_pin['sha256'],
                        record['adapter']),
                    'quality_accepted': False, 'adapter': record['adapter'],
                    'training_manifest_sha256': hashlib.sha256((export / 'training.json').read_bytes()).hexdigest(),
                }
                return subprocess.CompletedProcess(command, 0, json.dumps(identity), '')

            original_publish = train_local.publish_directory
            def publish(source, destination):
                events.append('publish')
                return original_publish(source, destination)

            argv = [str(binary), str(dataset), str(directory), '--model', key,
                    '--output', str(output), '--steps', '1', '--max-seconds', '30',
                    '--device', 'cpu', '--no-gradient-checkpointing']
            initial_code = train_adapter._training_code_hashes()
            changed_code = dict(initial_code, **{'lora.py': '0' * 64}) if code_changed else initial_code
            with patch.object(train_adapter, '_training_code_hashes', side_effect=[initial_code, changed_code]), \
                 patch.object(train_adapter.model_assets, 'load_manifest',
                              return_value={'models': {key: pin}}), \
                 patch.object(train_adapter.model_assets, 'verify_model'), \
                 patch.object(importlib.metadata, 'version',
                              side_effect=lambda name: train_adapter.VERSIONS[name]), \
                 patch.object(train_local, 'prepare_examples', return_value=[
                     {'case_id': 'train-case', 'question_id': 'decision',
                      'prompt_ids': [1], 'answers': [
                          {'label_id': 'a', 'ids': [2], 'weight': 1.0},
                          {'label_id': 'b', 'ids': [3], 'weight': 0.0}]}]), \
                 patch.object(train_local, 'run_training_worker', side_effect=worker_runner), \
                 patch.object(train_adapter.subprocess, 'run', side_effect=native_runner), \
                 patch.object(train_local, 'publish_directory', side_effect=publish), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                result = train_adapter.main(argv)
            published = output.exists()
            record = json.loads((output / 'training.json').read_text()) if published else None
            return result, published, events, record

    def test_cli_native_verification_precedes_exclusive_publication(self):
        result, published, events, record = self.run_mocked_cli(True)
        self.assertEqual(result, 0)
        self.assertTrue(published)
        self.assertEqual(events[-2:], ['verify-trained', 'publish'])
        self.assertEqual(record['format'], 'tack-lora-training-v1')
        self.assertEqual(record['gradient_checkpointing'], False)
        self.assertEqual(record['training_questions'], 1)
        self.assertEqual(record['objective'],
                         train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE)
        self.assertEqual(set(record['training_code_sha256']),
                         set(train_adapter.TRAINING_CODE_FILES))
        self.assertEqual(set(record['files']),
                         {'config.json', 'tokenizer.json', 'tokenizer_config.json',
                          'model.safetensors', 'adapter.safetensors'})

    def test_native_verification_failure_does_not_publish_output(self):
        result, published, events, record = self.run_mocked_cli(False)
        self.assertEqual(result, 1)
        self.assertFalse(published)
        self.assertNotIn('publish', events)

    def test_changed_training_code_does_not_publish_output(self):
        result, published, events, record = self.run_mocked_cli(True, code_changed=True)
        self.assertEqual(result, 1)
        self.assertFalse(published)
        self.assertNotIn('publish', events)
        self.assertNotIn('verify-trained', events)


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_TEST_BINARY'),
                     'set TACK_TEST_BINARY to the reviewed native binary')
class NativeAdapterExportTests(unittest.TestCase):
    def test_native_verifier_accepts_adapter_only_export_with_pinned_base(self):
        import torch
        from safetensors.torch import save

        binary = Path(os.environ['TACK_TEST_BINARY'])
        root = Path(__file__).resolve().parents[2]
        models_dir = root / 'data' / 'models'
        manifest = train_adapter.model_assets.load_manifest()
        key = 'qwen3-0.6b'
        pin = manifest['models'][key]
        train_adapter.model_assets.verify_model(manifest, key, models_dir,
                                                require_weights=True)
        folder = models_dir / key / pin['revision']
        config = json.loads((folder / 'config.json').read_text())
        rank = 2
        state = {}
        for layer in range(config['num_hidden_layers']):
            for projection, heads in (
                    ('q_proj', config['num_attention_heads']),
                    ('v_proj', config['num_key_value_heads'])):
                output = heads * config['head_dim']
                prefix = f'model.layers.{layer}.self_attn.{projection}'
                state[f'{prefix}.lora_A'] = torch.zeros(
                    rank, config['hidden_size'], dtype=torch.float32)
                state[f'{prefix}.lora_B'] = torch.zeros(
                    output, rank, dtype=torch.float32)
        adapter_config = {'format': lora.ADAPTER_FORMAT, 'rank': rank,
                          'alpha': 4.0, 'targets': list(lora.TARGETS)}
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / 'export'
            export.mkdir()
            adapter_bytes = save(state)
            adapter_path = export / lora.ADAPTER_FILE_NAME
            adapter_path.write_bytes(adapter_bytes)
            adapter = {'config': adapter_config,
                       'file_pin': train_local.hash_file(adapter_path)}
            files = train_adapter._link_base_files(folder, pin, export)
            files[lora.ADAPTER_FILE_NAME] = adapter['file_pin']
            source = {'kind': 'synthetic', 'dataset': 'fixture', 'revision': 'v1',
                      'license': 'Apache-2.0', 'url': 'local://fixture'}
            cases = [{'id': 'train-case', 'split': 'train', 'source': source,
                      'request': {'version': 1, 'state': {}, 'questions': {}},
                      'targets': {}}]
            args = SimpleNamespace(
                model=key, objective='candidate-distribution',
                gradient_checkpointing=True, learning_rate=0.0001,
                seed=17, max_seconds=30)
            record = train_adapter._training_record(
                args, pin, b'fixture data', cases, [{'case_id': 'train-case'}],
                {'steps': 1, 'first_step_nll': 0.5, 'last_step_nll': 0.4},
                adapter, files, 'cpu')
            (export / 'training.json').write_text(
                json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
            identity = train_adapter._verify_native(binary, export, key, pin, adapter)
            self.assertEqual(identity['base_model'], key)
            self.assertEqual(identity['adapter'], adapter_config)
            self.assertFalse(identity['quality_accepted'])


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_MPS_TRAINING_TESTS'),
                     'set TACK_MPS_TRAINING_TESTS on Apple Silicon')
class MpsCheckpointedAdapterTrainingTests(CheckpointedAdapterTrainingMixin, unittest.TestCase):
    # The CPU-only checks are covered by CheckpointedAdapterTrainingTests.
    test_checkpointed_candidate_update_matches_for_hard_target = None
    test_checkpointed_candidate_update_matches_for_soft_target = None
    test_checkpointing_rejects_dropout_before_training = None
    test_worker_exports_adapter_only_and_keeps_base_file_unchanged = None

    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.backends.mps.is_available():
            raise unittest.SkipTest('PyTorch MPS is not available')

    def test_checkpointed_candidate_update_matches_for_hard_target_on_mps(self):
        self.check_update_matches([1.0, 0.0], 'mps')

    def test_checkpointed_candidate_update_matches_for_soft_target_on_mps(self):
        self.check_update_matches([0.75, 0.25], 'mps')


if __name__ == '__main__':
    unittest.main()

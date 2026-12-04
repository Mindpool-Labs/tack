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
from unittest.mock import Mock, patch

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
    def test_public_synthetic_objective_is_adapter_cli_only(self):
        parser = train_adapter._parser()
        choices = next(action.choices for action in parser._actions
                       if action.dest == 'objective')
        self.assertIn('public-answer-synthetic-candidate', choices)
        self.assertNotIn('public-answer-synthetic-candidate', train_local.OBJECTIVE_CHOICES)
        self.assertEqual(train_local.validate_objective(
            train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE),
            train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE)

    def test_mixed_preparation_tags_public_and_synthetic_sources(self):
        from types import SimpleNamespace
        import hashlib

        pin = {'revision': 'v1', 'files': {'tokenizer.json': {'sha256': 'tokenizer'},
                                         'tokenizer_config.json': {'sha256': 'template'}}}

        class TokenizerStub:
            def token_to_id(self, _token): return 9
            def get_added_tokens_decoder(self): return {9: SimpleNamespace(special=True)}
            def encode(self, text, **_kwargs):
                if text == 'prompt':
                    return SimpleNamespace(ids=[1])
                return SimpleNamespace(ids=[int(json.loads(text).split('-')[-1]) + 20])

        def prepare(*args, **kwargs):
            request = json.loads(Path(args[0][-1]).read_text())
            return subprocess.CompletedProcess(args[0], 0, json.dumps({
                'model': 'fixture', 'revision': 'v1', 'format': 'tack-single-question-json-label-v1',
                'tokenizer_version': '0.23.2', 'tokenizer_sha256': 'tokenizer',
                'template_sha256': 'template',
                'questions': [{'question_id': key, 'messages': [{}, {'content': json.dumps({
                    'version': 1, 'state': request['state'], 'questions': {key: question}})}],
                    'prompt': 'prompt', 'token_ids': [1], 'token_count': 1,
                    'prompt_sha256': hashlib.sha256(b'prompt').hexdigest()}
                    for key, question in sorted(request['questions'].items())]}), '')

        source_public = {'kind': 'public', 'dataset': 'one', 'revision': 'v1',
                         'license': 'Apache-2.0', 'url': 'local://one'}
        source_synthetic = {'kind': 'synthetic', 'dataset': 'two', 'revision': 'v1',
                            'license': 'Apache-2.0', 'url': 'local://two'}
        cases = []
        for idx, source in enumerate((source_public, source_synthetic, source_public, source_synthetic)):
            labels = [f'label-{number}' for number in range(77 if idx == 0 else 2)]
            cases.append({'id': f'train-{idx}', 'split': 'train', 'source': source,
                'request': {'version': 1, 'state': {}, 'questions': {
                    'decision': {'type': 'choice', 'instructions': 'Choose.',
                                 'options': [{'id': label, 'description': label}
                                             for label in labels]}}},
                'targets': {'decision': {label: ((1.0 if number == (38 if idx == 0 else 0) else 0.0)
                                                  if idx < 2 else (0.25, 0.75)[number])
                                         for number, label in enumerate(labels)}}})
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train_local.subprocess, 'run', side_effect=prepare):
            root = Path(temporary)
            examples = train_local.prepare_examples(
                root / 'binary', root, 'fixture', pin, cases, TokenizerStub(),
                {'eos_token_id': 9, 'max_position_embeddings': 32}, root,
                objective='public-answer-synthetic-candidate-nll-v1')
        self.assertEqual([item['source_kind'] for item in examples],
                         ['public', 'synthetic', 'public', 'synthetic'])
        self.assertEqual(len(examples[0]['answers']), 1)
        self.assertEqual([answer['weight'] for answer in examples[0]['answers']], [1.0])
        self.assertEqual([answer['weight'] for answer in examples[1]['answers']], [1.0, 0.0])
        self.assertTrue(all('label_id' not in answer for answer in examples[0]['answers']))
        self.assertTrue(all('label_id' in answer for answer in examples[1]['answers']))
        self.assertEqual([answer['weight'] for answer in examples[2]['answers']], [0.25, 0.75])
        self.assertEqual([answer['weight'] for answer in examples[3]['answers']], [0.25, 0.75])
        self.assertTrue(all('label_id' not in answer for answer in examples[2]['answers']))
        self.assertTrue(all('label_id' in answer for answer in examples[3]['answers']))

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

    def test_mixed_examples_validate_before_any_model_forward(self):
        import torch

        class CountingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, 4))
                self.calls = 0

            def forward(self, input_ids, use_cache, logits_to_keep=0):
                self.calls += 1
                return SimpleNamespace(logits=self.weight[input_ids])

        valid = {'source_kind': 'public', 'prompt_ids': [0],
                 'answers': [{'ids': [1], 'weight': 1.0}]}
        invalids = [
            {**valid, 'source_kind': 'unknown'},
            {**valid, 'source_kind': 'public',
             'answers': [{'ids': [1], 'weight': 0.0}]},
            {**valid, 'source_kind': 'synthetic',
             'answers': [{'label_id': 'a', 'ids': [1], 'weight': 1.0}]},
        ]
        for bad in invalids:
            model = CountingModel()
            with self.subTest(kind=bad['source_kind']), self.assertRaises(ValueError):
                train_local.train_loop(
                    model, [valid, bad], steps=1, learning_rate=0.001, seed=1,
                    objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE)
            self.assertEqual(model.calls, 0)

    def test_public_answer_weight_cannot_exceed_one_within_sum_tolerance(self):
        with self.assertRaises(ValueError):
            train_local.validate_public_answers([{'ids': [1], 'weight': 1.0 + 1e-9}])

    def test_public_onehot_77_label_example_uses_one_forward(self):
        import torch

        class CountingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(80, 80))
                self.calls = 0

            def forward(self, input_ids, use_cache, logits_to_keep=0):
                self.calls += 1
                logits = self.weight[input_ids]
                return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)

        model = CountingModel()
        # Preparation for a public one-hot 77-label row keeps one positive answer.
        raw_answers = [{'ids': [index + 1, 2],
                        'weight': 1.0 if index == 38 else 0.0}
                       for index in range(77)]
        answers = [answer for answer in raw_answers if answer['weight'] > 0.0]
        self.assertEqual(len(raw_answers), 77)
        self.assertEqual(len(answers), 1)
        train_local.train_loop(
            model, [{'source_kind': 'public', 'prompt_ids': [0],
                     'answers': answers}],
            steps=1, learning_rate=0.001, seed=1,
            objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE)
        self.assertEqual(model.calls, 1)

    def check_mixed_update_matches_full_graph(self, device='cpu', checkpointing=False):
        import random
        import torch

        torch.manual_seed(101)
        initial = {name: value.detach().cpu().clone()
                   for name, value in self.tiny_model().state_dict().items()}
        actual = self.tiny_model(device)
        reference = self.tiny_model(device)
        actual.load_state_dict(initial)
        reference.load_state_dict(initial)
        lora.attach_lora(actual, rank=2, alpha=4.0, seed=17)
        lora.attach_lora(reference, rank=2, alpha=4.0, seed=17)
        examples = [
            {'source_kind': 'public', 'prompt_ids': [1, 2],
             'answers': [{'ids': [3, 2], 'weight': 1.0}]},
            {'source_kind': 'public', 'prompt_ids': [1, 2],
             'answers': [{'ids': [4, 2], 'weight': 0.25},
                         {'ids': [5, 6, 2], 'weight': 0.75}]},
            {'source_kind': 'synthetic', 'prompt_ids': [1, 2],
             'answers': [{'label_id': 'a', 'ids': [7, 2], 'weight': 0.2},
                         {'label_id': 'b', 'ids': [8, 9, 2], 'weight': 0.8}]},
            {'source_kind': 'synthetic', 'prompt_ids': [1, 2],
             'answers': [{'label_id': 'a', 'ids': [10, 2], 'weight': 1.0},
                         {'label_id': 'b', 'ids': [11, 2], 'weight': 0.0}]},
        ]
        seed = 23
        order = list(range(len(examples)))
        random.Random(seed).shuffle(order)

        frozen_before = {name: parameter.detach().cpu().clone()
                         for name, parameter in actual.named_parameters()
                         if not parameter.requires_grad}
        actual_grads = []
        names = {id(parameter): name for name, parameter in actual.named_parameters()}
        real_clip = torch.nn.utils.clip_grad_norm_

        def capture_actual(parameters, *args, **kwargs):
            parameters = list(parameters)
            raw = {names[id(parameter)]: parameter.grad.detach().cpu().clone()
                   for parameter in parameters if parameter.grad is not None}
            result = real_clip(parameters, *args, **kwargs)
            clipped = {names[id(parameter)]: parameter.grad.detach().cpu().clone()
                       for parameter in parameters if parameter.grad is not None}
            actual_grads.append((raw, clipped))
            return result

        actual_modes = []
        actual.register_forward_pre_hook(lambda *_: actual_modes.append(actual.training))
        with patch.object(torch.nn.utils, 'clip_grad_norm_', side_effect=capture_actual):
            actual_result = train_local.train_loop(
                actual, examples, steps=4, learning_rate=1e-3, seed=seed,
                objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                gradient_checkpointing=checkpointing)

        if checkpointing:
            reference.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            reference.train()
        else:
            reference.eval()
        optimizer = torch.optim.AdamW(
            [parameter for parameter in reference.parameters() if parameter.requires_grad],
            lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        reference_grads = []
        losses = []
        for index in order:
            example = examples[index]
            optimizer.zero_grad(set_to_none=True)
            nlls = []
            for answer in example['answers']:
                ids = example['prompt_ids'] + answer['ids']
                logits = reference(input_ids=torch.tensor([ids], device=device),
                                   use_cache=False, logits_to_keep=len(answer['ids']) + 1).logits
                nlls.append(train_local.sequence_nll(logits, 1, answer['ids']))
            if example['source_kind'] == 'public':
                loss = sum(answer['weight'] * nll
                           for answer, nll in zip(example['answers'], nlls))
            else:
                target = torch.tensor([answer['weight'] for answer in example['answers']],
                                      device=device)
                scores = -torch.stack(nlls)
                loss = -(target * torch.log_softmax(scores, dim=0)).sum()
            losses.append(float(loss.detach().cpu()))
            loss.backward()
            raw = {name: parameter.grad.detach().cpu().clone()
                for name, parameter in reference.named_parameters()
                if parameter.requires_grad and parameter.grad is not None}
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in reference.parameters() if parameter.requires_grad],
                1.0, error_if_nonfinite=True)
            clipped = {name: parameter.grad.detach().cpu().clone()
                for name, parameter in reference.named_parameters()
                if parameter.requires_grad and parameter.grad is not None}
            reference_grads.append((raw, clipped))
            optimizer.step()

        self.assertEqual(actual_result['steps'], 4)
        self.assertEqual(len(actual_grads), 4)
        for step, (observed_pair, expected_pair) in enumerate(zip(actual_grads, reference_grads)):
            for phase, observed, expected in zip(('raw', 'clipped'), observed_pair, expected_pair):
                self.assertEqual(observed.keys(), expected.keys())
                for name in expected:
                    torch.testing.assert_close(observed[name], expected[name],
                                               rtol=5e-4, atol=5e-6,
                                               msg=f'{phase} step {step} {name}')
        self.assertAlmostEqual(actual_result['first_step_nll'], losses[0], places=5)
        self.assertAlmostEqual(actual_result['last_step_nll'], losses[-1], places=5)
        for name, value in lora.adapter_state_dict(actual).items():
            torch.testing.assert_close(value, lora.adapter_state_dict(reference)[name],
                                       rtol=5e-4, atol=5e-6, msg=name)
        for name, parameter in actual.named_parameters():
            if not parameter.requires_grad:
                torch.testing.assert_close(parameter.detach().cpu(), frozen_before[name],
                                           rtol=0, atol=0, msg=name)
        if not checkpointing:
            self.assertTrue(actual_modes)
            self.assertFalse(any(actual_modes), 'mixed replay must run with dropout disabled')

    def test_mixed_public_synthetic_gradients_match_full_autograd_cpu(self):
        self.check_mixed_update_matches_full_graph()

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
    def test_cuda_oracle_harness_runs_shared_checks_on_cpu(self):
        # Exercise the opt-in class itself so missing helpers fail on Mac/CPU too.
        harness = CudaCheckpointedAdapterTrainingTests()
        harness.check_update_matches([1.0, 0.0], 'cpu')
        harness.check_update_matches([0.75, 0.25], 'cpu')
        harness.check_mixed_update_matches_full_graph('cpu', checkpointing=True)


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
        # Every pinned Qwen3 and Llama base takes an adapter; the list follows models.json.
        self.assertEqual(train_adapter.MODELS, ('qwen3-0.6b', 'qwen3-1.7b', 'qwen3-4b-instruct-2507',
                                               'smollm2-360m-instruct'))
        llama = parser.parse_args(
            ['binary', 'dataset', 'models', '--model', 'smollm2-360m-instruct',
             '--output', 'export', '--steps', '1', '--max-seconds', '30',
             '--objective', 'marker-choice'])
        self.assertEqual((llama.model, llama.objective), ('smollm2-360m-instruct', 'marker-choice'))
        device_choices = next(action.choices for action in parser._actions
                              if action.dest == 'device')
        self.assertEqual(tuple(device_choices), ('cpu', 'mps', 'cuda'))
        cuda_args = parser.parse_args(
            ['binary', 'dataset', 'models', '--model', 'qwen3-4b-instruct-2507',
             '--output', 'export', '--steps', '1', '--max-seconds', '30',
             '--device', 'cuda'])
        self.assertEqual(cuda_args.device, 'cuda')

    def test_full_weight_cli_still_rejects_cuda(self):
        argv = ['train_local.py', 'binary', 'dataset', 'models', '--model', 'qwen3-0.6b',
                '--output', 'export', '--steps', '1', '--max-seconds', '30',
                '--device', 'cuda']
        with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit) as error, \
                contextlib.redirect_stderr(io.StringIO()):
            train_local.main()
        self.assertEqual(error.exception.code, 2)

    def test_worker_task_routes_cuda_and_cuda_memory_is_measured(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'base'
            folder.mkdir()
            task = {
                'folder': str(folder), 'export': str(Path(temporary) / 'export'),
                'examples': [{'answers': [
                    {'label_id': 'a', 'ids': [3], 'weight': 1.0},
                    {'label_id': 'b', 'ids': [4], 'weight': 0.0}]}],
                'steps': 1, 'learning_rate': 0.0001, 'seed': 17,
                'device': 'cuda',
                'objective': train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                'rank': 8, 'alpha': 16.0, 'gradient_checkpointing': True,
            }
            train_adapter._validate_task(task)
            task_path = Path(temporary) / 'task.json'
            task_path.write_text(json.dumps(task))
            model_loader = Mock()
            cuda_unavailable = SimpleNamespace(
                is_available=Mock(return_value=False))
            torch_stub = SimpleNamespace(
                cuda=cuda_unavailable,
                backends=SimpleNamespace(cuda=SimpleNamespace(
                    matmul=SimpleNamespace(fp32_precision='tf32'))))
            transformers_stub = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=model_loader))
            with patch.dict(sys.modules, {'torch': torch_stub,
                                          'transformers': transformers_stub}):
                with self.assertRaisesRegex(ValueError, 'CUDA training device is unavailable'):
                    train_adapter.worker(task_path)
            model_loader.assert_not_called()
            cuda_unavailable.is_available.assert_called_once_with()

        cuda = SimpleNamespace(
            synchronize=Mock(),
            memory_allocated=Mock(return_value=101),
            max_memory_allocated=Mock(return_value=202),
            memory_reserved=Mock(return_value=303),
            max_memory_reserved=Mock(return_value=404),
        )
        measurements = train_adapter._memory_measurements(
            SimpleNamespace(cuda=cuda), 'cuda')
        self.assertEqual(measurements['cuda_current_allocated_bytes'], 101)
        self.assertEqual(measurements['cuda_peak_allocated_bytes'], 202)
        self.assertEqual(measurements['cuda_current_reserved_bytes'], 303)
        self.assertEqual(measurements['cuda_peak_reserved_bytes'], 404)
        cuda.synchronize.assert_called_once_with()
        cpu_measurements = train_adapter._memory_measurements(SimpleNamespace(), 'cpu')
        self.assertEqual(set(cpu_measurements), {
            'ru_maxrss_bytes', 'mps_current_allocated_bytes',
            'mps_driver_allocated_bytes'})
        mps = SimpleNamespace(synchronize=Mock(), current_allocated_memory=Mock(return_value=5),
                              driver_allocated_memory=Mock(return_value=6))
        mps_measurements = train_adapter._memory_measurements(
            SimpleNamespace(mps=mps), 'mps')
        self.assertEqual(set(mps_measurements), set(cpu_measurements))
        self.assertEqual(mps_measurements['mps_current_allocated_bytes'], 5)
        self.assertEqual(mps_measurements['mps_driver_allocated_bytes'], 6)
        mps.synchronize.assert_called_once_with()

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

    def run_mocked_cli(self, native_success, code_changed=False,
                       objective='candidate-distribution', public_order_epochs=False,
                       corrupt_schedule=False):
        import hashlib

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary, dataset, directory, key, pin, _cases = self.create_cli_fixture(root)
            if public_order_epochs:
                _cases[0]['source']['kind'] = 'public'
                dataset.write_text(''.join(json.dumps(case) + '\n' for case in _cases))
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
                result = {'losses': {'steps': task['steps'], 'first_step_nll': 0.5,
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
                if 'second_epoch_views' in task:
                    result['training_schedule'] = train_adapter._schedule_binding(task)
                    if corrupt_schedule:
                        result['training_schedule']['prepared_sha256'] = '0' * 64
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
            if objective != 'candidate-distribution':
                argv += ['--objective', objective]
            if public_order_epochs:
                argv[argv.index('--steps') + 1] = '2'
                argv += ['--public-order-epochs']
            initial_code = train_adapter._training_code_hashes(public_order_epochs)
            changed_code = dict(initial_code, **{'lora.py': '0' * 64}) if code_changed else initial_code
            prepared_calls = []
            def prepare(_binary, _directory, _model, _pin, cases, *_args, **_kwargs):
                prepared_calls.append(cases)
                if public_order_epochs:
                    self.assertEqual([case['split'] for case in cases], ['train'])
                    return [{'case_id': 'train-case', 'question_id': 'decision',
                             'source_kind': 'public', 'prompt_ids': [len(prepared_calls)],
                             'answers': [{'ids': [2], 'weight': 1.0}]}]
                return [{'case_id': 'train-case', 'question_id': 'decision',
                         'source_kind': 'synthetic', 'prompt_ids': [1], 'answers': [
                             {'label_id': 'a', 'ids': [2], 'weight': 1.0},
                             {'label_id': 'b', 'ids': [3], 'weight': 0.0}]}]
            with patch.object(train_adapter, '_training_code_hashes', side_effect=[initial_code, changed_code]), \
                 patch.object(train_adapter.model_assets, 'load_manifest',
                              return_value={'models': {key: pin}}), \
                 patch.object(train_adapter.model_assets, 'verify_model'), \
                 patch.object(importlib.metadata, 'version',
                              side_effect=lambda name: train_adapter.VERSIONS[name]), \
                 patch.object(train_local, 'prepare_examples', side_effect=prepare) as prepare_examples, \
                 patch.object(train_local, 'run_training_worker', side_effect=worker_runner), \
                 patch.object(train_adapter.subprocess, 'run', side_effect=native_runner), \
                 patch.object(train_local, 'publish_directory', side_effect=publish), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                result = train_adapter.main(argv)
                self.assertEqual(prepare_examples.call_args.kwargs.get('max_training_questions'), 3500)
            if public_order_epochs:
                self.assertEqual(len(prepared_calls), 2)
                first = prepared_calls[0][0]['request']['questions']['decision']['options']
                second = prepared_calls[1][0]['request']['questions']['decision']['options']
                self.assertNotEqual(first, second)
                self.assertEqual(sorted(first, key=lambda item: item['id']),
                                 sorted(second, key=lambda item: item['id']))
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
        self.assertEqual(record['input_format'], 'tack-single-question-json-label-v1')
        self.assertEqual(set(record['training_code_sha256']),
                         set(train_adapter.TRAINING_CODE_FILES))
        self.assertEqual(set(record['files']),
                         {'config.json', 'tokenizer.json', 'tokenizer_config.json',
                          'model.safetensors', 'adapter.safetensors'})

    def test_mixed_policy_is_recorded_by_adapter_cli(self):
        result, published, _events, record = self.run_mocked_cli(
            True, objective='public-answer-synthetic-candidate')
        self.assertEqual(result, 0)
        self.assertTrue(published)
        self.assertEqual(record['objective'],
                         train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE)

    def test_marker_choice_is_recorded_with_the_v2_input_format(self):
        result, published, events, record = self.run_mocked_cli(
            True, objective='marker-choice')
        self.assertEqual(result, 0)
        self.assertTrue(published)
        self.assertEqual(events[-2:], ['verify-trained', 'publish'])
        self.assertEqual(record['objective'], train_local.MARKER_CHOICE_OBJECTIVE)
        self.assertEqual(record['input_format'], 'tack-single-question-json-label-v2')
        self.assertNotIn('training_schedule', record)
        self.assertEqual(set(record['training_code_sha256']),
                         set(train_adapter.TRAINING_CODE_FILES))

    def test_worker_rejects_3501_examples_before_model_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / 'base'
            folder.mkdir()
            task = {
                'folder': str(folder), 'export': str(root / 'export'),
                'examples': [{}] * 3501, 'steps': 1, 'learning_rate': 0.0001,
                'seed': 17, 'device': 'cpu',
                'objective': train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                'rank': 8, 'alpha': 16.0, 'gradient_checkpointing': True,
            }
            task_path = root / 'task.json'
            task_path.write_text(json.dumps(task))
            model_loader = Mock()
            transformers_stub = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=model_loader))
            with patch.dict(sys.modules, {'transformers': transformers_stub}):
                with self.assertRaisesRegex(ValueError, 'at most 3500 training examples'):
                    train_adapter.worker(task_path)
            model_loader.assert_not_called()

    def test_public_order_schedule_is_bound_before_publication(self):
        result, published, _events, record = self.run_mocked_cli(
            True, objective='public-answer-synthetic-candidate', public_order_epochs=True)
        self.assertEqual(result, 0)
        self.assertTrue(published)
        self.assertEqual(record['training_schedule']['updates'], 2)
        self.assertEqual(record['training_schedule']['prepared_view_count'], 2)
        self.assertIn('public_order_epochs.py', record['training_code_sha256'])

    def test_mismatched_worker_schedule_prevents_publication(self):
        result, published, events, _record = self.run_mocked_cli(
            True, objective='public-answer-synthetic-candidate',
            public_order_epochs=True, corrupt_schedule=True)
        self.assertEqual(result, 1)
        self.assertFalse(published)
        self.assertNotIn('publish', events)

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
            for objective in ('candidate-distribution', 'public-answer-synthetic-candidate'):
                with self.subTest(objective=objective):
                    args = SimpleNamespace(
                        model=key, objective=objective,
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
    test_mixed_examples_validate_before_any_model_forward = None
    test_public_onehot_77_label_example_uses_one_forward = None

    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.backends.mps.is_available():
            raise unittest.SkipTest('PyTorch MPS is not available')

    def test_checkpointed_candidate_update_matches_for_hard_target_on_mps(self):
        self.check_update_matches([1.0, 0.0], 'mps')

    def test_checkpointed_candidate_update_matches_for_soft_target_on_mps(self):
        self.check_update_matches([0.75, 0.25], 'mps')

    def test_mixed_public_synthetic_gradients_match_full_autograd_mps(self):
        self.check_mixed_update_matches_full_graph('mps', checkpointing=True)


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_CUDA_TRAINING_TESTS'),
                     'set TACK_CUDA_TRAINING_TESTS on NVIDIA hardware')
class CudaCheckpointedAdapterTrainingTests(unittest.TestCase):
    tiny_model = staticmethod(CheckpointedAdapterTrainingMixin.tiny_model)
    example = staticmethod(CheckpointedAdapterTrainingMixin.example)
    check_update_matches = CheckpointedAdapterTrainingMixin.check_update_matches
    check_mixed_update_matches_full_graph = (
        CheckpointedAdapterTrainingMixin.check_mixed_update_matches_full_graph)

    @classmethod
    def setUpClass(cls):
        # An explicitly requested CUDA gate must fail if the device is absent.
        train_local.select_device('cuda')

    def test_checkpointed_hard_target_on_cuda(self):
        self.check_update_matches([1.0, 0.0], 'cuda')

    def test_checkpointed_soft_target_on_cuda(self):
        self.check_update_matches([0.75, 0.25], 'cuda')

    def test_mixed_gradients_match_full_autograd_on_cuda(self):
        self.check_mixed_update_matches_full_graph('cuda', checkpointing=True)


if __name__ == '__main__':
    unittest.main()

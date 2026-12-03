import json
import contextlib
import copy
import io
import math
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset
import train_local


class TrainingBoundaryTests(unittest.TestCase):
    def test_worker_runner_keeps_progress_on_stderr_and_json_on_stdout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stderr_path = root / 'worker.stderr'
            release_path = root / 'release'
            code = ('import json,pathlib,sys,time; '
                    'print("training progress: step=1/1 elapsed_seconds=0.1 '
                    'estimated_remaining_seconds=0.0",file=sys.stderr,flush=True); '
                    'release=pathlib.Path(sys.argv[1]); '
                    'deadline=time.monotonic()+3; '
                    'exec("while not release.exists() and time.monotonic()<deadline: time.sleep(0.01)"); '
                    'print(json.dumps({"steps":1}))')
            result_holder = []
            with stderr_path.open('w') as worker_stderr:
                worker = threading.Thread(target=lambda: result_holder.append(
                    train_local.run_training_worker(
                        [sys.executable, '-c', code, str(release_path)], 5,
                        stderr=worker_stderr)))
                worker.start()
                try:
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline and not stderr_path.read_text().strip():
                        time.sleep(0.01)
                    self.assertTrue(worker.is_alive(), 'worker ended before receiving the release signal')
                    self.assertIn('training progress: step=1/1', stderr_path.read_text())
                finally:
                    release_path.touch()
                    worker.join(timeout=5)
            self.assertFalse(worker.is_alive(), 'worker did not finish after release')
            self.assertEqual(len(result_holder), 1)
            result = result_holder[0]
            self.assertEqual(result.returncode, 0)
            self.assertEqual(json.loads(result.stdout), {'steps': 1})

    def test_preparation_accepts_2500_questions_and_rejects_2501(self):
        from types import SimpleNamespace
        import hashlib

        pin = {'revision': 'v1', 'files': {'tokenizer.json': {'sha256': 'tokenizer'},
                                         'tokenizer_config.json': {'sha256': 'template'}}}
        tokenizer = SimpleNamespace(token_to_id=lambda _: 2,
                                    get_added_tokens_decoder=lambda: {2: SimpleNamespace(special=True)},
                                    encode=lambda text, **kwargs: SimpleNamespace(ids=[3] if text == '"no"' else [1]))
        def prepare(*args, **kwargs):
            request = json.loads(Path(args[0][-1]).read_text())
            return subprocess.CompletedProcess(args[0], 0, json.dumps({
                'model': 'fixture', 'revision': 'v1', 'format': 'tack-single-question-json-label-v1',
                'tokenizer_version': '0.23.2', 'tokenizer_sha256': 'tokenizer', 'template_sha256': 'template',
                'questions': [{'question_id': key, 'messages': [{}, {'content': json.dumps({
                    'version': 1, 'state': request['state'], 'questions': {key: question}})}],
                    'prompt': 'prompt', 'token_ids': [1], 'token_count': 1,
                    'prompt_sha256': hashlib.sha256(b'prompt').hexdigest()}
                    for key, question in sorted(request['questions'].items())]}), '')
        def cases(count):
            result = []
            for start in range(0, count, 32):
                questions = {f'q-{index}': {'type': 'yes_no', 'instructions': 'Is it true?'}
                             for index in range(start, min(start + 32, count))}
                result.append({'id': str(start), 'split': 'train',
                               'request': {'version': 1, 'state': str(start), 'questions': questions},
                               'targets': {key: {'yes': 1.0, 'no': 0.0} for key in questions}})
            return result
        with tempfile.TemporaryDirectory() as temporary, patch.object(train_local.subprocess, 'run', side_effect=prepare):
            root = Path(temporary)
            arguments = (root / 'binary', root, 'fixture', pin)
            options = (tokenizer, {'eos_token_id': 2, 'max_position_embeddings': 32}, root)
            self.assertEqual(len(train_local.prepare_examples(*arguments, cases(2500), *options)), 2500)
            with self.assertRaisesRegex(ValueError, 'at most 2500 questions'):
                train_local.prepare_examples(*arguments, cases(2501), *options)

    def test_preparation_explicit_cap_accepts_3500_and_rejects_3501(self):
        from types import SimpleNamespace
        import hashlib

        pin = {'revision': 'v1', 'files': {'tokenizer.json': {'sha256': 'tokenizer'},
                                         'tokenizer_config.json': {'sha256': 'template'}}}
        tokenizer = SimpleNamespace(token_to_id=lambda _: 2,
                                    get_added_tokens_decoder=lambda: {2: SimpleNamespace(special=True)},
                                    encode=lambda text, **kwargs: SimpleNamespace(
                                        ids=[3] if text == '"no"' else [1]))

        def prepare(command, **kwargs):
            request = json.loads(Path(command[-1]).read_text())
            return subprocess.CompletedProcess(command, 0, json.dumps({
                'model': 'fixture', 'revision': 'v1', 'format': 'tack-single-question-json-label-v1',
                'tokenizer_version': '0.23.2', 'tokenizer_sha256': 'tokenizer', 'template_sha256': 'template',
                'questions': [{'question_id': key, 'messages': [{}, {'content': json.dumps({
                    'version': 1, 'state': request['state'], 'questions': {key: question}})}],
                    'prompt': 'prompt', 'token_ids': [1], 'token_count': 1,
                    'prompt_sha256': hashlib.sha256(b'prompt').hexdigest()}
                    for key, question in sorted(request['questions'].items())]}), '')

        def cases(count):
            return [{'id': str(i), 'split': 'train',
                     'request': {'version': 1, 'state': i, 'questions': {
                         'decision': {'type': 'yes_no', 'instructions': 'Is it true?'}}},
                     'targets': {'decision': {'yes': 1.0, 'no': 0.0}}}
                    for i in range(count)]

        with tempfile.TemporaryDirectory() as temporary, patch.object(
                train_local.subprocess, 'run', side_effect=prepare):
            root = Path(temporary)
            arguments = (root / 'binary', root, 'fixture', pin)
            options = (tokenizer, {'eos_token_id': 2, 'max_position_embeddings': 32}, root)
            kwargs = {'max_training_questions': 3500}
            self.assertEqual(len(train_local.prepare_examples(
                *arguments, cases(3500), *options, **kwargs)), 3500)
            with self.assertRaisesRegex(ValueError, 'at most 3500 questions'):
                train_local.prepare_examples(*arguments, cases(3501), *options, **kwargs)

    def test_preparation_rejects_invalid_explicit_cap_before_native_work(self):
        from types import SimpleNamespace

        tokenizer = SimpleNamespace()
        with patch.object(train_local.subprocess, 'run') as native_prepare:
            for invalid in (0, -1, 3501, True, 2.0):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    train_local.prepare_examples(
                        'binary', Path('.'), 'fixture', {}, [], tokenizer, {}, Path('.'),
                        max_training_questions=invalid)
            native_prepare.assert_not_called()

    def test_only_train_cases_are_selected_with_original_content(self):
        records = build_dataset.synthetic_cases(1)
        selected = train_local.train_cases(records)
        self.assertEqual(len(selected), 7)
        self.assertEqual(selected, [case for case in records if case['split'] == 'train'])
        reserved_ids = {case['id'] for case in records if case['split'] != 'train'}
        self.assertFalse(reserved_ids & {case['id'] for case in selected})
        with self.assertRaisesRegex(ValueError, 'no training'):
            train_local.train_cases([case for case in records if case['split'] != 'train'])
        with self.assertRaisesRegex(ValueError, 'duplicate training'):
            train_local.train_cases(selected + selected)

    def test_export_refuses_existing_directory_and_cleans_failed_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            source.mkdir()
            (source / 'model.safetensors').write_bytes(b'complete checkpoint')
            (source / 'training.json').write_text('{"complete":true}')
            output = root / 'output'
            train_local.publish_directory(source, output)
            self.assertEqual((output / 'model.safetensors').read_bytes(), b'complete checkpoint')
            with self.assertRaises(FileExistsError):
                train_local.publish_directory(source, output)
            with patch.object(train_local.os, 'link', side_effect=OSError('link failed')):
                with self.assertRaisesRegex(OSError, 'link failed'):
                    train_local.publish_directory(source, root / 'failed')
            self.assertFalse((root / 'failed').exists())

    def test_completion_marker_is_last_and_midway_failure_cleans_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'source'
            source.mkdir()
            for name in ('model.safetensors', 'config.json', 'training.json'):
                (source / name).write_text(name)
            output = Path(temporary) / 'output'
            link = train_local.os.link
            names = []
            def record(source, destination):
                names.append(Path(source).name)
                link(source, destination)
            with patch.object(train_local.os, 'link', side_effect=record):
                train_local.publish_directory(source, output)
            self.assertEqual(names[-1], 'training.json')
            names.clear()
            def fail_second(source, destination):
                if names:
                    raise OSError('second link failed')
                names.append(Path(source).name)
                link(source, destination)
            with patch.object(train_local.os, 'link', side_effect=fail_second):
                with self.assertRaises(OSError):
                    train_local.publish_directory(source, Path(temporary) / 'failed')
            self.assertFalse((Path(temporary) / 'failed').exists())


class TrainingDeviceCliTests(unittest.TestCase):
    def test_select_device_accepts_cuda_only_when_available(self):
        from types import SimpleNamespace

        available = Mock(return_value=True)
        matmul = SimpleNamespace(fp32_precision='tf32')
        torch_stub = SimpleNamespace(cuda=SimpleNamespace(is_available=available),
                                     backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
        with patch.dict(sys.modules, {'torch': torch_stub}):
            self.assertEqual(train_local.select_device('cuda'), 'cuda')
        available.assert_called_once_with()
        self.assertEqual(matmul.fp32_precision, 'ieee')

    def test_select_device_rejects_unavailable_cuda_without_fallback(self):
        from types import SimpleNamespace

        available = Mock(return_value=False)
        matmul = SimpleNamespace(fp32_precision='tf32')
        torch_stub = SimpleNamespace(cuda=SimpleNamespace(is_available=available),
                                     backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
        with patch.dict(sys.modules, {'torch': torch_stub}):
            with self.assertRaisesRegex(ValueError, 'CUDA training device is unavailable'):
                train_local.select_device('cuda')
        available.assert_called_once_with()
        self.assertEqual(matmul.fp32_precision, 'tf32')

    def test_cpu_and_mps_selection_leave_cuda_precision_unchanged(self):
        from types import SimpleNamespace

        matmul = SimpleNamespace(fp32_precision='tf32')
        torch_stub = SimpleNamespace(
            cuda=SimpleNamespace(is_available=Mock(return_value=True)),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul),
                                     mps=SimpleNamespace(is_available=Mock(return_value=True))))
        with patch.dict(sys.modules, {'torch': torch_stub}), \
                patch.dict(os.environ, {'PYTORCH_ENABLE_MPS_FALLBACK': '0'}):
            self.assertEqual(train_local.select_device('cpu'), 'cpu')
            self.assertEqual(train_local.select_device('mps'), 'mps')
        self.assertEqual(matmul.fp32_precision, 'tf32')

    def run_mps_request(self, available, fallback):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / 'unread-dataset.jsonl'
            output = root / 'output'
            argv = ['train_local.py', 'unused-binary', str(dataset), str(root / 'models'),
                    '--model', 'qwen3-0.6b', '--output', str(output), '--steps', '1',
                    '--max-seconds', '3', '--device', 'mps']
            is_available = Mock(return_value=available)
            torch_stub = SimpleNamespace(backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=is_available)))
            stderr = io.StringIO()
            with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'torch': torch_stub}), \
                 patch.dict(os.environ, {'PYTORCH_ENABLE_MPS_FALLBACK': fallback}), \
                 patch.object(train_local.importlib.metadata, 'version',
                              side_effect=train_local.VERSIONS.__getitem__), \
                 patch.object(train_local.model_assets, 'load_manifest') as load_manifest, \
                 patch.object(train_local.model_assets, 'verify_model') as verify_model, \
                 patch.object(train_local, 'prepare_examples') as prepare_examples, \
                 patch.object(train_local.subprocess, 'run') as run, \
                 patch.object(Path, 'open', side_effect=AssertionError('dataset must not be read')), \
                 contextlib.redirect_stderr(stderr):
                result = train_local.main()

            self.assertEqual(result, 1)
            self.assertEqual(load_manifest.call_count, 0)
            self.assertEqual(verify_model.call_count, 0)
            self.assertEqual(prepare_examples.call_count, 0)
            self.assertEqual(run.call_count, 0)
            return stderr.getvalue(), is_available

    def test_explicit_mps_without_available_backend_fails_before_file_access(self):
        stderr, is_available = self.run_mps_request(False, '0')
        self.assertIn('MPS', stderr)
        self.assertIn('available', stderr.lower())
        is_available.assert_called()

    def test_explicit_mps_rejects_pytorch_cpu_fallback(self):
        stderr, _ = self.run_mps_request(True, '1')
        self.assertIn('fallback', stderr.lower())

    def test_worker_rechecks_mps_fallback_before_model_load(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            task = Path(temporary) / 'task.json'
            task.write_text(json.dumps({'device': 'mps'}))
            model_loader = Mock()
            torch_stub = SimpleNamespace(backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=Mock(return_value=True))))
            transformers_stub = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=model_loader))
            with patch.dict(sys.modules, {
                    'torch': torch_stub, 'transformers': transformers_stub}), \
                 patch.dict(os.environ, {'PYTORCH_ENABLE_MPS_FALLBACK': '1'}):
                with self.assertRaisesRegex(ValueError, 'fallback'):
                    train_local.worker(task)
            model_loader.assert_not_called()

    def test_cpu_default_ignores_mps_fallback_setting(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / 'models' / 'qwen3-0.6b' / ('1' * 40)
            model_dir.mkdir(parents=True)
            (model_dir / 'config.json').write_text('{}')
            dataset = root / 'dataset.jsonl'
            argv = ['train_local.py', 'unused-binary', str(dataset), str(root / 'models'),
                    '--model', 'qwen3-0.6b', '--output', str(root / 'output'),
                    '--steps', '1', '--max-seconds', '3']

            class TokenizerStub:
                @staticmethod
                def from_file(path):
                    return TokenizerStub()

                def no_padding(self):
                    pass

                def no_truncation(self):
                    pass

            tokenizers_stub = SimpleNamespace(Tokenizer=TokenizerStub)
            torch_stub = SimpleNamespace(backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=Mock(return_value=True))))
            manifest = {'models': {'qwen3-0.6b': {'revision': '1' * 40}}}
            stderr = io.StringIO()
            original_open = Path.open

            def stop_at_dataset(path, *args, **kwargs):
                if path == dataset:
                    raise OSError('dataset reached')
                return original_open(path, *args, **kwargs)

            with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {
                    'torch': torch_stub, 'tokenizers': tokenizers_stub}), \
                 patch.dict(os.environ, {'PYTORCH_ENABLE_MPS_FALLBACK': '1'}), \
                 patch.object(train_local.importlib.metadata, 'version',
                              side_effect=train_local.VERSIONS.__getitem__), \
                 patch.object(train_local.model_assets, 'load_manifest', return_value=manifest) as load_manifest, \
                 patch.object(train_local.model_assets, 'verify_model') as verify_model, \
                 patch.object(Path, 'open', new=stop_at_dataset), \
                 contextlib.redirect_stderr(stderr):
                result = train_local.main()

            self.assertEqual(result, 1)
            self.assertIn('dataset reached', stderr.getvalue())
            self.assertNotIn('fallback', stderr.getvalue().lower())
            load_manifest.assert_called_once()
            verify_model.assert_called_once()


class TrainingObjectiveBoundaryTests(unittest.TestCase):
    def test_cli_rejects_unknown_objective_before_data_access(self):
        argv = ['train_local.py', 'unused-binary', 'missing.jsonl', 'missing-models',
                '--model', 'qwen3-0.6b', '--output', 'unused-output', '--steps', '1',
                '--max-seconds', '1', '--objective', 'unknown']
        with patch.object(sys, 'argv', argv), patch.object(Path, 'open',
                                                          side_effect=AssertionError('dataset read')):
            with self.assertRaises(SystemExit) as raised:
                train_local.main()
        self.assertEqual(raised.exception.code, 2)

    def test_worker_objective_propagates_and_old_task_defaults(self):
        from types import SimpleNamespace

        class TinyModel:
            def to(self, _device):
                return self

            def eval(self):
                return self

            def save_pretrained(self, folder, **_kwargs):
                output = Path(folder)
                output.mkdir(parents=True)
                (output / 'model.safetensors').write_bytes(b'fixture')

        for task_objective, expected in (
                (None, train_local.ANSWER_TOKEN_OBJECTIVE),
                ('complete-candidate-distribution-nll-v1',
                 'complete-candidate-distribution-nll-v1')):
            with self.subTest(objective=task_objective), tempfile.TemporaryDirectory() as temporary:
                task = {'folder': temporary, 'export': str(Path(temporary) / 'export'),
                        'examples': [], 'steps': 1, 'learning_rate': 0.001, 'seed': 17}
                if task_objective is not None:
                    task['objective'] = task_objective
                task_path = Path(temporary) / 'task.json'
                task_path.write_text(json.dumps(task))
                torch_stub = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock(),
                                             manual_seed=Mock(), float32='float32')
                model_loader = Mock(return_value=TinyModel())
                transformers_stub = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
                    from_pretrained=model_loader))
                stdout = io.StringIO()
                with patch.dict(sys.modules, {'torch': torch_stub,
                                               'transformers': transformers_stub}), \
                     patch.object(train_local, 'train_loop', return_value={
                         'steps': 1, 'first_step_nll': 1.0, 'last_step_nll': 0.5}) as loop, \
                     contextlib.redirect_stdout(stdout):
                    train_local.worker(task_path)
                self.assertEqual(loop.call_args.kwargs['objective'], expected)
                self.assertEqual(json.loads(stdout.getvalue())['steps'], 1)
                model_loader.assert_called_once()

    def test_worker_rejects_unknown_objective_before_model_load(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temporary:
            task_path = Path(temporary) / 'task.json'
            task_path.write_text(json.dumps({'objective': 'unknown'}))
            model_loader = Mock()
            transformers_stub = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=model_loader))
            with patch.dict(sys.modules, {'transformers': transformers_stub}):
                with self.assertRaisesRegex(ValueError, 'objective'):
                    train_local.worker(task_path)
            model_loader.assert_not_called()

    def test_cli_objective_is_bound_into_task_and_manifest(self):
        from types import SimpleNamespace

        class TokenizerStub:
            @staticmethod
            def from_file(_path):
                return TokenizerStub()

            def no_padding(self):
                pass

            def no_truncation(self):
                pass

        for cli_value, expected in (
                (None, train_local.ANSWER_TOKEN_OBJECTIVE),
                ('candidate-distribution', 'complete-candidate-distribution-nll-v1')):
            with self.subTest(objective=cli_value), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                model_dir = root / 'models' / 'qwen3-0.6b' / ('1' * 40)
                model_dir.mkdir(parents=True)
                (model_dir / 'config.json').write_text('{}')
                dataset = root / 'dataset.jsonl'
                dataset.write_text(''.join(json.dumps(case) + '\n'
                                              for case in build_dataset.synthetic_cases(1)))
                output = root / 'output'
                argv = ['train_local.py', 'unused-binary', str(dataset), str(root / 'models'),
                        '--model', 'qwen3-0.6b', '--output', str(output), '--steps', '1',
                        '--max-seconds', '3']
                if cli_value is not None:
                    argv += ['--objective', cli_value]
                manifest = {'models': {'qwen3-0.6b': {
                    'revision': '1' * 40,
                    'files': {'model.safetensors': {'sha256': 'a' * 64}}}}}
                validation = subprocess.CompletedProcess(
                    [], 0, json.dumps({'splits': dict.fromkeys(
                        ('train', 'development', 'calibration', 'test'), 1)}), '')
                captured = {}

                def run_worker(command, _timeout, stderr=None):
                    self.assertIsNone(stderr)
                    task = json.loads(Path(command[-1]).read_text())
                    captured['task_objective'] = task['objective']
                    export = Path(task['export'])
                    export.mkdir()
                    (export / 'model.safetensors').write_bytes(b'fixture')
                    return subprocess.CompletedProcess(
                        command, 0, json.dumps({'steps': 1, 'first_step_nll': 1.0,
                                                'last_step_nll': 0.5}), '')

                stdout = io.StringIO()
                with patch.object(sys, 'argv', argv), \
                     patch.object(train_local.importlib.metadata, 'version',
                                  side_effect=train_local.VERSIONS.__getitem__), \
                     patch.object(train_local.model_assets, 'load_manifest', return_value=manifest), \
                     patch.object(train_local.model_assets, 'verify_model'), \
                     patch.dict(sys.modules, {'tokenizers': SimpleNamespace(Tokenizer=TokenizerStub)}), \
                     patch.object(train_local.subprocess, 'run', return_value=validation), \
                     patch.object(train_local, 'prepare_examples', return_value=[{
                         'case_id': 'train', 'question_id': 'q', 'prompt_ids': [1],
                         'answers': [{'label_id': 'yes', 'ids': [2], 'weight': 1.0}]}]), \
                     patch.object(train_local, 'run_training_worker', side_effect=run_worker), \
                     contextlib.redirect_stdout(stdout):
                    self.assertEqual(train_local.main(), 0)
                summary = json.loads(stdout.getvalue())
                self.assertEqual(captured['task_objective'], expected)
                self.assertEqual(summary['objective'], expected)


@unittest.skipUnless(os.environ.get('TACK_TRAINING_TESTS'), 'set TACK_TRAINING_TESTS with pinned Python libraries')
class TrainingGradientTests(unittest.TestCase):
    def test_train_loop_emits_bounded_flushed_progress_before_completion(self):
        import torch
        from types import SimpleNamespace

        class ProgressStream(io.StringIO):
            def __init__(self):
                super().__init__()
                self.flushed = False

            def flush(self):
                self.flushed = True
                super().flush()

        progress = ProgressStream()

        class ProgressLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rows = torch.nn.Parameter(torch.zeros((1, 4, 3)))
                self.calls = 0

            def forward(self, input_ids, use_cache, logits_to_keep=0):
                self.calls += 1
                if self.calls == 2:
                    self.assert_progress_arrived()
                rows = self.rows if not logits_to_keep else self.rows[:, -logits_to_keep:]
                return SimpleNamespace(logits=rows)

            def assert_progress_arrived(self):
                self_outer.assertTrue(progress.flushed)
                self_outer.assertRegex(progress.getvalue(), r"step=1/52\b")

        self_outer = self
        model = ProgressLogits()
        stdout = io.StringIO()
        example = {'prompt_ids': [2, 2], 'answers': [{'ids': [0, 2], 'weight': 1.0}]}
        with patch.object(train_local.sys, 'stderr', progress), contextlib.redirect_stdout(stdout):
            result = train_local.train_loop(model, [example], 52, 0.001, 17)

        self.assertEqual(result['steps'], 52)
        self.assertEqual(stdout.getvalue(), '')
        lines = progress.getvalue().splitlines()
        parsed = [re.fullmatch(
            r"training progress: step=(\d+)/52 elapsed_seconds=([0-9]+(?:\.[0-9]+)?) "
            r"estimated_remaining_seconds=([0-9]+(?:\.[0-9]+)?)", line) for line in lines]
        self.assertTrue(all(parsed), lines)
        self.assertEqual([int(match.group(1)) for match in parsed], [1, 25, 50, 52])
        self.assertTrue(all(float(match.group(2)) >= 0 and float(match.group(3)) >= 0
                            for match in parsed))
        self.assertEqual(float(parsed[-1].group(3)), 0.0)

    def assert_full_and_projected_gradients_match(self, device):
        import torch
        from transformers import (LlamaConfig, LlamaForCausalLM, Qwen3Config,
                                  Qwen3ForCausalLM)

        configs = (
            (LlamaForCausalLM, LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                           num_hidden_layers=1, num_attention_heads=2,
                                           num_key_value_heads=2, max_position_embeddings=32,
                                           eos_token_id=2, bos_token_id=1, dropout=0.0)),
            (Qwen3ForCausalLM, Qwen3Config(vocab_size=16, hidden_size=16, intermediate_size=32,
                                           num_hidden_layers=1, num_attention_heads=2,
                                           num_key_value_heads=1, max_position_embeddings=32,
                                           eos_token_id=2, bos_token_id=1, attention_dropout=0.0)),
        )
        scenarios = (
            ([3], [([2], 1.0)]),
            ([3, 5, 6], [([7, 8, 2], 1.0)]),
            ([4, 5, 6], [([8, 2], 0.25), ([9, 10, 2], 0.75)]),
        )
        for model_class, config in configs:
            with self.subTest(model=model_class.__name__, device=device):
                config._attn_implementation = 'eager'
                torch.manual_seed(193)
                reference = model_class(config).to(device)
                projected = copy.deepcopy(reference)
                reference.train()
                projected.train()
                reference.zero_grad(set_to_none=True)
                projected.zero_grad(set_to_none=True)
                projected_input_lengths = []
                projected_head_lengths = []

                def record_head_input(_module, args):
                    projected_head_lengths.append(args[0].shape[1])

                hook = projected.lm_head.register_forward_pre_hook(record_head_input)
                try:
                    for prompt_ids, answers in scenarios:
                        for answer_ids, weight in answers:
                            tokens = torch.tensor([prompt_ids + answer_ids], dtype=torch.long,
                                                  device=device)
                            full_logits = reference(input_ids=tokens, use_cache=False).logits
                            full_loss = train_local.sequence_nll(
                                full_logits, len(prompt_ids), answer_ids) * weight
                            projected_input_lengths.append(tokens.shape[1])
                            projected_logits = projected(
                                input_ids=tokens, use_cache=False,
                                logits_to_keep=len(answer_ids) + 1).logits
                            self.assertEqual(projected_logits.shape[1], len(answer_ids) + 1)
                            projected_loss = train_local.sequence_nll(
                                projected_logits, 1, answer_ids) * weight
                            torch.testing.assert_close(projected_loss, full_loss,
                                                       rtol=1e-4, atol=1e-5)
                            full_loss.backward()
                            projected_loss.backward()
                finally:
                    hook.remove()

                self.assertEqual(projected_input_lengths,
                                 [len(prompt) + len(answer) for prompt, answers in scenarios
                                  for answer, _weight in answers])
                self.assertEqual(projected_head_lengths,
                                 [len(answer) + 1 for _prompt, answers in scenarios
                                  for answer, _weight in answers])
                reference_params = dict(reference.named_parameters())
                projected_params = dict(projected.named_parameters())
                self.assertEqual(reference_params.keys(), projected_params.keys())
                for name in reference_params:
                    with self.subTest(model=model_class.__name__, parameter=name, device=device):
                        self.assertIsNotNone(reference_params[name].grad, name)
                        self.assertIsNotNone(projected_params[name].grad, name)
                        torch.testing.assert_close(projected_params[name].grad,
                                                   reference_params[name].grad,
                                                   rtol=1e-4, atol=1e-5)

    def test_suffix_projection_matches_full_logits_loss_and_all_gradients(self):
        self.assert_full_and_projected_gradients_match('cpu')

    def test_soft_targets_have_target_weighted_gradients(self):
        import torch
        from types import SimpleNamespace
        class FixedLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rows = torch.nn.Parameter(torch.zeros((1,4,3)))
                self.calls = []
            def forward(self, input_ids, use_cache, logits_to_keep=0):
                self.calls.append((input_ids.shape[1], logits_to_keep))
                rows = self.rows if not logits_to_keep else self.rows[:, -logits_to_keep:]
                return SimpleNamespace(logits=rows)
        model = FixedLogits()
        examples = [{'prompt_ids':[2,2], 'answers':[
            {'ids':[0,2], 'weight':0.25}, {'ids':[1,2], 'weight':0.75}
        ]}]
        train_local.train_loop(model,examples,1,0.001,17)
        self.assertEqual(model.calls, [(4, 3), (4, 3)])
        expected = torch.tensor([[[0,0,0], [1/3-0.25,1/3-0.75,1/3], [1/3,1/3,1/3-1], [0,0,0]]])
        torch.testing.assert_close(model.rows.grad,expected,rtol=0,atol=1e-6)

    def assert_candidate_distribution_matches_full_graph(self, device):
        import torch
        from types import SimpleNamespace

        class TinyCausalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(16, 8)
                self.dropout = torch.nn.Dropout(0.4)
                self.lm_head = torch.nn.Linear(8, 16)

            def forward(self, input_ids, use_cache, logits_to_keep=0):
                logits = self.lm_head(self.dropout(self.embedding(input_ids)))
                if logits_to_keep:
                    logits = logits[:, -logits_to_keep:]
                return SimpleNamespace(logits=logits)

        scenarios = (
            ([1, 2], [('alpha', [4, 6, 2], 1.0), ('beta', [4, 7, 8, 2], 0.0)]),
            ([1, 2], [('alpha', [4, 6, 2], 0.2),
                      ('beta', [4, 7, 8, 2], 0.3), ('gamma', [9, 2], 0.500000005)]),
        )
        for case_index, (prompt_ids, candidates) in enumerate(scenarios):
            with self.subTest(device=device, candidates=len(candidates)):
                torch.manual_seed(193 + case_index)
                reference = TinyCausalModel().to(device).eval()
                replayed = copy.deepcopy(reference)
                weights = torch.tensor([weight for _label, _ids, weight in candidates],
                                       dtype=torch.float64 if device == 'cpu' else torch.float32,
                                       device=device)
                candidate_scores = []
                for _label, answer_ids, _weight in candidates:
                    tokens = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=device)
                    logits = reference(input_ids=tokens, use_cache=False).logits
                    nll = train_local.sequence_nll(logits, len(prompt_ids), answer_ids)
                    candidate_scores.append(-nll)
                scores = torch.stack(candidate_scores)
                if device == 'cpu':
                    scores = scores.to(dtype=torch.float64)
                expected_loss = -(weights * torch.log_softmax(scores, dim=0)).sum()
                expected_loss.backward()
                reference_raw_grads = {
                    name: parameter.grad.detach().clone()
                    for name, parameter in reference.named_parameters()
                }
                torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0, error_if_nonfinite=True)

                example = {'prompt_ids': prompt_ids, 'answers': [
                    {'label_id': label, 'ids': answer_ids, 'weight': weight}
                    for label, answer_ids, weight in candidates]}
                replayed_raw_grads = {}
                clip_grad_norm = torch.nn.utils.clip_grad_norm_

                def capture_then_clip(parameters, *args, **kwargs):
                    replayed_raw_grads.update({
                        name: parameter.grad.detach().clone()
                        for name, parameter in replayed.named_parameters()
                    })
                    return clip_grad_norm(parameters, *args, **kwargs)

                with patch.object(torch.nn.utils, 'clip_grad_norm_',
                                  side_effect=capture_then_clip):
                    result = train_local.train_loop(
                        replayed, [example], 1, 1e-8, 17,
                        objective='complete-candidate-distribution-nll-v1')
                self.assertFalse(replayed.training, 'candidate objective must disable dropout')
                self.assertAlmostEqual(result['first_step_nll'], float(expected_loss.detach()), places=5)
                ref_params = dict(reference.named_parameters())
                actual_params = dict(replayed.named_parameters())
                self.assertEqual(ref_params.keys(), actual_params.keys())
                self.assertEqual(reference_raw_grads.keys(), replayed_raw_grads.keys())
                for name in ref_params:
                    self.assertIsNotNone(actual_params[name].grad, name)
                    torch.testing.assert_close(replayed_raw_grads[name],
                                               reference_raw_grads[name],
                                               rtol=2e-4, atol=2e-5, msg=name)
                    torch.testing.assert_close(actual_params[name].grad, ref_params[name].grad,
                                               rtol=2e-4, atol=2e-5, msg=name)
                # The zero-target beta alternative still receives a gradient.
                if case_index == 0:
                    self.assertNotEqual(float(replayed.lm_head.bias.grad[8]), 0.0)

    def test_candidate_distribution_matches_full_graph_loss_and_all_gradients(self):
        self.assert_candidate_distribution_matches_full_graph('cpu')

    def test_candidate_distribution_terms_are_offset_and_order_invariant(self):
        import math
        nlls = [4.5, 1.25, 7.0]
        weights = [0.2, 0.3, 0.500000005]
        loss, probabilities, coefficients = train_local.candidate_distribution_terms(nlls, weights)
        shifted_loss, shifted_probabilities, _ = train_local.candidate_distribution_terms(
            [value + 1_000_000_000_000.0 for value in nlls], weights)
        order = [2, 0, 1]
        permuted_loss, permuted_probabilities, permuted_coefficients = \
            train_local.candidate_distribution_terms([nlls[i] for i in order],
                                                     [weights[i] for i in order])
        self.assertAlmostEqual(loss, shifted_loss, delta=2e-12)
        self.assertAlmostEqual(loss, permuted_loss, delta=2e-12)
        for index, source_index in enumerate(order):
            self.assertAlmostEqual(probabilities[source_index], permuted_probabilities[index], places=12)
            self.assertAlmostEqual(coefficients[source_index], permuted_coefficients[index], places=12)
        self.assertAlmostEqual(math.fsum(probabilities), 1.0, places=12)
        self.assertAlmostEqual(math.fsum(coefficients), 0.0, places=12)

        extreme_loss, extreme_probabilities, extreme_coefficients = \
            train_local.candidate_distribution_terms([1e20, 1e20], [1.0, 0.0])
        self.assertAlmostEqual(extreme_loss, math.log(2.0), places=12)
        self.assertEqual(extreme_probabilities, [0.5, 0.5])
        self.assertEqual(extreme_coefficients, [0.5, -0.5])

    def test_candidate_preflight_rejects_invalid_counts_weights_and_ids(self):
        import torch
        from types import SimpleNamespace

        class NoForward(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.calls = 0

            def forward(self, **_kwargs):
                self.calls += 1
                raise AssertionError('invalid candidates must fail before model forward')

        good = [{'label_id': 'a', 'ids': [2], 'weight': 0.5},
                {'label_id': 'b', 'ids': [3, 2], 'weight': 0.5}]
        invalid = [
            ([{'label_id': 'a', 'ids': [2], 'weight': 1.0}], '2..256'),
            (good * 129, '2..256'),
            ([good[0], {'label_id': 'b', 'ids': [3], 'weight': float('nan')}], 'finite'),
            ([good[0], {'label_id': 'b', 'ids': [3], 'weight': -0.1}], '0..1'),
            ([good[0], {'label_id': 'b', 'ids': [3], 'weight': 0.4}], 'sum'),
            ([good[0], {'label_id': 'a', 'ids': [3], 'weight': 0.5}], 'unique'),
            ([good[0], {'label_id': 'b', 'ids': [2], 'weight': 0.5}], 'token sequences'),
            ([good[0], {'label_id': '', 'ids': [3], 'weight': 0.5}], 'nonempty'),
            ([good[0], {'label_id': 'b', 'ids': [], 'weight': 0.5}], 'nonempty'),
        ]
        for answers, message in invalid:
            with self.subTest(message=message, count=len(answers)):
                model = NoForward()
                with self.assertRaisesRegex(ValueError, message):
                    train_local.train_loop(
                        model, [{'prompt_ids': [1], 'answers': answers}], 1, 0.001, 17,
                        objective='complete-candidate-distribution-nll-v1')
                self.assertEqual(model.calls, 0)

    def test_candidate_preparation_keeps_zero_target_and_question_order(self):
        from types import SimpleNamespace
        import hashlib

        pin = {'revision': 'v1', 'files': {'tokenizer.json': {'sha256': 'tokenizer'},
                                         'tokenizer_config.json': {'sha256': 'template'}}}

        class TokenizerStub:
            def token_to_id(self, _token):
                return 9

            def get_added_tokens_decoder(self):
                return {9: SimpleNamespace(special=True)}

            def encode(self, text, **_kwargs):
                return SimpleNamespace(ids=[3] if text == '"no"' else [4] if text == '"yes"' else [1])

        def prepare(*args, **kwargs):
            request = json.loads(Path(args[0][-1]).read_text())
            return subprocess.CompletedProcess(args[0], 0, json.dumps({
                'model': 'fixture', 'revision': 'v1', 'format': 'tack-single-question-json-label-v1',
                'tokenizer_version': '0.23.2', 'tokenizer_sha256': 'tokenizer', 'template_sha256': 'template',
                'questions': [{'question_id': key, 'messages': [{}, {'content': json.dumps({
                    'version': 1, 'state': request['state'], 'questions': {key: question}})}],
                    'prompt': 'prompt', 'token_ids': [1], 'token_count': 1,
                    'prompt_sha256': hashlib.sha256(b'prompt').hexdigest()}
                    for key, question in sorted(request['questions'].items())]}), '')

        case = {'id': 'train', 'split': 'train',
                'request': {'version': 1, 'state': {'x': 1},
                            'questions': {'decision': {'type': 'yes_no', 'instructions': 'Is x true?'}}},
                'targets': {'decision': {'no': 0.0, 'yes': 1.0}}}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(train_local.subprocess, 'run', side_effect=prepare):
            root = Path(temporary)
            examples = train_local.prepare_examples(
                (root / 'binary'), root, 'fixture', pin, [case], TokenizerStub(),
                {'eos_token_id': 9, 'max_position_embeddings': 32}, root,
                objective='complete-candidate-distribution-nll-v1')
        self.assertEqual([answer['label_id'] for answer in examples[0]['answers']], ['no', 'yes'])
        self.assertEqual([answer['weight'] for answer in examples[0]['answers']], [0.0, 1.0])
        self.assertEqual([answer['ids'] for answer in examples[0]['answers']], [[3, 9], [4, 9]])

    def test_candidate_distribution_reduces_wrong_label_preference(self):
        import torch
        from types import SimpleNamespace

        class TinyCausalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(12, 8)
                self.lm_head = torch.nn.Linear(8, 12)

            def forward(self, input_ids, use_cache, logits_to_keep=0):
                logits = self.lm_head(self.embedding(input_ids))
                if logits_to_keep:
                    logits = logits[:, -logits_to_keep:]
                return SimpleNamespace(logits=logits)

        torch.manual_seed(17)
        model = TinyCausalModel()
        example = {'prompt_ids': [1, 2], 'answers': [
            {'label_id': 'gold', 'ids': [4, 2], 'weight': 1.0},
            {'label_id': 'wrong', 'ids': [5, 2], 'weight': 0.0}]}
        result = train_local.train_loop(
            model, [example], 20, 0.03, 17,
            objective='complete-candidate-distribution-nll-v1')
        self.assertLess(result['last_step_nll'], result['first_step_nll'])

        def margin():
            model.eval()
            values = []
            for answer in example['answers']:
                ids = example['prompt_ids'] + answer['ids']
                logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits
                values.append(float(train_local.sequence_nll(logits, len(example['prompt_ids']),
                                                              answer['ids']).detach()))
            return values[1] - values[0]
        self.assertGreater(margin(), 0.0)

    def check_orchestration_failure(self, preparation_fails):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / 'models' / 'qwen3-0.6b' / ('1' * 40)
            folder.mkdir(parents=True)
            Tokenizer(WordLevel({'[UNK]':0}, unk_token='[UNK]')).save(str(folder / 'tokenizer.json'))
            (folder / 'config.json').write_text('{}')
            dataset = root / 'cases.jsonl'
            dataset.write_text(''.join(json.dumps(case) + '\n' for case in build_dataset.synthetic_cases(1)))
            original = dataset.read_bytes()
            output = root / 'output'
            argv = ['train_local.py', 'unused-binary', str(dataset), str(root/'models'), '--model', 'qwen3-0.6b',
                    '--output', str(output), '--steps', '1', '--max-seconds', '3']
            manifest = {'models':{'qwen3-0.6b':{'revision':'1'*40}}}
            validation = subprocess.CompletedProcess([],0, json.dumps({'splits':dict.fromkeys(('train','development','calibration','test'),7)}), '')
            preparation = ValueError('preparation failed') if preparation_fails else [{'prompt_ids':[1], 'answers':[{'ids':[2], 'weight':1.0}]}]
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(sys,'argv',argv), patch.object(train_local.model_assets,'load_manifest',return_value=manifest), \
                 patch.object(train_local.model_assets,'verify_model'), \
                 patch.object(train_local,'prepare_examples',side_effect=preparation if preparation_fails else None,return_value=preparation), \
                 patch.object(train_local.subprocess,'run',side_effect=[validation,subprocess.TimeoutExpired('worker',3)]) as run, \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(train_local.main(),1)
                self.assertEqual(run.call_count,1 if preparation_fails else 2)
                if not preparation_fails:
                    self.assertEqual(run.call_args.kwargs['timeout'],3)
                    self.assertEqual(run.call_args.kwargs['stdout'],subprocess.PIPE)
                    self.assertIsNone(run.call_args.kwargs['stderr'])
            self.assertEqual(stdout.getvalue(),'')
            self.assertIn('local training failed:',stderr.getvalue())
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob('.tack-training-*')))
            self.assertEqual(dataset.read_bytes(),original)

    def test_worker_timeout_removes_temporary_files_without_export(self):
        self.check_orchestration_failure(False)

    def test_preparation_failure_prevents_worker_launch(self):
        self.check_orchestration_failure(True)

    def test_answer_loss_includes_eos_and_excludes_prompt_predictions(self):
        import torch
        logits = torch.zeros((1, 4, 3), requires_grad=True)
        loss = train_local.sequence_nll(logits, 2, [1, 2])
        self.assertAlmostEqual(float(loss.detach()), 2 * math.log(3), places=6)
        loss.backward()
        self.assertEqual(float(logits.grad[0, 0].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 3].abs().sum()), 0.0)
        self.assertLess(float(logits.grad[0, 1, 1]), 0.0)
        self.assertLess(float(logits.grad[0, 2, 2]), 0.0)
        with self.assertRaisesRegex(ValueError, 'omit answer'):
            train_local.sequence_nll(logits[:, :2], 2, [1, 2])

    def test_tiny_causal_model_learns_and_export_reloads_without_network(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                max_position_embeddings=32, eos_token_id=2, bos_token_id=1))
        examples = [{'prompt_ids': [4,5], 'answers': [{'ids': [6,2], 'weight': 1.0}]}]
        before = model.get_input_embeddings().weight.detach().clone()
        result = train_local.train_loop(model, examples, 30, 0.03, 17)
        self.assertLess(result['last_step_nll'], result['first_step_nll'] * 0.1)
        self.assertFalse(torch.equal(before, model.get_input_embeddings().weight))
        model.eval()
        tokens = torch.tensor([[4,5,6,2]])
        with torch.no_grad():
            expected = model(tokens, use_cache=False).logits
        with tempfile.TemporaryDirectory() as temporary:
            model.save_pretrained(temporary, push_to_hub=False)
            self.assertTrue((Path(temporary) / 'model.safetensors').is_file())
            reloaded = LlamaForCausalLM.from_pretrained(temporary, local_files_only=True, use_safetensors=True)
            reloaded.eval()
            with torch.no_grad():
                actual = reloaded(tokens, use_cache=False).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            export = Path(temporary) / 'worker-export'
            task = Path(temporary) / 'task.json'
            task.write_text(json.dumps({'folder':temporary, 'export':str(export), 'examples':examples,
                                       'steps':2, 'learning_rate':0.003, 'seed':17}))
            result = subprocess.run([sys.executable,str(Path(train_local.__file__)), '--worker',str(task)],
                                    capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(summary['steps'],2)
            self.assertTrue(math.isfinite(summary['last_step_nll']))
            progress = [line for line in result.stderr.splitlines() if line.startswith('training progress:')]
            self.assertEqual(len(progress),2)
            self.assertIn('step=1/2',progress[0])
            self.assertIn('step=2/2',progress[1])
            self.assertTrue((export / 'model.safetensors').is_file())


@unittest.skipUnless(os.environ.get('TACK_MPS_TRAINING_TESTS'), 'set TACK_MPS_TRAINING_TESTS on Apple Silicon')
class MpsTrainingTests(unittest.TestCase):
    def test_suffix_projection_matches_full_logits_loss_and_all_gradients_on_mps(self):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        TrainingGradientTests().assert_full_and_projected_gradients_match('mps')

    def test_candidate_distribution_matches_full_graph_loss_and_all_gradients_on_mps(self):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        TrainingGradientTests().assert_candidate_distribution_matches_full_graph('mps')

    def test_worker_trains_on_mps_and_exports_cpu_reloadable_f32_safetensors(self):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'base'
            initial = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                   max_position_embeddings=32, eos_token_id=2, bos_token_id=1))
            initial.save_pretrained(base, push_to_hub=False)
            original_weights = {name: value.detach().clone()
                                for name, value in initial.state_dict().items()}
            export = root / 'export'
            task = root / 'task.json'
            report = root / 'worker-report.json'
            task.write_text(json.dumps({
                'folder': str(base), 'export': str(export),
                'examples': [{'prompt_ids': [4, 5],
                              'answers': [{'ids': [6, 2], 'weight': 1.0}]}],
                'steps': 2, 'learning_rate': 0.001, 'seed': 17, 'device': 'mps',
            }))
            probe = root / 'worker_probe.py'
            probe.write_text('''
import json
from pathlib import Path
import sys
tools = Path(sys.argv[3])
sys.path.insert(0, str(tools))
import train_local
task_path, report_path = map(Path, sys.argv[1:3])
train = train_local.train_loop
def checked_train_loop(model, *args, **kwargs):
    import torch
    params = list(model.parameters())
    assert params and all(p.device.type == 'mps' for p in params), 'worker model is not on MPS'
    assert all(p.dtype == torch.float32 for p in params), 'worker model is not f32'
    before = [p.detach().cpu().clone() for p in params]
    input_devices = []
    def check_input(module, args, kwargs):
        ids = kwargs.get('input_ids', args[0] if args else None)
        assert ids is not None and ids.device.type == 'mps', 'worker input_ids are not on MPS'
        input_devices.append(ids.device.type)
    hook = model.register_forward_pre_hook(check_input, with_kwargs=True)
    try:
        result = train(model, *args, **kwargs)
    finally:
        hook.remove()
    report = {
        'model_device': params[0].device.type,
        'model_precision': str(params[0].dtype).removeprefix('torch.'),
        'input_devices': input_devices,
        'finite_losses': all(torch.isfinite(torch.tensor(result[key])) for key in ('first_step_nll', 'last_step_nll')),
        'finite_gradients': all(p.grad is None or torch.isfinite(p.grad).all() for p in params),
        'finite_weights': all(torch.isfinite(p).all() for p in params),
        'weights_changed': any(not torch.equal(old, p.detach().cpu()) for old, p in zip(before, params)),
    }
    Path(report_path).write_text(json.dumps(report, allow_nan=False))
    return result
train_local.train_loop = checked_train_loop
train_local.worker(task_path)
''')
            env = os.environ.copy()
            env['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
            result = subprocess.run([sys.executable, str(probe), str(task), str(report),
                                     str(Path(train_local.__file__).resolve().parent)],
                                    capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            losses = json.loads(result.stdout)
            self.assertTrue(math.isfinite(losses['first_step_nll']))
            self.assertTrue(math.isfinite(losses['last_step_nll']))
            details = json.loads(report.read_text())
            self.assertEqual(details['model_device'], 'mps')
            self.assertEqual(details['model_precision'], 'float32')
            self.assertTrue(details['input_devices'])
            self.assertEqual(set(details['input_devices']), {'mps'})
            self.assertTrue(details['finite_losses'])
            self.assertTrue(details['finite_gradients'])
            self.assertTrue(details['finite_weights'])
            self.assertTrue(details['weights_changed'])
            self.assertTrue((export / 'model.safetensors').is_file())

            reloaded = LlamaForCausalLM.from_pretrained(
                export, local_files_only=True, use_safetensors=True, dtype=torch.float32)
            self.assertTrue(all(parameter.device.type == 'cpu' for parameter in reloaded.parameters()))
            self.assertTrue(all(parameter.dtype == torch.float32 for parameter in reloaded.parameters()))
            self.assertTrue(any(not torch.equal(original_weights[name], value)
                                for name, value in reloaded.state_dict().items()))

    def test_tiny_model_training_uses_mps_and_updates_finite_weights(self):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('PyTorch MPS is not available')
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(17)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                max_position_embeddings=32, eos_token_id=2, bos_token_id=1)).to('mps')
        before = model.get_input_embeddings().weight.detach().clone()

        def require_mps_inputs(module, args, kwargs):
            self.assertEqual(kwargs['input_ids'].device.type, 'mps')

        hook = model.register_forward_pre_hook(require_mps_inputs, with_kwargs=True)
        try:
            result = train_local.train_loop(
                model, [{'prompt_ids': [4, 5], 'answers': [{'ids': [6, 2], 'weight': 1.0}]}], 2, 0.001, 17)
        finally:
            hook.remove()

        self.assertTrue(math.isfinite(result['first_step_nll']))
        self.assertTrue(math.isfinite(result['last_step_nll']))
        self.assertTrue(all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))
        self.assertFalse(torch.equal(before, model.get_input_embeddings().weight))


if __name__ == '__main__':
    unittest.main()

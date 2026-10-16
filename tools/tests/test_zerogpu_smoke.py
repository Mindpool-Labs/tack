"""Local checks for the bounded ZeroGPU compatibility smoke."""

import os
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
import importlib.util
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zerogpu_smoke
import check_forward_parity
import train_local

TRAINING_DEPENDENCIES = all(importlib.util.find_spec(name)
                            for name in ('torch', 'transformers'))
RUN_TRAINING_TESTS = bool(os.environ.get('TACK_TRAINING_TESTS')) and TRAINING_DEPENDENCIES


class ZeroGpuSmokeTests(unittest.TestCase):
    @unittest.skipUnless(RUN_TRAINING_TESTS,
                         'set TACK_TRAINING_TESTS with pinned training dependencies')
    def test_cpu_smoke_runs_with_installed_runtime_and_checks_reference(self):
        # This CPU oracle uses installed package versions; it does not validate Torch 2.13.0.
        installed_versions = {
            name: zerogpu_smoke.importlib.metadata.version(name)
            for name in zerogpu_smoke.COMPARISON_VERSIONS}
        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=installed_versions):
            report = zerogpu_smoke.run_smoke('cpu')
        self.assertEqual(report['versions'], installed_versions)
        self.assertEqual(report['comparison_runtime'], zerogpu_smoke.COMPARISON_VERSIONS)
        self.assertFalse(report['mac_training_runtime_match'])
        self.assertEqual(report['device'], 'cpu')
        self.assertEqual(report['steps'], 2)
        self.assertEqual(report['training_examples'], 2)
        self.assertEqual(report['attention_implementation'], 'eager')
        self.assertTrue(report['all_parameters_f32'])
        self.assertTrue(report['compatibility_only'])
        self.assertFalse(report['quality_accepted'])
        self.assertTrue(report['factors_finite'])
        self.assertTrue(report['base_unchanged'])
        self.assertTrue(report['adapter_updated'])
        self.assertLessEqual(report['max_factor_difference'], 1e-4)

    def test_single_use_applies_after_first_attempt(self):
        engine = zerogpu_smoke.SmokeEngine.__new__(zerogpu_smoke.SmokeEngine)
        engine._used = False
        engine._lock = threading.Lock()
        engine.device = 'cuda'
        engine._run_once = lambda: {'ok': True}
        with patch.object(zerogpu_smoke, 'select_device', side_effect=RuntimeError('no cuda')):
            with self.assertRaisesRegex(RuntimeError, 'no cuda'):
                engine.run()
        with self.assertRaisesRegex(RuntimeError, 'single-use'):
            engine.run()

    def test_runtime_version_mismatch_is_rejected(self):
        with patch.object(zerogpu_smoke.importlib.metadata, 'version', return_value='0'):
            with self.assertRaisesRegex(RuntimeError, 'pinned runtime'):
                zerogpu_smoke.check_runtime_versions()

    def test_comparison_runtime_is_separate_from_production_pins(self):
        expected = dict(check_forward_parity.VERSIONS)
        expected['torch'] = '2.13.0'
        self.assertEqual(zerogpu_smoke.COMPARISON_VERSIONS, expected)
        self.assertEqual(check_forward_parity.VERSIONS['torch'], '2.14.1')
        with patch.object(zerogpu_smoke.importlib.metadata, 'version',
                          side_effect=lambda name: expected[name]):
            self.assertEqual(zerogpu_smoke.check_runtime_versions(), expected)
        wrong_runtime = dict(expected, torch='2.14.1')
        with patch.object(zerogpu_smoke.importlib.metadata, 'version',
                          side_effect=lambda name: wrong_runtime[name]):
            with self.assertRaisesRegex(RuntimeError, 'torch: 2.14.1'):
                zerogpu_smoke.check_runtime_versions()

    @unittest.skipUnless(TRAINING_DEPENDENCIES,
                         'requires torch and transformers for the tiny model')
    def test_cpu_constructor_keeps_immediate_reference_training(self):
        result = {'steps': 2, 'first_step_nll': 1.0, 'last_step_nll': 0.9}
        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=dict(zerogpu_smoke.COMPARISON_VERSIONS)), \
                patch.object(train_local, 'train_loop', return_value=result) as train:
            engine = zerogpu_smoke.SmokeEngine('cpu')
        train.assert_called_once()
        self.assertEqual(train.call_args.kwargs['gradient_checkpointing'], False)
        self.assertIsNone(engine._reference_model)
        self.assertTrue(engine._reference_factors)

    @unittest.skipUnless(TRAINING_DEPENDENCIES,
                         'requires torch and transformers for the tiny model')
    def test_cuda_constructor_defers_cpu_reference_optimizer(self):
        result = {'steps': 2, 'first_step_nll': 1.0, 'last_step_nll': 0.9}
        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=dict(zerogpu_smoke.COMPARISON_VERSIONS)), \
                patch.object(train_local, 'train_loop', return_value=result) as train, \
                patch.object(zerogpu_smoke, '_place_model', side_effect=lambda model, _device: model), \
                patch.object(zerogpu_smoke, '_model_is_on_device', return_value=True):
            engine = zerogpu_smoke.SmokeEngine('cuda')
        train.assert_not_called()
        self.assertIsNotNone(engine._reference_model)
        self.assertTrue(zerogpu_smoke._model_is_on_device(engine._reference_model, 'cpu'))
        self.assertIsNone(engine._reference)

    @unittest.skipUnless(TRAINING_DEPENDENCIES,
                         'requires torch and transformers for the tiny model')
    def test_reference_optimizer_requires_cpu_model_placement(self):
        result = {'steps': 2, 'first_step_nll': 1.0, 'last_step_nll': 0.9}
        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=dict(zerogpu_smoke.COMPARISON_VERSIONS)), \
                patch.object(train_local, 'train_loop', return_value=result), \
                patch.object(zerogpu_smoke, '_place_model', side_effect=lambda model, _device: model), \
                patch.object(zerogpu_smoke, '_model_is_on_device', return_value=True):
            engine = zerogpu_smoke.SmokeEngine('cuda')
        with patch.object(zerogpu_smoke, '_model_is_on_device', return_value=False), \
                patch.object(train_local, 'train_loop') as train:
            with self.assertRaisesRegex(RuntimeError, 'CPU reference model is not on CPU'):
                engine._train_reference(train_local, engine._reference_model)
        train.assert_not_called()

    @unittest.skipUnless(TRAINING_DEPENDENCIES,
                         'requires torch and transformers for the tiny model')
    def test_cuda_run_trains_cpu_reference_before_checkpointed_model(self):
        events = []

        class StopAfterCudaTraining(Exception):
            pass

        result = {'steps': 2, 'first_step_nll': 1.0, 'last_step_nll': 0.9}

        def train(model, _examples, **kwargs):
            events.append(('train', model, kwargs['gradient_checkpointing']))
            if kwargs['gradient_checkpointing']:
                raise StopAfterCudaTraining
            return result

        def clock():
            events.append(('clock',))
            return 0.0

        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=dict(zerogpu_smoke.COMPARISON_VERSIONS)), \
                patch.object(train_local, 'train_loop', side_effect=train), \
                patch.object(zerogpu_smoke, '_place_model', side_effect=lambda model, _device: model), \
                patch.object(zerogpu_smoke, '_model_is_on_device', return_value=True):
            engine = zerogpu_smoke.SmokeEngine('cuda')
        events.clear()
        with patch.object(zerogpu_smoke, 'select_device'), \
                patch.object(zerogpu_smoke.time, 'monotonic', side_effect=clock), \
                patch.object(train_local, 'train_loop', side_effect=train), \
                patch('torch.cuda.synchronize'):
            with self.assertRaises(StopAfterCudaTraining):
                engine.run()
        self.assertEqual(events[0], ('clock',))
        self.assertEqual([event[2] for event in events if event[0] == 'train'], [False, True])
        self.assertEqual(events[1][1].parameters().__next__().device.type, 'cpu')
        self.assertIsNone(engine._reference_model)

    def test_app_is_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(zerogpu_smoke.build_app())

    def _build_mocked_app(self, engine, entries):
        import json

        button = Mock()
        gradio = MagicMock()
        gradio.Button.return_value = button

        def gpu_decorator(**kwargs):
            def decorate(function):
                def invoke(*args, **call_kwargs):
                    entries.append(kwargs['duration'])
                    return function(*args, **call_kwargs)
                return invoke
            return decorate

        spaces = SimpleNamespace(GPU=Mock(side_effect=gpu_decorator))
        with patch.dict(os.environ, {'TACK_ZEROGPU_ENABLED': '1'}), \
                patch.dict(sys.modules, {'gradio': gradio, 'spaces': spaces}), \
                patch.object(zerogpu_smoke, 'check_runtime_versions', return_value={}), \
                patch.object(zerogpu_smoke, 'SmokeEngine', return_value=engine) as engine_type:
            app = zerogpu_smoke.build_app()
            callback = button.click.call_args.args[0]
            return json, app, callback, button, gradio, spaces, engine_type

    def test_enabled_app_guard_runs_before_gpu_decorator_and_allows_one_named_api(self):
        engine = Mock()
        engine.run.return_value = {'compatibility_only': True}
        entries = []
        json, app, callback, button, gradio, spaces, engine_type = \
            self._build_mocked_app(engine, entries)
        self.assertEqual(json.loads(callback()), {'compatibility_only': True})
        with self.assertRaisesRegex(RuntimeError, 'single-use'):
            callback()
        self.assertIsNotNone(app)
        engine_type.assert_called_once_with('cuda')
        spaces.GPU.assert_called_once_with(duration=30)
        button.click.assert_called_once_with(callback, inputs=None,
                                             outputs=gradio.Code.return_value,
                                             api_name='run_smoke', concurrency_limit=1)
        engine.run.assert_called_once_with()
        self.assertEqual(entries, [30])

    @unittest.skipUnless(RUN_TRAINING_TESTS,
                         'set TACK_TRAINING_TESTS with pinned training dependencies')
    def test_cpu_snapshots_are_taken_before_cuda_placement(self):
        events = []
        original_snapshot = zerogpu_smoke._comparison_snapshot

        def snapshot(model):
            events.append('snapshot')
            return original_snapshot(model)

        def fake_place(model, device):
            events.append(('place', device))
            return model

        # Use installed versions for this local ordering check; it does not validate Torch 2.13.0.
        installed_versions = {
            name: zerogpu_smoke.importlib.metadata.version(name)
            for name in zerogpu_smoke.COMPARISON_VERSIONS}
        with patch.object(zerogpu_smoke, 'check_runtime_versions',
                          return_value=installed_versions), \
                patch.object(zerogpu_smoke, '_comparison_snapshot', side_effect=snapshot), \
                patch.object(zerogpu_smoke, '_place_model', side_effect=fake_place), \
                patch.object(zerogpu_smoke, '_model_is_on_device', return_value=True):
            zerogpu_smoke.SmokeEngine('cuda')
        self.assertIn('snapshot', events)
        self.assertEqual(events[-1], ('place', 'cuda'))

    def test_failed_gpu_call_consumes_web_process_allowance(self):
        engine = Mock()
        engine.run.side_effect = RuntimeError('compatibility check failed')
        entries = []
        _json, _app, callback, _button, _gradio, _spaces, _engine_type = \
            self._build_mocked_app(engine, entries)
        with self.assertRaisesRegex(RuntimeError, 'compatibility check failed'):
            callback()
        with self.assertRaisesRegex(RuntimeError, 'single-use'):
            callback()
        engine.run.assert_called_once_with()
        self.assertEqual(entries, [30])


if __name__ == '__main__':
    unittest.main()

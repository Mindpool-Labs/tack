"""Worker and optimizer boundaries for the explicit public two-view schedule."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_local

try:
    import torch
    import train_adapter
except ImportError:
    torch = train_adapter = None


def examples():
    return [
        {'case_id': 'public', 'question_id': 'q', 'source_kind': 'public',
         'prompt_ids': [1, 2], 'answers': [{'ids': [3], 'weight': 1.0}]},
        {'case_id': 'synthetic', 'question_id': 'q', 'source_kind': 'synthetic',
         'prompt_ids': [2, 3], 'answers': [
             {'ids': [3], 'weight': 1.0, 'label_id': 'yes'},
             {'ids': [4], 'weight': 0.0, 'label_id': 'no'}]},
    ]


@unittest.skipUnless(torch is not None, 'optional Torch training dependencies required')
class EpochOrderTrainingTests(unittest.TestCase):
    def test_cli_schedule_is_explicit_and_default_is_unchanged(self):
        argv = ['binary', 'dataset', 'models', '--model', 'qwen3-4b-instruct-2507',
                '--output', 'export', '--steps', '4', '--max-seconds', '30']
        self.assertFalse(train_adapter._parser().parse_args(argv).public_order_epochs)
        self.assertTrue(train_adapter._parser().parse_args(
            argv + ['--public-order-epochs']).public_order_epochs)

    def test_actual_updates_use_second_public_view_and_same_synthetic_inputs(self):
        from types import SimpleNamespace
        import random

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(16, 4)
                self.head = torch.nn.Linear(4, 16)
                self.calls = []

            def forward(self, input_ids, **_kwargs):
                self.calls.append(input_ids.tolist()[0])
                return SimpleNamespace(logits=self.head(self.embedding(input_ids)))

        original = examples()
        second = [copy.deepcopy(original[0])]
        second[0]['prompt_ids'] = [1, 5]
        before = copy.deepcopy((original, second))
        model = TinyModel()
        updates = []
        actual_step = torch.optim.AdamW.step

        def step(optimizer, *args, **kwargs):
            updates.append(model.calls[:])
            model.calls.clear()
            return actual_step(optimizer, *args, **kwargs)

        with patch.object(torch.optim.AdamW, 'step', step):
            result = train_local.train_loop(
                model, original, 4, 0.001, 17,
                objective=train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                second_epoch_views=second)
        order = [0, 1]
        rng = random.Random(17)
        expected = []
        for epoch in range(2):
            rng.shuffle(order)
            expected.extend((index, epoch) for index in order)
        for calls, (index, epoch) in zip(updates, expected):
            prompt = [1, 5] if index == 0 and epoch == 1 else original[index]['prompt_ids']
            self.assertTrue(calls)
            self.assertTrue(all(call[:-1] == prompt for call in calls))
            self.assertEqual(len(calls), 1 if index == 0 else 4)
        self.assertEqual(len(updates), 4)
        self.assertEqual(result['steps'], 4)
        self.assertEqual((original, second), before)

    def test_worker_rejects_wrong_schedule_before_loading_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'base'
            base.mkdir()
            original = examples()
            second = [copy.deepcopy(original[0])]
            second[0]['prompt_ids'] = [1, 5]
            task = {'folder': str(base), 'export': str(root / 'export'),
                    'examples': original, 'second_epoch_views': second,
                    'steps': 4, 'learning_rate': 0.0001, 'seed': 17,
                    'device': 'cpu', 'objective': train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                    'rank': 8, 'alpha': 16.0, 'gradient_checkpointing': False}
            train_adapter._validate_task(task)
            task['steps'] = 3
            with self.assertRaisesRegex(ValueError, 'steps must equal'):
                train_adapter._validate_task(task)
            task['steps'] = 4
            task['second_epoch_views'][0]['answers'][0]['weight'] = 0.5
            with self.assertRaises(ValueError):
                train_adapter._validate_task(task)

    def test_real_cpu_worker_returns_the_bound_schedule(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'base'
            model = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=16, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=8, attention_dropout=0.0,
                tie_word_embeddings=True, use_cache=False))
            model.save_pretrained(base, safe_serialization=True)
            originals = examples()
            views = [copy.deepcopy(originals[0])]
            views[0]['prompt_ids'] = [1, 5]
            task = {'folder': str(base), 'export': str(root / 'export'),
                    'examples': originals, 'second_epoch_views': views,
                    'steps': 4, 'learning_rate': 0.001, 'seed': 17,
                    'device': 'cpu', 'objective': train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                    'rank': 2, 'alpha': 4.0, 'gradient_checkpointing': True}
            path = root / 'task.json'
            path.write_text(json.dumps(task))
            result = subprocess.run(
                [sys.executable, train_adapter.__file__, '--worker', str(path)],
                capture_output=True, text=True, timeout=30,
                env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['training_schedule'], train_adapter._schedule_binding(task))
            self.assertEqual(report['losses']['steps'], 4)
            self.assertEqual(report['training_schedule']['prepared_view_count'], 3)
            self.assertEqual(sorted(item.name for item in (root / 'export').iterdir()),
                             ['adapter.safetensors'])


if __name__ == '__main__':
    unittest.main()

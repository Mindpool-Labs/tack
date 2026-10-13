import json
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset
import train_local


class TrainingBoundaryTests(unittest.TestCase):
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


@unittest.skipUnless(os.environ.get('TACK_TRAINING_TESTS'), 'set TACK_TRAINING_TESTS with pinned Python libraries')
class TrainingGradientTests(unittest.TestCase):
    def test_soft_targets_have_target_weighted_gradients(self):
        import torch
        from types import SimpleNamespace
        class FixedLogits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rows = torch.nn.Parameter(torch.zeros((1,4,3)))
            def forward(self, input_ids, use_cache):
                return SimpleNamespace(logits=self.rows)
        model = FixedLogits()
        examples = [{'prompt_ids':[2,2], 'answers':[
            {'ids':[0,2], 'weight':0.25}, {'ids':[1,2], 'weight':0.75}
        ]}]
        train_local.train_loop(model,examples,1,0.001,17)
        expected = torch.tensor([[[0,0,0], [1/3-0.25,1/3-0.75,1/3], [1/3,1/3,1/3-1], [0,0,0]]])
        torch.testing.assert_close(model.rows.grad,expected,rtol=0,atol=1e-6)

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
            self.assertTrue((export / 'model.safetensors').is_file())


if __name__ == '__main__':
    unittest.main()

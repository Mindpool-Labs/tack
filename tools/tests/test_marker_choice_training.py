"""Marker-choice training checks: v2 two-segment preparation and the one-forward update."""

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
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

MARKER = train_local.MARKER_CHOICE_OBJECTIVE
V2 = 'tack-single-question-json-label-v2'
SYSTEM = 'Marker system prompt.'
END = 9
MARKERS = [('A', 165), ('B', 166), ('C', 167)]


class SegmentTokenizer:
    """Encodes a length token first, so one whole-prompt pass differs from two segment passes."""

    def token_to_id(self, _token):
        return END

    def get_added_tokens_decoder(self):
        return {END: SimpleNamespace(special=True)}

    def encode(self, text, add_special_tokens=False):
        if len(text) <= 2 and text.isalpha():
            return SimpleNamespace(ids=[100 + ord(text[0]) + 1000 * (len(text) - 1)])
        return SimpleNamespace(ids=[1000 + len(text)] + [300 + ord(char) % 50 for char in text])


def labels_of(question):
    if question['type'] == 'yes_no':
        return [('no', {'description': 'no'}), ('yes', {'description': 'yes'})]
    if question['type'] == 'choice':
        return [(option['id'], {'description': option['description']})
                for option in question['options']]
    return [(level['id'], {'description': level['description'], 'value': level['value']})
            for level in question['levels']]


def native_prepare(request, tokenizer, change=None, gemma4=False):
    """A stand-in for `tack prepare --v2 --marker-choice` over the stub tokenizer."""
    questions = []
    for question_id, question in sorted(request['questions'].items()):
        labels = labels_of(question)
        markers = [{'label_id': label, 'marker': marker, 'token_id': token}
                   for (label, _), (marker, token) in zip(labels, MARKERS)]
        line = json.dumps({'version': 1, 'question_id': question_id, 'question': {
            'type': question['type'], 'instructions': question['instructions'],
            'labels': [{'marker': marker['marker'], **detail}
                       for marker, (_, detail) in zip(markers, labels)]}},
            separators=(',', ':'))
        content = line + '\n' + json.dumps({'state': request['state']}, separators=(',', ':'))
        if gemma4:
            head = f'<bos><|turn>system\n{SYSTEM}<turn|>\n<|turn>user\n{line}\n'
            prompt = (f'<bos><|turn>system\n{SYSTEM}<turn|>\n<|turn>user\n{content}'
                      '<turn|>\n<|turn>model\n<|channel>thought\n<channel|>')
        else:
            head = f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{line}\n'
            prompt = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{content}'
                      '<|im_end|>\n<|im_start|>assistant\n')
        head_ids = tokenizer.encode(head).ids
        token_ids = head_ids + tokenizer.encode(prompt[len(head):]).ids
        questions.append({
            'question_id': question_id,
            'messages': [{'role': 'system', 'content': SYSTEM},
                         {'role': 'user', 'content': content}],
            'prompt': prompt, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'token_ids': token_ids, 'token_count': len(token_ids),
            'prefix_token_count': len(head_ids),
            'prefix_token_ids_sha256': '0' * 64,
            'prefix_sha256': hashlib.sha256(head.encode()).hexdigest(),
            'markers': markers})
    prepared = {'format': V2, 'model': 'fixture', 'revision': 'v1',
                'tokenizer_version': '0.23.2', 'tokenizer_sha256': 'tokenizer',
                'template_sha256': 'template', 'questions': questions}
    if change is not None:
        change(prepared)
    return prepared


CHOICE = {'type': 'choice', 'instructions': 'Choose one.',
          'options': [{'id': 'build', 'description': 'A build failure.'},
                      {'id': 'dependency-policy', 'description': 'A policy failure.'},
                      {'id': 'test', 'description': 'A test failure.'}]}


def choice_case(case_id='base', options=None, targets=None, state=None):
    question = dict(CHOICE, options=options or CHOICE['options'])
    return {'id': case_id, 'family': 'family', 'split': 'train',
            'source': {'kind': 'synthetic', 'dataset': 'fixture', 'revision': 'v1',
                       'license': 'Apache-2.0', 'url': 'local:fixture'},
            'request': {'version': 1, 'state': state or {'log': 'a <b>\nline'},
                        'questions': {'decision': question}},
            'targets': {'decision': targets or
                        {'build': 0.75, 'dependency-policy': 0.25, 'test': 0.0}}}


class MarkerPreparationTests(unittest.TestCase):
    pin = {'revision': 'v1', 'files': {'tokenizer.json': {'sha256': 'tokenizer'},
                                       'tokenizer_config.json': {'sha256': 'template'}}}
    config = {'eos_token_id': END, 'max_position_embeddings': 4096}

    def prepare(self, cases, objective=MARKER, change=None, config=None):
        tokenizer = SegmentTokenizer()
        commands = []

        def run(command, **_kwargs):
            commands.append(command)
            request = json.loads(Path(command[4]).read_text())
            return subprocess.CompletedProcess(
                command, 0, json.dumps(native_prepare(request, tokenizer, change)), '')

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(train_local.subprocess, 'run', side_effect=run):
            root = Path(temporary)
            examples = train_local.prepare_examples(
                root / 'binary', root, 'fixture', self.pin, cases, tokenizer,
                config or self.config, root, objective=objective)
        return examples, commands

    def test_gemma4_marker_preparation_binds_the_turn_markup_eos_list_and_text_limits(self):
        pin = dict(self.pin, model_type='gemma4')
        config = {'eos_token_id': [1, END], 'text_config': {'max_position_embeddings': 4096}}
        requested = []

        def prepare(pin, config, gemma4=True):
            tokenizer = RecordingTokenizer()

            def run(command, **_kwargs):
                request = json.loads(Path(command[4]).read_text())
                return subprocess.CompletedProcess(
                    command, 0, json.dumps(native_prepare(request, tokenizer, gemma4=gemma4)), '')

            with tempfile.TemporaryDirectory() as temporary, \
                    patch.object(train_local.subprocess, 'run', side_effect=run):
                root = Path(temporary)
                examples = train_local.prepare_examples(
                    root / 'binary', root, 'fixture', pin, [choice_case()], tokenizer,
                    config, root, objective=MARKER)
            requested.append(tokenizer.requested)
            return examples

        class RecordingTokenizer(SegmentTokenizer):
            def __init__(self):
                self.requested = []

            def token_to_id(self, token):
                self.requested.append(token)
                return END

        [example] = prepare(pin, config)
        self.assertEqual(requested[-1], ['<turn|>'])
        tokenizer = SegmentTokenizer()
        prepared = native_prepare(choice_case()['request'], tokenizer, gemma4=True)['questions'][0]
        self.assertEqual(example['prompt_ids'], prepared['token_ids'])
        train_local.validate_marker_examples([example])
        prepare(dict(self.pin), self.config, gemma4=False)
        self.assertEqual(requested[-1], ['<|im_end|>'])
        for case_pin, case_config, gemma4, message in [
                (pin, config, False, 'prefix differs'),
                (dict(self.pin), self.config, True, 'prefix differs'),
                (pin, dict(config, eos_token_id=[1, 106]), True, 'invalid pinned end token'),
                (pin, dict(config, eos_token_id=END + 1), True, 'invalid pinned end token'),
                (dict(self.pin), dict(self.config, eos_token_id=[END]), False, 'invalid pinned end token'),
                (pin, dict(config, text_config={'max_position_embeddings': 8}), True,
                 'exceeds model context')]:
            with self.subTest(message=message, gemma4=gemma4), \
                    self.assertRaisesRegex(ValueError, message):
                prepare(case_pin, case_config, gemma4)
        self.assertEqual(train_local.chat_markup('gemma4')['end'], '<turn|>')
        self.assertEqual(train_local.chat_markup('llama')['end'], '<|im_end|>')

    def test_objective_choice_and_input_format_binding(self):
        self.assertEqual(MARKER, 'marker-choice-distribution-nll-v1')
        self.assertEqual(train_local.OBJECTIVE_CHOICES['marker-choice'], MARKER)
        self.assertEqual(train_local.validate_objective(MARKER), MARKER)
        self.assertEqual(train_local.objective_input_format(MARKER), V2)
        for objective in (train_local.ANSWER_TOKEN_OBJECTIVE,
                          train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                          train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE):
            self.assertEqual(train_local.objective_input_format(objective),
                             'tack-single-question-json-label-v1')
        with self.assertRaisesRegex(ValueError, 'unsupported training objective'):
            train_local.objective_input_format('unknown')

    def test_marker_preparation_requests_v2_markers_and_builds_single_token_answers(self):
        examples, commands = self.prepare([choice_case()])
        self.assertEqual(commands[0][1], 'prepare')
        self.assertEqual(commands[0][5:], ['--v2', '--marker-choice'])
        self.assertEqual(len(commands[0]), 7)
        [example] = examples
        self.assertEqual(example['case_id'], 'base')
        self.assertEqual(example['question_id'], 'decision')
        self.assertEqual(example['answers'], [
            {'label_id': 'build', 'ids': [165], 'weight': 0.75},
            {'label_id': 'dependency-policy', 'ids': [166], 'weight': 0.25},
            {'label_id': 'test', 'ids': [167], 'weight': 0.0}])
        self.assertTrue(all(type(answer['weight']) is float for answer in example['answers']))
        tokenizer = SegmentTokenizer()
        prepared = native_prepare(choice_case()['request'], tokenizer)['questions'][0]
        self.assertEqual(example['prompt_ids'], prepared['token_ids'])
        self.assertNotEqual(example['prompt_ids'], tokenizer.encode(prepared['prompt']).ids)
        train_local.validate_marker_examples(examples)

    def test_other_objectives_keep_the_v1_command_without_flags(self):
        commands = []

        def run(command, **_kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 1, '', 'stop')

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(train_local.subprocess, 'run', side_effect=run):
            root = Path(temporary)
            for objective in (train_local.ANSWER_TOKEN_OBJECTIVE,
                              train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE):
                with self.assertRaisesRegex(ValueError, 'preparation failed'):
                    train_local.prepare_examples(
                        root / 'binary', root, 'fixture', self.pin, [choice_case()],
                        SegmentTokenizer(), self.config, root, objective=objective)
        self.assertTrue(commands)
        for command in commands:
            self.assertEqual(len(command), 5)
            self.assertNotIn('--v2', command)
            self.assertNotIn('--marker-choice', command)

    def test_option_order_variant_keeps_each_target_on_its_own_label(self):
        base = choice_case()
        variant = choice_case('variant', options=list(reversed(CHOICE['options'])))
        variant['diagnostic'] = {'kind': 'option_order', 'base_case_id': 'base',
                                 'question_id': 'decision'}
        cases = train_local.train_cases([base, variant])
        examples, _ = self.prepare(cases)
        self.assertEqual([example['case_id'] for example in examples], ['base', 'variant'])
        self.assertEqual([(answer['label_id'], answer['ids'], answer['weight'])
                          for answer in examples[1]['answers']],
                         [('test', [165], 0.0), ('dependency-policy', [166], 0.25),
                          ('build', [167], 0.75)])
        for example in examples:
            self.assertEqual({answer['label_id']: answer['weight']
                              for answer in example['answers']},
                             base['targets']['decision'])
        self.assertNotEqual(examples[0]['prompt_ids'], examples[1]['prompt_ids'])

    def test_yes_no_and_score_questions_follow_the_label_order(self):
        case = choice_case()
        case['request']['questions'] = {
            'ready': {'type': 'yes_no', 'instructions': 'Ready?'},
            'risk': {'type': 'score', 'instructions': 'Rate.', 'levels': [
                {'id': 'low', 'description': 'Low.', 'value': 0},
                {'id': 'high', 'description': 'High.', 'value': 1.0}]}}
        case['targets'] = {'ready': {'yes': 1, 'no': 0}, 'risk': {'low': 0.5, 'high': 0.5}}
        examples, _ = self.prepare([case])
        self.assertEqual([[(answer['label_id'], answer['weight'])
                           for answer in example['answers']] for example in examples],
                         [[('no', 0.0), ('yes', 1.0)], [('low', 0.5), ('high', 0.5)]])

    def test_marker_preparation_rejects_every_parity_mismatch(self):
        def question(prepared):
            return prepared['questions'][0]

        def v1_format(prepared):
            prepared['format'] = 'tack-single-question-json-label-v1'

        def whole_prompt_ids(prepared):
            item = question(prepared)
            item['token_ids'] = SegmentTokenizer().encode(item['prompt']).ids
            item['token_count'] = len(item['token_ids'])

        def prefix_count(prepared):
            question(prepared)['prefix_token_count'] += 1

        def prefix_hash(prepared):
            question(prepared)['prefix_sha256'] = '0' * 64

        def prompt_hash(prepared):
            question(prepared)['prompt_sha256'] = '0' * 64

        def token_count(prepared):
            question(prepared)['token_count'] += 1

        def marker_order(prepared):
            question(prepared)['markers'].reverse()

        def marker_missing(prepared):
            question(prepared)['markers'].pop()

        def marker_absent(prepared):
            del question(prepared)['markers']

        def marker_token(prepared):
            question(prepared)['markers'][0]['token_id'] = 166

        def marker_special(prepared):
            question(prepared)['markers'][0]['token_id'] = END

        def marker_boolean(prepared):
            question(prepared)['markers'][0]['token_id'] = True

        def marker_text(prepared):
            question(prepared)['markers'][0]['marker'] = 'not one token'

        def no_boundary(prepared):
            item = question(prepared)
            item['messages'][1]['content'] = item['messages'][1]['content'].replace('\n', ' ')

        def other_state(prepared):
            item = question(prepared)
            line = item['messages'][1]['content'].split('\n')[0]
            item['messages'][1]['content'] = line + '\n{"state":"other"}'

        def other_system(prepared):
            question(prepared)['messages'][0]['content'] = 'Another system prompt.'

        def label_id_in_prompt(prepared):
            item = question(prepared)
            item['messages'][1]['content'] = item['messages'][1]['content'].replace(
                '"marker":"A"', '"marker":"A","id":"build"')

        for change, message in [
                (v1_format, 'input format differs'),
                (whole_prompt_ids, 'token IDs differ'),
                (prefix_count, 'token IDs differ'),
                (token_count, 'token IDs differ'),
                (prefix_hash, 'prefix hash differs'),
                (prompt_hash, 'prompt hash differs'),
                (marker_order, 'markers differ'),
                (marker_missing, 'markers differ'),
                (marker_absent, 'markers differ'),
                (marker_token, 'not one valid token'),
                (marker_special, 'not one valid token'),
                (marker_boolean, 'not one valid token'),
                (marker_text, 'not one valid token'),
                (no_boundary, 'segment boundary'),
                (other_state, 'question content differs'),
                (label_id_in_prompt, 'question content differs'),
                (other_system, 'prefix differs')]:
            with self.subTest(change=change.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    self.prepare([choice_case()], change=change)

    def test_marker_preparation_enforces_targets_context_and_question_cap(self):
        with self.assertRaisesRegex(ValueError, 'sum to 1'):
            self.prepare([choice_case(targets={'build': 0.5, 'dependency-policy': 0.25,
                                               'test': 0.0})])
        prompt_length = len(self.prepare([choice_case()])[0][0]['prompt_ids'])
        fitting = dict(self.config, max_position_embeddings=prompt_length + 1)
        self.assertEqual(len(self.prepare([choice_case()], config=fitting)[0]), 1)
        with self.assertRaisesRegex(ValueError, 'exceeds model context'):
            self.prepare([choice_case()],
                         config=dict(self.config, max_position_embeddings=prompt_length))
        tokenizer = SegmentTokenizer()

        def run(command, **_kwargs):
            request = json.loads(Path(command[4]).read_text())
            return subprocess.CompletedProcess(
                command, 0, json.dumps(native_prepare(request, tokenizer)), '')

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(train_local.subprocess, 'run', side_effect=run):
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'at most 1 questions'):
                train_local.prepare_examples(
                    root / 'binary', root, 'fixture', self.pin,
                    [choice_case('one'), choice_case('two')], tokenizer, self.config, root,
                    objective=MARKER, max_training_questions=1)


def marker_examples(weights=(0.75, 0.25, 0.0)):
    return [{'case_id': 'marker-fixture', 'question_id': 'decision',
             'prompt_ids': [1, 2, 6, 7],
             'answers': [{'label_id': label, 'ids': [token], 'weight': weight}
                         for (label, token), weight in zip(
                             (('first', 3), ('second', 4), ('third', 5)), weights)]}]


class MarkerExampleValidationTests(unittest.TestCase):
    def test_marker_examples_need_one_token_per_candidate_before_any_forward(self):
        train_local.validate_marker_examples(marker_examples())
        model = SimpleNamespace(parameters=lambda: self.fail('model was used'))
        for change, message in [
                (lambda example: example['answers'][0].update(ids=[3, 2]), 'exactly one token'),
                (lambda example: example['answers'][1].update(ids=[3]), 'unique'),
                (lambda example: example['answers'][0].update(weight=0.5), 'sum to 1'),
                (lambda example: example['answers'].__delitem__(slice(1, 3)), 'candidate count'),
                (lambda example: example['answers'][0].pop('label_id'), 'label ID'),
                (lambda example: example.update(prompt_ids=[]), 'prompt token IDs'),
                (lambda example: example.update(prompt_ids=[1, True]), 'prompt token IDs')]:
            examples = marker_examples()
            change(examples[0])
            with self.assertRaisesRegex(ValueError, message):
                train_local.train_loop(model, examples, 1, 1e-3, 17, objective=MARKER)

    def test_marker_objective_rejects_public_order_views(self):
        with self.assertRaisesRegex(ValueError, 'require the mixed objective'):
            train_local.train_loop(SimpleNamespace(), marker_examples(), 2, 1e-3, 17,
                                   objective=MARKER, second_epoch_views=marker_examples())


class MarkerStepChecks:
    """One marker update against an independent full-logits autograd computation."""

    @staticmethod
    def tiny_model(device='cpu'):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        return Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, attention_dropout=0.0,
            tie_word_embeddings=True, use_cache=False)).to(device)

    def check_marker_step(self, device, weights=(0.75, 0.25, 0.0), checkpointing=False):
        import torch

        examples = marker_examples(weights)
        torch.manual_seed(101)
        initial = {name: value.detach().cpu().clone()
                   for name, value in self.tiny_model().state_dict().items()}
        oracle = self.tiny_model('cpu')
        oracle.load_state_dict(initial)
        lora.attach_lora(oracle, rank=2, alpha=4.0, seed=17)
        oracle.eval()
        trained = self.tiny_model(device)
        trained.load_state_dict(initial)
        lora.attach_lora(trained, rank=2, alpha=4.0, seed=17)
        with torch.no_grad():
            for (_, source), (_, target) in zip(oracle.named_parameters(),
                                                 trained.named_parameters()):
                if source.requires_grad:
                    source.normal_(0.0, 0.05)
                    target.copy_(source.to(device))
        initial_adapters = {name: value.detach().cpu().clone()
                            for name, value in lora.adapter_state_dict(trained).items()}
        base_before = {name: value.detach().cpu().clone()
                       for name, value in trained.named_parameters()
                       if not value.requires_grad}

        tokens = torch.tensor([examples[0]['prompt_ids']], dtype=torch.long)
        full = oracle(input_ids=tokens, use_cache=False).logits[0, -1, :].double()
        selector = torch.zeros((3, full.shape[0]), dtype=torch.float64)
        for row, answer in enumerate(examples[0]['answers']):
            selector[row, answer['ids'][0]] = 1.0
        log_probs = torch.log_softmax(selector @ full, dim=0)
        expected_loss = -(torch.tensor(weights, dtype=torch.float64) * log_probs).sum()
        oracle_names = [name for name, value in oracle.named_parameters() if value.requires_grad]
        oracle_gradients = dict(zip(oracle_names, torch.autograd.grad(
            expected_loss, [value for value in oracle.parameters() if value.requires_grad])))

        calls = []

        def record_call(_module, args, kwargs):
            self.assertEqual(args, ())
            self.assertEqual(set(kwargs), {'input_ids', 'use_cache', 'logits_to_keep'})
            self.assertEqual(kwargs['logits_to_keep'], 1)
            self.assertIs(kwargs['use_cache'], False)
            self.assertEqual(kwargs['input_ids'].device.type, device)
            self.assertEqual(kwargs['input_ids'].tolist(), [examples[0]['prompt_ids']])
            self.assertTrue(torch.is_grad_enabled())
            calls.append(1)

        captured = {}
        names = {id(value): name for name, value in trained.named_parameters()}
        original_clip = torch.nn.utils.clip_grad_norm_

        def capture(parameters, *args, **kwargs):
            parameters = list(parameters)
            self.assertEqual(args, (1.0,))
            self.assertEqual(kwargs, {'error_if_nonfinite': True})
            captured.update({names[id(value)]: value.grad.detach().cpu().clone()
                             for value in parameters if value.grad is not None})
            return original_clip(parameters, *args, **kwargs)

        hook = trained.register_forward_pre_hook(record_call, with_kwargs=True)
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        try:
            with patch.object(torch.nn.utils, 'clip_grad_norm_', side_effect=capture), \
                    contextlib.redirect_stderr(io.StringIO()):
                result = train_local.train_loop(
                    trained, examples, steps=1, learning_rate=1e-3, seed=23,
                    objective=MARKER, gradient_checkpointing=checkpointing)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        finally:
            hook.remove()
            torch.use_deterministic_algorithms(previous)

        self.assertEqual(len(calls), 1, 'a marker step must use exactly one forward pass')
        self.assertEqual(result['steps'], 1)
        self.assertEqual(result['first_step_nll'], result['last_step_nll'])
        self.assertTrue(math.isfinite(result['first_step_nll']))
        self.assertAlmostEqual(result['first_step_nll'], float(expected_loss), places=5)
        self.assertEqual(set(captured), set(oracle_names))
        self.assertTrue(any(bool(value.abs().sum() > 0) for value in captured.values()))
        for name in oracle_names:
            torch.testing.assert_close(captured[name], oracle_gradients[name].float(),
                                       rtol=2e-4, atol=2e-6, msg=name)
        adapters = lora.adapter_state_dict(trained)
        self.assertTrue(all(value.device.type == device for value in trained.parameters()))
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in adapters.values()))
        self.assertTrue(any(not torch.equal(initial_adapters[name], adapters[name].cpu())
                            for name in adapters))
        for name, value in trained.named_parameters():
            if not value.requires_grad:
                torch.testing.assert_close(value.detach().cpu(), base_before[name],
                                           rtol=0, atol=0, msg=f'base parameter changed: {name}')
        return result

    def check_marker_loss_decreases(self, device):
        import torch

        torch.manual_seed(7)
        model = self.tiny_model(device)
        lora.attach_lora(model, rank=2, alpha=4.0, seed=17)
        with contextlib.redirect_stderr(io.StringIO()):
            result = train_local.train_loop(model, marker_examples((1.0, 0.0, 0.0)), steps=30,
                                            learning_rate=5e-3, seed=23, objective=MARKER)
        torch.use_deterministic_algorithms(False)
        self.assertLess(result['last_step_nll'], result['first_step_nll'])
        self.assertGreaterEqual(result['last_step_nll'], 0.0)

    def check_worker_exports_marker_adapter(self, device):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root / 'base'
            self.tiny_model().save_pretrained(base, safe_serialization=True)
            source_hashes = {path.name: train_local.hash_file(path)
                             for path in base.iterdir() if path.is_file()}
            export = root / 'export'
            task = root / 'task.json'
            task.write_text(json.dumps({
                'folder': str(base), 'export': str(export),
                'examples': marker_examples(), 'steps': 2,
                'learning_rate': 0.001, 'seed': 17, 'device': device,
                'objective': MARKER, 'rank': 2, 'alpha': 4.0,
                'gradient_checkpointing': True}))
            output = io.StringIO()
            import torch
            try:
                with contextlib.redirect_stdout(output), \
                        contextlib.redirect_stderr(io.StringIO()):
                    train_adapter.worker(task)
            finally:
                torch.use_deterministic_algorithms(False)
            report = json.loads(output.getvalue())
            self.assertEqual(sorted(path.name for path in export.iterdir()),
                             ['adapter.safetensors'])
            self.assertEqual(source_hashes, {path.name: train_local.hash_file(path)
                                             for path in base.iterdir() if path.is_file()})
            self.assertEqual(report['losses']['steps'], 2)
            self.assertTrue(math.isfinite(report['losses']['last_step_nll']))
            saved = report['adapter']
            self.assertTrue(lora.load_adapter(self.tiny_model(), export / 'adapter.safetensors',
                                              saved['file_pin'], saved['config'], seed=17))


@unittest.skipUnless(TRAINING_AVAILABLE, 'pinned training libraries are not installed')
class MarkerStepCpuTests(MarkerStepChecks, unittest.TestCase):
    def test_marker_step_matches_full_autograd_with_soft_targets(self):
        self.check_marker_step('cpu')

    def test_marker_step_matches_full_autograd_with_hard_target(self):
        self.check_marker_step('cpu', weights=(0.0, 1.0, 0.0))

    def test_marker_step_matches_full_autograd_with_gradient_checkpointing(self):
        self.check_marker_step('cpu', checkpointing=True)

    def test_marker_training_reduces_the_loss(self):
        self.check_marker_loss_decreases('cpu')

    def test_worker_exports_marker_adapter_only(self):
        self.check_worker_exports_marker_adapter('cpu')

    def test_marker_loss_ignores_logits_outside_the_markers(self):
        import torch

        answers = marker_examples()[0]['answers']
        logits = torch.linspace(-2.0, 2.0, 12, requires_grad=True)
        loss = train_local.marker_choice_loss(logits, answers)
        loss.backward()
        selected = torch.log_softmax(logits.detach()[3:6], dim=0)
        self.assertAlmostEqual(float(loss.detach()),
                               float(-(0.75 * selected[0] + 0.25 * selected[1])), places=6)
        outside = [index for index in range(12) if index not in (3, 4, 5)]
        self.assertTrue(bool((logits.grad[outside] == 0).all()))
        torch.testing.assert_close(
            logits.grad[3:6], torch.softmax(logits.detach()[3:6], dim=0) -
            torch.tensor([0.75, 0.25, 0.0]), rtol=1e-5, atol=1e-7)
        with self.assertRaisesRegex(ValueError, 'exceeds the model vocabulary'):
            train_local.marker_choice_loss(logits.detach()[:5], answers)


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_MPS_TRAINING_TESTS'),
                     'set TACK_MPS_TRAINING_TESTS on Apple Silicon')
class MarkerStepMpsTests(MarkerStepChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.backends.mps.is_available():
            raise unittest.SkipTest('PyTorch MPS is not available')
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            raise unittest.SkipTest('MPS checks do not allow PyTorch CPU fallback')

    def test_marker_step_matches_full_autograd_with_soft_targets_on_mps(self):
        self.check_marker_step('mps')

    def test_marker_step_matches_full_autograd_with_hard_target_on_mps(self):
        self.check_marker_step('mps', weights=(0.0, 1.0, 0.0))

    def test_marker_step_matches_full_autograd_with_gradient_checkpointing_on_mps(self):
        self.check_marker_step('mps', checkpointing=True)

    def test_marker_training_reduces_the_loss_on_mps(self):
        self.check_marker_loss_decreases('mps')

    def test_worker_exports_marker_adapter_only_on_mps(self):
        self.check_worker_exports_marker_adapter('mps')


@unittest.skipUnless(TRAINING_AVAILABLE, 'pinned training libraries are not installed')
class MarkerAdapterBoundaryTests(unittest.TestCase):
    def task(self, root, **changes):
        folder = root / 'base'
        folder.mkdir(exist_ok=True)
        task = {'folder': str(folder), 'export': str(root / 'export'),
                'examples': marker_examples(), 'steps': 1, 'learning_rate': 0.001,
                'seed': 17, 'device': 'cpu', 'objective': MARKER, 'rank': 2,
                'alpha': 4.0, 'gradient_checkpointing': True}
        task.update(changes)
        return task

    def test_adapter_cli_offers_marker_choice(self):
        self.assertEqual(train_adapter.ADAPTER_OBJECTIVE_CHOICES['marker-choice'], MARKER)
        args = train_adapter._parser().parse_args(
            ['binary', 'dataset', 'models', '--model', 'qwen3-4b-instruct-2507',
             '--output', 'export', '--steps', '1', '--max-seconds', '30',
             '--objective', 'marker-choice'])
        self.assertEqual(args.objective, 'marker-choice')

    def test_worker_task_accepts_marker_examples_and_rejects_invalid_ones(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_adapter._validate_task(self.task(root))
            multi_token = marker_examples()
            multi_token[0]['answers'][0]['ids'] = [3, 2]
            with self.assertRaisesRegex(ValueError, 'exactly one token'):
                train_adapter._validate_task(self.task(root, examples=multi_token))
            unlabeled = marker_examples()
            del unlabeled[0]['answers'][0]['label_id']
            with self.assertRaisesRegex(ValueError, 'label ID'):
                train_adapter._validate_task(self.task(root, examples=unlabeled))
            with self.assertRaisesRegex(ValueError, 'require the mixed objective'):
                train_adapter._validate_task(
                    self.task(root, second_epoch_views=marker_examples()))

    def test_public_order_epochs_are_rejected_with_marker_choice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'binary').write_text('native fixture')
            (root / 'dataset.jsonl').write_text('')
            argv = [str(root / 'binary'), str(root / 'dataset.jsonl'), str(root / 'models'),
                    '--model', 'qwen3-0.6b', '--output', str(root / 'export'), '--steps', '2',
                    '--max-seconds', '30', '--objective', 'marker-choice']
            train_adapter._validate_args(train_adapter._parser().parse_args(argv))
            with self.assertRaisesRegex(ValueError, 'require the mixed objective'):
                train_adapter._validate_args(
                    train_adapter._parser().parse_args(argv + ['--public-order-epochs']))
            error = io.StringIO()
            with patch.object(train_local, 'prepare_examples') as prepare, \
                    contextlib.redirect_stderr(error):
                self.assertEqual(train_adapter.main(argv + ['--public-order-epochs']), 1)
            prepare.assert_not_called()
            self.assertIn('require the mixed objective', error.getvalue())
            self.assertFalse((root / 'export').exists())

    def test_training_record_binds_the_input_format_to_the_objective(self):
        pin = {'revision': 'a' * 40, 'files': {
            'model.safetensors': {'size': 1, 'sha256': 'b' * 64, 'role': 'weights'}}}
        source = {'kind': 'synthetic', 'dataset': 'fixture', 'revision': 'v1',
                  'license': 'Apache-2.0', 'url': 'local://fixture'}
        cases = [{'id': 'train-case', 'split': 'train', 'source': source}]
        adapter = {'config': {'format': lora.ADAPTER_FORMAT, 'rank': 2, 'alpha': 4.0,
                              'targets': list(lora.TARGETS)}}
        expected = {'marker-choice': (MARKER, V2),
                    'candidate-distribution': (train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE,
                                               'tack-single-question-json-label-v1'),
                    'answer-token': (train_local.ANSWER_TOKEN_OBJECTIVE,
                                     'tack-single-question-json-label-v1'),
                    'public-answer-synthetic-candidate': (
                        train_local.PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                        'tack-single-question-json-label-v1')}
        self.assertEqual(set(expected), set(train_adapter.ADAPTER_OBJECTIVE_CHOICES))
        for choice, (objective, input_format) in expected.items():
            args = SimpleNamespace(model='qwen3-0.6b', objective=choice,
                                   gradient_checkpointing=True, learning_rate=0.0001,
                                   seed=17, max_seconds=30)
            record = train_adapter._training_record(
                args, pin, b'data', cases, [{}], {'steps': 1, 'first_step_nll': 0.5,
                                                  'last_step_nll': 0.4},
                adapter, {}, 'cpu', code_hashes={}, tool_hash='c' * 64)
            self.assertEqual((record['objective'], record['input_format']),
                             (objective, input_format))


@unittest.skipUnless(TRAINING_AVAILABLE and os.environ.get('TACK_TEST_BINARY') and
                     os.environ.get('TACK_TEST_MODEL_ROOT'),
                     'set TACK_TEST_BINARY and TACK_TEST_MODEL_ROOT to reviewed local assets')
class NativeMarkerTests(unittest.TestCase):
    """Opt-in checks against the native binary and pinned Qwen3 assets; never downloads."""

    key = 'qwen3-0.6b'

    def setUp(self):
        self.binary = Path(os.environ['TACK_TEST_BINARY'])
        self.models = Path(os.environ['TACK_TEST_MODEL_ROOT'])
        self.manifest = train_adapter.model_assets.load_manifest()
        self.pin = self.manifest['models'][self.key]
        train_adapter.model_assets.verify_model(self.manifest, self.key, self.models,
                                                require_weights=True)
        self.folder = self.models / self.key / self.pin['revision']

    def test_native_marker_prompts_match_the_python_tokenizer_in_two_segments(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / 'tokenizer.json'))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        config = json.loads((self.folder / 'config.json').read_text())
        base = choice_case()
        variant = choice_case('variant', options=list(reversed(CHOICE['options'])))
        variant['diagnostic'] = {'kind': 'option_order', 'base_case_id': 'base',
                                 'question_id': 'decision'}
        mixed = choice_case('mixed')
        mixed['request']['questions'] = {
            'ready': {'type': 'yes_no', 'instructions': 'Ready?'},
            'risk': {'type': 'score', 'instructions': 'Rate.', 'levels': [
                {'id': 'low', 'description': 'Low <risk>.', 'value': 0.0},
                {'id': 'high', 'description': 'High.', 'value': 1.0}]}}
        mixed['targets'] = {'ready': {'yes': 1.0, 'no': 0.0}, 'risk': {'low': 0.5, 'high': 0.5}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / 'cases.jsonl'
            records = [base, variant, mixed]
            for split in ('development', 'calibration', 'test'):
                records.append(dict(choice_case(f'{split}-case', state={'log': split}),
                                    split=split, family=f'{split}-family'))
            dataset.write_text(''.join(json.dumps(record) + '\n' for record in records))
            validation = subprocess.run([str(self.binary), 'validate', str(dataset)],
                                        capture_output=True, text=True, timeout=30)
            self.assertEqual(validation.returncode, 0, validation.stderr)
            cases = train_local.train_cases(
                train_adapter.admission.parse_records(dataset.read_bytes()))
            self.assertEqual([case['id'] for case in cases], ['base', 'variant', 'mixed'])
            examples = train_local.prepare_examples(
                self.binary, self.models, self.key, self.pin, cases, tokenizer, config, root,
                objective=MARKER)
        self.assertEqual([(example['case_id'], example['question_id']) for example in examples],
                         [('base', 'decision'), ('variant', 'decision'),
                          ('mixed', 'ready'), ('mixed', 'risk')])
        first, second = (tokenizer.encode(marker, add_special_tokens=False).ids
                         for marker in ('A', 'B'))
        self.assertEqual([answer['label_id'] for answer in examples[0]['answers']],
                         ['build', 'dependency-policy', 'test'])
        self.assertEqual([answer['label_id'] for answer in examples[1]['answers']],
                         ['test', 'dependency-policy', 'build'])
        for example in examples:
            self.assertEqual([answer['ids'] for answer in example['answers']][:2],
                             [first, second])
        self.assertEqual([answer['weight'] for answer in examples[1]['answers']],
                         [0.0, 0.25, 0.75])
        self.assertEqual([(answer['label_id'], answer['weight'])
                          for answer in examples[2]['answers']], [('no', 0.0), ('yes', 1.0)])
        train_local.validate_marker_examples(examples)

    def test_native_verifier_accepts_marker_adapter_export_and_rejects_v1_binding(self):
        import torch
        from safetensors.torch import save

        config = json.loads((self.folder / 'config.json').read_text())
        rank = 2
        state = {}
        for layer in range(config['num_hidden_layers']):
            for projection, heads in (('q_proj', config['num_attention_heads']),
                                      ('v_proj', config['num_key_value_heads'])):
                prefix = f'model.layers.{layer}.self_attn.{projection}'
                state[f'{prefix}.lora_A'] = torch.zeros(
                    rank, config['hidden_size'], dtype=torch.float32)
                state[f'{prefix}.lora_B'] = torch.zeros(
                    heads * config['head_dim'], rank, dtype=torch.float32)
        adapter_config = {'format': lora.ADAPTER_FORMAT, 'rank': rank, 'alpha': 4.0,
                          'targets': list(lora.TARGETS)}
        with tempfile.TemporaryDirectory() as temporary:
            export = Path(temporary) / 'export'
            export.mkdir()
            adapter_path = export / lora.ADAPTER_FILE_NAME
            adapter_path.write_bytes(save(state))
            adapter = {'config': adapter_config,
                       'file_pin': train_local.hash_file(adapter_path)}
            files = train_adapter._link_base_files(self.folder, self.pin, export)
            files[lora.ADAPTER_FILE_NAME] = adapter['file_pin']
            cases = [choice_case()]
            args = SimpleNamespace(model=self.key, objective='marker-choice',
                                   gradient_checkpointing=True, learning_rate=0.0001,
                                   seed=17, max_seconds=30)
            record = train_adapter._training_record(
                args, self.pin, b'fixture data', cases, [{'case_id': 'base'}],
                {'steps': 1, 'first_step_nll': 0.5, 'last_step_nll': 0.4},
                adapter, files, 'cpu')
            self.assertEqual((record['objective'], record['input_format']), (MARKER, V2))
            marker = export / 'training.json'
            marker.write_text(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
            identity = train_adapter._verify_native(self.binary, export, self.key, self.pin,
                                                    adapter)
            self.assertEqual(identity['base_model'], self.key)
            self.assertEqual(identity['adapter'], adapter_config)
            self.assertFalse(identity['quality_accepted'])
            for objective, input_format in (
                    (MARKER, 'tack-single-question-json-label-v1'),
                    (train_local.CANDIDATE_DISTRIBUTION_OBJECTIVE, V2)):
                marker.write_text(json.dumps(
                    dict(record, objective=objective, input_format=input_format),
                    sort_keys=True, allow_nan=False) + '\n')
                with self.assertRaisesRegex(ValueError, 'unsupported training format'):
                    train_adapter._verify_native(self.binary, export, self.key, self.pin,
                                                 adapter)


@unittest.skipUnless(TRAINING_AVAILABLE, f'training dependencies unavailable: {TRAINING_IMPORT_ERROR}')
class MarkerOrderConsistencyTests(unittest.TestCase):
    def test_pair_consistency_zero_when_label_aligned_probabilities_match(self):
        import torch

        logits_a = torch.zeros(200, dtype=torch.float32, requires_grad=True)
        logits_b = torch.zeros(200, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            # View A: build=165 (2.0), test=166 (-1.0); View B reversed: test=165 (-1.0), build=166 (2.0)
            logits_a[165], logits_a[166] = 2.0, -1.0
            logits_b[165], logits_b[166] = -1.0, 2.0
        answers_a = [
            {'label_id': 'build', 'ids': [165], 'weight': 1.0},
            {'label_id': 'test', 'ids': [166], 'weight': 0.0},
        ]
        answers_b = [
            {'label_id': 'test', 'ids': [165], 'weight': 0.0},
            {'label_id': 'build', 'ids': [166], 'weight': 1.0},
        ]
        js = train_local.marker_choice_pair_consistency(logits_a, answers_a, logits_b, answers_b)
        self.assertAlmostEqual(float(js.detach()), 0.0, places=6)

    def test_pair_consistency_positive_and_symmetric_when_views_disagree(self):
        import torch

        logits_a = torch.zeros(200, dtype=torch.float32, requires_grad=True)
        logits_b = torch.zeros(200, dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            logits_a[165], logits_a[166] = 2.0, -1.0
            logits_b[165], logits_b[166] = 2.0, -1.0  # reversed labels => opposite prediction
        answers_a = [
            {'label_id': 'build', 'ids': [165], 'weight': 1.0},
            {'label_id': 'test', 'ids': [166], 'weight': 0.0},
        ]
        answers_b = [
            {'label_id': 'test', 'ids': [165], 'weight': 0.0},
            {'label_id': 'build', 'ids': [166], 'weight': 1.0},
        ]
        js_ab = train_local.marker_choice_pair_consistency(logits_a, answers_a, logits_b, answers_b)
        js_ba = train_local.marker_choice_pair_consistency(logits_b, answers_b, logits_a, answers_a)
        self.assertGreater(float(js_ab.detach()), 0.3)
        self.assertAlmostEqual(float(js_ab.detach()), float(js_ba.detach()), places=6)
        js_ab.backward()
        self.assertTrue(bool(torch.isfinite(logits_a.grad).all()))
        self.assertTrue(bool(torch.isfinite(logits_b.grad).all()))


if __name__ == '__main__':
    unittest.main()

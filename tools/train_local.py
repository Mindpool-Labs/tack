"""Offline CPU or Apple MPS full-weight pilot training. Train split only; no quality or calibration claim."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import check_development_admission as admission
from check_forward_parity import VERSIONS
import model_assets

require = model_assets.require
MAX_TRAINING_QUESTIONS = 2500
MAX_SUPPORTED_TRAINING_QUESTIONS = 3500
TRAINING_PROGRESS_INTERVAL = 25
ANSWER_TOKEN_OBJECTIVE = 'complete-answer-token-nll-sum-v1'
CANDIDATE_DISTRIBUTION_OBJECTIVE = 'complete-candidate-distribution-nll-v1'
PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE = 'public-answer-synthetic-candidate-nll-v1'
MARKER_CHOICE_OBJECTIVE = 'marker-choice-distribution-nll-v1'
OBJECTIVE_CHOICES = {
    'answer-token': ANSWER_TOKEN_OBJECTIVE,
    'candidate-distribution': CANDIDATE_DISTRIBUTION_OBJECTIVE,
    'marker-choice': MARKER_CHOICE_OBJECTIVE,
}
INPUT_FORMAT = 'tack-single-question-json-label-v1'
INPUT_FORMAT_V2 = 'tack-single-question-json-label-v2'


def validate_objective(objective):
    require(objective in (ANSWER_TOKEN_OBJECTIVE, CANDIDATE_DISTRIBUTION_OBJECTIVE,
                          PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE,
                          MARKER_CHOICE_OBJECTIVE),
            'unsupported training objective')
    return objective


def objective_input_format(objective):
    """Marker-choice training uses the two-segment v2 prompt; every other objective uses v1."""
    return INPUT_FORMAT_V2 if validate_objective(objective) == MARKER_CHOICE_OBJECTIVE else INPUT_FORMAT


def validate_candidate_answers(answers):
    require(isinstance(answers, list) and 2 <= len(answers) <= 256,
            'candidate count must be 2..256')
    labels = []
    token_sequences = []
    weights = []
    for answer in answers:
        require(isinstance(answer, dict), 'invalid candidate answer')
        label = answer.get('label_id')
        require(isinstance(label, str) and bool(label.strip()),
                'candidate label ID must be nonempty')
        labels.append(label)
        ids = answer.get('ids')
        require(isinstance(ids, (list, tuple)) and bool(ids),
                'candidate answer token IDs must be nonempty')
        require(all(type(token) is int and token >= 0 for token in ids),
                'invalid candidate answer token ID')
        token_sequences.append(tuple(ids))
        weight = answer.get('weight')
        require(isinstance(weight, (int, float)) and not isinstance(weight, bool) and
                math.isfinite(weight), 'candidate target weight must be finite')
        require(0.0 <= weight <= 1.0, 'candidate target weight must be within 0..1')
        weights.append(float(weight))
    require(len(set(labels)) == len(labels), 'candidate label IDs must be unique')
    require(len(set(token_sequences)) == len(token_sequences),
            'candidate token sequences must be unique')
    require(abs(math.fsum(weights) - 1.0) <= 1e-8,
            'candidate target weights must sum to 1 within 1e-8')
    return weights


def candidate_distribution_terms(answer_nlls, target_weights):
    """Return candidate NLL, probabilities, and exact replay gradient coefficients."""
    require(isinstance(answer_nlls, (list, tuple)) and
            2 <= len(answer_nlls) <= 256 and len(answer_nlls) == len(target_weights),
            'candidate count must be 2..256')
    nlls = [float(value) for value in answer_nlls]
    weights = [float(value) for value in target_weights]
    require(all(math.isfinite(value) for value in nlls),
            f'candidate sequence NLLs must be finite: {nlls!r}')
    require(all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in weights),
            'candidate target weights must be finite and within 0..1')
    target_mass = math.fsum(weights)
    require(abs(target_mass - 1.0) <= 1e-8,
            'candidate target weights must sum to 1 within 1e-8')
    scores = [-value for value in nlls]
    maximum = max(scores)
    shifted_scores = [score - maximum for score in scores]
    log_denominator = math.log(math.fsum(math.exp(value) for value in shifted_scores))
    log_probabilities = [value - log_denominator for value in shifted_scores]
    probabilities = [math.exp(value) for value in log_probabilities]
    loss = -math.fsum(weight * log_probability
                      for weight, log_probability in zip(weights, log_probabilities))
    coefficients = [weight - probability * target_mass
                    for weight, probability in zip(weights, probabilities)]
    require(math.isfinite(loss) and loss >= 0.0 and
            all(math.isfinite(value) for value in probabilities + coefficients),
            'nonfinite candidate-distribution objective')
    return loss, probabilities, coefficients


def validate_candidate_examples(examples):
    for example in examples:
        require(isinstance(example, dict), 'invalid candidate training example')
        validate_candidate_answers(example.get('answers'))


def validate_marker_examples(examples):
    """Each candidate of a marker-choice example is exactly one marker token."""
    for example in examples:
        require(isinstance(example, dict), 'invalid marker training example')
        prompt_ids = example.get('prompt_ids')
        require(isinstance(prompt_ids, list) and 1 <= len(prompt_ids) <= 2048 and
                all(type(token) is int and token >= 0 for token in prompt_ids),
                'invalid marker prompt token IDs')
        validate_candidate_answers(example.get('answers'))
        require(all(len(answer['ids']) == 1 for answer in example['answers']),
                'marker candidate must be exactly one token')


def marker_choice_loss(logits, answers):
    """Target-weighted NLL over the marker tokens of one last-position logit vector."""
    import torch
    require(logits.ndim == 1, 'marker loss needs one logit vector')
    marker_ids = [answer['ids'][0] for answer in answers]
    require(all(token < logits.shape[0] for token in marker_ids),
            'marker token ID exceeds the model vocabulary')
    # Scalar indexing has a deterministic backward pass on every supported device.
    marker_logits = torch.stack([logits[token] for token in marker_ids])
    log_probs = torch.nn.functional.log_softmax(marker_logits, dim=0)
    weights = torch.tensor([answer['weight'] for answer in answers],
                           dtype=torch.float32, device=logits.device)
    return -(weights * log_probs).sum()


def marker_choice_pair_consistency(logits_a, answers_a, logits_b, answers_b):
    """Symmetric Jensen-Shannon divergence between two option-order views aligned by label_id."""
    import torch
    require(logits_a.ndim == 1 and logits_b.ndim == 1,
            'marker pair consistency needs two 1D logit vectors')
    by_label_a = {answer['label_id']: answer['ids'][0] for answer in answers_a}
    by_label_b = {answer['label_id']: answer['ids'][0] for answer in answers_b}
    require(set(by_label_a) == set(by_label_b) and len(by_label_a) >= 2,
            'option-order pair must share the same label set')
    labels = sorted(by_label_a)
    aligned_a = torch.stack([logits_a[by_label_a[label]] for label in labels])
    aligned_b = torch.stack([logits_b[by_label_b[label]] for label in labels])
    log_p_a = torch.nn.functional.log_softmax(aligned_a, dim=0)
    log_p_b = torch.nn.functional.log_softmax(aligned_b, dim=0)
    p_a = torch.exp(log_p_a)
    p_b = torch.exp(log_p_b)
    mean_p = torch.clamp(0.5 * (p_a + p_b), min=1e-7)
    log_mean = torch.log(mean_p)
    kl_a = (p_a * (log_p_a - log_mean)).sum()
    kl_b = (p_b * (log_p_b - log_mean)).sum()
    return 0.5 * (kl_a + kl_b)


def validate_public_answers(answers):
    require(isinstance(answers, list) and bool(answers),
            'public answer-token example needs answers')
    sequences = []
    weights = []
    for answer in answers:
        require(isinstance(answer, dict) and set(answer) == {'ids', 'weight'},
                'invalid public answer-token answer')
        ids = answer['ids']
        require(isinstance(ids, (list, tuple)) and bool(ids) and
                all(type(token) is int and token >= 0 for token in ids),
                'invalid public answer token IDs')
        sequences.append(tuple(ids))
        weight = answer['weight']
        require(isinstance(weight, (int, float)) and not isinstance(weight, bool) and
                math.isfinite(weight) and 0 < weight <= 1,
                'public answer target weight must be finite and within (0, 1]')
        weights.append(float(weight))
    require(len(set(sequences)) == len(sequences),
            'public answer token sequences must be unique')
    require(abs(math.fsum(weights) - 1.0) <= 1e-8,
            'public answer target weights must sum to 1 within 1e-8')


def validate_mixed_examples(examples):
    require(isinstance(examples, list) and bool(examples),
            'mixed training needs examples')
    for example in examples:
        require(isinstance(example, dict) and
                example.get('source_kind') in ('public', 'synthetic'),
                'mixed training example has invalid source_kind')
        if example['source_kind'] == 'synthetic':
            validate_candidate_answers(example.get('answers'))
        else:
            validate_public_answers(example.get('answers'))


def select_device(name):
    require(name in ('cpu', 'mps', 'cuda'), 'unsupported training device')
    if name == 'cpu':
        return 'cpu'
    if name == 'cuda':
        import torch
        require(torch.cuda.is_available(), 'CUDA training device is unavailable')
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
        return 'cuda'
    require(os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '1',
            'MPS training does not allow PyTorch CPU fallback')
    import torch
    require(torch.backends.mps.is_available(), 'MPS training device is unavailable')
    return 'mps'


def train_cases(records):
    selected = [case for case in records if case['split'] == 'train']
    require(bool(selected), 'dataset has no training cases')
    require(len({case['id'] for case in selected}) == len(selected), 'duplicate training case ID')
    return selected


def sequence_nll(logits, prompt_length, answer_ids):
    """Sum next-token NLL for the full JSON label and EOS; prompt tokens carry no loss."""
    import torch
    require(prompt_length >= 1 and bool(answer_ids), 'empty prompt or answer')
    require(logits.ndim == 3 and logits.shape[0] == 1, 'loss needs a single sequence')
    require(logits.shape[1] >= prompt_length + len(answer_ids) - 1, 'logits omit answer predictions')
    positions = logits[0, prompt_length - 1:prompt_length + len(answer_ids) - 1].float()
    targets = torch.tensor(answer_ids, dtype=torch.long, device=positions.device)
    return torch.nn.functional.cross_entropy(positions, targets, reduction='sum')


def train_loop(model, examples, steps, learning_rate, seed,
               objective=ANSWER_TOKEN_OBJECTIVE, gradient_checkpointing=False,
               second_epoch_views=None, cosine_min_lr_ratio=None,
               order_consistency_weight=0.0):
    import torch
    validate_objective(objective)
    require(bool(examples) and 1 <= steps <= 10_000, 'training needs examples and 1..10000 steps')
    require(math.isfinite(learning_rate) and 0 < learning_rate <= 0.1, 'invalid learning rate')
    require(type(gradient_checkpointing) is bool,
            'gradient_checkpointing must be a boolean')
    if cosine_min_lr_ratio is not None:
        require(isinstance(cosine_min_lr_ratio, (int, float)) and
                not isinstance(cosine_min_lr_ratio, bool) and
                math.isfinite(cosine_min_lr_ratio) and 0 < cosine_min_lr_ratio <= 1.0,
                'cosine_min_lr_ratio must be finite and within (0, 1]')
    require(isinstance(order_consistency_weight, (int, float)) and
            not isinstance(order_consistency_weight, bool) and
            math.isfinite(order_consistency_weight) and order_consistency_weight >= 0.0,
            'order_consistency_weight must be a finite nonnegative number')
    candidate_distribution = objective == CANDIDATE_DISTRIBUTION_OBJECTIVE
    mixed_objective = objective == PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE
    marker_choice = objective == MARKER_CHOICE_OBJECTIVE
    if order_consistency_weight > 0.0:
        require(marker_choice, 'order_consistency_weight requires the marker-choice objective')
    if candidate_distribution:
        validate_candidate_examples(examples)
    elif mixed_objective:
        validate_mixed_examples(examples)
    elif marker_choice:
        validate_marker_examples(examples)
    order_groups = {}
    if order_consistency_weight > 0.0:
        for example in examples:
            group = example.get('order_group')
            if isinstance(group, str) and group:
                order_groups.setdefault(group, []).append(example)
        order_groups = {group: members for group, members in order_groups.items()
                        if len(members) >= 2}
    schedule = second_by_id = None
    if second_epoch_views is not None:
        import public_order_epochs
        require(mixed_objective, 'public order epochs require the mixed objective')
        validate_mixed_examples(second_epoch_views)
        schedule = public_order_epochs.make_schedule(examples, second_epoch_views, steps, seed)
        second_by_id = {(item['case_id'], item['question_id']): item
                        for item in second_epoch_views}
    if gradient_checkpointing:
        config = getattr(model, 'config', None)
        attention_dropout = getattr(config, 'attention_dropout', 0.0)
        require(isinstance(attention_dropout, (int, float)) and
                not isinstance(attention_dropout, bool) and
                math.isfinite(attention_dropout) and attention_dropout == 0.0,
                'gradient checkpointing requires attention_dropout=0')
        dropout_types = torch.nn.modules.dropout._DropoutNd
        require(all(module.p == 0.0 for module in model.modules()
                    if isinstance(module, dropout_types)),
                'gradient checkpointing requires all dropout probabilities to be zero')
        enable_checkpointing = getattr(model, 'gradient_checkpointing_enable', None)
        require(callable(enable_checkpointing),
                'model does not support gradient checkpointing')
        enable_checkpointing(gradient_checkpointing_kwargs={'use_reentrant': False})
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model.train() if gradient_checkpointing else (
        model.eval() if candidate_distribution or mixed_objective or marker_choice
        else model.train())
    device = next(model.parameters()).device
    trainable_parameters = [parameter for parameter in model.parameters()
                            if parameter.requires_grad]
    require(bool(trainable_parameters), 'model has no trainable parameters')
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    order = list(range(len(examples)))
    randomizer = random.Random(seed)
    first = last = None
    started = time.monotonic()
    if marker_choice:
        config = getattr(model, 'config', None)
        max_pos = getattr(config, 'max_position_embeddings', None)
        vocab_size = getattr(config, 'vocab_size', None)
        for example in examples:
            if type(max_pos) is int and max_pos > 0:
                require(len(example['prompt_ids']) + 1 <= max_pos,
                        'marker prompt exceeds model context')
            if type(vocab_size) is int and vocab_size > 0:
                require(all(token < vocab_size for token in example['prompt_ids']),
                        'marker prompt token ID exceeds the model vocabulary')
                require(all(answer['ids'][0] < vocab_size for answer in example['answers']),
                        'marker token ID exceeds the model vocabulary')
    for step in range(steps):
        if cosine_min_lr_ratio is not None:
            progress = step / max(1, steps - 1)
            step_lr = learning_rate * (
                cosine_min_lr_ratio + 0.5 * (1.0 - cosine_min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group['lr'] = step_lr
        if schedule is None:
            if step % len(order) == 0:
                randomizer.shuffle(order)
            example = examples[order[step % len(order)]]
        else:
            index, view = schedule[step]
            original = examples[index]
            example = (second_by_id[(original['case_id'], original['question_id'])]
                       if view else original)
        optimizer.zero_grad(set_to_none=True)
        use_candidate_distribution = candidate_distribution or (
            mixed_objective and example['source_kind'] == 'synthetic')
        if marker_choice:
            tokens = torch.tensor([example['prompt_ids']], dtype=torch.long, device=device)
            logits = model(input_ids=tokens, use_cache=False,
                           logits_to_keep=1).logits[0, -1, :].float()
            group_key = example.get('order_group') if order_consistency_weight > 0.0 else None
            peers = [m for m in order_groups.get(group_key, ()) if m['case_id'] != example['case_id']] if group_key else ()
            if peers:
                twin = randomizer.choice(peers)
                twin_tokens = torch.tensor([twin['prompt_ids']], dtype=torch.long, device=device)
                twin_logits = model(input_ids=twin_tokens, use_cache=False,
                                    logits_to_keep=1).logits[0, -1, :].float()
                loss_a = marker_choice_loss(logits, example['answers'])
                loss_b = marker_choice_loss(twin_logits, twin['answers'])
                js_loss = marker_choice_pair_consistency(logits, example['answers'], twin_logits, twin['answers'])
                loss = 0.5 * (loss_a + loss_b) + float(order_consistency_weight) * js_loss
            else:
                loss = marker_choice_loss(logits, example['answers'])
            require(bool(torch.isfinite(loss)), 'nonfinite marker training loss')
            loss.backward()
            question_loss = float(loss.detach())
        elif use_candidate_distribution:
            answer_nlls = []
            with torch.no_grad():
                for answer in example['answers']:
                    ids = example['prompt_ids'] + answer['ids']
                    tokens = torch.tensor([ids], dtype=torch.long, device=device)
                    logits = model(input_ids=tokens, use_cache=False,
                                   logits_to_keep=len(answer['ids']) + 1).logits
                    nll = sequence_nll(logits, 1, answer['ids'])
                    require(bool(torch.isfinite(nll)), 'nonfinite candidate sequence NLL')
                    answer_nlls.append(nll.detach().cpu().item())
            target_weights = [answer['weight'] for answer in example['answers']]
            question_loss, _probabilities, coefficients = candidate_distribution_terms(
                answer_nlls, target_weights)
            for answer, expected_nll, coefficient in zip(
                    example['answers'], answer_nlls, coefficients):
                ids = example['prompt_ids'] + answer['ids']
                tokens = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=tokens, use_cache=False,
                               logits_to_keep=len(answer['ids']) + 1).logits
                nll = sequence_nll(logits, 1, answer['ids'])
                require(bool(torch.isfinite(nll)), 'nonfinite candidate replay NLL')
                replayed_nll = nll.detach().cpu().item()
                require(abs(replayed_nll - expected_nll) <= 1e-5 * max(1.0, expected_nll),
                        'candidate replay NLL drift')
                replay_loss = nll * coefficient
                require(bool(torch.isfinite(replay_loss)), 'nonfinite candidate replay loss')
                replay_loss.backward()
        else:
            question_loss = 0.0
            for answer in example['answers']:
                ids = example['prompt_ids'] + answer['ids']
                tokens = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=tokens, use_cache=False,
                               logits_to_keep=len(answer['ids']) + 1).logits
                loss = sequence_nll(logits, 1, answer['ids']) * answer['weight']
                require(bool(torch.isfinite(loss)), 'nonfinite training loss')
                loss.backward()
                question_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        first = question_loss if first is None else first
        last = question_loss
        completed = step + 1
        if completed == 1 or completed % TRAINING_PROGRESS_INTERVAL == 0 or completed == steps:
            elapsed = max(0.0, time.monotonic() - started)
            remaining = elapsed / completed * (steps - completed)
            print(f'training progress: step={completed}/{steps} elapsed_seconds={elapsed:.1f} '
                  f'estimated_remaining_seconds={remaining:.1f}', file=sys.stderr, flush=True)
    return {'steps': steps, 'first_step_nll': first, 'last_step_nll': last}


def prepare_examples(binary, directory, key, pin, cases, tokenizer, config, temporary,
                     objective=ANSWER_TOKEN_OBJECTIVE, *,
                     max_training_questions=MAX_TRAINING_QUESTIONS):
    require(type(max_training_questions) is int and
            1 <= max_training_questions <= MAX_SUPPORTED_TRAINING_QUESTIONS,
            f'max_training_questions must be an integer from 1 to {MAX_SUPPORTED_TRAINING_QUESTIONS}')
    validate_objective(objective)
    marker_choice = objective == MARKER_CHOICE_OBJECTIVE
    command_flags = ['--v2', '--marker-choice'] if marker_choice else []
    examples = []
    model_type = pin.get('model_type', 'qwen3')
    markup = chat_markup(model_type)
    end = tokenizer.token_to_id(markup['end'])
    special = {id for id, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    eos = config['eos_token_id']
    # A Gemma 4 root config lists every EOS id and keeps the text limits in text_config.
    gemma = model_type == GEMMA4
    require(end in special and type(end) is int and
            (eos == end or (gemma and isinstance(eos, list) and end in eos)),
            'invalid pinned end token')
    limits = config['text_config'] if gemma else config
    for case in cases:
        require(case['split'] == 'train', 'non-training case reached preparation')
        source_kind = None
        if objective == PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE:
            require(isinstance(case.get('source'), dict) and
                    case['source'].get('kind') in ('public', 'synthetic'),
                    'mixed training requires public or synthetic source kind')
            source_kind = case['source']['kind']
        path = temporary / 'request.json'
        path.write_text(json.dumps(case['request'], ensure_ascii=False), encoding='utf-8')
        result = subprocess.run([str(binary.resolve()), 'prepare', str(directory.resolve()), key, str(path)] + command_flags,
                                capture_output=True, text=True, timeout=30)
        require(result.returncode == 0, 'Rust training preparation failed: ' + result.stderr)
        prepared = json.loads(result.stdout, object_pairs_hook=model_assets.unique_object)
        require(prepared['model'] == key and prepared['revision'] == pin['revision'], 'model identity differs')
        require(prepared['format'] == objective_input_format(objective) and prepared['tokenizer_version'] == '0.23.2', 'input format differs')
        require(prepared['tokenizer_sha256'] == pin['files']['tokenizer.json']['sha256'] and
                prepared['template_sha256'] == pin['files']['tokenizer_config.json']['sha256'], 'tokenizer metadata differs')
        require([item['question_id'] for item in prepared['questions']] == sorted(case['request']['questions']), 'prepared questions differ')
        for item in prepared['questions']:
            question_id = item['question_id']
            question = case['request']['questions'][question_id]
            if marker_choice:
                examples.append(_marker_example(case, question_id, question, item, tokenizer,
                                                limits, special, markup))
                require(len(examples) <= max_training_questions,
                        f'pilot training supports at most {max_training_questions} questions')
                continue
            require(json.loads(item['messages'][1]['content']) == {'version': 1, 'state': case['request']['state'], 'questions': {question_id: question}}, 'prepared question content differs')
            prompt_ids = tokenizer.encode(item['prompt'], add_special_tokens=False).ids
            require(prompt_ids == item['token_ids'] and len(prompt_ids) == item['token_count'], 'Rust/Python token IDs differ')
            require(hashlib.sha256(item['prompt'].encode()).hexdigest() == item['prompt_sha256'], 'prompt hash differs')
            require(1 <= len(prompt_ids) <= 2048, 'invalid prompt token budget')
            lengths = admission.answer_lengths(tokenizer, question, end, special)
            require(len(prompt_ids) + max(lengths) <= limits['max_position_embeddings'], 'answer exceeds model context')
            answers = []
            for label in admission.answer_ids(question):
                weight = case['targets'][question_id][label]
                use_candidates = objective == CANDIDATE_DISTRIBUTION_OBJECTIVE or (
                    objective == PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE and
                    source_kind == 'synthetic')
                if weight > 0 or use_candidates:
                    text = json.dumps(label, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e')
                    answer = {'ids': tokenizer.encode(text, add_special_tokens=False).ids + [end],
                              'weight': weight}
                    if use_candidates:
                        answer['label_id'] = label
                    answers.append(answer)
            require(bool(answers), 'question has no positive target')
            if objective == CANDIDATE_DISTRIBUTION_OBJECTIVE or (
                    objective == PUBLIC_ANSWER_SYNTHETIC_CANDIDATE_OBJECTIVE and
                    source_kind == 'synthetic'):
                validate_candidate_answers(answers)
            example = {'case_id': case['id'], 'question_id': question_id,
                       'prompt_ids': prompt_ids, 'answers': answers}
            if source_kind is not None:
                example['source_kind'] = source_kind
            examples.append(example)
            require(len(examples) <= max_training_questions,
                    f'pilot training supports at most {max_training_questions} questions')
    return examples


def _marked_question(question, markers):
    """The prompt form of a question: markers replace the caller label IDs."""
    if question['type'] == 'yes_no':
        details = [{'description': label} for label in admission.answer_ids(question)]
    elif question['type'] == 'choice':
        details = [{'description': option['description']} for option in question['options']]
    else:
        details = [{'description': level['description'], 'value': level['value']}
                   for level in question['levels']]
    return {'type': question['type'], 'instructions': question['instructions'],
            'labels': [{'marker': marker['marker'], **detail}
                       for marker, detail in zip(markers, details)]}


GEMMA4 = 'gemma4'


def chat_markup(model_type):
    """The pinned chat template pieces that crates/tack-runtime/src/lib.rs renders.

    head(system, line) is the static v2 prefix; tails(state_line) lists the accepted
    endings after it. Gemma 4 closes an empty thought channel when thinking is off.
    """
    if model_type == GEMMA4:
        return {
            'end': '<turn|>',
            'head': lambda system, line: (f'<bos><|turn>system\n{system}<turn|>\n'
                                          f'<|turn>user\n{line}\n'),
            'tails': lambda state_line: (
                f'{state_line}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>',),
        }
    return {
        'end': '<|im_end|>',
        'head': lambda system, line: (f'<|im_start|>system\n{system}<|im_end|>\n'
                                      f'<|im_start|>user\n{line}\n'),
        'tails': lambda state_line: (
            f'{state_line}<|im_end|>\n<|im_start|>assistant\n',
            f'{state_line}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'),
    }


def _marker_example(case, question_id, question, item, tokenizer, config, special, markup=None):
    """Check one v2 marker prompt against the Python tokenizer and build its training example."""
    markup = markup or chat_markup('qwen3')
    labels = admission.answer_ids(question)
    markers = item.get('markers')
    require(isinstance(markers, list) and
            all(isinstance(marker, dict) and set(marker) == {'label_id', 'marker', 'token_id'}
                for marker in markers) and
            [marker['label_id'] for marker in markers] == labels,
            'prepared markers differ from the question labels')
    for marker in markers:
        token = marker['token_id']
        require(type(token) is int and token >= 0 and token not in special and
                isinstance(marker['marker'], str) and
                tokenizer.encode(marker['marker'], add_special_tokens=False).ids == [token],
                'prepared marker is not one valid token')
    system = item['messages'][0]['content']
    content = item['messages'][1]['content']
    line, boundary, state_line = content.partition('\n')
    require(boundary == '\n' and '\n' not in state_line,
            'v2 user content lacks its segment boundary')
    require(json.loads(line, object_pairs_hook=model_assets.unique_object) ==
            {'version': 1, 'question_id': question_id,
             'question': _marked_question(question, markers)} and
            json.loads(state_line, object_pairs_hook=model_assets.unique_object) ==
            {'state': case['request']['state']}, 'prepared question content differs')
    prompt = item['prompt']
    head = markup['head'](system, line)
    require(prompt.startswith(head), 'v2 prompt prefix differs from its layout')
    tail = prompt[len(head):]
    require(tail in markup['tails'](state_line),
            'v2 prompt tail differs from its verified state and chat template')
    head_ids = tokenizer.encode(head, add_special_tokens=False).ids
    tail_ids = tokenizer.encode(tail, add_special_tokens=False).ids
    require(bool(head_ids) and bool(tail_ids), 'v2 prompt segments must both contain tokens')
    prompt_ids = head_ids + tail_ids
    require(prompt_ids == item['token_ids'] and len(prompt_ids) == item['token_count'] and
            len(head_ids) == item['prefix_token_count'], 'Rust/Python token IDs differ')
    require(hashlib.sha256(head.encode()).hexdigest() == item['prefix_sha256'],
            'prefix hash differs')
    require(hashlib.sha256(prompt.encode()).hexdigest() == item['prompt_sha256'],
            'prompt hash differs')
    require(1 <= len(prompt_ids) <= 2048, 'invalid prompt token budget')
    require(len(prompt_ids) + 1 <= config['max_position_embeddings'],
            'answer exceeds model context')
    target = case['targets'][question_id]
    answers = [{'label_id': marker['label_id'], 'ids': [marker['token_id']],
                'weight': float(target[marker['label_id']])} for marker in markers]
    validate_candidate_answers(answers)
    return {'case_id': case['id'], 'question_id': question_id,
            'prompt_ids': prompt_ids, 'answers': answers}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1_048_576), b''):
            digest.update(block)
    return {'size': path.stat().st_size, 'sha256': digest.hexdigest()}


def publish_directory(source, output):
    """Exclusive directory creation; training.json is the completion marker, linked last."""
    output.mkdir()
    linked = []
    try:
        files = sorted(path for path in source.iterdir() if path.name != 'training.json')
        for path in files + [source / 'training.json']:
            require(path.is_file() and not path.is_symlink(), 'invalid checkpoint export file')
            destination = output / path.name
            os.link(path, destination)
            linked.append(destination)
    except BaseException:
        for path in reversed(linked):
            path.unlink()
        output.rmdir()
        raise


def worker(path):
    task = json.loads(path.read_text(), object_pairs_hook=model_assets.unique_object)
    objective = validate_objective(task.get('objective', ANSWER_TOKEN_OBJECTIVE))
    import torch
    from transformers import AutoModelForCausalLM
    device = select_device(task.get('device', 'cpu'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(task['seed'])
    model = AutoModelForCausalLM.from_pretrained(task['folder'], local_files_only=True,
                                                trust_remote_code=False, use_safetensors=True,
                                                dtype=torch.float32, attn_implementation='eager').to(device)
    result = train_loop(model, task['examples'], task['steps'], task['learning_rate'],
                        task['seed'], objective=objective)
    model.eval()
    model.to('cpu')
    model.save_pretrained(task['export'], push_to_hub=False, max_shard_size='50GB')
    print(json.dumps(result, allow_nan=False))


def run_training_worker(command, timeout, stderr=None):
    """Keep final JSON on stdout and let worker progress/errors stream to stderr."""
    return subprocess.run(command, stdout=subprocess.PIPE, text=True, stderr=stderr, timeout=timeout)


def main():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        worker(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--model', required=True, choices=('qwen3-0.6b', 'smollm2-360m-instruct'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', required=True, type=int)
    parser.add_argument('--max-seconds', required=True, type=int)
    parser.add_argument('--learning-rate', type=float, default=0.00001)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--objective', choices=tuple(OBJECTIVE_CHOICES), default='answer-token')
    args = parser.parse_args()
    try:
        objective = validate_objective(OBJECTIVE_CHOICES[args.objective])
        device = select_device(args.device)
        require(1 <= args.steps <= 10_000 and 1 <= args.max_seconds <= 86_400, 'invalid step or time limit')
        require(math.isfinite(args.learning_rate) and 0 < args.learning_rate <= 0.1, 'invalid learning rate')
        require(0 <= args.seed <= 2**32 - 1, 'invalid seed')
        require(not args.output.exists() and not args.output.is_symlink(), 'output already exists')
        for package, version in VERSIONS.items():
            require(importlib.metadata.version(package) == version, f'{package} must be {version}')
        from tokenizers import Tokenizer
        manifest = model_assets.load_manifest()
        model_assets.verify_model(manifest, args.model, args.directory, require_weights=True)
        pin = manifest['models'][args.model]
        folder = (args.directory / args.model / pin['revision']).resolve()
        tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        config = json.loads((folder / 'config.json').read_text())
        with args.dataset.open('rb') as source:
            data = source.read(admission.MAX_DATA_BYTES + 1)
        require(len(data) <= admission.MAX_DATA_BYTES, 'dataset exceeds 128 MiB')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.tack-training-', dir=args.output.parent) as temporary:
            temporary = Path(temporary)
            snapshot = temporary / 'dataset.jsonl'
            snapshot.write_bytes(data)
            validation = subprocess.run([str(args.binary.resolve()), 'validate', str(snapshot)], capture_output=True, text=True, timeout=30)
            require(validation.returncode == 0, 'Rust dataset validation failed: ' + validation.stderr)
            require(set(json.loads(validation.stdout)['splits']) == {'train','development','calibration','test'}, 'training requires all four splits')
            cases = train_cases(admission.parse_records(data))
            examples = prepare_examples(args.binary, args.directory, args.model, pin, cases,
                                        tokenizer, config, temporary, objective=objective)
            export = temporary / 'export'
            task = {'folder': str(folder), 'export': str(export), 'examples': examples,
                    'steps': args.steps, 'learning_rate': args.learning_rate, 'seed': args.seed,
                    'device': device, 'objective': objective}
            task_path = temporary / 'task.json'
            task_path.write_text(json.dumps(task, allow_nan=False))
            result = run_training_worker(
                [sys.executable, str(Path(__file__).resolve()), '--worker', str(task_path)],
                args.max_seconds)
            require(result.returncode == 0,
                    f'training worker failed with exit code {result.returncode}; see worker stderr above')
            losses = json.loads(result.stdout)
            # Keep the pinned inference configuration and tokenizer unchanged.
            shutil.copyfile(folder / 'config.json', export / 'config.json')
            for name in ('tokenizer.json','tokenizer_config.json','generation_config.json','README.md','LICENSE'):
                if (folder / name).exists():
                    shutil.copyfile(folder / name, export / name)
            require((export / 'model.safetensors').is_file(), 'training did not export a single safetensors checkpoint')
            summary = {'format': 'tack-training-v1', 'base_model': args.model, 'base_revision': pin['revision'],
                       'base_weights_sha256': pin['files']['model.safetensors']['sha256'],
                       'data_sha256': hashlib.sha256(data).hexdigest(), 'split': 'train',
                       'training_cases': len(cases), 'training_questions': len(examples),
                       'training_sources': [json.loads(source) for source in sorted({json.dumps(case['source'], sort_keys=True) for case in cases})],
                       'training_records_sha256': hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
                       'record_digest_encoding': 'python-json-sort-keys-array-v1', 'objective': objective,
                       'runtime_versions': VERSIONS, 'device': device, 'precision': 'f32',
                       'input_format': objective_input_format(objective),
                       'optimizer': {'name': 'adamw', 'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 0.01},
                       'gradient_norm_limit': 1.0, 'torch_threads': 4, 'torch_interop_threads': 1,
                       'deterministic_algorithms': True, 'training_tool_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'learning_rate': args.learning_rate, 'seed': args.seed, 'max_seconds': args.max_seconds,
                       'calibrated': False, 'quality_accepted': False, **losses,
                       'files': {path.name: hash_file(path) for path in export.iterdir()}}
            (export / 'training.json').write_text(json.dumps(summary, sort_keys=True, allow_nan=False) + '\n')
            publish_directory(export, args.output)
            print(json.dumps(summary, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as error:
        print('local training failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

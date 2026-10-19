"""Deterministic public-only option views and two-epoch training schedules."""

import copy
import hashlib
import json
import math
import random


VERSION = 'tack-public-order-two-epoch-v1'
MAX_EXAMPLES = 3500
MAX_PROMPT_TOKENS = 2048


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _seed(seed):
    _require(type(seed) is int and 0 <= seed <= 0xFFFFFFFF,
             'seed must be an integer from 0 to 2^32-1')


def _public_case(case):
    source = case.get('source')
    return isinstance(source, dict) and source.get('kind') == 'public'


def public_epoch_two_cases(cases, seed):
    """Return deep-copied public training cases with deterministic choice orders."""
    _seed(seed)
    _require(isinstance(cases, list), 'cases must be a list')
    identities = set()
    output = []
    for case in cases:
        _require(isinstance(case, dict) and case.get('split') == 'train',
                 'all cases must be training cases')
        ident = case.get('id')
        _require(isinstance(ident, str) and ident and ident not in identities,
                 'case IDs must be unique nonempty strings')
        identities.add(ident)
        _require(isinstance(case.get('source'), dict) and
                 case['source'].get('kind') in ('public', 'synthetic'),
                 'case source must be public or synthetic')
        if not _public_case(case):
            continue
        transformed = copy.deepcopy(case)
        questions = transformed.get('request', {}).get('questions')
        _require(isinstance(questions, dict) and bool(questions),
                 'public case must contain questions')
        for question_id, question in questions.items():
            _require(isinstance(question_id, str) and isinstance(question, dict),
                     'invalid public question')
            _require(question.get('type') == 'choice',
                     'public second epoch supports choice questions only')
            options = question.get('options')
            _require(isinstance(options, list) and len(options) >= 2,
                     'public choice question requires at least two options')
            option_ids = [option.get('id') if isinstance(option, dict) else None
                          for option in options]
            _require(all(isinstance(value, str) and value for value in option_ids) and
                     len(set(option_ids)) == len(option_ids),
                     'public choice option IDs must be unique nonempty strings')
            key = lambda option: hashlib.sha256(_canonical(
                [VERSION, seed, ident, question_id, option['id']])).digest()
            reordered = sorted(options, key=key)
            if reordered == options:
                reordered = reordered[1:] + reordered[:1]
            question['options'] = reordered
        output.append(transformed)
    return output


def _identity(example):
    _require(isinstance(example, dict), 'prepared example must be an object')
    case_id, question_id = example.get('case_id'), example.get('question_id')
    _require(isinstance(case_id, str) and case_id and
             isinstance(question_id, str) and question_id,
             'prepared example requires case_id and question_id')
    return case_id, question_id


def _validate_example(example):
    _identity(example)
    kind = example.get('source_kind')
    _require(kind in ('public', 'synthetic'),
             'source_kind must be public or synthetic')
    prompt = example.get('prompt_ids')
    _require(isinstance(prompt, list) and 1 <= len(prompt) <= MAX_PROMPT_TOKENS and
             all(type(token) is int and token >= 0 for token in prompt),
             'prompt_ids must contain 1 to 2048 nonnegative integer tokens')
    answers = example.get('answers')
    _require(isinstance(answers, list) and bool(answers), 'answers must be a nonempty list')
    labels = set()
    for answer in answers:
        _require(isinstance(answer, dict), 'answer must be an object')
        ids, weight = answer.get('ids'), answer.get('weight')
        _require(isinstance(ids, list) and bool(ids) and
                 all(type(token) is int and token >= 0 for token in ids),
                 'answer ids must be nonempty nonnegative integer tokens')
        _require(type(weight) in (int, float) and math.isfinite(weight) and 0 <= weight <= 1,
                 'answer weight must be finite and within 0..1')
        if 'label_id' in answer:
            label = answer['label_id']
            _require(isinstance(label, str) and label and label not in labels,
                     'answer label IDs must be unique nonempty strings')
            labels.add(label)
    _require(abs(math.fsum(answer['weight'] for answer in answers) - 1.0) <= 1e-8,
             'answer weights must sum to one')


def _validated(examples, name):
    _require(isinstance(examples, list) and bool(examples),
             f'{name} must be a nonempty list')
    result = {}
    for example in examples:
        _validate_example(example)
        identity = _identity(example)
        _require(identity not in result, f'{name} contains duplicate question identity')
        result[identity] = example
    return result


def _check_pair(original, view):
    _require(original['source_kind'] == 'public' and view['source_kind'] == 'public',
             'second views must match public examples')
    _require(original['answers'] == view['answers'],
             'public view answer data differs from original')
    _require(original['prompt_ids'] != view['prompt_ids'],
             'public view prompt must differ from original')


def _validate_views(examples, second_views):
    originals = _validated(examples, 'examples')
    _require(len(originals) <= MAX_EXAMPLES, 'at most 3500 questions are supported')
    views = _validated(second_views, 'second_views')
    public_ids = {key for key, example in originals.items()
                  if example['source_kind'] == 'public'}
    _require(set(views) == public_ids,
             'second_views must contain exactly one view for every public question')
    for key in public_ids:
        _check_pair(originals[key], views[key])
    return originals, views, public_ids


def _valid_schedule(examples, second_views, schedule):
    originals, views, public_ids = _validate_views(examples, second_views)
    count = len(examples)
    _require(isinstance(schedule, list) and len(schedule) == 2 * count,
             'schedule must contain exactly two epochs')
    # The manifest checks structure; make_schedule binds the seeded visit order.
    seen = [set(), set()]
    for position, entry in enumerate(schedule):
        _require(isinstance(entry, (tuple, list)) and len(entry) == 2 and
                 all(type(value) is int for value in entry),
                 'schedule entries must be integer (example_index, view_index) pairs')
        index, view_index = entry
        _require(0 <= index < count and view_index in (0, 1),
                 'schedule entry references an unknown example or view')
        epoch = position // count
        _require(index not in seen[epoch], 'schedule epoch repeats an example')
        seen[epoch].add(index)
        identity = _identity(examples[index])
        expected_view = 1 if epoch == 1 and identity in public_ids else 0
        _require(view_index == expected_view,
                 'schedule uses an invalid view for its epoch')
    _require(all(len(items) == count for items in seen),
             'schedule epoch omits an example')
    return originals, views, public_ids


def make_schedule(examples, second_views, steps, seed):
    """Reproduce train_local's two mutable-list shuffles and attach second views."""
    _seed(seed)
    _require(type(steps) is int and steps == 2 * len(examples),
             'steps must equal two times the number of examples')
    _originals, _views, public_ids = _validate_views(examples, second_views)
    order = list(range(len(examples)))
    randomizer = random.Random(seed)
    schedule = []
    for epoch in range(2):
        randomizer.shuffle(order)
        for index in order:
            identity = _identity(examples[index])
            view = 1 if epoch == 1 and identity in public_ids else 0
            schedule.append((index, view))
    _valid_schedule(examples, second_views, schedule)
    return schedule


def schedule_manifest(examples, second_views, schedule):
    """Return compact JSON-compatible counts and content-bound SHA-256 digests."""
    originals, views, public_ids = _valid_schedule(examples, second_views, schedule)
    prepared = {'originals': examples, 'second_views': second_views}
    ordered_schedule = [list(entry) for entry in schedule]
    original_indices = {_identity(item): index for index, item in enumerate(examples)}
    view_indices = {_identity(item): index for index, item in enumerate(second_views)}
    mapping = [{'case_id': key[0], 'question_id': key[1],
                'original_index': original_indices[key], 'view_index': view_indices[key]}
               for key in sorted(public_ids)]
    return {'version': VERSION, 'unique_question_count': len(originals),
            'public_count': len(public_ids), 'prepared_view_count': len(examples) + len(views),
            'updates': len(schedule), 'prepared_sha256': _digest(prepared),
            'schedule_sha256': _digest({'mapping': mapping, 'schedule': ordered_schedule})}

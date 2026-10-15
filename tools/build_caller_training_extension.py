"""Build deterministic caller-state training and development challenge cases."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import build_dataset
import build_training_extension as extension
import check_development_admission as admission


DATASET = 'tack-caller-training-v1'
PREFIX = 'caller-state:'
CHOICE_FIELDS = {
    'train': [('color', ['amber', 'blue']), ('shape', ['circle', 'diamond', 'hexagon']),
              ('fruit', ['fig', 'kiwi', 'plum', 'pear']), ('animal', ['badger', 'ibis']),
              ('direction', ['east', 'north', 'south']), ('vehicle', ['canoe', 'glider', 'scooter', 'tram']),
              ('season', ['autumn', 'spring']), ('language', ['Basque', 'Finnish', 'Welsh'])],
    'development': [('fabric', ['canvas', 'denim']), ('drink', ['cocoa', 'tonic', 'water']),
                    ('instrument', ['banjo', 'cello', 'oboe', 'viola']), ('tool', ['chisel', 'file']),
                    ('flower', ['iris', 'lupine', 'zinnia']), ('planet', ['Juno', 'Orin', 'Vela', 'Yara']),
                    ('sport', ['curling', 'fencing']), ('furniture', ['dresser', 'settee', 'wardrobe'])],
}
NUMERIC_FIELDS = {
    'train': ['parcel_count', 'queue_depth', 'buffer_size', 'job_count', 'batch_size', 'sample_count', 'item_count', 'task_count'],
    'development': ['ticket_total', 'crate_weight', 'sheet_length', 'lane_width', 'tank_volume', 'path_length', 'stock_count', 'stack_height'],
}
YES_RULES = [('at least', lambda x, t: x >= t), ('greater than', lambda x, t: x > t),
             ('less than', lambda x, t: x < t), ('at most', lambda x, t: x <= t)]


def _source():
    return {'kind': 'synthetic', 'dataset': DATASET,
            'revision': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'license': 'Apache-2.0', 'url': 'local:tools/build_caller_training_extension.py'}


def _label(domain, slot, literal=False, literal_value=None):
    if literal:
        return literal_value if literal_value is not None else f'band-{slot}'
    digest = hashlib.sha256(f'{domain}/option/{slot}'.encode()).hexdigest()[:12]
    return 'answer-' + digest


def _case(role, task, domain, variant, state, question, gold, diagnostic=None):
    case = build_dataset.make_case(PREFIX + f'{role}/{task}/{domain}/{variant}',
                                  f'caller-{role}-{task}-{domain}', role, _source(),
                                  state, question, gold)
    if diagnostic:
        kind, base_id = diagnostic
        case['diagnostic'] = {'kind': kind, 'base_case_id': base_id, 'question_id': 'decision'}
    return case


def _choice_cases(role):
    cases = []
    for domain_index, (field, values) in enumerate(CHOICE_FIELDS[role]):
        width = len(values)
        orders = list(dict.fromkeys(
            [tuple((i + shift) % width for i in range(width)) for shift in range(width)] +
            [tuple((shift - i) % width for i in range(width)) for shift in range(width)]))
        for state_index, value in enumerate(values):
            next_value = values[(state_index + 1) % width]
            state = {field: value, 'alternate_' + field: next_value,
                     'irrelevant_index': (domain_index * 17 + 3) % 97}
            for criterion, selected_value in [('primary', value), ('alternate', next_value)]:
                option_ids = [_label(field, i, literal=(domain_index % 2 == 0),
                                     literal_value=values[i]) for i in range(width)]
                gold = option_ids[values.index(selected_value)]
                base_id = PREFIX + f'{role}/choice/{field}/{state_index}/{criterion}/0'
                for order_index, order in enumerate(orders):
                    options = [{'id': option_ids[i], 'description': values[i]} for i in order]
                    question = {'type': 'choice',
                                'instructions': f'Select the option whose value matches {field if criterion == "primary" else "alternate_" + field}.',
                                'options': options}
                    diag = None
                    if order_index and criterion == 'primary':
                        diag = ('option_order', base_id)
                    elif order_index == 0 and criterion == 'alternate':
                        base_gold = option_ids[state_index]
                        if base_gold != gold:
                            diag = ('changed_criteria', PREFIX + f'{role}/choice/{field}/{state_index}/primary/0')
                    cases.append(_case(role, 'choice', field, f'{state_index}/{criterion}/{order_index}',
                                       state, question, gold, diag))
    return cases


def _numeric_state(field_index, field, amount):
    distractor = ((field_index * 29 + 17) % 211) - 55
    return {field: amount, 'irrelevant_metric': distractor}


def _yes_no_cases(role):
    cases = []
    thresholds = (-4, 17) if role == 'train' else (-8, 29)
    margins = (-7, -1, 0, 1, 9)
    for field_index, field in enumerate(NUMERIC_FIELDS[role]):
        for threshold_index, threshold in enumerate(thresholds):
            for margin_index, margin in enumerate(margins):
                amount = threshold + margin
                state = _numeric_state(field_index, field, amount)
                for rule_index, (relation, predicate) in enumerate(YES_RULES):
                    gold = 'yes' if predicate(amount, threshold) else 'no'
                    question = {'type': 'yes_no', 'instructions':
                                f'Is the condition true? {field.replace("_", " ")} is {relation} {threshold}.'}
                    variant = f'{field_index}/{threshold_index}/{margin_index}/{rule_index}'
                    diagnostic = None
                    # Compare complementary predicates for every state value.
                    paired_index = {2: 0, 3: 1}.get(rule_index)
                    if paired_index is not None:
                        base_gold = 'yes' if YES_RULES[paired_index][1](amount, threshold) else 'no'
                        if base_gold == gold:
                            raise AssertionError('complementary yes/no criteria must have opposite answers')
                        paired_variant = f'{field_index}/{threshold_index}/{margin_index}/{paired_index}'
                        diagnostic = ('changed_criteria', PREFIX + f'{role}/yes_no/{field}/{paired_variant}')
                    cases.append(_case(role, 'yes_no', field, variant, state, question, gold, diagnostic))
    return cases


def _score_cases(role):
    cases = []
    ranges = [(-5, 5), (12, 28)] if role == 'train' else [(-9, 2), (18, 41)]
    for field_index, field in enumerate(NUMERIC_FIELDS[role]):
        for range_index, (low, high) in enumerate(ranges):
            amounts = (low - 3, low - 1, low, (low + high) // 2, high - 1, high, high + 4)
            for amount_index, amount in enumerate(amounts):
                for criteria_index in range(2):
                    offset = 0 if criteria_index == 0 else 7
                    lo, hi = low + offset, high + offset
                    state = _numeric_state(field_index, field, amount)
                    count = 2 if field_index % 2 == 0 else 3
                    if count == 2:
                        descriptions = [f'{field.replace("_", " ")} is less than {lo}.',
                                        f'{field.replace("_", " ")} is at least {lo}.']
                        selected = 0 if amount < lo else 1
                    else:
                        descriptions = [f'{field.replace("_", " ")} is less than {lo}.',
                                        f'{field.replace("_", " ")} is at least {lo} and less than {hi}.',
                                        f'{field.replace("_", " ")} is at least {hi}.']
                        selected = 0 if amount < lo else (1 if amount < hi else 2)
                    label_ids = [_label(field + '/score', i, literal=(field_index % 2 == 0)) for i in range(count)]
                    if count == 2:
                        scale_values = [-(field_index + 2), 9 + field_index]
                    else:
                        scale_values = [-(field_index + 1), field_index + 0.5, 20 + 3 * field_index]
                    levels = [{'id': label_ids[i], 'description': descriptions[i],
                               'value': float(scale_values[i])}
                              for i in range(count)]
                    question = {'type': 'score',
                                'instructions': f'Use the supplied scale to classify {field.replace("_", " ")} according to its stated range.',
                                'levels': levels}
                    variant = f'{field_index}/{range_index}/{amount_index}/{criteria_index}'
                    diagnostic = None
                    if criteria_index == 1:
                        original_selected = 0 if amount < low else (1 if count == 2 or amount < high else 2)
                        if original_selected != selected:
                            base_variant = f'{field_index}/{range_index}/{amount_index}/0'
                            diagnostic = ('changed_criteria', PREFIX + f'{role}/score/{field}/{base_variant}')
                    cases.append(_case(role, 'score', field, variant, state, question,
                                       label_ids[selected], diagnostic))
    return cases


def caller_cases(split):
    if split not in ('train', 'development'):
        raise ValueError('caller cases support only train or development')
    return _choice_cases(split) + _yes_no_cases(split) + _score_cases(split)


def validate(binary, path):
    result = subprocess.run([str(binary.resolve()), 'validate', str(path)],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('Rust dataset validation failed: ' + result.stderr)
    return json.loads(result.stdout)


def extend(binary, data):
    def make_added(existing):
        if any(case['id'].startswith(PREFIX) for case in existing):
            raise ValueError('caller training extension already exists')
        return caller_cases('train')
    return extension.append_training_cases(binary, data, make_added,
                                           'tack-caller-training-v1',
                                           max_training_questions=2500)


def development(binary, output):
    cases = caller_cases('development')
    data = ''.join(json.dumps(case, ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False) + '\n'
                   for case in cases).encode()
    with tempfile.TemporaryDirectory(prefix='tack-caller-development-') as temporary:
        snapshot = Path(temporary) / 'development.jsonl'
        snapshot.write_bytes(data)
        validate(binary, snapshot)
    extension.publish(output, data)
    return {'format': 'tack-caller-development-v1', 'cases': len(cases),
            'sha256': hashlib.sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('extend')
    train.add_argument('binary', type=Path)
    train.add_argument('dataset', type=Path)
    train.add_argument('--output', type=Path, required=True)
    dev = commands.add_parser('development')
    dev.add_argument('binary', type=Path)
    dev.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'extend':
            with args.dataset.open('rb') as source:
                data = source.read(admission.MAX_DATA_BYTES + 1)
            combined, summary = extend(args.binary, data)
            extension.publish(args.output, combined)
        else:
            summary = development(args.binary, args.output)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print('caller training extension failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

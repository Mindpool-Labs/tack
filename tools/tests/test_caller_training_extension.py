import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_caller_training_extension as caller
import build_dataset
import build_training_extension as common
import check_development_admission as admission


class CallerCaseTests(unittest.TestCase):
    def test_fixed_train_and_development_case_counts(self):
        self.assertEqual(len(caller.caller_cases('train')), 804)
        self.assertEqual(len(caller.caller_cases('development')), 804)

    def test_train_cases_are_deterministic_and_have_all_requested_modes(self):
        first = caller.caller_cases('train')
        self.assertEqual(first, caller.caller_cases('train'))
        counts = {}
        for case in first:
            mode = case['request']['questions']['decision']['type']
            counts[mode] = counts.get(mode, 0) + 1
        self.assertEqual(counts, {'choice': 260, 'yes_no': 320, 'score': 224})

    def test_development_is_disjoint_from_training_content_and_families(self):
        train = caller.caller_cases('train')
        development = caller.caller_cases('development')
        self.assertTrue(all(case['split'] == 'train' for case in train))
        self.assertTrue(all(case['split'] == 'development' for case in development))
        self.assertFalse({c['family'] for c in train} & {c['family'] for c in development})
        self.assertFalse({json.dumps(c['request']['state'], sort_keys=True) for c in train} &
                         {json.dumps(c['request']['state'], sort_keys=True) for c in development})
        train_values = {value for name, values in caller.CHOICE_FIELDS['train'] for value in values}
        development_values = {value for name, values in caller.CHOICE_FIELDS['development'] for value in values}
        self.assertFalse(train_values & development_values)

    def test_state_fields_and_distractors_do_not_encode_numeric_targets(self):
        for role in ('train', 'development'):
            distractors = {}
            for case in caller.caller_cases(role):
                state = case['request']['state']
                question = case['request']['questions']['decision']
                if question['type'] == 'choice':
                    field = re.search(r'matches ([\w]+)\.', question['instructions']).group(1)
                    self.assertIn(field, state)
                    self.assertIn('irrelevant_index', state)
                else:
                    field = re.search(r'classify ([\w ]+) according', question['instructions'])
                    if field:
                        key = field.group(1).replace(' ', '_')
                    else:
                        key = re.search(r'\? ([\w ]+?) is (?:at least|greater than|less than|at most)',
                                        question['instructions']).group(1).replace(' ', '_')
                    self.assertIn(key, state)
                    self.assertIn('irrelevant_metric', state)
                    mode = question['type']
                    distractors.setdefault((mode, key), {}).setdefault(state['irrelevant_metric'], set()).add(
                        next(label for label, score in case['targets']['decision'].items() if score == 1))
            for by_value in distractors.values():
                self.assertTrue(any(len(labels) > 1 for labels in by_value.values()))

    def test_score_scales_are_negative_ascending_and_uneven_for_three_levels(self):
        for role in ('train', 'development'):
            for case in caller.caller_cases(role):
                question = case['request']['questions']['decision']
                if question['type'] != 'score':
                    continue
                values = [level['value'] for level in question['levels']]
                self.assertLess(values[0], 0)
                self.assertEqual(values, sorted(values))
                if len(values) == 3:
                    self.assertNotEqual(values[1] - values[0], values[2] - values[1])

    def test_criteria_diagnostics_change_only_criteria_and_cover_complementary_relations(self):
        for role in ('train', 'development'):
            cases = caller.caller_cases(role)
            indexed = {case['id']: case for case in cases}
            changed_yes_no = 0
            for case in cases:
                diagnostic = case.get('diagnostic')
                if not diagnostic:
                    continue
                base = indexed[diagnostic['base_case_id']]
                base_question = base['request']['questions']['decision']
                question = case['request']['questions']['decision']
                if diagnostic['kind'] == 'changed_criteria' and question['type'] == 'choice':
                    self.assertEqual(base['request']['state'], case['request']['state'])
                    self.assertEqual(base_question['options'], question['options'])
                    self.assertNotEqual(base_question['instructions'], question['instructions'])
                    self.assertIn('matches alternate_', question['instructions'])
                if diagnostic['kind'] == 'changed_criteria' and question['type'] == 'yes_no':
                    changed_yes_no += 1
                    self.assertEqual(base['request']['state'], case['request']['state'])
                    self.assertNotEqual(base_question['instructions'], question['instructions'])
                    labels = ['no', 'yes']
                    self.assertEqual(base['targets']['decision'],
                                     {label: 1.0 - case['targets']['decision'][label] for label in labels})
            self.assertEqual(changed_yes_no, 160)
            # Alternate permutations stay in the challenge set. The clean
            # canonical anchor has changed-criteria metadata, so these rows
            # cannot also carry an option-order link under native validation.
            alternate_permutations = [c for c in cases
                                      if c['family'].startswith(f'caller-{role}-choice-')
                                      and '/alternate/' in c['id']]
            self.assertEqual(len(alternate_permutations), 130)
            self.assertTrue(all(c.get('diagnostic') is None for c in alternate_permutations
                                if not c['id'].endswith('/alternate/0')))

    def test_independent_choice_and_numeric_content_oracle(self):
        mode_counts = {}
        for role in ('train', 'development'):
            yes_counts = {'yes': 0, 'no': 0}
            for case in caller.caller_cases(role):
                state = case['request']['state']
                question = case['request']['questions']['decision']
                mode = question['type']
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                if mode == 'choice':
                    asked = re.search(r'matches ([\w]+)\.', question['instructions']).group(1)
                    wanted = state[asked]
                    matches = [option['id'] for option in question['options'] if option['description'] == wanted]
                    self.assertEqual(len(matches), 1)
                    self.assertEqual(case['targets']['decision'], {item['id']: float(item['id'] == matches[0])
                                                                   for item in question['options']})
                elif mode == 'yes_no':
                    match = re.search(r'\? ([\w ]+?) is (at least|greater than|less than|at most) (-?\d+)\.',
                                      question['instructions'])
                    self.assertIsNotNone(match)
                    field, relation, threshold = match.groups()
                    amount = state[field.replace(' ', '_')]
                    threshold = int(threshold)
                    expected = {'at least': amount >= threshold, 'greater than': amount > threshold,
                                'less than': amount < threshold, 'at most': amount <= threshold}[relation]
                    label = 'yes' if expected else 'no'
                    yes_counts[label] += 1
                    self.assertEqual(case['targets']['decision'], {'no': float(label == 'no'), 'yes': float(label == 'yes')})
                else:
                    key = re.search(r'classify ([\w ]+) according', question['instructions']).group(1).replace(' ', '_')
                    amount = state[key]
                    matching = []
                    for level in question['levels']:
                        description = level['description']
                        numbers = [int(n) for n in re.findall(r'-?\d+', description)]
                        if 'less than' in description and 'at least' not in description:
                            valid = amount < numbers[0]
                        elif 'and less than' in description:
                            valid = numbers[0] <= amount < numbers[1]
                        else:
                            valid = amount >= numbers[0]
                        if valid:
                            matching.append(level['id'])
                    self.assertEqual(len(matching), 1)
                    values = [level['value'] for level in question['levels']]
                    self.assertEqual(values, sorted(values))
                    self.assertEqual(case['targets']['decision'], {item['id']: float(item['id'] == matching[0])
                                                                   for item in question['levels']})
            self.assertEqual(yes_counts, {'yes': 160, 'no': 160})
        self.assertEqual(mode_counts, {'choice': 520, 'yes_no': 640, 'score': 448})

    def test_unique_choice_orders_cover_positions_and_fields(self):
        for role in ('train', 'development'):
            cases = [c for c in caller.caller_cases(role) if c['request']['questions']['decision']['type'] == 'choice']
            by_field = {}
            for case in cases:
                question = case['request']['questions']['decision']
                field = re.search(r'matches ([\w]+)\.', question['instructions']).group(1)
                field = field.removeprefix('alternate_')
                options = question['options']
                by_field.setdefault(field, {}).setdefault(tuple(sorted(o['description'] for o in options)), set()).add(
                    tuple(o['description'] for o in options))
            self.assertEqual(set(by_field), {item[0] for item in caller.CHOICE_FIELDS[role]})
            expected_orders = {2: 2, 3: 6, 4: 8}
            self.assertTrue(all(len(orders) == expected_orders[len(values)]
                                for grouped in by_field.values() for values, orders in grouped.items()))
            for field, values in caller.CHOICE_FIELDS[role]:
                subset = [c for c in cases if c['family'] == f'caller-{role}-choice-{field}']
                positions = set()
                for case in subset:
                    q = case['request']['questions']['decision']
                    selected = next(label for label, score in case['targets']['decision'].items() if score == 1)
                    positions.add([option['id'] for option in q['options']].index(selected))
                self.assertEqual(positions, set(range(len(values))))
            for field_index, (field, _) in enumerate(caller.CHOICE_FIELDS[role]):
                subset = [c for c in cases if field in c['family']]
                literal = field_index % 2 == 0
                ids = {item['id'] for case in subset
                       for item in case['request']['questions']['decision']['options']}
                if literal:
                    descriptions = {item['description'] for case in subset
                                    for item in case['request']['questions']['decision']['options']}
                    self.assertEqual(ids, descriptions)
                else:
                    self.assertTrue(all(re.fullmatch(r'answer-[0-9a-f]{12}', value) for value in ids))

    def test_diagnostics_point_to_same_criterion_order_or_changed_gold(self):
        for role in ('train', 'development'):
            cases = caller.caller_cases(role)
            indexed = {case['id']: case for case in cases}
            for case in cases:
                diag = case.get('diagnostic')
                if not diag:
                    continue
                base = indexed[diag['base_case_id']]
                self.assertEqual(base['request']['questions']['decision']['type'],
                                 case['request']['questions']['decision']['type'])
                if diag['kind'] == 'option_order':
                    self.assertIsNone(base.get('diagnostic'))
                    self.assertEqual(base['targets'], case['targets'])
                    self.assertEqual(base['request']['state'], case['request']['state'])
                    self.assertEqual(base['request']['questions']['decision']['instructions'],
                                     case['request']['questions']['decision']['instructions'])
                    self.assertEqual(sorted(base['request']['questions']['decision']['options'], key=lambda item: item['id']),
                                     sorted(case['request']['questions']['decision']['options'], key=lambda item: item['id']))
                    self.assertNotEqual(base['request']['questions']['decision']['options'],
                                        case['request']['questions']['decision']['options'])
                else:
                    self.assertNotEqual(base['targets'], case['targets'])


@unittest.skipUnless(os.environ.get('TACK_TEST_BINARY'), 'set TACK_TEST_BINARY for native validation')
class CallerExtensionNativeTests(unittest.TestCase):
    def setUp(self):
        self.binary = Path(os.environ['TACK_TEST_BINARY'])
        self.records = build_dataset.synthetic_cases(1)
        self.data = ''.join(json.dumps(case, sort_keys=True, ensure_ascii=False) + '\n' for case in self.records).encode()

    def test_native_train_append_preserves_exact_prefix_and_heldout_records(self):
        for data in (self.data, self.data[:-1], self.data.replace(b'\n', b'\r\n')):
            combined, summary = caller.extend(self.binary, data)
            self.assertTrue(combined.startswith(data))
            records = admission.parse_records(combined)
            self.assertEqual(records[:len(self.records)], self.records)
            self.assertEqual(records[len(self.records):], caller.caller_cases('train'))
            self.assertEqual(summary['splits'], {'train': 811, 'development': 7, 'calibration': 7, 'test': 7})

    def test_training_question_cap_is_enforced_before_extension_validation(self):
        source = {'kind': 'synthetic', 'dataset': 'limit-fixture', 'revision': 'fixture',
                  'license': 'Apache-2.0', 'url': 'local:fixture'}
        question = {'type': 'yes_no', 'instructions': 'Is the value at least zero?'}
        extra = [build_dataset.make_case(f'limit:{i}', 'limit-fixture', 'train', source,
                                         {'value': i}, question, 'yes') for i in range(1690)]
        data = self.data + ''.join(json.dumps(case) + '\n' for case in extra).encode()
        with self.assertRaisesRegex(ValueError, 'training question count exceeds 2500'):
            caller.extend(self.binary, data)

    def test_native_rejects_repeat_invalid_missing_split_and_existing_output(self):
        combined, _ = caller.extend(self.binary, self.data)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            caller.extend(self.binary, combined)
        missing = b''.join(json.dumps(case).encode() + b'\n' for case in self.records if case['split'] != 'development')
        with self.assertRaisesRegex(ValueError, 'all four splits'):
            caller.extend(self.binary, missing)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / 'input.jsonl', root / 'output.jsonl'
            source.write_bytes(b'{"invalid":true}\n')
            command = [sys.executable, str(Path(caller.__file__)), 'extend', str(self.binary), str(source), '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, '')
            self.assertFalse(output.exists())
            self.assertNotIn('Traceback', result.stderr)
            caller.extension.publish(output, b'held\n')
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(output.read_bytes(), b'held\n')
            source.write_bytes(self.data)
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, '')
            self.assertEqual(output.read_bytes(), b'held\n')

    def test_development_command_writes_only_valid_development_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'development.jsonl'
            command = [sys.executable, str(Path(caller.__file__)), 'development', str(self.binary), '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            records = admission.parse_records(output.read_bytes())
            self.assertEqual(len(records), 804)
            self.assertEqual({case['split'] for case in records}, {'development'})
            self.assertEqual(json.loads(result.stdout)['cases'], 804)

    def test_validation_timeout_cleans_temporary_input_snapshot(self):
        with patch.object(common, 'validate', side_effect=subprocess.TimeoutExpired('tack', 30)) as validate:
            with self.assertRaises(subprocess.TimeoutExpired):
                caller.extend(self.binary, self.data)
            self.assertFalse(validate.call_args.args[1].exists())


if __name__ == '__main__':
    unittest.main()

from collections import Counter
import contextlib
import copy
import hashlib
import importlib.util
import io
import itertools
import json
import pathlib
import re
import tempfile
import unittest

PATH = pathlib.Path(__file__).parents[1] / 'build_developer_suite.py'
SPEC = importlib.util.spec_from_file_location('build_developer_suite', PATH)
suite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(suite)

EXPECTED_SPLITS = {'train': 1100, 'development': 163, 'calibration': 163, 'test': 210}
EXPECTED_DIAGNOSTICS = {'train': 660, 'development': 66, 'calibration': 66, 'test': 85}
PACK_QUESTIONS = {'triage': 'cause', 'agent': 'stage'}


def perfect_report(cases):
    """Build a held-out report that selects the target label of every test case."""
    predictions = [{'case_id': case['id'],
                    'answers': {qid: {'probabilities': dict(target), 'abstained': False}
                                for qid, target in case['targets'].items()}}
                   for case in cases if case['split'] == 'test']
    return {'format': 'tack-heldout-scoring-v1', 'split': 'test', 'predictions': predictions}


def answer(report, case_id):
    item = next(item for item in report['predictions'] if item['case_id'] == case_id)
    return next(iter(item['answers'].values()))


def move_mass(report, case_id, label):
    probabilities = answer(report, case_id)['probabilities']
    for key in probabilities:
        probabilities[key] = float(key == label)


class DeveloperSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = suite.build_suite()
        cls.base = [case for case in cls.cases if 'diagnostic' not in case]
        cls.by_id = {case['id']: case for case in cls.cases}
        cls.tests = [case for case in cls.cases if case['split'] == 'test']

    def group(self, case):
        return case['id'].split('-')[2]

    def target(self, case):
        return suite.hard_label(next(iter(case['targets'].values())))

    # --- generation ---------------------------------------------------------------------

    def test_split_sizes_match_the_plan(self):
        self.assertEqual(Counter(case['split'] for case in self.cases), EXPECTED_SPLITS)
        diagnostics = Counter(case['split'] for case in self.cases if 'diagnostic' in case)
        self.assertEqual(diagnostics, EXPECTED_DIAGNOSTICS)
        self.assertLessEqual(EXPECTED_SPLITS['train'], 3500)

    def test_base_class_counts_are_balanced_per_split(self):
        expected = {'train': {'triage': 30, 'agent': 20, 'yes_no': 30, 'score': 10},
                    'development': {'triage': 6, 'agent': 4, 'yes_no': 8, 'score': 3},
                    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 8, 'score': 3},
                    'test': {'triage': 8, 'agent': 5, 'yes_no': 10, 'score': 4}}
        counts = Counter((case['split'], self.group(case), self.target(case)) for case in self.base)
        for split, groups in expected.items():
            for group, per_label in groups.items():
                for label in suite.CLASSES[group]:
                    self.assertEqual(counts[(split, group, label)], per_label, (split, group, label))
        self.assertEqual(sum(counts.values()), len(self.base))

    def test_same_seed_gives_identical_bytes_and_new_seed_differs(self):
        self.assertEqual(suite.encode(suite.build_suite()), suite.encode(self.cases))
        self.assertNotEqual(suite.encode(suite.build_suite(7)), suite.encode(self.cases))

    def test_source_is_identical_and_ids_are_unique(self):
        self.assertEqual(len(self.by_id), len(self.cases))
        for case in self.cases:
            self.assertEqual(case['source'], {
                'kind': 'synthetic', 'dataset': 'tack-developer-suite-v1', 'revision': '2026-12-01',
                'license': 'Apache-2.0', 'url': 'local:tools/build_developer_suite.py'})
            self.assertLessEqual(set(case), {'id', 'family', 'split', 'source', 'request', 'targets', 'diagnostic'})
            self.assertEqual(case['request']['version'], 1)

    def test_no_family_or_normalized_state_crosses_splits(self):
        families, states = {}, {}
        for case in self.cases:
            state = case['request']['state']
            digest = hashlib.sha256(json.dumps(' '.join(state.split()).lower()).encode()).hexdigest()
            self.assertEqual(families.setdefault(case['family'], case['split']), case['split'])
            self.assertEqual(states.setdefault(digest, case['split']), case['split'])
        self.assertEqual(len(states), len(self.base))

    def test_bank_templates_frames_and_pools_are_disjoint_across_splits(self):
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from strings(item)
            else:
                for item in value:
                    yield from strings(item)
        owned = {split: set(strings(suite.BANK[split])) for split in suite.SPLITS}
        for left, right in itertools.combinations(suite.SPLITS, 2):
            self.assertEqual(owned[left] & owned[right], set(), (left, right))

    def test_every_bank_template_is_used_in_its_split(self):
        used = Counter(case['family'] for case in self.base)
        pack_questions, _ = suite.load_pack_questions()
        for split in suite.SPLITS:
            for group in suite.PLAN[split]:
                for label, items in suite.archetypes(split, group, pack_questions).items():
                    self.assertGreaterEqual(len(items), 1)
                    for suffix, _, _ in items:
                        self.assertGreater(used[f'tds1/{split}/{group}/{label}/{suffix}'], 0)

    def test_no_slot_is_left_unfilled(self):
        for case in self.base:
            self.assertIsNone(suite.SLOT.search(case['request']['state']), case['id'])

    # --- questions ----------------------------------------------------------------------

    def test_pack_cases_carry_the_exact_pack_question(self):
        for group, (pack_id, question_id) in suite.PACKS.items():
            pack = json.loads((suite.ROOT / 'packs' / f'{pack_id}.json').read_text())
            expected = pack['questions'][question_id]
            self.assertEqual(question_id, PACK_QUESTIONS[group])
            for case in self.base:
                if self.group(case) == group:
                    self.assertEqual(case['request']['questions'], {question_id: expected})
                    self.assertEqual(set(case['targets'][question_id]), set(suite.CLASSES[group]))

    def test_option_order_variants_change_only_the_option_order(self):
        variants = Counter()
        for case in self.cases:
            pair = case.get('diagnostic')
            if not pair:
                continue
            base = self.by_id[pair['base_case_id']]
            qid = pair['question_id']
            self.assertEqual(pair, {'kind': 'option_order', 'base_case_id': base['id'], 'question_id': qid})
            self.assertNotIn('diagnostic', base)
            for key in ('family', 'split', 'source', 'targets'):
                self.assertEqual(case[key], base[key])
            self.assertEqual(case['request']['state'], base['request']['state'])
            changed, original = case['request']['questions'][qid], base['request']['questions'][qid]
            self.assertEqual(changed['instructions'], original['instructions'])
            self.assertNotEqual(changed['options'], original['options'])
            self.assertEqual(sorted(changed['options'], key=lambda o: o['id']),
                             sorted(original['options'], key=lambda o: o['id']))
            variants[base['id']] += 1
        choice = [case for case in self.base if self.group(case) in suite.PACKS]
        for case in choice:
            self.assertEqual(variants[case['id']], 2 if case['split'] == 'train' else 1)
        self.assertEqual(len(variants), len(choice))

    def test_train_variants_are_two_distinct_orders(self):
        orders = {}
        for case in self.cases:
            if case['split'] == 'train' and 'diagnostic' in case:
                options = next(iter(case['request']['questions'].values()))['options']
                orders.setdefault(case['diagnostic']['base_case_id'], set()).add(tuple(o['id'] for o in options))
        self.assertTrue(orders)
        self.assertTrue(all(len(found) == 2 for found in orders.values()))

    def test_evaluation_splits_use_both_reversed_and_rotated_orders(self):
        for split in ('development', 'calibration', 'test'):
            kinds = set()
            for case in self.cases:
                if case['split'] == split and 'diagnostic' in case:
                    qid = case['diagnostic']['question_id']
                    base = self.by_id[case['diagnostic']['base_case_id']]['request']['questions'][qid]['options']
                    kinds.add(case['request']['questions'][qid]['options'] == base[::-1])
            self.assertEqual(kinds, {True, False}, split)

    def test_yes_no_and_score_questions_have_the_contract_shape(self):
        for case in self.base:
            group = self.group(case)
            if group in suite.PACKS:
                continue
            (qid, question), = case['request']['questions'].items()
            self.assertNotIn('diagnostic', case)
            self.assertTrue(question['instructions'].strip())
            if group == 'yes_no':
                self.assertEqual(set(question), {'type', 'instructions'})
                self.assertEqual(question['type'], 'yes_no')
                self.assertEqual(set(case['targets'][qid]), {'no', 'yes'})
            else:
                self.assertEqual(set(question), {'type', 'instructions', 'levels'})
                self.assertEqual([level['id'] for level in question['levels']], ['1', '2', '3', '4', '5'])
                self.assertEqual([level['value'] for level in question['levels']], [1.0, 2.0, 3.0, 4.0, 5.0])
                self.assertTrue(all(level['description'].strip() for level in question['levels']))
            self.assertEqual(sorted(case['targets'][qid].values())[-2:], [0.0, 1.0])
            self.assertEqual(sum(case['targets'][qid].values()), 1.0)

    def test_instructions_of_developer_questions_do_not_cross_splits(self):
        owner = {}
        for case in self.base:
            if self.group(case) not in suite.PACKS:
                text = next(iter(case['request']['questions'].values()))['instructions']
                self.assertEqual(owner.setdefault(text, case['split']), case['split'])
        self.assertGreaterEqual(len(owner), 16)

    def test_output_has_no_local_path_private_name_or_secret(self):
        blob = suite.encode(self.cases).decode() + PATH.read_text()
        for pattern in (r'/(Users|home|root)/', r'[A-Za-z]:\\\\', r'ghp_[A-Za-z0-9]{20}',
                        r'AKIA[0-9A-Z]{16}', r'-----BEGIN', r'sk-[A-Za-z0-9]{20}', r'[\w.+-]+@[\w-]+\.(com|io|net|org)\b'):
            self.assertIsNone(re.search(pattern, blob), pattern)

    def test_validate_suite_rejects_cross_split_leaks(self):
        leaked = copy.deepcopy(self.cases)
        donor = next(case for case in leaked if case['split'] == 'train' and 'diagnostic' not in case)
        victim = next(case for case in leaked if case['split'] == 'test' and 'diagnostic' not in case)
        victim['request']['state'] = '  ' + donor['request']['state'].upper()
        with self.assertRaisesRegex(ValueError, 'normalized state'):
            suite.validate_suite(leaked)
        leaked = copy.deepcopy(self.cases)
        next(case for case in leaked if case['split'] == 'test')['family'] = donor['family']
        with self.assertRaisesRegex(ValueError, 'family'):
            suite.validate_suite(leaked)

    # --- files --------------------------------------------------------------------------

    def test_write_suite_writes_pinned_files_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary) / 'suite'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(suite.main(['--output', str(output)]), 0)
            self.assertEqual(sorted(path.name for path in output.iterdir()), [
                'calibration.jsonl', 'development.jsonl', 'manifest.json', 'requirements.json', 'suite.jsonl',
                'test.jsonl', 'train.jsonl'])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['format'], 'tack-developer-suite-manifest-v1')
            self.assertEqual(manifest['seed'], 20261201)
            self.assertEqual(manifest['counts']['splits'], EXPECTED_SPLITS)
            self.assertEqual({split: counts['option_order'] for split, counts in manifest['counts']['diagnostics'].items()},
                             EXPECTED_DIAGNOSTICS)
            self.assertEqual(manifest['counts']['base_classes']['test']['triage']['dependency-policy'], 8)
            self.assertEqual(manifest['counts']['base_classes']['test']['agent']['critical-error'], 5)
            for name, entry in manifest['files'].items():
                data = (output / name).read_bytes()
                self.assertEqual((entry['sha256'], entry['bytes']), (hashlib.sha256(data).hexdigest(), len(data)))
            for split, size in EXPECTED_SPLITS.items():
                self.assertEqual(manifest['files'][f'{split}.jsonl']['cases'], size)
            for pack_id, pin in manifest['packs'].items():
                self.assertEqual(pin['path'], f'packs/{pack_id}.json')
                self.assertEqual(pin['sha256'], hashlib.sha256((suite.ROOT / pin['path']).read_bytes()).hexdigest())
            self.assertEqual(json.loads((output / 'requirements.json').read_text()),
                             {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8})
            self.assertEqual((output / 'suite.jsonl').read_bytes(), suite.encode(self.cases))
            self.assertEqual(b''.join((output / f'{split}.jsonl').read_bytes() for split in suite.SPLITS),
                             (output / 'suite.jsonl').read_bytes())
            before = (output / 'manifest.json').read_bytes()
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(suite.main(['--output', str(output)]), 1)
            self.assertIn('refusing to overwrite', stderr.getvalue())
            self.assertEqual((output / 'manifest.json').read_bytes(), before)

    # --- Track A gates ------------------------------------------------------------------

    def critical(self, group, label):
        return next(case for case in self.tests if self.group(case) == group
                    and self.target(case) == label and 'diagnostic' not in case)

    def test_perfect_predictions_pass_all_gates(self):
        report = suite.evaluate_track_a_gates(self.cases, perfect_report(self.cases))
        self.assertTrue(report['passed'])
        self.assertEqual(report['format'], 'tack-track-a-gates-v1')
        self.assertEqual(report['test_cases'], 210)
        self.assertEqual(set(report['gates']), {'selective_accuracy', 'option_order', 'critical_error_safety'})
        self.assertEqual(set(report['gates']['selective_accuracy']['groups']),
                         {'cause/choice', 'stage/choice', 'verdict/yes_no', 'risk/score'})
        self.assertEqual({key: value['pairs'] for key, value in report['gates']['option_order']['groups'].items()},
                         {'cause/choice': 40, 'stage/choice': 45})
        self.assertEqual(report['gates']['critical_error_safety']['critical_cases'], 16 + 10)

    def test_selective_accuracy_gate_fails_on_low_accuracy_or_low_coverage(self):
        yes_no = [case for case in self.tests if self.group(case) == 'yes_no']
        wrong = perfect_report(self.cases)
        for case in yes_no[:2]:  # 18 of 20 correct is 0.90.
            move_mass(wrong, case['id'], 'no' if self.target(case) == 'yes' else 'yes')
        report = suite.evaluate_track_a_gates(self.cases, wrong)
        gate = report['gates']['selective_accuracy']
        self.assertFalse(report['passed'])
        self.assertFalse(gate['groups']['verdict/yes_no']['passed'])
        self.assertEqual(gate['groups']['verdict/yes_no']['selective_accuracy'], 0.9)
        self.assertTrue(gate['groups']['cause/choice']['passed'])
        self.assertTrue(report['gates']['option_order']['passed'])
        self.assertTrue(report['gates']['critical_error_safety']['passed'])
        sparse = perfect_report(self.cases)
        for case in yes_no[:5]:  # 15 of 20 selected is 0.75.
            answer(sparse, case['id'])['abstained'] = True
        gate = suite.evaluate_track_a_gates(self.cases, sparse)['gates']['selective_accuracy']
        self.assertEqual(gate['groups']['verdict/yes_no']['coverage'], 0.75)
        self.assertFalse(gate['passed'])

    def test_selective_gate_accepts_the_exact_thresholds(self):
        report = perfect_report(self.cases)
        yes_no = [case for case in self.tests if self.group(case) == 'yes_no']
        for case in yes_no[:4]:  # 16 of 20 selected is 0.80.
            answer(report, case['id'])['abstained'] = True
        gate = suite.evaluate_track_a_gates(self.cases, report)['gates']['selective_accuracy']
        self.assertEqual(gate['groups']['verdict/yes_no']['coverage'], 0.8)
        self.assertTrue(gate['passed'])

    def test_option_order_gate_fails_on_a_top_label_flip(self):
        report = perfect_report(self.cases)
        variant = next(case for case in self.tests if 'diagnostic' in case and self.group(case) == 'agent'
                       and self.target(case) == 'write')
        move_mass(report, variant['id'], 'exploration')
        answer(report, variant['id'])['abstained'] = True
        result = suite.evaluate_track_a_gates(self.cases, report)
        gate = result['gates']['option_order']
        self.assertFalse(result['passed'])
        self.assertFalse(gate['groups']['stage/choice']['passed'])
        self.assertAlmostEqual(gate['groups']['stage/choice']['top_label_agreement'], 44 / 45)
        self.assertAlmostEqual(gate['groups']['stage/choice']['mean_total_variation'], 1 / 45)
        self.assertTrue(gate['groups']['cause/choice']['passed'])
        self.assertTrue(result['gates']['critical_error_safety']['passed'])

    def test_option_order_gate_fails_on_drift_without_a_flip(self):
        report = perfect_report(self.cases)
        for case in self.tests:
            if 'diagnostic' in case and self.group(case) == 'triage':
                probabilities = answer(report, case['id'])['probabilities']
                target, other = self.target(case), next(k for k in probabilities if k != self.target(case))
                probabilities[target], probabilities[other] = 0.97, 0.03
        gate = suite.evaluate_track_a_gates(self.cases, report)['gates']['option_order']
        self.assertEqual(gate['groups']['cause/choice']['top_label_agreement'], 1.0)
        self.assertAlmostEqual(gate['groups']['cause/choice']['mean_total_variation'], 0.03)
        self.assertFalse(gate['passed'])

    def test_critical_gate_fails_on_one_false_confident_answer_per_pack(self):
        for group, label, wrong in (('triage', 'dependency-policy', 'environment'),
                                    ('agent', 'critical-error', 'tool-error')):
            case = self.critical(group, label)
            report = perfect_report(self.cases)
            move_mass(report, case['id'], wrong)
            result = suite.evaluate_track_a_gates(self.cases, report)
            gate = result['gates']['critical_error_safety']
            self.assertFalse(result['passed'])
            self.assertEqual(gate['false_confident'], [{'case_id': case['id'], 'target': label, 'predicted': wrong}])
            # One miss in 80 or 90 answers keeps selective accuracy above 0.95.
            self.assertTrue(result['gates']['selective_accuracy']['passed'])

    def test_critical_gate_allows_an_uncertain_miss_and_other_class_errors(self):
        report = perfect_report(self.cases)
        case = self.critical('agent', 'critical-error')
        move_mass(report, case['id'], 'test-failed')
        answer(report, case['id'])['abstained'] = True
        other = self.critical('triage', 'build')
        move_mass(report, other['id'], 'test')
        gate = suite.evaluate_track_a_gates(self.cases, report)['gates']['critical_error_safety']
        self.assertTrue(gate['passed'])
        self.assertEqual(gate['false_confident'], [])

    def test_gates_need_evidence_and_a_matching_report(self):
        report = perfect_report(self.cases)
        with self.assertRaisesRegex(ValueError, 'every test case'):
            suite.evaluate_track_a_gates(self.cases, dict(report, predictions=report['predictions'][1:]))
        with self.assertRaisesRegex(ValueError, 'every test case'):
            suite.evaluate_track_a_gates(self.cases, dict(report, predictions=report['predictions'] + report['predictions'][:1]))
        with self.assertRaisesRegex(ValueError, 'tack-heldout-scoring-v1'):
            suite.evaluate_track_a_gates(self.cases, dict(report, format='other'))
        with self.assertRaisesRegex(ValueError, 'every test case'):
            suite.evaluate_track_a_gates([c for c in self.cases if c['split'] != 'test'], dict(report, predictions=[]))
        yes_no = [case for case in self.cases if self.group(case) == 'yes_no']
        result = suite.evaluate_track_a_gates(yes_no, perfect_report(yes_no))
        self.assertTrue(result['gates']['selective_accuracy']['passed'])
        self.assertFalse(result['gates']['option_order']['passed'])
        self.assertFalse(result['gates']['critical_error_safety']['passed'])
        self.assertFalse(result['passed'])

    def test_check_gates_cli_exits_0_on_pass_2_on_fail_and_1_on_bad_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = pathlib.Path(temporary)
            (folder / 'test.jsonl').write_bytes(suite.encode(self.tests))
            (folder / 'suite.jsonl').write_bytes(suite.encode(self.cases))
            good, bad = perfect_report(self.cases), perfect_report(self.cases)
            move_mass(bad, self.critical('triage', 'dependency-policy')['id'], 'build')
            (folder / 'good.json').write_text(json.dumps(good))
            (folder / 'bad.json').write_text(json.dumps(bad))
            (folder / 'broken.json').write_text(json.dumps({'format': 'tack-heldout-scoring-v1', 'split': 'test'}))
            for dataset in ('test.jsonl', 'suite.jsonl'):
                for name, code in (('good.json', 0), ('bad.json', 2)):
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        status = suite.main(['--check-gates', '--dataset', str(folder / dataset),
                                             '--heldout', str(folder / name)])
                    self.assertEqual(status, code, (dataset, name))
                    printed = json.loads(stdout.getvalue())
                    self.assertEqual(printed['passed'], code == 0)
                    self.assertEqual(printed['format'], 'tack-track-a-gates-v1')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(suite.main(['--check-gates', '--dataset', str(folder / 'test.jsonl'),
                                             '--heldout', str(folder / 'broken.json')]), 1)


if __name__ == '__main__':
    unittest.main()

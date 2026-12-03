from collections import Counter
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import pathlib
import re
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pool = load('build_qualification_pool_v2')

EXPECTED_SPLITS = {'train': 1, 'development': 1, 'calibration': 167, 'test': 214}
EXPECTED_DIAGNOSTICS = {'calibration': 66, 'test': 85}
EXPECTED_BASE = {
    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 10, 'score': 3},
    'test': {'triage': 8, 'agent': 5, 'yes_no': 12, 'score': 4},
}
SECRET_PATTERNS = re.compile(
    r'ghp_|gho_|sk_live_|sk_test_|AKIA|ASIA|xox[abp]-|BEGIN [A-Z ]*PRIVATE KEY|[0-9a-fA-F]{32,}')
WEIGHTS = 'ab' * 32


def sha(data):
    return hashlib.sha256(data).hexdigest()


def perfect_report(cases, fit=None):
    """Build a held-out report that selects the target label of every test case."""
    predictions = [{'case_id': case['id'],
                    'answers': {qid: {'probabilities': dict(target), 'abstained': False}
                                for qid, target in case['targets'].items()}}
                   for case in cases if case['split'] == 'test']
    report = {'format': 'tack-heldout-scoring-v1', 'split': 'test', 'predictions': predictions,
              'point_estimate_pilot_passed': True, 'model': {'weights_sha256': WEIGHTS}}
    if fit is not None:
        report['fit'] = copy.deepcopy(fit)
    return report


def answer(report, case_id):
    item = next(item for item in report['predictions'] if item['case_id'] == case_id)
    return next(iter(item['answers'].values()))


def move_mass(report, case_id, label):
    probabilities = answer(report, case_id)['probabilities']
    for key in probabilities:
        probabilities[key] = float(key == label)


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = pool.main([str(item) for item in argv])
    return code, out.getvalue(), err.getvalue()


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pool.build_pool()
        cls.bank = pool.parse_bank()
        cls.by_id = {case['id']: case for case in cls.cases}
        cls.base = [case for case in cls.cases if 'diagnostic' not in case]
        cls.tests = [case for case in cls.cases if case['split'] == 'test']

    def split(self, name):
        return [case for case in self.cases if case['split'] == name]

    def target(self, case):
        return pool.hard_label(next(iter(case['targets'].values())))

    def templates(self, split):
        return [item for labels in self.bank[split].values() for entries in labels.values() for item in entries]

    # --- generation ---------------------------------------------------------------------

    def test_split_and_diagnostic_counts(self):
        self.assertEqual(dict(Counter(case['split'] for case in self.cases)), EXPECTED_SPLITS)
        for split, expected in EXPECTED_DIAGNOSTICS.items():
            pairs = [case for case in self.split(split) if 'diagnostic' in case]
            self.assertEqual(len(pairs), expected)
            self.assertTrue(all(case['diagnostic']['kind'] == 'option_order' for case in pairs))

    def test_base_class_counts(self):
        for split, groups in EXPECTED_BASE.items():
            for group, per_label in groups.items():
                counts = Counter(self.target(case) for case in self.base
                                 if case['split'] == split and pool.case_group(case) == group)
                self.assertEqual(dict(counts), {label: per_label for label in pool.CLASSES[group]},
                                 f'{split}/{group}')

    def test_same_seed_gives_same_bytes_and_new_seed_differs(self):
        self.assertEqual(pool.encode(pool.build_pool()), pool.encode(self.cases))
        self.assertNotEqual(pool.encode(pool.build_pool(7)), pool.encode(self.cases))

    def test_source_metadata_is_identical(self):
        expected = {'kind': 'synthetic', 'dataset': 'tack-developer-qual-v2', 'revision': '2026-12-03',
                    'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v2.py'}
        self.assertTrue(all(case['source'] == expected for case in self.cases))

    def test_pack_questions_come_from_the_pack_files(self):
        for group, (pack_id, question_id) in pool.PACKS.items():
            pack = json.loads((TOOLS.parent / 'packs' / f'{pack_id}.json').read_text(encoding='utf-8'))
            expected = pack['questions'][question_id]
            for case in self.base:
                if case['split'] in pool.POOL_SPLITS and pool.case_group(case) == group:
                    self.assertEqual(case['request']['questions'], {question_id: expected})

    def test_option_order_pairs_change_only_the_order(self):
        seen = Counter()
        for case in self.cases:
            pair = case.get('diagnostic')
            if not pair:
                continue
            base = self.by_id[pair['base_case_id']]
            question_id = pair['question_id']
            original = base['request']['questions'][question_id]
            changed = case['request']['questions'][question_id]
            self.assertNotIn('diagnostic', base)
            self.assertEqual((case['family'], case['split'], case['source'], case['targets']),
                             (base['family'], base['split'], base['source'], base['targets']))
            self.assertEqual(case['request']['state'], base['request']['state'])
            self.assertEqual(changed['instructions'], original['instructions'])
            self.assertNotEqual(changed['options'], original['options'])
            self.assertEqual(sorted(changed['options'], key=lambda o: o['id']),
                             sorted(original['options'], key=lambda o: o['id']))
            seen[base['id']] += 1
        pack_bases = [case for case in self.base if pool.case_group(case) in pool.PACKS]
        self.assertEqual(seen, Counter({case['id']: 1 for case in pack_bases}))

    def test_yes_no_cases_cover_both_answers_per_topic(self):
        for split, per_answer in (('calibration', 10), ('test', 12)):
            topics = Counter((item['topic'], label) for label, entries in self.bank[split]['yes_no'].items()
                             for item in entries)
            self.assertEqual(sum(count for (_, label), count in topics.items() if label == 'yes'), per_answer)
            for topic in pool.YES_NO_TOPICS:
                self.assertGreaterEqual(topics[(topic, 'yes')], 2, f'{split}/{topic}')
                self.assertGreaterEqual(topics[(topic, 'no')], 2, f'{split}/{topic}')
        for case in self.base:
            if pool.case_group(case) == 'yes_no':
                question = case['request']['questions']['verdict']
                self.assertEqual(set(question), {'type', 'instructions'})
                self.assertIn(question['instructions'], pool.YES_NO_TOPICS.values())
                self.assertEqual(set(case['targets']['verdict']), {'no', 'yes'})

    def test_masked_secrets_are_no_and_exposed_secrets_are_yes(self):
        for split in pool.POOL_SPLITS:
            for label, entries in self.bank[split]['yes_no'].items():
                for item in entries:
                    if item['topic'] != 'secret':
                        continue
                    exposed = 'FAKE_TOKEN_EXAMPLE_' in item['template'] \
                        or 'demo_secret_placeholder_' in item['template']
                    self.assertEqual(exposed, label == 'yes', item['template'])

    def test_score_question_has_five_ordered_levels(self):
        for case in self.base:
            if pool.case_group(case) == 'score':
                levels = case['request']['questions']['risk']['levels']
                self.assertEqual([level['id'] for level in levels], ['1', '2', '3', '4', '5'])
                self.assertEqual([level['value'] for level in levels], [1.0, 2.0, 3.0, 4.0, 5.0])
                self.assertEqual(len({level['description'] for level in levels}), 5)

    def test_placeholders_are_the_only_train_and_development_records(self):
        for split, label in (('train', 'yes'), ('development', 'no')):
            (case,) = self.split(split)
            self.assertEqual(self.target(case), label)
            self.assertNotIn('diagnostic', case)

    def test_targets_are_valid_distributions(self):
        for case in self.cases:
            for question_id, question in case['request']['questions'].items():
                target = case['targets'][question_id]
                self.assertEqual(sorted(target), sorted(pool.answer_ids(question)))
                self.assertEqual(sum(target.values()), 1.0)

    # --- leakage ------------------------------------------------------------------------

    def test_no_family_or_state_crosses_a_split(self):
        families, states = {}, {}
        for case in self.cases:
            self.assertEqual(families.setdefault(case['family'], case['split']), case['split'])
            fingerprint = pool.state_fingerprint(case['request']['state'])
            self.assertEqual(states.setdefault(fingerprint, case['split']), case['split'])
        self.assertEqual(len({pool.state_fingerprint(case['request']['state']) for case in self.base}),
                         len(self.base))
        self.assertEqual(len({case['family'] for case in self.base}), len(self.base))

    def test_templates_components_and_ecosystems_are_disjoint(self):
        calibration, test = (self.templates(split) for split in pool.POOL_SPLITS)
        self.assertFalse({item['template'] for item in calibration} & {item['template'] for item in test})
        lines = [{line.strip().lower() for item in items for line in item['template'].splitlines()
                  if len(line.strip()) > 12} for items in (calibration, test)]
        self.assertEqual(lines[0] & lines[1], set())
        self.assertFalse(set(pool.COMPONENTS['calibration']) & set(pool.COMPONENTS['test']))
        self.assertFalse(set(pool.ECOSYSTEMS['calibration']) & set(pool.ECOSYSTEMS['test']))
        for split, items in zip(pool.POOL_SPLITS, (calibration, test)):
            self.assertEqual({item['ecosystem'] for item in items}, set(pool.ECOSYSTEMS[split]))
            for group in pool.PACKS:
                used = {item['ecosystem'] for entries in self.bank[split][group].values() for item in entries}
                self.assertEqual(used, set(pool.ECOSYSTEMS[split]), f'{split}/{group}')

    def test_states_never_name_a_component_of_the_other_split(self):
        for split, other in (('calibration', 'test'), ('test', 'calibration')):
            text = '\n'.join(case['request']['state'] for case in self.split(split))
            self.assertFalse([name for name in pool.COMPONENTS[other] if name in text])
            self.assertTrue(all(any(name in case['request']['state'] for name in pool.COMPONENTS[split])
                                for case in self.split(split)))

    def test_pool_is_independent_of_the_developer_suite(self):
        source = (TOOLS / 'build_developer_suite.py').read_text(encoding='utf-8')
        names = [name for split in pool.POOL_SPLITS for name in pool.COMPONENTS[split] if name in source]
        self.assertEqual(names, [])
        normalized = ' '.join(source.split()).lower()
        for split in pool.POOL_SPLITS:
            for item in self.templates(split):
                for line in item['template'].splitlines():
                    line = ' '.join(line.split()).lower()
                    if len(line) > 24:
                        self.assertNotIn(line, normalized)
        suite = load('build_developer_suite')
        old = {pool.state_fingerprint(json.dumps(case['request']['state'], sort_keys=True)
                                      if not isinstance(case['request']['state'], str)
                                      else case['request']['state']) for case in suite.build_suite()}
        new = {pool.state_fingerprint(case['request']['state']) for case in self.cases}
        self.assertEqual(old & new, set())
        self.assertNotIn('build_developer_suite', (TOOLS / 'build_qualification_pool_v2.py').read_text())

    def test_no_secret_like_string_exists(self):
        texts = [json.dumps(case) for case in self.cases]
        texts.append((TOOLS / 'build_qualification_pool_v2.py').read_text(encoding='utf-8'))
        for text in texts:
            self.assertIsNone(SECRET_PATTERNS.search(text))

    def test_validate_pool_rejects_a_cross_split_state(self):
        cases = copy.deepcopy(self.cases)
        calibration = next(case for case in cases if case['split'] == 'calibration')
        test = next(case for case in cases if case['split'] == 'test' and 'diagnostic' not in case)
        test['request']['state'] = calibration['request']['state'].upper()
        with self.assertRaises(ValueError):
            pool.validate_pool(cases, self.bank)

    # --- files --------------------------------------------------------------------------

    def test_write_pool_writes_pinned_files_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = pathlib.Path(folder) / 'pool'
            code, out, _ = run_main(['--output', output])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)['format'], 'tack-qualification-pool-manifest-v2')
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ['calibration.jsonl', 'manifest.json', 'qual-v2.jsonl', 'requirements.json',
                              'test.jsonl'])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual((manifest['format'], manifest['seed']),
                             ('tack-qualification-pool-manifest-v2', 20261203))
            for name, entry in manifest['files'].items():
                data = (output / name).read_bytes()
                self.assertEqual((entry['sha256'], entry['bytes']), (sha(data), len(data)))
            self.assertEqual({name: manifest['files'][name]['cases'] for name in
                              ('qual-v2.jsonl', 'calibration.jsonl', 'test.jsonl')},
                             {'qual-v2.jsonl': 383, 'calibration.jsonl': 167, 'test.jsonl': 214})
            self.assertEqual(manifest['counts']['splits'], EXPECTED_SPLITS)
            self.assertEqual(manifest['counts']['diagnostics'],
                             {split: {'option_order': count} for split, count in EXPECTED_DIAGNOSTICS.items()})
            for pack_id, pin in manifest['packs'].items():
                self.assertEqual(pin['sha256'], sha((TOOLS.parent / pin['path']).read_bytes()), pack_id)
            self.assertEqual(json.loads((output / 'requirements.json').read_text()),
                             {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8})
            for name in ('calibration', 'test'):
                rows = pool.read_jsonl(output / f'{name}.jsonl')
                self.assertEqual({row['split'] for row in rows}, {name})
            self.assertEqual({row['split'] for row in pool.read_jsonl(output / 'qual-v2.jsonl')},
                             set(pool.SPLITS))
            self.assertEqual((output / 'qual-v2.jsonl').read_bytes(), pool.encode(self.cases))
            before = (output / 'manifest.json').read_bytes()
            code, _, err = run_main(['--output', output])
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)
            self.assertEqual((output / 'manifest.json').read_bytes(), before)

    # --- gates --------------------------------------------------------------------------

    def gate_reports(self):
        """Reports that pass and reports that break each gate in turn."""
        triage = [case for case in self.tests if pool.case_group(case) == 'triage']
        policy = next(case for case in triage if self.target(case) == 'dependency-policy'
                      and 'diagnostic' not in case)
        variants = [case for case in triage if 'diagnostic' in case]
        reports = {'perfect': perfect_report(self.cases)}
        wrong = perfect_report(self.cases)
        for case in [c for c in self.tests if pool.case_group(c) == 'score'][:2]:
            move_mass(wrong, case['id'], '1' if self.target(case) != '1' else '2')
        reports['accuracy'] = wrong
        sparse = perfect_report(self.cases)
        for case in [c for c in self.tests if pool.case_group(c) == 'yes_no'][:6]:
            answer(sparse, case['id'])['abstained'] = True
        reports['coverage'] = sparse
        flipped = perfect_report(self.cases)
        for case in variants[:2]:
            move_mass(flipped, case['id'], 'unclear' if self.target(case) != 'unclear' else 'build')
            answer(flipped, case['id'])['abstained'] = True
        reports['order_agreement'] = flipped
        drift = perfect_report(self.cases)
        for case in variants:
            target = self.target(case)
            other = 'unclear' if target != 'unclear' else 'build'
            answer(drift, case['id'])['probabilities'].update({target: 0.95, other: 0.05})
        reports['order_variation'] = drift
        unsafe = perfect_report(self.cases)
        move_mass(unsafe, policy['id'], 'build')
        reports['critical'] = unsafe
        return reports

    def test_gates_pass_and_fail_as_specified(self):
        reports = self.gate_reports()
        results = {name: pool.evaluate_track_a_gates(self.tests, report) for name, report in reports.items()}
        self.assertTrue(results['perfect']['passed'])
        self.assertEqual(results['perfect']['test_cases'], 214)
        self.assertEqual(sorted(results['perfect']['gates']['selective_accuracy']['groups']),
                         ['cause/choice', 'risk/score', 'stage/choice', 'verdict/yes_no'])
        self.assertEqual(sorted(results['perfect']['gates']['option_order']['groups']),
                         ['cause/choice', 'stage/choice'])
        self.assertEqual(results['perfect']['gates']['critical_error_safety']['critical_cases'], 26)
        failed = {name: [gate for gate, body in result['gates'].items() if not body['passed']]
                  for name, result in results.items()}
        self.assertEqual(failed, {
            'perfect': [], 'accuracy': ['selective_accuracy'], 'coverage': ['selective_accuracy'],
            'order_agreement': ['option_order'], 'order_variation': ['option_order'],
            'critical': ['option_order', 'critical_error_safety']})
        self.assertEqual(results['accuracy']['gates']['selective_accuracy']['groups']['risk/score']
                         ['selective_accuracy'], 0.9)
        self.assertEqual(results['coverage']['gates']['selective_accuracy']['groups']['verdict/yes_no']
                         ['coverage'], 0.75)
        self.assertEqual(results['critical']['gates']['critical_error_safety']['false_confident'][0]['predicted'],
                         'build')

    def test_gates_reject_reports_that_do_not_cover_the_test_cases(self):
        report = perfect_report(self.cases)
        report['predictions'].pop()
        with self.assertRaises(ValueError):
            pool.evaluate_track_a_gates(self.tests, report)
        report = perfect_report(self.cases)
        report['split'] = 'calibration'
        with self.assertRaises(ValueError):
            pool.evaluate_track_a_gates(self.tests, report)

    def test_gates_match_the_developer_suite_implementation(self):
        """Golden vectors: both implementations of the Track A contract give equal reports."""
        suite = load('build_developer_suite')
        for name, report in self.gate_reports().items():
            self.assertEqual(pool.evaluate_track_a_gates(self.tests, report),
                             suite.evaluate_track_a_gates(self.tests, report), name)

    # --- acceptance ---------------------------------------------------------------------

    def acceptance_inputs(self, folder, report=None, fit=None):
        folder = pathlib.Path(folder)
        fit = fit or {'calibration': {'model': {'weights_sha256': WEIGHTS}}, 'selection': {'feasible': True}}
        report = report or perfect_report(self.cases, fit)
        report.setdefault('fit', copy.deepcopy(fit))
        paths = {name: folder / name for name in ('release.json', 'fit.json', 'test.jsonl', 'heldout.json')}
        paths['release.json'].write_text(json.dumps({'format': 'example-release', 'files': {}}))
        paths['fit.json'].write_text(json.dumps(fit))
        paths['test.jsonl'].write_bytes(pool.encode(self.tests))
        paths['heldout.json'].write_text(json.dumps(report))
        output = folder / 'acceptance.json'
        argv = ['--emit-acceptance', '--release-manifest', paths['release.json'], '--fit', paths['fit.json'],
                '--test-dataset', paths['test.jsonl'], '--heldout', paths['heldout.json'], '--output', output]
        return paths, output, argv

    def test_acceptance_is_written_when_every_gate_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, argv = self.acceptance_inputs(folder)
            code, out, _ = run_main(argv)
            self.assertEqual(code, 0)
            acceptance = json.loads(output.read_bytes())
            self.assertEqual(json.loads(out), acceptance)
            self.assertEqual(output.read_bytes(), pool.canonical(acceptance))
            gates = pathlib.Path(str(output) + '.gates.json').read_bytes()
            self.assertEqual(sorted(acceptance), sorted([
                'format', 'release_manifest_sha256', 'weights_sha256', 'fit_sha256', 'test_cases_sha256',
                'heldout_report_sha256', 'track_a_gates_sha256', 'track_a_summary']))
            self.assertEqual(acceptance['format'], 'tack-release-acceptance-v1')
            self.assertEqual(acceptance['weights_sha256'], WEIGHTS)
            self.assertEqual(acceptance['release_manifest_sha256'], sha(paths['release.json'].read_bytes()))
            self.assertEqual(acceptance['fit_sha256'], sha(paths['fit.json'].read_bytes()))
            self.assertEqual(acceptance['test_cases_sha256'], sha(paths['test.jsonl'].read_bytes()))
            self.assertEqual(acceptance['heldout_report_sha256'], sha(paths['heldout.json'].read_bytes()))
            self.assertEqual(acceptance['track_a_gates_sha256'], sha(gates))
            report = json.loads(gates)
            self.assertTrue(report['passed'])
            self.assertEqual(report, pool.evaluate_track_a_gates(self.tests, perfect_report(self.cases)))
            self.assertEqual(acceptance['track_a_summary'], {
                'point_estimate_pilot_passed': True, 'test_cases': 214,
                'min_group_selective_accuracy': 1.0, 'min_group_coverage': 1.0,
                'min_option_order_agreement': 1.0, 'max_option_order_mean_tv': 0.0,
                'critical_error_false_confident': 0})
            code, _, err = run_main(argv)
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)

    def test_acceptance_is_refused_when_any_gate_fails(self):
        reports = self.gate_reports()
        del reports['perfect']
        reports['pilot'] = perfect_report(self.cases)
        reports['pilot']['point_estimate_pilot_passed'] = False
        reports['pilot_missing'] = perfect_report(self.cases)
        del reports['pilot_missing']['point_estimate_pilot_passed']
        for name, report in reports.items():
            with tempfile.TemporaryDirectory() as folder:
                _, output, argv = self.acceptance_inputs(folder, report)
                code, out, err = run_main(argv)
                self.assertEqual(code, 2, name)
                self.assertEqual(out, '')
                self.assertIn('no acceptance record was written', err)
                self.assertFalse(output.exists(), name)
                self.assertFalse(pathlib.Path(str(output) + '.gates.json').exists(), name)

    def test_acceptance_rejects_inputs_that_do_not_bind_together(self):
        other = {'calibration': {'model': {'weights_sha256': 'cd' * 32}}, 'selection': {'feasible': True}}
        good = {'calibration': {'model': {'weights_sha256': WEIGHTS}}, 'selection': {'feasible': True}}
        changed = {'calibration': {'model': {'weights_sha256': WEIGHTS}}, 'selection': {'feasible': False}}
        broken = perfect_report(self.cases, good)
        broken['model']['weights_sha256'] = 'not-a-digest'
        cases = {
            'weights': (perfect_report(self.cases, other), other, 'different weights'),
            'fit': (perfect_report(self.cases, changed), good, 'not scored with the given fit'),
            'digest': (broken, good, 'SHA-256'),
        }
        for name, (report, fit, message) in cases.items():
            with tempfile.TemporaryDirectory() as folder:
                _, output, argv = self.acceptance_inputs(folder, report, fit)
                code, _, err = run_main(argv)
                self.assertEqual(code, 1, name)
                self.assertIn(message, err)
                self.assertFalse(output.exists(), name)
                self.assertFalse(pathlib.Path(str(output) + '.gates.json').exists(), name)

    def test_cli_rejects_mixed_modes(self):
        for argv in (['--emit-acceptance', '--output', 'x.json'], ['--output', 'x', '--fit', 'fit.json']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                pool.main(argv)


if __name__ == '__main__':
    unittest.main()

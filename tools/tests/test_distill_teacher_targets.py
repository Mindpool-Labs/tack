import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import distill_teacher_targets as distill  # noqa: E402
import train_local  # noqa: E402

# A synthetic release manifest. Its digests are repeated byte pairs, not real file digests.
RELEASE = {
    'format': 'tack-release-v1', 'base_model': 'example-base', 'base_revision': 'example-revision',
    'base_weights_sha256': '11' * 32,
    'adapter': {'config': {'format': 'tack-qwen3-lora-v1', 'rank': 8, 'alpha': 16.0,
                           'targets': ['q_proj', 'v_proj']},
                'size': 4096, 'sha256': '33' * 32, 'training_manifest_sha256': '44' * 32,
                'merged_manifest_sha256': '55' * 32},
    'quantization_format': 'gguf-q4_k_m-v1', 'weights': {'size': 64, 'sha256': '22' * 32},
    'metadata': {}, 'quality_accepted': False,
}
WEIGHTS = distill.hardened.release_weights_identity(copy.deepcopy(RELEASE))
SOURCE = {'kind': 'synthetic', 'dataset': 'distill-fixture', 'revision': '1', 'license': 'Apache-2.0',
          'url': 'local:fixture'}
CHOICE = {'type': 'choice', 'instructions': 'Pick one.',
          'options': [{'id': 'build', 'description': 'b'}, {'id': 'test', 'description': 't'},
                      {'id': 'unclear', 'description': 'u'}]}
SCORE = {'type': 'score', 'instructions': 'Rate.',
         'levels': [{'id': str(level), 'value': float(level), 'description': f'level {level}'}
                    for level in range(1, 6)]}
YES_NO = {'type': 'yes_no', 'instructions': 'Answer.'}

# The fake binary prints a development scoring report. Teacher mass: 0.7 on the hard label,
# the rest spread evenly. It appends one line per call to FAKE_TACK_LOG and copies its input.
FAKE_TACK = r'''
import json, os, sys
args = sys.argv[1:]
log = os.environ['FAKE_TACK_LOG']
with open(log, 'a') as handle:
    handle.write(json.dumps({'args': args, 'device': os.environ.get('TACK_DEVICE')}) + '\n')
with open(args[2]) as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
with open(log + '.inputs', 'a') as handle:
    handle.write(json.dumps(rows) + '\n')
if os.environ.get('FAKE_TACK_EXIT'):
    sys.exit(int(os.environ['FAKE_TACK_EXIT']))
predictions = []
for row in rows:
    answers = {}
    for qid, target in row['targets'].items():
        labels = list(target)
        top = max(labels, key=lambda label: target[label])
        rest = 0.3 / (len(labels) - 1)
        answers[qid] = {'probabilities': {label: (0.7 if label == top else rest) for label in labels},
                        'abstained': False}
    predictions.append({'case_id': row['id'], 'answers': answers})
print(json.dumps({'format': 'tack-development-scoring-v1', 'split': 'development',
                  'weights_sha256': os.environ['FAKE_TACK_WEIGHTS'],
                  'score_format': 'tack-marker-choice-v1' if '--marker-choice' in args
                  else 'tack-answer-sequence-logsum-v1',
                  'device': os.environ.get('TACK_DEVICE'), 'predictions': predictions}))
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_case(index, question, label, split='train'):
    labels = distill.admission.answer_ids(question)
    return {'id': f'case-{index:03d}', 'family': f'family-{index:03d}', 'split': split, 'source': dict(SOURCE),
            'request': {'version': 1, 'state': f'state number {index}', 'questions': {'q': question}},
            'targets': {'q': {item: float(item == label) for item in labels}}}


def fixture_cases():
    questions = [(CHOICE, 'test'), (SCORE, '3'), (YES_NO, 'yes'), (CHOICE, 'unclear'), (YES_NO, 'no')]
    cases = [make_case(index, question, label) for index, (question, label) in enumerate(questions)]
    soft = make_case(5, CHOICE, 'build')
    soft['targets']['q'] = {'build': 0.5, 'test': 0.25, 'unclear': 0.25}
    cases.append(soft)
    return cases


def encode(cases):
    return b''.join(json.dumps(case).encode() + b'\n' for case in cases)


def acceptance_for(release_bytes, weights=WEIGHTS, **summary):
    record = {
        'format': 'tack-release-acceptance-v1', 'release_manifest_sha256': sha(release_bytes),
        'weights_sha256': weights, 'fit_sha256': 'aa' * 32, 'test_cases_sha256': 'bb' * 32,
        'heldout_report_sha256': 'cc' * 32, 'track_a_gates_sha256': 'dd' * 32,
        'track_a_summary': {'point_estimate_pilot_passed': True, 'test_cases': 230,
                            'min_group_selective_accuracy': 0.97, 'min_group_coverage': 0.9,
                            'min_option_order_agreement': 1.0, 'max_option_order_mean_tv': 0.01,
                            'critical_error_false_confident': 0}}
    record['track_a_summary'].update(summary)
    return record


def capture(function, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = function(*args, **kwargs)
    return code, out.getvalue(), err.getvalue()


class Workspace:
    """A temporary folder with a teacher release, an acceptance, a fake tack, and train data."""

    def __init__(self, folder, cases=None, release=None, acceptance=None):
        self.root = Path(folder)
        self.release_dir = self.root / 'teacher'
        self.release_dir.mkdir()
        release = RELEASE if release is None else release
        self.release_bytes = json.dumps(release).encode()
        (self.release_dir / 'release.json').write_bytes(self.release_bytes)
        (self.release_dir / 'model.gguf').write_bytes(b'\0' * release['weights']['size'])
        self.acceptance = self.root / 'acceptance.json'
        record = acceptance_for(self.release_bytes) if acceptance is None else acceptance
        self.acceptance.write_bytes(record if isinstance(record, bytes) else json.dumps(record).encode())
        self.tack = self.root / 'tack'
        self.tack.write_text(f'#!{sys.executable}\n' + FAKE_TACK)
        self.tack.chmod(0o755)
        self.log = self.root / 'tack.log'
        self.input = self.root / 'train.jsonl'
        self.input.write_bytes(encode(fixture_cases() if cases is None else cases))
        self.output = self.root / 'distilled.jsonl'
        self.manifest = self.root / 'distilled.manifest.json'

    def argv(self, *extra, acceptance=True):
        argv = ['--teacher-release', self.release_dir, '--tack-bin', self.tack, '--input', self.input,
                '--output', self.output, '--manifest-out', self.manifest, '--device', 'cpu']
        if acceptance:
            argv += ['--teacher-acceptance', self.acceptance]
        return [str(item) for item in argv + list(extra)]

    def environment(self, **extra):
        values = {'FAKE_TACK_LOG': str(self.log), 'FAKE_TACK_WEIGHTS': WEIGHTS}
        values.update(extra)
        return mock.patch.dict(os.environ, values)

    def run(self, *extra, acceptance=True, **environment):
        with self.environment(**environment):
            return capture(distill.main, self.argv(*extra, acceptance=acceptance))

    def calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def written(self):
        return [path.name for path in (self.output, self.manifest) if os.path.lexists(path)]


class SoftTargetMathTests(unittest.TestCase):
    labels = ['a', 'b', 'c', 'd']

    def random_distribution(self, rng):
        raw = [rng.random() ** 3 for _ in self.labels]
        total = math.fsum(raw)
        return {label: value / total for label, value in zip(self.labels, raw)}

    def test_temperature_one_reproduces_the_teacher(self):
        teacher = {'a': 0.6, 'b': 0.3, 'c': 0.1, 'd': 0.0}
        scaled = distill.temperature_scale(teacher, self.labels, 1.0)
        for label in ('a', 'b', 'c'):
            # The 1e-12 floor on `d` takes about 1e-12 of mass from the other labels.
            self.assertAlmostEqual(scaled[label], teacher[label], places=11)
        self.assertGreater(scaled['d'], 0.0)
        self.assertLess(scaled['d'], 1e-11)

    def test_higher_temperature_increases_entropy(self):
        rng = random.Random(7)
        for _ in range(200):
            teacher = self.random_distribution(rng)
            if max(teacher.values()) - min(teacher.values()) < 1e-6:
                continue
            entropies = [distill.entropy(distill.temperature_scale(teacher, self.labels, t))
                         for t in (0.5, 1.0, 1.5, 3.0)]
            self.assertEqual(entropies, sorted(entropies))
            self.assertLess(entropies[1], entropies[2])
        uniform = distill.temperature_scale({'a': 1.0, 'b': 0.0, 'c': 0.0, 'd': 0.0}, self.labels, 1e6)
        self.assertAlmostEqual(distill.entropy(uniform), math.log(4), places=3)

    def test_the_formula_matches_a_direct_computation(self):
        teacher = {'a': 0.5, 'b': 0.25, 'c': 0.2, 'd': 0.05}
        truth = {'a': 0.0, 'b': 1.0, 'c': 0.0, 'd': 0.0}
        logits = [math.log(teacher[label]) / 1.5 for label in self.labels]
        expected_q = [math.exp(x) / sum(math.exp(y) for y in logits) for x in logits]
        expected = [0.7 * q + 0.3 * truth[label] for q, label in zip(expected_q, self.labels)]
        result = distill.distill_distribution(teacher, truth, self.labels, 0.7, 1.5)
        for value, label in zip(expected, self.labels):
            self.assertAlmostEqual(result[label], value, places=14)

    def test_alpha_zero_reproduces_the_hard_targets(self):
        rng = random.Random(1)
        for label in self.labels:
            truth = {item: float(item == label) for item in self.labels}
            result = distill.distill_distribution(self.random_distribution(rng), truth, self.labels, 0.0, 1.5)
            self.assertEqual(result, truth)

    def test_alpha_one_reproduces_the_scaled_teacher(self):
        rng = random.Random(2)
        for _ in range(50):
            teacher = self.random_distribution(rng)
            truth = {item: float(item == 'c') for item in self.labels}
            scaled = distill.temperature_scale(teacher, self.labels, 1.5)
            result = distill.distill_distribution(teacher, truth, self.labels, 1.0, 1.5)
            for label in self.labels:
                self.assertAlmostEqual(result[label], scaled[label], places=15)

    def test_outputs_sum_to_one_within_1e_12(self):
        rng = random.Random(3)
        for _ in range(2000):
            labels = [f'l{i}' for i in range(rng.randint(2, 40))]
            raw = [rng.random() ** 5 for _ in labels]
            teacher = {label: value / math.fsum(raw) for label, value in zip(labels, raw)}
            truth = {label: float(label == rng.choice(labels)) for label in labels}
            if math.fsum(truth.values()) != 1.0:
                truth = {label: float(index == 0) for index, label in enumerate(labels)}
            result = distill.distill_distribution(teacher, truth, labels, rng.random(), rng.uniform(0.1, 10))
            self.assertLessEqual(abs(math.fsum(result.values()) - 1.0), 1e-12)
            self.assertEqual(list(result), labels)
            self.assertTrue(all(0.0 <= value <= 1.0 and math.isfinite(value) for value in result.values()))

    def test_invalid_inputs_are_rejected(self):
        truth = {'a': 1.0, 'b': 0.0, 'c': 0.0, 'd': 0.0}
        good = {'a': 0.25, 'b': 0.25, 'c': 0.25, 'd': 0.25}
        for bad in (math.nan, math.inf, -math.inf, -0.1, True, '0.5', None):
            teacher = dict(good, b=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                distill.distill_distribution(teacher, truth, self.labels, 0.7, 1.5)
        for alpha in (-0.01, 1.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                distill.distill_distribution(good, truth, self.labels, alpha, 1.5)
        for temperature in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                distill.distill_distribution(good, truth, self.labels, 0.7, temperature)
        with self.assertRaises(ValueError):
            distill.normalize_exact({'a': 0.0, 'b': 0.0}, ['a', 'b'])
        with self.assertRaises(ValueError):
            distill.normalize_exact({'a': math.inf, 'b': 0.0}, ['a', 'b'])
        with self.assertRaises(ValueError):
            distill.blend(good, dict(truth, a=math.nan), self.labels, 0.5)
        with self.assertRaises(KeyError):
            distill.distill_distribution({'a': 0.5, 'b': 0.5}, truth, self.labels, 0.7, 1.5)

    def test_top_label_ties_keep_the_question_order(self):
        self.assertEqual(distill.top_label(['x', 'y', 'z'], {'x': 0.2, 'y': 0.4, 'z': 0.4}), 'y')
        self.assertEqual(distill.hard_label({'x': 0.0, 'y': 1.0}), 'y')
        self.assertIsNone(distill.hard_label({'x': 0.5, 'y': 0.5}))


class InputValidationTests(unittest.TestCase):
    def test_every_non_train_split_is_refused(self):
        for split in ('calibration', 'development', 'test', 'Train', '', None):
            cases = fixture_cases()
            cases[3]['split'] = split
            with self.assertRaisesRegex(ValueError, 'only train cases'):
                distill.validate_train_cases(cases)
        cases = fixture_cases()
        del cases[0]['split']
        with self.assertRaisesRegex(ValueError, 'only train cases'):
            distill.validate_train_cases(cases)
        with self.assertRaises(ValueError):
            distill.validate_train_cases([])

    def test_targets_must_match_the_question_labels(self):
        mutations = {
            'missing label': lambda case: case['targets']['q'].pop('unclear'),
            'extra label': lambda case: case['targets']['q'].update({'other': 0.0}),
            'nan': lambda case: case['targets']['q'].update({'build': math.nan}),
            'negative': lambda case: case['targets']['q'].update({'build': -0.5, 'test': 1.5}),
            'bad sum': lambda case: case['targets']['q'].update({'build': 0.5}),
            'bool': lambda case: case['targets']['q'].update({'test': True}),
            'missing target': lambda case: case['targets'].clear(),
            'extra target': lambda case: case['targets'].update({'other': {'no': 1.0, 'yes': 0.0}}),
            'duplicate id': lambda case: case.update({'id': 'case-001'}),
            'bad question': lambda case: case['request']['questions']['q'].update({'type': 'free'}),
            'duplicate option': lambda case: case['request']['questions']['q']['options'].append(
                {'id': 'build', 'description': 'again'}),
        }
        for name, mutate in mutations.items():
            cases = copy.deepcopy(fixture_cases())
            mutate(cases[0])
            with self.assertRaises(ValueError, msg=name):
                distill.validate_train_cases(cases)

    def test_strict_json_rejects_duplicate_keys_and_non_finite_numbers(self):
        for text in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1e999}'):
            with self.assertRaises(ValueError, msg=text):
                distill.parse_json(text)
        with self.assertRaises(ValueError):
            distill.parse_jsonl(b'{"a":1}\n[1]\n')

    def test_chunks_respect_the_rust_admission_limits(self):
        cases = [make_case(index, CHOICE, 'build') for index in range(2500)]
        chunks = distill.chunk_cases(cases)
        self.assertEqual([len(chunk) for chunk in chunks], [1000, 1000, 500])
        self.assertEqual([case['id'] for chunk in chunks for case in chunk], [case['id'] for case in cases])
        self.assertEqual([len(c) for c in distill.chunk_cases(cases[:10], max_requests=4)], [4, 4, 2])
        self.assertEqual([len(c) for c in distill.chunk_cases(cases[:10], max_answers=7)], [2] * 5)
        with self.assertRaises(ValueError):
            distill.chunk_cases(cases[:1], max_answers=2)

    def test_scoring_copy_is_a_development_case_with_rust_fields_only(self):
        case = dict(fixture_cases()[0], notes='kept in the output only')
        scratch = distill.scoring_copy(case)
        self.assertEqual(scratch['split'], 'development')
        self.assertNotIn('notes', scratch)
        self.assertEqual(case['split'], 'train')
        self.assertEqual({key: value for key, value in scratch.items() if key != 'split'},
                         {key: value for key, value in case.items() if key not in ('split', 'notes')})


class TeacherProvenanceTests(unittest.TestCase):
    def load(self, workspace, allow=False, acceptance=True):
        return distill.load_teacher(workspace.release_dir, workspace.acceptance if acceptance else None, allow)

    def test_an_accepted_teacher_is_bound_to_the_release(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            teacher = self.load(workspace)
            self.assertTrue(teacher['quality_accepted'])
            self.assertEqual(teacher['weights_sha256'], WEIGHTS)
            self.assertEqual(teacher['release_manifest_sha256'], sha(workspace.release_bytes))
            self.assertEqual(teacher['acceptance_sha256'], sha(workspace.acceptance.read_bytes()))
            self.assertIsNone(teacher['acceptance_failure'])

    def rejected_acceptances(self, release_bytes):
        good = acceptance_for(release_bytes)
        extra = dict(good, quality_accepted=False)
        missing = {key: value for key, value in good.items() if key != 'fit_sha256'}
        return {
            'quality_accepted false': extra,
            'quality_accepted true': dict(good, quality_accepted=True),
            'missing field': missing,
            'format': dict(good, format='tack-release-acceptance-v2'),
            'upper digest': dict(good, fit_sha256='AA' * 32),
            'release sha mismatch': dict(good, release_manifest_sha256='ef' * 32),
            'weights mismatch': acceptance_for(release_bytes, weights='ef' * 32),
            'pilot failed': acceptance_for(release_bytes, point_estimate_pilot_passed=False),
            'pilot as one': acceptance_for(release_bytes, point_estimate_pilot_passed=1),
            'few test cases': acceptance_for(release_bytes, test_cases=99),
            'accuracy': acceptance_for(release_bytes, min_group_selective_accuracy=0.949),
            'coverage': acceptance_for(release_bytes, min_group_coverage=0.79),
            'order agreement': acceptance_for(release_bytes, min_option_order_agreement=0.97),
            'order tv': acceptance_for(release_bytes, max_option_order_mean_tv=0.03),
            'critical': acceptance_for(release_bytes, critical_error_false_confident=1),
            'bool count': acceptance_for(release_bytes, test_cases=True),
            'summary extra field': acceptance_for(release_bytes, quality_accepted=True),
            'not an object': [good],
        }

    def test_every_unaccepted_teacher_is_refused_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            release_bytes = Workspace(folder).release_bytes
        for name, record in self.rejected_acceptances(release_bytes).items():
            with self.subTest(defect=name), tempfile.TemporaryDirectory() as folder:
                workspace = Workspace(folder, acceptance=record)
                with self.assertRaises(distill.TeacherNotAccepted):
                    self.load(workspace)
                teacher = self.load(workspace, allow=True)
                self.assertFalse(teacher['quality_accepted'])
                self.assertTrue(teacher['acceptance_failure'])

    def test_a_missing_acceptance_needs_the_explicit_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            with self.assertRaisesRegex(distill.TeacherNotAccepted, 'no teacher acceptance'):
                self.load(workspace, acceptance=False)
            teacher = self.load(workspace, allow=True, acceptance=False)
            self.assertEqual((teacher['quality_accepted'], teacher['acceptance_sha256']), (False, None))

    def test_duplicate_keys_are_rejected_even_with_the_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            text = json.dumps(acceptance_for(workspace.release_bytes))
            workspace.acceptance.write_text(text[:-1] + ',"format":"tack-release-acceptance-v1"}')
            for allow in (False, True):
                with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
                    self.load(workspace, allow=allow)
            (workspace.release_dir / 'release.json').write_bytes(workspace.release_bytes[:-1] + b',"format":"x"}')
            with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
                self.load(workspace, allow=True)

    def test_release_manifest_and_weights_are_checked(self):
        for name, change in (('accepted manifest', {'quality_accepted': True}),
                             ('format', {'format': 'tack-release-v0'}),
                             ('quantization', {'quantization_format': 'gguf-f16'})):
            with self.subTest(defect=name), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    self.load(Workspace(folder, release=dict(RELEASE, **change)), allow=True)
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            (workspace.release_dir / 'model.gguf').write_bytes(b'\0' * 63)
            with self.assertRaisesRegex(ValueError, 'size differs'):
                self.load(workspace)

    def test_release_paths_must_not_be_symlinks(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            for name in ('release.json', 'model.gguf'):
                target = workspace.release_dir / name
                moved = workspace.root / (name + '.real')
                target.rename(moved)
                target.symlink_to(moved)
                with self.assertRaisesRegex(ValueError, 'symlink'):
                    self.load(workspace)
                target.unlink()
                moved.rename(target)
            linked = workspace.root / 'linked-teacher'
            linked.symlink_to(workspace.release_dir)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                distill.load_teacher(linked, workspace.acceptance, False)
            real = workspace.root / 'acceptance.real'
            workspace.acceptance.rename(real)
            workspace.acceptance.symlink_to(real)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                self.load(workspace)


class EndToEndTests(unittest.TestCase):
    def test_distillation_writes_trainable_targets_and_a_bound_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            code, out, err = workspace.run('--chunk-size', '4')
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)['cases'], 6)
            calls = workspace.calls()
            self.assertEqual(len(calls), 2)
            for call in calls:
                self.assertEqual(call['args'][0:2], ['score-development-release', str(workspace.release_dir)])
                self.assertEqual(call['args'][3:], ['--marker-choice'])
                self.assertEqual(call['device'], 'cpu')
            scored = [json.loads(line) for line in Path(str(workspace.log) + '.inputs').read_text().splitlines()]
            self.assertEqual([len(rows) for rows in scored], [4, 2])
            self.assertEqual({row['split'] for rows in scored for row in rows}, {'development'})
            for call in calls:
                self.assertFalse(os.path.exists(call['args'][2]), 'scratch input must be deleted')

            output_bytes = workspace.output.read_bytes()
            rows = distill.parse_jsonl(output_bytes)
            original = fixture_cases()
            self.assertEqual([row['id'] for row in rows], [case['id'] for case in original])
            for row, case in zip(rows, original):
                self.assertEqual(row['split'], 'train')
                self.assertEqual({k: v for k, v in row.items() if k != 'targets'},
                                 {k: v for k, v in case.items() if k != 'targets'})
                question = case['request']['questions']['q']
                labels = distill.admission.answer_ids(question)
                target = row['targets']['q']
                self.assertEqual(list(target), labels)
                self.assertLessEqual(abs(math.fsum(target.values()) - 1.0), 1e-12)
                answers = [{'label_id': label, 'ids': [index], 'weight': target[label]}
                           for index, label in enumerate(labels)]
                self.assertEqual(train_local.validate_candidate_answers(answers), [target[l] for l in labels])
                teacher = {label: 0.7 if case['targets']['q'][label] == max(case['targets']['q'].values())
                           else 0.3 / (len(labels) - 1) for label in labels}
                self.assertEqual(target, distill.distill_distribution(teacher, case['targets']['q'], labels,
                                                                      0.7, 1.5))
            self.assertEqual(len(train_local.train_cases(rows)), 6)

            manifest = json.loads(workspace.manifest.read_text())
            self.assertEqual(manifest['format'], 'tack-distilled-targets-manifest-v1')
            self.assertEqual(manifest['output'], {'sha256': sha(output_bytes), 'bytes': len(output_bytes),
                                                  'cases': 6})
            self.assertEqual(manifest['input']['sha256'], sha(workspace.input.read_bytes()))
            self.assertEqual(manifest['teacher']['release_manifest_sha256'], sha(workspace.release_bytes))
            self.assertEqual(manifest['teacher']['acceptance_sha256'], sha(workspace.acceptance.read_bytes()))
            self.assertEqual(manifest['teacher']['weights_sha256'], WEIGHTS)
            self.assertTrue(manifest['teacher']['quality_accepted'])
            self.assertFalse(manifest['allow_unaccepted_teacher'])
            self.assertEqual((manifest['alpha'], manifest['temperature'], manifest['cases'], manifest['questions']),
                             (0.7, 1.5, 6, 6))
            self.assertEqual(manifest['splits'], {'train': 6})
            self.assertEqual((manifest['hard_target_questions'], manifest['teacher_top1_agreed']), (5, 5))
            self.assertEqual(manifest['teacher_top1_agreement_rate'], 1.0)
            entropies = [distill.entropy(row['targets']['q']) for row in rows]
            self.assertAlmostEqual(manifest['mean_distilled_entropy_nats'], sum(entropies) / 6, places=12)
            self.assertEqual(manifest['scoring']['model_loads'], 2)
            self.assertEqual(manifest['scoring']['chunk_cases'], [4, 2])
            self.assertEqual(manifest['scoring']['tack_binary_sha256'], sha(workspace.tack.read_bytes()))
            self.assertEqual(manifest['scoring']['score_format'], 'tack-marker-choice-v1')

    def test_default_chunk_scores_the_input_with_one_model_load(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            code, _, err = workspace.run('--alpha', '0', '--score-format', 'sequence-logsum')
            self.assertEqual(code, 0, err)
            self.assertEqual(len(workspace.calls()), 1)
            self.assertNotIn('--marker-choice', workspace.calls()[0]['args'])
            rows = distill.parse_jsonl(workspace.output.read_bytes())
            self.assertEqual([row['targets'] for row in rows], [case['targets'] for case in fixture_cases()])

    def test_non_train_input_stops_before_the_teacher_runs(self):
        for split in ('calibration', 'development', 'test'):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as folder:
                cases = fixture_cases()
                cases[-1]['split'] = split
                workspace = Workspace(folder, cases=cases)
                code, _, err = workspace.run()
                self.assertEqual(code, 1)
                self.assertIn('only train cases may be distilled', err)
                self.assertEqual((workspace.calls(), workspace.written()), ([], []))

    def test_unaccepted_teacher_stops_unless_the_flag_is_set(self):
        with tempfile.TemporaryDirectory() as folder:
            release_bytes = Workspace(folder).release_bytes
        record = acceptance_for(release_bytes, point_estimate_pilot_passed=False)
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder, acceptance=record)
            code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('point-estimate pilot', err)
            self.assertEqual((workspace.calls(), workspace.written()), ([], []))
            code, _, err = workspace.run('--allow-unaccepted-teacher')
            self.assertEqual(code, 0, err)
            manifest = json.loads(workspace.manifest.read_text())
            self.assertEqual((manifest['teacher']['quality_accepted'], manifest['allow_unaccepted_teacher']),
                             (False, True))
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            self.assertEqual(workspace.run(acceptance=False)[0], 1)
            self.assertEqual(workspace.run('--allow-unaccepted-teacher', acceptance=False)[0], 0)

    def test_mismatched_release_sha_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            other = dict(RELEASE, metadata={'note': 'changed'})
            (workspace.release_dir / 'release.json').write_bytes(json.dumps(other).encode())
            code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('release_manifest_sha256 does not match', err)
            self.assertEqual((workspace.calls(), workspace.written()), ([], []))

    def test_bad_scoring_reports_write_nothing(self):
        cases = {
            'weights': ({'FAKE_TACK_WEIGHTS': 'ef' * 32}, 'weights_sha256'),
            'exit': ({'FAKE_TACK_EXIT': '2'}, 'exited with status 2'),
        }
        for name, (environment, message) in cases.items():
            with self.subTest(defect=name), tempfile.TemporaryDirectory() as folder:
                workspace = Workspace(folder)
                code, _, err = workspace.run(**environment)
                self.assertEqual(code, 1)
                self.assertIn(message, err)
                self.assertEqual(workspace.written(), [])

    def test_scoring_report_validation(self):
        chunk = fixture_cases()[:2]
        expected = {'weights_sha256': WEIGHTS, 'score_format': 'tack-marker-choice-v1', 'device': 'cpu'}

        def report():
            return {'format': 'tack-development-scoring-v1', 'split': 'development', **expected,
                    'predictions': [{'case_id': case['id'], 'answers': {'q': {
                        'probabilities': {label: 1.0 / len(case['targets']['q']) for label in case['targets']['q']},
                        'abstained': False}}} for case in chunk]}
        self.assertEqual(set(distill.validate_scoring_report(report(), chunk, expected)), {'case-000', 'case-001'})

        def nan(value):
            value['predictions'][0]['answers']['q']['probabilities']['build'] = math.nan

        mutations = {
            'format': lambda value: value.update(format='tack-heldout-scoring-v1'),
            'split': lambda value: value.update(split='test'),
            'device': lambda value: value.update(device='metal'),
            'score format': lambda value: value.update(score_format='tack-answer-sequence-logsum-v1'),
            'missing case': lambda value: value['predictions'].pop(),
            'duplicate case': lambda value: value['predictions'].append(value['predictions'][0]),
            'missing label': lambda value: value['predictions'][0]['answers']['q']['probabilities'].pop('build'),
            'extra question': lambda value: value['predictions'][0]['answers'].update(r={}),
            'nan': nan,
            'not normalized': lambda value: value['predictions'][0]['answers']['q']['probabilities'].update(
                build=0.9),
        }
        for name, mutate in mutations.items():
            value = report()
            mutate(value)
            with self.assertRaises(ValueError, msg=name):
                distill.validate_scoring_report(value, chunk, expected)
        text = json.dumps(report())
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            distill.parse_json(text[:-1] + ',"split":"development"}')

    def test_symlinked_input_and_outputs_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            real = workspace.root / 'train.real.jsonl'
            workspace.input.rename(real)
            workspace.input.symlink_to(real)
            code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('symlink', err)
            self.assertEqual(workspace.calls(), [])
            workspace.input.unlink()
            real.rename(workspace.input)
            for target in (workspace.output, workspace.manifest):
                victim = workspace.root / ('victim-' + target.name)
                victim.write_bytes(b'keep')
                target.symlink_to(victim)
                code, _, err = workspace.run()
                self.assertEqual(code, 1)
                self.assertIn('refusing to overwrite', err)
                self.assertEqual(victim.read_bytes(), b'keep')
                target.unlink()
            dangling = workspace.output
            dangling.symlink_to(workspace.root / 'does-not-exist')
            self.assertEqual(workspace.run()[0], 1)
            self.assertFalse((workspace.root / 'does-not-exist').exists())
            dangling.unlink()
            self.assertEqual(workspace.calls(), [])
            tack_real = workspace.root / 'tack.real'
            workspace.tack.rename(tack_real)
            workspace.tack.symlink_to(tack_real)
            code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('symlink', err)
            self.assertEqual(workspace.written(), [])

    def test_existing_outputs_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            workspace.manifest.write_bytes(b'old')
            code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)
            self.assertEqual(workspace.manifest.read_bytes(), b'old')
            self.assertFalse(workspace.output.exists())
            self.assertEqual(workspace.calls(), [])

    def test_a_failed_second_write_removes_the_first_file(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            real = distill.hardened.write_new_file

            def failing(path, data):
                if Path(path) == workspace.manifest:
                    raise OSError('disk full')
                return real(path, data)
            with mock.patch.object(distill.hardened, 'write_new_file', side_effect=failing):
                code, _, err = workspace.run()
            self.assertEqual(code, 1)
            self.assertIn('disk full', err)
            self.assertEqual(workspace.written(), [])

    def test_argument_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(folder)
            for extra in (('--alpha', '1.5'), ('--alpha', 'nan'), ('--temperature', '0'),
                          ('--temperature', 'inf'), ('--chunk-size', '1001'), ('--chunk-size', '0'),
                          ('--timeout', '0')):
                code, _, _ = workspace.run(*extra)
                self.assertEqual(code, 1, extra)
            self.assertEqual(workspace.calls(), [])
            same = workspace.argv()
            same[same.index('--manifest-out') + 1] = str(workspace.output)
            with workspace.environment():
                self.assertEqual(capture(distill.main, same)[0], 1)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                distill.main(workspace.argv('--device', 'cuda'))

    def test_tool_never_uses_a_shell(self):
        source = (Path(distill.__file__)).read_text(encoding='utf-8')
        self.assertNotIn('shell=True', source)
        self.assertNotIn('os.system', source)
        self.assertIn('allow_nan=False', source)
        mode = os.stat(distill.__file__).st_mode
        self.assertTrue(stat.S_ISREG(mode))


if __name__ == '__main__':
    unittest.main()

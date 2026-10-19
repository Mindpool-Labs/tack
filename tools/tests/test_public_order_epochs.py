import copy
import random
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import public_order_epochs as epochs


def case(ident, kind='public', option_ids=('x', 'y', 'z')):
    return {'id': ident, 'family': 'family-' + ident, 'split': 'train',
            'source': {'kind': kind, 'dataset': 'fixture'},
            'request': {'version': 1, 'state': {'value': ident},
                        'questions': {'q': {'type': 'choice', 'instructions': 'Choose',
                                           'options': [{'id': x, 'description': 'desc-' + x}
                                                       for x in option_ids]}}},
            'targets': {'q': {'x': 1.0, 'y': 0.0, 'z': 0.0}}}


def example(ident, kind='public'):
    answers = [{'ids': [9, 10], 'weight': 1.0}]
    if kind == 'synthetic':
        answers.append({'ids': [9, 11], 'weight': 0.0})
        for answer, label in zip(answers, ('x', 'y')):
            answer['label_id'] = label
    return {'case_id': ident, 'question_id': 'q', 'source_kind': kind,
            'prompt_ids': [1, 2, 3],
            'answers': answers}


class PublicOrderEpochTests(unittest.TestCase):
    def setUp(self):
        self.cases = [case('p1'), case('s1', 'synthetic'), case('p2')]
        self.examples = [example('p1'), example('s1', 'synthetic'), example('p2')]
        self.views = epochs.public_epoch_two_cases(self.cases, 19)
        self.second = [example('p1'), example('p2')]
        for view in self.second:
            view['prompt_ids'] = [1, 2, 4]

    def test_second_epoch_cases_change_only_public_choice_order(self):
        before = copy.deepcopy(self.cases)
        views = epochs.public_epoch_two_cases(self.cases, 19)
        self.assertEqual(views, epochs.public_epoch_two_cases(self.cases, 19))
        self.assertEqual(self.cases, before)
        self.assertEqual([v['id'] for v in views], ['p1', 'p2'])
        for original, view in zip((self.cases[0], self.cases[2]), views):
            modified = copy.deepcopy(original)
            modified['request']['questions']['q']['options'] = view['request']['questions']['q']['options']
            self.assertEqual(modified, view)
            self.assertEqual({(o['id'], o['description']) for o in original['request']['questions']['q']['options']},
                             {(o['id'], o['description']) for o in view['request']['questions']['q']['options']})

    def test_epoch_one_matches_seeded_mutable_shuffle_and_public_view_used_once(self):
        schedule = epochs.make_schedule(self.examples, self.second, 6, 41)
        order = list(range(3)); rng = random.Random(41); expected = []
        for _ in range(2):
            rng.shuffle(order)
            expected.extend(order)
        self.assertEqual([i for i, _ in schedule], expected)
        self.assertEqual([v for i, v in schedule if i in (0, 2)].count(1), 2)
        self.assertTrue(all(v == 0 for i, v in schedule[:3]))
        self.assertTrue(all(v == 0 for i, v in schedule if i == 1))

    def test_schedule_rejects_bad_counts_identity_and_tokens(self):
        for fn in (lambda: epochs.make_schedule(self.examples, self.second, True, 1),
                   lambda: epochs.make_schedule(self.examples, self.second, 5, 1),
                   lambda: epochs.make_schedule(self.examples, self.second + [self.second[0]], 6, 1),
                   lambda: epochs.make_schedule(self.examples, self.second[:1], 6, 1)):
            with self.assertRaises(ValueError): fn()
        bad = copy.deepcopy(self.second); bad[0]['prompt_ids'] = [True]
        with self.assertRaises(ValueError): epochs.make_schedule(self.examples, bad, 6, 1)
        for change in ('same-prompt', 'answer-tokens', 'source-kind'):
            bad = copy.deepcopy(self.second)
            if change == 'same-prompt':
                bad[0]['prompt_ids'] = self.examples[0]['prompt_ids'][:]
            elif change == 'answer-tokens':
                bad[0]['answers'][0]['ids'][0] += 1
            else:
                bad[0]['source_kind'] = 'synthetic'
            with self.subTest(change=change), self.assertRaises(ValueError):
                epochs.make_schedule(self.examples, bad, 6, 1)

    def test_manifest_binds_content_and_validates_schedule(self):
        schedule = epochs.make_schedule(self.examples, self.second, 6, 41)
        first = epochs.schedule_manifest(self.examples, self.second, schedule)
        changed = copy.deepcopy(self.examples); changed[0]['answers'][0]['ids'][0] += 1
        changed_views = copy.deepcopy(self.second)
        changed_views[0]['answers'][0]['ids'][0] += 1
        second = epochs.schedule_manifest(changed, changed_views, schedule)
        self.assertNotEqual(first['prepared_sha256'], second['prepared_sha256'])
        self.assertEqual(first['updates'], 6)
        with self.assertRaises(ValueError):
            epochs.schedule_manifest(self.examples, self.second, schedule[:-1])

    def test_invalid_seed_nontraining_and_unsupported_public_questions_fail(self):
        for seed in (True, -1, 2**32):
            with self.assertRaises(ValueError): epochs.public_epoch_two_cases(self.cases, seed)
        bad = copy.deepcopy(self.cases); bad[0]['split'] = 'test'
        with self.assertRaises(ValueError): epochs.public_epoch_two_cases(bad, 1)
        bad = copy.deepcopy(self.cases); bad[0]['request']['questions']['q']['type'] = 'score'
        with self.assertRaises(ValueError): epochs.public_epoch_two_cases(bad, 1)
        with self.assertRaises(ValueError): epochs.make_schedule(self.examples + [self.examples[0]], self.second, 8, 1)

    def test_full_trial_counts_and_visit_sequence_without_model_or_data(self):
        originals = [example(f'case-{index}', 'public' if index < 2147 else 'synthetic')
                     for index in range(3275)]
        second = copy.deepcopy(originals[:2147])
        for item in second:
            item['prompt_ids'] = [1, 2, 4]
        schedule = epochs.make_schedule(originals, second, 6550, 17)
        metadata = epochs.schedule_manifest(originals, second, schedule)
        self.assertEqual(metadata['unique_question_count'], 3275)
        self.assertEqual(metadata['prepared_view_count'], 5422)
        self.assertEqual(metadata['updates'], 6550)
        order = list(range(3275))
        rng = random.Random(17)
        expected = []
        for _ in range(2):
            rng.shuffle(order)
            expected.extend(order)
        self.assertEqual([index for index, _view in schedule], expected)
        self.assertEqual(sum(view == 1 for _index, view in schedule), 2147)

    def test_permutation_does_not_consume_question_shuffle_rng(self):
        state = random.getstate()
        epochs.public_epoch_two_cases(self.cases, 17)
        self.assertEqual(random.getstate(), state)
        for seed in range(32):
            views = epochs.public_epoch_two_cases(self.cases, seed)
            self.assertTrue(all(view['request']['questions']['q']['options'] !=
                                original['request']['questions']['q']['options']
                                for original, view in zip((self.cases[0], self.cases[2]), views)))


if __name__ == '__main__':
    unittest.main()

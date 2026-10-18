import hashlib
import importlib.util
import itertools
import pathlib
import unittest

PATH = pathlib.Path(__file__).parents[1] / 'build_fresh_synthetic_pool.py'
SPEC = importlib.util.spec_from_file_location('fresh_synthetic', PATH)
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


class FreshSyntheticTests(unittest.TestCase):
    def test_bounded_bfs_matches_direct_paths_for_all_three_edge_graphs(self):
        nodes = ('a', 'b', 'c', 'd')
        possible = tuple((a, b) for a in nodes for b in nodes if a != b)
        for edges in itertools.combinations(possible, 3):
            bfs = fresh.reachable_within_two(nodes, edges, 'a', 'd')
            direct = any(a == 'a' and b == 'd' for a, b in edges) or any(
                a == 'a' and d == 'd' and b == c
                for (a, b), (c, d) in itertools.product(edges, repeat=2)
            )
            self.assertEqual(bfs, direct, edges)

    def test_interval_oracle_uses_half_open_overlap_and_extreme_end(self):
        booked = {'start': 10, 'end': 20}
        windows = {'touch': {'start': 0, 'end': 10},
                   'late': {'start': 21, 'end': 30},
                   'overlap': {'start': 19, 'end': 25}}
        self.assertEqual(fresh.interval_winners(booked, windows), ('touch', 'late'))

    def test_generated_interval_requests_have_two_free_and_one_overlap(self):
        cases, _ = fresh.generate()
        touching, gap = 0, 0
        for case in cases:
            if case['family'] != 'fresh-interval-scheduling' or case.get('diagnostic'):
                continue
            state = case['request']['state']
            booked, windows = state['booked'], state['windows']
            free = [name for name, window in windows.items() if not (
                window['start'] < booked['end'] and booked['start'] < window['end'])]
            self.assertEqual(len(free), 2)
            self.assertEqual(len({window['end'] for window in windows.values()}), 3)
            self.assertEqual(len({window['start'] for window in windows.values()}), 3)
            self.assertTrue(all(window['start'] < window['end'] for window in windows.values()))
            free_ends = [window['end'] for window in windows.values()
                         if not (window['start'] < booked['end'] and booked['start'] < window['end'])]
            touching += int(booked['start'] in free_ends)
            gap += int(booked['start'] - 1 in free_ends)
        self.assertEqual((touching, gap), (12, 12))

    def test_aggregation_truth_bins_and_score(self):
        for bits in itertools.product((False, True), repeat=3):
            state = {'checks': {f'check-{i}': value for i, value in enumerate(bits)}}
            self.assertEqual(fresh.false_count(state), 3 - sum(bits))
            self.assertEqual(fresh.true_count(state), sum(bits))

    def test_kit_oracle_uses_set_containment_and_unique_winners(self):
        required = ['oak', 'elm']
        kits = {'heavy': {'items': ['oak', 'elm'], 'mass': 90},
                'light': {'items': ['elm', 'extra', 'oak'], 'mass': 40},
                'incomplete': {'items': ['oak'], 'mass': 1}}
        self.assertEqual(fresh.kit_winners(required, kits), ('heavy', 'light'))

    def test_generated_kits_use_full_set_containment_and_expected_winners(self):
        cases, _ = fresh.generate()
        for case in cases:
            if case['family'] != 'fresh-kit-coverage' or case.get('diagnostic', {}).get('kind') == 'option_order':
                continue
            state = case['request']['state']
            required = set(state['required_items'])
            eligible = {name: kit for name, kit in state['kits'].items()
                        if required <= set(kit['items'])}
            self.assertEqual(len(eligible), 2)
            if case.get('diagnostic'):
                expected = min(eligible, key=lambda name: eligible[name]['mass'])
            else:
                expected = min(eligible, key=lambda name: len(set(eligible[name]['items']) - required))
            options = case['request']['questions']['decision']['options']
            target = next(label for label, value in case['targets']['decision'].items() if value)
            self.assertEqual(target, next(option['id'] for option in options
                                          if option['description'].startswith('Choose the ' + expected + ' ')))

    def test_timestamps_cover_all_permutations_with_distinct_winners(self):
        for perm in itertools.permutations(('A', 'B', 'C')):
            state = {'timestamps': {f'checkpoint {name}': rank for rank, name in enumerate(perm)}}
            first, second = fresh.timestamp_winners(state)
            self.assertEqual(first, perm.index('A'))
            self.assertNotEqual(first, second)

    def test_generated_timestamp_targets_follow_ranked_state_values(self):
        cases, _ = fresh.generate()
        for case in cases:
            if case['family'] != 'fresh-timestamp-ranking':
                continue
            values = case['request']['state']['timestamps']
            mode = case['request']['questions']['decision']['instructions']
            checkpoint = 'checkpoint A' if mode == fresh.INSTRUCTIONS['timestamp_base'] else 'checkpoint B'
            rank = sorted(values, key=values.__getitem__).index(checkpoint)
            levels = case['request']['questions']['decision']['levels']
            target = next(label for label, value in case['targets']['decision'].items() if value)
            self.assertEqual(target, levels[rank]['id'])

    def test_generated_reachability_targets_match_direct_one_and_two_edge_paths(self):
        cases, _ = fresh.generate()
        for case in cases:
            if case['family'] != 'fresh-bounded-reachability':
                continue
            state = case['request']['state']
            edges = {tuple(edge) for edge in state['edges']}
            start, end = state['start'], state['end']
            actual = any(a == start and b == end for a, b in edges) or any(
                a == start and d == end and b == c
                for (a, b), (c, d) in itertools.product(edges, repeat=2))
            expected_yes = (actual if case['request']['questions']['decision']['instructions'] ==
                            fresh.INSTRUCTIONS['reach_base'] else not actual)
            target = next(label for label, value in case['targets']['decision'].items() if value)
            self.assertEqual(target, 'yes' if expected_yes else 'no')

    def test_pool_counts_targets_diagnostics_and_variant_invariants(self):
        cases, manifest = fresh.generate()
        self.assertEqual(len(cases), 336)
        self.assertEqual({split: sum(c['split'] == split for c in cases)
                          for split in ('calibration', 'test')}, {'calibration': 168, 'test': 168})
        ids = {c['id'] for c in cases}
        self.assertEqual(len(ids), len(cases))
        indexed = {c['id']: c for c in cases}
        for case in cases:
            state = case['request']['state']
            self.assertNotRegex(str(state), r'(?i)(calibration|test|base|criteria|variant|index|seed)')
            diagnostic = case.get('diagnostic')
            if diagnostic:
                self.assertIn(diagnostic['base_case_id'], ids)
                base = indexed[diagnostic['base_case_id']]
                self.assertNotIn('diagnostic', base)
                self.assertEqual(base['family'], case['family'])
                self.assertEqual(base['split'], case['split'])
        self.assertEqual(manifest['counts']['calibration'], 168)
        self.assertEqual(manifest['counts']['test'], 168)
        self.assertEqual({case['family'] for case in cases}, set(fresh.FAMILIES))
        self.assertEqual(manifest['counts']['by_split_mode'], {
            'calibration/choice': 72, 'calibration/score': 48, 'calibration/yes_no': 48,
            'test/choice': 72, 'test/score': 48, 'test/yes_no': 48})
        targets = manifest['counts']['target_distribution']
        self.assertEqual(sorted(targets['calibration/choice'].values()), [24, 24, 24])
        self.assertEqual(sorted(targets['test/choice'].values()), [24, 24, 24])
        self.assertEqual(sorted(targets['calibration/score'].values()), [12, 12, 12, 12])
        self.assertEqual(sorted(targets['test/score'].values()), [16, 16, 16])
        self.assertEqual(sorted(targets['calibration/yes_no'].values()), [24, 24])
        self.assertEqual(sorted(targets['test/yes_no'].values()), [24, 24])
        self.assertEqual(manifest['counts']['diagnostics'], {
            'calibration/changed_criteria': 72, 'calibration/option_order': 24,
            'test/changed_criteria': 72, 'test/option_order': 24})

    def test_variant_changes_are_limited_and_targets_follow_request(self):
        cases, _ = fresh.generate()
        indexed = {c['id']: c for c in cases}
        for case in cases:
            diag = case.get('diagnostic')
            if not diag:
                continue
            base = indexed[diag['base_case_id']]
            bq = base['request']['questions']['decision']
            q = case['request']['questions']['decision']
            if diag['kind'] == 'option_order':
                self.assertEqual(case['request']['state'], base['request']['state'])
                self.assertEqual(q['instructions'], bq['instructions'])
                self.assertEqual({o['id']: o['description'] for o in q['options']},
                                 {o['id']: o['description'] for o in bq['options']})
                self.assertNotEqual([o['id'] for o in q['options']], [o['id'] for o in bq['options']])
                self.assertEqual(case['targets'], base['targets'])
            else:
                self.assertEqual(case['request']['state'], base['request']['state'])
                self.assertEqual({k: v for k, v in q.items() if k != 'instructions'},
                                 {k: v for k, v in bq.items() if k != 'instructions'})
                self.assertNotEqual(q['instructions'], bq['instructions'])
                self.assertNotEqual(case['targets'], base['targets'])

    def test_choice_target_positions_are_balanced(self):
        cases, _ = fresh.generate()
        for family in ('fresh-interval-scheduling', 'fresh-kit-coverage'):
            for kind in (None, 'changed_criteria'):
                positions = []
                for case in cases:
                    if case['family'] != family:
                        continue
                    diagnostic = case.get('diagnostic')
                    if kind is None and diagnostic:
                        continue
                    if kind and (not diagnostic or diagnostic['kind'] != kind):
                        continue
                    target = next(label for label, value in case['targets']['decision'].items() if value)
                    ids = [option['id'] for option in case['request']['questions']['decision']['options']]
                    positions.append(ids.index(target))
                self.assertEqual([positions.count(i) for i in range(3)], [8, 8, 8])

    def test_full_bytes_are_deterministic(self):
        a, _ = fresh.generate()
        b, _ = fresh.generate()
        self.assertEqual(fresh.canonical_jsonl(a), fresh.canonical_jsonl(b))
        self.assertEqual(hashlib.sha256(fresh.canonical_jsonl(a)).hexdigest(),
                         hashlib.sha256(fresh.canonical_jsonl(b)).hexdigest())


if __name__ == '__main__':
    unittest.main()

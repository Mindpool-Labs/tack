#!/usr/bin/env python3
"""Build deterministic fresh synthetic evaluation cases in memory; CLI writes no data."""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
import hashlib
import json
from pathlib import Path
import sys

SEED = 'tack-fresh-synthetic-v1'
DATASET = 'tack-fresh-reasoning-v1'
SPLITS = ('calibration', 'test')
FAMILIES = {
    'fresh-interval-scheduling': 'Half-open overlap and endpoint ordering; base chooses the earliest finishing free window, criteria chooses the latest.',
    'fresh-check-aggregation': 'Three boolean inspection checks; score counts false checks, while yes/no asks whether at least two checks are true. Both modes share this family root.',
    'fresh-kit-coverage': 'Set containment determines kit eligibility; base minimizes extras, criteria minimizes mass among eligible kits.',
    'fresh-timestamp-ranking': 'Three distinct integer timestamps; base ranks checkpoint A and criteria ranks checkpoint B.',
    'fresh-bounded-reachability': 'Four nodes and three directed edges; decide reachability within one or two edges, then apply the opposite criterion.',
}
INSTRUCTIONS = {
    'interval_base': 'A booking occupies the half-open interval [start, end). A window is free when it does not overlap the booking; touching an endpoint is free. Choose the free window that finishes earliest.',
    'interval_criteria': 'A booking occupies the half-open interval [start, end). A window is free when it does not overlap the booking; touching an endpoint is free. Choose the free window that finishes latest.',
    'aggregation_score_base': 'Count the inspection checks whose value is false, then select the level with that count.',
    'aggregation_score_criteria': 'Count the inspection checks whose value is true, then select the level with that count.',
    'aggregation_yes_base': 'Is the number of true inspection checks at least two?',
    'aggregation_yes_criteria': 'Is the number of true inspection checks fewer than two?',
    'kit_base': 'Each kit has an item set and a mass in mass units. A kit is eligible only when its item set contains every required item. An extra item is in the kit but not in the required set. Among eligible kits, choose the kit with the fewest extra items.',
    'kit_criteria': 'Each kit has an item set and a mass in mass units. A kit is eligible only when its item set contains every required item. An extra item is in the kit but not in the required set. Among eligible kits, choose the eligible kit with the lowest mass.',
    'timestamp_base': 'Rank the timestamps from earliest to latest. Select the rank of checkpoint A.',
    'timestamp_criteria': 'Rank the timestamps from earliest to latest. Select the rank of checkpoint B.',
    'reach_base': 'Is there a directed path from start to end that uses one or two edges?',
    'reach_criteria': 'Is there no directed path from start to end that uses one or two edges?',
}
SCORE_VALUES = (-5, -0.5, 4, 19)
SCORE_NAMES = ('earliest', 'middle', 'latest')
NODE_NAMES = ('n0', 'n1', 'n2', 'n3')


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def option_id(family, mode, meaning):
    return 'answer-' + sha(f'{family}\0{mode}\0{meaning}')[:20]


def labels(family, mode, meanings):
    return {meaning: option_id(family, mode, meaning) for meaning in meanings}


def make_case(case_id, family, split, source, state, question, gold, diagnostic=None):
    if question['type'] == 'yes_no':
        all_labels = ('no', 'yes')
    elif question['type'] == 'choice':
        all_labels = [item['id'] for item in question['options']]
    else:
        all_labels = [item['id'] for item in question['levels']]
    case = {'id': case_id, 'family': family, 'split': split, 'source': source,
            'request': {'version': 1, 'state': state,
                        'questions': {'decision': question}},
            'targets': {'decision': {label: float(label == gold) for label in all_labels}}}
    if diagnostic:
        kind, base_id = diagnostic
        case['diagnostic'] = {'kind': kind, 'base_case_id': base_id, 'question_id': 'decision'}
    return case


def interval_winners(booked, windows):
    """Return free-window names ordered by earliest and latest end."""
    free = [name for name, interval in windows.items()
            if not (interval['start'] < booked['end'] and booked['start'] < interval['end'])]
    if len(free) != 2 or len({windows[name]['end'] for name in free}) != 2:
        raise ValueError('interval fixture must have two uniquely ordered free windows')
    return min(free, key=lambda name: windows[name]['end']), max(
        free, key=lambda name: windows[name]['end'])


def false_count(state):
    checks = state['checks']
    if len(checks) != 3 or any(type(value) is not bool for value in checks.values()):
        raise ValueError('expected exactly three boolean checks')
    return sum(not value for value in checks.values())


def true_count(state):
    return 3 - false_count(state)


def kit_winners(required, kits):
    wanted = set(required)
    eligible = [name for name, kit in kits.items() if wanted <= set(kit['items'])]
    if len(eligible) != 2:
        raise ValueError('expected exactly two kits that cover all required items')
    extras = {name: len(set(kits[name]['items']) - wanted) for name in eligible}
    base = min(eligible, key=lambda name: extras[name])
    criteria = min(eligible, key=lambda name: kits[name]['mass'])
    if base == criteria:
        raise ValueError('kit criteria must have distinct unique winners')
    return base, criteria


def timestamp_winners(state):
    values = state['timestamps']
    if len(values) != 3 or len(set(values.values())) != 3:
        raise ValueError('timestamps must be three distinct values')
    order = sorted(values, key=values.__getitem__)
    return order.index('checkpoint A'), order.index('checkpoint B')


def reachable_within_two(nodes, edges, start, end):
    if start == end:
        return False
    adjacency = {node: [] for node in nodes}
    for left, right in edges:
        if left == right or left not in adjacency or right not in adjacency:
            raise ValueError('invalid directed edge')
        adjacency[left].append(right)
    frontier = [start]
    for _ in range(2):
        frontier = [target for node in frontier for target in adjacency[node]]
        if end in frontier:
            return True
    return False


def levels(family, meaning_to_value):
    return [{'id': option_id(family, 'score', name), 'description': name.title() + ' rank',
             'value': meaning_to_value[name]} for name in SCORE_NAMES]


def _interval_cases(source):
    family, cases = 'fresh-interval-scheduling', []
    option_ids = labels(family, 'choice', ('North window', 'East window', 'West window'))
    for i in range(24):
        offset = i * 100
        booked = {'start': offset + 10, 'end': offset + 20}
        role_names = ('North window', 'East window', 'West window')
        rotation = i % 3
        assigned = {('early', 'late', 'overlap')[(j - rotation) % 3]: role_names[j]
                    for j in range(3)}
        windows = {
            assigned['early']: {'start': offset, 'end': offset + (10 if i % 2 == 0 else 9)},
            assigned['late']: {'start': offset + 21, 'end': offset + 30},
            assigned['overlap']: {'start': offset + 19, 'end': offset + 25},
        }
        early, late = interval_winners(booked, windows)
        state = {'booked': booked, 'windows': windows}
        order = [None] * 3
        order[i % 3] = early
        order[(i + 1) % 3] = late
        order[next(pos for pos, value in enumerate(order) if value is None)] = next(
            name for name in role_names if name not in (early, late))
        question = {'type': 'choice', 'instructions': INSTRUCTIONS['interval_base'],
                    'options': [{'id': option_ids[name], 'description':
                                 f'Use the {name} listed in the state.'} for name in order]}
        base_id = f'fresh-cal-interval-{i:02}-base'
        cases.append(make_case(base_id, family, 'calibration', source, state, question,
                               option_ids[early]))
        order_variant = dict(question, options=list(reversed(question['options'])))
        cases.append(make_case(f'fresh-cal-interval-{i:02}-order', family, 'calibration',
                               source, state, order_variant, option_ids[early],
                               ('option_order', base_id)))
        changed = dict(question, instructions=INSTRUCTIONS['interval_criteria'])
        cases.append(make_case(f'fresh-cal-interval-{i:02}-criteria', family, 'calibration',
                               source, state, changed, option_ids[late],
                               ('changed_criteria', base_id)))
    return cases


def _check_patterns():
    patterns = []
    patterns.extend([(False, False, False)] * 6)
    for pattern in ((True, False, False), (False, True, False), (False, False, True)):
        patterns.extend([pattern] * 2)
    for pattern in ((True, True, False), (True, False, True), (False, True, True)):
        patterns.extend([pattern] * 2)
    patterns.extend([(True, True, True)] * 6)
    return patterns


def _aggregation_cases(source):
    family, cases = 'fresh-check-aggregation', []
    score_labels = {count: option_id(family, 'score', str(count)) for count in range(4)}
    score_levels = [{'id': score_labels[count], 'description': f'A count of {count}',
                     'value': SCORE_VALUES[count]} for count in range(4)]
    for i, pattern in enumerate(_check_patterns()):
        state = {'checks': {f'inspection {n + 1}': value for n, value in enumerate(pattern)}}
        false_n = false_count(state)
        true_n = true_count(state)
        score_q = {'type': 'score', 'instructions': INSTRUCTIONS['aggregation_score_base'],
                   'levels': score_levels}
        base_id = f'fresh-cal-aggregation-score-{i:02}-base'
        cases.append(make_case(base_id, family, 'calibration', source, state, score_q,
                               score_labels[false_n]))
        changed_q = {'type': 'score', 'instructions': INSTRUCTIONS['aggregation_score_criteria'],
                     'levels': score_levels}
        cases.append(make_case(f'fresh-cal-aggregation-score-{i:02}-criteria', family,
                               'calibration', source, state, changed_q, score_labels[true_n],
                               ('changed_criteria', base_id)))
        yn_id = f'fresh-cal-aggregation-yes-{i:02}-base'
        yn_q = {'type': 'yes_no', 'instructions': INSTRUCTIONS['aggregation_yes_base']}
        base = 'yes' if true_n >= 2 else 'no'
        cases.append(make_case(yn_id, family, 'calibration', source, state, yn_q, base))
        changed_yn = {'type': 'yes_no', 'instructions': INSTRUCTIONS['aggregation_yes_criteria']}
        cases.append(make_case(f'fresh-cal-aggregation-yes-{i:02}-criteria', family,
                               'calibration', source, state, changed_yn,
                               'yes' if base == 'no' else 'no', ('changed_criteria', yn_id)))
    return cases


def _kit_cases(source):
    family, cases = 'fresh-kit-coverage', []
    items = tuple('plain item ' + name for name in ('amber', 'birch', 'cedar', 'dune',
                                                    'elm', 'frost', 'grove', 'harbor'))
    pairs = list(combinations(items, 2))
    pairs.sort(key=lambda pair: sha(SEED + '\0kit-pair\0' + '\0'.join(pair)))
    selected = pairs[:24]
    meanings = ('North kit', 'East kit', 'West kit')
    ids = labels(family, 'choice', meanings)
    for i, required_pair in enumerate(selected):
        required = list(required_pair)
        extra = next(item for item in items if item not in required)
        # Rotate the semantic kit roles across names; all names stay ordinary state data.
        rotation = i % 3
        names = meanings[rotation:] + meanings[:rotation]
        kits = {names[0]: {'items': list(required), 'mass': 90 + i},
                names[1]: {'items': [*required, extra], 'mass': 40 + i},
                names[2]: {'items': [required[0]], 'mass': 5 + i}}
        base_winner, criteria_winner = kit_winners(required, kits)
        state = {'required_items': required, 'kits': kits}
        order = [None] * 3
        order[i % 3] = base_winner
        order[(i + 1) % 3] = criteria_winner
        order[next(pos for pos, value in enumerate(order) if value is None)] = next(
            name for name in kits if name not in (base_winner, criteria_winner))
        question = {'type': 'choice', 'instructions': INSTRUCTIONS['kit_base'],
                    'options': [{'id': ids[name], 'description':
                                 f'Choose the {name} described in the state.'} for name in order]}
        base_id = f'fresh-test-kit-{i:02}-base'
        cases.append(make_case(base_id, family, 'test', source, state, question, ids[base_winner]))
        cases.append(make_case(f'fresh-test-kit-{i:02}-order', family, 'test', source,
                               state, dict(question, options=list(reversed(question['options']))),
                               ids[base_winner], ('option_order', base_id)))
        cases.append(make_case(f'fresh-test-kit-{i:02}-criteria', family, 'test', source,
                               state, dict(question, instructions=INSTRUCTIONS['kit_criteria']),
                               ids[criteria_winner], ('changed_criteria', base_id)))
    return cases


def _timestamp_cases(source):
    family, cases = 'fresh-timestamp-ranking', []
    ids = {rank: option_id(family, 'score', rank) for rank in SCORE_NAMES}
    timestamp_values = (-7, -1.5, 9)
    score_levels = [{'id': ids[rank], 'description': rank.title() + ' timestamp',
                     'value': value} for rank, value in zip(SCORE_NAMES, timestamp_values)]
    for permutation_index, order in enumerate(permutations(('checkpoint A', 'checkpoint B', 'checkpoint C'))):
        for repeat in range(4):
            gap = 2 + repeat
            base = -40 + repeat * 100
            timestamps = {name: base + position * gap for position, name in enumerate(order)}
            state = {'timestamps': timestamps, 'unit': 'seconds'}
            first, second = timestamp_winners(state)
            base_id = f'fresh-test-time-{permutation_index:02}-{repeat}-base'
            q = {'type': 'score', 'instructions': INSTRUCTIONS['timestamp_base'],
                 'levels': score_levels}
            cases.append(make_case(base_id, family, 'test', source, state, q, ids[SCORE_NAMES[first]]))
            q2 = {'type': 'score', 'instructions': INSTRUCTIONS['timestamp_criteria'],
                  'levels': score_levels}
            cases.append(make_case(f'fresh-test-time-{permutation_index:02}-{repeat}-criteria',
                                   family, 'test', source, state, q2, ids[SCORE_NAMES[second]],
                                   ('changed_criteria', base_id)))
    return cases


def _reachability_cases(source):
    family, cases = 'fresh-bounded-reachability', []
    possible = tuple((left, right) for left in NODE_NAMES for right in NODE_NAMES if left != right)
    graphs = []
    for edges in combinations(possible, 3):
        reachable = reachable_within_two(NODE_NAMES, edges, 'n0', 'n3')
        canonical = ';'.join(f'{a}>{b}' for a, b in sorted(edges))
        graphs.append((sha(SEED + '\0graph\0' + canonical), canonical, edges, reachable))
    cases_by_class = {True: [], False: []}
    for item in sorted(graphs):
        cases_by_class[item[3]].append(item)
    selected = sorted(cases_by_class[True], key=lambda x: x[0])[:12] + \
               sorted(cases_by_class[False], key=lambda x: x[0])[:12]
    selected.sort(key=lambda x: sha(SEED + '\0selected\0' + x[1]))
    aliases = (('start node', 'birch node', 'cedar node', 'end node'),
               ('origin node', 'dune node', 'elm node', 'destination node'),
               ('alpha node', 'frost node', 'grove node', 'omega node'))
    for i, (_, canonical, edges, reachable) in enumerate(selected):
        names = aliases[i % len(aliases)]
        mapping = dict(zip(NODE_NAMES, names))
        mapped_edges = [[mapping[a], mapping[b]] for a, b in sorted(edges)]
        state = {'nodes': list(names), 'start': names[0], 'end': names[-1], 'edges': mapped_edges}
        base_id = f'fresh-test-reach-{i:02}-base'
        q = {'type': 'yes_no', 'instructions': INSTRUCTIONS['reach_base']}
        cases.append(make_case(base_id, family, 'test', source, state, q,
                               'yes' if reachable else 'no'))
        q2 = {'type': 'yes_no', 'instructions': INSTRUCTIONS['reach_criteria']}
        cases.append(make_case(f'fresh-test-reach-{i:02}-criteria', family, 'test', source,
                               state, q2, 'no' if reachable else 'yes',
                               ('changed_criteria', base_id)))
    return cases


def canonical_jsonl(cases):
    return b''.join((json.dumps(case, ensure_ascii=False, sort_keys=True,
                                separators=(',', ':'), allow_nan=False) + '\n').encode()
                    for case in cases)


def generate():
    source_path = Path(__file__)
    source = {'kind': 'synthetic', 'dataset': DATASET,
              'revision': hashlib.sha256(source_path.read_bytes()).hexdigest(),
              'license': 'Apache-2.0', 'url': 'local:tools/build_fresh_synthetic_pool.py'}
    cases = (_interval_cases(source) + _aggregation_cases(source) + _kit_cases(source) +
             _timestamp_cases(source) + _reachability_cases(source))
    cases.sort(key=lambda case: (SPLITS.index(case['split']), case['family'], case['id']))
    require_unique = [case['id'] for case in cases]
    if len(require_unique) != len(set(require_unique)):
        raise ValueError('duplicate case ID')
    case_bytes = canonical_jsonl(cases)
    target_counts = Counter()
    diagnostics = Counter()
    for case in cases:
        target_counts[(case['split'], case['request']['questions']['decision']['type'])] += 1
        if 'diagnostic' in case:
            diagnostics[(case['split'], case['diagnostic']['kind'])] += 1
    manifest = {
        'format': 'tack-fresh-synthetic-pool-provenance-v1',
        'generator_sha256': source['revision'], 'seed': SEED,
        'source': source, 'family_definitions': FAMILIES, 'instructions': INSTRUCTIONS,
        'fixed_parameters': {'calibration_interval_cases': 24,
            'calibration_check_truth_patterns': {'000': 6, '100': 2, '010': 2, '001': 2,
                '110': 2, '101': 2, '011': 2, '111': 6},
            'calibration_score_values': list(SCORE_VALUES),
            'test_required_item_count': 2, 'test_item_universe_size': 8,
            'test_timestamp_values': [-7, -1.5, 9], 'test_timestamp_permutations': 6,
            'test_timestamp_repeats_per_permutation': 4,
            'test_reachability_graph_space': 220,
            'test_reachability_selected_per_class': 12},
        'oracle': {'identity': 'fresh-synthetic-oracles-v1',
                   'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'algorithms': ['half-open interval overlap; min/max eligible end',
                       'count true/false checks', 'set containment then extra-count/mass minima',
                       'sort three distinct timestamps', 'bounded directed BFS depth two']},
        'counts': {'total': len(cases), 'calibration': sum(c['split'] == 'calibration' for c in cases),
                   'test': sum(c['split'] == 'test' for c in cases),
                   'by_split_mode': {f'{split}/{mode}': target_counts[(split, mode)]
                                     for split, mode in sorted(target_counts)},
                   'diagnostics': {f'{split}/{kind}': diagnostics[(split, kind)]
                                   for split, kind in sorted(diagnostics)},
                   'target_distribution': _target_summary(cases)},
        'ancestry': {'fresh-check-aggregation':
                     'Calibration score and yes/no cases share one family root and eight repeated truth patterns; rows are correlated.',
                     'input_primitive_sharing':
                     'Shared primitives, deterministic variants, and repeated states do not prove independence.'},
        'limitations': ['No pool admission claim.', 'No statistical reliability claim.',
                        'No model selection or final test scoring.'],
        'case_jsonl_sha256': hashlib.sha256(case_bytes).hexdigest(),
    }
    return cases, manifest


def _target_summary(cases):
    summary = {}
    for case in cases:
        mode = case['request']['questions']['decision']['type']
        key = case['split'] + '/' + mode
        counts = summary.setdefault(key, Counter())
        target = next(label for label, value in case['targets']['decision'].items() if value == 1.0)
        counts[target] += 1
    return {key: dict(sorted(counts.items())) for key, counts in sorted(summary.items())}


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        cases, manifest = generate()
        counts = manifest['counts']
        print(json.dumps({'case_count': counts['total'],
                          'split_counts': {'calibration': counts['calibration'], 'test': counts['test']},
                          'mode_counts': counts['by_split_mode'],
                          'diagnostic_counts': counts['diagnostics'],
                          'canonical_jsonl_sha256': manifest['case_jsonl_sha256']},
                         sort_keys=True, separators=(',', ':')))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print('fresh synthetic pool failed: ' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

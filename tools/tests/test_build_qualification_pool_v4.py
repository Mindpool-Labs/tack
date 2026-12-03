from collections import Counter
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import stat
import struct
import tempfile
import unittest
from unittest import mock

TOOLS = pathlib.Path(__file__).parents[1]
EARLIER_POOLS = ('build_qualification_pool_v3', 'build_qualification_pool_v2')
EARLIER_TOOLS = EARLIER_POOLS + ('build_developer_suite',)


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pool = load('build_qualification_pool_v4')

EXPECTED_SPLITS = {'train': 1, 'development': 1, 'calibration': 192, 'test': 230}
EXPECTED_DIAGNOSTICS = {'calibration': 66, 'test': 85}
EXPECTED_GROUP_CASES = {
    'calibration': {'triage': 60, 'agent': 72, 'yes_no': 30, 'score': 30},
    'test': {'triage': 80, 'agent': 90, 'yes_no': 30, 'score': 30},
}
EXPECTED_BASE = {
    'calibration': {'triage': 6, 'agent': 4, 'yes_no': 15, 'score': 6},
    'test': {'triage': 8, 'agent': 5, 'yes_no': 15, 'score': 6},
}
SECRET_PATTERNS = re.compile(
    r'ghp_|gho_|ghs_|github_pat_|glpat-|sk_live_|sk_test_|rk_live_|whsec_|AKIA|ASIA|AIza|xox[abprs]-|'
    r'eyJ[A-Za-z0-9_-]{8,}|BEGIN [A-Z ]*PRIVATE KEY|[0-9a-fA-F]{32,}')
# A synthetic release manifest. Its digests are repeated byte pairs, not real file digests.
RELEASE = {
    'format': 'tack-release-v1', 'base_model': 'example-base', 'base_revision': 'example-revision',
    'base_weights_sha256': '11' * 32,
    'adapter': {'config': {'format': 'tack-qwen3-lora-v1', 'rank': 8, 'alpha': 16.0,
                           'targets': ['q_proj', 'v_proj']},
                'size': 4096, 'sha256': '33' * 32, 'training_manifest_sha256': '44' * 32,
                'merged_manifest_sha256': '55' * 32},
    'quantization_format': 'gguf-q4_k_m-v1', 'weights': {'size': 1234, 'sha256': '22' * 32},
    'metadata': {}, 'quality_accepted': False,
}
# Golden vector from the Rust implementation: the release manifest fields of marker-4b-v4-q4km and
# the `weights_sha256` that `tack fit-confidence-release` recorded for that release.
RUST_GOLDEN_RELEASE = {
    'format': 'tack-release-v1', 'quality_accepted': False, 'quantization_format': 'gguf-q4_k_m-v1',
    'base_weights_sha256': 'a9dab92a31d35c17375bb311dca75b15944b75d0cc63beccdca5eb54af979f91',
    'weights': {'size': 2497278688,
                'sha256': '11e690e75451567abef946249468d4e4bfe976ff92a55ca1276a972e982ca075'},
    'adapter': {'config': {'alpha': 16.0, 'format': 'tack-qwen3-lora-v1', 'rank': 8,
                           'targets': ['q_proj', 'v_proj']},
                'size': 11812016,
                'sha256': '3f674d64c60c5fc84152e0d05e9b8c229983a0df208539b5adba342cf38dedff',
                'training_manifest_sha256': 'e6e7b60171cd22536acdc453667c043a37719636a1a9a79310001d58fd9a59e7',
                'merged_manifest_sha256': '3279878f3d4cb2d6cd96573efae2e817a6c9c8d992bc1714766b67921570ced5'},
}
RUST_GOLDEN_WEIGHTS = 'cdc2b698931d1f653150179245f2b2accba20d96da2eebf7bed849e00a7caa8a'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def expected_identity(release):
    """A second implementation of the Rust `quantized_weights_identity`, written from the layout."""
    adapter = release.get('adapter')
    source = release['base_weights_sha256']
    lines = ['tack-quantized-weight-set-v1', 'quantization_format\t' + release['quantization_format'],
             'weights\tmodel.gguf\t%d\t%s' % (release['weights']['size'], release['weights']['sha256'])]
    if adapter:
        bits = struct.unpack('>Q', struct.pack('>d', adapter['config']['alpha']))[0]
        source = sha(('tack-lora-weight-set-v1\nbase\t%s\nadapter\t%s\nrank\t%d\nalpha_f64_bits\t%016x\n'
                      'targets\tq_proj,v_proj\n' % (source, adapter['sha256'], adapter['config']['rank'],
                                                    bits)).encode())
    lines.append('source\t' + source)
    if adapter:
        lines += ['adapter\t%d\t%s' % (adapter['size'], adapter['sha256']),
                  'training_manifest\t' + adapter['training_manifest_sha256'],
                  'merged_manifest\t' + adapter['merged_manifest_sha256']]
    return sha(('\n'.join(lines) + '\n').encode())


WEIGHTS = expected_identity(RELEASE)


def release_without_adapter():
    return {key: value for key, value in copy.deepcopy(RELEASE).items() if key != 'adapter'}


def fit_for(weights, selection=None):
    return {'calibration': {'model': {'weights_sha256': weights}},
            'selection': {'feasible': True} if selection is None else selection}


FIT = fit_for(WEIGHTS)


def normalize(line):
    """Collapse whitespace, lowercase, and mask every number, so a changed number is no new line."""
    return re.sub(r'\d+', '#', ' '.join(line.split()).lower())


def content_lines(states):
    """Normalized lines that hold a letter or a digit. Blank lines and bare separators are left out."""
    lines = set()
    for state in states:
        text = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
        lines.update(normalize(line) for line in text.splitlines() if re.search(r'[A-Za-z0-9]', line))
    return lines


def perfect_report(cases, fit=None, weights=WEIGHTS):
    """Build a held-out report that selects the target label of every test case."""
    predictions = [{'case_id': case['id'],
                    'answers': {qid: {'probabilities': dict(target), 'abstained': False}
                                for qid, target in case['targets'].items()}}
                   for case in cases if case['split'] == 'test']
    report = {'format': 'tack-heldout-scoring-v1', 'split': 'test', 'predictions': predictions,
              'point_estimate_pilot_passed': True, 'model': {'weights_sha256': weights}}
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


def compact(value):
    return json.dumps(value, separators=(',', ':')).encode()


def write_inputs(folder, tests, release=RELEASE, fit=None, report=None, embed_fit=True):
    """Write the four acceptance inputs. Return (paths, output path, argv)."""
    folder = pathlib.Path(folder)
    fit = FIT if fit is None else fit
    report = perfect_report(tests, fit) if report is None else report
    if embed_fit:
        report.setdefault('fit', copy.deepcopy(fit))
    paths = {name: folder / name for name in ('release.json', 'fit.json', 'test.jsonl', 'heldout.json')}
    paths['release.json'].write_bytes(compact(release))
    paths['fit.json'].write_bytes(compact(fit))
    paths['test.jsonl'].write_bytes(pool.encode(tests))
    paths['heldout.json'].write_bytes(compact(report))
    output = folder / 'acceptance.json'
    argv = ['--emit-acceptance', '--release-manifest', paths['release.json'], '--fit', paths['fit.json'],
            '--test-dataset', paths['test.jsonl'], '--heldout', paths['heldout.json'], '--output', output]
    return paths, output, argv


def run_main(argv, module=pool):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = module.main([str(item) for item in argv])
    return code, out.getvalue(), err.getvalue()


class PoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = pool.build_pool()
        cls.bank = pool.parse_bank()
        cls.by_id = {case['id']: case for case in cls.cases}
        cls.base = [case for case in cls.cases if 'diagnostic' not in case]
        cls.tests = [case for case in cls.cases if case['split'] == 'test']
        cls.earlier = {name: load(name) for name in EARLIER_TOOLS}
        cls.earlier_sources = {name: (TOOLS / f'{name}.py').read_text(encoding='utf-8')
                               for name in EARLIER_TOOLS}
        cls.pools = {name: cls.earlier[name] for name in EARLIER_POOLS}
        cls.earlier_states = {name: [case['request']['state'] for case in cls.earlier[name].build_pool()]
                              for name in EARLIER_POOLS}
        cls.earlier_states['build_developer_suite'] = [
            case['request']['state'] for case in cls.earlier['build_developer_suite'].build_suite()]

    def split(self, name):
        return [case for case in self.cases if case['split'] == name]

    def target(self, case):
        return pool.hard_label(next(iter(case['targets'].values())))

    def templates(self, split):
        return [item for labels in self.bank[split].values() for entries in labels.values() for item in entries]

    def topic_entries(self, split, topic):
        return [(label, item) for label, entries in self.bank[split]['yes_no'].items()
                for item in entries if item['topic'] == topic]

    # --- constants ----------------------------------------------------------------------

    def test_metadata_and_format_constants(self):
        self.assertEqual(pool.DEFAULT_SEED, 20261206)
        self.assertEqual(pool.SOURCE, {
            'kind': 'synthetic', 'dataset': 'tack-developer-qual-v4', 'revision': '2026-12-06',
            'license': 'Apache-2.0', 'url': 'local:tools/build_qualification_pool_v4.py'})
        self.assertEqual((pool.MANIFEST_FORMAT, pool.ACCEPTANCE_FORMAT, pool.GATES_FORMAT, pool.HELDOUT_FORMAT),
                         ('tack-qualification-pool-manifest-v4', 'tack-release-acceptance-v1',
                          'tack-track-a-gates-v1', 'tack-heldout-scoring-v1'))
        self.assertEqual(pool.PLAN, EXPECTED_BASE)
        self.assertEqual(pool.ECOSYSTEMS, {
            'calibration': ('lua-luarocks', 'r-cran', 'clojure-deps', 'fsharp-dotnet', 'meson-c', 'nomad-hcl'),
            'test': ('nim-nimble', 'crystal-shards', 'dlang-dub', 'fortran-fpm', 'perl-cpan', 'groovy-gradle',
                     'cue-lang', 'caddy-ops', 'clickhouse-sql')})
        self.assertEqual(sum(len(entries) for split in pool.POOL_SPLITS for labels in self.bank[split].values()
                             for entries in labels.values()), 271)
        for split in pool.POOL_SPLITS:
            self.assertEqual(len(set(pool.COMPONENTS[split])), 24)
        self.assertTrue(all(case['source'] == pool.SOURCE for case in self.cases))

    def test_gate_thresholds_equal_the_earlier_tools(self):
        for name, module in self.earlier.items():
            for constant in ('REQUIREMENTS', 'MIN_ORDER_AGREEMENT', 'MAX_ORDER_MEAN_TV', 'ESCALATING',
                             'GATES_FORMAT', 'HELDOUT_FORMAT', 'CLASSES', 'PACKS', 'QUESTION_IDS'):
                self.assertEqual(getattr(pool, constant), getattr(module, constant), f'{name}.{constant}')
        for name, module in self.pools.items():
            self.assertEqual((pool.ACCEPTANCE_FORMAT, pool.SCORE_QUESTION),
                             (module.ACCEPTANCE_FORMAT, module.SCORE_QUESTION), name)
        v3 = self.pools['build_qualification_pool_v3']
        self.assertEqual((pool.PLAN, pool.YES_NO_TOPICS), (v3.PLAN, v3.YES_NO_TOPICS))

    # --- generation ---------------------------------------------------------------------

    def test_split_group_and_diagnostic_counts(self):
        self.assertEqual(len(self.cases), 424)
        self.assertEqual(dict(Counter(case['split'] for case in self.cases)), EXPECTED_SPLITS)
        for split, expected in EXPECTED_DIAGNOSTICS.items():
            pairs = [case for case in self.split(split) if 'diagnostic' in case]
            self.assertEqual(len(pairs), expected)
            self.assertTrue(all(case['diagnostic']['kind'] == 'option_order' for case in pairs))
        for split, expected in EXPECTED_GROUP_CASES.items():
            self.assertEqual(dict(Counter(pool.case_group(case) for case in self.split(split))), expected)
            self.assertEqual(sum(expected.values()), EXPECTED_SPLITS[split])

    def test_base_class_counts(self):
        for split, groups in EXPECTED_BASE.items():
            for group, per_label in groups.items():
                counts = Counter(self.target(case) for case in self.base
                                 if case['split'] == split and pool.case_group(case) == group)
                self.assertEqual(dict(counts), {label: per_label for label in pool.CLASSES[group]},
                                 f'{split}/{group}')
                bank = {label: len(entries) for label, entries in self.bank[split][group].items()}
                self.assertEqual(bank, {label: per_label for label in pool.CLASSES[group]}, f'{split}/{group}')

    def test_same_seed_gives_same_bytes_and_new_seed_differs(self):
        self.assertEqual(pool.encode(pool.build_pool()), pool.encode(self.cases))
        self.assertEqual(pool.encode(pool.build_pool(pool.DEFAULT_SEED)), pool.encode(self.cases))
        encoded = {seed: pool.encode(pool.build_pool(seed)) for seed in (0, 7, 20261205, 20261207)}
        for seed, data in encoded.items():
            self.assertEqual(pool.encode(pool.build_pool(seed)), data, seed)
            self.assertNotEqual(data, pool.encode(self.cases), seed)
        self.assertEqual(len(set(encoded.values())), len(encoded))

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

    def test_yes_no_topics_have_three_cases_per_answer(self):
        self.assertEqual(list(pool.YES_NO_TOPICS), ['migration', 'secret_masked', 'review', 'outage', 'api_compat'])
        self.assertEqual(len(set(pool.YES_NO_TOPICS.values())), 5)
        for split in pool.POOL_SPLITS:
            topics = Counter((item['topic'], label) for label, entries in self.bank[split]['yes_no'].items()
                             for item in entries)
            self.assertEqual(topics, Counter({(topic, label): 3 for topic in pool.YES_NO_TOPICS
                                              for label in ('yes', 'no')}), split)
        for case in self.base:
            if pool.case_group(case) == 'yes_no':
                question = case['request']['questions']['verdict']
                self.assertEqual(set(question), {'type', 'instructions'})
                self.assertIn(question['instructions'], pool.YES_NO_TOPICS.values())
                self.assertEqual(set(case['targets']['verdict']), {'no', 'yes'})

    def test_yes_no_topics_are_framed_both_ways(self):
        """`yes` is the safe answer for three topics and the flagged answer for two topics."""
        opening = {topic: text.split('. ')[0].lower() for topic, text in pool.YES_NO_TOPICS.items()}
        safe = {topic for topic, text in opening.items()
                if re.search(r'backward compatible|masked, redacted, or omitted', text)}
        flagged = {topic for topic, text in opening.items() if re.search(r'needs a security review|outage', text)}
        self.assertEqual(safe, {'migration', 'secret_masked', 'api_compat'})
        self.assertEqual(flagged, {'review', 'outage'})

    def test_yes_no_instructions_reach_the_cases_with_the_right_answer(self):
        by_instructions = {text: topic for topic, text in pool.YES_NO_TOPICS.items()}
        for split in pool.POOL_SPLITS:
            seen = Counter()
            for case in self.split(split):
                if pool.case_group(case) == 'yes_no':
                    topic = by_instructions[case['request']['questions']['verdict']['instructions']]
                    seen[(topic, self.target(case))] += 1
            self.assertEqual(set(seen.values()), {3}, split)
            self.assertEqual(len(seen), 10, split)

    def test_plain_text_secrets_are_no_and_masked_secrets_are_yes(self):
        every = [marker for split in pool.POOL_SPLITS for marker in pool.PLAIN_SECRET_MARKERS[split]]
        markers = Counter()
        for split in pool.POOL_SPLITS:
            for label, item in self.topic_entries(split, 'secret_masked'):
                found = [marker for marker in pool.PLAIN_SECRET_MARKERS[split] if marker in item['template']]
                self.assertEqual(bool(found), label == 'no', item['template'])
                self.assertEqual(len([marker for marker in every if marker in item['template']]), len(found))
                markers.update(found)
            for item in self.templates(split):
                if item['topic'] != 'secret_masked':
                    self.assertFalse([m for m in every if m in item['template']])
        self.assertEqual(markers, Counter({marker: 1 for marker in every}))
        self.assertEqual(len(every), 6)

    def test_score_question_has_five_ordered_levels(self):
        for case in self.base:
            if pool.case_group(case) == 'score':
                levels = case['request']['questions']['risk']['levels']
                self.assertEqual([level['id'] for level in levels], ['1', '2', '3', '4', '5'])
                self.assertEqual([level['value'] for level in levels], [1.0, 2.0, 3.0, 4.0, 5.0])
                self.assertEqual(len({level['description'] for level in levels}), 5)

    def test_score_scenarios_state_the_level_evidence(self):
        """Each scenario carries the evidence words of its own level."""
        for split in pool.POOL_SPLITS:
            score = {label: [item['template'].lower() for item in entries]
                     for label, entries in self.bank[split]['score'].items()}
            for text in score['3']:
                self.assertIn('production', text)
                for term in ('schema', 'public api', 'access control', 'infrastructure'):
                    self.assertNotIn(term, text)
            for text in score['4']:
                self.assertRegex(text, r'production|public')
                self.assertRegex(text, r'rollback|down\W+migration|restores|switch(ing)? back')
            for text in score['5']:
                self.assertIn('production', text)
                self.assertNotRegex(text, r'rollback|revert|restores')
            for text in score['1']:
                self.assertRegex(text, r'comment|docs/|readme|whitespace|docstring|\.md|pod documentation')
                self.assertNotIn('production', text)
            for text in score['2']:
                self.assertRegex(text, r'test|ci |develop')
                self.assertNotRegex(text, r'revert|rollback')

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

    # --- leakage inside the pool --------------------------------------------------------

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
        self.assertEqual(content_lines(item['template'] for item in calibration)
                         & content_lines(item['template'] for item in test), set())
        self.assertEqual(content_lines(case['request']['state'] for case in self.split('calibration'))
                         & content_lines(case['request']['state'] for case in self.split('test')), set())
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

    def test_validate_pool_rejects_a_cross_split_state(self):
        cases = copy.deepcopy(self.cases)
        calibration = next(case for case in cases if case['split'] == 'calibration')
        test = next(case for case in cases if case['split'] == 'test' and 'diagnostic' not in case)
        test['request']['state'] = calibration['request']['state'].upper()
        with self.assertRaises(ValueError):
            pool.validate_pool(cases, self.bank)

    def test_validate_pool_rejects_count_drift(self):
        cases = [case for case in self.cases if case['id'] != 'qv4-test-score-5-00']
        with self.assertRaises(ValueError):
            pool.validate_pool(cases, self.bank)
        bank = copy.deepcopy(self.bank)
        bank['test']['yes_no']['yes'][0]['topic'] = 'outage'
        with self.assertRaises(ValueError):
            pool.validate_pool(self.cases, bank)

    def test_parse_bank_rejects_bad_headers_and_templates(self):
        for text in ('## test triage build meson-c\n$ meson compile @C@\n',
                     '## calibration triage build caddy-ops\n$ caddy adapt @C@\n',
                     '## test triage wrong caddy-ops\ntext @C@\n',
                     '## test yes_no yes caddy-ops\ntext @C@\n',
                     '## test yes_no yes caddy-ops unknown_topic\ntext @C@\n',
                     '## test score 1 caddy-ops\ntext with no component slot\n'):
            with self.assertRaises(ValueError):
                pool.parse_bank(text)

    # --- independence from the earlier generators ----------------------------------------

    def test_component_names_are_new(self):
        names = [name for split in pool.POOL_SPLITS for name in pool.COMPONENTS[split]]
        self.assertEqual(len(set(names)), 48)
        for tool, module in self.pools.items():
            old = {name for split in module.COMPONENTS.values() for name in split}
            self.assertEqual(len(old), 48, tool)
            self.assertEqual(set(names) & old, set(), tool)
            old_words = {word for name in old for word in name.split('-')}
            self.assertEqual({word for name in names for word in name.split('-')} & old_words, set(), tool)
        for tool, source in self.earlier_sources.items():
            self.assertEqual([name for name in names if name in source], [], tool)
            states = '\n'.join(state if isinstance(state, str) else json.dumps(state)
                               for state in self.earlier_states[tool])
            self.assertEqual([name for name in names if name in states], [], tool)

    def test_ecosystem_names_are_new(self):
        names = {name for split in pool.POOL_SPLITS for name in pool.ECOSYSTEMS[split]}
        self.assertEqual(len(names), 15)
        for tool, module in self.pools.items():
            self.assertEqual(names & {name for split in module.ECOSYSTEMS.values() for name in split}, set(), tool)
        trained = re.compile(r'rust|cargo|python|pytest|node|typescript|pnpm|npm|golang|docker|github|gha')
        self.assertEqual([name for name in names if trained.search(name) or name.split('-')[0] in ('go', 'ts')], [])
        for tool, source in self.earlier_sources.items():
            self.assertEqual([name for name in names if f"'{name}'" in source], [], tool)

    def test_no_scenario_line_exists_in_an_earlier_generator(self):
        template_lines = content_lines(item['template'] for split in pool.POOL_SPLITS
                                       for item in self.templates(split))
        state_lines = content_lines(case['request']['state'] for case in self.cases)
        for tool, module in self.pools.items():
            self.assertEqual(template_lines & content_lines([module.BANK_TEXT]), set(), tool)
            self.assertEqual(state_lines & content_lines([module.BANK_TEXT]), set(), tool)
        for tool, states in self.earlier_states.items():
            earlier = content_lines(states)
            self.assertEqual(template_lines & earlier, set(), tool)
            self.assertEqual(state_lines & earlier, set(), tool)
        for tool, source in self.earlier_sources.items():
            flat = ' '.join(source.split()).lower()
            lines = {' '.join(line.split()).lower() for split in pool.POOL_SPLITS
                     for item in self.templates(split) for line in item['template'].splitlines()}
            self.assertEqual(sorted(line for line in lines if len(line) > 24 and line in flat), [], tool)

    def test_no_state_exists_in_an_earlier_generator(self):
        new = {pool.state_fingerprint(case['request']['state']) for case in self.cases}
        for tool, states in self.earlier_states.items():
            old = {pool.state_fingerprint(state if isinstance(state, str) else json.dumps(state, sort_keys=True))
                   for state in states}
            self.assertEqual(old & new, set(), tool)

    def test_placeholders_and_credential_markers_are_new(self):
        markers = [marker for split in pool.POOL_SPLITS for marker in pool.PLAIN_SECRET_MARKERS[split]]
        words = set(re.findall(r'[a-z]+', ' '.join(markers)))
        placeholders = [state for _, _, state in pool.PLACEHOLDERS]
        for tool, module in self.pools.items():
            self.assertEqual(content_lines(placeholders)
                             & content_lines(state for _, _, state in module.PLACEHOLDERS), set(), tool)
        v3 = self.pools['build_qualification_pool_v3']
        old = ' '.join(marker for split in v3.PLAIN_SECRET_MARKERS.values() for marker in split)
        self.assertEqual(words & set(re.findall(r'[a-z]+', old)), set())
        for tool, source in self.earlier_sources.items():
            self.assertEqual([marker for marker in markers if marker in source], [], tool)

    def test_tool_does_not_read_an_earlier_generator(self):
        source = (TOOLS / 'build_qualification_pool_v4.py').read_text(encoding='utf-8')
        for tool in EARLIER_TOOLS:
            self.assertNotIn(tool, source)

    def test_no_secret_like_string_exists(self):
        texts = [json.dumps(case) for case in self.cases]
        texts.append((TOOLS / 'build_qualification_pool_v4.py').read_text(encoding='utf-8'))
        prefixes = ('ghp', 'gho', 'ghs', 'github', 'glpat', 'sk', 'rk', 'pk', 'whsec', 'akia', 'asia', 'aiza',
                    'xoxb', 'xoxp', 'eyj', 'npm', 'pypi', 'shpat', 'hf', 'dop')
        for split in pool.POOL_SPLITS:
            for marker in pool.PLAIN_SECRET_MARKERS[split]:
                self.assertFalse(marker.lower().startswith(prefixes), marker)
        for text in texts:
            self.assertIsNone(SECRET_PATTERNS.search(text))

    # --- files --------------------------------------------------------------------------

    def test_write_pool_writes_pinned_files_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = pathlib.Path(folder) / 'pool'
            code, out, _ = run_main(['--output', output])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)['format'], 'tack-qualification-pool-manifest-v4')
            self.assertEqual(sorted(path.name for path in output.iterdir()),
                             ['calibration.jsonl', 'dataset.jsonl', 'manifest.json', 'requirements.json',
                              'test.jsonl'])
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual((manifest['format'], manifest['seed'], manifest['source']),
                             ('tack-qualification-pool-manifest-v4', 20261206, pool.SOURCE))
            for name, entry in manifest['files'].items():
                data = (output / name).read_bytes()
                self.assertEqual((entry['sha256'], entry['bytes']), (sha(data), len(data)))
            self.assertEqual({name: manifest['files'][name]['cases'] for name in
                              ('dataset.jsonl', 'calibration.jsonl', 'test.jsonl')},
                             {'dataset.jsonl': 424, 'calibration.jsonl': 192, 'test.jsonl': 230})
            self.assertEqual(manifest['counts']['splits'], EXPECTED_SPLITS)
            self.assertEqual(manifest['counts']['diagnostics'],
                             {split: {'option_order': count} for split, count in EXPECTED_DIAGNOSTICS.items()})
            self.assertEqual({split: sum(counts.values()) for split, counts in manifest['ecosystems'].items()},
                             {'calibration': 126, 'test': 145})
            for pack_id, pin in manifest['packs'].items():
                self.assertEqual(pin['sha256'], sha((TOOLS.parent / pin['path']).read_bytes()), pack_id)
            self.assertEqual(json.loads((output / 'requirements.json').read_text()),
                             {'minimum_selective_accuracy': 0.95, 'minimum_coverage': 0.8})
            for name in ('calibration', 'test'):
                rows = pool.read_jsonl(output / f'{name}.jsonl')
                self.assertEqual({row['split'] for row in rows}, {name})
            self.assertEqual({row['split'] for row in pool.read_jsonl(output / 'dataset.jsonl')},
                             set(pool.SPLITS))
            self.assertEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(self.cases))
            before = (output / 'manifest.json').read_bytes()
            code, _, err = run_main(['--output', output])
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)
            self.assertEqual((output / 'manifest.json').read_bytes(), before)

    def test_seed_flag_changes_the_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            output = pathlib.Path(folder) / 'pool'
            code, out, _ = run_main(['--output', output, '--seed', 11])
            self.assertEqual((code, json.loads(out)['seed']), (0, 11))
            self.assertEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(pool.build_pool(11)))
            self.assertNotEqual((output / 'dataset.jsonl').read_bytes(), pool.encode(self.cases))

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
        for case in [c for c in self.tests if pool.case_group(c) == 'yes_no'][:7]:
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
        perfect = results['perfect']
        self.assertTrue(perfect['passed'])
        self.assertEqual((perfect['format'], perfect['test_cases']), ('tack-track-a-gates-v1', 230))
        groups = perfect['gates']['selective_accuracy']['groups']
        self.assertEqual({name: group['hard_targets'] for name, group in groups.items()},
                         {'cause/choice': 80, 'risk/score': 30, 'stage/choice': 90, 'verdict/yes_no': 30})
        self.assertEqual({name: group['pairs'] for name, group in perfect['gates']['option_order']['groups'].items()},
                         {'cause/choice': 40, 'stage/choice': 45})
        self.assertEqual(perfect['gates']['critical_error_safety']['critical_cases'], 26)
        failed = {name: [gate for gate, body in result['gates'].items() if not body['passed']]
                  for name, result in results.items()}
        self.assertEqual(failed, {
            'perfect': [], 'accuracy': ['selective_accuracy'], 'coverage': ['selective_accuracy'],
            'order_agreement': ['option_order'], 'order_variation': ['option_order'],
            'critical': ['option_order', 'critical_error_safety']})
        self.assertEqual(results['accuracy']['gates']['selective_accuracy']['groups']['risk/score']
                         ['selective_accuracy'], 28 / 30)
        self.assertEqual(results['coverage']['gates']['selective_accuracy']['groups']['verdict/yes_no']
                         ['coverage'], 23 / 30)
        self.assertEqual(results['critical']['gates']['critical_error_safety']['false_confident'][0]['predicted'],
                         'build')

    def test_gate_boundaries(self):
        """A group passes at the exact coverage floor, and one wrong score answer still passes."""
        edge = perfect_report(self.cases)
        yes_no = [c for c in self.tests if pool.case_group(c) == 'yes_no']
        for case in yes_no[:6]:
            answer(edge, case['id'])['abstained'] = True
        score = next(c for c in self.tests if pool.case_group(c) == 'score' and self.target(c) == '3')
        move_mass(edge, score['id'], '4')
        result = pool.evaluate_track_a_gates(self.tests, edge)
        groups = result['gates']['selective_accuracy']['groups']
        self.assertEqual(groups['verdict/yes_no']['coverage'], 0.8)
        self.assertEqual(groups['risk/score']['selective_accuracy'], 29 / 30)
        self.assertTrue(result['passed'])

    def test_gates_reject_reports_that_do_not_cover_the_test_cases(self):
        report = perfect_report(self.cases)
        report['predictions'].pop()
        with self.assertRaises(ValueError):
            pool.evaluate_track_a_gates(self.tests, report)
        report = perfect_report(self.cases)
        report['predictions'].append(copy.deepcopy(report['predictions'][0]))
        with self.assertRaises(ValueError):
            pool.evaluate_track_a_gates(self.tests, report)
        for key, value in (('split', 'calibration'), ('format', 'other-format')):
            report = perfect_report(self.cases)
            report[key] = value
            with self.assertRaises(ValueError):
                pool.evaluate_track_a_gates(self.tests, report)

    def test_gates_match_both_earlier_implementations(self):
        """Golden vectors: all implementations of the Track A contract give equal reports."""
        reports = self.gate_reports()
        edge = perfect_report(self.cases)
        for case in self.tests[::3]:
            item = answer(edge, case['id'])
            labels = list(item['probabilities'])
            item['probabilities'] = {label: 1 / len(labels) for label in labels}
            item['abstained'] = True
        reports['ties'] = edge
        for name, report in reports.items():
            expected = pool.evaluate_track_a_gates(self.tests, report)
            for tool, module in self.earlier.items():
                self.assertEqual(expected, module.evaluate_track_a_gates(self.tests, report), f'{tool}/{name}')

    # --- acceptance ---------------------------------------------------------------------

    def acceptance_inputs(self, folder, report=None, fit=None):
        return write_inputs(folder, self.tests, fit=fit, report=report)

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
                'point_estimate_pilot_passed': True, 'test_cases': 230,
                'min_group_selective_accuracy': 1.0, 'min_group_coverage': 1.0,
                'min_option_order_agreement': 1.0, 'max_option_order_mean_tv': 0.0,
                'critical_error_false_confident': 0})
            code, _, err = run_main(argv)
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)

    def test_acceptance_bytes_equal_the_earlier_emitters(self):
        """Golden vector: every emitter writes the same record and the same gates file."""
        written = {}
        for name, module in (('v4', pool), *self.pools.items()):
            with tempfile.TemporaryDirectory() as folder:
                _, output, argv = self.acceptance_inputs(folder)
                code, out, _ = run_main(argv, module)
                self.assertEqual(code, 0, name)
                written[name] = (output.read_bytes(), pathlib.Path(str(output) + '.gates.json').read_bytes(), out)
        for name in self.pools:
            self.assertEqual(written['v4'], written[name], name)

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
                for module in self.pools.values():
                    self.assertEqual(run_main(argv, module)[0], 2, name)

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
                for module in self.pools.values():
                    self.assertEqual(run_main(argv, module)[0], 1, name)

    def test_acceptance_rejects_a_missing_input_file(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, argv = self.acceptance_inputs(folder)
            paths['heldout.json'].unlink()
            code, _, _ = run_main(argv)
            self.assertEqual(code, 1)
            self.assertFalse(output.exists())

    # --- command line -------------------------------------------------------------------

    def test_cli_rejects_mixed_modes(self):
        for argv in (['--emit-acceptance', '--output', 'x.json'], ['--output', 'x', '--fit', 'fit.json'], []):
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                pool.main(argv)
            self.assertEqual(raised.exception.code, 2)

    def test_cli_flags_equal_the_earlier_flags(self):
        flags = {}
        for name, module in (('v4', pool), *self.pools.items()):
            out = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(out):
                module.main(['--help'])
            flags[name] = set(re.findall(r'--[a-z][a-z-]*', out.getvalue().split('options:')[-1]))
        for name in self.pools:
            self.assertEqual(flags['v4'], flags[name], name)
        self.assertEqual(flags['v4'], {'--help', '--output', '--seed', '--emit-acceptance', '--release-manifest',
                                       '--fit', '--test-dataset', '--heldout'})


class HardeningTests(unittest.TestCase):
    """Regression tests for input validation, release binding, and file handling."""

    @classmethod
    def setUpClass(cls):
        cls.cases = pool.build_pool()
        cls.bank = pool.parse_bank()
        cls.tests = [case for case in cls.cases if case['split'] == 'test']

    def fresh(self):
        return copy.deepcopy(self.tests)

    def find(self, cases, case_id):
        return next(case for case in cases if case['id'] == case_id)

    def variant(self, cases, group='triage'):
        return next(case for case in cases if 'diagnostic' in case and pool.case_group(case) == group)

    def emit(self, tests=None, mutate=None, **inputs):
        """Run the acceptance mode in a new folder. Return (exit code, stderr, written file names)."""
        with tempfile.TemporaryDirectory() as folder:
            paths, output, argv = write_inputs(folder, self.tests if tests is None else tests, **inputs)
            if mutate:
                mutate(paths, output)
            code, _, err = run_main(argv)
            written = sorted(path.name for path in pathlib.Path(folder).iterdir()
                             if path.name.startswith('acceptance') and not path.is_symlink())
            return code, err, written

    def assert_rejected(self, message='', **inputs):
        code, err, written = self.emit(**inputs)
        self.assertEqual((code, written), (1, []), err)
        self.assertIn(message, err)

    def assert_accepted(self, **inputs):
        code, err, written = self.emit(**inputs)
        self.assertEqual((code, written), (0, ['acceptance.json', 'acceptance.json.gates.json']), err)

    def test_the_unchanged_fixture_is_accepted(self):
        self.assert_accepted()

    # --- the release manifest binds the weights identity -----------------------

    def test_weights_identity_equals_the_rust_golden_vector(self):
        self.assertEqual(pool.release_weights_identity(copy.deepcopy(RUST_GOLDEN_RELEASE)),
                         RUST_GOLDEN_WEIGHTS)
        self.assertEqual(expected_identity(RUST_GOLDEN_RELEASE), RUST_GOLDEN_WEIGHTS)

    def test_weights_identity_matches_the_documented_layout(self):
        for release in (RELEASE, release_without_adapter(), {**release_without_adapter(), 'adapter': None},
                        {**RELEASE, 'quantization_format': 'gguf-q8_0-v1'}):
            self.assertEqual(pool.release_weights_identity(copy.deepcopy(release)), expected_identity(release))
        self.assertEqual(
            pool.quantized_weights_identity('gguf-q8_0-v1', 7, '22' * 32, '11' * 32),
            sha(b'tack-quantized-weight-set-v1\nquantization_format\tgguf-q8_0-v1\n'
                b'weights\tmodel.gguf\t7\t' + b'22' * 32 + b'\nsource\t' + b'11' * 32 + b'\n'))
        self.assertEqual(
            pool.lora_weights_identity('11' * 32, '33' * 32, 8, 16.0),
            sha(b'tack-lora-weight-set-v1\nbase\t' + b'11' * 32 + b'\nadapter\t' + b'33' * 32
                + b'\nrank\t8\nalpha_f64_bits\t4030000000000000\ntargets\tq_proj,v_proj\n'))

    def test_weights_identity_changes_with_every_bound_field(self):
        seen = {pool.release_weights_identity(copy.deepcopy(RELEASE))}
        changes = [('quantization_format',), ('base_weights_sha256',), ('weights', 'size'), ('weights', 'sha256'),
                   ('adapter', 'size'), ('adapter', 'sha256'), ('adapter', 'training_manifest_sha256'),
                   ('adapter', 'merged_manifest_sha256'), ('adapter', 'config', 'rank'),
                   ('adapter', 'config', 'alpha')]
        values = {'quantization_format': 'gguf-q8_0-v1', 'size': 99, 'rank': 9, 'alpha': 16.5}
        for path in changes:
            release = copy.deepcopy(RELEASE)
            node = release
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = values.get(path[-1], 'ee' * 32)
            seen.add(pool.release_weights_identity(release))
        seen.add(pool.release_weights_identity(release_without_adapter()))
        self.assertEqual(len(seen), len(changes) + 2)

    def test_integer_alpha_gives_the_identity_of_the_equal_float(self):
        release = copy.deepcopy(RELEASE)
        release['adapter']['config']['alpha'] = 16
        self.assertEqual(pool.release_weights_identity(release), WEIGHTS)

    def test_acceptance_accepts_a_release_without_an_adapter(self):
        for release in (release_without_adapter(), {**release_without_adapter(), 'adapter': None}):
            weights = expected_identity(release)
            fit = fit_for(weights)
            self.assert_accepted(release=release, fit=fit, report=perfect_report(self.cases, fit, weights))

    def test_acceptance_rejects_a_release_that_does_not_bind_the_scored_weights(self):
        """Fit and report agree with each other, and the manifest describes other weights."""
        for path, value in ((('weights', 'size'), 1235), (('weights', 'sha256'), 'ee' * 32),
                            (('base_weights_sha256',), 'ee' * 32), (('quantization_format',), 'gguf-q8_0-v1'),
                            (('adapter', 'merged_manifest_sha256'), 'ee' * 32),
                            (('adapter', 'training_manifest_sha256'), 'ee' * 32),
                            (('adapter', 'size'), 4097), (('adapter', 'config', 'rank'), 9),
                            (('adapter', 'config', 'alpha'), 32.0), (('adapter',), None)):
            release = copy.deepcopy(RELEASE)
            node = release
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            self.assert_rejected('does not bind the weights', release=release)
        other = 'cd' * 32
        fit = fit_for(other)
        self.assert_rejected('does not bind the weights', fit=fit, report=perfect_report(self.cases, fit, other))

    def test_acceptance_rejects_an_invalid_release_manifest(self):
        def changed(*path, value=None, drop=False):
            release = copy.deepcopy(RELEASE)
            node = release
            for key in path[:-1]:
                node = node[key]
            if drop:
                del node[path[-1]]
            else:
                node[path[-1]] = value
            return release
        invalid = {
            'format': changed('format', value='tack-release-v2'),
            'format missing': changed('format', drop=True),
            'quality true': changed('quality_accepted', value=True),
            'quality zero': changed('quality_accepted', value=0),
            'quality null': changed('quality_accepted', value=None),
            'quality missing': changed('quality_accepted', drop=True),
            'quantization': changed('quantization_format', value='gguf-q5_k_m-v1'),
            'quantization list': changed('quantization_format', value=['gguf-q8_0-v1']),
            'base upper': changed('base_weights_sha256', value='AB' * 32),
            'base short': changed('base_weights_sha256', value='ab' * 31),
            'base missing': changed('base_weights_sha256', drop=True),
            'weights missing': changed('weights', drop=True),
            'weights list': changed('weights', value=[1234, '22' * 32]),
            'size zero': changed('weights', 'size', value=0),
            'size negative': changed('weights', 'size', value=-5),
            'size bool': changed('weights', 'size', value=True),
            'size float': changed('weights', 'size', value=1234.0),
            'size text': changed('weights', 'size', value='1234'),
            'size too large': changed('weights', 'size', value=2 ** 64),
            'weights digest': changed('weights', 'sha256', value='zz' * 32),
            'weights digest upper': changed('weights', 'sha256', value='AA' * 32),
            'adapter list': changed('adapter', value=[]),
            'adapter false': changed('adapter', value=False),
            'config missing': changed('adapter', 'config', drop=True),
            'config format': changed('adapter', 'config', 'format', value='tack-qwen3-lora-v2'),
            'rank zero': changed('adapter', 'config', 'rank', value=0),
            'rank large': changed('adapter', 'config', 'rank', value=33),
            'rank bool': changed('adapter', 'config', 'rank', value=True),
            'rank float': changed('adapter', 'config', 'rank', value=8.0),
            'alpha zero': changed('adapter', 'config', 'alpha', value=0.0),
            'alpha negative': changed('adapter', 'config', 'alpha', value=-1.0),
            'alpha large': changed('adapter', 'config', 'alpha', value=64.5),
            'alpha huge': changed('adapter', 'config', 'alpha', value=10 ** 400),
            'alpha bool': changed('adapter', 'config', 'alpha', value=True),
            'alpha text': changed('adapter', 'config', 'alpha', value='16.0'),
            'targets order': changed('adapter', 'config', 'targets', value=['v_proj', 'q_proj']),
            'targets extra': changed('adapter', 'config', 'targets', value=['q_proj', 'v_proj', 'k_proj']),
            'targets text': changed('adapter', 'config', 'targets', value='q_proj,v_proj'),
            'adapter size zero': changed('adapter', 'size', value=0),
            'adapter size bool': changed('adapter', 'size', value=True),
            'adapter size large': changed('adapter', 'size', value=128_000_001),
            'adapter digest': changed('adapter', 'sha256', value='33' * 31),
            'training digest': changed('adapter', 'training_manifest_sha256', value=None),
            'merged digest': changed('adapter', 'merged_manifest_sha256', value='55' * 32 + '0'),
            'merged missing': changed('adapter', 'merged_manifest_sha256', drop=True),
        }
        for name, release in invalid.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    pool.release_weights_identity(copy.deepcopy(release))
                self.assert_rejected('release manifest', release=release)
        for alpha in (float('nan'), float('inf'), float('-inf')):
            with self.assertRaises(ValueError):
                pool.release_weights_identity(changed('adapter', 'config', 'alpha', value=alpha))
        for release in ([], 'tack-release-v1', None):
            with self.assertRaises(ValueError):
                pool.release_weights_identity(release)

    def test_acceptance_accepts_the_boundary_adapter_values(self):
        for rank, alpha in ((1, 64.0), (32, 0.5), (8, 64)):
            release = copy.deepcopy(RELEASE)
            release['adapter']['config'].update({'rank': rank, 'alpha': alpha})
            weights = expected_identity(release)
            fit = fit_for(weights)
            self.assert_accepted(release=release, fit=fit, report=perfect_report(self.cases, fit, weights))

    def test_acceptance_rejects_a_fit_with_an_invalid_weights_identity(self):
        for weights in ('AB' * 32, 7, None, ['ab' * 32]):
            fit = fit_for(weights)
            report = perfect_report(self.cases, fit, weights)
            self.assert_rejected(fit=fit, report=report)

    # --- the whole test dataset is validated ----------------------------------

    def test_generated_test_split_passes_the_dataset_validation(self):
        self.assertEqual(pool.validate_test_dataset(self.tests), self.tests)
        self.assertEqual(len(pool.validate_test_dataset(self.cases)), 230)

    def test_acceptance_rejects_a_duplicate_case_id(self):
        tests = self.fresh()
        tests.append(copy.deepcopy(tests[0]))
        self.assert_rejected('duplicate case id', tests=tests, report=perfect_report(self.cases, FIT))
        tests = self.fresh()
        tests[1]['id'] = tests[0]['id']
        self.assert_rejected('duplicate case id', tests=tests)
        with self.assertRaisesRegex(ValueError, 'duplicate case id'):
            pool.evaluate_track_a_gates(tests, perfect_report(self.cases))

    def test_acceptance_rejects_a_duplicate_id_outside_the_test_split(self):
        cases = copy.deepcopy(self.cases)
        cases.append(copy.deepcopy(next(case for case in cases if case['split'] == 'calibration')))
        self.assert_rejected('duplicate case id', tests=cases, report=perfect_report(self.cases, FIT))

    def test_acceptance_needs_all_four_question_groups(self):
        for group in pool.GROUPS:
            tests = [case for case in self.tests if pool.case_group(case) != group]
            with self.subTest(group=group):
                self.assert_rejected('the test dataset has no', tests=tests)
                with self.assertRaisesRegex(ValueError, 'the test dataset has no'):
                    pool.evaluate_track_a_gates(tests, perfect_report(tests))
        for group in ('yes_no', 'score'):
            tests = [case for case in self.tests if pool.case_group(case) != group]
            self.assert_rejected(f'no hard-target case for the {group} group', tests=tests)
        self.assert_rejected('no test case', tests=[case for case in self.cases if case['split'] != 'test'],
                             report=perfect_report(self.cases, FIT))

    def test_a_group_with_only_soft_targets_counts_as_empty(self):
        tests = self.fresh()
        for case in tests:
            if pool.case_group(case) == 'yes_no':
                case['targets']['verdict'] = {'no': 0.5, 'yes': 0.5}
        self.assert_rejected('no hard-target case for the yes_no group', tests=tests)

    def test_acceptance_needs_a_base_case_of_each_escalating_class(self):
        for group, question_id, label in (('triage', 'cause', 'dependency-policy'),
                                          ('agent', 'stage', 'critical-error')):
            tests = [case for case in self.tests
                     if not (pool.case_group(case) == group and pool.hard_label(case['targets'][question_id]) == label)]
            self.assertEqual(len(self.tests) - len(tests), 2 * pool.PLAN['test'][group])
            with self.subTest(label=label):
                self.assert_rejected(f'no base case with {question_id}: {label}', tests=tests)
                with self.assertRaisesRegex(ValueError, f'no base case with {question_id}: {label}'):
                    pool.evaluate_track_a_gates(tests, perfect_report(tests))
            one_left = [case for case in self.tests if case in tests or case['id'].endswith(f'{label}-00')
                        or case['id'].endswith(f'{label}-00-order')]
            self.assert_accepted(tests=one_left)

    def pair_defects(self):
        """Each entry changes one diagnostic pair of a fresh copy of the test cases."""
        def self_reference(tests, variant, base):
            variant['diagnostic']['base_case_id'] = variant['id']

        def missing_base(tests, variant, base):
            variant['diagnostic']['base_case_id'] = 'qv4-test-triage-build-99'

        def base_is_a_variant(tests, variant, base):
            other = next(case for case in tests if 'diagnostic' in case and case is not variant
                         and pool.case_group(case) == 'triage')
            variant['diagnostic']['base_case_id'] = other['id']

        def other_state(tests, variant, base):
            variant['request']['state'] += ' One more line.'

        def other_targets(tests, variant, base):
            labels = list(variant['targets']['cause'])
            variant['targets']['cause'] = {label: float(label == labels[-1]) for label in labels}
            base['targets']['cause'] = {label: float(label == labels[0]) for label in labels}

        def other_instructions(tests, variant, base):
            variant['request']['questions']['cause']['instructions'] += ' Prefer the first option.'

        def other_option_text(tests, variant, base):
            variant['request']['questions']['cause']['options'][0]['description'] = 'A rewritten option.'

        def same_order(tests, variant, base):
            variant['request']['questions']['cause']['options'] = copy.deepcopy(
                base['request']['questions']['cause']['options'])

        def other_kind(tests, variant, base):
            variant['diagnostic']['kind'] = 'paraphrase'

        def wrong_question(tests, variant, base):
            variant['diagnostic']['question_id'] = 'stage'

        def not_an_object(tests, variant, base):
            variant['diagnostic'] = 'option_order'

        def extra_question_field(tests, variant, base):
            variant['request']['questions']['cause']['hint'] = 'build'

        return {
            'names itself': self_reference, 'not in its split': missing_base,
            'is a diagnostic variant': base_is_a_variant, 'different states': other_state,
            'different targets': other_targets, 'different instructions': other_instructions,
            'different options': other_option_text, 'keeps the option order': same_order,
            'not an option_order diagnostic': other_kind, 'same choice question': wrong_question,
            'is not an option_order diagnostic': not_an_object, 'different questions': extra_question_field,
        }

    def test_acceptance_rejects_every_broken_option_order_pair(self):
        for message, change in self.pair_defects().items():
            tests = self.fresh()
            variant = self.variant(tests)
            base = self.find(tests, variant['diagnostic']['base_case_id'])
            change(tests, variant, base)
            with self.subTest(defect=message):
                with self.assertRaisesRegex(ValueError, message):
                    pool.validate_test_dataset(tests)
                with self.assertRaisesRegex(ValueError, message):
                    pool.evaluate_track_a_gates(tests, perfect_report(tests))
                self.assert_rejected(message, tests=tests)

    def test_option_order_pair_needs_the_same_option_ids(self):
        tests = self.fresh()
        variant = self.variant(tests)
        base = self.find(tests, variant['diagnostic']['base_case_id'])
        options = variant['request']['questions']['cause']['options']
        old = options[0]['id']
        options[0]['id'] = 'renamed'
        variant['targets']['cause']['renamed'] = variant['targets']['cause'].pop(old)
        self.assertNotEqual(set(pool.answer_ids(variant['request']['questions']['cause'])),
                            set(pool.answer_ids(base['request']['questions']['cause'])))
        with self.assertRaisesRegex(ValueError, 'different (targets|options)'):
            pool.validate_test_dataset(tests)
        base['targets'] = copy.deepcopy(variant['targets'])
        with self.assertRaises(ValueError):
            pool.validate_test_dataset(tests)
        self.assert_rejected(tests=tests)

    def test_a_base_case_in_another_split_is_rejected(self):
        cases = copy.deepcopy(self.cases)
        variant = self.variant([case for case in cases if case['split'] == 'test'])
        self.find(cases, variant['diagnostic']['base_case_id'])['split'] = 'calibration'
        with self.assertRaisesRegex(ValueError, 'not in its split'):
            pool.validate_test_dataset(cases)

    # --- strict types and probabilities ----------------------------------------

    def wrong_and_confident(self, abstained):
        """A report with enough wrong score answers to fail the gate unless they count as abstained."""
        report = perfect_report(self.cases, FIT)
        for case in [c for c in self.tests if pool.case_group(c) == 'score'][:6]:
            target = pool.hard_label(case['targets']['risk'])
            move_mass(report, case['id'], '1' if target != '1' else '2')
            answer(report, case['id'])['abstained'] = abstained
        return report

    def test_abstained_must_be_a_boolean(self):
        self.assertEqual(self.emit(report=self.wrong_and_confident(False))[0], 2)
        self.assertEqual(self.emit(report=self.wrong_and_confident(True))[0], 0)
        for value in (0, 1, 0.0, 'false', 'true', '', None, [], {}):
            with self.subTest(value=value):
                report = self.wrong_and_confident(value)
                self.assert_rejected('boolean abstained', report=report)
                with self.assertRaisesRegex(ValueError, 'boolean abstained'):
                    pool.evaluate_track_a_gates(self.tests, report)
        report = perfect_report(self.cases, FIT)
        del report['predictions'][0]['answers']['cause']['abstained']
        self.assert_rejected('boolean abstained', report=report)

    def probability_defects(self, labels, target):
        other = next(label for label in labels if label != target)
        one_hot = {label: float(label == target) for label in labels}
        return {
            'bool one-hot': {label: label == target for label in labels},
            'one bool': {**one_hot, target: True},
            'bool zero': {**one_hot, other: False},
            'text': {**one_hot, target: '1.0'},
            'null': {**one_hot, other: None},
            'list': {**one_hot, other: [0.0]},
            'negative': {**one_hot, target: 1.5, other: -0.5},
            'above one': {**one_hot, target: 1.5},
            'sum low': {**one_hot, target: 0.9},
            'sum high': {**one_hot, target: 1.0, other: 0.00001},
            'all zero': {label: 0.0 for label in labels},
            'nan': {**one_hot, other: float('nan')},
            'infinity': {**one_hot, target: float('inf')},
            'huge int': {**one_hot, target: 10 ** 400},
            'missing label': {label: value for label, value in one_hot.items() if label != other},
            'extra label': {**one_hot, 'surprise': 0.0},
            'renamed label': {('surprise' if label == other else label): value
                              for label, value in one_hot.items()},
            'empty': {},
            'not an object': [1.0],
        }

    def test_predicted_probabilities_are_validated(self):
        for case in (self.tests[0], next(c for c in self.tests if pool.case_group(c) == 'yes_no'),
                     next(c for c in self.tests if pool.case_group(c) == 'score')):
            (question_id, question), = case['request']['questions'].items()
            labels = pool.answer_ids(question)
            target = pool.hard_label(case['targets'][question_id])
            for name, probabilities in self.probability_defects(labels, target).items():
                report = perfect_report(self.cases, FIT)
                answer(report, case['id'])['probabilities'] = probabilities
                with self.subTest(case=case['id'], defect=name):
                    with self.assertRaisesRegex(ValueError, f'prediction {case["id"]} answer'):
                        pool.evaluate_track_a_gates(self.tests, report)
        case = self.tests[0]
        target = pool.hard_label(case['targets']['cause'])
        for name in ('bool one-hot', 'one bool', 'negative', 'sum low', 'missing label', 'extra label', 'text'):
            report = perfect_report(self.cases, FIT)
            answer(report, case['id'])['probabilities'] = self.probability_defects(
                list(case['targets']['cause']), target)[name]
            self.assert_rejected(f'prediction {case["id"]} answer', report=report)

    def test_probability_sum_tolerance(self):
        case = self.tests[0]
        target = pool.hard_label(case['targets']['cause'])
        other = next(label for label in case['targets']['cause'] if label != target)
        for delta, valid in ((5e-7, True), (-5e-7, True), (2e-6, False), (-2e-6, False)):
            report = perfect_report(self.cases, FIT)
            answer(report, case['id'])['probabilities'].update({target: 0.75 + delta, other: 0.25})
            if valid:
                self.assertTrue(pool.evaluate_track_a_gates(self.tests, report)['passed'])
            else:
                with self.assertRaises(ValueError):
                    pool.evaluate_track_a_gates(self.tests, report)
        report = perfect_report(self.cases, FIT)
        answer(report, case['id'])['probabilities'].update({target: 1, other: 0})
        self.assertTrue(pool.evaluate_track_a_gates(self.tests, report)['passed'])

    def test_target_probabilities_are_validated(self):
        for case in (self.tests[0], next(c for c in self.tests if pool.case_group(c) == 'yes_no'),
                     next(c for c in self.tests if pool.case_group(c) == 'score')):
            (question_id, question), = case['request']['questions'].items()
            labels = pool.answer_ids(question)
            target = pool.hard_label(case['targets'][question_id])
            for name, probabilities in self.probability_defects(labels, target).items():
                tests = self.fresh()
                changed = self.find(tests, case['id'])
                changed['targets'][question_id] = probabilities
                partner = next((c for c in tests if c.get('diagnostic', {}).get('base_case_id') == case['id']), None)
                if partner:
                    partner['targets'] = copy.deepcopy(changed['targets'])
                with self.subTest(case=case['id'], defect=name):
                    with self.assertRaisesRegex(ValueError, f'case {case["id"]} target'):
                        pool.validate_test_dataset(tests)
                    with self.assertRaisesRegex(ValueError, f'case {case["id"]} target'):
                        pool.evaluate_track_a_gates(tests, perfect_report(self.cases))
        case = next(c for c in self.tests if pool.case_group(c) == 'yes_no')
        target = pool.hard_label(case['targets']['verdict'])
        for name in ('bool one-hot', 'negative', 'sum low', 'extra label', 'text'):
            tests = self.fresh()
            self.find(tests, case['id'])['targets']['verdict'] = self.probability_defects(['no', 'yes'], target)[name]
            self.assert_rejected(f'case {case["id"]} target', tests=tests, report=perfect_report(self.cases, FIT))

    def test_bool_targets_no_longer_count_as_hard_targets(self):
        """`True == 1.0` in Python. A bool target must fail and must not be scored as a hard target."""
        self.assertFalse(pool.is_number(True))
        self.assertFalse(pool.is_number(False))
        self.assertTrue(pool.is_number(0) and pool.is_number(1.0))
        with self.assertRaises(ValueError):
            pool.check_distribution('x', ['no', 'yes'], {'no': False, 'yes': True})
        pool.check_distribution('x', ['no', 'yes'], {'no': 0, 'yes': 1})

    def test_malformed_questions_and_cases_are_rejected(self):
        def no_type(case):
            del case['request']['questions']['cause']['type']

        def unknown_type(case):
            case['request']['questions']['cause']['type'] = 'ranking'

        def options_text(case):
            case['request']['questions']['cause']['options'] = 'build,test'

        def options_empty(case):
            case['request']['questions']['cause']['options'] = []

        def option_without_id(case):
            del case['request']['questions']['cause']['options'][0]['id']

        def repeated_option(case):
            options = case['request']['questions']['cause']['options']
            options[1]['id'] = options[0]['id']

        def no_targets(case):
            del case['targets']

        def extra_target(case):
            case['targets']['stage'] = {'unclear': 1.0}

        def no_questions(case):
            case['request']['questions'] = {}

        def request_text(case):
            case['request'] = 'state'

        def id_number(case):
            case['id'] = 17

        def no_split(case):
            del case['split']

        for change in (no_type, unknown_type, options_text, options_empty, option_without_id, repeated_option,
                       no_targets, extra_target, no_questions, request_text, id_number, no_split):
            tests = self.fresh()
            change(tests[0])
            with self.subTest(defect=change.__name__):
                with self.assertRaises(ValueError):
                    pool.validate_test_dataset(tests)
                self.assert_rejected(tests=tests, report=perfect_report(self.cases, FIT))
        for dataset in (None, {}, [[]], ['case']):
            with self.assertRaises(ValueError):
                pool.validate_test_dataset(dataset)

    def test_malformed_predictions_are_rejected(self):
        def not_a_list(report):
            report['predictions'] = {item['case_id']: item['answers'] for item in report['predictions']}

        def number_item(report):
            report['predictions'][0] = 3

        def number_id(report):
            report['predictions'][0]['case_id'] = 3

        def answers_list(report):
            report['predictions'][0]['answers'] = []

        def extra_answer(report):
            report['predictions'][0]['answers']['stage'] = copy.deepcopy(report['predictions'][0]['answers']['cause'])

        def missing_answer(report):
            report['predictions'][0]['answers'] = {}

        def answer_text(report):
            report['predictions'][0]['answers']['cause'] = 'build'

        def no_probabilities(report):
            del report['predictions'][0]['answers']['cause']['probabilities']

        def no_predictions(report):
            del report['predictions']

        for change in (not_a_list, number_item, number_id, answers_list, extra_answer, missing_answer,
                       answer_text, no_probabilities, no_predictions):
            report = perfect_report(self.cases, FIT)
            change(report)
            with self.subTest(defect=change.__name__):
                with self.assertRaises(ValueError):
                    pool.evaluate_track_a_gates(self.tests, report)
                self.assert_rejected(report=report)
        for report in (None, [], 'report'):
            with self.assertRaises(ValueError):
                pool.evaluate_track_a_gates(self.tests, report)

    # --- strict JSON --------------------------------------------------------

    def test_embedded_fit_is_compared_by_json_type(self):
        cases = (({'feasible': True}, {'feasible': 1}), ({'feasible': 1}, {'feasible': True}),
                 ({'feasible': False}, {'feasible': 0}), ({'feasible': 0}, {'feasible': False}),
                 ({'feasible': True, 'levels': [True, False]}, {'feasible': True, 'levels': [1, 0]}),
                 ({'feasible': True}, {'feasible': True, 'extra': None}))
        for given, embedded in cases:
            self.assertEqual(given == embedded, 'extra' not in embedded)
            fit = fit_for(WEIGHTS, given)
            report = perfect_report(self.cases, fit_for(WEIGHTS, embedded))
            with self.subTest(given=given, embedded=embedded):
                self.assert_rejected('not scored with the given fit', fit=fit, report=report)
        fit = fit_for(WEIGHTS, {'feasible': True, 'threshold': 0.25, 'count': 3})
        self.assert_accepted(fit=fit, report=perfect_report(self.cases, fit))

    def test_a_report_without_an_embedded_fit_is_rejected(self):
        report = perfect_report(self.cases, FIT)
        del report['fit']
        self.assert_rejected('not scored with the given fit', report=report, embed_fit=False)
        report['fit'] = None
        self.assert_rejected('not scored with the given fit', report=report)

    def test_strict_json_distinguishes_booleans_from_numbers(self):
        self.assertNotEqual(pool.strict_json({'a': True}), pool.strict_json({'a': 1}))
        self.assertNotEqual(pool.strict_json([False]), pool.strict_json([0]))
        self.assertEqual(pool.strict_json({'b': 1, 'a': [True]}), pool.strict_json({'a': [True], 'b': 1}))
        with self.assertRaises(ValueError):
            pool.strict_json({'a': float('nan')})

    def test_parse_json_rejects_duplicate_keys_and_non_finite_numbers(self):
        self.assertEqual(pool.parse_json(b'{"a": {"b": [1, 2.5, true, null]}}'), {'a': {'b': [1, 2.5, True, None]}})
        for text in ('{"a": 1, "a": 1}', '{"a": 1, "a": 2}', '{"x": {"b": 1, "b": 2}}', '[{"k": 0, "k": 0}]',
                     '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e999}', '{"a": -1e999}',
                     '', '{', '{"a": 1} trailing'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    pool.parse_json(text)
                with self.assertRaises(ValueError):
                    pool.parse_json(text.encode())
        for data in (b'\xff\xfe{}', b'\xef\xbb\xbf{}', '{}'.encode('utf-16')):
            with self.assertRaises(ValueError):
                pool.parse_json(data)

    def test_parse_jsonl_splits_on_line_feeds_only(self):
        row = {'id': 'a b\x0cc\x85d', 'n': 1}
        self.assertEqual(pool.parse_jsonl(pool.canonical(row) + b'\n' + pool.canonical(row)), [row, row])
        for data in (b'[1]\n', b'3\n', b'{"a":1,"a":2}\n', b'{"a":1}{"b":2}\n'):
            with self.assertRaises(ValueError):
                pool.parse_jsonl(data)

    def test_acceptance_rejects_a_duplicate_key_in_every_input_file(self):
        """Python keeps the last value of a repeated key, so each of these files passed before."""
        prefixes = {'release.json': b'{"quality_accepted":true,', 'fit.json': b'{"calibration":0,',
                    'heldout.json': b'{"point_estimate_pilot_passed":false,', 'test.jsonl': b'{"id":"other",'}
        for name, prefix in prefixes.items():
            def mutate(paths, output, name=name, prefix=prefix):
                data = paths[name].read_bytes()
                self.assertTrue(data.startswith(b'{'))
                self.assertEqual(json.loads(prefix + data[1:].split(b'\n')[0]), json.loads(data.split(b'\n')[0]))
                paths[name].write_bytes(prefix + data[1:])
            code, err, written = self.emit(mutate=mutate)
            self.assertEqual((code, written), (1, []), name)
            self.assertIn('duplicate JSON key', err, name)

        def nested(paths, output):
            data = paths['heldout.json'].read_bytes()
            paths['heldout.json'].write_bytes(data.replace(b'"abstained":', b'"abstained":true,"abstained":', 1))
        code, err, written = self.emit(mutate=nested)
        self.assertEqual((code, written), (1, []))
        self.assertIn('duplicate JSON key', err)

    def test_acceptance_rejects_non_finite_numbers_in_the_files(self):
        for name, old, new in (('heldout.json', b'"probabilities":{"build":1.0', b'"probabilities":{"build":NaN'),
                               ('heldout.json', b'"probabilities":{"build":1.0', b'"probabilities":{"build":1e999'),
                               ('test.jsonl', b'"targets":{"cause":{"build":1.0',
                                b'"targets":{"cause":{"build":Infinity'),
                               ('release.json', b'"alpha":16.0', b'"alpha":NaN'),
                               ('fit.json', b'"feasible":true', b'"feasible":NaN')):
            def mutate(paths, output, name=name, old=old, new=new):
                data = paths[name].read_bytes()
                self.assertIn(old, data)
                paths[name].write_bytes(data.replace(old, new, 1))
            code, _, written = self.emit(mutate=mutate)
            self.assertEqual((code, written), (1, []), (name, new))

    # --- bounded regular-file reads, exclusive writes, clean failures ----------

    def test_read_regular_file_enforces_type_and_size(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            target = folder / 'file'
            target.write_bytes(b'0123456789')
            self.assertEqual(pool.read_regular_file(target, 10), b'0123456789')
            self.assertEqual(pool.read_regular_file(str(target), 11), b'0123456789')
            with self.assertRaisesRegex(ValueError, 'larger than 9 bytes'):
                pool.read_regular_file(target, 9)
            (folder / 'empty').write_bytes(b'')
            self.assertEqual(pool.read_regular_file(folder / 'empty', 0), b'')
            (folder / 'link').symlink_to(target)
            with self.assertRaises(OSError):
                pool.read_regular_file(folder / 'link', 100)
            (folder / 'dangling').symlink_to(folder / 'absent')
            with self.assertRaises(OSError):
                pool.read_regular_file(folder / 'dangling', 100)
            with self.assertRaises(OSError):
                pool.read_regular_file(folder / 'absent', 100)
            with self.assertRaises((ValueError, OSError)):
                pool.read_regular_file(folder, 100)
            os.mkfifo(folder / 'pipe')
            with self.assertRaisesRegex(ValueError, 'not a regular file'):
                pool.read_regular_file(folder / 'pipe', 100)

    def test_read_regular_file_stops_when_the_file_grows_past_the_limit(self):
        """The size from fstat can be stale. The read itself must also stop at the limit."""
        with tempfile.TemporaryDirectory() as folder:
            target = pathlib.Path(folder) / 'file'
            target.write_bytes(b'x' * 64)
            real = os.fstat

            def stale(descriptor):
                info = real(descriptor)
                return os.stat_result((info.st_mode, info.st_ino, info.st_dev, info.st_nlink, info.st_uid,
                                       info.st_gid, 8, 0, 0, 0))
            with mock.patch.object(pool.os, 'fstat', stale):
                with self.assertRaisesRegex(ValueError, 'larger than 16 bytes'):
                    pool.read_regular_file(target, 16)

    def test_read_limits(self):
        self.assertEqual((pool.MAX_SMALL_INPUT_BYTES, pool.MAX_LARGE_INPUT_BYTES), (1 << 20, 32 << 20))

    def test_acceptance_reads_each_input_with_its_limit(self):
        seen = {}
        real = pool.read_regular_file

        def record(path, limit):
            seen[pathlib.Path(path).name] = limit
            return real(path, limit)
        with mock.patch.object(pool, 'read_regular_file', record):
            self.assert_accepted()
        self.assertEqual(seen, {'release.json': 1 << 20, 'fit.json': 1 << 20, 'test.jsonl': 32 << 20,
                                'heldout.json': 32 << 20})

    def test_acceptance_rejects_an_oversized_input(self):
        """A file of exactly the limit is read. One more byte is an error that names the file."""
        large = 2 << 20
        for name, limit in (('release.json', 1 << 20), ('fit.json', 1 << 20), ('test.jsonl', large),
                            ('heldout.json', large)):
            for extra, expected in ((0, 0), (1, 1)):
                def pad(paths, output, name=name, size=limit + extra):
                    data = paths[name].read_bytes()
                    paths[name].write_bytes(data + b'\n' * (size - len(data)))
                    self.assertEqual(paths[name].stat().st_size, size)
                with mock.patch.object(pool, 'MAX_LARGE_INPUT_BYTES', large):
                    code, err, written = self.emit(mutate=pad)
                self.assertEqual((code, len(written)), (expected, 0 if expected else 2), (name, extra, err[:200]))
                if expected:
                    self.assertIn(f'{name} is larger than {limit} bytes', err)

    def test_acceptance_rejects_inputs_that_are_not_regular_files(self):
        for name in ('release.json', 'fit.json', 'test.jsonl', 'heldout.json'):
            def link(paths, output, name=name):
                real = paths[name].with_name('real-' + name)
                paths[name].rename(real)
                paths[name].symlink_to(real)

            def pipe(paths, output, name=name):
                paths[name].unlink()
                os.mkfifo(paths[name])

            def folder(paths, output, name=name):
                paths[name].unlink()
                paths[name].mkdir()

            for change in (link, pipe, folder):
                code, _, written = self.emit(mutate=change)
                self.assertEqual((code, written), (1, []), (name, change.__name__))

    def test_write_new_file_never_clobbers(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            pool.write_new_file(folder / 'new', b'data')
            self.assertEqual((folder / 'new').read_bytes(), b'data')
            self.assertEqual(stat.S_IMODE((folder / 'new').stat().st_mode) & 0o133, 0)
            with self.assertRaisesRegex(FileExistsError, 'refusing to overwrite'):
                pool.write_new_file(folder / 'new', b'other')
            self.assertEqual((folder / 'new').read_bytes(), b'data')
            (folder / 'link').symlink_to(folder / 'new')
            (folder / 'dangling').symlink_to(folder / 'absent')
            (folder / 'directory').mkdir()
            for name in ('link', 'dangling', 'directory'):
                with self.assertRaisesRegex(FileExistsError, 'refusing to overwrite'):
                    pool.write_new_file(folder / name, b'other')
            self.assertEqual((folder / 'new').read_bytes(), b'data')
            self.assertFalse((folder / 'absent').exists())
            self.assertTrue((folder / 'dangling').is_symlink())

    def test_write_new_files_removes_the_first_file_when_the_second_write_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            (folder / 'second').write_bytes(b'kept')
            with self.assertRaises(FileExistsError):
                pool.write_new_files([(folder / 'first', b'1'), (folder / 'second', b'2'), (folder / 'third', b'3')])
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ['second'])
            self.assertEqual((folder / 'second').read_bytes(), b'kept')
            pool.write_new_files([(folder / 'first', b'1'), (folder / 'third', b'3')])
            self.assertEqual(sorted(path.name for path in folder.iterdir()), ['first', 'second', 'third'])

    def test_a_failed_write_leaves_no_partial_file(self):
        class Broken:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def write(self, data):
                raise OSError(28, 'No space left on device')

        def fdopen(descriptor, mode):
            os.close(descriptor)
            return Broken()
        with tempfile.TemporaryDirectory() as folder:
            target = pathlib.Path(folder) / 'file'
            with mock.patch.object(pool.os, 'fdopen', fdopen):
                with self.assertRaises(OSError):
                    pool.write_new_file(target, b'data')
            self.assertFalse(os.path.lexists(target))

    def test_acceptance_never_follows_or_replaces_an_output_symlink(self):
        for which in ('acceptance.json', 'acceptance.json.gates.json'):
            for dangling in (True, False):
                with tempfile.TemporaryDirectory() as folder:
                    paths, output, argv = write_inputs(folder, self.tests)
                    victim = pathlib.Path(folder) / 'victim'
                    if not dangling:
                        victim.write_bytes(b'precious')
                    link = output.with_name(which)
                    link.symlink_to(victim)
                    code, _, err = run_main(argv)
                    self.assertEqual(code, 1, (which, dangling))
                    self.assertIn('refusing to overwrite', err)
                    self.assertTrue(link.is_symlink())
                    self.assertEqual(victim.read_bytes() if not dangling else victim.exists(),
                                     b'precious' if not dangling else False)
                    other = output if which != 'acceptance.json' else pool.gates_path(output)
                    self.assertFalse(os.path.lexists(other), (which, dangling))

    def test_acceptance_write_race_is_closed_by_exclusive_creation(self):
        """A symlink that appears after the first check must still fail and leave no partial output."""
        for which in ('acceptance.json', 'acceptance.json.gates.json'):
            with tempfile.TemporaryDirectory() as folder:
                paths, output, argv = write_inputs(folder, self.tests)
                victim = pathlib.Path(folder) / 'victim'
                real = pool.build_acceptance

                def racing(*args, which=which):
                    result = real(*args)
                    output.with_name(which).symlink_to(victim)
                    return result
                with mock.patch.object(pool, 'build_acceptance', racing):
                    code, _, err = run_main(argv)
                self.assertEqual(code, 1, which)
                self.assertIn('refusing to overwrite', err)
                self.assertFalse(victim.exists())
                self.assertEqual(sorted(path.name for path in pathlib.Path(folder).iterdir()
                                        if path.name.startswith('acceptance') and not path.is_symlink()), [])

    def test_acceptance_unlinks_the_gates_file_when_the_record_write_fails(self):
        real, calls = pool.write_new_file, []

        def failing(path, data):
            calls.append(pathlib.Path(path).name)
            if len(calls) == 2:
                raise OSError(28, 'No space left on device')
            return real(path, data)
        with mock.patch.object(pool, 'write_new_file', failing):
            code, err, written = self.emit()
        self.assertEqual((code, written), (1, []))
        self.assertEqual(calls, ['acceptance.json.gates.json', 'acceptance.json'])
        self.assertIn('No space left', err)
        self.assert_accepted()

    def test_write_pool_refuses_symlinks_and_cleans_up_after_a_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            (folder / 'dangling').symlink_to(folder / 'absent')
            code, _, err = run_main(['--output', folder / 'dangling'])
            self.assertEqual(code, 1)
            self.assertIn('refusing to overwrite', err)
            self.assertFalse((folder / 'absent').exists())
            (folder / 'file').write_bytes(b'x')
            self.assertEqual(run_main(['--output', folder / 'file'])[0], 1)
            self.assertEqual((folder / 'file').read_bytes(), b'x')
            real, calls = pool.write_new_file, []

            def failing(path, data):
                calls.append(path)
                if len(calls) == 3:
                    raise OSError(28, 'No space left on device')
                return real(path, data)
            with mock.patch.object(pool, 'write_new_file', failing):
                self.assertEqual(run_main(['--output', folder / 'pool'])[0], 1)
            self.assertFalse(os.path.lexists(folder / 'pool'))
            self.assertEqual(run_main(['--output', folder / 'pool'])[0], 0)
            self.assertEqual(len(list((folder / 'pool').iterdir())), 5)

    def test_malformed_nested_input_exits_with_status_1(self):
        def replace(name, old, new):
            def mutate(paths, output):
                data = paths[name].read_bytes()
                self.assertIn(old, data, name)
                paths[name].write_bytes(data.replace(old, new, 1))
            return mutate

        def overwrite(name, data):
            return lambda paths, output: paths[name].write_bytes(data)
        deep = b'[' * 200000 + b']' * 200000
        changes = {
            'model text': replace('heldout.json', b'"model":{"weights_sha256":"%s"}' % WEIGHTS.encode(),
                                  b'"model":"weights"'),
            'model empty list': replace('heldout.json', b'"model":{"weights_sha256":"%s"}' % WEIGHTS.encode(),
                                        b'"model":[]'),
            'no weights': replace('heldout.json', b'"weights_sha256"', b'"weights"'),
            'fit calibration list': overwrite('fit.json', b'{"calibration":[]}'),
            'fit calibration number': overwrite('fit.json', b'{"calibration":7}'),
            'fit no calibration': overwrite('fit.json', b'{"selection":{}}'),
            'fit model null': overwrite('fit.json', b'{"calibration":{"model":null}}'),
            'fit list': overwrite('fit.json', b'[]'),
            'release text': overwrite('release.json', b'"tack-release-v1"'),
            'heldout null': overwrite('heldout.json', b'null'),
            'heldout empty': overwrite('heldout.json', b''),
            'heldout truncated': replace('heldout.json', b'"predictions"', b'"predictions'),
            'dataset number': overwrite('test.jsonl', b'5\n'),
            'dataset empty': overwrite('test.jsonl', b''),
            'dataset binary': overwrite('test.jsonl', b'\xff\xfe\x00\x01'),
            'release binary': overwrite('release.json', b'\x80\x81'),
            'deep release': overwrite('release.json', deep),
            'deep fit': overwrite('fit.json', deep),
            'deep heldout': overwrite('heldout.json', b'{"model":' + deep + b'}'),
            'deep dataset': overwrite('test.jsonl', deep),
            'huge number': replace('heldout.json', b'"abstained":false', b'"abstained":' + b'9' * 5000),
        }
        for name, change in changes.items():
            with self.subTest(defect=name):
                code, err, written = self.emit(mutate=change)
                self.assertEqual((code, written), (1, []), err[:300])
                self.assertIn('build_qualification_pool_v4:', err)

    def test_main_reports_each_listed_exception_as_status_1(self):
        for error in (ValueError('v'), TypeError('t'), KeyError('k'), AttributeError('a'), IndexError('i'),
                      OSError('o'), RecursionError('r')):
            with mock.patch.object(pool, 'emit_acceptance', side_effect=error), \
                    mock.patch.object(pool, 'write_pool', side_effect=error):
                self.assertEqual(run_main(['--output', 'unused'])[0], 1, error)
                self.assertEqual(run_main(['--emit-acceptance', '--release-manifest', 'a', '--fit', 'b',
                                           '--test-dataset', 'c', '--heldout', 'd', '--output', 'unused'])[0], 1)

    # --- no shared answer cue in the scenario bank -----------------------------

    def score_templates(self, level=None):
        return [(split, label, item['template']) for split in pool.POOL_SPLITS
                for label, entries in self.bank[split]['score'].items() for item in entries
                if level is None or label == level]

    def test_level_3_scenarios_do_not_copy_the_rubric(self):
        level_3 = self.score_templates('3')
        self.assertEqual(len(level_3), 12)
        rubric = next(level['description'] for level in pool.SCORE_QUESTION['levels'] if level['id'] == '3')
        cues = ('database schema', 'schema', 'public api', 'api contract', 'access control', 'infrastructure',
                'plain revert', 'runtime behavior', 'old behavior', 'previous behavior', 'earlier behavior')
        for _, _, template in level_3:
            text = template.lower()
            self.assertEqual([cue for cue in cues if cue in text], [], template)
            self.assertIn('production', text)
            self.assertRegex(text, r'revert|undoing the commit|backing the commit out')
            self.assertLessEqual(len(template.splitlines()), 2)
            self.assertLess(len(template), 330)
            words = rubric.lower().replace(',', '').replace('.', '').split()
            grams = {' '.join(words[i:i + 3]) for i in range(len(words) - 2)}
            self.assertEqual([gram for gram in grams if gram in text], [], template)

    def test_no_sentence_repeats_between_score_scenarios(self):
        """A sentence that many scenarios of one level share is a cue for that level."""
        seen = Counter()
        for _, _, template in self.score_templates():
            sentences = {normalize(part).replace('@c@', '').strip(' .')
                         for part in re.split(r'(?<=[.:;])\s+|\n', template) if part.strip()}
            seen.update(sentences)
        self.assertEqual({sentence: count for sentence, count in seen.items() if count > 1}, {})

    def test_level_3_scenarios_share_no_long_phrase(self):
        texts = [normalize(template).replace('@c@', 'c').replace('@n@', '#')
                 for _, _, template in self.score_templates('3')]
        for index, text in enumerate(texts):
            words = text.split()
            grams = {' '.join(words[i:i + 8]) for i in range(len(words) - 7)}
            for other in texts[index + 1:]:
                self.assertEqual([gram for gram in grams if gram in other], [])

    def test_level_3_scenarios_cover_distinct_internal_changes(self):
        topics = ('notifications', 'top @n@ customers', 'upstream answer', 'poll', 'preallocate', 'deployments',
                  'iterations', 'preview', 'autosave', 'free shifts', 'progress message', 'keystroke')
        templates = [template.lower() for _, _, template in self.score_templates('3')]
        self.assertEqual(len(templates), len(topics))
        for template, topic in zip(templates, topics):
            self.assertIn(topic, template)
            self.assertEqual([other for other in templates if topic in other], [template], topic)

    def test_plain_secret_markers_differ_between_the_splits(self):
        calibration, test = (pool.PLAIN_SECRET_MARKERS[split] for split in pool.POOL_SPLITS)
        self.assertEqual((len(set(calibration)), len(set(test))), (3, 3))
        self.assertFalse(set(calibration) & set(test))
        words = [set(re.findall(r'[a-z]+', ' '.join(markers))) for markers in (calibration, test)]
        self.assertEqual(words[0] & words[1], set())
        shapes = [{re.sub(r'[a-z]', '', marker)[0] for marker in markers} for markers in (calibration, test)]
        self.assertEqual(shapes, [{'~', '+', ':'}, {'@', '%', '!'}])
        for markers in (calibration, test):
            for marker in markers:
                self.assertEqual(len(set(re.sub(r'[a-z]', '', marker))), 1, marker)
        for split, other in (('calibration', 'test'), ('test', 'calibration')):
            states = '\n'.join(case['request']['state'] for case in self.cases if case['split'] == split)
            for marker in pool.PLAIN_SECRET_MARKERS[split]:
                self.assertEqual(states.count(marker), 1, marker)
            for marker in pool.PLAIN_SECRET_MARKERS[other]:
                self.assertNotIn(marker, states)

    def test_validate_pool_rejects_a_credential_marker_of_the_other_split(self):
        cases = copy.deepcopy(self.cases)
        case = next(c for c in cases if c['split'] == 'test' and 'diagnostic' not in c
                    and pool.case_group(c) == 'score')
        case['request']['state'] += ' token=' + pool.PLAIN_SECRET_MARKERS['calibration'][0] + '1'
        with self.assertRaisesRegex(ValueError, 'credential marker'):
            pool.validate_pool(cases, self.bank)

    # --- ground truth --------------------------------------------------------

    def test_additive_response_field_scenarios_state_the_tolerant_reader_contract(self):
        """A new response field is compatible only when the scenario says that clients ignore unknown fields."""
        wording = {'calibration': r'adds the optional response field .*tolerant-reader: existing clients skip '
                                  r'every response field that they do not recognize',
                   'test': r'adds the nullable column .*tolerant-reader: clients must ignore columns that they '
                           r'do not know, and the existing clients do so'}
        for split in pool.POOL_SPLITS:
            entries = [item['template'] for label, item in self.topic_entries(split, 'api_compat') if label == 'yes']
            additive = [text for text in entries if re.search(r'response field|JSON rows', text)]
            self.assertEqual(len(additive), 1, split)
            self.assertRegex(' '.join(additive[0].split()), wording[split])
            self.assertEqual([text for text in entries if 'tolerant-reader' in text], additive, split)

    def topic_entries(self, split, topic):
        return [(label, item) for label, entries in self.bank[split]['yes_no'].items()
                for item in entries if item['topic'] == topic]

    def test_level_3_old_values_never_equal_the_generated_number(self):
        """`@N@` is 11..97. A fixed old value in that range could make the change a no-op."""
        fixed = {}
        for split in pool.POOL_SPLITS:
            for index, item in enumerate(self.bank[split]['score']['3']):
                template = item['template']
                self.assertEqual(template.count('@N@'), 1, template)
                numbers = [int(number) for number in re.findall(r'\d+', template.replace('@N@', ''))]
                self.assertEqual([number for number in numbers if 11 <= number <= 98], [], template)
                old = re.findall(r'\d+', template.split('@N@')[1].lstrip('0123456789'))
                self.assertTrue(old, template)
                fixed[f'qv4-{split}-score-3-{index:02d}'] = Counter(old)
        self.assertEqual(len(fixed), 12)
        for seed in list(range(40)) + [pool.DEFAULT_SEED]:
            seen = 0
            for case in pool.build_pool(seed):
                if case['id'] in fixed:
                    new = Counter(re.findall(r'\d+', case['request']['state'])) - fixed[case['id']]
                    self.assertEqual(sum(new.values()), 1, case['id'])
                    self.assertNotIn(next(iter(new)), fixed[case['id']], case['id'])
                    seen += 1
            self.assertEqual(seen, 12)

    # --- one read of each pack file -------------------------------------------

    def test_write_pool_reads_each_pack_once_and_pins_those_bytes(self):
        real, reads = pool.read_regular_file, []

        def record(path, limit):
            data = real(path, limit)
            reads.append((pathlib.Path(path), limit, data))
            return data
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pool, 'read_regular_file', record):
            manifest = pool.write_pool(pathlib.Path(folder) / 'pool')
        self.assertEqual(sorted(path.name for path, _, _ in reads),
                         ['agent-stage-signals-v1.json', 'triage-ci-v1.json'])
        self.assertEqual({limit for _, limit, _ in reads}, {1 << 20})
        for path, _, data in reads:
            self.assertEqual(manifest['packs'][path.stem], {'path': f'packs/{path.name}', 'sha256': sha(data)})

    def test_pack_pin_and_questions_come_from_the_same_bytes(self):
        """A pack that changes after the first read cannot give a pin for bytes that were not used."""
        real, served = pool.read_regular_file, Counter()

        def changing(path, limit):
            data = real(path, limit)
            served[pathlib.Path(path).name] += 1
            return data if served[pathlib.Path(path).name] == 1 else data + b' '
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(pool, 'read_regular_file', changing):
            manifest = pool.write_pool(pathlib.Path(folder) / 'pool')
        for pin in manifest['packs'].values():
            self.assertEqual(pin['sha256'], sha((TOOLS.parent / pin['path']).read_bytes()))
        self.assertEqual(set(served.values()), {1})

    def test_pack_loader_rejects_a_duplicate_key(self):
        real = pool.read_regular_file

        def duplicate(path, limit):
            data = real(path, limit)
            return b'{"questions":{},' + data.lstrip()[1:]
        with mock.patch.object(pool, 'read_regular_file', duplicate):
            with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
                pool.load_pack_questions()

    def test_missing_option_order_variant_on_choice_base_is_rejected(self):
        tests = self.fresh()
        variant = self.variant(tests)
        tests = [c for c in tests if c['id'] != variant['id']]
        with self.assertRaisesRegex(ValueError, 'has no option_order variant'):
            pool.validate_test_dataset(tests)

    def test_unpaired_soft_target_choice_base_is_rejected(self):
        tests = self.fresh()
        base = copy.deepcopy(next(c for c in tests if pool.case_group(c) == 'triage' and 'diagnostic' not in c))
        base['id'] = 'soft-unpaired-choice'
        base['family'] = 'soft-unpaired-choice'
        labels = list(base['targets']['cause'])
        base['targets']['cause'] = {label: (0.5 if i < 2 else 0.0) for i, label in enumerate(labels)}
        tests.append(base)
        with self.assertRaisesRegex(ValueError, 'has no option_order variant'):
            pool.validate_test_dataset(tests)

    def test_non_choice_question_cannot_spoof_escalating_class(self):
        tests = [
            c for c in self.fresh()
            if not (pool.case_group(c) == 'agent' and pool.hard_label(c['targets']['stage']) == 'critical-error')
        ]
        fake = {
            'id': 'fake-stage-score',
            'family': 'fake-stage-score',
            'split': 'test',
            'source': pool.SOURCE,
            'request': {
                'version': 1,
                'state': 'fake',
                'questions': {
                    'stage': {
                        'type': 'score',
                        'instructions': 'fake',
                        'levels': [
                            {'id': 'critical-error', 'value': 1.0, 'description': 'a'},
                            {'id': 'other', 'value': 2.0, 'description': 'b'},
                        ],
                    }
                },
            },
            'targets': {'stage': {'critical-error': 1.0, 'other': 0.0}},
        }
        tests.append(fake)
        with self.assertRaisesRegex(ValueError, 'no base case with stage: critical-error'):
            pool.validate_test_dataset(tests)

    def test_option_order_pair_rejects_mutated_sibling_question(self):
        tests = self.fresh()
        variant = self.variant(tests)
        base = self.find(tests, variant['diagnostic']['base_case_id'])
        base['request']['questions']['extra'] = {'type': 'yes_no', 'instructions': 'Original?'}
        base['targets']['extra'] = {'yes': 1.0, 'no': 0.0}
        variant['request']['questions']['extra'] = {'type': 'yes_no', 'instructions': 'Changed?'}
        variant['targets']['extra'] = {'yes': 1.0, 'no': 0.0}
        with self.assertRaisesRegex(ValueError, 'different questions'):
            pool.validate_test_dataset(tests)

    def test_failed_write_cleanup_preserves_replaced_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = pathlib.Path(folder) / 'first.json'
            second = pathlib.Path(folder) / 'second.json'
            second.write_bytes(b'already exists')
            real_write = pool.write_new_file

            def replace_first_then_fail(path, data):
                if path == target:
                    return real_write(path, data)
                target.unlink()
                target.write_bytes(b'replacement owner')
                return real_write(path, data)

            with mock.patch.object(pool, 'write_new_file', side_effect=replace_first_then_fail):
                with self.assertRaises(FileExistsError):
                    pool.write_new_files([(target, b'first'), (second, b'second')])
            self.assertEqual(target.read_bytes(), b'replacement owner')


if __name__ == '__main__':
    unittest.main()

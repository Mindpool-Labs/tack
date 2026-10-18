import hashlib
import importlib.util
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

PATH = pathlib.Path(__file__).parents[1] / 'build_fresh_evaluation_pool.py'
SPEC = importlib.util.spec_from_file_location('fresh_evaluation', PATH)
fresh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fresh)


def case(case_id, family, split, state):
    return {'id': case_id, 'family': family, 'split': split, 'source': {'kind': 'fixture'},
            'request': {'version': 1, 'state': state, 'questions': {'decision': {
                'type': 'yes_no', 'instructions': 'Is this valid?'}}},
            'targets': {'decision': {'no': 1.0, 'yes': 0.0}}}


def baseline_bytes():
    records = [case('old-train', 'old-train-family', 'train', 'train state'),
               case('old-dev', 'old-dev-family', 'development', 'dev state'),
               case('consumed-cal', 'old-cal-family', 'calibration', 'old cal state'),
               case('consumed-test', 'old-test-family', 'test', 'old test state')]
    return b''.join((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode()
                    for row in records)


class FreshEvaluationPoolTests(unittest.TestCase):
    def fixture_compose(self, public=None, synthetic=None, history=None):
        baseline = baseline_bytes()
        public = public or [case('fresh-public', 'public-family', 'calibration', 'public new')]
        synthetic = synthetic or [case('fresh-synthetic', 'synthetic-family', 'test', 'synthetic new')]
        source_bindings = {'composer': {'path': 'tools/build_fresh_evaluation_pool.py',
                                        'sha256': 'd' * 64},
                           'composer_test': {'path': 'tools/tests/test_fresh_evaluation_pool.py',
                                             'sha256': 'e' * 64}}
        return fresh.compose_pool(baseline, public, synthetic,
            {'historical_case_records': history or {}}, {'status': 'frozen'},
            {'binary_sha256': 'b' * 64, 'runtime_sources': {'sha256': 'c' * 64},
             'source_bindings': source_bindings},
            expected_baseline_sha256=hashlib.sha256(baseline).hexdigest(),
            expected_baseline_counts={'train': 1, 'development': 1,
                                      'calibration': 1, 'test': 1},
            expected_final_counts={'train': 1, 'development': 1,
                                   'calibration': 1, 'test': 1})

    def test_baseline_digest_mismatch_fails_before_composition(self):
        raw = baseline_bytes()
        with self.assertRaisesRegex(ValueError, 'baseline digest mismatch'):
            fresh.compose_pool(raw, [], [], {'historical_case_records': {}}, {}, {},
                expected_baseline_sha256='0' * 64,
                expected_baseline_counts={'train': 1, 'development': 1,
                                          'calibration': 1, 'test': 1})

    def test_retains_only_train_development_and_reports_fixed_counts(self):
        result = self.fixture_compose()
        self.assertEqual([c['split'] for c in result['cases']],
                         ['train', 'development', 'calibration', 'test'])
        self.assertEqual(result['manifest']['counts'],
                         {'train': 1, 'development': 1, 'calibration': 1, 'test': 1})
        self.assertEqual(result['manifest']['baseline']['omitted_legacy_splits'], ['calibration', 'test'])
        self.assertTrue(result['manifest']['baseline']['legacy_test_consumed'])

    def test_new_pool_id_family_and_state_collisions_with_history_fail(self):
        source_new = case('fresh-public', 'public-family', 'calibration', 'public new')
        history = {'x': {'id': 'fresh-public', 'family': 'old-family',
                         'basic_state_sha256': 'a', 'strong_state_sha256': 'b'}}
        with self.assertRaisesRegex(ValueError, 'historical case ID collision'):
            self.fixture_compose(public=[source_new], history=history)
        history = {'x': {'id': 'old-id', 'family': 'public-family',
                         'basic_state_sha256': 'a', 'strong_state_sha256': 'b'}}
        with self.assertRaisesRegex(ValueError, 'historical family collision'):
            self.fixture_compose(public=[source_new], history=history)
        helpers = fresh.load_module(fresh.ROOT / 'tools/inventory_evaluation_history.py', 'test_hist_helpers')
        basic, strong = fresh.state_hashes(source_new['request']['state'], helpers)
        history = {'x': {'id': 'old-id', 'family': 'old-family',
                         'basic_state_sha256': basic, 'strong_state_sha256': strong}}
        with self.assertRaisesRegex(ValueError, 'historical basic state collision'):
            self.fixture_compose(public=[source_new], history=history)

    def test_runtime_and_source_bindings_are_in_manifest(self):
        result = self.fixture_compose()
        self.assertEqual(result['manifest']['binary_sha256'], 'b' * 64)
        self.assertEqual(result['manifest']['runtime_sources']['sha256'], 'c' * 64)
        self.assertEqual(result['manifest']['build_provenance'], 'unverified')
        self.assertFalse(result['manifest']['quality_claim'])
        self.assertFalse(result['manifest']['training_permitted'])

    def test_runtime_source_and_binary_digests_bind_actual_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / 'Cargo.toml').write_bytes(b'workspace')
            (root / 'Cargo.lock').write_bytes(b'lock')
            source = root / 'crates/demo/src/lib.rs'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'pub fn answer() {}')
            first = fresh.runtime_source_identity(root)
            source.write_bytes(b'pub fn answer() { }')
            second = fresh.runtime_source_identity(root)
            self.assertNotEqual(first['sha256'], second['sha256'])
            binary = root / 'tack'
            binary.write_bytes(b'native bytes')
            self.assertEqual(fresh.binary_sha256(binary), hashlib.sha256(b'native bytes').hexdigest())

    def test_fixed_gate_source_pin_rejects_altered_bytes(self):
        pin = {'path': 'tools/check_development_gates.py', 'sha256': 'a' * 64}
        with self.assertRaisesRegex(ValueError, 'fixed gate source pin mismatch'):
            fresh.verify_fixed_gate_source(b'altered gate source', pin)

    def test_composer_and_its_test_are_bound_as_producer_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / 'builder.py').write_bytes(b'builder bytes')
            (root / 'test_builder.py').write_bytes(b'test bytes')
            bindings = fresh.source_file_bindings(root, {
                'composer': 'builder.py', 'composer_test': 'test_builder.py'})
            result = self.fixture_compose()
            self.assertEqual(bindings['composer']['sha256'],
                             hashlib.sha256(b'builder bytes').hexdigest())
            self.assertEqual(bindings['composer_test']['sha256'],
                             hashlib.sha256(b'test bytes').hexdigest())
            self.assertEqual(result['manifest']['source_bindings']['composer']['sha256'], 'd' * 64)
            self.assertEqual(result['manifest']['source_bindings']['composer_test']['sha256'], 'e' * 64)

    def test_native_nonzero_exit_fails_and_removes_ephemeral_dataset(self):
        called = {}
        with tempfile.TemporaryDirectory() as temporary:
            binary = pathlib.Path(temporary) / 'tack'
            binary.write_bytes(b'fixed native bytes')

            def runner(argv, **kwargs):
                called['path'] = pathlib.Path(argv[-1])
                self.assertTrue(called['path'].exists())
                return SimpleNamespace(returncode=2, stdout=b'', stderr=b'invalid data')

            with self.assertRaisesRegex(ValueError, 'native validation failed'):
                fresh.validate_native(binary, b'{}\n', hashlib.sha256(binary.read_bytes()).hexdigest(),
                                      runner=runner)
        self.assertFalse(called['path'].exists())

    def test_binary_replacement_during_validation_breaks_digest_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = pathlib.Path(temporary) / 'tack'
            binary.write_bytes(b'original binary')
            expected = hashlib.sha256(binary.read_bytes()).hexdigest()
            called = {}

            def runner(argv, **kwargs):
                called['dataset'] = pathlib.Path(argv[-1])
                binary.write_bytes(b'replaced binary')
                return SimpleNamespace(returncode=0, stdout=b'ok', stderr=b'')

            with self.assertRaisesRegex(ValueError, 'binary changed during native validation'):
                fresh.validate_native(binary, b'{}\n', expected, runner=runner)
            self.assertFalse(called['dataset'].exists())


if __name__ == '__main__':
    unittest.main()

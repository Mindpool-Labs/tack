import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_forward_parity as parity


class ForwardParityTests(unittest.TestCase):
    def test_json_answer_encoding_preserves_literal_marker_and_escapes(self):
        label = 'Café "\\<|im_end|>\n'
        encoded = parity.encoded_json(label)
        self.assertNotIn('<', encoded)
        self.assertNotIn('>', encoded)
        self.assertEqual(json.loads(encoded), label)

    def test_comparison_gate_rejects_missing_nonfinite_and_wrong_values(self):
        self.assertAlmostEqual(parity.compare_vectors([1.0], [1.00001], 0.0001, 'fixture'), 0.00001)
        for actual, expected in [([], []), ([1.0], []), ([float('nan')], [1.0]), ([1.0], [float('inf')]), ([1.0], [2.0])]:
            with self.assertRaises(ValueError):
                parity.compare_vectors(actual, expected, 0.0001, 'fixture')

    def test_fixtures_keep_repeat_identical_and_variants_explicit(self):
        base, repeated, reordered, changed = parity.fixtures()
        self.assertEqual(repeated['questions']['choice'], base['questions']['choice'])
        self.assertEqual(repeated['state'], base['state'])
        expected = copy.deepcopy(repeated)
        expected['questions']['choice']['options'].reverse()
        self.assertEqual(reordered, expected)
        self.assertEqual(changed['state'], base['state'])
        self.assertNotEqual(changed['questions']['yes_no'], base['questions']['yes_no'])

    def test_wide_fixture_keeps_all_77_labels(self):
        requests = parity.fixtures(wide_labels=True)
        options = requests[-1]['questions']['wide']['options']
        self.assertEqual(len(options), 77)
        self.assertEqual(len({option['id'] for option in options}), 77)
        self.assertEqual(requests[:4], parity.fixtures())

    def test_cache_comparison_rejects_contamination(self):
        reference = {'inputs': [{'prepared': {'tokens': [1]}, 'questions': [{'score': 0.25}]}]}
        parity.compare_cached(reference, copy.deepcopy(reference))
        for change in ['prepared', 'questions']:
            cached = copy.deepcopy(reference)
            cached['inputs'][0][change] = []
            with self.assertRaises(ValueError):
                parity.compare_cached(reference, cached)

    def test_backend_comparison_enforces_fixed_gates_and_identity(self):
        label = {'label_id': 'yes', 'token_ids': [3, 9], 'probability': 0.5,
                 'target_logits': [1.0, 2.0], 'token_log_probabilities': [-1.0, -2.0], 'log_score': -3.0}
        reference = {'inputs': [{'prepared': {'tokens': [1]}, 'questions': [
            {'question_id': 'q', 'top_label': 'yes', 'labels': [label]}]}]}
        parity.compare_backends(reference, copy.deepcopy(reference))
        close = copy.deepcopy(reference)
        close['inputs'][0]['questions'][0]['labels'][0]['probability'] += 0.00001
        parity.compare_backends(reference, close)
        for field, value in [('probability', 0.6), ('target_logits', [1.01, 2.0]),
                             ('token_log_probabilities', [-1.01, -2.0]), ('log_score', -3.01),
                             ('token_ids', [4, 9]), ('label_id', 'other')]:
            wrong = copy.deepcopy(reference)
            wrong['inputs'][0]['questions'][0]['labels'][0][field] = value
            with self.assertRaises(ValueError):
                parity.compare_backends(reference, wrong)
        wrong = copy.deepcopy(reference)
        wrong['inputs'][0]['questions'][0]['top_label'] = 'no'
        with self.assertRaises(ValueError):
            parity.compare_backends(reference, wrong)


if __name__ == '__main__':
    unittest.main()

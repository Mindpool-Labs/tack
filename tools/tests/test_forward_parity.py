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


if __name__ == '__main__':
    unittest.main()

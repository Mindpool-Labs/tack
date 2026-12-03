from pathlib import Path
import sys
import unittest
import json
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_development_admission as admission


class DevelopmentAdmissionTests(unittest.TestCase):
    def test_jsonl_delimiters_preserve_unicode_separators_and_optional_final_newline(self):
        records = [{'state': 'first\u2028second\u2029third\u0085fourth'}, {'state': 'other'}]
        text = '\n'.join(json.dumps(record, ensure_ascii=False) for record in records)
        for ending in ['', '\n', '\r\n']:
            self.assertEqual(admission.parse_records((text + ending).encode()), records)
        with self.assertRaises(json.JSONDecodeError):
            admission.parse_records((text.replace('\n', '\n\n')).encode())

    def test_filters_other_splits_before_request_access(self):
        selected = {'id': 'dev', 'split': 'development', 'request': 'sentinel'}
        records = [{'split': split} for split in ['train', 'calibration', 'test']] + [selected]
        self.assertEqual(admission.development_cases(records), [selected])
        with self.assertRaisesRegex(ValueError, 'no development'):
            admission.development_cases(records[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            admission.development_cases([selected, selected])

    def test_retains_all_ordered_choice_score_and_yes_no_labels(self):
        self.assertEqual(admission.answer_ids({'type': 'choice', 'options': [{'id': 'b'}, {'id': 'a'}]}), ['b', 'a'])
        self.assertEqual(admission.answer_ids({'type': 'score', 'levels': [{'id': 'low'}, {'id': 'high'}]}), ['low', 'high'])
        self.assertEqual(admission.answer_ids({'type': 'yes_no'}), ['no', 'yes'])

    def test_answer_admission_rejects_special_collision_and_over_budget_encodings(self):
        class Tokenizer:
            def __init__(self, rows):
                self.rows = iter(rows)

            def encode(self, text, add_special_tokens):
                self.asserted_text = text
                if add_special_tokens or '<' in text or '>' in text:
                    raise AssertionError('incorrect answer encoding')
                return SimpleNamespace(ids=next(self.rows))

        question = {'type': 'choice', 'options': [{'id': '<|im_end|>'}, {'id': 'other'}]}
        self.assertEqual(admission.answer_lengths(Tokenizer([[1], [2, 3]]), question, 9, {9}), [2, 3])
        for rows, reason in [([[], [1]], 'empty'), ([[9], [1]], 'special'), ([[1], [1]], 'identical'), ([[1]*256, [2]], '256')]:
            with self.assertRaisesRegex(ValueError, reason):
                admission.answer_lengths(Tokenizer(rows), question, 9, {9})
        self.assertEqual(admission.answer_lengths(Tokenizer([[1]*255, [2]]), question, 9, {9})[0], 256)


if __name__ == '__main__':
    unittest.main()

"""External fixture oracles for the known-history inventory."""
import importlib.util
import pathlib
import tempfile
import unittest
from unittest import mock

PATH = pathlib.Path(__file__).parents[1] / 'inventory_evaluation_history.py'
SPEC = importlib.util.spec_from_file_location('inventory', PATH)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class InventoryTests(unittest.TestCase):
    def test_normalizers(self):
        self.assertEqual(m.basic('  Ａ  Straße—Pay_42!  '), 'ａ straße—pay_42!')
        self.assertEqual(m.strong('  Ａ  Straße—Pay_42!  '), 'a strasse pay 42')
        self.assertEqual(m.strong('cash card balance'), 'cash card balance')
        self.assertEqual(m.strong('café 中文 １２'), 'café 中文 12')

    def test_state_identity_ignores_aliases(self):
        a = {'id': 'old', 'source': {'dataset': 'old'}, 'request': {'state': 'Pay, now!'}}
        b = {'id': 'renamed', 'source': {'dataset': 'alias'}, 'request': {'state': 'PAY now'}}
        self.assertEqual(m.state_identity(a['request']['state'], m.strong),
                         m.state_identity(b['request']['state'], m.strong))
        self.assertEqual(m.leaves({'nested': ['pay now', 3]}), ['pay now'])

    def test_overlap_dedupe_and_retention(self):
        rows = [{'text': s, 'category': 'x'} for s in ['PAY now', 'pay NOW', 'fresh words', 'a-b']]
        result = m.screen(rows, ['a b'], ['pay now'])
        self.assertEqual(result['eligible_before_strong_exclusions'], 2)
        self.assertEqual(result['clean_rows'], 1)
        r = result['rows']
        self.assertEqual(r[1]['duplicate_of_row_index'], 1)
        self.assertTrue(r[3]['official_overlap_strong'])
        self.assertFalse(r[2]['excluded'])
        self.assertTrue(r[0]['history_basic_exact'])

    def test_transitive_component_taint(self):
        # Adjacent sets have Jaccard 4/5; endpoints have 3/5.
        rows = [{'text': s, 'category': 'x'} for s in
                ['alpha beta gamma delta', 'alpha beta gamma delta echo',
                 'beta gamma delta echo', 'separate clean text']]
        result = m.screen(rows, [], ['alpha beta gamma delta'])
        self.assertEqual([r['excluded'] for r in result['rows']], [True, True, True, False])
        self.assertEqual(len({r['component_id'] for r in result['rows'][:3]}), 1)

    def test_strong_identical_component(self):
        result = m.screen([{'text': 'a-b', 'category': 'x'},
                           {'text': 'A B', 'category': 'x'}], [], [])
        self.assertEqual(result['rows'][0]['component_id'], result['rows'][1]['component_id'])

    def test_duplicate_json_keys(self):
        with self.assertRaises(ValueError):
            m.strict_json('{"a":1,"a":2}')
        with self.assertRaises(ValueError):
            m.strict_json('{"a":NaN}')

    def test_input_pins_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / 'input'
            p.write_bytes(b'abc')
            pin = m.file_pin(p)
            self.assertEqual(pin['sha256_raw'], 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
            m.verify_pin(pin)
            p.write_bytes(b'abd')
            with self.assertRaises(ValueError):
                m.verify_pin(pin)
            p.unlink()
            with self.assertRaises(FileNotFoundError):
                m.verify_pin(pin)

    def test_canonical_reproduction(self):
        self.assertEqual(m.encode({'b': 2, 'a': 1}), b'{"a":1,"b":2}\n')
        self.assertEqual(m.encode({'a': 1, 'b': 2}), m.encode({'b': 2, 'a': 1}))

    def test_consumed_test_deduplicates_raw_records(self):
        records = [{'id': str(i), 'split': 'test', 'request': {'state': str(i)}}
                   for i in range(784)]
        self.assertEqual(len(m.consumed_tests(records + records)), 784)

    def test_failed_assertion_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / 'inventory.json'
            out.write_bytes(b'prior invalid inventory')
            with mock.patch.object(m, 'OUT', out), mock.patch.object(
                    m, 'build', side_effect=ValueError('invariant failure')), mock.patch(
                    'sys.argv', ['inventory', '--publish', '--expect-sha256', 'wrong']):
                with self.assertRaisesRegex(ValueError, 'invariant failure'):
                    m.main()
            self.assertEqual(out.read_bytes(), b'prior invalid inventory')
            self.assertEqual(list(pathlib.Path(tmp).iterdir()), [out])

    def test_symlink_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target, link = pathlib.Path(tmp) / 'target', pathlib.Path(tmp) / 'link'
            target.write_bytes(b'data')
            link.symlink_to(target)
            with self.assertRaises(OSError):
                m.file_pin(link)


if __name__ == '__main__':
    unittest.main()

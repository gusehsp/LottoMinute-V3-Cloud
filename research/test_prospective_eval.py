import copy
import json
import tempfile
import unittest
from pathlib import Path

from prospective_eval import control, evaluate, read_result, registration_hash, validate_registration

RECORD = json.loads((Path(__file__).parent/'prospective'/'round_1255.json').read_text(encoding='utf-8'))


class ProspectiveTests(unittest.TestCase):
    def test_registration_and_uniform_control_replay(self):
        validate_registration(RECORD)
        self.assertEqual(control(RECORD['control_seed']), RECORD['control'])

    def test_tampering_detected(self):
        r = copy.deepcopy(RECORD)
        r['research'][0][0] = 4
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            validate_registration(r)

    def test_control_tampering_even_rehashed(self):
        r = copy.deepcopy(RECORD)
        r['control'][0][0] = 2
        r['registration_sha256'] = registration_hash(r)
        with self.assertRaisesRegex(ValueError, 'seed'):
            validate_registration(r)

    def test_late_registration_rejected(self):
        r = copy.deepcopy(RECORD)
        r['registered_at_utc'] = r['freeze_deadline_utc']
        r['registration_sha256'] = registration_hash(r)
        with self.assertRaisesRegex(ValueError, 'deadline'):
            validate_registration(r)

    def test_rank_one_synthetic(self):
        result = evaluate(RECORD, [2,3,20,25,26,28], 45)
        self.assertTrue(result['target_hit'])
        self.assertEqual(result['research']['first'], 1)
        self.assertEqual(result['research']['second'], 0)

    def test_rank_two_synthetic(self):
        result = evaluate(RECORD, [2,3,20,25,26,45], 28)
        self.assertTrue(result['target_hit'])
        self.assertEqual(result['research']['second'], 1)
        self.assertEqual(result['research']['first'], 0)

    def test_four_plus_bonus_is_not_second(self):
        result = evaluate(RECORD, [2,3,20,25,44,45], 28)
        self.assertFalse(result['target_hit'])
        self.assertEqual(result['research']['four_plus_bonus_not_rank2'], 1)
        self.assertEqual(result['research']['second'], 0)

    def test_no_result_is_pending_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'draws.csv'
            p.write_text('round,date,main_1,main_2,main_3,main_4,main_5,main_6,bonus\n1254,20261212,24,33,36,39,41,43,23\n')
            with self.assertRaisesRegex(ValueError, 'exactly one result'):
                read_result(p, 1255, '2026-12-19')

    def test_invalid_draw_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Invalid official result'):
            evaluate(RECORD, [2,2,20,25,26,28], 45)


if __name__ == '__main__':
    unittest.main()

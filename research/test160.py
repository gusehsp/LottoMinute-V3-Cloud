"""V16.0 guards. No published draw or registration is written."""
from gate160 import *
import tempfile,unittest

class Guards(unittest.TestCase):
    def test_bins(self):
        self.assertEqual([bucket(x) for x in (None,0,1,2,3,4,7,8,15,16,99)],
                         [-1,0,1,2,2,3,3,4,4,5,5])
    def test_registration_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            path=d/'round_1257.json'
            path.write_bytes((source/path.name).read_bytes())
            before=datetime(2026,12,31,tzinfo=timezone.utc)
            later=datetime(2027,1,3,tzinfo=timezone.utc)
            self.assertTrue(prospective(d,before)['status'].startswith('pending'))
            self.assertTrue(prospective(d,later)['status'].startswith('pending'))
            (d/'verified_draw_1257.csv').write_text('incomplete')
            self.assertTrue(prospective(d,later)['status'].startswith('pending'))
            (d/'settlement_1257.json').write_text('{"source_confirmation":"unconfirmed"}')
            with self.assertRaises(ValueError):
                prospective(d,later)
            obj=read(path)
            obj['research'][0][0]=0
            path.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                prospective(d,before)

if __name__=='__main__':
    source=Path(sys.argv.pop(1))
    unittest.main()

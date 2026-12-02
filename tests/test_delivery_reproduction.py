"""Preprocessing boundary, final-test gating, and baseline-selection checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import prepare_inputs as prep
from final_test_baseline import score_majority


class DeliveryChecks(unittest.TestCase):
    def test_session_tails_and_exact_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'raw.txt'
            line='1.0 1 0.001 -0.000 2 3 4 5 6 7 8 \n'
            p.write_text(line*51)
            rows,info=prep.session_rows(p,'20260101000000-1km-D1-NORMAL2-SECONDARY')
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['label'],'NORMAL')
            self.assertEqual(info['discarded'],1)
            import ast
            self.assertEqual(ast.literal_eval(rows[0]['data'])[0],line.split(maxsplit=2)[2])
            p.write_text(line*49)
            self.assertEqual(len(prep.session_rows(p,'20260101000000-1km-D1-DROWSY-SECONDARY')[0]),0)

    def test_invalid_or_nonfinite_rows_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'raw.txt'
            for row in ['0 1 2\n','0 1 nan 1 2 3 4 5 6 7 8\n']:
                p.write_text(row)
                with self.assertRaises(ValueError):
                    prep.session_rows(p,'20260101000000-1km-D1-NORMAL-SECONDARY')

    def test_development_discovery_never_enters_d6(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for driver,sessions in prep.ws.EXPECTED_SESSIONS.items():
                for session in sessions:
                    p=root/f'D{driver}'/session;p.mkdir(parents=True)
                    (p/'RAW_ACCELEROMETERS.txt').touch()
            (root/'D6').mkdir()
            original=prep.os.scandir
            def guarded(path):
                if Path(path).name=='D6':
                    raise AssertionError('D6 directory entered')
                return original(path)
            with patch.object(prep.os,'scandir',side_effect=guarded):
                self.assertEqual(len(prep.discover([root],'development')),35)

    def test_final_requires_matching_checkpoints_before_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'protocol.json'
            p.write_text(json.dumps(dict(d6_loaded_during_training=False,window_samples=50,
                train_drivers=[f'D{i}' for i in range(1,6)],
                model_sha256={'random_forest':'wrong','gradient_boosting':'wrong'})))
            with patch.object(prep,'discover',side_effect=AssertionError('Discovery must not run')):
                with self.assertRaises(FileNotFoundError):
                    prep.generate([],Path(tmp)/'out','final',p,Path(tmp))
                for name in ('random_forest', 'gradient_boosting'):
                    (Path(tmp)/f'{name}.pkl').write_bytes(b'unmatched checkpoint')
                with self.assertRaisesRegex(ValueError, 'Frozen checkpoint mismatch'):
                    prep.generate([],Path(tmp)/'out','final',p,Path(tmp))

    def test_existing_inputs_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'train/D1traindata50.csv';p.parent.mkdir()
            p.write_text('sentinel')
            with self.assertRaises(FileExistsError):
                prep.generate([],tmp)
            self.assertEqual(p.read_text(),'sentinel')

    def test_baseline_class_comes_only_from_training(self):
        label,cm,metrics=score_majority([8,1,1],['AGGRESSIVE']*9+['NORMAL'])
        self.assertEqual(label,'NORMAL')
        self.assertEqual(cm[:,0].tolist(),[1,0,9])
        self.assertAlmostEqual(metrics['accuracy'],.1)
        self.assertAlmostEqual(metrics['macro_f1'],(2/11)/3)
        label,_,_=score_majority([1,8,1],['NORMAL']*10)
        self.assertEqual(label,'DROWSY')


if __name__=='__main__':
    unittest.main(verbosity=2)


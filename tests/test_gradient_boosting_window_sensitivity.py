"""Check window feature compatibility and final-test exclusion."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import gradient_boosting_window_sensitivity as study


class WindowStudyTests(unittest.TestCase):
    def test_feature_definitions_and_order_at_all_lengths(self):
        rng=np.random.default_rng(42)
        for length in (20,50,70):
            built=dict(samples=rng.normal(size=(10,length,9)),
                       driver=np.repeat(np.arange(1,6),2),label=np.tile(['NORMAL','DROWSY'],5))
            X,y,groups=study.inputs(built)
            self.assertEqual(X.shape,(10,45))
            self.assertEqual(list(X.columns),study.gb.original_gb.feature_names())
            for i,window in enumerate(built['samples']):
                np.testing.assert_array_equal(X.iloc[i],study.gb.original_gb.extract_features(window))
            np.testing.assert_array_equal(y,built['label'])
            self.assertEqual(set(groups),set(study.gb.DRIVERS))

    def test_invalid_driver_and_shape_rejected(self):
        for drivers,length in [(np.array([1,2,3,4,6]),50),(np.arange(1,6),30)]:
            with self.assertRaises(ValueError):
                study.inputs(dict(samples=np.zeros((5,length,9)),driver=drivers,label=np.repeat('NORMAL',5)))

    def test_all_final_data_model_and_result_paths_blocked(self):
        paths=['data/validation/D6validationdata50.csv','data/final_models/random_forest.pkl',
               'data/final_models_random_search/gradient_boosting.pkl',
               'results/final_test/summary.json','results/final_test_random_search/summary.json']
        for name in paths:
            for event in ['open','os.listdir','os.scandir']:
                with self.assertRaises(PermissionError):
                    study.reject_test_access(event,(str(ROOT/name),))
        study.reject_test_access('open',(str(ROOT/'data/train/D1traindata50.csv'),))


if __name__=='__main__':unittest.main()

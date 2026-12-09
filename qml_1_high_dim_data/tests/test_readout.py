"""Verify frozen quantum features, calibration boundaries and reproducible readouts."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from artifacts import experiment_paths, read_npz
from core import METRICS, development_split
from experiments import run_experiment
from readout import load_readout_results, readout_analysis, logistic_predictions


class ReadoutTests(unittest.TestCase):
    def test_saved_readouts_restore_without_fitting(self):
        with patch.object(LogisticRegression, 'fit', side_effect=AssertionError('Unexpected fitting')):
            tables = readout_analysis(experiment_paths(ROOT))
        self.assertEqual(len(tables['readout_folds']), 15)
        self.assertLessEqual(tables['readout_verification']['Maximum feature error'].max(), 1e-8)
        self.assertAlmostEqual(tables['readout_summary'].iloc[2]['Balanced Accuracy mean'], .9195046439628483)
        self.assertEqual(tables['readout_differences']['Multi Better Folds'].tolist(), [2, 2])
        self.assertEqual(tables['readout_differences']['Multi Worse Folds'].tolist(), [3, 1])
        np.testing.assert_array_equal(logistic_predictions([[0], [1]], np.array([1.]), [0.]), [0, 1])

    def test_reproduction_calibrates_only_on_saved_validation_features(self):
        published = experiment_paths(ROOT)
        reference = pd.read_csv(published['multi_observable_readout'] / 'all_fold_metrics.csv')
        original_fit = LogisticRegression.fit
        calls = []

        def checked_fit(model, X, y):
            fold = len(calls) // 2 + 1
            saved = read_npz(published['multi_observable_readout'] / f'fold_{fold}_readout.npz')
            columns = [0] if len(calls) % 2 == 0 else [0, 1, 2, 3]
            np.testing.assert_allclose(X, saved['Z_validation'][:, columns], atol=1e-8, rtol=0)
            np.testing.assert_array_equal(y, saved['y_validation'])
            calls.append(fold)
            return original_fit(model, X, y)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'results/notebook_01/pca_cross_validation'
            shutil.copytree(published['cross_validation'], source)
            (root / 'configs').mkdir()
            (root / 'configs/experiment_runs.json').write_text(json.dumps(
                {'cross_validation': source.relative_to(root).as_posix()}))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
            with patch.object(LogisticRegression, 'fit', checked_fit), patch(
                    'core.train_pqc', side_effect=AssertionError('Unexpected quantum training')):
                run = run_experiment(root, {'experiment': 'multi_observable_readout'})
            self.assertEqual(len(calls), 10)
            self.assertRegex(run.name, r'^\d{8}_\d{6}$')
            self.assertEqual(run.parent, root / 'results/notebook_04/multi_observable_readout')
            _, actual, _ = load_readout_results({'cross_validation': source, 'multi_observable_readout': run},
                                               verify_quantum=False)
            np.testing.assert_allclose(actual[METRICS], reference[METRICS], atol=1e-12, rtol=0)
            _, development, test = development_split()
            for fold in range(1, 6):
                indices = read_npz(run / f'fold_{fold}_indices.npz')
                fitting, calibration, evaluation = [set(indices[key]) for key in
                    ['fitting_indices', 'calibration_indices', 'evaluation_indices']]
                self.assertEqual((len(fitting), len(calibration), len(evaluation)), (291, 73, 91))
                self.assertFalse(fitting & calibration or fitting & evaluation or calibration & evaluation)
                self.assertEqual(fitting | calibration | evaluation, set(development))
                self.assertFalse((fitting | calibration | evaluation) & set(test))
                saved = read_npz(published['multi_observable_readout'] / f'fold_{fold}_readout.npz')
                fitted = read_npz(run / f'fold_{fold}_readout.npz')
                for name in ['single_coefficients', 'multi_coefficients', 'single_intercept', 'multi_intercept']:
                    np.testing.assert_allclose(fitted[name], saved[name], atol=1e-10, rtol=0)
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()})
            with self.assertRaises(ValueError):
                run_experiment(root, {'experiment': 'multi_observable_readout'}, resume=run)


if __name__ == '__main__':
    unittest.main()

"""Check supervised preprocessing, recorded metrics and independent CLI reproduction."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from artifacts import experiment_paths, read_npz
from core import METRICS, development_split
from compression import (REPRESENTATIONS, prepare_compression_fold, compression_pipeline,
                         compression_analysis, PLSTransformer)
from experiments import run_experiment


class CompressionTests(unittest.TestCase):
    def test_preprocessing_uses_only_inner_training(self):
        data, development, test = development_split()
        paths = experiment_paths(ROOT)
        for fold in range(1, 6):
            for method in REPRESENTATIONS:
                with self.subTest(fold=fold, method=method):
                    prepared = prepare_compression_fold(fold, method)
                    fit, val, outer = [set(prepared[key]) for key in ['train_indices', 'val_indices', 'eval_indices']]
                    self.assertEqual((len(fit), len(val), len(outer)), (291, 73, 91))
                    self.assertFalse(fit & val or fit & outer or val & outer)
                    self.assertEqual(fit | val | outer, set(development))
                    self.assertFalse((fit | val | outer) & set(test))
                    changed = dict(data)
                    changed['data'] = data.data.copy()
                    changed['target'] = data.target.copy()
                    outside = np.array(sorted(val | outer | set(test)))
                    changed['data'][outside] += 1000
                    # Preserve split labels so the same fitting partition is tested.
                    from sklearn.utils import Bunch
                    with patch('compression.development_split', return_value=(Bunch(**changed), development, test)):
                        other = prepare_compression_fold(fold, method)
                    np.testing.assert_array_equal(prepared['X_train'], other['X_train'])
                    if method != 'PCA':
                        saved = compression_pipeline(paths, fold, method)
                        for label in ['train', 'val', 'eval']:
                            np.testing.assert_allclose(saved.transform(data.data[prepared[f'{label}_indices']]),
                                                       prepared[f'X_{label}'], atol=1e-10, rtol=0)
                        if method == 'PLS':
                            self.assertIsInstance(saved.named_steps['representation'], PLSTransformer)

    def test_classical_reproduction_matches_all_recorded_folds(self):
        expected = pd.read_csv(experiment_paths(ROOT)['supervised_compression_benchmark'] / 'classical_fold_metrics.csv')
        spec = {'experiment': 'supervised_compression', 'study': 'benchmark'}
        with TemporaryDirectory() as temporary:
            path = run_experiment(temporary, spec)
            actual = pd.read_csv(path / 'fold_metrics.csv')
            keys = ['Fold', 'Representation', 'Classifier']
            np.testing.assert_allclose(actual.set_index(keys).sort_index()[METRICS],
                                       expected.set_index(keys).sort_index()[METRICS], atol=1e-12, rtol=0)
            data, development, test = development_split()
            for file in path.glob('fold_*/*/*/evaluation.npz'):
                saved = read_npz(file)
                self.assertEqual(len(saved['fit_indices']), 291)
                self.assertFalse(set(saved['fit_indices']) & set(saved['evaluation_indices']))
                self.assertFalse(set(saved['evaluation_indices']) & set(test))
                prep = joblib.load(file.parent / 'preprocessing.joblib')
                model = joblib.load(file.parent / 'model.joblib')
                np.testing.assert_array_equal(model.predict(prep.transform(data.data[saved['evaluation_indices']])),
                                              saved['predictions'])

    def test_pilot_training_persistence_and_resume(self):
        spec = {'experiment': 'supervised_compression', 'study': 'pilot',
                'training': {'epochs': 1, 'batch_size': 8}}
        with TemporaryDirectory() as temporary:
            path = run_experiment(temporary, spec)
            self.assertRegex(path.name, r'^\d{8}_\d{6}$')
            for file in path.glob('fold_*/*/*/evaluation.npz'):
                saved = read_npz(file)
                self.assertEqual(len(saved['fit_indices']), 24)
                self.assertEqual(len(saved['preprocessing_fit_indices']), 291)
                self.assertEqual(len(saved['validation_indices']), 12)
                self.assertTrue(set(saved['fit_indices']) <= set(saved['preprocessing_fit_indices']))
                model = read_npz(file.parent / 'model.npz')
                self.assertEqual(model['weights'].shape, (3, 4, 3))
                self.assertEqual(len(model['train_loss']), 1)
            with patch('compression.train_pqc', side_effect=AssertionError('Completed models must not retrain')):
                self.assertEqual(run_experiment(temporary, spec, path), path)
            file = next(path.glob('fold_*/*/*/model.npz'))
            file.write_bytes(file.read_bytes() + b'changed')
            with self.assertRaises(ValueError):
                run_experiment(temporary, spec, path)

    def test_saved_summaries_do_not_fit_classifiers(self):
        with patch('compression.train_pqc', side_effect=AssertionError('No training')), patch(
                'compression.LogisticRegression.fit', side_effect=AssertionError('No fitting')), patch(
                'compression.SVC.fit', side_effect=AssertionError('No fitting')):
            tables = compression_analysis(experiment_paths(ROOT), verify_quantum=False)
        self.assertEqual(len(tables['compression_folds']), 15)
        self.assertEqual(len(tables['compression_benchmark']), 45)
        self.assertAlmostEqual(tables['compression_cv_summary'].loc['ANOVA', 'Balanced Accuracy mean'], .9319917440660475)
        self.assertEqual(len(tables['compression_project_comparison']), 7)


if __name__ == '__main__':
    unittest.main()

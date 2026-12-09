"""Check compact circuits, saved evidence and resumable development runs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from core import (METRICS, TrainingConfig, development_split, outer_folds, inner_split,
    make_compact_pca_circuit, prepare_compact_cv_fold, circuit_outputs, circuit_resources,
    classify, evaluate, select_quantum_threshold, train_pqc)
from artifacts import (experiment_paths, read_npz, load_compact_training, load_compact_seeds,
    compact_cv_model, load_compact_cv, verify_compact_training)
from analysis import compact_analysis
from experiments import run_experiment


class CompactPcaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = experiment_paths(ROOT)
        cls.data, cls.dev, cls.test = development_split()
        cls.X, cls.y = cls.data.data[cls.dev], cls.data.target[cls.dev]
        cls.folds = outer_folds(cls.X, cls.y)

    def test_circuit_encoding_gradient_and_resources(self):
        weights = pnp.array(np.random.default_rng(42).normal(0, .1, (2, 4, 3)), requires_grad=True)
        for n in [4, 6, 8]:
            circuit = make_compact_pca_circuit(n)
            x = np.linspace(-1, 1, n)
            gradient = qml.grad(lambda w: circuit(x, w))(weights)
            self.assertEqual(gradient.shape, (2, 4, 3))
            self.assertTrue(np.isfinite(gradient).all())
            resources = circuit_resources(circuit, x, weights)
            self.assertEqual(resources['Gates'], 32 + n)
            self.assertEqual(resources['Parameters'], 24)
            self.assertEqual(resources['CNOT'], 8)
            self.assertEqual(resources['Depth'], 15 if n == 4 else 16)
            tape = qml.workflow.construct_tape(circuit)(x, weights)
            self.assertEqual([o.name for o in tape.operations].count('RY'), n)
        with self.assertRaises(ValueError):
            make_compact_pca_circuit(5)

    def test_training_and_all_seed_models(self):
        entries = load_compact_training(self.paths)
        train, _ = self.folds[0]
        _, X_val, _, y_val = inner_split(self.X[train], self.y[train])
        verify_compact_training(entries, X_val, y_val)
        recorded = pd.read_csv(self.paths['compact_pca_seeds'] / 'seed_metrics.csv')
        for (n, seed), model in load_compact_seeds(self.paths).items():
            scores = circuit_outputs(make_compact_pca_circuit(n), model['weights'], entries[n]['preprocessor'].transform(X_val))
            threshold, _ = select_quantum_threshold(y_val, scores)
            row = recorded.loc[(recorded['PCA Components'] == n) & (recorded['Seed'] == seed)].iloc[0]
            self.assertAlmostEqual(threshold, row['Threshold'])
            self.assertEqual(int(model['best_epoch']), int(np.argmin(model['val_loss'])) + 1)
            np.testing.assert_allclose(list(evaluate(y_val, classify(scores, threshold)).values()), row[METRICS].to_numpy(dtype=float), atol=1e-12)

    def test_all_ten_cv_restorations_and_fold_boundaries(self):
        table = load_compact_cv(self.paths)
        self.assertEqual(len(table), 10)
        for fold, (train, outer) in enumerate(self.folds, 1):
            for n in [4, 8]:
                unit = self.paths['compact_pca_cross_validation'] / f'fold_{fold}/pca_{n}'
                saved = read_npz(unit / 'evaluation.npz')
                prep = joblib.load(unit / 'preprocessing.joblib')
                expected = prepare_compact_cv_fold(self.X, self.y, train, outer, n)
                self.assertFalse(set(expected['fit_indices']) & set(outer))
                self.assertFalse(set(expected['validation_indices']) & set(outer))
                np.testing.assert_array_equal(saved['outer_eval_indices'], outer)
                np.testing.assert_allclose(prep.transform(self.X[outer]), expected['X_eval'], rtol=0, atol=1e-10)
                model = compact_cv_model(self.paths, fold, n)
                for indices, prefix in [(expected['validation_indices'], 'validation'), (outer, 'outer')]:
                    scores = circuit_outputs(make_compact_pca_circuit(n), model['weights'], prep.transform(self.X[indices]))
                    np.testing.assert_allclose(scores, saved[prefix + '_outputs'], rtol=0, atol=1e-10)
                    np.testing.assert_array_equal(self.y[indices], saved[prefix + '_labels'])

    def test_pilot_matches_recorded_rounded_losses(self):
        entries = load_compact_training(self.paths)
        summary = pd.read_csv(self.paths['compact_pca_pilot'] / 'recorded_summary.csv').set_index('PCA Components')
        for n in [4, 6, 8]:
            prepared = prepare_compact_cv_fold(self.X, self.y, *self.folds[0], n,
                                               preprocessor=entries[n]['preprocessor'])
            fit, _ = train_test_split(np.arange(291), train_size=24, stratify=prepared['y_train'], random_state=42)
            val, _ = train_test_split(np.arange(73), train_size=12, stratify=prepared['y_val'], random_state=42)
            model = train_pqc(prepared['X_train'][fit], prepared['y_train'][fit],
                              prepared['X_val'][val], prepared['y_val'][val],
                              TrainingConfig(n_layers=2, epochs=2, batch_size=8), make_compact_pca_circuit(n))
            np.testing.assert_allclose([model['train_loss'][0], model['train_loss'][-1], model['val_loss'].min()],
                summary.loc[n, ['Initial Training MSE', 'Final Training MSE', 'Best Validation MSE']].to_numpy(dtype=float),
                atol=.00005, rtol=0)
            self.assertEqual(int(model['best_epoch']), summary.loc[n, 'Best Epoch'])

    def test_saved_benchmark_consistency(self):
        tables = compact_analysis(self.paths)
        saved = pd.read_csv(self.paths['compact_pca_benchmark'] / 'performance_comparison.csv').set_index('Model')
        np.testing.assert_allclose(tables['compact_performance'].loc[saved.index, METRICS + ['BA Std']],
                                   saved[METRICS + ['BA Std']], atol=1e-12)
        self.assertGreater(tables['compact_performance'].loc['Logistic Regression', 'BA Std'], 0)
        self.assertTrue((tables['compact_paired_summary']['PCA Better Folds'] == 5).all())

    def test_compact_checkpoint_resume_and_development_only(self):
        spec = dict(experiment='compact_pca', study='pilot', components=[4],
                    training=dict(n_layers=2, epochs=1, batch_size=4), pilot_samples=[4, 2])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = run_experiment(root, spec)
            self.assertEqual(run.parent, root / 'experiments/compact_pca_pilot')
            unit = run / 'fold_1/pca_4/seed_42'
            saved = read_npz(unit / 'evaluation.npz')
            for key in ['preprocessing_fit_indices', 'training_indices', 'validation_indices', 'evaluation_indices']:
                self.assertTrue(set(saved[key]) <= set(self.dev))
                self.assertFalse(set(saved[key]) & set(self.test))
            with patch('experiments.train_pqc', side_effect=AssertionError('Unexpected retraining')):
                self.assertEqual(run_experiment(root, spec, run), run)
                (unit / 'complete.json').unlink()
                (unit / 'evaluation.npz').unlink()
                self.assertEqual(run_experiment(root, spec, run), run)
            with self.assertRaises(ValueError):
                run_experiment(root, {**spec, 'components': [8]}, run)
            with self.assertRaises(ValueError):
                run_experiment(root, spec, self.paths['compact_pca_training'])
            with (unit / 'model.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                run_experiment(root, spec, run)


if __name__ == '__main__':
    unittest.main()

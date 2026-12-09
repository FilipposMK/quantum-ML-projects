"""Regression checks against recorded evidence, without repeating long training."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from core import (METRICS, TrainingConfig, development_split, outer_folds,
    preprocessing, make_circuit, circuit_outputs, classify, evaluate,
    select_quantum_threshold, select_classical_threshold, train_pqc)
from artifacts import experiment_paths, read_npz, final_inference, load_cv, project_root
from experiments import run_experiment
from storage import artifact_files


class ReproducibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = experiment_paths(ROOT)
        cls.data, cls.dev, cls.test = development_split()

    def test_result_checksums(self):
        hashes = json.loads((ROOT / 'configs/result_checksums.sha256.json').read_text())
        published = {p.relative_to(ROOT).as_posix() for p in artifact_files(ROOT, published_only=True)}
        self.assertEqual(set(hashes), published)
        for relative, expected in hashes.items():
            with self.subTest(file=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_path_resolution(self):
        for start in [ROOT, ROOT / 'notebooks', ROOT.parents[1]]:
            self.assertEqual(project_root(start), ROOT)

    def test_final_restored_predictions_and_metrics(self):
        path = self.paths['final_evaluation']
        saved = read_npz(path / 'held_out_test_predictions.npz')
        restored = final_inference(path, self.data.data[self.test])
        np.testing.assert_array_equal(saved['y_true'], self.data.target[self.test])
        for name, values in restored.items():
            np.testing.assert_allclose(values, saved[name], rtol=0, atol=1e-10)
        metrics = pd.read_csv(path / 'held_out_test_metrics.csv').set_index('Model')
        for model, key in [('3-Layer PQC','pqc_predictions'), ('Logistic Regression','lr_predictions')]:
            np.testing.assert_allclose(list(evaluate(saved['y_true'], saved[key]).values()),
                                       metrics.loc[model, METRICS].to_numpy(dtype=float))

    def test_all_cv_models_and_selection(self):
        X, y = self.data.data[self.dev], self.data.target[self.dev]
        metrics = load_cv(self.paths['cross_validation'])
        for fold, (train, outer) in enumerate(outer_folds(X,y), 1):
            with self.subTest(fold=fold):
                fit, val = train_test_split(train, test_size=.2, stratify=y[train], random_state=42)
                self.assertFalse(set(fit) & set(outer))
                self.assertFalse(set(val) & set(outer))
                prep = preprocessing().fit(X[fit])
                path = self.paths['cross_validation']
                model = read_npz(path / f'fold_{fold}_model.npz')
                saved = read_npz(path / f'fold_{fold}_evaluation.npz')
                circuit = make_circuit(3)
                for indices, prefix in [(val,'inner_val'), (outer,'outer')]:
                    scores = circuit_outputs(circuit, model['weights'], prep.transform(X[indices]))
                    np.testing.assert_allclose(scores, saved[prefix+'_outputs'], rtol=0, atol=1e-10)
                    np.testing.assert_array_equal(y[indices], saved[prefix+'_labels'])
                threshold, _ = select_quantum_threshold(y[val], saved['inner_val_outputs'])
                self.assertAlmostEqual(threshold, float(saved['selected_threshold']))
                pred = classify(saved['outer_outputs'], threshold)
                np.testing.assert_array_equal(pred, saved['outer_predictions'])
                np.testing.assert_allclose(list(evaluate(y[outer], pred).values()),
                                           metrics.iloc[fold-1][METRICS].to_numpy(dtype=float))

    def test_threshold_conventions(self):
        np.testing.assert_array_equal(classify([-.1,0,.1]), [1,0,0])
        # All candidates tie: quantum takes first, classical takes closest to zero.
        self.assertEqual(select_quantum_threshold([0,1],[0,0],[-1,0,1])[0], -1)
        threshold, _ = select_classical_threshold(np.array([0,1]),np.array([0.,0.]))
        self.assertEqual(threshold, np.nextafter(0.,-np.inf))

    def test_trainer_matches_reference(self):
        reference = read_npz(ROOT / 'tests/fixtures/training_reference.npz')
        rng = np.random.default_rng(17)
        X, y = rng.uniform(-1,1,(36,4)), np.tile([0,1],18)
        actual = train_pqc(X[:33],y[:33],X[33:],y[33:],TrainingConfig(n_layers=1,epochs=2))
        for key in ['weights','train_loss','val_loss']:
            np.testing.assert_allclose(actual[key], reference[key], rtol=0, atol=1e-12)
        self.assertEqual(actual['best_epoch'], int(reference['best_epoch']))

    def test_run_saves_development_artifacts_and_resumes(self):
        spec = {'experiment':'depth', 'depths':[1], 'training':{'epochs':1}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = run_experiment(root, spec)
            saved = read_npz(run / 'depth_1/evaluation.npz')
            for name in ['fit_indices','validation_indices','evaluation_indices']:
                self.assertTrue(set(saved[name]).issubset(set(self.dev)))
                self.assertFalse(set(saved[name]) & set(self.test))
            self.assertTrue((run / 'depth_1/preprocessing.joblib').is_file())
            self.assertTrue((run / 'versions.json').is_file())
            with patch('experiments.train_pqc', side_effect=AssertionError('Unexpected retraining')):
                self.assertEqual(run_experiment(root, spec, resume=run), run)
            with self.assertRaises(ValueError):
                run_experiment(root, spec, resume=ROOT / 'results')
            with self.assertRaises(ValueError):
                run_experiment(root, {**spec,'depths':[2]}, resume=run)
            with (run / 'depth_1/model.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                run_experiment(root, spec, resume=run)


if __name__ == '__main__':
    unittest.main()

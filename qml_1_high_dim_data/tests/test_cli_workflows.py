"""Check standalone workflows against the published numerical evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from artifacts import experiment_paths, read_npz
from classical import run_classical, run_frozen_training
from core import METRICS, development_split
from analysis import saved_analysis
from storage import artifact_files


class CommandLineWorkflows(unittest.TestCase):
    def test_classical_studies_reproduce_published_metrics(self):
        paths = experiment_paths(ROOT)
        references = {'standard': paths['classical_standard'] / 'classical_fold_results.csv',
                      'matched': paths['matched_benchmark'] / 'classical_fold_results.csv',
                      'selected': paths['classical_model_selection'] / 'fold_metrics.csv'}
        _, development, test = development_split()
        with TemporaryDirectory() as temporary:
            for study, reference in references.items():
                with self.subTest(study=study):
                    run = run_classical(temporary, {'experiment': 'classical', 'study': study})
                    actual = pd.read_csv(run / 'fold_metrics.csv')
                    expected = pd.read_csv(reference)
                    keys = ['Fold', 'Model'] + (['PCA Components'] if study == 'standard' else [])
                    actual, expected = actual.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
                    np.testing.assert_allclose(actual[METRICS], expected[METRICS], rtol=0, atol=1e-12)
                    if study == 'selected':
                        np.testing.assert_allclose(actual['Selected Threshold'], expected['Selected Threshold'], atol=1e-10)
                    for file in run.glob('*/evaluation.npz'):
                        saved = read_npz(file)
                        fit, outer = set(saved['fit_indices']), set(saved['evaluation_indices'])
                        self.assertFalse(fit & outer)
                        self.assertTrue((fit | outer) <= set(development))
                        self.assertFalse((fit | outer) & set(test))

    def test_analysis_cli_is_read_only(self):
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact_files(ROOT)}
        tables = saved_analysis(ROOT, 'all')
        self.assertEqual(len(tables['reuploading_folds']), 10)
        self.assertTrue((tables['paired_folds']['PCA advantage (percentage points)'] > 0).all())
        self.assertAlmostEqual(tables['comparison_mean'].loc['PCA + PQC', 'Balanced Accuracy'], .91847265, places=7)
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/analyze_results.py'), '--notebook', '02'],
                                cwd=ROOT.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('paired_folds', result.stdout)
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact_files(ROOT)})

    def test_frozen_training_never_uses_test_samples(self):
        data, dev, test = development_split()
        def training(X, y, X_val, y_val, config):
            self.assertEqual(len(X), 364)
            self.assertEqual(len(X_val), 91)
            self.assertEqual(config.epochs, 20)
            return dict(weights=np.zeros((3, 4, 3)), best_epoch=20)
        with TemporaryDirectory() as temporary, patch('classical.train_pqc', side_effect=training), patch(
                'artifacts.experiment_paths', return_value=experiment_paths(ROOT)):
            run = run_frozen_training(temporary, {'experiment': 'frozen_final'})
            indices = read_npz(run / 'data_indices.npz')
            self.assertEqual(set(indices['fit_indices']) | set(indices['validation_indices']), set(dev))
            self.assertFalse(set(indices['fit_indices']) & set(test))
            self.assertEqual(json.loads((run / 'configuration.json').read_text()),
                             json.loads((experiment_paths(ROOT)['final_evaluation'] / 'configuration.json').read_text()))


if __name__ == '__main__':
    unittest.main()

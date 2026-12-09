"""Checks for sequential encoding, saved evidence and resumable reproduction."""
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
from core import (TrainingConfig, development_split, outer_folds, prepare_reuploading_fold,
    make_reuploading_circuit, make_sparse_reuploading_circuit, circuit_resources,
    circuit_outputs, select_quantum_threshold, classify, evaluate, train_pqc)
from artifacts import (experiment_paths, read_npz, load_reuploading_exploration,
    load_reuploading_seeds, load_reuploading_cv, reuploading_validation_summary,
    verify_reuploading_exploration, REUPLOAD_LABELS)
from experiments import run_experiment


class ReuploadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = experiment_paths(ROOT)
        cls.data, cls.dev, cls.test = development_split()
        cls.X, cls.y = cls.data.data[cls.dev], cls.data.target[cls.dev]
        cls.folds = outer_folds(cls.X, cls.y)

    def test_encoding_padding_gradients_and_resources(self):
        weights = pnp.array(np.random.default_rng(42).uniform(-.1,.1,(8,4,3)),requires_grad=True)
        x = np.linspace(-1,1,30)
        circuit = make_reuploading_circuit()
        np.testing.assert_allclose(circuit(x,weights),make_reuploading_circuit(32)(np.r_[x,0,0],weights))
        np.testing.assert_allclose(circuit(x,weights),make_sparse_reuploading_circuit(entangle_every=1)(x,weights))
        self.assertLessEqual(abs(float(circuit(x,weights))),1)
        gradient = qml.grad(lambda w:circuit(x,w))(weights)
        self.assertEqual(gradient.shape,(8,4,3))
        self.assertTrue(np.isfinite(gradient).all())
        original = circuit_resources(circuit,x,weights)
        sparse = circuit_resources(make_sparse_reuploading_circuit(),x,weights)
        self.assertEqual(original['CNOT'],32)
        self.assertEqual(sparse['CNOT'],16)
        self.assertEqual(original['RY'],sparse['RY'])
        self.assertEqual(original['RZ'],sparse['RZ'])
        self.assertEqual(original['Gates'],160)
        self.assertEqual(sparse['Gates'],144)
        self.assertGreater(original['Depth'],sparse['Depth'])
        with self.assertRaises(ValueError):
            circuit(x[:-1],weights)
        with self.assertRaises(ValueError):
            circuit(x,weights[:-1])

    def test_pilot_training_reproduces_saved_checkpoint(self):
        prepared = prepare_reuploading_fold(self.X,self.y,*self.folds[0])
        indices = read_npz(self.paths['reuploading_pilot'] / 'data_indices.npz')
        fit, val = indices['training_indices'],indices['validation_indices']
        for values, labels, count in [(fit,prepared['y_fit'],24),(val,prepared['y_val'],12)]:
            expected,_ = train_test_split(np.arange(len(labels)),train_size=count,stratify=labels,random_state=42)
            np.testing.assert_array_equal(values,expected)
        actual = train_pqc(prepared['X_fit'][fit],prepared['y_fit'][fit],
            prepared['X_val'][val],prepared['y_val'][val],
            TrainingConfig(n_layers=8,epochs=2,batch_size=8),circuit=make_reuploading_circuit())
        saved = read_npz(self.paths['reuploading_pilot'] / 'model.npz')
        for key in ['weights','train_loss','val_loss','best_epoch']:
            np.testing.assert_allclose(actual[key],saved[key],rtol=0,atol=1e-10)

    def test_exploration_and_seed_evidence(self):
        prepared = prepare_reuploading_fold(self.X,self.y,*self.folds[0])
        entries = load_reuploading_exploration(self.paths)
        verify_reuploading_exploration(entries,self.X[prepared['validation_indices']],prepared['y_val'])
        summary = reuploading_validation_summary(entries).set_index('Architecture')
        recorded = pd.read_csv(self.paths['reuploading_feature_order_full'] / 'full_ordering_comparison.csv').set_index('Feature Order')
        for name in ['Original','Importance-first','Importance-last']:
            for key in ['Balanced Accuracy','Malignant Recall','Threshold','Best Epoch']:
                self.assertAlmostEqual(summary.loc[name,key],recorded.loc[name,key])
        seed_table = pd.read_csv(self.paths['reuploading_robustness'] / 'seed_metrics.csv')
        for (name,seed),model in load_reuploading_seeds(self.paths).items():
            order = prepared['orders'][name]
            if 'feature_order' in model:
                np.testing.assert_array_equal(model['feature_order'],order)
            outputs = circuit_outputs(make_reuploading_circuit(),model['weights'],prepared['X_val'][:,order])
            threshold,_ = select_quantum_threshold(prepared['y_val'],outputs)
            row = seed_table.loc[(seed_table['Feature Order']==REUPLOAD_LABELS[name]) & (seed_table['Seed']==seed)].iloc[0]
            self.assertAlmostEqual(threshold,row['Threshold'])
            for key,value in evaluate(prepared['y_val'],classify(outputs,threshold)).items():
                self.assertAlmostEqual(value,row[key])

    def test_all_ten_cv_models(self):
        path = self.paths['reuploading_cross_validation']
        table = load_reuploading_cv(path)
        self.assertEqual(len(table),10)
        recorded = pd.read_csv(path / 'all_fold_metrics.csv')
        pd.testing.assert_frame_equal(table[recorded.columns],recorded,check_dtype=False,atol=1e-12)
        for fold,(train,outer) in enumerate(self.folds,1):
            prepared = prepare_reuploading_fold(self.X,self.y,train,outer)
            self.assertFalse(set(prepared['fit_indices']) & set(outer))
            self.assertFalse(set(prepared['validation_indices']) & set(outer))
            for name in ['original','importance_last']:
                with self.subTest(fold=fold,variant=name):
                    unit = path / f'fold_{fold}' / name
                    model = read_npz(unit / 'model.npz')
                    saved = read_npz(unit / 'evaluation.npz')
                    scaler = joblib.load(unit / 'preprocessing.joblib')
                    order = np.load(unit / 'feature_order.npy',allow_pickle=False)
                    np.testing.assert_array_equal(order,prepared['orders'][name])
                    np.testing.assert_allclose(scaler.data_min_,prepared['scaler'].data_min_)
                    np.testing.assert_allclose(scaler.data_max_,prepared['scaler'].data_max_)
                    np.testing.assert_array_equal(saved['outer_eval_indices'],outer)
                    for indices,prefix in [(prepared['validation_indices'],'validation'),(outer,'outer')]:
                        outputs = circuit_outputs(make_reuploading_circuit(),model['weights'],scaler.transform(self.X[indices])[:,order])
                        np.testing.assert_allclose(outputs,saved[prefix+'_outputs'],rtol=0,atol=1e-10)
                        np.testing.assert_array_equal(self.y[indices],saved[prefix+'_labels'])
                    threshold,_ = select_quantum_threshold(prepared['y_val'],saved['validation_outputs'])
                    metrics = json.loads((unit / 'metrics.json').read_text())
                    self.assertAlmostEqual(threshold,metrics['Threshold'])

    def test_atomic_checkpoint_resume_and_integrity(self):
        spec = {'experiment':'reuploading','study':'pilot','variants':['original'],
                'training':{'n_layers':8,'epochs':1,'batch_size':4},'pilot_samples':[4,2]}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = run_experiment(root,spec)
            unit = run / 'fold_1/original/seed_42'
            saved = read_npz(unit / 'evaluation.npz')
            for key in ['training_indices','validation_indices','evaluation_indices','preprocessing_fit_indices']:
                self.assertTrue(set(saved[key]).issubset(set(self.dev)))
                self.assertFalse(set(saved[key]) & set(self.test))
            with patch('experiments.train_pqc',side_effect=AssertionError('Unexpected retraining')):
                self.assertEqual(run_experiment(root,spec,run),run)
                # A completed checkpoint can resume an interrupted evaluation.
                (unit / 'complete.json').unlink()
                (unit / 'evaluation.npz').unlink()
                self.assertEqual(run_experiment(root,spec,run),run)
            with self.assertRaises(ValueError):
                run_experiment(root,{**spec,'seeds':[7]},run)
            with self.assertRaises(ValueError):
                run_experiment(root,spec,ROOT / 'results')
            with (unit / 'model.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                run_experiment(root,spec,run)


if __name__ == '__main__':
    unittest.main()

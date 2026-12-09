"""Explicit experiment selection and read-only model restoration."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from core import (make_circuit, circuit_outputs, classify, evaluate, reuploading_variant,
                  select_quantum_threshold, make_compact_pca_circuit)


def load_compact_training(paths):
    """Restore the three full-training models, fitted pipelines and validation scores."""
    path = paths['compact_pca_training']
    return {n: dict(model=read_npz(path / f'pca_{n}_model.npz'),
                    preprocessor=joblib.load(path / f'pca_{n}_preprocessing.joblib'),
                    validation=read_npz(path / f'pca_{n}_validation_outputs.npz'))
            for n in [4, 6, 8]}


def load_compact_seeds(paths):
    """Seed 42 uses the full-training checkpoints, without duplicate model files."""
    return {(n, seed): read_npz(paths['compact_pca_training'] / f'pca_{n}_model.npz'
             if seed == 42 else paths['compact_pca_seeds'] / f'pca_{n}_seed_{seed}.npz')
            for n in [4, 6, 8] for seed in [7, 21, 42]}


def compact_cv_model(paths, fold, n_components):
    """Fold 1 reuses the full-training model. Other folds have local checkpoints."""
    path = (paths['compact_pca_training'] / f'pca_{n_components}_model.npz' if fold == 1 else
            paths['compact_pca_cross_validation'] / f'fold_{fold}/pca_{n_components}/model.npz')
    return read_npz(path)


def load_compact_cv(paths):
    """Check every fold's decision rule, labels, checkpoint and recorded metrics."""
    rows = []
    for fold in range(1, 6):
        for n in [4, 8]:
            unit = paths['compact_pca_cross_validation'] / f'fold_{fold}/pca_{n}'
            row = json.loads((unit / 'metrics.json').read_text())
            saved, model = read_npz(unit / 'evaluation.npz'), compact_cv_model(paths, fold, n)
            if row['Fold'] != fold or row['PCA Components'] != n or row['Best Epoch'] != int(model['best_epoch']):
                raise ValueError(f'Checkpoint metadata mismatch: {unit}')
            threshold, score = select_quantum_threshold(saved['validation_labels'], saved['validation_outputs'])
            np.testing.assert_allclose([threshold, score], [row['Threshold'], row['Inner Validation Balanced Accuracy']], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(classify(saved['outer_outputs'], threshold), saved['outer_predictions'])
            for metric, value in evaluate(saved['outer_labels'], saved['outer_predictions']).items():
                np.testing.assert_allclose(row[metric], value, atol=1e-12, rtol=0)
            rows.append(row)
    table = pd.DataFrame(rows)
    recorded = pd.read_csv(paths['compact_pca_cross_validation'] / 'all_fold_metrics.csv')
    pd.testing.assert_frame_equal(table[recorded.columns], recorded, check_dtype=False, atol=1e-12)
    return table


def verify_compact_training(entries, X_validation, y_validation):
    """Restore predictions from the fitted pipelines and compare with saved outputs."""
    for n, entry in entries.items():
        scores = circuit_outputs(make_compact_pca_circuit(n), entry['model']['weights'],
                                 entry['preprocessor'].transform(X_validation))
        saved = entry['validation']
        np.testing.assert_array_equal(y_validation, saved['labels'])
        np.testing.assert_allclose(scores, saved['outputs'], atol=1e-10, rtol=0)
        threshold, _ = select_quantum_threshold(y_validation, scores)
        np.testing.assert_allclose(threshold, saved['optimized_threshold'], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(classify(scores, threshold), saved['optimized_predictions'])

def project_root(start=None):
    start = Path.cwd() if start is None else Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / 'configs/experiment_runs.json').is_file():
            return candidate
        nested = candidate / 'quantum-ML-projects/qml_1_high_dim_data'
        if (nested / 'configs/experiment_runs.json').is_file():
            return nested
    raise FileNotFoundError('Run from the project, notebooks directory, or workspace root.')

def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}

def experiment_paths(root):
    manifest = json.loads((Path(root) / 'configs/experiment_runs.json').read_text())
    paths = {key: Path(root) / value for key, value in manifest.items()}
    for path in paths.values():
        if not path.is_dir():
            raise FileNotFoundError(f'Missing selected experiment run: {path}')
    return paths

def load_cv(path):
    """Load fold metrics with checkpoint metadata from the saved models."""
    records = []
    for fold in range(1, 6):
        row = pd.read_csv(Path(path) / f'fold_{fold}_metrics.csv').iloc[0].to_dict()
        model = read_npz(Path(path) / f'fold_{fold}_model.npz')
        row['Best Epoch'] = int(model['best_epoch'])
        row['Training Time (s)'] = float(model['runtime_seconds'])
        records.append(row)
    return pd.DataFrame(records)

def restore_final(path):
    path = Path(path)
    # Only load the local, trusted artifact shipped with this project.
    bundle = joblib.load(path / 'preprocessing_and_classical.joblib')
    model = read_npz(path / 'final_pqc_model.npz')
    config = json.loads((path / 'configuration.json').read_text())
    return bundle, model, config

def final_inference(path, X):
    bundle, model, config = restore_final(path)
    angles = bundle['angle_scaler'].transform(bundle['pca'].transform(bundle['scaler'].transform(X)))
    pqc = circuit_outputs(make_circuit(config['pqc_layers']), model['weights'], angles)
    lr = -bundle['logistic_regression'].decision_function(angles)
    return dict(pqc_outputs=pqc, lr_outputs=lr,
                pqc_predictions=classify(pqc, config['pqc_threshold']),
                lr_predictions=classify(lr, config['logistic_regression_threshold']))


REUPLOAD_LABELS = {'original': 'Original', 'sparse': 'Sparse',
                  'importance_first': 'Importance-first', 'importance_last': 'Importance-last'}


def load_reuploading_exploration(paths):
    """Restore the four full-training configurations and their validation scores."""
    entries = {}
    base = paths['reuploading_training']
    scaler = joblib.load(base / 'preprocessing.joblib')
    for name in REUPLOAD_LABELS:
        ordered = name.startswith('importance_')
        directory = paths['reuploading_feature_order_full'] if ordered else paths[
            'reuploading_sparse' if name == 'sparse' else 'reuploading_training']
        model = read_npz(directory / (f'{name}_model.npz' if ordered else 'model.npz'))
        validation = read_npz(directory / (f'{name}_validation.npz' if ordered else 'validation_outputs.npz'))
        entries[name] = dict(model=model, validation=validation,
                             order=model.get('feature_order', np.arange(30)),
                             scaler=joblib.load(directory / 'preprocessing.joblib') if name == 'sparse' else scaler)
    return entries


def load_reuploading_seeds(paths):
    """Return all nine models, including the shared seed-42 checkpoints."""
    exploration = load_reuploading_exploration(paths)
    return {(name, seed): exploration[name]['model'] if seed == 42 else
            read_npz(paths['reuploading_robustness'] / f'{name}_seed_{seed}.npz')
            for name in ['original', 'importance_first', 'importance_last'] for seed in [7, 21, 42]}


def load_reuploading_cv(path):
    """Load all ten evaluations and check metrics against saved predictions."""
    rows = []
    for fold in range(1, 6):
        for name in ['original', 'importance_last']:
            unit = Path(path) / f'fold_{fold}' / name
            row = json.loads((unit / 'metrics.json').read_text())
            model, saved = read_npz(unit / 'model.npz'), read_npz(unit / 'evaluation.npz')
            if row['Fold'] != fold or row['Architecture'] != REUPLOAD_LABELS[name]:
                raise ValueError(f'Unexpected fold metadata in {unit}')
            np.testing.assert_array_equal(classify(saved['outer_outputs'], row['Threshold']),
                                          saved['outer_predictions'])
            for metric, value in evaluate(saved['outer_labels'], saved['outer_predictions']).items():
                np.testing.assert_allclose(row[metric], value, rtol=0, atol=1e-12)
            if row['Best Epoch'] != int(model['best_epoch']):
                raise ValueError(f'Checkpoint mismatch in {unit}')
            rows.append(row)
    return pd.DataFrame(rows)


def verify_reuploading_exploration(entries, X_validation, y_validation):
    """Verify the four loaded checkpoints by inference, without fitting anything."""
    for name, entry in entries.items():
        outputs = circuit_outputs(reuploading_variant(name), entry['model']['weights'],
                                  entry['scaler'].transform(X_validation)[:, entry['order']])
        np.testing.assert_array_equal(y_validation, entry['validation']['labels'])
        np.testing.assert_allclose(outputs, entry['validation']['outputs'], rtol=0, atol=1e-10)


def reuploading_validation_summary(entries):
    """Reconstruct the recorded fixed-grid validation analysis from saved scores."""
    rows = []
    for name, entry in entries.items():
        model, saved = entry['model'], entry['validation']
        threshold, _ = select_quantum_threshold(saved['labels'], saved['outputs'])
        rows.append({'Architecture': REUPLOAD_LABELS[name], 'Parameters': model['weights'].size,
                     'Best Epoch': int(model['best_epoch']),
                     'Validation MSE': float(model['val_loss'].min()), 'Threshold': threshold,
                     **evaluate(saved['labels'], classify(saved['outputs'], threshold)),
                     'Runtime (s)': float(model['runtime_seconds'])})
    return pd.DataFrame(rows)

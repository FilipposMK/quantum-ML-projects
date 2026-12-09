"""Frozen quantum features, fitted logistic readouts and matched-fold analysis."""
import json
import hashlib
from itertools import combinations
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from artifacts import experiment_paths, read_npz
from core import (METRICS, development_split, outer_folds, preprocessing,
                  make_multi_observable_circuit, evaluate)
from storage import new_run

MODELS = ['Original PQC (Z0 threshold)', 'Logistic readout (Z0)', 'Logistic readout (Z0-Z3)']
SETTINGS = {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000}


def readout_configuration(root, source):
    return {'readout': SETTINGS, 'classes': [0, 1], 'source': source.relative_to(Path(root).resolve()).as_posix(),
            'quantum_weights': 'frozen', 'shots': None,
            'source_hashes': {f'fold_{fold}_{kind}.npz': hashlib.sha256(
                (source / f'fold_{fold}_{kind}.npz').read_bytes()).hexdigest()
                for fold in range(1, 6) for kind in ['model', 'evaluation']}}


def prepare_readout_fold(source, fold):
    """Reconstruct the original fitting/calibration/evaluation split without test data."""
    if fold not in range(1, 6):
        raise ValueError('Fold must be between 1 and 5.')
    data, dev, _ = development_split()
    X, y = data.data[dev], data.target[dev]
    train, outer = outer_folds(X, y)[fold - 1]
    fit, val = train_test_split(train, test_size=.2, stratify=y[train], random_state=42)
    prep = preprocessing().fit(X[fit])
    saved = read_npz(Path(source) / f'fold_{fold}_evaluation.npz')
    np.testing.assert_array_equal(y[val], saved['inner_val_labels'])
    np.testing.assert_array_equal(y[outer], saved['outer_labels'])
    return dict(preprocessor=prep, X_validation=prep.transform(X[val]),
                X_evaluation=prep.transform(X[outer]), y_validation=y[val], y_evaluation=y[outer],
                fitting_indices=dev[fit], calibration_indices=dev[val], evaluation_indices=dev[outer],
                weights=read_npz(Path(source) / f'fold_{fold}_model.npz')['weights'], original=saved)


def quantum_features(angles, weights):
    circuit = make_multi_observable_circuit()
    return np.asarray([circuit(x, weights) for x in angles], dtype=float)


def logistic_predictions(features, coefficients, intercept):
    """Restore binary classes [0, 1]. A positive logit predicts benign (class 1)."""
    return (np.asarray(features) @ coefficients + float(np.asarray(intercept).item()) > 0).astype(int)


def summarize_readouts(metrics):
    summary = metrics.groupby('Model', sort=False)[METRICS].agg(['mean', 'std']).reindex(MODELS)
    summary.columns = [f'{metric} {stat}' for metric, stat in summary.columns]
    paired = metrics.pivot(index='Fold', columns='Model', values='Balanced Accuracy').reindex(columns=MODELS)
    rows = []
    for label, baseline in [('Multi vs Original', MODELS[0]), ('Multi vs Logistic Z0', MODELS[1])]:
        difference = paired[MODELS[2]] - paired[baseline]
        paired[label] = difference
        rows.append({'Comparison': label, 'Mean Difference': difference.mean(),
                     'Std Difference': difference.std(), 'Multi Better Folds': int((difference > 0).sum()),
                     'Multi Worse Folds': int((difference < 0).sum())})
    return summary, paired, pd.DataFrame(rows)


def load_readout_results(paths, verify_quantum=True):
    """Restore coefficients and predictions, optionally rechecking all four observables."""
    directory = paths['multi_observable_readout']
    configuration = json.loads((directory / 'configuration.json').read_text())
    if configuration['readout'] != SETTINGS or configuration['classes'] != [0, 1]:
        raise ValueError('Saved readout settings or class order do not match the protocol.')
    for filename, expected in configuration['source_hashes'].items():
        if hashlib.sha256((paths['cross_validation'] / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'The source quantum artifact changed: {filename}')
    entries, records, verification = {}, [], []
    for fold in range(1, 6):
        saved = read_npz(directory / f'fold_{fold}_readout.npz')
        source = read_npz(paths['cross_validation'] / f'fold_{fold}_evaluation.npz')
        for key, original_key in [('validation', 'inner_val'), ('evaluation', 'outer')]:
            np.testing.assert_array_equal(saved[f'y_{key}'], source[f'{original_key}_labels'])
            features = saved[f'Z_{key}']
            if features.shape != (len(saved[f'y_{key}']), 4) or not np.isfinite(features).all():
                raise ValueError('Invalid saved observable features.')
            np.testing.assert_allclose(features[:, 0], source[f'{original_key}_outputs'], atol=1e-8, rtol=0)
        error = 0.
        if verify_quantum:
            prepared = prepare_readout_fold(paths['cross_validation'], fold)
            for key in ['validation', 'evaluation']:
                features = quantum_features(prepared[f'X_{key}'], prepared['weights'])
                error = max(error, float(np.max(np.abs(features - saved[f'Z_{key}']))))
                np.testing.assert_allclose(features, saved[f'Z_{key}'], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(saved['original_predictions'], source['outer_predictions'])
        for name, columns in [('single', [0]), ('multi', [0, 1, 2, 3])]:
            restored = logistic_predictions(saved['Z_evaluation'][:, columns],
                                             saved[f'{name}_coefficients'], saved[f'{name}_intercept'])
            np.testing.assert_array_equal(restored, saved[f'{name}_predictions'])
        frame = pd.read_csv(directory / f'fold_{fold}_metrics.csv')
        expected = pd.DataFrame([{'Fold': fold, 'Model': model,
            **evaluate(saved['y_evaluation'], saved[f'{prefix}_predictions'])}
            for model, prefix in zip(MODELS, ['original', 'single', 'multi'])])
        pd.testing.assert_frame_equal(frame[['Fold', 'Model']], expected[['Fold', 'Model']], check_dtype=False)
        np.testing.assert_allclose(frame[METRICS], expected[METRICS], atol=1e-12, rtol=0)
        entries[fold] = saved
        records.append(frame)
        verification.append({'Fold': fold, 'Quantum features verified': verify_quantum,
                             'Maximum feature error': error if verify_quantum else np.nan})
    metrics = pd.concat(records, ignore_index=True)
    pd.testing.assert_frame_equal(metrics, pd.read_csv(directory / 'all_fold_metrics.csv'), check_dtype=False)
    summary, paired, differences = summarize_readouts(metrics)
    for actual, filename, index in [(summary, 'cv_summary.csv', 0),
                                    (paired, 'paired_balanced_accuracy.csv', 0),
                                    (differences, 'paired_summary.csv', None)]:
        pd.testing.assert_frame_equal(actual, pd.read_csv(directory / filename, index_col=index),
                                      check_dtype=False, check_names=False, atol=1e-12, rtol=0)
    return entries, metrics, pd.DataFrame(verification)


def readout_analysis(paths, verify_quantum=True):
    entries, metrics, verification = load_readout_results(paths, verify_quantum)
    summary, paired, differences = summarize_readouts(metrics)
    saved = entries[1]
    Z, y = saved['Z_validation'], saved['y_validation']
    separation = []
    for wire in range(4):
        malignant, benign = Z[y == 0, wire], Z[y == 1, wire]
        scale = np.sqrt((malignant.var(ddof=1) + benign.var(ddof=1)) / 2)
        separation.append({'Observable': f'Z{wire}', 'Malignant Mean': malignant.mean(),
            'Benign Mean': benign.mean(), 'Standardized Separation':
            abs(malignant.mean() - benign.mean()) / scale if scale else np.nan})
    agreement = []
    for a, b in combinations(range(3), 2):
        names = ['original', 'single', 'multi']
        equal = saved[f'{names[a]}_predictions'] == saved[f'{names[b]}_predictions']
        agreement.append({'Model A': MODELS[a], 'Model B': MODELS[b],
                          'Agreement': equal.mean(), 'Different Predictions': int((~equal).sum())})
    return dict(readout_folds=metrics, readout_summary=summary, readout_paired=paired,
        readout_differences=differences, readout_verification=verification,
        readout_separation=pd.DataFrame(separation),
        readout_correlations=pd.DataFrame(Z, columns=['Z0', 'Z1', 'Z2', 'Z3']).corr(),
        readout_coefficients=pd.DataFrame({'Observable': ['Z0', 'Z1', 'Z2', 'Z3'],
            'Single-observable LR': [saved['single_coefficients'][0], np.nan, np.nan, np.nan],
            'Multi-observable LR': saved['multi_coefficients']}),
        readout_agreement=pd.DataFrame(agreement))


def run_readout_experiment(root, specification):
    """Fit only classical readouts in a new dated run, preserving source PQCs."""
    if specification != {'experiment': 'multi_observable_readout'}:
        raise ValueError('Readout settings are fixed by the published protocol.')
    source = experiment_paths(root)['cross_validation']
    destination = new_run(root, specification)
    records = []
    for fold in range(1, 6):
        start = perf_counter()
        prepared = prepare_readout_fold(source, fold)
        validation = quantum_features(prepared['X_validation'], prepared['weights'])
        evaluation = quantum_features(prepared['X_evaluation'], prepared['weights'])
        for values, original_key in [(validation, 'inner_val_outputs'), (evaluation, 'outer_outputs')]:
            np.testing.assert_allclose(values[:, 0], prepared['original'][original_key], atol=1e-8, rtol=0)
        models = [LogisticRegression(**SETTINGS).fit(validation[:, columns], prepared['y_validation'])
                  for columns in [[0], [0, 1, 2, 3]]]
        payload = dict(Z_validation=validation, Z_evaluation=evaluation,
            y_validation=prepared['y_validation'], y_evaluation=prepared['y_evaluation'],
            original_predictions=prepared['original']['outer_predictions'])
        for name, model, columns in zip(['single', 'multi'], models, [[0], [0, 1, 2, 3]]):
            payload.update({f'{name}_predictions': model.predict(evaluation[:, columns]),
                            f'{name}_coefficients': model.coef_[0], f'{name}_intercept': model.intercept_})
        runtime = perf_counter() - start
        np.savez_compressed(destination / f'fold_{fold}_readout.npz', **payload)
        np.savez_compressed(destination / f'fold_{fold}_indices.npz',
                            **{k: prepared[k] for k in ['fitting_indices', 'calibration_indices', 'evaluation_indices']})
        joblib.dump({'preprocessing': prepared['preprocessor'], 'weights': prepared['weights'],
                     'single_readout': models[0], 'multi_readout': models[1]},
                    destination / f'fold_{fold}_models.joblib')
        frame = pd.DataFrame([{'Fold': fold, 'Model': model,
            **evaluate(payload['y_evaluation'], payload[f'{name}_predictions']), 'Readout Runtime (s)': runtime}
            for model, name in zip(MODELS, ['original', 'single', 'multi'])])
        frame.to_csv(destination / f'fold_{fold}_metrics.csv', index=False)
        records.append(frame)
    metrics = pd.concat(records, ignore_index=True)
    metrics.to_csv(destination / 'all_fold_metrics.csv', index=False)
    summary, paired, differences = summarize_readouts(metrics)
    summary.to_csv(destination / 'cv_summary.csv')
    paired.to_csv(destination / 'paired_balanced_accuracy.csv')
    differences.to_csv(destination / 'paired_summary.csv', index=False)
    (destination / 'configuration.json').write_text(json.dumps(
        readout_configuration(root, source), indent=2) + '\n', encoding='utf-8')
    from plots import readout_performance
    import matplotlib.pyplot as plt
    figure = readout_performance(metrics)
    figure.savefig(destination / 'readout_comparison.png', dpi=160, bbox_inches='tight')
    plt.close(figure)
    return destination

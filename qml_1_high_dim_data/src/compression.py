"""Supervised input representations, saved-model verification and development studies."""
from dataclasses import replace
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC

from artifacts import read_npz, load_cv, load_reuploading_cv, load_compact_cv
from core import (METRICS, TrainingConfig, development_split, outer_folds,
                  make_circuit, circuit_outputs, train_pqc, classify, evaluate,
                  select_quantum_threshold)
from storage import new_run, resume_run

REPRESENTATIONS = ['PCA', 'PLS', 'ANOVA']


class PLSTransformer(TransformerMixin, BaseEstimator):
    """Use PLS X scores as features, without predicting the target."""
    def __init__(self, n_components=4):
        self.n_components = n_components

    def fit(self, X, y):
        self.model_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, y)
        return self

    def transform(self, X):
        return self.model_.transform(X)


def make_representation_pipeline(method):
    """Scale inputs, compress to four features and map training ranges to angles."""
    transformers = {'PCA': PCA(n_components=4), 'PLS': PLSTransformer(4),
                    'ANOVA': SelectKBest(f_classif, k=4)}
    if method not in transformers:
        raise ValueError(f'Unknown representation: {method}')
    return Pipeline([('standardize', StandardScaler()),
                     ('representation', transformers[method]),
                     ('angle_scaling', MinMaxScaler(feature_range=(-np.pi, np.pi)))])


def prepare_compression_fold(fold, method, preprocessor=None):
    """Fit only on inner-training rows, or transform with a supplied fitted pipeline."""
    if fold not in range(1, 6) or method not in REPRESENTATIONS:
        raise ValueError('Choose fold 1-5 and PCA, PLS or ANOVA.')
    data, development, _ = development_split()
    X, y = data.data[development], data.target[development]
    training, outer = outer_folds(X, y)[fold - 1]
    fit, val = train_test_split(training, test_size=.2, stratify=y[training], random_state=42)
    if preprocessor is None:
        preprocessor = make_representation_pipeline(method).fit(X[fit], y[fit])
    prepared = dict(preprocessor=preprocessor, feature_names=data.feature_names)
    for label, rows in [('train', fit), ('val', val), ('eval', outer)]:
        angles = preprocessor.transform(X[rows])
        if angles.shape != (len(rows), 4) or not np.isfinite(angles).all():
            raise ValueError('Invalid compressed inputs.')
        prepared.update({f'X_{label}': angles, f'y_{label}': y[rows],
                         f'{label}_indices': development[rows]})
    return prepared


def compression_model(paths, fold, method):
    """Resolve shared PCA and first-fold checkpoints without duplicating them."""
    if method == 'PCA':
        return read_npz(paths['cross_validation'] / f'fold_{fold}_model.npz')
    if fold == 1:
        return read_npz(paths['supervised_compression_training'] / f'{method.lower()}_model.npz')
    return read_npz(paths['supervised_compression_cross_validation'] /
                    f'fold_{fold}/{method.lower()}/model.npz')


def compression_pipeline(paths, fold, method):
    if method == 'PCA':
        return None
    path = (paths['supervised_compression_training'] / f'{method.lower()}_preprocessing.joblib'
            if fold == 1 else paths['supervised_compression_cross_validation'] /
            f'fold_{fold}/{method.lower()}/preprocessing.joblib')
    return joblib.load(path)


def summarize(frame, groups, metrics):
    summary = frame.groupby(groups)[metrics].agg(['mean', 'std'])
    summary.columns = [f'{metric} {stat}' for metric, stat in summary.columns]
    return summary


def representation_effects(combined):
    rows = []
    for classifier, frame in combined.groupby('Classifier', sort=False):
        paired = frame.pivot(index='Fold', columns='Representation', values='Balanced Accuracy')
        for method in ['PLS', 'ANOVA']:
            difference = paired[method] - paired['PCA']
            rows.append({'Classifier': classifier, 'Comparison': f'{method} - PCA',
                         'Mean BA Difference': difference.mean(), 'Std Difference': difference.std(),
                         'Supervised Better Folds': int((difference > 0).sum()),
                         'PCA Better Folds': int((difference < 0).sum()),
                         'Tied Folds': int((difference == 0).sum())})
    return pd.DataFrame(rows)


def combined_metrics(quantum, classical):
    frame = quantum[['Fold', 'Method', *METRICS, 'Runtime (s)']].rename(
        columns={'Method': 'Representation', 'Runtime (s)': 'Training Runtime (s)'})
    return pd.concat([frame.assign(Classifier='Quantum PQC'), classical], ignore_index=True)


def _check_table(actual, path, index_col=None):
    recorded = pd.read_csv(path, index_col=index_col)
    actual = actual[recorded.columns].copy()
    actual.columns.name = recorded.columns.name
    pd.testing.assert_frame_equal(actual, recorded,
                                  check_dtype=False, check_exact=False, atol=1e-10, rtol=0)


def load_compression_cv(paths, verify_quantum=True):
    """Check all fold labels, decision rules, metrics and optionally quantum inference."""
    directory = paths['supervised_compression_cross_validation']
    rows, verification = [], []
    for fold in range(1, 6):
        for method in REPRESENTATIONS:
            model = compression_model(paths, fold, method)
            prepared = prepare_compression_fold(fold, method, compression_pipeline(paths, fold, method))
            saved = read_npz(directory / f'fold_{fold}/{method.lower()}/evaluation.npz')
            for label, key in [('val', 'inner_val'), ('eval', 'outer')]:
                np.testing.assert_array_equal(prepared[f'y_{label}'], saved[f'{key}_labels'])
                if verify_quantum:
                    outputs = circuit_outputs(make_circuit(3), model['weights'], prepared[f'X_{label}'])
                    np.testing.assert_allclose(outputs, saved[f'{key}_outputs'], atol=1e-10, rtol=0)
                    verification.append({'Fold': fold, 'Method': method, 'Partition': label,
                                         'Maximum output error': np.max(np.abs(outputs - saved[f'{key}_outputs']))})
            threshold, validation_ba = select_quantum_threshold(saved['inner_val_labels'], saved['inner_val_outputs'])
            np.testing.assert_allclose(threshold, saved['selected_threshold'], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(classify(saved['outer_outputs'], threshold), saved['outer_predictions'])
            if method == 'PCA':
                original = read_npz(paths['cross_validation'] / f'fold_{fold}_evaluation.npz')
                for key in saved:
                    np.testing.assert_allclose(saved[key], original[key], atol=1e-10, rtol=0)
            rows.append({'Fold': fold, 'Method': method, 'Threshold': threshold,
                         'Best Epoch': int(model['best_epoch']),
                         'Best Validation MSE': float(np.min(model['val_loss'])),
                         'Inner Validation Balanced Accuracy': validation_ba,
                         **evaluate(saved['outer_labels'], saved['outer_predictions']),
                         'Runtime (s)': float(model['runtime_seconds'])})
    frame = pd.DataFrame(rows)
    _check_table(frame, directory / 'all_fold_metrics.csv')
    return frame, pd.DataFrame(verification)


def representation_diagnostics(paths):
    """Describe first-fold fitting data only, with no classifier fitting."""
    separation, features = [], None
    for method in REPRESENTATIONS:
        data = prepare_compression_fold(1, method, compression_pipeline(paths, 1, method))
        X, y = data['X_train'], data['y_train']
        pooled = np.sqrt((X[y == 0].var(axis=0, ddof=1) + X[y == 1].var(axis=0, ddof=1)) / 2)
        values = np.divide(abs(X[y == 0].mean(axis=0) - X[y == 1].mean(axis=0)), pooled,
                           out=np.full(4, np.nan), where=pooled > 0)
        separation.append({'Method': method, **{f'Input {i + 1}': v for i, v in enumerate(values)}})
        transformer = data['preprocessor'].named_steps['representation']
        if method == 'PCA':
            variance = float(transformer.explained_variance_ratio_.sum())
        elif method == 'ANOVA':
            indices = transformer.get_support(indices=True)
            features = pd.DataFrame({'Feature': data['feature_names'][indices],
                                     'ANOVA F-statistic': transformer.scores_[indices]}).sort_values(
                                         'ANOVA F-statistic', ascending=False).reset_index(drop=True)
    return variance, features, pd.DataFrame(separation).set_index('Method')


def supporting_compression(paths):
    """Restore first-fold training and verify all nine seed-study validation scores."""
    rows, models = [], {}
    for method in REPRESENTATIONS:
        prepared = prepare_compression_fold(1, method, compression_pipeline(paths, 1, method))
        for seed in [7, 21, 42]:
            model = (compression_model(paths, 1, method) if seed == 42 else read_npz(
                paths['supervised_compression_robustness'] / f'{method.lower()}_seed_{seed}.npz'))
            if seed == 42:
                models[method] = model
            scores = circuit_outputs(make_circuit(3), model['weights'], prepared['X_val'])
            threshold, _ = select_quantum_threshold(prepared['y_val'], scores)
            rows.append({'Method': method, 'Seed': seed, 'Best Validation MSE': float(model['val_loss'].min()),
                         'Best Epoch': int(model['best_epoch']), 'Threshold': threshold,
                         **evaluate(prepared['y_val'], classify(scores, threshold)),
                         'Runtime (s)': float(model['runtime_seconds'])})
    seeds = pd.DataFrame(rows)
    _check_table(seeds, paths['supervised_compression_robustness'] / 'seed_metrics.csv')
    seed_summary = summarize(seeds, 'Method', ['Best Validation MSE', 'Balanced Accuracy',
                             'Malignant Recall', 'Malignant F1', 'Runtime (s)']).reindex(REPRESENTATIONS)
    _check_table(seed_summary, paths['supervised_compression_robustness'] / 'seed_summary.csv', index_col=0)
    full = seeds.loc[seeds['Seed'] == 42].drop(columns='Seed').reset_index(drop=True)
    _check_table(full, paths['supervised_compression_training'] / 'validation_summary.csv')
    return models, seeds


def cross_notebook_comparison(paths, quantum):
    """Read exact fold means. Parameter counts distinguish quantum and readout weights."""
    pca = load_cv(paths['cross_validation'])
    reupload = load_reuploading_cv(paths['reuploading_cross_validation'])
    compact = load_compact_cv(paths)
    readout = pd.read_csv(paths['multi_observable_readout'] / 'all_fold_metrics.csv')
    groups = [('01: PCA + PQC', 36, 0, pca),
              ('02: Original re-uploading', 96, 0, reupload[reupload['Architecture'] == 'Original']),
              ('03: Compact PCA (4 PCs)', 24, 0, compact[compact['PCA Components'] == 4]),
              ('03: Compact PCA (8 PCs)', 24, 0, compact[compact['PCA Components'] == 8]),
              ('04: Four-observable readout', 36, 5, readout[readout['Model'] == 'Logistic readout (Z0-Z3)'])]
    groups += [(f'05: {method} + PQC', 36, 0, quantum[quantum['Method'] == method]) for method in ['PLS', 'ANOVA']]
    return pd.DataFrame([{'Approach': name, 'Qubits': 4, 'Quantum parameters': parameters,
                          'Classical readout parameters': readout_parameters,
                          'Balanced Accuracy mean': frame['Balanced Accuracy'].mean(),
                          'Balanced Accuracy std': frame['Balanced Accuracy'].std()}
                         for name, parameters, readout_parameters, frame in groups])


def compression_analysis(paths, verify_quantum=True):
    quantum, verification = load_compression_cv(paths, verify_quantum)
    directory = paths['supervised_compression_benchmark']
    classical = pd.read_csv(directory / 'classical_fold_metrics.csv')
    expected = pd.MultiIndex.from_product([range(1, 6), REPRESENTATIONS, ['Logistic Regression', 'RBF SVM']])
    actual = pd.MultiIndex.from_frame(classical[['Fold', 'Representation', 'Classifier']])
    if actual.has_duplicates or set(actual) != set(expected):
        raise ValueError('The classical benchmark must contain all 30 fold-model combinations.')
    combined = combined_metrics(quantum, classical)
    summary = summarize(combined, ['Classifier', 'Representation'], METRICS + ['Training Runtime (s)'])
    _check_table(combined, directory / 'combined_fold_metrics.csv')
    _check_table(summary, directory / 'combined_summary.csv', index_col=[0, 1])
    _check_table(summarize(classical, ['Classifier', 'Representation'], METRICS + ['Training Runtime (s)']),
                 directory / 'classical_summary.csv', index_col=[0, 1])
    effects = representation_effects(combined)
    _check_table(effects, directory / 'representation_effects.csv')
    cv_summary = summarize(quantum, 'Method', METRICS + ['Runtime (s)']).reindex(REPRESENTATIONS)
    _check_table(cv_summary, paths['supervised_compression_cross_validation'] / 'cv_summary.csv', index_col=0)
    paired = quantum.pivot(index='Fold', columns='Method', values='Balanced Accuracy').reindex(columns=REPRESENTATIONS)
    for method in ['PLS', 'ANOVA']:
        paired[f'{method} - PCA'] = paired[method] - paired['PCA']
    _check_table(paired, paths['supervised_compression_cross_validation'] / 'paired_balanced_accuracy.csv', index_col=0)
    paired_summary = effects[effects['Classifier'] == 'Quantum PQC'].drop(columns='Classifier').reset_index(drop=True)
    paired_summary['Comparison'] = paired_summary['Comparison'].str.replace(' - PCA', ' vs PCA', regex=False)
    _check_table(paired_summary, paths['supervised_compression_cross_validation'] / 'paired_summary.csv')
    return dict(compression_folds=quantum, compression_verification=verification,
                compression_cv_summary=cv_summary, compression_paired=paired,
                compression_benchmark=combined, compression_summary=summary,
                compression_effects=effects, compression_project_comparison=cross_notebook_comparison(paths, quantum))


def run_compression_experiment(root, specification, resume=None):
    """Reproduce one study in a dated run. No reserved test observations are used."""
    from experiments import _atomic_write, _npz_write, _json_write, _hashes, _verify_files
    if set(specification) - {'experiment', 'study', 'training'}:
        raise ValueError('Unknown compression configuration setting.')
    study = specification['study']
    if study not in {'pilot', 'full', 'seeds', 'cross_validation', 'benchmark'}:
        raise ValueError('Unknown compression study.')
    if study == 'benchmark' and 'training' in specification:
        raise ValueError('The classical benchmark does not accept quantum training settings.')
    config = TrainingConfig(**specification.get('training', {}))
    if config.n_layers != 3 or config.n_qubits != 4:
        raise ValueError('Compression studies use the original three-layer, four-qubit circuit.')
    path = new_run(root, specification) if resume is None else resume_run(root, specification, resume)
    records = []
    for fold in (range(1, 6) if study in {'cross_validation', 'benchmark'} else [1]):
        for method in REPRESENTATIONS:
            prepared = prepare_compression_fold(fold, method)
            fit_rows, val_rows = np.arange(len(prepared['y_train'])), np.arange(len(prepared['y_val']))
            if study == 'pilot':
                fit_rows, _ = train_test_split(fit_rows, train_size=24, stratify=prepared['y_train'], random_state=42)
                val_rows, _ = train_test_split(val_rows, train_size=12, stratify=prepared['y_val'], random_state=42)
            variants = (['Logistic Regression', 'RBF SVM'] if study == 'benchmark' else
                        [7, 21, 42] if study == 'seeds' else [config.seed])
            for variant in variants:
                name = str(variant).lower().replace(' ', '_')
                unit = path / f'fold_{fold}' / method.lower() / name
                unit.mkdir(parents=True, exist_ok=True)
                if (unit / 'complete.json').is_file():
                    import json
                    complete = json.loads((unit / 'complete.json').read_text())
                    _verify_files(unit, complete['files'])
                    records.append(complete['metrics'])
                    continue
                _atomic_write(unit / 'preprocessing.joblib', lambda p: joblib.dump(prepared['preprocessor'], p))
                outer = study in {'cross_validation', 'benchmark'}
                X_eval = prepared['X_eval'] if outer else prepared['X_val'][val_rows]
                y_eval = prepared['y_eval'] if outer else prepared['y_val'][val_rows]
                indices = dict(preprocessing_fit_indices=prepared['train_indices'],
                               fit_indices=prepared['train_indices'][fit_rows],
                               validation_indices=prepared['val_indices'][val_rows],
                               evaluation_indices=prepared['eval_indices'] if outer else prepared['val_indices'][val_rows])
                if study == 'benchmark':
                    estimator = (LogisticRegression(C=1., solver='lbfgs', max_iter=1000)
                                 if variant == 'Logistic Regression' else SVC(C=1., kernel='rbf', gamma='scale'))
                    start = perf_counter()
                    estimator.fit(prepared['X_train'], prepared['y_train'])
                    runtime = perf_counter() - start
                    predictions = estimator.predict(X_eval)
                    _atomic_write(unit / 'model.joblib', lambda p: joblib.dump(estimator, p))
                    _npz_write(unit / 'evaluation.npz', dict(**indices, labels=y_eval, predictions=predictions))
                    record = {'Fold': fold, 'Representation': method, 'Classifier': variant,
                              **evaluate(y_eval, predictions), 'Training Runtime (s)': runtime}
                    model_file = 'model.joblib'
                else:
                    settings = replace(config, seed=variant)
                    start = perf_counter()
                    model = train_pqc(prepared['X_train'][fit_rows], prepared['y_train'][fit_rows],
                                      prepared['X_val'][val_rows], prepared['y_val'][val_rows], settings)
                    runtime = perf_counter() - start
                    model.update(runtime_seconds=runtime)
                    _npz_write(unit / 'model.npz', model)
                    validation = circuit_outputs(make_circuit(3), model['weights'], prepared['X_val'][val_rows])
                    outputs = circuit_outputs(make_circuit(3), model['weights'], X_eval)
                    threshold, validation_ba = select_quantum_threshold(prepared['y_val'][val_rows], validation)
                    predictions = classify(outputs, threshold)
                    _npz_write(unit / 'evaluation.npz', dict(**indices, inner_val_outputs=validation,
                        inner_val_labels=prepared['y_val'][val_rows], outer_outputs=outputs, outer_labels=y_eval,
                        outer_predictions=predictions, selected_threshold=threshold))
                    record = {'Fold': fold, 'Method': method, 'Seed': variant,
                              'Best Validation MSE': float(model['val_loss'].min()),
                              'Final Training MSE': float(model['train_loss'][-1]),
                              'Best Epoch': int(model['best_epoch']), 'Threshold': threshold,
                              'Inner Validation Balanced Accuracy': validation_ba,
                              **evaluate(y_eval, predictions), 'Runtime (s)': runtime}
                    model_file = 'model.npz'
                _json_write(unit / 'complete.json', {'metrics': record, 'files': _hashes(unit,
                             ['preprocessing.joblib', model_file, 'evaluation.npz'])})
                records.append(record)
                pd.DataFrame(records).to_csv(path / 'fold_metrics.csv', index=False)
    frame = pd.DataFrame(records)
    frame.to_csv(path / 'fold_metrics.csv', index=False)
    groups, metrics = (['Classifier', 'Representation'], METRICS + ['Training Runtime (s)']) if study == 'benchmark' else (
        'Method', METRICS + ['Runtime (s)'])
    summarize(frame, groups, metrics).to_csv(path / 'summary.csv')
    return path

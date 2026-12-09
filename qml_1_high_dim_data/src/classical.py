"""Classical development benchmarks and reproduction of frozen final training."""
import json
from pathlib import Path
from time import perf_counter
from storage import new_run
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from core import (development_split, outer_folds, preprocessing, classify, evaluate,
                  select_classical_threshold, TrainingConfig, train_pqc)


def estimator(name, **parameters):
    if name == 'Logistic Regression':
        return LogisticRegression(max_iter=2000, **parameters)
    return SVC(kernel='rbf', **parameters)


def run_classical(root, specification):
    """Fit standard, matched-default and validation-selected development baselines."""
    if set(specification) - {'experiment', 'study'}:
        raise ValueError('Classical settings are fixed by the published protocol.')
    study = specification['study']
    if study not in {'standard', 'matched', 'selected'}:
        raise ValueError('Classical study must be standard, matched or selected.')
    path = new_run(root, specification)
    data, development, _ = development_split()
    X, y = data.data[development], data.target[development]
    records = []
    for fold, (outer_train, outer) in enumerate(outer_folds(X, y), 1):
        fit, validation = train_test_split(outer_train, test_size=.2,
                                          stratify=y[outer_train], random_state=42)
        if study == 'standard':
            fit = outer_train
        for components in ([2, 4, 7, 30] if study == 'standard' else [4]):
            prep = (Pipeline([('scaler', StandardScaler()), ('pca', PCA(components))])
                    if study == 'standard' else preprocessing(components))
            train_X = prep.fit_transform(X[fit])
            validation_X = prep.transform(X[validation])
            outer_X = prep.transform(X[outer])
            for name in ['Logistic Regression', 'RBF SVM']:
                start = perf_counter()
                grid = ({'C': [.01, .1, 1, 10]} if name == 'Logistic Regression'
                        else {'C': [.1, 1, 10], 'gamma': ['scale', .01, .1, 1]})
                best_score = -np.inf
                for parameters in (ParameterGrid(grid) if study == 'selected' else [{}]):
                    candidate = estimator(name, **parameters).fit(train_X, y[fit])
                    threshold, score = (select_classical_threshold(y[validation],
                        -candidate.decision_function(validation_X)) if study == 'selected' else (0., 0.))
                    if score > best_score:
                        model, selected, best_score, best_parameters = candidate, threshold, score, parameters
                scores = -model.decision_function(outer_X)
                predictions = classify(scores, selected) if study == 'selected' else model.predict(outer_X)
                elapsed = perf_counter() - start
                unit = path / f'fold_{fold}_{components}_{"lr" if name == "Logistic Regression" else "svm"}'
                unit.mkdir()
                joblib.dump({'preprocessing': prep, 'classifier': model}, unit / 'model.joblib')
                np.savez(unit / 'evaluation.npz', fit_indices=development[fit],
                         validation_indices=development[validation] if study == 'selected' else np.array([], dtype=int),
                         evaluation_indices=development[outer], outputs=scores, labels=y[outer],
                         predictions=predictions, threshold=selected,
                         validation_outputs=-model.decision_function(validation_X) if study == 'selected' else [],
                         validation_labels=y[validation] if study == 'selected' else [])
                records.append({'Fold': fold, 'Model': name, 'PCA Components': components,
                    'Selected Threshold': selected, 'Best Parameters': json.dumps(best_parameters),
                    'Runtime (s)': elapsed, **evaluate(y[outer], predictions)})
                pd.DataFrame(records).to_csv(path / 'fold_metrics.csv', index=False)
    (path / 'complete.json').write_text(json.dumps({'units': len(records)}) + '\n')
    return path


def run_frozen_training(root, specification):
    """Refit the fixed final models on development data without test evaluation."""
    if specification != {'experiment': 'frozen_final'}:
        raise ValueError('The frozen final configuration does not accept overrides.')
    from artifacts import experiment_paths
    config = json.loads((experiment_paths(root)['final_evaluation'] / 'configuration.json').read_text())
    path = new_run(root, specification)
    data, development, _ = development_split()
    fit, validation = train_test_split(development, test_size=.2,
                                      stratify=data.target[development], random_state=42)
    prep = preprocessing(config['pca_components'])
    X_fit = prep.fit_transform(data.data[fit])
    X_validation = prep.transform(data.data[validation])
    model = train_pqc(X_fit, data.target[fit], X_validation, data.target[validation],
        TrainingConfig(n_layers=config['pqc_layers'], epochs=config['pqc_epochs'], seed=config['pqc_seed']))
    np.savez(path / 'final_pqc_model.npz', **model)
    config['pqc_best_epoch'] = int(model['best_epoch'])
    lr = estimator('Logistic Regression', C=config['logistic_regression_C']).fit(X_fit, data.target[fit])
    joblib.dump({**prep.named_steps, 'logistic_regression': lr}, path / 'preprocessing_and_classical.joblib')
    np.savez(path / 'data_indices.npz', fit_indices=fit, validation_indices=validation)
    (path / 'configuration.json').write_text(json.dumps(config, indent=2) + '\n')
    (path / 'complete.json').write_text(json.dumps({'best_epoch': int(model['best_epoch'])}) + '\n')
    return path

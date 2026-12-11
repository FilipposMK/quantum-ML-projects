"""Opt-in development experiments. Never access held-out test observations."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from storage import new_run, resume_run
import joblib
import numpy as np
import pandas as pd
from core import (TrainingConfig, development_split, outer_folds,
    preprocessing, train_pqc, make_circuit, circuit_outputs, classify, evaluate,
    select_quantum_threshold, prepare_reuploading_fold, reuploading_variant)

def run_experiment(root, specification, resume=None):
    """Reuse completed units on resume. Interrupted training restarts that unit.

    Each new run stores its specification, software versions, sample indices,
    fitted preprocessing, checkpoint, losses, outputs and derived metrics.
    Published result directories cannot be selected for writes.
    """
    root = Path(root).resolve()
    kind = specification['experiment']
    if kind == 'supervised_compression':
        from compression import run_compression_experiment
        return run_compression_experiment(root, specification, resume)
    if kind == 'multi_observable_readout':
        if resume is not None:
            raise ValueError('Readout studies start a new dated run and do not support resume.')
        from readout import run_readout_experiment
        return run_readout_experiment(root, specification)
    if kind == 'compact_pca':
        return run_compact_experiment(root, specification, resume)
    if kind in {'classical', 'frozen_final'}:
        if resume is not None:
            raise ValueError('Classical and frozen-final runs start in a new directory. Resume is available for quantum development studies.')
        from classical import run_classical, run_frozen_training
        return (run_classical if kind == 'classical' else run_frozen_training)(root, specification)
    if kind == 'reuploading':
        return run_reuploading_experiment(root, specification, resume)
    if kind not in {'depth', 'seed_study', 'cross_validation'}:
        raise ValueError('Supported experiments: depth, seed_study, cross_validation')
    config = TrainingConfig(**specification.get('training', {}))
    path = new_run(root, specification) if resume is None else resume_run(root, specification, resume)
    data, development, _ = development_split()
    X, y = data.data[development], data.target[development]
    if kind == 'cross_validation':
        units = [(f'fold_{i}', tr, ev, config) for i,(tr,ev) in enumerate(outer_folds(X,y),1)]
    else:
        from sklearn.model_selection import train_test_split
        tr, ev = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
        choices = specification.get('depths', [1,2,3]) if kind == 'depth' else specification.get('seeds', [7,21,42])
        units = [(f'depth_{v}' if kind == 'depth' else f'seed_{v}', tr, ev,
                  replace(config, n_layers=v) if kind == 'depth' else replace(config, seed=v)) for v in choices]
    records = []
    for name, tr, ev, settings in units:
        unit = path / name
        if (unit / 'complete.json').is_file():
            complete = json.loads((unit / 'complete.json').read_text())
            if 'files' not in complete:
                raise ValueError('This run has no integrity record. Start a new run instead of resuming it.')
            _verify_files(unit, complete['files'])
            records.append({k: v for k, v in complete.items() if k != 'files'})
            continue
        unit.mkdir(exist_ok=True)
        if kind == 'cross_validation':
            from sklearn.model_selection import train_test_split
            fit, val = train_test_split(tr, test_size=.2, stratify=y[tr], random_state=42)
        else:
            fit, val = tr, ev
        prep = preprocessing(settings.n_qubits)
        train_angles = prep.fit_transform(X[fit])
        val_angles, eval_angles = prep.transform(X[val]), prep.transform(X[ev])
        start = perf_counter()
        trained = train_pqc(train_angles, y[fit], val_angles, y[val], settings)
        runtime = perf_counter() - start
        _npz_write(unit / 'model.npz', dict(**trained, runtime_seconds=runtime))
        _atomic_write(unit / 'preprocessing.joblib', lambda p: joblib.dump(prep, p))
        circuit = make_circuit(settings.n_layers, settings.n_qubits)
        val_scores = circuit_outputs(circuit, trained['weights'], val_angles)
        scores = circuit_outputs(circuit, trained['weights'], eval_angles)
        threshold = select_quantum_threshold(y[val], val_scores)[0] if kind == 'cross_validation' else 0.
        predictions = classify(scores, threshold)
        _npz_write(unit / 'evaluation.npz', dict(fit_indices=development[fit], validation_indices=development[val],
                 evaluation_indices=development[ev], validation_outputs=val_scores, validation_labels=y[val],
                 outputs=scores, labels=y[ev], predictions=predictions, threshold=threshold))
        record = dict(Unit=name, Threshold=threshold, Best_Epoch=int(trained['best_epoch']),
                      Runtime_seconds=runtime, **evaluate(y[ev], predictions))
        _json_write(unit / 'complete.json', {**record, 'files': _hashes(unit,
            ['model.npz', 'preprocessing.joblib', 'evaluation.npz'])})
        records.append(record)
        pd.DataFrame(records).to_csv(path / 'summary.csv', index=False)
    pd.DataFrame(records).to_csv(path / 'summary.csv', index=False)
    return path


def _atomic_write(path, writer):
    """Replace a file only after its complete temporary payload has been written."""
    path = Path(path)
    # Short names keep nested experiment paths usable on Windows.
    temporary = path.with_name('.' + uuid4().hex[:12] + '.tmp')
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_write(path, value):
    _atomic_write(path, lambda p: p.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8'))


def _npz_write(path, values):
    def write(p):
        with p.open('wb') as stream:
            np.savez(stream, **values)
    _atomic_write(path, write)


def _hashes(directory, names):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}


def _verify_files(directory, hashes):
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Incomplete or modified saved artifact: {path}')


def run_compact_cv_model(unit, prepared, development, n_components, settings,
                         fold, study, fit_rows, val_rows):
    """Train or restore one compact model, then save its selected evaluation."""
    from artifacts import read_npz
    from core import make_compact_pca_circuit
    unit.mkdir(parents=True, exist_ok=True)
    if (unit / 'complete.json').is_file():
        complete = json.loads((unit / 'complete.json').read_text())
        _verify_files(unit, complete['files'])
        return complete['metrics']
    circuit = make_compact_pca_circuit(n_components)
    checkpoint = unit / 'checkpoint.json'
    if checkpoint.is_file():
        _verify_files(unit, json.loads(checkpoint.read_text()))
        model = read_npz(unit / 'model.npz')
    else:
        start = perf_counter()
        model = train_pqc(prepared['X_train'][fit_rows], prepared['y_train'][fit_rows],
                          prepared['X_val'][val_rows], prepared['y_val'][val_rows], settings, circuit=circuit)
        model.update(runtime_seconds=perf_counter() - start, n_components=n_components)
        _atomic_write(unit / 'preprocessing.joblib', lambda p: joblib.dump(prepared['preprocessor'], p))
        _npz_write(unit / 'model.npz', model)
        _json_write(checkpoint, _hashes(unit, ['model.npz', 'preprocessing.joblib']))
    for key, expected in {**vars(settings), 'n_components': n_components}.items():
        if not np.array_equal(model[key], expected):
            raise ValueError(f'Checkpoint setting mismatch: {key}')
    val_scores = circuit_outputs(circuit, model['weights'], prepared['X_val'][val_rows])
    y_val = prepared['y_val'][val_rows]
    threshold, validation_ba = select_quantum_threshold(y_val, val_scores)
    is_cv = study == 'cross_validation'
    outputs = circuit_outputs(circuit, model['weights'], prepared['X_eval']) if is_cv else val_scores
    labels = prepared['y_eval'] if is_cv else y_val
    evaluation_indices = prepared['eval_indices'] if is_cv else prepared['validation_indices'][val_rows]
    predictions = classify(outputs, threshold)
    _npz_write(unit / 'evaluation.npz', dict(
        preprocessing_fit_indices=development[prepared['fit_indices']],
        training_indices=development[prepared['fit_indices'][fit_rows]],
        validation_indices=development[prepared['validation_indices'][val_rows]],
        evaluation_indices=development[evaluation_indices], validation_outputs=val_scores,
        validation_labels=y_val, outputs=outputs, labels=labels, predictions=predictions,
        threshold=threshold, threshold_grid=np.linspace(-1, 1, 201)))
    row = {'Fold': fold, 'PCA Components': n_components, 'Seed': settings.seed,
           'Evaluation': 'outer fold' if is_cv else 'inner validation',
           'Best Epoch': int(model['best_epoch']), 'Best Validation MSE': float(model['val_loss'].min()),
           'Threshold': threshold, 'Inner Validation Balanced Accuracy': validation_ba,
           'Runtime (s)': float(model['runtime_seconds']), **evaluate(labels, predictions)}
    _json_write(unit / 'complete.json', {'metrics': row, 'files': _hashes(unit,
        ['model.npz', 'preprocessing.joblib', 'evaluation.npz', 'checkpoint.json'])})
    return row


def run_compact_experiment(root, specification, resume=None):
    """Run compact PCA pilot, full, seed or CV studies on development data only."""
    from sklearn.model_selection import train_test_split
    from core import prepare_compact_cv_fold
    allowed = {'experiment', 'study', 'components', 'seeds', 'folds', 'training', 'pilot_samples'}
    if set(specification) - allowed:
        raise ValueError('Unknown compact PCA configuration field.')
    study = specification['study']
    if study not in {'pilot', 'full', 'seeds', 'cross_validation'}:
        raise ValueError('Unknown compact PCA study.')
    settings = TrainingConfig(**specification['training'])
    if settings.n_layers != 2 or settings.n_qubits != 4 or settings.epochs < 1 or settings.batch_size < 1 or settings.learning_rate <= 0:
        raise ValueError('Compact models require two blocks, four qubits and positive training settings.')
    components = specification['components']
    seeds = specification.get('seeds', [settings.seed])
    folds = specification.get('folds', list(range(1, 6))) if study == 'cross_validation' else [1]
    for values, valid in [(components, {4, 6, 8}), (folds, set(range(1, 6)))]:
        if not values or len(set(values)) != len(values) or not set(values) <= valid:
            raise ValueError('Invalid or repeated components/folds.')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be nonempty and unique.')
    path = new_run(root, specification) if resume is None else resume_run(root, specification, resume)
    data, development, _ = development_split()
    X, y = data.data[development], data.target[development]
    partitions, rows = outer_folds(X, y), []
    for fold in folds:
        for n in components:
            prepared = prepare_compact_cv_fold(X, y, *partitions[fold - 1], n)
            fit_rows, val_rows = np.arange(len(prepared['y_train'])), np.arange(len(prepared['y_val']))
            if study == 'pilot':
                train_count, val_count = specification.get('pilot_samples', [24, 12])
                fit_rows, _ = train_test_split(fit_rows, train_size=train_count, stratify=prepared['y_train'], random_state=42)
                val_rows, _ = train_test_split(val_rows, train_size=val_count, stratify=prepared['y_val'], random_state=42)
            for seed in seeds:
                row = run_compact_cv_model(path / f'fold_{fold}/pca_{n}/seed_{seed}', prepared,
                    development, n, replace(settings, seed=seed), fold, study, fit_rows, val_rows)
                rows.append(row)
                _atomic_write(path / 'summary.csv', lambda p: pd.DataFrame(rows).to_csv(p, index=False))
    return path


def run_reuploading_experiment(root, specification, resume=None):
    """Run development studies with atomic checkpoints and verified unit resumption.

    Completed models can resume evaluation. Incomplete optimization starts again.
    Published evidence is never a valid output destination.
    """
    from sklearn.model_selection import train_test_split
    from artifacts import read_npz

    root = Path(root).resolve()
    allowed = {'experiment', 'study', 'variants', 'seeds', 'folds', 'training',
               'split_seed', 'threshold_grid', 'pilot_samples'}
    if set(specification) - allowed:
        raise ValueError('Unknown re-uploading configuration field.')
    study = specification['study']
    if study not in {'pilot', 'full', 'seeds', 'cross_validation'}:
        raise ValueError('Unknown re-uploading study.')
    config = TrainingConfig(**specification['training'])
    if config.n_layers != int(np.ceil(30 / config.n_qubits)):
        raise ValueError('n_layers must equal the number of uploading blocks.')
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError('Training settings must be positive.')
    variants = specification['variants']
    if not variants or len(set(variants)) != len(variants):
        raise ValueError('Variants must be a nonempty list without duplicates.')
    for name in variants:
        reuploading_variant(name, 30, config.n_qubits)
    seeds = specification.get('seeds', [config.seed])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be a nonempty list without duplicates.')
    fold_numbers = specification.get('folds', [1]) if study == 'cross_validation' else [1]
    if not fold_numbers or len(set(fold_numbers)) != len(fold_numbers) or any(f not in range(1,6) for f in fold_numbers):
        raise ValueError('Fold numbers must be unique values from 1 to 5.')
    low, high, count = specification.get('threshold_grid', [-1, 1, 201])
    if not -1 <= low < high <= 1 or not isinstance(count, int) or count < 2:
        raise ValueError('Invalid threshold grid.')
    grid = np.linspace(low, high, count)
    path = new_run(root, specification) if resume is None else resume_run(root, specification, resume)

    split_seed = specification.get('split_seed', 42)
    data, development, _ = development_split(split_seed)
    X, y = data.data[development], data.target[development]
    folds = outer_folds(X, y, split_seed)
    rows = []
    for fold in fold_numbers:
        train, outer = folds[fold-1]
        prepared = prepare_reuploading_fold(X, y, train, outer, split_seed)
        fit_rows = np.arange(len(prepared['y_fit']))
        val_rows = np.arange(len(prepared['y_val']))
        if study == 'pilot':
            train_count, val_count = specification.get('pilot_samples', [24, 12])
            fit_rows, _ = train_test_split(fit_rows, train_size=train_count,
                stratify=prepared['y_fit'], random_state=split_seed)
            val_rows, _ = train_test_split(val_rows, train_size=val_count,
                stratify=prepared['y_val'], random_state=split_seed)
        for name in variants:
            order = prepared['orders']['original' if name == 'sparse' else name]
            for seed in seeds:
                settings = replace(config, seed=seed)
                unit = path / f'fold_{fold}' / name / f'seed_{seed}'
                unit.mkdir(parents=True, exist_ok=True)
                if (unit / 'complete.json').is_file():
                    complete = json.loads((unit / 'complete.json').read_text())
                    _verify_files(unit, complete['files'])
                    rows.append(complete['metrics'])
                    continue
                checkpoint = unit / 'checkpoint.json'
                if checkpoint.is_file():
                    _verify_files(unit, json.loads(checkpoint.read_text()))
                    model = read_npz(unit / 'model.npz')
                else:
                    circuit = reuploading_variant(name, 30, settings.n_qubits)
                    start = perf_counter()
                    model = train_pqc(prepared['X_fit'][fit_rows][:, order], prepared['y_fit'][fit_rows],
                                      prepared['X_val'][val_rows][:, order], prepared['y_val'][val_rows],
                                      settings, circuit=circuit)
                    model['runtime_seconds'] = perf_counter() - start
                    model['feature_order'] = order
                    model['variant'] = name
                    _atomic_write(unit / 'preprocessing.joblib', lambda p: joblib.dump(prepared['scaler'], p))
                    _npz_write(unit / 'model.npz', model)
                    _json_write(checkpoint, _hashes(unit, ['model.npz','preprocessing.joblib']))
                for key, expected in vars(settings).items():
                    if not np.array_equal(model[key], expected):
                        raise ValueError(f'Checkpoint setting mismatch: {key}')
                np.testing.assert_array_equal(model['feature_order'], order)
                if str(model['variant']) != name:
                    raise ValueError('Checkpoint variant mismatch.')
                scaler = joblib.load(unit / 'preprocessing.joblib')
                validation_indices = prepared['validation_indices'][val_rows]
                evaluation_indices = outer if study == 'cross_validation' else validation_indices
                circuit = reuploading_variant(name, 30, settings.n_qubits)
                val_scores = circuit_outputs(circuit, model['weights'], scaler.transform(X[validation_indices])[:,order])
                threshold, val_score = select_quantum_threshold(y[validation_indices], val_scores, grid)
                outputs = circuit_outputs(circuit, model['weights'], scaler.transform(X[evaluation_indices])[:,order]) if study == 'cross_validation' else val_scores
                predictions = classify(outputs, threshold)
                _npz_write(unit / 'evaluation.npz', dict(
                    preprocessing_fit_indices=development[prepared['fit_indices']],
                    training_indices=development[prepared['fit_indices'][fit_rows]],
                    validation_indices=development[validation_indices],
                    evaluation_indices=development[evaluation_indices],
                    validation_outputs=val_scores, validation_labels=y[validation_indices],
                    outputs=outputs, labels=y[evaluation_indices], predictions=predictions,
                    threshold=threshold, threshold_grid=grid))
                row = {'Fold':fold, 'Variant':name, 'Seed':seed,
                       'Evaluation': 'outer fold' if study == 'cross_validation' else 'inner validation',
                       'Threshold':threshold, 'Best Epoch':int(model['best_epoch']),
                       'Validation Balanced Accuracy':val_score,
                       'Runtime (s)':float(model['runtime_seconds']),
                       **evaluate(y[evaluation_indices], predictions)}
                files = _hashes(unit, ['model.npz','preprocessing.joblib','evaluation.npz','checkpoint.json'])
                _json_write(unit / 'complete.json', {'metrics':row, 'files':files})
                rows.append(row)
                _atomic_write(path / 'summary.csv', lambda p: pd.DataFrame(rows).to_csv(p,index=False))
    _atomic_write(path / 'summary.csv', lambda p: pd.DataFrame(rows).to_csv(p,index=False))
    return path

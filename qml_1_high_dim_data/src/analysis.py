"""Read-only scientific summaries shared by reports and the command line."""
import numpy as np
import pandas as pd
from pathlib import Path
from artifacts import (experiment_paths, load_cv, load_reuploading_cv,
    load_reuploading_exploration, reuploading_validation_summary, final_inference, read_npz,
    load_compact_training, load_compact_cv, verify_compact_training)
from core import (METRICS, development_split, circuit_resources, make_circuit,
    make_reuploading_circuit, make_sparse_reuploading_circuit, make_compact_pca_circuit,
    inner_split, outer_folds, evaluate, classify)


def compact_analysis(paths):
    """Summarize compact models and compare matched folds across all three notebooks."""
    entries = load_compact_training(paths)
    cv = load_compact_cv(paths)
    seeds = pd.read_csv(paths['compact_pca_seeds'] / 'seed_metrics.csv')
    training = pd.DataFrame([{'PCA Components': n, 'Best Epoch': int(e['model']['best_epoch']),
        'Final Training MSE': float(e['model']['train_loss'][-1]),
        'Best Validation MSE': float(e['model']['val_loss'].min()),
        'Runtime (s)': float(e['model']['runtime_seconds'])} for n, e in entries.items()])
    validation = pd.DataFrame([{'PCA Components': n, 'Decision rule': label,
        'Threshold': float(threshold), **evaluate(e['validation']['labels'], classify(e['validation']['outputs'], threshold))}
        for n, e in entries.items() for label, threshold in [('Default', 0.), ('Selected', e['validation']['optimized_threshold'])]])
    for label, file in [('Default', 'default_threshold_metrics.csv'), ('Selected', 'optimized_threshold_metrics.csv')]:
        recorded = pd.read_csv(paths['compact_pca_training'] / file)
        np.testing.assert_allclose(validation.loc[validation['Decision rule'] == label, METRICS + ['Threshold']],
                                   recorded[METRICS + ['Threshold']], atol=1e-12, rtol=0)
    cumulative = np.cumsum(entries[8]['preprocessor'].named_steps['pca'].explained_variance_ratio_)
    variance = pd.DataFrame({'PCA Components': [4, 6, 8],
        'Explained variance': [cumulative[n - 1] for n in [4, 6, 8]],
        'Additional variance vs. 4 PCs': [cumulative[n - 1] - cumulative[3] for n in [4, 6, 8]]})
    pca = load_cv(paths['cross_validation'])
    reupload = load_reuploading_cv(paths['reuploading_cross_validation'])
    classical = pd.read_csv(paths['classical_model_selection'] / 'fold_metrics.csv')
    groups = {'PCA + PQC': pca, 'Data Re-uploading': reupload.loc[reupload['Architecture'] == 'Original'],
              'Compact PCA (4 PCs)': cv.loc[cv['PCA Components'] == 4],
              'Compact PCA (8 PCs)': cv.loc[cv['PCA Components'] == 8],
              'Logistic Regression': classical.loc[classical['Model'] == 'Logistic Regression']}
    means = pd.DataFrame({name: rows[METRICS].mean() for name, rows in groups.items()}).T
    deviations = pd.DataFrame({name: rows[METRICS].std() for name, rows in groups.items()}).T
    performance = means.copy()
    performance.insert(2, 'BA Std', deviations['Balanced Accuracy'])
    performance.index.name = 'Model'
    resource_rows = []
    for name, circuit, features, shape, epochs, time_key in [
        ('PCA + PQC', make_circuit(3), 4, (3, 4, 3), 20, 'Training Time (s)'),
        ('Data Re-uploading', make_reuploading_circuit(), 30, (8, 4, 3), 16, 'Runtime (s)'),
        ('Compact PCA (4 PCs)', make_compact_pca_circuit(4), 4, (2, 4, 3), 16, 'Runtime (s)'),
        ('Compact PCA (8 PCs)', make_compact_pca_circuit(8), 8, (2, 4, 3), 16, 'Runtime (s)')]:
        resource_rows.append({'Model': name, 'Features': features, 'Epochs': epochs,
            **circuit_resources(circuit, np.zeros(features), np.zeros(shape)),
            'Training Time (s)': groups[name][time_key].mean()})
    resources = pd.DataFrame(resource_rows).set_index('Model')
    resources['Training Time (min)'] = resources['Training Time (s)'] / 60
    resources['Relative to PCA + PQC'] = resources['Training Time (s)'] / resources.loc['PCA + PQC', 'Training Time (s)']
    paired = pca[['Fold', 'Balanced Accuracy']].rename(columns={'Balanced Accuracy': 'PCA + PQC'})
    differences = []
    for name, rows in groups.items():
        if name in ['PCA + PQC', 'Logistic Regression']:
            continue
        paired = paired.merge(rows[['Fold', 'Balanced Accuracy']].rename(columns={'Balanced Accuracy': name}),
                              on='Fold', validate='one_to_one')
        diff = paired['PCA + PQC'] - paired[name]
        differences.append({'Comparison': f'PCA + PQC vs {name}', 'Mean BA Difference': diff.mean(),
            'Std Difference': diff.std(), 'PCA Better Folds': int((diff > 0).sum()),
            'Other Better Folds': int((diff < 0).sum()), 'Tied Folds': int((diff == 0).sum())})
    for name in list(groups)[1:4]:
        paired[f'PCA Advantage vs {name}'] = paired['PCA + PQC'] - paired[name]
    return dict(compact_variance=variance, compact_training=training, compact_validation=validation,
        compact_pilot=pd.read_csv(paths['compact_pca_pilot'] / 'recorded_summary.csv'),
        compact_seeds=seeds, compact_seed_summary=seeds.groupby('PCA Components')[METRICS].agg(['mean', 'std']),
        compact_folds=cv, compact_cv_summary=cv.groupby('PCA Components')[METRICS + ['Runtime (s)']].agg(['mean', 'std']),
        compact_comparison_mean=means, compact_comparison_sd=deviations, compact_performance=performance,
        compact_resources=resources, compact_paired_folds=paired, compact_paired_summary=pd.DataFrame(differences))


def comparison_tables(pca_cv, reupload_cv, classical_cv):
    original = reupload_cv.loc[reupload_cv['Architecture'] == 'Original']
    groups = {'PCA + PQC': pca_cv, 'Data re-uploading': original,
              'Logistic regression': classical_cv.loc[classical_cv['Model'] == 'Logistic Regression']}
    means = pd.DataFrame({name: rows[METRICS].mean() for name, rows in groups.items()}).T
    deviations = pd.DataFrame({name: rows[METRICS].std() for name, rows in groups.items()}).T
    paired = pca_cv[['Fold', 'Balanced Accuracy']].rename(columns={'Balanced Accuracy': 'PCA + PQC'}).merge(
        original[['Fold', 'Balanced Accuracy']].rename(columns={'Balanced Accuracy': 'Data re-uploading'}),
        on='Fold', validate='one_to_one')
    paired['PCA advantage (percentage points)'] = 100 * (paired['PCA + PQC'] - paired['Data re-uploading'])
    return means, deviations, paired


def saved_analysis(root, notebook='all'):
    """Produce tables from selected artifacts. Never fit or write experiment data."""
    if notebook not in {'01', '02', '03', '04', '05', 'all'}:
        raise ValueError('Choose notebook 01, 02, 03, 04, 05 or all.')
    root = Path(root)
    paths = experiment_paths(root)
    tables = {}
    pca = load_cv(paths['cross_validation'])
    classical = pd.read_csv(paths['classical_model_selection'] / 'fold_metrics.csv')
    if notebook in {'01', 'all'}:
        tables.update(pca_folds=pca, classical_selected=classical,
            pca_depth=pd.read_csv(paths['pca_depth'] / 'depth_comparison.csv'),
            pca_seeds=pd.read_csv(paths['seed_study'] / 'summary.csv'),
            pca_thresholds=pd.read_csv(paths['pca_depth'] / 'depth_3_threshold_comparison.csv'),
            classical_standard=pd.read_csv(paths['classical_standard'] / 'classical_fold_results.csv'),
            classical_matched=pd.read_csv(paths['matched_benchmark'] / 'performance_summary.csv', index_col=0),
            final_metrics=pd.read_csv(paths['final_evaluation'] / 'held_out_test_metrics.csv'))
        data, _, test = development_split()
        restored = final_inference(paths['final_evaluation'], data.data[test])
        saved = read_npz(paths['final_evaluation'] / 'held_out_test_predictions.npz')
        for name, values in restored.items():
            np.testing.assert_allclose(values, saved[name], rtol=0, atol=1e-10)
    if notebook in {'02', 'all'}:
        cv = load_reuploading_cv(paths['reuploading_cross_validation'])
        means, deviations, paired = comparison_tables(pca, cv, classical)
        tables.update(reuploading_folds=cv,
            reuploading_validation=reuploading_validation_summary(load_reuploading_exploration(paths)),
            reuploading_seeds=pd.read_csv(paths['reuploading_robustness'] / 'seed_metrics.csv'),
            comparison_mean=means, comparison_sd=deviations, paired_folds=paired)
        tables['reuploading_thresholds'] = pd.read_csv(paths['reuploading_threshold'] / 'comparison.csv')
        tables['reuploading_architecture_pilot'] = pd.read_csv(paths['reuploading_architecture_pilot'] / 'comparison.csv')
        tables['reuploading_order_pilot'] = pd.read_csv(paths['reuploading_feature_order_pilot'] / 'comparison.csv')
        tables['reuploading_ranking'] = pd.read_csv(paths['reuploading_feature_order_pilot'] / 'feature_ranking.csv')
        budget = []
        for epochs, model_key, threshold_key in [
            (8, 'reuploading_training_8_epochs', 'reuploading_threshold_8_epochs'),
            (16, 'reuploading_training', 'reuploading_threshold')]:
            model = read_npz(paths[model_key] / 'model.npz')
            threshold = pd.read_csv(paths[threshold_key] / 'comparison.csv').set_index('Threshold').loc['Optimized']
            budget.append({'Epoch budget': epochs, 'Best Epoch': int(model['best_epoch']),
                'Minimum validation MSE': float(model['val_loss'].min()), 'Threshold': threshold['Value'],
                'Validation balanced accuracy': threshold['Balanced Accuracy']})
        tables['reuploading_budget'] = pd.DataFrame(budget)
        tables['resources'] = pd.DataFrame([
            {'Model': name, **circuit_resources(circuit, np.zeros(features), np.zeros(shape))}
            for name, circuit, features, shape in [
                ('PCA + PQC', make_circuit(3), 4, (3, 4, 3)),
                ('Original re-uploading', make_reuploading_circuit(), 30, (8, 4, 3)),
                ('Sparse re-uploading', make_sparse_reuploading_circuit(), 30, (8, 4, 3))]]).set_index('Model')
        tables['training_cost'] = pd.DataFrame([
            {'Model': 'PCA + PQC', 'Epochs': 20, 'Parameters': 36,
             'Mean training time (s)': pca['Training Time (s)'].mean()},
            {'Model': 'Data re-uploading', 'Epochs': 16, 'Parameters': 96,
             'Mean training time (s)': cv.loc[cv['Architecture'] == 'Original', 'Runtime (s)'].mean()}])
    if notebook in {'03', 'all'}:
        tables.update(compact_analysis(paths))
        data, development, _ = development_split()
        X, y = data.data[development], data.target[development]
        train, _ = outer_folds(X, y)[0]
        _, X_val, _, y_val = inner_split(X[train], y[train])
        verify_compact_training(load_compact_training(paths), X_val, y_val)
    if notebook in {'04', 'all'}:
        from readout import readout_analysis
        tables.update(readout_analysis(paths))
    if notebook in {'05', 'all'}:
        from compression import compression_analysis, supporting_compression, representation_diagnostics
        tables.update(compression_analysis(paths))
        _, seeds = supporting_compression(paths)
        variance, features, separation = representation_diagnostics(paths)
        tables.update(compression_seed_metrics=seeds, compression_selected_features=features,
                      compression_separation=separation,
                      compression_pca_variance=pd.DataFrame({'Retained variance': [variance]}),
                      compression_pilot=pd.read_csv(paths['supervised_compression_pilot'] / 'pilot_summary.csv'))
    return tables

"""Small presentation helpers shared by notebook analyses."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def compression_performance(combined):
    """Show representation effects for quantum and matched classical classifiers."""
    methods = ['PCA', 'PLS', 'ANOVA']
    classifiers = ['Quantum PQC', 'Logistic Regression', 'RBF SVM']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(3)
    for i, classifier in enumerate(classifiers):
        summary = combined[combined['Classifier'] == classifier].groupby('Representation')[
            'Balanced Accuracy'].agg(['mean', 'std']).reindex(methods)
        axes[0].bar(x + (i - 1) * .25, 100 * summary['mean'], width=.25,
                    yerr=100 * summary['std'], capsize=3, label=classifier)
    quantum = combined[combined['Classifier'] == 'Quantum PQC']
    for method in methods:
        rows = quantum[quantum['Representation'] == method].sort_values('Fold')
        axes[1].plot(rows['Fold'], 100 * rows['Balanced Accuracy'], 'o-', label=method)
    axes[0].set(xticks=x, xticklabels=methods, ylim=(0, 105),
                title='Matched classifiers: mean and fold SD', xlabel='Four-dimensional representation')
    axes[1].set(xticks=range(1, 6), ylim=(85, 100),
                title='Quantum classifier: individual folds', xlabel='Outer fold')
    for ax in axes:
        ax.set_ylabel('Balanced accuracy (%)')
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=9, loc='lower left')
    fig.suptitle('Notebook 05: representation quality depends on the classifier')
    fig.tight_layout()
    return fig


def compression_seed_plot(seeds):
    """Display exploratory first-fold validation sensitivity to the training seed."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for method in ['PCA', 'PLS', 'ANOVA']:
        rows = seeds[seeds['Method'] == method].sort_values('Seed')
        axes[0].plot(rows['Seed'], rows['Balanced Accuracy'], 'o-', label=method)
        axes[1].plot(rows['Seed'], rows['Best Validation MSE'], 'o-', label=method)
    for ax, label in zip(axes, ['Validation balanced accuracy', 'Best validation MSE']):
        ax.set(xlabel='Training seed', ylabel=label, xticks=[7, 21, 42])
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('First-fold validation only: not an independent generalization estimate')
    fig.tight_layout()
    return fig

def loss_curves(models, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, model in models.items():
        for ax, key in zip(axes, ['train_loss', 'val_loss']):
            ax.plot(np.arange(1,len(model[key])+1), model[key], label=name)
    for ax, label in zip(axes, ['Training MSE', 'Validation MSE']):
        ax.set(xlabel='Epoch', ylabel=label)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig

def confusion_panels(y, predictions):
    fig, axes = plt.subplots(1,len(predictions),figsize=(5*len(predictions),4), squeeze=False)
    for ax,(name,pred) in zip(axes[0],predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1],
            display_labels=['Malignant','Benign'],cmap='Blues',colorbar=False,ax=ax)
        ax.set_title(name)
    fig.tight_layout()
    return fig

def benchmark_plot(means, deviations=None, title='Five-fold development results'):
    fig, ax = plt.subplots(figsize=(9,4))
    ax.bar(means.index, means['Balanced Accuracy'],
           yerr=None if deviations is None else deviations.reindex(means.index)['Balanced Accuracy'],
           capsize=4, color=['#4878a8','#f39c38','#63a27b'][:len(means)] if len(means)<=3 else '#4878a8')
    ax.set(ylabel='Balanced accuracy',ylim=(0,1.05),title=title)
    ax.tick_params(axis='x',labelrotation=20)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    return fig


def fold_comparison(table, group='Architecture', title='Five-fold development results'):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, rows in table.groupby(group, sort=False):
        rows = rows.sort_values('Fold')
        ax.plot(rows['Fold'], rows['Balanced Accuracy'], marker='o', label=name)
    ax.set(xlabel='Outer fold', ylabel='Balanced accuracy', xticks=range(1,6), ylim=(0,1.05), title=title)
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def seed_comparison(table, group='Feature Order', title='Feature ordering across training seeds'):
    """Treat random seeds as categories, not a continuous explanatory variable."""
    fig, ax = plt.subplots(figsize=(9, 4))
    seeds = sorted(table['Seed'].unique())
    groups = list(table[group].unique())
    width = .8 / len(groups)
    x = np.arange(len(seeds))
    for i, name in enumerate(groups):
        values = table[table[group] == name].set_index('Seed').loc[seeds, 'Balanced Accuracy']
        ax.bar(x + (i-(len(groups)-1)/2)*width, values, width, label=name)
    ax.set(xticks=x, xticklabels=seeds, xlabel='Training seed', ylabel='Validation balanced accuracy',
           ylim=(0,1.05), title=title)
    ax.legend(loc='lower left')
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    return fig


def variance_retention(cumulative, components=(4, 6, 8)):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker='o')
    for n in components:
        ax.annotate(f'{cumulative[n-1]:.2%}', (n, cumulative[n-1]), xytext=(0, 9),
                    textcoords='offset points', ha='center')
    ax.set(xlabel='Principal components', ylabel='Cumulative explained variance', ylim=(0, 1.05),
           xticks=np.arange(1, len(cumulative) + 1), title='Variance retention on the first fitting partition')
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def training_cost(resources):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(resources.index, resources['Training Time (min)'])
    ax.set(ylabel='Mean training time (minutes)', title='Recorded quantum simulator training cost')
    ax.tick_params(axis='x', labelrotation=15)
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    return fig


def paired_fold_plot(table, models):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in models:
        ax.plot(table['Fold'], table[name], marker='o', label=name)
    ax.set(xlabel='Outer fold', ylabel='Balanced accuracy', xticks=range(1, 6), ylim=(0, 1.05),
           title='Quantum classifiers on matched outer folds')
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def circuit_overview():
    """Block schematics of the implemented circuits. Gate-level drawings are in the notebooks."""
    from matplotlib.patches import FancyBboxPatch
    fig, axes = plt.subplots(3, 1, figsize=(13, 8))
    descriptions = [
        ('01 - PCA + PQC', [('RY encoding', '4 principal components'),
            ('StronglyEntanglingLayers', '3 layers, 36 weights\nCNOT ranges 1, 2, 3')],
         'Four qubits. All four components are encoded once.'),
        ('02 - Original data re-uploading', [('RY encoding', 'Next 4 scaled features'),
            ('Trainable rotations + CNOT ring', '1 layer, 12 weights per block')],
         'Repeat the two blocks 8 times on four qubits. Final input block has 2 zero angles. 96 weights total.'),
        ('03 - Compact PCA', [('RY + Rot + CNOT ring', 'First 4 principal components\n12 trainable weights'),
            ('Optional RY + Rot + CNOT ring', 'Next 0, 2 or 4 components\n12 trainable weights')],
         'Four qubits, two trainable blocks, 24 weights. Missing components add no input rotation.')]
    for ax, (title, blocks, note) in zip(axes, descriptions):
        ax.set(xlim=(0, 13), ylim=(0, 3))
        ax.axis('off')
        ax.text(.05, 2.8, title, fontsize=13, weight='bold')
        for wire in range(4):
            y = 1.05 + wire * .29
            ax.plot([.55, 12.35], [y, y], color='#999999', lw=1, zorder=0)
        ax.text(.05, 1.48, '|0000>', fontsize=11, va='center')
        for x, (label, detail) in zip([1.3, 6.4], blocks):
            ax.add_patch(FancyBboxPatch((x, .85), 4.65, 1.4, boxstyle='round,pad=0.08',
                                       facecolor='#edf4fa', edgecolor='#4878a8'))
            ax.text(x + 2.325, 1.88, label, fontsize=11, ha='center', va='center', weight='bold')
            ax.text(x + 2.325, 1.35, detail, fontsize=10, ha='center', va='center')
        ax.text(11.6, 1.5, '<Z0>', fontsize=12, ha='center', va='center',
                bbox=dict(facecolor='white', edgecolor='#777777', boxstyle='round'))
        ax.text(.05, .28, note, fontsize=10)
    fig.suptitle('Circuit structures on a shared four-qubit register', fontsize=15)
    fig.tight_layout()
    return fig


def notebook_results(pca, classical, reuploading, compact):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    groups = [
        {'PQC': pca, 'LR': classical[classical['Model'] == 'Logistic Regression'],
         'SVM': classical[classical['Model'] == 'RBF SVM']},
        {name: reuploading[reuploading['Architecture'] == name] for name in ['Original', 'Importance-last']},
        {f'{n} PCs': compact[compact['PCA Components'] == n] for n in [4, 8]}]
    for ax, title, models in zip(axes, ['01 - PCA and classical baselines', '02 - Feature ordering', '03 - Compact PCA'], groups):
        means = [v['Balanced Accuracy'].mean() for v in models.values()]
        deviations = [v['Balanced Accuracy'].std() for v in models.values()]
        ax.bar(list(models), means, yerr=deviations, capsize=4, color='#4878a8')
        for i, value in enumerate(means):
            ax.text(i, .04, f'{value:.1%}', ha='center', color='white', weight='bold')
        ax.set(title=title, ylim=(0, 1.05))
        ax.tick_params(axis='x', labelrotation=15)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Outer-fold balanced accuracy')
    fig.suptitle('Main results: five-fold means and sample standard deviations')
    fig.tight_layout()
    return fig


def performance_cost(performance, resources):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(performance.index, performance['Balanced Accuracy'], xerr=performance['BA Std'],
                 capsize=4, color='#4878a8')
    axes[0].invert_yaxis()
    axes[0].set(xlabel='Balanced accuracy (mean and fold SD)', xlim=(0, 1.05))
    labels = ['PCA + PQC', 'Re-uploading', 'Compact 4 PCs', 'Compact 8 PCs']
    for (name, row), label in zip(resources.iterrows(), labels):
        x, y = row['Training Time (min)'], performance.loc[name, 'Balanced Accuracy']
        axes[1].scatter(x, y, s=90, color='#4878a8')
        axes[1].annotate(f'{label}\n{int(row["Parameters"])} weights', (x, y),
                         xytext=(7, 7), textcoords='offset points', fontsize=9)
    axes[1].set(xlabel='Recorded simulator training time (minutes)', ylabel='Mean balanced accuracy',
                xlim=(0, 29), ylim=(.68, 1.01), title='Quantum models: observed cost and performance')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def fold_results(groups, title):
    """Show fold means and variability alongside the individual matched folds."""
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = ['#4878a8', '#e39838', '#529575']
    for i, (name, rows) in enumerate(groups.items()):
        rows = rows.sort_values('Fold')
        values = rows['Balanced Accuracy']
        axes[0].bar(i, values.mean(), yerr=values.std(), capsize=4, color=colors[i])
        axes[0].text(i, .04, f'{values.mean():.2%}', ha='center', color='white', weight='bold')
        axes[1].plot(rows['Fold'], values, marker='o', label=name, color=colors[i])
    axes[0].set(xticks=range(len(groups)), xticklabels=list(groups),
                title='Five-fold mean and sample SD', ylabel='Balanced accuracy', ylim=(0, 1.05))
    axes[1].set(xticks=range(1, 6), xlabel='Outer fold', title='Same evaluation samples in each fold',
                ylim=(.5, 1.02))
    axes[1].legend(fontsize=8, loc='lower left')
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(title, weight='bold')
    fig.tight_layout()
    return fig


def held_out_results(metrics):
    """Display the fixed test comparison separately from development CV."""
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    names = ['PCA + PQC', 'Logistic regression']
    rows = metrics.set_index('Model').loc[['3-Layer PQC', 'Logistic Regression']]
    for ax, metric in zip(axes, ['Balanced Accuracy', 'Malignant Recall']):
        ax.bar(names, rows[metric], color=['#4878a8', '#e39838'])
        for i, value in enumerate(rows[metric]):
            ax.text(i, .04, f'{value:.2%}', ha='center', color='white', weight='bold')
        ax.set(title=metric, ylim=(0, 1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Notebook 01: frozen evaluation on 114 held-out observations', weight='bold')
    fig.tight_layout()
    return fig


def readout_performance(metrics):
    """Keep the near-tie in balanced accuracy and the recall trade-off visible."""
    from matplotlib.ticker import PercentFormatter
    from readout import MODELS
    labels = ['Z0 threshold', 'LR: Z0', 'LR: Z0-Z3']
    colors = ['#4878a8', '#e39838', '#529575']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric in zip(axes[:2], ['Balanced Accuracy', 'Malignant Recall']):
        for i, model in enumerate(MODELS):
            values = metrics.loc[metrics['Model'] == model, metric]
            ax.bar(i, values.mean(), yerr=values.std(), capsize=4, color=colors[i])
            ax.text(i, .04, f'{values.mean():.2%}', color='white', weight='bold', ha='center', fontsize=9)
        ax.set(xticks=range(3), xticklabels=labels, ylim=(0, 1.05), title=metric)
        ax.tick_params(axis='x', labelrotation=15)
    for name, label, color in zip(MODELS, labels, colors):
        frame = metrics.loc[metrics['Model'] == name].sort_values('Fold')
        axes[2].plot(frame['Fold'], frame['Balanced Accuracy'], marker='o', label=label, color=color)
    axes[2].set(xticks=range(1, 6), xlabel='Outer fold', ylim=(.75, 1.02), title='Matched-fold balanced accuracy')
    axes[2].legend(fontsize=8, loc='lower left')
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Notebook 04: frozen circuit, three readout rules (means and fold SD)', weight='bold')
    fig.tight_layout()
    return fig


def observable_distributions(features, labels):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharex=True)
    for wire, ax in enumerate(axes):
        for value, name in [(0, 'Malignant'), (1, 'Benign')]:
            ax.hist(features[labels == value, wire], bins=np.linspace(-1, 1, 16),
                    alpha=.6, density=True, label=name)
        ax.set(title=f'Z{wire}', xlabel='Expectation value', xlim=(-1, 1))
    axes[0].set_ylabel('Density')
    axes[-1].legend(fontsize=8)
    fig.suptitle('Fold 1: inner-validation observables')
    fig.tight_layout()
    return fig


def observable_diagnostics(correlations, coefficients):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    image = axes[0].imshow(correlations, vmin=-1, vmax=1, cmap='coolwarm')
    axes[0].set(xticks=range(4), xticklabels=correlations.columns,
                yticks=range(4), yticklabels=correlations.index, title='Fold 1 validation correlations')
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f'{correlations.iloc[i, j]:.2f}', ha='center', va='center')
    fig.colorbar(image, ax=axes[0])
    axes[1].bar(coefficients['Observable'], coefficients['Multi-observable LR'])
    axes[1].axhline(0, color='black', lw=1)
    axes[1].set(title='Fold 1 multi-observable readout', ylabel='Coefficient for the benign-class logit')
    fig.tight_layout()
    return fig


def gate_level_circuit(circuit, angles, weights, title):
    """Draw the actual QNode, wrapping long circuits without omitting gates."""
    import pennylane as qml
    drawn = qml.draw_mpl(circuit, level='device', decimals=None, max_length=18,
                         style='black_white')(angles, weights)
    pieces = drawn if isinstance(drawn, list) else [drawn]
    # Stack the complete consecutive drawing segments at a readable common size.
    fig, axes = plt.subplots(len(pieces), 1, figsize=(14, 3 * len(pieces)), squeeze=False)
    for i, ((part, _), ax) in enumerate(zip(pieces, axes[:, 0]), 1):
        part.canvas.draw()
        pixels = np.asarray(part.canvas.buffer_rgba()).copy()
        plt.close(part)
        ax.imshow(pixels)
        ax.axis('off')
        if len(pieces) > 1:
            ax.set_title(f'Segment {i}/{len(pieces)} - continue on the same four wires', fontsize=10)
    fig.suptitle(title, fontsize=14, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, .95))
    return fig

"""Generate overview figures, notebook result charts and actual circuit drawings."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New output directory. Existing directories are rejected.')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from core import make_circuit, make_reuploading_circuit, make_compact_pca_circuit, make_multi_observable_circuit
    from artifacts import experiment_paths, load_cv, load_reuploading_cv
    from analysis import compact_analysis
    from readout import readout_analysis
    from compression import compression_analysis
    from plots import compression_performance
    from plots import (circuit_overview, notebook_results, performance_cost,
                       fold_results, held_out_results, gate_level_circuit, readout_performance)
    paths = experiment_paths(ROOT)
    tables = compact_analysis(paths)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    pca = load_cv(paths['cross_validation'])
    classical = pd.read_csv(paths['classical_model_selection'] / 'fold_metrics.csv')
    reuploading = load_reuploading_cv(paths['reuploading_cross_validation'])
    compact = tables['compact_folds']
    readouts = readout_analysis(paths)
    compression = compression_analysis(paths)
    figures = {
        'circuits.png': circuit_overview(),
        'notebook_results.png': notebook_results(pca, classical, reuploading, compact),
        'method_comparison.png': performance_cost(tables['compact_performance'], tables['compact_resources']),
        'notebook_01_cv.png': fold_results({'PCA + PQC': pca,
            'Logistic regression': classical[classical['Model'] == 'Logistic Regression'],
            'RBF SVM': classical[classical['Model'] == 'RBF SVM']},
            'Notebook 01: four PCA components, quantum and classical classifiers'),
        'notebook_01_test.png': held_out_results(pd.read_csv(paths['final_evaluation'] / 'held_out_test_metrics.csv')),
        'notebook_02_cv.png': fold_results({'PCA + PQC': pca,
            'Original order': reuploading[reuploading['Architecture'] == 'Original'],
            'Importance-last': reuploading[reuploading['Architecture'] == 'Importance-last']},
            'Notebook 02: encoding all 30 features does not improve these CV results'),
        'notebook_03_cv.png': fold_results({'PCA + PQC': pca,
            'Compact 4 PCs': compact[compact['PCA Components'] == 4],
            'Compact 8 PCs': compact[compact['PCA Components'] == 8]},
            'Notebook 03: a smaller circuit trades classification performance for cost'),
        'notebook_04_readout.png': readout_performance(readouts['readout_folds']),
        'notebook_05_compression.png': compression_performance(compression['compression_benchmark'])}
    for notebook, circuit, features, shape, title in [
        ('01', make_circuit(3), 4, (3, 4, 3), 'Notebook 01: four PCA inputs, three trainable layers'),
        ('02', make_reuploading_circuit(), 30, (8, 4, 3), 'Notebook 02: all eight original-order re-uploading blocks'),
        ('03', make_compact_pca_circuit(8), 8, (2, 4, 3), 'Notebook 03: eight PCA inputs, two compact blocks'),
        ('04', make_multi_observable_circuit(), 4, (3, 4, 3), 'Notebook 04: frozen PCA circuit, four Pauli-Z readouts')]:
        figures[f'notebook_{notebook}_circuit.png'] = gate_level_circuit(
            circuit, np.linspace(-1, 1, features), np.zeros(shape), title)
    for name, figure in figures.items():
        figure.savefig(output / name, dpi=160, bbox_inches='tight')
        plt.close(figure)
    (output / 'sources.json').write_text(json.dumps({
        'studies': {k: v.relative_to(ROOT).as_posix() for k, v in paths.items()
                    if k in ['cross_validation', 'classical_model_selection', 'final_evaluation', 'reuploading_cross_validation', 'compact_pca_cross_validation', 'multi_observable_readout',
                             'supervised_compression_cross_validation', 'supervised_compression_benchmark']},
        'circuits': 'src/core.py', 'plots': 'src/plots.py',
        'notes': 'circuits.png is a block schematic. notebook_NN_circuit.png uses the actual QNodes at device level with angle labels omitted. Long circuits continue across consecutive segments without resetting wires. Notebook 03 shows the eight-component variant. Fold SD is descriptive, not a confidence interval. Runtime is simulator training time.'
    }, indent=2) + '\n', encoding='utf-8')
    print(output)

"""Analyze the selected saved results without Jupyter or model training."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', choices=['01', '02', '03', '04', '05', 'all'], default='all')
    parser.add_argument('--export', action='store_true', help='Export tables and figures to a new dated analysis directory.')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis import saved_analysis
    from storage import new_run
    from plots import benchmark_plot, fold_comparison, training_cost, paired_fold_plot
    tables = saved_analysis(ROOT, args.notebook)
    for name, table in tables.items():
        print('\n' + name + '\n' + table.round(4).to_string())
    if args.export:
        destination = new_run(ROOT, {'analysis': args.notebook})
        for name, table in tables.items():
            table.to_csv(destination / f'{name}.csv', index=True)
        if 'comparison_mean' in tables:
            benchmark_plot(tables['comparison_mean'], tables['comparison_sd'], 'Matched outer folds')
            plt.savefig(destination / 'comparison.png', bbox_inches='tight')
            plt.close('all')
            fold_comparison(tables['reuploading_folds'])
            plt.savefig(destination / 'reuploading_folds.png', bbox_inches='tight')
            plt.close('all')
        if 'compact_performance' in tables:
            benchmark_plot(tables['compact_comparison_mean'], tables['compact_comparison_sd'], 'All classifiers: mean and fold SD')
            plt.savefig(destination / 'compact_performance.png', bbox_inches='tight')
            plt.close('all')
            training_cost(tables['compact_resources'])
            plt.savefig(destination / 'compact_training_cost.png', bbox_inches='tight')
            plt.close('all')
            paired_fold_plot(tables['compact_paired_folds'], list(tables['compact_resources'].index))
            plt.savefig(destination / 'compact_folds.png', bbox_inches='tight')
            plt.close('all')
        if 'readout_folds' in tables:
            from plots import readout_performance
            figure = readout_performance(tables['readout_folds'])
            figure.savefig(destination / 'readout_comparison.png', dpi=160, bbox_inches='tight')
            plt.close(figure)
        if 'compression_benchmark' in tables:
            from plots import compression_performance
            figure = compression_performance(tables['compression_benchmark'])
            figure.savefig(destination / 'compression_comparison.png', dpi=160, bbox_inches='tight')
            plt.close(figure)
        print('\nExported to', destination)

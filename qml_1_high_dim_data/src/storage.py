"""Study locations, dated run directories and protection of published artifacts."""
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re

RUN_NAME = re.compile(r'\d{8}_\d{6}')


def study_directory(root, specification):
    """Choose a descriptive study directory from the experiment configuration."""
    kind = specification.get('experiment')
    if 'analysis' in specification:
        notebook = specification['analysis']
        if notebook not in {'01', '02', '03', '04', '05', 'all'}:
            raise ValueError('Unknown analysis selection.')
        group = '03' if notebook == 'all' else notebook
        relative = f'results/notebook_{group}/analysis_{notebook}'
    elif kind == 'supervised_compression':
        relative = {'pilot': 'experiments/supervised_compression_pilot',
                    'full': 'experiments/supervised_compression_training',
                    'seeds': 'experiments/supervised_compression_robustness',
                    'cross_validation': 'results/notebook_05/supervised_compression_cross_validation',
                    'benchmark': 'results/notebook_05/supervised_compression_benchmark'}[specification['study']]
    elif kind == 'multi_observable_readout':
        relative = 'results/notebook_04/multi_observable_readout'
    elif kind == 'compact_pca':
        relative = {'pilot': 'experiments/compact_pca_pilot',
                    'full': 'experiments/compact_pca_training',
                    'seeds': 'experiments/compact_pca_seeds',
                    'cross_validation': 'results/notebook_03/compact_pca_cross_validation'}[specification['study']]
    elif kind == 'classical':
        relative = {'standard': 'experiments/classical_standard',
                    'matched': 'experiments/classical_matched',
                    'selected': 'results/notebook_01/classical_model_selection'}[specification['study']]
    elif kind == 'reuploading':
        study = specification['study']
        relative = {'pilot': 'experiments/reuploading_pilot',
                    'full': 'experiments/reuploading_full_comparison',
                    'seeds': 'experiments/reuploading_seeds',
                    'cross_validation': 'results/notebook_02/reuploading_cross_validation'}[study]
        if study == 'full' and specification['variants'] == ['original']:
            epochs = specification['training']['epochs']
            relative = f'experiments/reuploading_training_{int(epochs)}_epochs'
    else:
        relative = {'depth': 'experiments/pca_depth', 'seed_study': 'experiments/pca_seeds',
                    'cross_validation': 'results/notebook_01/pca_cross_validation',
                    'frozen_final': 'results/notebook_01/final_evaluation'}[kind]
    return Path(root).resolve() / relative


def new_run(root, specification):
    """Create a run using local time. A same-second collision never overwrites data."""
    now = datetime.now().astimezone()
    path = study_directory(root, specification) / now.strftime('%Y%m%d_%H%M%S')
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f'Run already exists: {path}. Retry in the next second.') from error
    (path / 'specification.json').write_text(json.dumps(specification, indent=2) + '\n', encoding='utf-8')
    metadata = {p: version(p) for p in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'pennylane', 'joblib']}
    metadata.update(python=platform.python_version(), platform=platform.platform(), started_at=now.isoformat())
    (path / 'versions.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return path


def resume_run(root, specification, resume):
    """Resume only a dated child of the correct study, with matching settings."""
    root, path = Path(root).resolve(), Path(resume).resolve()
    if path.parent != study_directory(root, specification).resolve() or not RUN_NAME.fullmatch(path.name) or not path.is_dir():
        raise ValueError('Resume must name an existing dated run within the matching study directory.')
    manifest = root / 'configs/experiment_runs.json'
    if manifest.is_file():
        selected = [(root / p).resolve() for p in json.loads(manifest.read_text()).values()]
        if any(p == path or p.is_relative_to(path) for p in selected):
            raise ValueError('A published run cannot be resumed.')
    if json.loads((path / 'specification.json').read_text()) != specification:
        raise ValueError('Resume specification differs from the saved experiment.')
    return path


def artifact_files(root, published_only=False):
    """List artifact files in both categories, optionally excluding dated reruns."""
    root = Path(root)
    return [p for category in ['results', 'experiments'] for p in (root / category).rglob('*')
            if p.is_file() and (not published_only or not any(
                RUN_NAME.fullmatch(part) for part in p.relative_to(root).parts))]

"""Execute in a fresh kernel. Save notebook outputs only after success."""
from pathlib import Path
import argparse
import hashlib
import sys
import asyncio
if sys.platform == 'win32':
    # ZeroMQ needs selector-based event-loop support on Windows.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nbformat
from nbclient import NotebookClient

def result_snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else None for category in ['results', 'experiments']
            for p in (root / category).rglob('*')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', choices=['01', '02', '03', '04', '05', 'all'], default='01')
    parser.add_argument('--working-directory', choices=['root','notebooks'], default='notebooks')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    names = {'01':'01_pca_pqc.ipynb', '02':'02_data_reuploading.ipynb',
             '03':'03_pca_informed_classifier.ipynb', '04':'04_multi_observable_readout.ipynb',
             '05':'05_supervised_feature_compression.ipynb'}
    for key in names if args.notebook == 'all' else [args.notebook]:
        path = root / 'notebooks' / names[key]
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        before = result_snapshot(root)
        working = root if args.working_directory == 'root' else path.parent
        try:
            NotebookClient(notebook, timeout=240, kernel_name='quantum-ml',
                           resources={'metadata': {'path': str(working)}}).execute()
        finally:
            if result_snapshot(root) != before:
                raise RuntimeError('Notebook execution changed the experiment results.')
        nbformat.write(notebook, path)
        print(f'Executed {path.name}. Experiment files and directories are unchanged.')

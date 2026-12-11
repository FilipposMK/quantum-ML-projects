"""Check run locations, date names, collisions and publication protection."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from storage import new_run, resume_run, study_directory, artifact_files


class StorageTests(unittest.TestCase):
    def test_all_configuration_destinations(self):
        expected = {
            'pca_pqc_depth': 'experiments/pca_depth', 'pca_pqc_seeds': 'experiments/pca_seeds',
            'pca_pqc_cv': 'results/notebook_01/pca_cross_validation', 'classical_standard': 'experiments/classical_standard',
            'classical_matched': 'experiments/classical_matched', 'classical_selected': 'results/notebook_01/classical_model_selection',
            'frozen_final': 'results/notebook_01/final_evaluation', 'reuploading_pilot': 'experiments/reuploading_pilot',
            'reuploading_8_epochs': 'experiments/reuploading_training_8_epochs',
            'reuploading_full': 'experiments/reuploading_full_comparison',
            'reuploading_seeds': 'experiments/reuploading_seeds',
            'reuploading_cv': 'results/notebook_02/reuploading_cross_validation',
            'compact_pca_pilot': 'experiments/compact_pca_pilot',
            'compact_pca_full': 'experiments/compact_pca_training',
            'compact_pca_seeds': 'experiments/compact_pca_seeds',
            'compact_pca_cv': 'results/notebook_03/compact_pca_cross_validation',
            'multi_observable_readout': 'results/notebook_04/multi_observable_readout',
            'supervised_compression_pilot': 'experiments/supervised_compression_pilot',
            'supervised_compression_full': 'experiments/supervised_compression_training',
            'supervised_compression_seeds': 'experiments/supervised_compression_robustness',
            'supervised_compression_cv': 'results/notebook_05/supervised_compression_cross_validation',
            'supervised_compression_benchmark': 'results/notebook_05/supervised_compression_benchmark'}
        configs = {p.stem for p in (ROOT / 'configs').glob('*.json')
                   if p.name not in {'experiment_runs.json', 'result_checksums.sha256.json'}}
        self.assertEqual(configs, set(expected))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, location in expected.items():
                spec = json.loads((ROOT / f'configs/{name}.json').read_text())
                path = new_run(root, spec)
                self.assertEqual(path.parent, root / location)
                self.assertRegex(path.name, r'^\d{8}_\d{6}$')
                self.assertEqual(json.loads((path / 'specification.json').read_text()), spec)
                self.assertIn('started_at', json.loads((path / 'versions.json').read_text()))
            for notebook in ['01', '02', '03', '04', '05', 'all']:
                path = new_run(root, {'analysis': notebook})
                self.assertEqual(path.parent, root / f'results/notebook_{"03" if notebook == "all" else notebook}/analysis_{notebook}')
            self.assertEqual(artifact_files(root, published_only=True), [])

    def test_same_second_collision_and_resume_protection(self):
        spec = {'experiment': 'depth'}
        with TemporaryDirectory() as temporary, patch('storage.datetime') as clock:
            root = Path(temporary)
            clock.now.return_value = datetime(2026, 11, 24, 9, 1, 10, tzinfo=timezone.utc)
            run = new_run(root, spec)
            before = (run / 'specification.json').read_bytes()
            with self.assertRaises(FileExistsError):
                new_run(root, spec)
            self.assertEqual((run / 'specification.json').read_bytes(), before)
            self.assertEqual(resume_run(root, spec, run), run)
            with self.assertRaises(ValueError):
                resume_run(root, {'experiment': 'seed_study'}, run)
            with self.assertRaises(ValueError):
                resume_run(root, spec, run.parent)
            (root / 'configs').mkdir()
            (root / 'configs/experiment_runs.json').write_text(json.dumps({'published': run.relative_to(root).as_posix()}))
            with self.assertRaises(ValueError):
                resume_run(root, spec, run)


if __name__ == '__main__':
    unittest.main()

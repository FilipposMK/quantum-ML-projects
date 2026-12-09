# Configurations

Each training configuration runs a distinct part of the study through `python scripts/run_experiment.py --config configs/FILE.json`.

## Notebook 01

| File | Study |
| --- | --- |
| `pca_pqc_depth.json` | One-, two- and three-layer PQCs |
| `pca_pqc_seeds.json` | Three training seeds for the three-layer PQC |
| `pca_pqc_cv.json` | Five-fold PQC evaluation |
| `classical_standard.json` | Classical baselines with 2, 4, 7 and 30 principal components |
| `classical_matched.json` | Default classical models using the PQC fitting samples and preprocessing |
| `classical_selected.json` | Classical hyperparameters and thresholds selected on inner validation folds |
| `frozen_final.json` | Refit the fixed final models on development data, with no test evaluation |

## Notebook 02

| File | Study |
| --- | --- |
| `reuploading_pilot.json` | Small-sample, two-epoch check of all four variants |
| `reuploading_8_epochs.json` | Original ordering with an eight-epoch budget |
| `reuploading_full.json` | Sixteen-epoch comparison of all four variants |
| `reuploading_seeds.json` | Three seeds for original, importance-first and importance-last orderings |
| `reuploading_cv.json` | Five-fold evaluation of original and importance-last orderings |

## Notebook 03

| File | Study |
| --- | --- |
| `compact_pca_pilot.json` | Two epochs on 24 fitting and 12 validation observations, for 4, 6 and 8 components |
| `compact_pca_full.json` | Sixteen-epoch first-fold validation comparison of all three component counts |
| `compact_pca_seeds.json` | Three component counts with seeds 7, 21 and 42 |
| `compact_pca_cv.json` | Four and eight components on all five outer folds |

All compact models use four qubits, two trainable blocks and 24 parameters. Full, seed and CV runs use batch size 32 and Adam step size 0.03. New runs save their own fitted pipelines and models after each completed unit. Resume uses the same configuration. These commands do not access the held-out test observations.

## Notebook 04

`multi_observable_readout.json` fits Z0-only and four-observable logistic readouts on the original inner-validation partitions. It restores the five Notebook 01 quantum models without retraining them. C=1, `lbfgs` and 1,000 maximum iterations are fixed. New runs use `results/notebook_04/multi_observable_readout/YYYYMMDD_HHMMSS/` and do not support resume.

## Saved evidence

`experiment_runs.json` maps study names to project-relative directories used by the notebooks and analysis command. It is a path registry, not a training configuration.

`result_checksums.sha256.json` contains a SHA-256 checksum for every published file in `results/` and `experiments/`. Tests use it to detect missing or changed evidence. Dated local reruns are not part of this registry. It is also not a training configuration.

# Running and reproducing the project

All commands below run from `qml_1_high_dim_data/`. Read the [project overview](../README.md) for the questions and findings.

## Installation

From this project directory, create a Python 3.11 environment and install the dependencies:

```powershell
conda create -n quantum-ml python=3.11
conda activate quantum-ml
python -m pip install -r requirements-reproducible.txt
python -m pip install -e ".[notebook]"
python -m ipykernel install --user --name quantum-ml --display-name "Python (quantum-ml)"
jupyter lab notebooks/
```

If `quantum-ml` already exists, skip its creation. Select its kernel in Jupyter. The requirements file pins verified direct dependencies, not all transitive dependencies. Activate conda on Windows so its numerical-library DLLs are available.

The notebook resolves paths from this directory, `notebooks/`, or the containing workspace. Its first cell displays installed versions and selected experiment runs. Only load the trusted local joblib artifact included here. Model serialization is version-sensitive.

## Verification

```powershell
python -m unittest discover -s tests -v
python scripts/execute_notebook.py --notebook all
```

Checks cover result-file integrity, saved models, preprocessing and feature orders, threshold conventions, gradients, common-basis resource counts, deterministic training and resume behavior. The second command executes each notebook in a fresh kernel and saves notebook outputs. It checks that result files and directories remain unchanged. Use `--notebook 01`, `--notebook 02`, `--notebook 03`, `--notebook 04` or `--notebook 05` for one notebook, and `--working-directory root` to start the kernel in the project root.

## Optional development experiments

Run a five-fold study for Notebook 01, 02 or 03, respectively. These commands explicitly opt into potentially long training:

```powershell
python scripts/run_experiment.py --config configs/pca_pqc_cv.json
python scripts/run_experiment.py --config configs/reuploading_cv.json
python scripts/run_experiment.py --config configs/compact_pca_cv.json
```

Each creates a dated `YYYYMMDD_HHMMSS` folder inside the relevant study directory in `results/` or `experiments/` with its specification, versions, original dataset indices, fitted preprocessing, checkpoint, losses, outputs, metrics and runtime. Training commands use development observations only. The re-uploading full configuration compares original, sparse, importance-first and importance-last variants on the first fold's fitting/validation split. Classical baselines and frozen final training have separate configurations listed below.

To reuse completed units:

```powershell
python scripts/run_experiment.py --config configs/pca_pqc_cv.json --resume results/notebook_01/pca_cross_validation/YYYYMMDD_HHMMSS
```

The specification must match. Completed units are reused. Quantum checkpoints use atomic file replacement and integrity checks. Re-uploading and compact PCA can resume evaluation from a completed checkpoint. An interrupted optimization restarts that unit because optimizer-state continuation is not implemented. Published result directories cannot be resume destinations. New runs do not silently replace the results selected by the manifest.

## Command-line workflows

The scripts are shared by all five notebooks. Training and numerical analysis live in `src/`, while the notebooks present the methods, figures and interpretation. No Jupyter session is required for training or standalone analysis.

|Workflow|Configuration or command|
| --- | --- |
|Notebook 01 depth, seed and fold studies|`pca_pqc_depth.json`, `pca_pqc_seeds.json`, `pca_pqc_cv.json`|
|Notebook 01 standard PCA classical baselines|`classical_standard.json`|
|Notebook 01 matched-data default classical baselines|`classical_matched.json`|
|Notebook 01 validation-selected classical baselines|`classical_selected.json`|
|Notebook 01 frozen final model training|`frozen_final.json`|
|Notebook 02 circuit, architecture and feature-order pilots|`reuploading_pilot.json`|
|Notebook 02 original eight-epoch budget|`reuploading_8_epochs.json`|
|Notebook 02 full architecture and ordering study|`reuploading_full.json`|
|Notebook 02 seed and fold studies|`reuploading_seeds.json`, `reuploading_cv.json`|
|Notebook 03 pilot and full comparison|`compact_pca_pilot.json`, `compact_pca_full.json`|
|Notebook 03 seed and fold studies|`compact_pca_seeds.json`, `compact_pca_cv.json`|
|Notebook 04 frozen-circuit readouts|`multi_observable_readout.json`|
|Notebook 05 pilot, full training and seeds|`supervised_compression_pilot.json`, `supervised_compression_full.json`, `supervised_compression_seeds.json`|
|Notebook 05 quantum CV and classical benchmark|`supervised_compression_cv.json`, `supervised_compression_benchmark.json`|
|Saved-result tables, fold comparisons and resource counts|`python scripts/analyze_results.py --notebook all`|
|Complete notebook figures and presentation|`python scripts/execute_notebook.py --notebook all`|

Use `run_experiment.py --config configs/FILE.json` for any configuration. To analyze the saved evidence:

```powershell
python scripts/analyze_results.py --notebook 03
python scripts/analyze_results.py --notebook all --export
```

Standalone analysis prints tables. `--export` also saves tables and comparison figures to `results/notebook_NN/analysis_NN/YYYYMMDD_HHMMSS/`. The `all` selection uses `results/notebook_03/analysis_all/`. Notebook 01 verifies frozen test predictions by inference without refitting or threshold selection. Notebooks 02-05 use development results only.

The frozen-final command refits the fixed PQC and logistic regression configuration on the original development fitting split. It preserves the published decision thresholds and does not evaluate the test set. It saves fitted preprocessing and model artifacts separately from the published final result. Classical and frozen-final commands start new runs and do not support `--resume`. The early illustrative figures in Notebook 01 remain presentation assets, without standalone model checkpoints.

Dated local run directories are ignored by Git. Published evidence and its purpose are documented in [the result catalog](results.md). An experiment becomes part of the published evidence only after explicit review and registration.

The compact pilot is preserved as a rounded summary, without saved checkpoints. Its reproduction command writes complete new artifacts. The published seed study shares seed-42 checkpoints with full training, and CV fold 1 also uses those full-training models. New seed and CV commands train every requested unit in their own dated run, so they do not depend on these shared published checkpoints.

The current published files sit directly inside descriptive study folders. New runs are dated children of the corresponding study. Date names use local time, and the saved version metadata includes the time-zone offset. A same-second collision stops without overwriting files.

Every script accepts `--help`. Notebook execution defaults to `01`, analysis defaults to `all`, and the default kernel working directory is `notebooks/`. Figure exports include `sources.json` and reject existing directories. `figures_preview/` is ignored by Git.

For file-by-file explanations, see [source modules](../src/README.md) and [configurations](../configs/README_configs.md).

## Notebook 04: Frozen-circuit readouts

```powershell
python scripts/execute_notebook.py --notebook 04
python scripts/analyze_results.py --notebook 04
python scripts/analyze_results.py --notebook 04 --export
python scripts/run_experiment.py --config configs/multi_observable_readout.json
```

The first two commands restore and verify saved evidence without fitting readouts. Analysis exports go to `results/notebook_04/analysis_04/YYYYMMDD_HHMMSS/`. The experiment command fits only classical readouts using the frozen Notebook 01 models, writing a new dated child of `results/notebook_04/multi_observable_readout/`. It saves observable features, coefficients, fitted pipelines, sample indices, metrics and a summary plot. It does not access the held-out test set or support resume. `--notebook all` includes all five notebooks, while combined exports keep their existing `results/notebook_03/analysis_all/` location.

## Notebook 05: Supervised feature compression

```powershell
python scripts/execute_notebook.py --notebook 05
python scripts/analyze_results.py --notebook 05
python scripts/analyze_results.py --notebook 05 --export
python scripts/run_experiment.py --config configs/supervised_compression_cv.json
python scripts/run_experiment.py --config configs/supervised_compression_benchmark.json
```

Notebook execution restores quantum outputs and includes the supporting first-fold studies. Standalone analysis verifies the fold results and prints representation comparisons and supporting diagnostics. Neither command fits classifiers. The classical benchmark loads recorded tables, since its original estimators were not saved.

The CV command trains all 15 quantum models in its own dated run, including fresh PCA and first-fold models. The benchmark command independently fits the 30 classical models and saves pipelines, estimators and predictions. It does not retrain quantum models. Other [configurations](../configs/README_configs.md#notebook-05) reproduce the pilot, full first-fold training and seed study.

New main studies use `results/notebook_05/`, and supporting studies use `experiments/`. All five configurations support `--resume` on matching dated runs. Completed units are checked and reused. An interrupted unit restarts its training. The pilot saves both its 24 optimization indices and the 291 indices used to fit preprocessing. Analysis exports use `results/notebook_05/analysis_05/YYYYMMDD_HHMMSS/`.

## Export presentation figures

```powershell
python scripts/export_figures.py --output figures_preview
```

This creates thirteen PNGs and a source record in a new directory, without training or replacing published files. It includes the block schematic, four actual circuit drawings, six notebook result charts and two cross-notebook overviews. See [the figure catalog](../figures/README.md) for their published locations.

The repository-root README introduces the portfolio. Each project README presents its own questions, methods and results.

## Editing documentation

Edit Markdown as source text. Use a separate preview to read the rendered page. Avoid saving project files through Notepad's formatted Markdown view. Reload files from disk after external edits instead of saving an older editor tab over them.

Before committing, check all repository documentation from this project directory:

```powershell
python scripts/check_documentation.py
```

This checks escaped file names, image syntax and local link targets without changing files. GitHub also runs it on pushes and pull requests. Mathematical notation and Windows paths retain their valid backslashes.

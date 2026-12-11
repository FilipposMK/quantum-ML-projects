# Source files

These modules contain the calculations used by the scripts and notebooks. All Python modules stay directly in `src/`.

|File|What it does|
|-|-|
|`core.py`|Splits the dataset, prepares features, defines the PCA, re-uploading, compact PCA and multi-observable circuits, trains quantum models, selects thresholds and calculates classification metrics and circuit resources.|
|`artifacts.py`|Finds the selected saved studies, loads models and tables, restores predictions and checks them against saved outputs.|
|`experiments.py`|Runs the PCA, re-uploading and compact PCA training studies. Organizes folds, variants and seeds, saves checkpoints and handles resume. Routes classical and final-training requests to `classical.py`, frozen readouts to `readout.py` and supervised compression to `compression.py`.|
|`classical.py`|Fits logistic regression and SVM baselines. Also reproduces the fixed final PQC and logistic regression training configuration.|
|`analysis.py`|Builds summary tables and paired fold comparisons from the selected saved results. Shared by the notebooks and analysis command, with Notebook 04 summaries delegated to `readout.py` and Notebook 05 to `compression.py`.|
|`plots.py`|Draws learning curves, confusion matrices, benchmarks, fold/seed comparisons and overview figures, notebook result charts and actual circuit drawings.|
|`readout.py`|Restores and verifies multi-observable features and classical readouts, computes the Notebook 04 analyses and reproduces readout fitting without quantum retraining.|
|`compression.py`|Defines PCA, PLS and ANOVA pipelines, verifies Notebook 05 artifacts, summarizes representation comparisons and runs its quantum and classical studies.|
|`storage.py`|Chooses the study directory, creates date-and-time run folders, records versions and checks whether a run can be resumed. Lists files for integrity checks.|

The command-line entry points are in `scripts/`. The notebooks combine these functions with explanations and plots. `configs/experiment_runs.json` determines which saved studies are displayed, while the training configurations determine what a new run does.


# Source files

These modules contain the calculations used by the scripts and notebooks. All Python modules stay directly in `src/`.



|File|What it does|
|-|-|
|`core.py`|Splits the dataset, prepares features, defines the PCA, re-uploading and compact PCA circuits, trains quantum models, selects thresholds and calculates classification metrics and circuit resources.|
|`artifacts.py`|Finds the selected saved studies, loads models and tables, restores predictions and checks them against saved outputs.|
|`experiments.py`|Runs the PCA, re-uploading and compact PCA training studies. Organizes folds, variants and seeds, saves checkpoints and handles resume. Routes classical and final-training requests to `classical.py`.|
|`classical.py`|Fits logistic regression and SVM baselines. Also reproduces the fixed final PQC and logistic regression training configuration.|
|`analysis.py`|Builds summary tables and paired fold comparisons from the selected saved results. Shared by Notebooks 02 and 03 and the analysis command.|
|`plots.py`|Draws learning curves, confusion matrices, benchmarks, fold/seed comparisons and overview figures, notebook result charts and actual circuit drawings.|
|`storage.py`|Chooses the study directory, creates date-and-time run folders, records versions and checks whether a run can be resumed. Lists files for integrity checks.|



The command-line entry points are in `scripts/`. The notebooks combine these functions with explanations and plots. `configs/experiment\_runs.json` determines which saved studies are displayed, while the training configurations determine what a new run does.




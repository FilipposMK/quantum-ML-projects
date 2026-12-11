# Results and supporting studies

## 

## Notebook 01: PCA and quantum classification

The three-layer PQC reaches 91.85% mean balanced accuracy across five development folds. With the same fitting data and four-component representation, validation-selected logistic regression reaches 95.66% and RBF SVM reaches 95.31%.

On the fixed 114-sample test partition, the PQC reaches 88.79% balanced accuracy and logistic regression reaches 93.45%. The PQC misses 3 of 42 malignant cases and misclassifies 11 of 72 benign cases, compared with 2 and 6 for logistic regression. These results favor the classical models.

The supporting depth study reaches 61.30%, 85.01% and 90.30% validation balanced accuracy at threshold zero for one, two and three layers. Three-seed balanced accuracy averages 89.81%, with sample standard deviation 0.85 percentage points. These are development results.

Four principal components retain about 79.63% of standardized development-set variance. Variance retention does not measure label information. These comparisons combine representation, optimization and decision-rule effects.

## Notebook 02: Data re-uploading

Across five development folds, original-order re-uploading reaches 77.83% mean balanced accuracy, with sample SD 7.42 percentage points. Importance-last reaches 77.01%, with SD 5.47 points. Its improvement in the initial validation comparison does not persist consistently across folds.

PCA + PQC performs better than original-order re-uploading on all five matched outer folds. The mean paired difference is 14.01 percentage points. Mean recorded simulator training time is about 542 seconds for PCA + PQC and 1,274 seconds for original re-uploading. The circuits use 36 and 96 trainable parameters, respectively. Under the common RY/RZ/CNOT decomposition, their gate counts are 52 and 160 and their logical depths are 20 and 64.

The exploratory importance-last model reaches 89.01% validation balanced accuracy, compared with 80.96% for original ordering. Across three training seeds, importance-last averages 86.22%, with SD 5.22 points. These inner-validation comparisons do not establish a generalization advantage.

## Notebook 03: PCA-informed compact classifier

The compact four-component classifier reaches 82.34% mean CV balanced accuracy with sample SD 6.24 percentage points. Eight components reach 76.07% with SD 7.89 points. Four components perform better on four of the five folds, despite retaining less first-fold standardized variance (80.05% versus 93.08%).

The single seed-42 validation comparison favors eight components, at 91.18% balanced accuracy versus 90.10% for four. Across seeds 7, 21 and 42, four components average 89.48% with SD 0.81 points. Eight average 87.88% with SD 6.39 points. Six average 82.77% with SD 0.38 points. Four components are more consistent than eight. Six have the lowest variability but lower mean performance.

PCA + PQC exceeds both compact models on every matched outer fold. Its mean advantage over compact four-component PCA is 9.51 percentage points. Compact four-component PCA exceeds original re-uploading by 4.50 points on average, while reducing the parameter count from 96 to 24. Compared with PCA + PQC, it uses one-third fewer parameters and about 40.6% less recorded training time. Mean recorded times are 322 seconds for compact four-component PCA and 339 seconds for eight components.

These are descriptive trade-offs for the tested pipelines, not quantum advantage or hardware speedup claims. Logistic regression reaches 95.66% mean balanced accuracy with SD 0.57 points. Variability is calculated from the five saved folds. Notebooks 02 and 03 add no held-out test results.

## Notebook 04: Multi-observable readout

The four-observable logistic readout reaches **91.95%** mean balanced accuracy, compared with **91.85%** for the original threshold and **90.72%** for logistic Z0. Its mean improvement over the original is **0.10 percentage points**, with two better folds and three worse folds. Its fold SD is **3.56 points**, compared with **1.11 points** for the baseline. Mean malignant recall falls from **91.76%** to **87.06%**.

The comparison suggests no consistent advantage over the original classifier. Relative to logistic Z0, the multi-observable model wins in two folds, loses in one and ties in two. The quantum weights remain frozen. Validation reuse and prior inspection of Fold 1 limit confirmatory interpretation. [Notebook 04's result summary](../results/notebook_04/README.md) shows the comparison directly.

## Notebook 05: Supervised feature compression

Mean quantum balanced accuracy is **93.20% +/- 1.96%** for ANOVA, **91.90% +/- 2.15%** for PLS and **91.85% +/- 1.11%** for PCA (sample fold SD). ANOVA's paired advantage over PCA is 1.35 percentage points, with three wins, one tie and one loss. Mean malignant recall is 94.12%, 91.18% and 91.76%, respectively.

The classical ranking differs: logistic regression with PLS reaches **96.83% +/- 1.11%**, while ANOVA reduces both classical models' scores relative to PCA. Representation quality therefore depends on the classifier. These exploratory development results do not establish significance or quantum advantage. [Notebook 05's result summary](../results/notebook_05/README.md) links the main chart and saved evidence.

## Final evaluations: `results/`

|Directory|Contents|
| --- | --- |
|`notebook_01/pca_cross_validation`|Five PQC fold checkpoints, predictions and evaluation metrics|
|`notebook_01/classical_model_selection`|Selected classical hyperparameters and thresholds, outer-fold metrics and the main classical/quantum benchmark|
|`notebook_01/final_evaluation`|Fixed final configuration, preprocessing, models, test predictions and accompanying figures|
|`notebook_02/reuploading_cross_validation`|Ten models and evaluations for original and importance-last orderings across five folds|
|`notebook_03/compact_pca_cross_validation`|Ten evaluations for four and eight components, with fold-1 models shared with the full-training study|
|`notebook_03/compact_pca_benchmark`|Performance, common-basis resources, recorded runtime and paired-fold comparisons across Notebooks 01-03|
| `notebook_04/multi_observable_readout` | Frozen-circuit observable features, logistic coefficients, predictions and five-fold readout comparisons |
|`notebook_05/supervised_compression_cross_validation`|Fifteen quantum evaluations, supervised checkpoints and paired representation comparisons|
|`notebook_05/supervised_compression_benchmark`|Thirty classical fold results, combined summaries and an artifact-derived project comparison|

Cross-validation is development evidence, distinct from the held-out test. Each study keeps its models, tables and figures together.

## Supporting studies: `experiments/`

|Notebook|Directory|Purpose|
| --- | --- | --- |
|01|`pca_depth`|Circuit depth and threshold sensitivity|
|01|`pca_seeds`|Training-seed variation|
|01|`classical_standard`|Classical baselines across PCA dimensions|
|01|`classical_matched`|Default classical models under matched fitting data and preprocessing|
|02|`reuploading_pilot`|Small-sample optimization check|
|02|`reuploading_training_8_epochs`|Shorter training budget and its threshold study|
|02|`reuploading_training_16_epochs`|Original-order full training and its threshold study|
|02|`reuploading_architecture_pilot`|Short comparison of entanglement frequency|
|02|`reuploading_sparse`|Full sparse-entanglement training|
|02|`reuploading_feature_order_pilot`|Fitting-set feature ranking and short ordering comparison|
|02|`reuploading_feature_order_full`|Full importance-first and importance-last comparisons|
|02|`reuploading_seeds`|Three-seed ordering study, sharing the full-training seed-42 checkpoints|
|03|`compact_pca_pilot`|Recorded two-epoch pilot summary and configuration|
|03|`compact_pca_training`|Three full-training models, fitted pipelines, validation outputs and threshold comparisons|
|03|`compact_pca_seeds`|Six additional seed models and nine-model metrics, sharing seed 42 with full training|
|05|`supervised_compression_pilot`|Rounded pilot summary, configuration and recorded training curves|
|05|`supervised_compression_training`|First-fold PLS/ANOVA models, preprocessing and validation comparison with PCA|
|05|`supervised_compression_robustness`|Six additional seed models and nine-model validation summaries|

The early illustrative experiments in Notebook 01 are preserved as embedded figures, without standalone model checkpoints.

## Loading, rerunning and checking files

`configs/experiment_runs.json` selects published studies. `configs/result_checksums.sha256.json` records their file hashes. Tests verify integrity and restore models.

Published files sit directly in their study directory. New runs use local-time dated children, such as `results/notebook_02/reuploading_cross_validation/20261124_090110/`. See [the running guide](running.md#command-line-workflows) for training and export commands.

Dated runs are ignored by Git and do not change the notebook registry. [Notebook result summaries](../README.md) introduce each notebook. Circuit drawings live only in `figures/`. Overview copies link to their originals in the Notebook 03 benchmark. Notebook result charts remain beside their results, with source records identifying the underlying studies.

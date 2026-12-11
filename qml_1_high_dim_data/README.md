# QML-1: High-dimensional classification with four qubits

How can a four-qubit classifier use a dataset with 30 features? This Applied Quantum Algorithms project compares three approaches on the Breast Cancer Wisconsin Diagnostic dataset: PCA compression, sequential feature encoding and a compact circuit combining both ideas. A fourth notebook examines multi-observable readout from a frozen classifier, and a fifth compares PCA with supervised feature compression.

## Start here

**Just reading?** The notebook summaries below show the questions and main findings. Open a notebook for the complete workflow, or use its results link for plots and saved evidence.

**Running the project?** Follow [installation instructions](docs/running.md#installation), then run from this directory:

```powershell
python scripts/execute_notebook.py --notebook all
python scripts/analyze_results.py --notebook all
```

These commands refresh notebook outputs and print numerical summaries from saved models. Neither retrains models or changes experiment artifacts. Replace `all` with `01`, `02`, `03`, `04` or `05` for one notebook.

To train a new study, use `python scripts/run_experiment.py --config configs/FILE.json` with a [listed configuration](configs/README_configs.md). Training is optional and can take substantial time.

## Notebook 01: Compress first, then classify

**Question:** Can four principal components support useful quantum classification?

**Method:** Standardize the inputs, reduce them with PCA, and train a three-layer parameterized quantum circuit (PQC). Compare with logistic regression and an RBF SVM on matched development folds.

**Result:** Mean balanced accuracy is **91.85%** for the PQC, versus **95.66%** for logistic regression. On the separate frozen test set, they reach **88.79%** and **93.45%**, respectively.

![Notebook 01: mean balanced accuracy and matched-fold results](results/notebook_01/notebook_01_cv.png)

[Notebook 01](notebooks/01_pca_pqc.ipynb) | [Test results and saved evidence](results/notebook_01/README.md) | [Actual circuit](figures/notebook_01_circuit.png)

## Notebook 02: Encode all features sequentially

**Question:** Does retaining all 30 features improve classification under the same four-qubit limit?

**Method:** Encode successive groups of four features through eight trainable blocks. Compare feature orderings and evaluate on the same outer folds as Notebook 01.

**Result:** Original ordering reaches **77.83%** mean balanced accuracy, versus **77.01%** for importance-last ordering. PCA + PQC performs better on every fold and uses less recorded simulator training time.

![Notebook 02: sequential encoding compared with PCA compression](results/notebook_02/notebook_02_cv.png)

[Notebook 02](notebooks/02_data_reuploading.ipynb) | [Results and saved evidence](results/notebook_02/README.md) | [Actual circuit](figures/notebook_02_circuit.png)

## Notebook 03: Combine PCA with a smaller circuit

**Question:** Can a compact circuit improve the accuracy-cost trade-off?

**Method:** Encode 4, 6 or 8 principal components using two trainable blocks with 24 parameters. Study training seeds, then compare the four- and eight-component models across five folds.

**Result:** Four components reach **82.34%** mean balanced accuracy, versus **76.07%** for eight. The four-component model uses one-third fewer parameters and about **41% less recorded training time** than Notebook 01, but loses **9.51 percentage points** in balanced accuracy.

![Notebook 03: compact PCA classifiers compared with the larger PQC](results/notebook_03/notebook_03_cv.png)

[Notebook 03](notebooks/03_pca_informed_classifier.ipynb) | [Results and cost comparison](results/notebook_03/README.md) | [Actual circuit](figures/notebook_03_circuit.png)

## Notebook 04: Read more from a frozen circuit

**Question:** Can additional measurements improve the trained PCA classifier without quantum retraining?

**Method:** Measure Z on all four qubits and fit a logistic readout on the original inner-validation samples. Compare against both the original threshold and a logistic readout using only Z0.

**Result:** Mean balanced accuracy is **91.95%**, versus **91.85%** for the original threshold. The multi-observable readout wins in only two folds, has greater variability and lowers mean malignant recall from **91.76%** to **87.06%**. It does not establish a consistent improvement.

![Notebook 04: balanced accuracy, malignant recall and paired folds](results/notebook_04/notebook_04_readout.png)

[Notebook 04](notebooks/04_multi_observable_readout.ipynb) | [Results and saved evidence](results/notebook_04/README.md) | [Actual circuit](figures/notebook_04_circuit.png)

## Notebook 05: Use labels to choose the inputs

**Question:** Can supervised compression improve classification with the same circuit?

**Method:** Compare four PCA components, four PLS projections and four ANOVA-selected features on matched folds. Keep the 36-parameter PQC fixed in architecture and compare with fixed-hyperparameter classical baselines.

**Result:** ANOVA + PQC reaches **93.20%** mean balanced accuracy, versus **91.85%** for PCA and **91.90%** for PLS. ANOVA wins in three of five folds. PLS with logistic regression performs best overall at **96.83%**.

![Notebook 05: quantum and classical performance across input representations](results/notebook_05/notebook_05_compression.png)

[Notebook 05](notebooks/05_supervised_feature_compression.ipynb) | [Results and saved evidence](results/notebook_05/README.md) | [Shared circuit with Notebook 01](figures/notebook_01_circuit.png)

## What the comparison shows

For these tested pipelines, keeping more input features or more PCA variance did not guarantee better classification. The original three-layer circuit gives the strongest quantum results, with ANOVA inputs improving its mean score modestly. The compact circuit reduces cost. The classical models perform best overall. This is an empirical simulator study, not evidence of quantum advantage or clinical suitability.

Balanced accuracy averages recall across the two classes. Plots show development-fold means and sample standard deviations, not confidence intervals. Architecture choices preceded CV, so the overall research process is not fully nested. Only Notebook 01 evaluates the held-out test set. Timings reflect recorded simulation conditions and different training budgets.

[Methods](docs/methodology.md) | [Detailed findings](docs/results.md) | [References](docs/references.md) | [Run and verify](docs/running.md) | [Circuit schematic and figure catalog](figures/README.md) | [MIT license](../LICENSE)

.


# Notebook 05: Supervised feature compression

Four inputs, four qubits and the same 36-parameter circuit. Does label-informed preprocessing improve classification?

![Quantum and classical classifiers across representations](notebook_05_compression.png)

ANOVA + PQC reaches **93.20%** mean balanced accuracy, compared with **91.85%** for PCA and **91.90%** for PLS. ANOVA wins in three folds, ties in one and loses in one. PLS with logistic regression reaches **96.83%**. Bars show mean and sample SD across five development folds, not confidence intervals. The test set is not evaluated.

- [Quantum cross-validation](supervised_compression_cross_validation/): fold predictions, supervised checkpoints and paired comparisons. PCA models come from Notebook 01, and first-fold supervised models from the supporting training study.
- [Classical benchmark](supervised_compression_benchmark/): recorded classical results, combined summaries and the cross-notebook comparison.
- Supporting [first-fold training](../../experiments/supervised_compression_training/) and [seed sensitivity](../../experiments/supervised_compression_robustness/) use validation observations, not independent generalization estimates.

[Notebook](../../notebooks/05_supervised_feature_compression.ipynb) | [Shared circuit](../../figures/notebook_01_circuit.png) | [Run and reproduce](../../docs/running.md#notebook-05-supervised-feature-compression)

# Notebook 02: Sequential feature encoding

Eight blocks encode all 30 features on four qubits, with two zero angles padding the last block. The experiment asks whether preserving the full input improves classification over PCA compression.

Original ordering reaches **77.83%** mean balanced accuracy. Importance-last ordering reaches **77.01%**. PCA + PQC reaches **91.85%** and beats original re-uploading on every matched outer fold. The initial advantage of importance-last ordering does not persist consistently across folds.

![Means, variability and matched-fold comparison](notebook_02_cv.png)

Bars show five-fold means and sample SD. These are development results, with no additional held-out test evaluation. Architecture and training budgets differ, so the comparison concerns complete pipelines.

[Cross-validation evidence](reuploading_cross_validation/) contains the ten models and evaluations for two orderings across five folds. [Supporting studies](../../docs/results.md#supporting-studies-experiments) cover pilots, training budgets, sparse entanglement and seed variation.

[Actual eight-block circuit](../../figures/notebook_02_circuit.png) | [Full notebook](../../notebooks/02_data_reuploading.ipynb) | [Project overview](../../README.md)


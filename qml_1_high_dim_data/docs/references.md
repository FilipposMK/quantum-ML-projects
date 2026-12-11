# References

## Shared project references

* Marshall, S. C., Gyurik, C. and Dunjko, V. (2023). [High dimensional quantum machine learning with small quantum computers](https://arxiv.org/abs/2203.13739). *Quantum*, 7, 1078. Context for studying high-dimensional inputs with a limited qubit budget. Used throughout the project.
* Schuld, M., Bocharov, A., Svore, K. M. and Wiebe, N. (2020). [Circuit-centric quantum classifiers](https://arxiv.org/abs/1804.00633). *Physical Review A*, 101, 032308. Background on trainable quantum classifiers.
* [PennyLane variational classifier tutorial](https://pennylane.ai/demos/tutorial_variational_classifier). Reference for circuit training and classification throughout the project.
* [scikit-learn Breast Cancer Wisconsin dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). The dataset used throughout the project.

## Notebook 01: PCA and quantum classification

* [scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html). Principal-component projection used before quantum and classical classification.
* Havlíček, V. et al. (2019). [Supervised learning with quantum-enhanced feature spaces](https://arxiv.org/abs/1804.11326). *Nature*, 567, 209-212. Background on quantum feature spaces. The notebook does not reproduce the paper's quantum-kernel method.

## Notebook 02: Data re-uploading

* Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E. and Latorre, J. I. (2020). [Data re-uploading for a universal quantum classifier](https://arxiv.org/abs/1907.02085). *Quantum*, 4, 226. Motivation for repeated data-encoding blocks. This notebook sequentially encodes disjoint groups of features on a shared register, so it is an adaptation rather than a reproduction of the paper's architecture.
* [scikit-learn ANOVA feature scores](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.f_classif.html). The supervised ranking used in Notebook 02.

The shared references above also apply to Notebook 02. Feature ordering and sparse entanglement are empirical comparisons within this project.

## Notebook 03: PCA-informed compact classifier

Notebook 03 combines PCA (the scikit-learn reference in the Notebook 01 section) with sequential encoding motivated by Pérez-Salinas et al. (the Notebook 02 reference). Marshall et al. provides the broader limited-qubit context, and Schuld et al. provides background on trainable circuit classification.

The two-block architecture, comparison of 4, 6 and 8 components, and matched-fold analysis are this project's empirical design. The notebook does not claim a new universal classifier or reproduce either source paper's architecture. It uses the shared dataset and implementation references above.

## Notebook 04: Multi-observable readout

This experiment extends Notebook 01's frozen classifiers and uses the shared dataset, PennyLane and circuit-classification references above. It is an empirical readout comparison, not a reproduction of a separate architecture paper.

- [scikit-learn LogisticRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). The fixed regularized classical readouts on Z0 and Z0-Z3.

## Notebook 05: Supervised feature compression

The shared dataset and quantum-classifier references apply here. PCA uses the Notebook 01 reference, ANOVA scoring uses the Notebook 02 reference, and logistic regression uses the Notebook 04 reference.

- [scikit-learn PLSRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html). Four supervised X-score components used as classifier inputs.
- [scikit-learn SelectKBest documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html). Selection of four original inputs by ANOVA F-statistic.

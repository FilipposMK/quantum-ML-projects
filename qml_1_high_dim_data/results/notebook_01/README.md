# Notebook 01: PCA and quantum classification

Thirty standardized features are compressed to four principal components. A three-layer PQC is compared with classical classifiers using matched fitting data and outer folds.



## Development cross-validation

The PQC reaches **91.85%** mean balanced accuracy. Validation-selected logistic regression reaches **95.66%**, and RBF SVM **95.31%**. Bars show fold means and sample SD. Lines show the individual matched folds.

!\[Five-fold comparison](notebook\_01\_cv.png)



## Frozen held-out evaluation

On 114 observations reserved from development, the PQC reaches **88.79%** balanced accuracy and logistic regression **93.45%**, a difference of **4.66 percentage points**. Malignant recall is the fraction of malignant observations classified correctly.

!\[Held-out balanced accuracy and malignant recall](notebook\_01\_test.png)



## Saved evidence



|Study|Contents|
|-|-|
|[PCA cross-validation](pca_cross_validation/)|Five quantum checkpoints, predictions, fold metrics and summary tables|
|[Classical model selection](classical_model_selection/)|Validation-selected hyperparameters and thresholds, classical fold scores and comparison tables|
|[Final evaluation](final_evaluation/)|Fixed test predictions, fitted models, metrics and confusion matrices|



CSV files contain metrics. NPZ files hold weights or predictions. The joblib bundle contains fitted preprocessing and logistic regression. [Confusion matrices](final_evaluation/held_out_confusion_matrices.png) show the individual errors.



[Actual circuit](notebook_01_circuit.png) | [Full notebook](../../notebooks/01_pca_pqc.ipynb) | [Project overview](../../README.md)




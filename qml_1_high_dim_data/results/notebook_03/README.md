# Notebook 03: Compact PCA-informed classification

Two trainable blocks encode PCA components with only 24 parameters. The question is whether a smaller circuit offers a useful accuracy-cost trade-off.



Four components reach **82.34%** mean CV balanced accuracy, versus **76.07%** for eight. PCA + PQC exceeds both compact models on every matched fold. Keeping more variance does not improve classification in this circuit.

!\[Compact models and the PCA + PQC reference](notebook\_03\_cv.png)



Bars show five-fold means and sample SD. The four-component compact model uses one-third fewer parameters and about **41% less recorded training time** than PCA + PQC, at a cost of **9.51 percentage points** in balanced accuracy.

!\[Performance and recorded simulator training cost](compact\_pca\_benchmark/overview/method\_comparison.png)



These are development results, not another held-out test evaluation. Runtime is descriptive of the recorded simulator runs, not a hardware speedup.



|Study|Contents|
|-|-|
|[Compact cross-validation](compact_pca_cross_validation/)|Ten evaluations for four and eight components, with fold-1 checkpoints shared with full training|
|[Cross-method benchmark](compact_pca_benchmark/)|Performance, circuit resources, runtime and paired-fold comparisons|



[Actual eight-component circuit](notebook_03_circuit.png) | [Full notebook](../../notebooks/03_pca_informed_classifier.ipynb) | [Project overview](../../README.md)




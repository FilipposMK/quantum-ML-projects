# Notebook 04: Multi-observable quantum readout

Can measurements from all four qubits improve a trained PCA classifier without quantum retraining? Two logistic readouts use the original inner-validation observations, taking either Z0 alone or Z0-Z3. All methods share the frozen quantum weights and outer folds from Notebook 01.

![Balanced accuracy, malignant recall and matched folds](notebook_04_readout.png)

Multi-observable balanced accuracy averages **91.95%**, versus **91.85%** for the original threshold. It wins in two folds and loses in three, with higher variability. Mean malignant recall falls from **91.76%** to **87.06%**. The result does not establish a consistent advantage. This is a retrospective development comparison with reused calibration data, not another held-out test evaluation. Error bars show fold sample SD.

[`multi_observable_readout/`](multi_observable_readout/) contains five feature/coefficient archives, predictions, fold metrics, aggregate and paired comparisons, the original fold plot and the fixed configuration with source hashes. The NPZ coefficients restore the classical readouts without fitting. Notebook 01 retains the source quantum checkpoints.

[Actual circuit](../../figures/notebook_04_circuit.png) | [Full notebook](../../notebooks/04_multi_observable_readout.ipynb) | [Methods](../../docs/methodology.md#notebook-04-multi-observable-readout)

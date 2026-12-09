# Figure catalog



## Overview and circuits

|Image|Content|Original location|
|-|-|-|
|[circuits.png](circuits.png)|Block schematic of all three designs|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[notebook\_results.png](notebook_results.png)|Main five-fold results by notebook|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[method\_comparison.png](method_comparison.png)|Performance and recorded simulator training cost|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[notebook\_01\_circuit.png](notebook_01_circuit.png)|Four PCA inputs and three trainable layers|[Notebook 01 results](../results/notebook_01/notebook_01_circuit.png)|
|[notebook\_02\_circuit.png](notebook_02_circuit.png)|Full eight-block original re-uploading circuit|[Notebook 02 results](../results/notebook_02/notebook_02_circuit.png)|
|[notebook\_03\_circuit.png](notebook_03_circuit.png)|Eight-component compact circuit|[Notebook 03 results](../results/notebook_03/notebook_03_circuit.png)|



Gate-level drawings come directly from the QNodes in `src/core.py`, using PennyLane's device-level expansion. They display RY, Rot and CNOT gates, with numerical angle labels omitted. Rot is a three-parameter single-qubit rotation. The long re-uploading circuit continues across three segments on the same wires, without resets or omitted gates. Notebook 03's four- and six-component variants omit four and two input rotations in the second block, respectively.



## Notebook result charts

The main README embeds these originals directly:

* [Notebook 01 cross-validation](../results/notebook_01/notebook_01_cv.png) and [frozen test comparison](../results/notebook_01/notebook_01_test.png).
* [Notebook 02 cross-validation](../results/notebook_02/notebook_02_cv.png).
* [Notebook 03 cross-validation](../results/notebook_03/notebook_03_cv.png).



Bar error bars show sample SD across five folds, not confidence intervals. The separate test chart has no fold error bars. Runtime comparisons describe the recorded simulator runs.



## Regeneration

Run `python scripts/export\_figures.py --output figures\_preview` from the project directory. It creates all ten PNGs and `sources.json` in a new directory without replacing published evidence. The source record is also kept in [the benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/sources.json).



When publishing an updated export, place `notebook\_NN\_\*.png` originals in `results/notebook\_NN/`. Place the other three originals and `sources.json` in the benchmark overview. Refresh the six copies listed above in `figures/`, then update the published artifact checksums. Experiment-specific plots remain with their studies.




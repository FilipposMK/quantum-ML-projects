# Figure catalog

## Overview and circuits

|Image|Content|Related results|
|-|-|-|
|[circuits.png](circuits.png)|Block schematic of all three designs|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[notebook_results.png](notebook_results.png)|Main five-fold results for Notebooks 01-03|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[method_comparison.png](method_comparison.png)|Performance and recorded simulator training cost|[Benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/)|
|[notebook_01_circuit.png](notebook_01_circuit.png)|Four PCA inputs and three trainable layers|[Notebook 01 results](../results/notebook_01/)|
|[notebook_02_circuit.png](notebook_02_circuit.png)|Full eight-block original re-uploading circuit|[Notebook 02 results](../results/notebook_02/)|
|[notebook_03_circuit.png](notebook_03_circuit.png)|Eight-component compact circuit|[Notebook 03 results](../results/notebook_03/)|
| [notebook_04_circuit.png](notebook_04_circuit.png) | Frozen PCA circuit with all four Z measurements | [Notebook 04 results](../results/notebook_04/) |

Gate-level drawings come directly from the QNodes in `src/core.py`, using PennyLane's device-level expansion. They display RY, Rot and CNOT gates, with numerical angle labels omitted. Rot is a three-parameter single-qubit rotation. The long re-uploading circuit continues across three segments on the same wires, without resets or omitted gates. Notebook 03's four- and six-component variants omit four and two input rotations in the second block, respectively.

## Notebook result charts

The main README embeds these originals directly:

* [Notebook 01 cross-validation](../results/notebook_01/notebook_01_cv.png) and [frozen test comparison](../results/notebook_01/notebook_01_test.png).
* [Notebook 02 cross-validation](../results/notebook_02/notebook_02_cv.png).
* [Notebook 03 cross-validation](../results/notebook_03/notebook_03_cv.png).

* [Notebook 04 readout comparison](../results/notebook_04/notebook_04_readout.png) shows balanced accuracy, malignant recall and matched folds.

Bar error bars show sample SD across five folds, not confidence intervals. The separate test chart has no fold error bars. Runtime comparisons describe the recorded simulator runs.

Notebook 04 figure provenance is recorded in [its source record](../results/notebook_04/multi_observable_readout/figure_sources.json).

Notebook 05 uses the same circuit and single Z0 readout as Notebook 01, so it shares that drawing. Its [representation comparison](../results/notebook_05/notebook_05_compression.png) stays with the results, alongside [its source record](../results/notebook_05/figure_sources.json).

## Regeneration

Run `python scripts/export_figures.py --output figures_preview` from the project directory. It creates all thirteen PNGs and `sources.json` in a new directory without replacing published evidence. The source record is also kept in [the benchmark overview](../results/notebook_03/compact_pca_benchmark/overview/sources.json).

When publishing an updated export, keep gate-level circuit images only in `figures/`. Place notebook result charts in `results/notebook_NN/`. Place the other three originals and `sources.json` in the benchmark overview and refresh their copies in `figures/`. Update the published artifact checksums. Experiment-specific plots remain with their studies.


# Experimental methodology

## Shared protocol

All five notebooks use the 30-feature Breast Cancer Wisconsin Diagnostic dataset. Class 0 is malignant and class 1 is benign. The stratified seed-42 split reserves 114 observations for the fixed test evaluation and uses 455 for development. Notebooks 02-05 do not evaluate the held-out test set.

Preprocessing and supervised feature ranking are fitted on the fitting partition. Inner validation selects checkpoints and decision thresholds. Outer folds evaluate the selected models. Accuracy, balanced accuracy, malignant recall and malignant F1 are reported. Architecture choices were explored before the final cross-validation comparison, so the estimates do not include a fully nested evaluation of the research process.

## Notebook 01: PCA and quantum classification

Thirty standardized features become four principal components, rescaled to angles on four qubits. The circuit predicts a Pauli-Z expectation, with higher scores indicating malignant observations.

PQC circuits use Y angle embedding, StronglyEntanglingLayers and analytic noiseless simulation, with 12 trainable parameters per layer. Labels map to targets `1 - 2*y`, and training minimizes MSE with Adam.

|Experiment|Fitting / selection / evaluation|Layers|Epochs|Batch|Step size|Decision rule|
| --- | --- | ---: | ---: | ---: | ---: | --- |
|Initial demonstration|120 / none / same 120 (development-wide preprocessing)|2|15|16|0.05|Zero|
|First validation experiment|364 / 91 / same 91|2|30|32|0.03|Zero, then 51 thresholds in [-0.5, 0.5]|
|Depth study|364 / 91 / same 91|1, 2, 3|20|32|0.03|Zero|
|Three-layer threshold study|Saved depth checkpoint / 91 / same 91|3|20|32|0.03|101 thresholds in [-0.5, 0.5]|
|Training seeds|364 / 91 / same 91|3|20|32|0.03|Zero, seeds 7, 21, 42|
|Five outer folds|291 / 73 / 91 per fold|3|20|32|0.03|201 thresholds in [-1, 1]|
|Frozen final evaluation|364 / 91 / 114 test|3|20|32|0.03|Selected -0.32|

Except for the initial demonstration, preprocessing is fitted on the fitting samples only. MinMaxScaler clipping remains disabled. Checkpoint selection retains the first minimum validation MSE after running all epochs. This is not early stopping. The demonstration uses separate seed-42 generators for initialization and shuffling. Later training shares a generator, preserving RNG consumption. Its minibatch loss plot also differs from later end-of-epoch full-data losses.

Quantum threshold ties select the first maximum on the grid. Classical scores are negated, thresholds use score midpoints plus endpoints, and ties use the candidate nearest zero. Classical hyperparameter ties retain the first configuration. The main classical selection grids are LR C={0.01,0.1,1,10} and SVM C={0.1,1,10}, gamma={scale,0.01,0.1,1}.

The standard classical baselines train on all 364 outer-training observations with standardized PCA coordinates. The matched default baselines and the main selected classical baselines use the same 291 fitting observations and angle-scaled four-component representation as the PQC. These comparisons are labeled separately in the notebook.

## Notebook 02: Data re-uploading

The 30 raw features are scaled using MinMaxScaler([-pi, pi]) fitted on the fitting subset. No PCA or preliminary standardization is applied. Eight blocks encode four angles each, with two zero angles padding the final block. Each feature is encoded once on the shared four-qubit register. The circuit has 96 trainable rotation parameters and measures Pauli-Z on qubit 0.

The original circuit applies a ring of CNOTs after every block. Each block calls a one-layer StronglyEntanglingLayers template, so its entangling range restarts at one in every block. The sparse circuit applies the same ring after every second block. Feature-order variants use stable descending ANOVA F-score ranking or its reversal, fitted using training labels only. This ranking is distinct from model-specific feature importance.

|Study|Fitting / selection / evaluation|Epochs|Batch|Seeds|Variants|
| --- | --- | ---: | ---: | --- | --- |
|Pilot|24 / 12 / same 12, scaler and ranking fitted on 291|2|8|42|Original, sparse and both rankings|
|Initial full run|291 / 73 / same 73|8|32|42|Original|
|Main full comparison|291 / 73 / same 73|16|32|42|Original, sparse and both rankings|
|Training-seed study|291 / 73 / same 73|16|32|7, 21, 42|Original and both rankings|
|Five-fold study|291 / 73 / 91 per fold|16|32|42|Original and importance-last|

Training uses Adam (step size 0.03), MSE targets `1 - 2*y` and uniform initial weights in [-0.1, 0.1]. Initialization and shuffling share a generator. Selection follows Notebook 01: first minimum validation MSE and first balanced-accuracy maximum over 201 thresholds in [-1, 1]. Threshold equality predicts malignant.

The pilot checks optimization using the larger fitting subset's preprocessing. The architecture and feature-order pilots share the original checkpoint in `reuploading_pilot/`. Full-training and seed studies use the first fold's inner split, sharing seed-42 models. CV refits preprocessing and ranking inside each fitting fold. Saved outer evaluation indices refer to positions within the 455-sample development array. New reproduction outputs store original dataset indices explicitly.

## Notebook 03: PCA-informed compact classification

StandardScaler, PCA and MinMaxScaler([-pi, pi]) produce 4, 6 or 8 angles, fitted on 291 observations. The initial comparison varies component count.

The circuit has four qubits and two trainable blocks. In each block, each wire receives an RY rotation if a component is available, followed by a trainable Rot gate. A directed ring of four CNOT gates follows each block. Four components are encoded only in block 1. Six and eight components add two and four encoding gates in block 2. Missing components add no gates. All models retain both trainable blocks, giving 24 weights with shape `(2, 4, 3)`. Pauli-Z on wire 0 gives the score, with higher scores indicating malignant observations.

|Study|Fitting / selection / evaluation|Components|Epochs|Batch|Seeds|
| --- | --- | --- | ---: | ---: | --- |
|Pilot|24 / 12 / same 12, preprocessing fitted on 291|4, 6, 8|2|8|42|
|Full validation comparison|291 / 73 / same 73|4, 6, 8|16|32|42|
|Training-seed study|291 / 73 / same 73|4, 6, 8|16|32|7, 21, 42|
|Five-fold evaluation|291 / 73 / 91 per fold|4, 8|16|32|42|

Training, initialization, checkpoint selection and threshold search follow Notebook 02. Default thresholds are zero.

The pilot is available as a four-decimal summary, without saved weights or full histories. Its first training-loss value is measured after epoch 1. Full-training preprocessing and checkpoints are saved. The seed study reuses the three full-training seed-42 models. CV fold 1 also reuses the full-training four- and eight-component models. Other CV models have local checkpoints and pipelines. Saved outer indices refer to positions in the development partition.

Component selection followed the first-fold exploratory studies. Outer labels do not select a fold's threshold or checkpoint, but the overall process is not fully nested. Notebook 03 does not evaluate the held-out test partition. New CLI seed and CV runs train all requested units in their dated output directory and store original dataset indices.

## Notebook 04: Multi-observable readout

Notebook 04 reuses the five frozen three-layer PCA classifiers from Notebook 01. The circuit still has four qubits and 36 quantum weights, with identical encoding and entangling operations. It returns Z expectations on all four wires using analytic simulation.

For each outer fold, the original preprocessing is reconstructed from 291 fitting observations. Two logistic readouts use the same 73 inner-validation observations for calibration: one takes Z0 alone and the other takes Z0-Z3. Both use C=1, L2 regularization, `lbfgs`, 1,000 maximum iterations and the default classification boundary. There is no additional feature scaling or hyperparameter search. Evaluation uses the same 91 outer observations as Notebook 01. The original threshold predictions provide the baseline.

Calibration reuses the observations that selected the quantum checkpoint and original threshold. Fold 1 was inspected before the five-fold comparison. This is a retrospective development analysis, not a fully nested or confirmatory estimate. Notebook 04 adds no held-out test evaluation and does not jointly train quantum weights with the readout.

Fold 1 diagnostics show observable distributions, correlations, logistic coefficients and absolute class-mean differences standardized by the square root of the average class sample variances. These exploratory summaries do not establish complementary predictive information by themselves.

Saved coefficients and intercepts restore classes `[0, 1]`, with a positive logistic score predicting benign. Verification reconstructs all four observables and checks Z0 against Notebook 01, restored predictions against saved predictions, and all reported metrics. The source checkpoint hashes are recorded in the readout configuration. New runs also save fitted preprocessing, classical estimators, frozen weights and original dataset indices.

All Z observables can be estimated from the same computational-basis bitstrings. One measurement setting suffices, but finite-shot uncertainty and processing costs remain. No hardware or finite-shot experiment is reported. Recorded readout time is separate from the original quantum training cost.

## Notebook 05: Supervised feature compression

PCA, partial least squares (PLS) and ANOVA each provide four inputs to the original three-layer, four-qubit circuit. Every pipeline fits a StandardScaler, its representation and an unclipped MinMaxScaler on the 291 inner-training observations. PLS uses `PLSRegression(n_components=4, scale=False)` and passes its transformed X scores to the classifier. ANOVA uses `SelectKBest(f_classif, k=4)`, retaining selected inputs in dataset order. Only PLS and ANOVA use fitting labels.

Quantum training uses 20 epochs, batch size 32, Adam step size 0.03 and seed 42. Checkpoint and threshold selection follow Notebook 01, using 73 inner-validation observations. The same 91 outer observations per fold evaluate all methods. PCA reuses Notebook 01's checkpoints. PLS and ANOVA fold 1 share the full-training checkpoints, while folds 2-5 have separate models.

Supporting experiments include a 30-epoch pilot on 24 fitting and 12 validation observations (batch size 8), and first-fold training with seeds 7, 21 and 42. Pilot preprocessing uses the full inner-training partition before subsampling. Its recorded summary is rounded to four decimals and has no saved checkpoints. Seed comparisons use selected validation scores, not independent generalization estimates.

The classical benchmark fits logistic regression (`C=1`, `lbfgs`, `max_iter=1000`) and RBF SVM (`C=1`, `gamma="scale"`) on the same 291 observations and angle-scaled inputs. Their default decision rules are fixed. These baselines differ from Notebook 01's validation-selected models. Original classical results are stored as tables, while reproduction runs also save fitted estimators and predictions.

The reserved test observations are not evaluated. All comparisons are exploratory, with shared development folds and a single quantum training seed per outer fold. Recorded training time excludes preprocessing, threshold selection and outer evaluation. Quantum gate counts and the single Z0 readout are identical to Notebook 01. New runs save original sample indices, fitted preprocessing, models, predictions and configuration metadata.

## Circuit resources and timing

Resource counts use a common RY/RZ/CNOT decomposition, without gate cancellation. Zero-angle padding rotations are included. Parameters count circuit rotation weights, not preprocessing or selected thresholds.

|Circuit|Qubits|Parameters|RY|RZ|CNOT|Total gates|Logical depth|
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|PCA + PQC|4|36|16|24|12|52|20|
|Original re-uploading|4|96|64|64|32|160|64|
|Sparse re-uploading|4|96|64|64|16|144|48|
|Compact PCA, 4 components|4|24|12|16|8|36|15|
|Compact PCA, 6 components|4|24|14|16|8|38|16|
|Compact PCA, 8 components|4|24|16|16|8|40|16|

Mean recorded quantum training time is about 542 seconds for PCA + PQC and 1,274 seconds for original re-uploading. Both timings include per-epoch fitting/validation loss evaluation and exclude preprocessing, threshold selection and outer evaluation. Execution conditions, circuit structures and epoch budgets differ, so the ratio is descriptive rather than an algorithmic speedup claim.

Training seeds were not repeated inside every outer fold. All quantum runs use analytic noiseless classical simulation. The comparison concerns complete pipelines, rather than feature retention alone.

## Loading and verifying saved evidence

`configs/experiment_runs.json` selects the studies. Notebook 01's initial demonstration and first validation experiment have embedded figures only. Other studies include numerical artifacts.

Final preprocessing and logistic regression load from joblib. Quantum circuits use saved configurations and weights. Outputs are checked against saved predictions and metrics are recomputed.

`configs/result_checksums.sha256.json` records the checksums of the published result files. The test suite checks file integrity, all five PCA CV checkpoints, all ten re-uploading and ten compact CV models, compact seed checkpoints, final model predictions, threshold conventions, deterministic training, and experiment persistence and resume behavior.

## Command-line reproduction

The shared runner supports all five notebooks' quantum and classical studies (see [configurations](../configs/README_configs.md)).

Each run stores its settings, software versions and numerical artifacts in a local-time `YYYYMMDD_HHMMSS` folder inside its study directory. Main evaluations use `results/notebook_01/`, `notebook_02/`, `notebook_03/`, `notebook_04/` or `notebook_05/`. Supporting studies use `experiments/`. Existing published files remain directly in their study directories and are selected through the path registry.

Quantum development studies support resume with the same configuration. Completed units are reused after file-integrity checks. Re-uploading and compact PCA also resume evaluation from a completed checkpoint. Interrupted optimization starts again because optimizer-state continuation is not stored. Classical and frozen-final training start new runs. Frozen final training preserves the selected configuration and decision thresholds without evaluating the test set.

All five notebooks load and display saved evidence by default. The standalone analysis command produces tables without Jupyter, including the three circuit architectures the frozen-readout comparison and supervised input compression. Direct dependency versions are recorded in `requirements-reproducible.txt`, which is not a full transitive or cross-platform environment lock.

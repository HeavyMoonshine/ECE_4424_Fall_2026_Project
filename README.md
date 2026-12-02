# Exoplanet Candidate Classification with Conformal Prediction

**ECE 4424 / CS 4824 | Fall 2026**

**Team:** Pranav Harish, Connor Stratton, Ermuun Boldbaatar, and Viraj Chawda

## Project Overview

This project investigates whether conformal prediction can make automated exoplanet-candidate classification more reliable.

We train a one-dimensional convolutional neural network (1D CNN) on NASA Kepler light curves to distinguish confirmed Kepler Objects of Interest (KOIs) from false positives. We then apply conformal prediction to the CNN's output probabilities so that uncertain cases can be deferred for expert review rather than automatically classified.

Our central research question is whether conformal prediction can reduce incorrect positive classifications while maintaining useful prediction coverage and limiting the number of cases requiring human review.

We evaluate the system through baseline classification, Gaussian-noise stress testing, simulated stellar flares, alternative dataset splits, and noise-matched conformal recalibration.

## Data and Preprocessing

### Data Sources

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html): KOI metadata, classifications, orbital periods, and transit epochs.
- [MAST Kepler Archive](https://archive.stsci.edu/missions-and-data/kepler): Kepler light-curve observations.
- [Lightkurve](https://lightkurve.github.io/lightkurve/): Python package used to retrieve and process the observations.

The original dataset contains 200 selected KOIs:

- 100 confirmed planets
- 100 false positives
- 197 successfully processed examples

Classification labels:

- `1`: CONFIRMED
- `0`: FALSE POSITIVE

A false-positive KOI may still contain a transit-like signal.

### Preprocessing Pipeline

The pipeline performs the following operations:

1. Select and label targets using the KOI catalog.
2. Download corresponding Kepler light curves.
3. Remove missing observations.
4. Flatten long-term brightness trends.
5. Remove large positive outliers.
6. Stitch observations from multiple quarters.
7. Fold light curves using catalog orbital periods and epochs.
8. Bin and interpolate each light curve into 500 data points.
9. Standardize the resulting model inputs.

The resulting arrays are used for CNN training and evaluation.

### Dataset Splits

The original candidate-level split uses approximately:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 60% | Train the CNN |
| Validation | 15% | Select and evaluate model checkpoints |
| Calibration | 10% | Calculate conformal thresholds |
| Testing | 15% | Evaluate final predictions |

The calibration and test sets remain separate from model training.

We also implemented a star-grouped split, which prevents candidates associated with the same Kepler star from appearing in different partitions.

Different experimental splits have separate saved datasets and results.

## Baseline CNN

Our baseline model is a three-layer 1D convolutional neural network.

### Architecture

- First convolutional layer: 16 output channels
- Second convolutional layer: 32 output channels
- Third convolutional layer: 64 output channels
- ReLU activations
- Max pooling after the first two convolutional layers
- Global average pooling
- Binary classification output

The model is trained using the training split, with the best checkpoint selected using validation loss.

### Original Baseline Results

On the original 30-example held-out test set:

| Metric | Result |
|---|---:|
| Accuracy | 80.0% |
| Precision | 73.7% |
| Recall | 93.3% |
| F1 Score | 0.824 |
| ROC-AUC | 0.844 |
| False-Positive Rate | 33.3% |

The baseline incorrectly classified 5 of the 15 actual false-positive examples as confirmed planets.

Relevant files:

- `baseline/model.py`
- `baseline/train.py`
- `baseline/evaluate.py`
- `results/baseline/`

## Conformal Prediction

Conformal prediction is added to the trained CNN to determine which classifications can be made automatically and which should be deferred for review.

The method uses a separate calibration dataset to calculate nonconformity scores:

`score = 1 - probability assigned to the true class`

These scores determine a threshold for constructing prediction sets.

Possible outputs include:

- `{confirmed}`: Automatic confirmed classification
- `{false positive}`: Automatic false-positive classification
- `{confirmed, false positive}`: Abstain
- `{}`: Abstain

A prediction set containing exactly one class produces an automatic decision. Otherwise, the system abstains.

Conformal prediction does not retrain the CNN. It adjusts how the system uses the CNN's existing predictions.

### Original Conformal Results

The verified original evaluation at a 90% target coverage level (`alpha = 0.10`) produced:

| Metric | Baseline CNN | CNN + Conformal |
|---|---:|---:|
| False-Positive Rate | 33.3% | 13.3% |
| Automatic False Positives | 5 | 2 |
| Abstention Rate | 0% | 40.0% |
| Prediction-Set Coverage | N/A | 90.0% |
| Accuracy on Automatic Decisions | 80.0% | 83.3% |

These results demonstrate that conformal prediction can reduce automatic false-positive classifications, but this improvement comes with increased abstention.

The repository also contains earlier conformal evaluation outputs with slightly different results. The verified original reproduction is stored in `results/original_v1/`.

## Distribution-Shift Experiments

We conducted several experiments to investigate how the model behaves when its inputs differ from the original test data.

### 1. Gaussian-Noise Stress Testing

We introduced synthetic Gaussian noise into normalized light curves at different intensity levels.

The objective was to evaluate how increasing noise affects:

- CNN classification accuracy
- CNN false-positive rate
- Conformal false-positive rate
- Prediction-set coverage
- Abstention rate
- Accuracy among automatic classifications

The experiments demonstrated that increasing noise can reduce CNN accuracy and increase incorrect positive classifications.

Conformal prediction can reduce the number of automatic false-positive decisions, although its coverage and abstention behavior may also change.

The Gaussian-noise experiments were conducted across different dataset splits.

Relevant files:

- `noise_stress_original_reproduced.py`
- `noise_stress_candidate_v1.py`
- `noise_stress_grouped.py`
- `results/original_v1/stress_noise_reproduced_v1/`
- `results/candidate_split_v1/stress_noise_v1/`
- `results/grouped_v1/stress_noise_v1/`

These experiments use synthetic perturbations rather than physically calibrated telescope noise.

### 2. Simulated Stellar-Flare Experiment

We implemented a separate stress test involving simulated stellar flares.

Stellar flares can produce temporary increases in a star's brightness, potentially interfering with the patterns used for exoplanet classification.

The experiment introduced flare-like brightness changes and evaluated their effects on the trained CNN and conformal prediction system.

In the stored experiment, CNN accuracy remained at 80% on both the clean and flare-injected test sets, with similar conformal results.

This particular simulated-flare setup did not substantially change classification performance. However, it does not establish general robustness against realistic stellar activity.

Relevant files:

- `src/flare_noise.py`
- `src/run_flare_experiment.py`
- `src/run_flare_conformal.py`
- `src/plot_flare_results.py`
- `results/flare/`

### 3. Star-Grouped Evaluation

We performed an additional evaluation using a dataset split grouped by Kepler star ID.

This was designed to address potential data leakage when multiple KOI candidates associated with the same star appear in different dataset partitions.

By keeping examples from the same star together, we can evaluate performance on stars not represented in the training data.

The saved star-grouped test set contains 32 examples.

Baseline results:

| Metric | Result |
|---|---:|
| Accuracy | 68.75% |
| ROC-AUC | 0.780 |

Performance was lower than on the original candidate-level split.

These findings suggest that the evaluation split can influence measured model performance and should be considered when interpreting the results.

Relevant files:

- `src/split_dataset_grouped.py`
- `data/processed/grouped_split_summary.json`
- `results/grouped_v1/`

## Noise-Matched Conformal Recalibration

### Objective

Our latest experiment investigates whether recalibrating conformal prediction using noisy examples can improve its reliability when input conditions change.

Previous noise experiments used conformal thresholds calculated from clean calibration data, even when evaluating noisy test examples.

We compared this approach with recalculating the threshold using calibration examples exposed to the same level of Gaussian noise as the test examples.

The goal was to determine whether accounting for changing noise conditions could improve prediction-set coverage and reduce automatic false positives.

### Experimental Setup

The experiment uses the existing trained CNN without retraining.

Two approaches are compared:

**Clean Calibration**

The conformal threshold is calculated from the original clean calibration examples and remains unchanged as test inputs become noisier.

**Noise-Matched Calibration**

The conformal threshold is recalculated using calibration examples perturbed with the same noise intensity as the test examples.

Experiment configuration:

- Calibration set: 20 examples
- Test set: 30 examples
- Target coverage: 90% (`alpha = 0.10`)
- Gaussian noise levels: 0.00, 0.10, 0.25, 0.50, 0.75, and 1.00
- Repetitions: 50 per noise level
- CNN weights remain fixed

Test labels are used only for evaluation, not for recalibration.

### Results

At a Gaussian noise standard deviation of 0.50:

| Metric | Clean Calibration | Noise-Matched Calibration |
|---|---:|---:|
| Prediction-Set Coverage | 89.3% | 94.2% |
| False-Positive Rate | 21.5% | 11.6% |
| Abstention Rate | 48.1% | 64.6% |

These values are averages across repeated perturbations of the same test examples.

Noise-matched recalibration improved coverage and reduced automatic false positives at this noise level.

However, the abstention rate increased substantially, meaning more cases would require human review.

The advantage of noise-matched recalibration was not consistent across every tested noise level.

### Interpretation

This experiment suggests that adjusting conformal thresholds to match changing input conditions can improve reliability in some situations.

The improvement does not come from changing the CNN itself. Instead, the system changes how cautiously it makes automatic decisions.

An important limitation is that noise-matched recalibration requires labeled calibration examples from the changed data distribution.

These results therefore demonstrate a potential adaptation strategy rather than automatic robustness against unknown distribution shifts.

### Results Visualization

![Conformal Recalibration Comparison](results/recalibration_v1/recalibration_comparison.png)

Relevant files:

- `noise_recalibration_experiment.py`
- `results/recalibration_v1/summary.csv`
- `results/recalibration_v1/per_trial.csv`
- `results/recalibration_v1/config.json`
- `results/recalibration_v1/recalibration_comparison.png`

## Repository Structure

```text
ECE_4424_Fall_2026_Project/
|
|-- baseline/
|   |-- CNN architecture
|   |-- training scripts
|   |-- evaluation scripts
|
|-- conformal/
|   |-- conformal prediction implementation
|   |-- calibration and evaluation
|
|-- data/
|   |-- metadata/
|   |-- processed/
|
|-- src/
|   |-- data downloading
|   |-- preprocessing
|   |-- dataset splitting
|   |-- stellar-flare experiments
|
|-- results/
|   |-- baseline/
|   |-- conformal/
|   |-- original_v1/
|   |-- candidate_split_v1/
|   |-- grouped_v1/
|   |-- flare/
|   |-- recalibration_v1/
|
|-- noise_stress_original_reproduced.py
|-- noise_stress_candidate_v1.py
|-- noise_stress_grouped.py
|-- noise_recalibration_experiment.py
|-- visualize_transit.py
|-- README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/HeavyMoonshine/ECE_4424_Fall_2026_Project.git
cd ECE_4424_Fall_2026_Project
```

Install the required Python packages:

```bash
python -m pip install numpy pandas matplotlib torch scikit-learn lightkurve astropy
```

A virtual environment is recommended.

## Reproducing Experiments

Run commands from the repository root.

### Noise-Matched Recalibration

The saved model and dataset snapshots are included in the repository.

```bash
python noise_recalibration_experiment.py
```

This produces:

```text
results/recalibration_v1/
    summary.csv
    per_trial.csv
    config.json
    recalibration_comparison.png
```

### Original Gaussian-Noise Evaluation

```bash
python noise_stress_original_reproduced.py
```

The script uses the stored original dataset snapshot.

### Rebuilding the Data Pipeline

Rebuilding the original data from scratch requires downloading the NASA KOI cumulative catalog and Kepler light curves.

Place the cumulative catalog at:

```text
data/metadata/cumulative.csv
```

Then run:

```bash
python src/get_target_metadata.py
python src/download_data.py
python src/build_dataset.py
python src/split_dataset.py
```

Because the selected target metadata is already included, the metadata-selection step can be skipped when reusing those targets.

To train and evaluate the baseline:

```bash
python baseline/train.py
python baseline/evaluate.py
```

To run conformal evaluation:

```bash
python conformal/evaluate.py
```

The raw Kepler downloads and active processed NumPy arrays are excluded from Git because of their size. Versioned dataset snapshots used for completed experiments are stored under `results/`.

When reproducing experiments, use matching datasets, checkpoints, and calibration outputs rather than mixing artifacts from different evaluation splits.

## Main Findings

Our experiments support several preliminary conclusions:

1. The baseline CNN can distinguish confirmed Kepler candidates from false positives, but it still produces incorrect positive classifications.
2. Conformal prediction reduces automatic false-positive decisions by allowing uncertain examples to be deferred for review.
3. Increasing the required prediction-set coverage generally increases abstention.
4. Synthetic Gaussian noise can degrade the baseline CNN's classification performance.
5. Performance depends partly on how the dataset is split, particularly whether candidates from the same star can appear in different partitions.
6. Noise-matched conformal recalibration can improve coverage and reduce false positives at certain noise levels, but increases the number of abstentions.
7. Reliability under realistic astronomical distribution shifts remains an open question.

## Limitations

Several limitations should be considered when interpreting the results:

- The dataset contains only 197 successfully processed candidates.
- The held-out evaluation sets are relatively small.
- Candidate-level splits can potentially share stars across partitions.
- Gaussian noise and stellar flares were simulated rather than drawn from a comprehensive set of real astronomical disturbances.
- Improvements in automatic false-positive rates partly result from abstention rather than improvements in the CNN itself.
- Recalibration assumes access to labeled examples from the shifted input distribution.
- Conformal coverage guarantees depend on assumptions that may not hold under arbitrary distribution shifts.

Future work could expand the dataset, evaluate additional astronomical noise conditions, and investigate uncertainty-aware classification on larger and more diverse observations.

## References

- [NASA Exoplanet Archive: Kepler Objects of Interest](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html)
- [MAST Kepler Mission Archive](https://archive.stsci.edu/missions-and-data/kepler)
- [Lightkurve Documentation](https://lightkurve.github.io/lightkurve/)

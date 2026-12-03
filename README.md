# Exoplanet Candidate Classification with Conformal Prediction

**ECE 4424 / CS 4824 | Fall 2026**

**Team:** Pranav Harish, Connor Stratton, Ermuun Boldbaatar, and Viraj Chawda

## Project Overview

This project investigates whether conformal prediction can make automated exoplanet-candidate classification more reliable.

We train a one-dimensional convolutional neural network (1D CNN) on NASA Kepler light curves to distinguish confirmed Kepler Objects of Interest (KOIs) from false positives. We then apply conformal prediction to the CNN's output probabilities so that uncertain cases can be deferred for expert review rather than automatically classified.

Our central research question is whether conformal prediction can reduce incorrect automatic positive classifications while maintaining useful prediction-set coverage and limiting the number of cases requiring human review.

We evaluate baseline classification, Gaussian-noise stress, synthetic stellar flares, alternative dataset splits, matched-rate random abstention, and noise-matched conformal recalibration. Because the pipeline uses known catalog orbital periods and transit epochs, this is **candidate vetting**, not blind detection of previously unknown transit signals.

## Data and Preprocessing

### Data Sources

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html): KOI metadata, classifications, orbital periods, and transit epochs.
- [MAST Kepler Archive](https://archive.stsci.edu/missions-and-data/kepler): Kepler light-curve observations.
- [Lightkurve](https://lightkurve.github.io/lightkurve/): Python package used to retrieve and process observations.

The original target selection contains 200 KOIs: 100 confirmed planets and 100 false positives. Of these, 197 were successfully processed in the original dataset. The selection is intentionally approximately balanced and does not establish the prevalence of planets in a deployment population.

Classification labels:

- `1`: CONFIRMED
- `0`: FALSE POSITIVE

A false-positive KOI may still contain a transit-like signal.

### Preprocessing Pipeline

1. Select and label targets using the KOI catalog.
2. Download corresponding Kepler light curves.
3. Remove missing observations.
4. Flatten long-term brightness trends using a 101-sample window.
5. Remove positive outliers above the three-sigma threshold (no lower-tail clipping).
6. Stitch observations.
7. Phase-fold light curves using catalog orbital periods and epochs.
8. Aggregate flux by the median in 500 phase bins and interpolate missing bins.
9. Center each curve by its median and scale by its standard deviation.

The resulting 500-point arrays are used as CNN inputs. See [`src/preprocess.py`](src/preprocess.py) for the implementation. The original preprocessing is retained for the robustness experiments.

### Dataset Splits

The original candidate-level split uses approximately 60% training, 15% validation, 10% calibration, and 15% testing. The original test set contains 15 confirmed and 15 false-positive KOIs.

| Dataset | Original | Star-grouped | Purpose |
|---|---:|---:|---|
| Training | 118 | 116 | Train the CNN |
| Validation | 29 | 28 | Select model checkpoints |
| Calibration | 20 | 20 | Calculate conformal thresholds |
| Testing | 30 | 32 | Evaluate predictions |
| **Total** | **197** | **196** | |

Calibration and test examples are not used to fit CNN weights or select its checkpoint. The alternative star-grouped split prevents candidates associated with the same Kepler star (`kepid`) from appearing in different partitions. The alternative evaluations use separately saved datasets and trained checkpoints; they are not interchangeable with the original experiment.

For the original evaluation and subsequent robustness experiments, the authoritative processed dataset is [`results/original_v1/dataset_snapshot/`](results/original_v1/dataset_snapshot/), rather than the mutable, locally generated `data/processed/` arrays.

## Baseline CNN

### Architecture

Our baseline model is a three-layer 1D CNN:

- Convolutional layers with 16, 32, and 64 output channels, respectively.
- ReLU activations and max pooling after the first two convolutional layers.
- Global average pooling and a binary classification output.

The model is trained with binary cross-entropy with logits and Adam (learning rate `0.001`, batch size `32`, 250 epochs). The checkpoint is selected using validation loss. A sigmoid converts logits into scores for the confirmed class. The baseline decision threshold is 0.5.

### Original Baseline Results

On the original 30-candidate test set:

| Metric | Result |
|---|---:|
| Accuracy | 80.00% (24/30) |
| Precision | 73.68% |
| Recall | 93.33% |
| F1 score | 0.824 |
| ROC-AUC | 0.844 |
| False-positive rate | 33.33% (5/15) |
| False-negative rate | 6.67% (1/15) |

The confusion matrix contains 10 true negatives, 5 false positives, 1 false negative, and 14 true positives.

Relevant files: [`baseline/model.py`](baseline/model.py), [`baseline/train.py`](baseline/train.py), [`baseline/evaluate.py`](baseline/evaluate.py), the original checkpoint [`results/baseline/baseline_cnn.pt`](results/baseline/baseline_cnn.pt), and [verified original baseline metrics](results/original_v1/baseline/metrics.json).

## Conformal Prediction

Split conformal prediction uses the frozen CNN and separate labeled calibration data. For calibration example `i`, the nonconformity score is

$$s_i = 1 - \hat p(y_i\mid x_i).$$

For calibration size $n_{\mathrm{cal}}$ and miscoverage level $\alpha$, the threshold $q$ is the $k$-th smallest score, where

$$k = \lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil.$$

If $k>n_{\mathrm{cal}}$, the implementation uses an infinite threshold. The prediction set includes each label whose nonconformity score is at most $q$:

$$C(x)=\{y:1-\hat p(y\mid x)\le q\}.$$

Possible outputs:

- `{confirmed}`: Automatic positive classification.
- `{false positive}`: Automatic negative classification.
- `{confirmed, false positive}` or `{}`: Abstain for review.

At $\alpha=0.10$, the 20 original calibration examples give rank 19 and reproduced threshold `q = 0.688296`. Writing `p` for the CNN's confirmed-class probability, the system automatically predicts negative for `p < 1-q`, positive for `p > q`, and otherwise abstains (including equality at either boundary).

This binary construction's singleton decisions are equivalent to a symmetric confidence-based abstention rule using a calibration-derived cutoff. Conformal prediction does not retrain the CNN or introduce a separate uncertainty-ranking model. Its contribution is a principled threshold-selection procedure with a finite-sample marginal prediction-set coverage guarantee under exchangeability. The guarantee is not a guarantee of singleton accuracy, class-specific error rates, or coverage under arbitrary distribution shift. See [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511) for the theoretical background.

### Evaluation Metrics

- **Automatic FPR:** automatic positive predictions on actual negatives divided by all actual negatives, including abstained negatives.
- **Automatic FNR:** automatic negative predictions on actual positives divided by all actual positives, including abstained positives.
- **Prediction-set coverage:** fraction of all test examples whose prediction set contains their true label.
- **Abstention rate:** fraction of test examples with non-singleton prediction sets (including empty sets).
- **Singleton accuracy:** fraction of correct decisions among examples receiving singleton predictions; the baseline decides every example.

Automatic FPR and FNR measure errors made without review, not the accuracy of an expert-reviewed end-to-end system. Abstained examples are not counted as correct automatic decisions. The FPR among decided negatives is a separate metric.

### Original Conformal Results

| Method | Nominal coverage | Empirical coverage | Abstention | Singleton accuracy | Automatic FPR |
|---|---:|---:|---:|---:|---:|
| CNN | — | — | 0% | 80.00% | 33.33% |
| CNN + CP, alpha = 0.05 | 95% | 96.67% | 63.33% | 90.91% | 0.00% |
| CNN + CP, alpha = 0.10 | 90% | 90.00% | 40.00% | 83.33% | 13.33% |
| CNN + CP, alpha = 0.20 | 80% | 80.00% | 0.00% | 80.00% | 33.33% |

At alpha = 0.10, automatic false positives decreased from 5 to 2 (60% relative reduction). The system made 18 automatic decisions, of which 15 were correct, and deferred 12 candidates. Automatic false negatives remained at one. The FPR among decided negatives was 2/9 = 22.22%, compared with 2/15 = 13.33% when all actual negatives are included.

The observed benefit comes at the cost of abstention, not an increase in the accuracy of the underlying CNN. The repository contains earlier conformal outputs with slightly different results; the verified original reproduction in [`results/original_v1/conformal/`](results/original_v1/conformal/) is the reference used here. Implementation: [`conformal/prediction.py`](conformal/prediction.py).

## Distribution-Shift Experiments

All original-dataset stress evaluations described below retain the original trained CNN. Unless otherwise specified, conformal thresholds are calibrated on clean data and kept fixed across perturbation conditions. Repeated perturbations assess sensitivity on the same candidates, not independent new astronomical examples.

### 1. Gaussian-Noise Stress Testing

Synthetic additive Gaussian noise is introduced after preprocessing and normalization of the 500-point curves. The original reproduced experiment uses ten seeded realizations per nonzero noise level on the same 30 candidates. The clean condition is evaluated once.

| Noise sigma | CNN accuracy | CNN automatic FPR | CP automatic FPR | CP coverage | CP abstention |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 80.00% | 33.33% | 13.33% | 90.00% | 40.00% |
| 0.10 | 78.67% | 36.00% | 13.33% | 90.00% | 40.33% |
| 0.25 | 75.33% | 42.00% | 13.33% | 90.33% | 46.67% |
| 0.50 | 72.00% | 52.67% | 24.00% | 88.00% | 47.33% |

CP uses alpha = 0.10. Values for noisy conditions are means across realizations. Increasing feature-space Gaussian noise reduced CNN accuracy and increased automatic false positives in this experiment. Conformal prediction reduced automatic false positives, but coverage and automation also changed.

These are synthetic feature-space perturbations, not physically calibrated telescope noise. Alternative split evaluations are stored separately.

Relevant files:

- [`noise_stress_original_reproduced.py`](noise_stress_original_reproduced.py) and [`results/original_v1/stress_noise_reproduced_v1/`](results/original_v1/stress_noise_reproduced_v1/)
- [`noise_stress_candidate_v1.py`](noise_stress_candidate_v1.py) and [`results/candidate_split_v1/stress_noise_v1/`](results/candidate_split_v1/stress_noise_v1/)
- [`noise_stress_grouped.py`](noise_stress_grouped.py) and [`results/grouped_v1/stress_noise_v1/`](results/grouped_v1/stress_noise_v1/)

### 2. Simulated Stellar-Flare Experiment

Stellar flares can temporarily increase stellar brightness and interfere with the patterns used for candidate classification. The original flare experiment injects a single synthetic event per test candidate after cleaning and before phase-folding. It uses relative amplitude 0.005, rise timescale 0.01 days, decay timescale 0.05 days, and seed 42.

CNN accuracy remained 80% on both clean and flare-injected test data, and the conformal metrics matched the verified original evaluation. This particular configuration produced little change in predictions; it does not establish general robustness to stellar activity.

Relevant files: [`src/flare_noise.py`](src/flare_noise.py), [`src/run_flare_experiment.py`](src/run_flare_experiment.py), [`src/run_flare_conformal.py`](src/run_flare_conformal.py), [`src/plot_flare_results.py`](src/plot_flare_results.py), and [`results/flare/`](results/flare/).

### 3. Extended Stellar-Flare Robustness and Matched-Rate Abstention

The extended experiment investigates the effects of flare frequency, amplitude, and injection stage. Before running it, the 30 clean test curves were exactly reconstructed from local raw recordings. The original checkpoint, calibration and test arrays, model decisions, and legacy seed-42 flare inputs were verified against saved artifacts.

#### Setup

- Original 30 candidates from 29 stars; original 20 clean calibration examples; frozen CNN.
- Four new contaminated conditions, each with ten seeded realizations (base seed `20261202`).
- Relative peak amplitudes of 0.5% or 2.0%; rise and decay timescales of 0.01 and 0.05 days.
- Frequent condition: rounded event count of 0.1 per approximate observed day, corresponding to 105–134 events per star over the recorded intervals.
- Matched event schedules across paired conditions, shared by candidates belonging to the same star. The single event is nested within the frequent event schedule.
- Flares injected either before cleaning or after cleaning but before phase-folding. The amplitudes are defined relative to the relevant median flux reference at each injection stage.
- Fixed clean conformal thresholds for alpha = 0.05, 0.10, and 0.20.

The flare profiles and rates are synthetic stress parameters, not astrophysically validated distributions. The profiles are sampled at observation times rather than integrated over actual telescope exposures.

#### Results

| Condition | CNN accuracy | CNN automatic FPR | CP automatic FPR | CP coverage | CP abstention |
|---|---:|---:|---:|---:|---:|
| Clean | 80.00% | 33.33% | 13.33% | 90.00% | 40.00% |
| Single flare, post-cleaning (0.5%) | 80.00% | 32.67% | 13.33% | 90.00% | 39.67% |
| Frequent mild, post-cleaning (0.5%) | 79.00% | 32.67% | 10.00% | 91.67% | 44.33% |
| Frequent strong, post-cleaning (2.0%) | 71.67% | 30.67% | 12.67% | 87.00% | 42.67% |
| Frequent strong, pre-cleaning (2.0%) | 77.67% | 33.33% | 12.67% | 90.33% | 47.67% |

CP uses alpha = 0.10. The clean result is a single reference; the four contaminated rows are means over ten realizations each. The separately reproduced legacy seed-42 experiment is not counted among those 40 new trials.

For frequent strong post-cleaning flares, CNN accuracy decreased by 8.33 percentage points relative to clean data and its false-negative rate increased from 6.67% to 26.00%. This failure mode differs from the original Gaussian-noise experiment, which increased false positives. The corresponding mean CP coverage was 87.00%, below the nominal 90% target.

Injecting matched strong flares before cleaning instead of after cleaning reduced mean processed-input RMSE from 0.39923 to 0.26888 (approximately 32.65%) and mean absolute CNN probability change from 0.05313 to 0.02830. CNN accuracy increased from 71.67% to 77.67% in that comparison. This supports the interpretation that the cleaning pipeline mitigates these disturbances, but does not isolate the effect of outlier removal from flattening, stitching, or different flux normalization references.

#### Random-abstention control

A classifier that abstains makes fewer automatic decisions, which can reduce its automatic error count even if the abstentions are random. To control for this, we compare CP with the analytical expectation for uniformly withholding the same overall fraction of baseline decisions within each trial:

$$\mathrm{FPR}_{\mathrm{random}}=\mathrm{FPR}_{\mathrm{CNN}}(1-r),$$

where $r$ is the CP abstention fraction. The result is an expectation, not a separately trained model or a simulated expert-review process.

| Condition | Expected random automatic FPR | CP automatic FPR | CP abstention |
|---|---:|---:|---:|
| Clean | 20.00% | 13.33% | 40.00% |
| Single flare | 19.71% | 13.33% | 39.67% |
| Frequent mild, post-cleaning | 18.24% | 10.00% | 44.33% |
| Frequent strong, post-cleaning | 17.67% | 12.67% | 42.67% |
| Frequent strong, pre-cleaning | 17.53% | 12.67% | 47.67% |

Expected random FPR is computed separately per trial and then averaged. At alpha = 0.10, CP achieved a lower automatic FPR than the random expectation in 38 of 40 new contaminated trials, tied once, and performed worse once. This supports selective review over uniform random review under the tested conditions. It does not establish superiority over confidence-based selection at matched thresholds. Nor does it demonstrate measured human-review accuracy or operational savings.

Relevant files:

- [`src/run_flare_robustness.py`](src/run_flare_robustness.py)
- [`results/flare_robustness/summary.csv`](results/flare_robustness/summary.csv): means, standard deviations, and ranges.
- [`results/flare_robustness/per_trial_metrics.csv`](results/flare_robustness/per_trial_metrics.csv): trial-level metrics and random-abstention expectations.
- [`results/flare_robustness/per_candidate_predictions.csv`](results/flare_robustness/per_candidate_predictions.csv): individual predictions and decisions.
- [`results/flare_robustness/processed_inputs.npz`](results/flare_robustness/processed_inputs.npz): clean and perturbed model inputs.
- [`results/flare_robustness/experiment_manifest.json`](results/flare_robustness/experiment_manifest.json), [`event_schedules.csv`](results/flare_robustness/event_schedules.csv), [`observation_inventory.csv`](results/flare_robustness/observation_inventory.csv), and [`raw_file_hashes.csv`](results/flare_robustness/raw_file_hashes.csv): configuration and provenance.

### 4. Star-Grouped Evaluation

An alternative split groups candidates by Kepler star ID, ensuring that no star occurs in multiple partitions. The separately trained grouped model is evaluated on 32 candidates (15 negatives and 17 positives) from 30 stars.

| Metric | Original | Star-grouped |
|---|---:|---:|
| CNN accuracy | 80.00% | 68.75% |
| CNN ROC-AUC | 0.844 | 0.780 |
| CNN automatic FPR | 33.33% | 46.67% |
| CP automatic FPR (alpha = 0.10) | 13.33% | 20.00% |
| CP empirical coverage | 90.00% | 84.38% |
| CP abstention | 40.00% | 31.25% |
| CP singleton accuracy | 83.33% | 77.27% |

The grouped evaluation indicates that performance estimates are sensitive to the evaluation setup. The datasets, split membership, and trained checkpoints differ, so the entire performance gap cannot be attributed to removal of star overlap alone. The grouped evaluation also exhibits empirical undercoverage at alpha = 0.10.

Relevant files: [`src/split_dataset_grouped.py`](src/split_dataset_grouped.py), [`data/processed/grouped_split_summary.json`](data/processed/grouped_split_summary.json), and [`results/grouped_v1/`](results/grouped_v1/).

## Noise-Matched Conformal Recalibration

### Objective

An additional experiment investigates whether recalibrating conformal prediction with similarly corrupted calibration inputs can improve reliability under changing input conditions.

### Experimental Setup

The original CNN remains frozen. Two methods are compared:

- **Clean calibration:** the original clean threshold remains unchanged as test inputs become noisier.
- **Noise-matched calibration:** the threshold is recalculated on the original labeled calibration examples perturbed by independent Gaussian noise at the same standard deviation as the test noise.

The two methods receive identical noisy test inputs within each trial. The experiment uses 20 calibration and 30 test candidates, alpha = 0.10, Gaussian noise levels 0, 0.10, 0.25, 0.50, 0.75, and 1.00, and 50 realizations per level (seed `20261202`). Test labels are used only for evaluation. At zero noise, the repeated evaluations are identical.

### Results

At Gaussian noise standard deviation 0.50:

| Metric | Clean calibration | Noise-matched calibration |
|---|---:|---:|
| Prediction-set coverage | 89.27% | 94.20% |
| Automatic FPR | 21.47% | 11.60% |
| Singleton accuracy | 79.43% | 84.56% |
| Abstention | 48.07% | 64.60% |
| Trials below 90% empirical coverage | 21/50 | 4/50 |

These values are averages across repeated perturbations (except the trial counts). Noise-matched calibration improved coverage and reduced automatic false positives at this noise level, while substantially increasing human-review workload. The realization schedules differ from the earlier ten-trial Gaussian experiment, so their empirical averages need not be identical.

The improvement is not consistent across all noise levels. At sigma = 1.00, mean coverage was 92.20% with clean calibration and 92.13% with matched calibration; the latter also had greater trial variability and more trials below 90% coverage (9/50 versus 5/50).

### Interpretation

Matching calibration to changing input conditions can improve empirical reliability in some situations. It does not change the CNN itself. This experiment assumes that the noise distribution is known and that representative labeled calibration examples can be obtained or constructed. It does not demonstrate automatic detection of unknown shifts or successful recalibration under stellar-flare contamination.

### Results Visualization

![Conformal Recalibration Comparison](results/recalibration_v1/recalibration_comparison.png)

Relevant files: [`noise_recalibration_experiment.py`](noise_recalibration_experiment.py), [`summary.csv`](results/recalibration_v1/summary.csv), [`per_trial.csv`](results/recalibration_v1/per_trial.csv), and [`config.json`](results/recalibration_v1/config.json).

## Repository Structure

```text
ECE_4424_Fall_2026_Project/
|-- baseline/                         # CNN architecture, training, evaluation
|-- conformal/                        # Calibration and prediction sets
|-- data/
|   |-- metadata/
|   |-- processed/                    # Active metadata and local arrays
|   `-- raw/                          # Local downloads; ignored by Git
|-- src/                              # Download, preprocessing, splits, flares
|   `-- run_flare_robustness.py
|-- results/
|   |-- baseline/                     # Includes original CNN checkpoint
|   |-- conformal/                    # Earlier evaluation outputs
|   |-- original_v1/                  # Verified original dataset and results
|   |-- candidate_split_v1/
|   |-- grouped_v1/
|   |-- flare/                        # Original single-flare experiment
|   |-- flare_robustness/             # Extended ten-trial flare evaluation
|   `-- recalibration_v1/             # Noise-matched recalibration
|-- noise_stress_original_reproduced.py
|-- noise_stress_candidate_v1.py
|-- noise_stress_grouped.py
|-- noise_recalibration_experiment.py
|-- visualize_transit.py
`-- README.md
```

## Installation and Setup

Clone the repository and run commands from its root:

```bash
git clone https://github.com/HeavyMoonshine/ECE_4424_Fall_2026_Project.git
cd ECE_4424_Fall_2026_Project
python -m venv exoplanet_env
```

Activate the environment (Windows PowerShell):

```powershell
.\exoplanet_env\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install numpy pandas matplotlib torch scikit-learn lightkurve astropy
```

The completed extended flare experiment used Python 3.12.10 and recorded library versions in its [manifest](results/flare_robustness/experiment_manifest.json). The installation command above is a general setup, not a fully pinned environment; version differences can affect numerical reproducibility.

## Reproducing Experiments

**Preserve the committed datasets, checkpoints, and results.** The raw downloads, active processed NumPy arrays, and cumulative KOI catalog are excluded from Git. Versioned experiment snapshots and the original checkpoint are included. Do not mix artifacts from different splits or retrain into the original checkpoint path in your primary working copy.

### Original Gaussian-Noise Evaluation

The reproduced script uses the versioned original snapshot and checkpoint. Choose a new, nonexistent output directory:

```bash
python noise_stress_original_reproduced.py --output results/reproduction_gaussian_v1
```

The default output directory is already committed; the script deliberately refuses to overwrite an existing directory.

### Noise-Matched Recalibration

The saved model and dataset snapshot are included. This script writes to `results/recalibration_v1/` and can overwrite the existing results. To protect the primary working copy, use a separate disposable clone or Git worktree for the following command:

```bash
python noise_recalibration_experiment.py
```

The output includes `summary.csv`, `per_trial.csv`, `config.json`, and `recalibration_comparison.png`.

### Extended Stellar-Flare Robustness

Reproduction requires the original checkpoint and snapshot, committed test metadata, legacy flare outputs, and local raw CSV recordings for all 30 original test candidates under `data/raw/`. Verify that raw recordings reproduce the original clean inputs. Compare local file hashes against the saved raw-file manifest if exact raw provenance is required. Downloading the observations again may not reproduce the same files or processed inputs.

Use a separate working copy with the required raw recordings available. The script refuses to overwrite existing results. For a smoke test, provided the destination does not exist:

```bash
python src/run_flare_robustness.py --trials 1
```

This writes to `results/flare_robustness_trials_1/`. For the full experiment, first move the committed `results/flare_robustness/` directory to a separate backup location **in the reproduction copy only**, then run:

```bash
python src/run_flare_robustness.py --trials 10
```

This creates a new `results/flare_robustness/`. The script checks original file hashes, calibration/test alignment, reference predictions and conformal decisions, and clean light-curve reconstruction. It also reproduces the legacy flare condition and saves an audit trail. Retain the original reference artifacts and do not commit reproduced files over the canonical results without reviewing differences.

### Rebuilding the Data Pipeline

Only rebuild or retrain in a separate working copy. Rebuilding can produce a dataset that differs from the original 197-candidate snapshot, and training writes to the original baseline checkpoint path within that copy.

To regenerate target selection, download the NASA KOI cumulative catalog and place it at `data/metadata/cumulative.csv`:

```bash
python src/get_target_metadata.py
python src/download_data.py
python src/build_dataset.py
python src/split_dataset.py
```

When reusing the selected target metadata already in the repository, skip `get_target_metadata.py`. The downloads are stored under `data/raw/` and active NumPy arrays under `data/processed/`.

To train and evaluate a new baseline in that separate copy:

```bash
python baseline/train.py
python baseline/evaluate.py
python conformal/evaluate.py
```

This is a new training/evaluation run, not necessarily an exact reproduction of the original frozen model. For reproducing reported evaluations, prefer the stored, matching checkpoint and snapshot.

## Main Findings

1. The original CNN achieved 80% accuracy but automatically misclassified five of fifteen actual negatives as confirmed planets.
2. At alpha = 0.10, conformal prediction reduced automatic false positives from five to two with 90% empirical coverage and 40% abstention. The improvement is in selective decision-making, not the CNN itself.
3. Higher nominal coverage generally increases abstention, introducing a tradeoff between reliability and automation.
4. Synthetic Gaussian noise and frequent strong flares degraded CNN performance in different ways: Gaussian noise increased false positives in the original stress test, while frequent strong post-cleaning flares primarily increased false negatives.
5. Matched strong-flare injections before cleaning produced approximately 32.65% lower mean processed-input RMSE than injections after cleaning, supporting the interpretation that cleaning mitigates these disturbances.
6. Conformal prediction achieved lower automatic FPR than the matched-rate random-abstention expectation in 38 of 40 new contaminated flare trials.
7. Mean conformal coverage fell to 87% under frequent strong post-cleaning flares at a nominal 90% target; clean-data calibration does not ensure coverage under shift.
8. Noise-matched recalibration improved coverage at some Gaussian-noise levels, at the cost of increased abstention in those conditions. It did not consistently improve reliability at every level.
9. Star-grouped evaluation yielded lower CNN accuracy and conformal coverage than the original evaluation, emphasizing the importance of split design and the need for further independent evaluation.

These results support the potential value of uncertainty-aware candidate vetting while identifying its limits under synthetic distribution shifts.

## Limitations

- The original dataset contains 197 successfully processed candidates; the alternative dataset contains 196. Test and calibration sets are small, and the original candidate-level split can share stars across partitions. Empirical coverage estimates are consequently uncertain; repeated perturbations of the same examples are not independent new astronomical observations.
- The selected dataset is approximately balanced. Real-world prevalence, precision, and review workload may differ. Known KOI periods and epochs are used, so the project does not establish blind transit-discovery capability.
- Gaussian noise and flares are synthetic, not a validated distribution of real astronomical disturbances. Flare rates, amplitudes, point sampling, mixed cadences, and different median flux references for pre/post-cleaning injection limit physical interpretation.
- Conformal prediction reduces automatic errors partly by abstaining. No expert-review performance, end-to-end operational cost savings, or deployment-scale workload has been measured.
- The binary conformal rule is equivalent to confidence-based abstention using a calibration-derived cutoff. Matched random abstention is a control, not evidence of superiority over other selective classifiers.
- Conformal coverage is marginal and depends on exchangeability; it is not a class-specific guarantee or a guarantee of accuracy on automatic decisions. Arbitrary distribution shifts may invalidate the guarantee.
- Noise-matched recalibration assumes knowledge of the shift and representative labeled calibration data. The small calibration set can make threshold estimates sensitive to individual examples.

Future work could expand the dataset, use independent star-disjoint evaluations, model empirically validated stellar disturbances, investigate class-conditional or shift-aware calibration, and evaluate realistic expert-review workflows.

## References

Data and software:

- [NASA Exoplanet Archive: Kepler Objects of Interest](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html)
- [MAST Kepler Mission Archive](https://archive.stsci.edu/missions-and-data/kepler)
- [Lightkurve Documentation](https://lightkurve.github.io/lightkurve/)

Background literature:

- Angelopoulos, A. N., and Bates, S. (2023). [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
- Shallue, C. J., and Vanderburg, A. (2018). [Identifying Exoplanets with Deep Learning: A Five-planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90](https://research.google/pubs/identifying-exoplanets-with-deep-learning-a-five-planet-resonant-chain-around-kepler-80-and-an-eighth-planet-around-kepler-90/). *The Astronomical Journal*.
- Davenport, J. R. A., et al. (2014). [Kepler Flares. II. The Temporal Morphology of White-light Flares on GJ 1243](https://doi.org/10.1088/0004-637X/797/2/122). *The Astrophysical Journal*, 797, 122. Background on observed flare morphology; our synthetic profile is not a reproduction of this empirical template.

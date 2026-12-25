# Honest Brainwaves — Scientific Results

## Scope and provenance

Dataset: OpenNeuro ds004504 v1.0.8; required cohort: 65 participants (36 AD, 29 HC).
Common fixed windows per participant and window condition: **K = 76**.
Positive class is AD (Group A); negative class is HC (Group C). MMSE and participant ID were not model inputs.
The analysis uses preprocessed derivatives. MNE consistently presents the loaded derivative signals in volts; no unit conversion was applied. The derivative EEG JSON and channels.tsv sidecars are absent for all 65 participants, so original units and physical calibration cannot be independently verified. Descriptive RMS summaries in MNE's represented values were approximately 29–40 µV for AD (n=36; mean and median about 34 µV) and 31–38 µV for HC (n=29; mean and median about 34 µV); these summaries do not establish physical calibration.

This is a methods demonstration, not a clinical diagnostic tool. The cohort is small, from one dataset, and has no independent external validation. Age, sex, medication, recording, and other group differences may confound results. Segment splitting evaluates held-out windows from participants already represented in training; grouped validation evaluates participants not represented in training. Segment-split performance is not evidence of generalization to unseen participants, does not quantitatively measure leakage, and does not prove a biological fingerprint.

Each condition selected 76 windows per participant, but the covered recording durations differ: 76 non-overlapping 4-second windows cover 304 seconds, while 76 windows with 50% overlap cover 154 seconds. The two conditions select independently centered blocks from each participant's longest usable run, so they do not necessarily cover the same recording portion. Performance differences should not be attributed solely to overlap.

## Observed-label participant-level results

| model | condition | evaluation | seed | balanced_accuracy | balanced_accuracy_ci95_low | balanced_accuracy_ci95_high | sensitivity_ad | specificity_hc | auroc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEG | nonoverlap | grouped | 2026.000 | 0.806 | 0.702 | 0.896 | 0.750 | 0.862 | 0.878 |
| EEG | nonoverlap | segment | 2026.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.999 |
| EEG | nonoverlap | segment | 2027.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.998 |
| EEG | nonoverlap | segment | 2028.000 | 0.972 | 0.931 | 1.000 | 0.944 | 1.000 | 0.994 |
| EEG | nonoverlap | segment | 2029.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.997 |
| EEG | nonoverlap | segment | 2030.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 1.000 |
| EEG | overlap_50 | grouped | 2026.000 | 0.789 | 0.682 | 0.882 | 0.750 | 0.828 | 0.857 |
| EEG | overlap_50 | segment | 2026.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.997 |
| EEG | overlap_50 | segment | 2027.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.999 |
| EEG | overlap_50 | segment | 2028.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.998 |
| EEG | overlap_50 | segment | 2029.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.999 |
| EEG | overlap_50 | segment | 2030.000 | 0.986 | 0.958 | 1.000 | 0.972 | 1.000 | 0.994 |
| age_gender | participant | grouped | 2026.000 | 0.616 | 0.495 | 0.730 | 0.611 | 0.621 | 0.632 |

Balanced accuracy is the primary metric. Confidence intervals are stratified participant bootstrap percentile intervals (2,000 replicates, seed 2026). For segment splits, each fixed split seed is reported separately; the five seeds are not independent datasets.
The EEG and age/Gender values are separate descriptive estimates. No paired confidence interval for their difference was calculated, so these results do not establish a statistically significant improvement over the demographic baseline.

## Fake-label negative control

Each permutation shuffles labels once across participants, preserves class counts, and constructs new participant-level folds stratified on the shuffled labels. The table contains 100 grouped scores and 100 means of the five fixed segment-seed scores for each window condition.
- non-overlapping: 0/100 fake-label grouped scores were at least the observed grouped score; the plus-one corrected empirical p-value is (0+1)/(100+1) = **0.00990**.
- 50% overlapping: 0/100 fake-label grouped scores were at least the observed grouped score; the plus-one corrected empirical p-value is (0+1)/(100+1) = **0.00990**.

## Warnings and exclusions

- No participants were excluded.
- Derivative sidecars absent: *_task-eyesclosed_eeg.json for 65/65 participants and *_task-eyesclosed_channels.tsv for 65/65 participants. MNE consistently presents the loaded values in volts, but original units and physical calibration cannot be independently verified. RMS values above are descriptive only and do not confirm calibration.
- scikit-learn 1.10 deprecates LogisticRegression C and solver='liblinear'. The locked C=1.0 and liblinear settings remain supported here; l1_ratio=0.0 specifies the protocol's L2 penalty. Future scikit-learn versions may remove these APIs.

## Reproducibility

Package versions: `{"matplotlib": "3.11.2", "mne": "1.13.2", "numpy": "2.5.5", "pandas": "3.1.2", "python": "3.12.10", "scikit_learn": "1.10.0", "scipy": "1.18.1"}`.
Seeds: grouped folds 2026; segment splits 2026–2030; fake-label permutations 3000–3099; participant bootstrap 2026.
Classifier: L2 logistic regression, C=1.0, class_weight=balanced, solver=liblinear, max_iter=1000. Feature scaling was fitted within each training split. No tuning or feature selection was performed.

## Figures

- `performance_comparison.png`
- `fake_label_control.png`
- `grouped_confusion_matrices.png`

AI assistance was used in implementation and should be disclosed in the final submission.

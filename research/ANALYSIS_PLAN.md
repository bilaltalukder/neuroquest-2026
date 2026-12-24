# Honest Brainwaves — Experimental Protocol

## 1. Purpose and scope

This is a reproducible methodological demonstration of how EEG
classification estimates can change when recordings are split by segment
rather than by participant. It is not a clinical diagnostic tool and will
not make claims about diagnosing, screening for, or treating dementia.

The only classification task is Alzheimer's disease (AD) versus healthy
controls (HC). Frontotemporal dementia is out of scope. No results will be
reported until the analysis has run.

## 2. Research questions and controls

Primary question: For AD-versus-HC classification, how do participant-level
performance estimates differ between random segment-level splitting and
subject-independent grouped validation?

Windowing question: How do these estimates differ between 4-second
non-overlapping windows and 4-second windows with 50% overlap?

Controls:

1. Compare an age-and-sex-only baseline under participant-level grouped
   validation.
2. Shuffle diagnosis labels across participants once per permutation and
   keep each shuffled label constant across that participant's windows.
   Compare grouped validation with segment-level splitting.

These questions concern evaluation methodology. Results are dataset-specific
and do not establish clinical utility.

## 3. Dataset, cohort, and verification

- Dataset: OpenNeuro ds004504, target version 1.0.8, subject to verification.
- Use the preprocessed EEG derivatives.
- Include AD and HC participants only; exclude FTD.
- Expected counts are 36 AD and 29 HC. Verify exact IDs and labels in the
  downloaded version before analysis.
- Do not use MMSE as a predictor, for feature selection, or for tuning.
- Record the version, file manifest, participant counts, and all exclusions.

Before feature extraction, audit every selected EEGLAB `.set` file:

- Confirm that its EEG data are embedded or that every referenced `.fdt`
  companion exists in the same directory.
- Confirm successful loading and finite signal values.
- Verify channel labels and order, sampling frequency, units, and usable
  duration from the file and its sidecars.
- The expected scalp channels are the dataset's 19-channel montage. Reorder
  them to one documented canonical order. Do not silently substitute or
  interpolate missing channels.
- Confirm that units are represented consistently. Apply a conversion only
  when supported by file metadata; do not infer a scale from signal size.

Document each failure and exclusion. If a required file, channel, sampling
rate, or unit cannot be resolved, stop and report the issue before modeling.
If exclusions change the cohort from the expected counts, document the
reason and obtain a project decision before proceeding.

## 4. Windowing and equal participant contribution

Sampling rate is expected to be 500 Hz and must be verified.

- Window length: 4 seconds (2,000 samples).
- Non-overlap condition: step size 2,000 samples.
- 50%-overlap condition: step size 1,000 samples.
- Drop incomplete trailing windows.

After the file-integrity audit, identify contiguous usable runs and count
valid candidate windows for every included participant in both conditions.
Set one common fixed count:

  K = the minimum valid contiguous-window count across all included
      participants and both windowing conditions.

K must be at least 5 windows per participant per condition. Select exactly K
windows per participant per condition using a deterministic contiguous block
centered within that participant's longest usable run. This preserves true
adjacency in the 50%-overlap condition and keeps each participant's
contribution equal.

Record K, per-participant candidate counts, selected block positions, and
any exclusions. If K is below 5, stop and request a documented scope
decision. Do not lower K or exclude participants to meet the threshold.

## 5. Fixed EEG features and classifier

Process one participant at a time. Use the dataset's preprocessed derivative
signal without adding data-dependent preprocessing.

For each window and each of the 19 scalp channels, calculate Welch power
spectral density with:

- Hann window
- 1,000-sample segments
- 500-sample overlap
- Constant detrending
- Mean averaging

Integrate absolute power in these fixed bands and use log10 band power as
features:

- Delta: 0.5–4 Hz
- Theta: 4–8 Hz
- Alpha: 8–13 Hz
- Beta: 13–30 Hz
- Low gamma: 30–45 Hz

This gives 95 features per window. The ranges are bounded by the documented
0.5–45 Hz derivative filtering. Do not add periodic/aperiodic decomposition
to the core experiment.

Use one fixed estimator for all EEG conditions and fake-label runs:

- L2 logistic regression
- `C=1.0`
- `class_weight="balanced"`
- `solver="liblinear"`
- `max_iter=1000`

Standardize features in a scikit-learn pipeline so the scaler is fitted on
training data only. Do not perform feature selection or hyperparameter
tuning. No choice may be changed after viewing evaluation results.

## 6. Participant-level fold construction

Create a one-row-per-participant table containing participant ID and
diagnosis. Construct five folds on that table with
`StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)`. Then map
each participant's fold assignment to all of their EEG windows.

Use the same observed-label participant-level fold assignments in both
windowing conditions and the age/sex baseline. All windows from a
participant remain in one fold. Verify that every participant occurs in
exactly one test fold and never appears in that fold's training data.
Window counts must not affect fold construction.

This protocol does not require `StratifiedGroupKFold`: stratification is
performed directly on one row per participant, and assignments are mapped
to windows afterward. Confirm the required scikit-learn imports and
versions during environment setup. If `StratifiedKFold` is unavailable,
use a deterministic equivalent that stratifies the one-row participant
table by diagnosis, then map assignments to windows; do not split windows
to construct grouped folds.

## 7. Evaluation conditions

Run each condition separately for both windowing schemes.

### A. Random segment-level split — leakage demonstration

For each seed 2026, 2027, 2028, 2029, and 2030, randomly split windows
within each participant into 80% training and 20% test windows. Ensure each
participant contributes windows to both sets. This deliberately allows the
model to see other windows from a test participant during training.

Aggregate each participant's test-window positive-class probabilities by
arithmetic mean and classify at a fixed threshold of 0.5. Report metrics for
each seed. Label these scores as a leakage-prone demonstration, not
performance on unseen participants.

### B. Subject-independent grouped validation — primary evaluation

Use the participant-level five-fold assignments from Section 6. All
windows from a participant remain in one fold. Fit the model and
training-only scaler on the training participants. Generate out-of-fold
probabilities for every held-out participant.

Aggregate each participant's held-out window positive-class probabilities by
arithmetic mean and classify at a fixed threshold of 0.5. Do not use held-out
predictions to select features, settings, folds, or thresholds.

## 8. Age-and-sex-only baseline

Use one row per participant and the observed-label grouped folds from
Section 6.

- Verify the actual participant metadata column name for recorded sex and
  its category values in the selected version's `participants.tsv` and
  `participants.json` before coding. Use those verified values; do not
  assume a column name or categories.
- Encode the verified sex categories with one-hot encoding in a training
  pipeline. Keep the verified category order fixed. Treat an unrecognized
  category as a metadata integrity issue, not as a value to silently map.
- Treat age as numeric and standardize it with `StandardScaler` fitted on
  the training participants in each fold.
- Use the same L2 logistic-regression settings as the EEG model.

If any included participant has missing age or recorded sex, stop the
baseline analysis and report the participant IDs and missing fields. Do not
impute or silently exclude them. Resume only after the team documents a
baseline decision. This does not authorize changing the EEG cohort.

## 9. Participant-level fake-label negative control

Run 100 permutations using seeds 3000 through 3099. In each permutation,
shuffle the diagnosis labels across participants while preserving the
observed AD/HC label counts. Assign each participant's shuffled label to all
of their windows.

For each permutation, construct new five-fold participant-level assignments
using `StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)` on the
one-row participant table stratified by that permutation's shuffled labels.
Map these permutation-specific assignments to the windows. Do not reuse
folds stratified on the observed diagnosis labels for grouped fake-label
evaluation.

Run the same grouped and segment-level evaluation conditions, feature
pipeline, classifier, and aggregation procedure as for the observed labels.
For the segment-level condition, use the fixed seeds in Section 7A and
shuffle windows within each participant. Do not choose or modify the model
based on permutation results.

Report fake-label score distributions and the fraction of permutations
with grouped balanced accuracy at least as high as the observed-label
grouped balanced accuracy. Treat these as a negative control, not as proof
that the model has or lacks a neural biomarker.

## 10. Metrics, uncertainty, and integrity checks

Primary metric: participant-level balanced accuracy.

Also report participant-level sensitivity, specificity, ROC-AUC where
defined, and confusion matrices. For grouped validation, report pooled
out-of-fold metrics. For segment-level splitting, report the five
seed-specific metrics and their distribution.

For each set of participant-level predictions, calculate 95% intervals by
stratified participant bootstrap: resample participants within AD and HC,
using seed 2026 and 2,000 replicates. For fake-label controls, report the
permutation distribution. Explain that uncertainty is conditional on this
dataset and protocol and does not provide external validation.

Before interpretation, verify:

- Every included participant has exactly K windows per condition, with
  K >= 5.
- Participant fold assignments were made before mapping to windows.
- Each fake-label permutation has folds stratified on its own shuffled
  participant labels.
- No participant crosses grouped train/test folds.
- Every participant receives a participant-level prediction.
- MMSE and participant ID are absent from model features.
- Scaling is fitted only on training data.
- Labels, file integrity, and cohort counts match verified metadata.
- Software versions, seeds, window selections, and exclusions are recorded.

Report negative, inconclusive, and failed analyses. Do not fabricate results
or describe performance as clinical diagnostic accuracy.

## 11. Limitations, ethics, and deadline scope

The binary cohort is small and comes from one clinical dataset. Age, sex,
medication, recording, and other differences may confound classification.
AD and HC differ in MMSE, which is excluded as a predictor. Segment-level
splitting intentionally permits participant overlap. There is no independent
external validation cohort. Selecting equal numbers of windows uses a
centered block from each participant's longest usable run and therefore does
not use the entire recording for every participant.

This work analyzes an existing public dataset. It does not recruit
participants or provide medical advice. Disclose AI assistance in the final
submission.

Priority before the December 26 deadline:

1. Verify version, metadata, files, companion files, channels, units,
   sampling rate, and usable recordings.
2. Determine and record K and deterministic window selections; stop if
   K < 5.
3. Complete the fixed Welch feature pipeline.
4. Run grouped evaluation and participant-level metrics.
5. Run the segment leakage comparison, age/sex baseline, and fake-label
   control.
6. Prepare figures, methods, limitations, references, and demo.

Do not add specparam, FTD, additional classifiers, or dashboard features
until the complete Tier 1 protocol runs reproducibly.

## References

- Dataset and derivatives: OpenNeuro ds004504 v1.0.8,
  https://openneuro.org/datasets/ds004504/versions/1.0.8
- EEG segment versus subject holdout: Brookshire et al. (2024),
  https://doi.org/10.3389/fnins.2024.1373515
- MNE EEGLAB reader and `.fdt` behavior,
  https://mne.tools/stable/generated/mne.io.read_raw_eeglab.html
- scikit-learn `StratifiedKFold`,
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html

## Status

Protocol approved for implementation planning. No dataset downloaded and no
experimental results generated.

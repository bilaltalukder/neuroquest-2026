# Honest Brainwaves — Analysis Plan

## 1. Research Objective

Investigate how EEG classification performance changes
when evaluation uses subject-independent validation
instead of random segment-level splitting.

Explore whether periodic and aperiodic EEG features
provide different information for distinguishing
diagnostic groups.

This is a methodological research prototype, not a
clinical diagnostic tool.

## 2. Primary Research Question

How does classification performance differ between
random segment-level splitting and subject-independent
evaluation on OpenNeuro ds004504?

## 3. Secondary Research Question

How do periodic and aperiodic spectral features compare
when classifying Alzheimer's disease and healthy controls?

## 4. Dataset

- Dataset: OpenNeuro ds004504
- Planned version: v1.0.2 (confirm before analysis)
- Reported participants: 88
- Alzheimer's disease: 36
- Frontotemporal dementia: 23
- Healthy controls: 29
- Sampling rate: 500 Hz
- Channels: 19

Record the exact version and files used.

## 5. Experimental Design

### Experiment A — Validation Leakage

Compare:

1. Random segment-level splitting.
2. Subject-independent splitting.

The subject-independent evaluation is the primary
scientifically valid evaluation.

Ensure that no participant appears in both training
and test sets in the subject-independent experiment.

Use identical preprocessing and feature extraction
where possible.

### Experiment B — Feature Comparison

Compare:

1. Conventional EEG band-power features.
2. Periodic spectral features.
3. Aperiodic spectral features.
4. Combined periodic and aperiodic features.

Start with Alzheimer's disease versus healthy controls.

Treat other diagnostic comparisons as optional extensions.

## 6. Evaluation

Report:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1 score
- ROC-AUC where appropriate
- Confusion matrices
- Confidence intervals

Use subject-independent cross-validation for
primary performance estimates.

Do not report results until experiments have run.

## 7. Data Leakage Prevention

- Keep participants grouped during primary validation.
- Fit scaling and feature-selection steps on training
  data only.
- Keep test data out of model tuning.
- Do not use MMSE scores as model inputs.
- Document preprocessing and segmentation decisions.

## 8. Scientific Integrity

- Do not fabricate results.
- Report negative and inconclusive findings.
- Distinguish hypotheses from established findings.
- Document limitations and uncertainty.
- Do not claim clinical diagnostic capability.
- Record software versions and random seeds.

## 9. Limitations

- Small sample size.
- Single clinical dataset.
- Potential age and medication confounders.
- No independent external validation cohort.
- Results may depend on preprocessing choices.

## 10. Planned Deliverable

An interactive application containing:

- EEG spectral explorer.
- Validation-method comparison.
- Feature comparison dashboard.
- Model performance visualizations.
- Scientific limitations and methodology.

## 11. Scope Control

Priority:
1. Load and inspect dataset.
2. Establish reproducible preprocessing.
3. Implement subject-independent evaluation.
4. Implement the segment-level comparison.
5. Build a working demonstration.

Stretch goals:
- Periodic/aperiodic decomposition.
- Scalp topography.
- Additional diagnostic comparisons.

Do not sacrifice valid evaluation for extra features.

## Status

Pre-analysis protocol drafted.
No experimental results generated yet.

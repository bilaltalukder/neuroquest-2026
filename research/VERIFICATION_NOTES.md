# Independent Research Verification

## Leading Concept
Honest Brainwaves

## Dataset
OpenNeuro ds004504

- 88 participants
- 36 Alzheimer's disease
- 23 frontotemporal dementia
- 29 healthy controls
- 19 EEG scalp electrodes
- 500 Hz sampling rate
- Eyes-closed resting-state recordings
- Preprocessed/denoised derivatives available

## Scientific Foundations

### Data Leakage
Brookshire et al. (2024)
DOI: 10.3389/fnins.2024.1373515

EEG segments from the same participant must not
be split across training and testing sets.

### Periodic and Aperiodic Features
Donoghue et al. (2020)
DOI: 10.1038/s41593-020-00744-x

Kopcanova et al. (2024)
DOI: 10.1016/j.nbd.2023.106380

Periodic and aperiodic components should be
analyzed separately.

## Important Risks

1. Only 88 participants.
2. Data originates from one clinical setting.
3. MMSE scores strongly separate controls and patients.
4. Existing research already uses this dataset.
5. Results must not be presented as clinical diagnostic performance.

## Outstanding Questions

- Confirm exact dataset version and license.
- Inspect available preprocessed files.
- Verify metadata and potential confounders.
- Check existing work for overlap with our proposed contribution.
- Finalize a reproducible analysis protocol.

## Status
Preliminary verification completed.
Project selection not yet finalized.

"""Locked analysis constants. Keep these aligned with research/ANALYSIS_PLAN.md."""

from __future__ import annotations

EXPECTED_IDS = tuple(f"sub-{n:03d}" for n in range(1, 66))
EXPECTED_GROUPS = {"A": 1, "C": 0}  # AD is positive; HC is negative.
CANONICAL_CHANNELS = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
    "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)
FS = 500.0
WINDOW_SECONDS = 4.0
WINDOW_SAMPLES = 2000
WINDOW_STEPS = {"nonoverlap": 2000, "overlap_50": 1000}
WELCH_NPERSEG = 1000
WELCH_NOVERLAP = 500
BANDS = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("low_gamma", 30.0, 45.0),
)
OBSERVED_GROUP_SEED = 2026
SEGMENT_SEEDS = (2026, 2027, 2028, 2029, 2030)
FAKE_LABEL_SEEDS = tuple(range(3000, 3100))
BOOTSTRAP_SEED = 2026
BOOTSTRAP_REPLICATES = 2000
CLASSIFIER_C = 1.0
CLASSIFIER_MAX_ITER = 1000
PREDICTION_THRESHOLD = 0.5

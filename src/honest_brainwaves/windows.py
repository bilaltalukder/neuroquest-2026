"""Deterministic validity checks and window selection."""

from __future__ import annotations

import numpy as np


def valid_window_mask(
    sample_is_finite: np.ndarray,
    window_samples: int,
    step_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate starts and whether every sample in each is finite."""
    sample_is_finite = np.asarray(sample_is_finite, dtype=bool)
    if sample_is_finite.ndim != 1:
        raise ValueError("sample_is_finite must be one-dimensional")
    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("window and step lengths must be positive")
    if sample_is_finite.size < window_samples:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    starts = np.arange(0, sample_is_finite.size - window_samples + 1, step_samples)
    bad_prefix = np.concatenate(([0], np.cumsum(~sample_is_finite, dtype=np.int64)))
    valid = (bad_prefix[starts + window_samples] - bad_prefix[starts]) == 0
    return starts.astype(np.int64), valid


def true_runs(mask: np.ndarray) -> list[np.ndarray]:
    """Return contiguous true spans as index arrays, preserving their order."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [np.arange(start, stop, dtype=np.int64) for start, stop in zip(starts, stops)]


def longest_valid_window_run(starts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return first longest sequence of adjacent valid windows."""
    starts = np.asarray(starts, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    if starts.shape != valid.shape:
        raise ValueError("starts and valid must have equal shape")
    runs = true_runs(valid)
    if not runs:
        return np.empty(0, dtype=np.int64)
    # max() is stable: ties retain the first run in time.
    run_indices = max(runs, key=len)
    return starts[run_indices]


def centered_window_starts(starts: np.ndarray, k: int) -> np.ndarray:
    """Choose a centered contiguous block from a valid window-start run."""
    starts = np.asarray(starts, dtype=np.int64)
    if k < 1:
        raise ValueError("K must be positive")
    if starts.size < k:
        raise ValueError(f"valid run has {starts.size} windows, fewer than K={k}")
    offset = (starts.size - k) // 2
    selected = starts[offset : offset + k]
    if selected.size != k:
        raise AssertionError("centered selection returned the wrong number of windows")
    return selected

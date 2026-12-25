"""Fixed Welch log10 absolute band-power features."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .protocol import BANDS, WELCH_NOVERLAP, WELCH_NPERSEG


def extract_bandpower_features(windows: np.ndarray, sfreq: float) -> np.ndarray:
    """Compute 5 log10 band powers per channel for (windows, channels, samples)."""
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 3:
        raise ValueError("windows must have shape (windows, channels, samples)")
    if windows.shape[0] == 0 or windows.shape[1] == 0:
        raise ValueError("windows and channels must be non-empty")
    if windows.shape[-1] < WELCH_NPERSEG:
        raise ValueError("each window must contain at least 1000 samples")
    if not np.isfinite(windows).all():
        raise ValueError("non-finite EEG values reached feature extraction")
    freqs, psd = welch(
        windows,
        fs=sfreq,
        window="hann",
        nperseg=WELCH_NPERSEG,
        noverlap=WELCH_NOVERLAP,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        axis=-1,
        average="mean",
    )
    band_powers = []
    for _, low, high in BANDS:
        mask = (freqs >= low) & (freqs <= high)
        if np.count_nonzero(mask) < 2:
            raise ValueError(f"insufficient Welch bins for {low}-{high} Hz band")
        band_powers.append(np.trapezoid(psd[..., mask], x=freqs[mask], axis=-1))
    # Result ordering is canonical channel order, then the five protocol bands.
    power = np.stack(band_powers, axis=-1)
    if np.any(power <= 0) or not np.isfinite(power).all():
        raise ValueError("band power is non-positive or non-finite; no floor was applied")
    result = np.log10(power).reshape(windows.shape[0], -1)
    if result.shape[1] != windows.shape[1] * len(BANDS):
        raise AssertionError("unexpected band-power feature count")
    return result

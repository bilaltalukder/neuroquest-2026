"""Dataset validation, manifest construction, and deterministic feature preparation."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from mne.io.constants import FIFF

from .features import extract_bandpower_features
from .protocol import (
    BANDS,
    CANONICAL_CHANNELS,
    EXPECTED_GROUPS,
    EXPECTED_IDS,
    FS,
    WINDOW_SAMPLES,
    WINDOW_STEPS,
)
from .windows import centered_window_starts, longest_valid_window_run, valid_window_mask


class IntegrityError(RuntimeError):
    """Raised when required dataset integrity checks fail."""


@dataclass
class PreparedData:
    participants: pd.DataFrame
    features: pd.DataFrame
    data_manifest: pd.DataFrame
    window_manifest: pd.DataFrame
    k: int
    warnings: list[str]
    version: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_metadata(root: Path) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    tsv_path = root / "participants.tsv"
    schema_path = root / "participants.json"
    errors: list[str] = []
    if not tsv_path.is_file():
        errors.append(f"Missing metadata file: {tsv_path.as_posix()}")
    if not schema_path.is_file():
        errors.append(f"Missing metadata schema: {schema_path.as_posix()}")
    if errors:
        raise IntegrityError("\n".join(errors))
    participants = pd.read_csv(tsv_path, sep="\t", dtype={"participant_id": str})
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    required_columns = {"participant_id", "Age", "Gender", "Group"}
    absent = sorted(required_columns - set(participants.columns))
    if absent:
        errors.append(f"participants.tsv missing columns: {absent}")
    if participants["participant_id"].duplicated().any():
        errors.append("participants.tsv contains duplicate participant IDs")
    indexed = participants.set_index("participant_id", drop=False)
    missing_ids = [pid for pid in EXPECTED_IDS if pid not in indexed.index]
    if missing_ids:
        errors.append(f"participants.tsv missing required IDs: {missing_ids}")
    focus = indexed.reindex(EXPECTED_IDS).copy()
    for col in ("Age", "Gender", "Group"):
        if col in focus:
            missing = focus.index[focus[col].isna() | focus[col].astype(str).str.strip().eq("")].tolist()
            if missing:
                errors.append(f"Required metadata {col} missing for: {missing}")
    if "Age" in focus:
        numeric_age = pd.to_numeric(focus["Age"], errors="coerce")
        invalid = focus.index[numeric_age.isna()].tolist()
        if invalid:
            errors.append(f"Age is not numeric for: {invalid}")
        focus["Age"] = numeric_age.astype(float)
    if "Group" in focus:
        counts = focus["Group"].value_counts().to_dict()
        expected_counts = {"A": 36, "C": 29}
        if counts != expected_counts:
            errors.append(f"AD/HC group counts differ from protocol: {counts}")
        extra_groups = sorted(set(focus["Group"].dropna()) - set(EXPECTED_GROUPS))
        if extra_groups:
            errors.append(f"Unexpected groups in required cohort: {extra_groups}")
    gender_schema = schema.get("Gender", {})
    gender_levels = gender_schema.get("Levels", {})
    if not gender_levels:
        errors.append("participants.json does not define Gender.Levels")
    observed_gender = set(focus["Gender"].dropna().astype(str)) if "Gender" in focus else set()
    if observed_gender != set(gender_levels):
        errors.append(
            f"Observed Gender categories {sorted(observed_gender)} do not match "
            f"participants.json categories {sorted(gender_levels)}"
        )
    if errors:
        raise IntegrityError("\n".join(errors))
    focus["label"] = focus["Group"].map(EXPECTED_GROUPS).astype(int)
    focus["Age"] = focus["Age"].astype(float)
    return focus.reset_index(drop=True), schema, []


def _version(root: Path) -> str:
    description_path = root / "dataset_description.json"
    changes_path = root / "CHANGES"
    if not description_path.is_file() or not changes_path.is_file():
        raise IntegrityError("Cannot verify dataset snapshot: dataset_description.json or CHANGES missing")
    description = json.loads(description_path.read_text(encoding="utf-8-sig"))
    doi = description.get("DatasetDOI", "")
    changes = changes_path.read_text(encoding="utf-8-sig")
    if "ds004504.v1.0.8" not in doi or not changes.lstrip().startswith("1.0.8"):
        raise IntegrityError(f"Dataset snapshot is not verified as v1.0.8 (DOI={doi!r})")
    return "1.0.8"


def _longest_runs(data: np.ndarray) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], bool]:
    sample_finite = np.isfinite(data).all(axis=0)
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for condition, step in WINDOW_STEPS.items():
        starts, valid = valid_window_mask(sample_finite, WINDOW_SAMPLES, step)
        longest = longest_valid_window_run(starts, valid)
        results[condition] = (starts, valid, longest)
    return results, bool(sample_finite.all())


def _load_one(path: Path) -> tuple[mne.io.BaseRaw, np.ndarray]:
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    actual_names = list(raw.ch_names)
    if len(actual_names) != 19 or set(actual_names) != set(CANONICAL_CHANNELS):
        raw.close()
        raise IntegrityError(f"Expected 19 protocol channels; found {actual_names}")
    if raw.info["sfreq"] != FS:
        raw.close()
        raise IntegrityError(f"Expected {FS:g} Hz; found {raw.info['sfreq']:g} Hz")
    if not all(kind == "eeg" for kind in raw.get_channel_types()):
        raw.close()
        raise IntegrityError(f"One or more channels are not EEG: {raw.get_channel_types()}")
    unit_pairs = {(int(channel["unit"]), int(channel["unit_mul"])) for channel in raw.info["chs"]}
    expected_unit = (int(FIFF.FIFF_UNIT_V), 0)
    if unit_pairs != {expected_unit}:
        raw.close()
        raise IntegrityError(f"MNE channel units are inconsistent or not volts: {unit_pairs}")
    # Explicit protocol order; no channels are substituted or interpolated.
    data = raw.get_data(picks=list(CANONICAL_CHANNELS))
    return raw, data


def _window_tensor(data: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack([data[:, int(start) : int(start) + WINDOW_SAMPLES] for start in starts], axis=0)


def prepare_dataset(data_dir: str | Path) -> PreparedData:
    """Validate all 65 derivative recordings, then prepare fixed windows/features."""
    root = Path(data_dir)
    if not root.is_dir():
        raise IntegrityError(f"Dataset directory not found: {root}")
    version = _version(root)
    participants, schema, _ = _load_metadata(root)
    derivatives = root / "derivatives"
    if not derivatives.is_dir():
        raise IntegrityError(f"Missing derivatives directory: {derivatives}")
    errors: list[str] = []
    warnings: list[str] = []
    integrity: dict[str, dict[str, Any]] = {}
    k_candidates: list[int] = []

    # Pass 1: load each participant individually, verify signal integrity, and count valid runs.
    for pid in EXPECTED_IDS:
        eeg_dir = derivatives / pid / "eeg"
        path = eeg_dir / f"{pid}_task-eyesclosed_eeg.set"
        if not path.is_file():
            errors.append(f"Missing required derivative: {path.as_posix()}")
            continue
        fdt_path = path.with_suffix(".fdt")
        sidecar_json = eeg_dir / f"{pid}_task-eyesclosed_eeg.json"
        channels_tsv = eeg_dir / f"{pid}_task-eyesclosed_channels.tsv"
        try:
            raw, data = _load_one(path)
            finite = bool(np.isfinite(data).all())
            if not finite:
                errors.append(f"Non-finite values in {path.as_posix()}")
            runs, _ = _longest_runs(data)
            duration = raw.n_times / float(raw.info["sfreq"])
            candidate_counts = {name: int(valid.sum()) for name, (_, valid, _) in runs.items()}
            longest_counts = {name: int(longest.size) for name, (_, _, longest) in runs.items()}
            k_candidates.extend(longest_counts.values())
            integrity[pid] = {
                "participant_id": pid,
                "group": participants.set_index("participant_id").loc[pid, "Group"],
                "set_path": path.as_posix(),
                "set_bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "fdt_companion_present": fdt_path.is_file(),
                "data_storage": "external_fdt" if fdt_path.is_file() else "embedded_set",
                "eeg_json_sidecar_present": sidecar_json.is_file(),
                "channels_tsv_sidecar_present": channels_tsv.is_file(),
                "loaded_with_mne": True,
                "finite_values": finite,
                "n_channels": len(raw.ch_names),
                "channel_names_in_file_order": ",".join(raw.ch_names),
                "canonical_channel_order": ",".join(CANONICAL_CHANNELS),
                "channel_order_reindexed": raw.ch_names != list(CANONICAL_CHANNELS),
                "sfreq_hz": float(raw.info["sfreq"]),
                "mne_units": "V",
                "mne_original_units": str(getattr(raw, "_orig_units", {})),
                "duration_seconds": duration,
                "n_samples": int(raw.n_times),
                "nonoverlap_valid_windows": candidate_counts["nonoverlap"],
                "nonoverlap_longest_valid_run": longest_counts["nonoverlap"],
                "overlap_50_valid_windows": candidate_counts["overlap_50"],
                "overlap_50_longest_valid_run": longest_counts["overlap_50"],
            }
            raw.close()
            del data
        except Exception as exc:
            errors.append(f"{pid} ({path.as_posix()}): {type(exc).__name__}: {exc}")

    if len(integrity) != len(EXPECTED_IDS):
        errors.append(f"Loaded {len(integrity)}/65 required files")
    if errors:
        raise IntegrityError("Dataset integrity checks failed:\n- " + "\n- ".join(errors))
    missing_eeg_json = [pid for pid, record in integrity.items() if not record["eeg_json_sidecar_present"]]
    missing_channels_tsv = [pid for pid, record in integrity.items() if not record["channels_tsv_sidecar_present"]]
    if missing_eeg_json or missing_channels_tsv:
        warnings.append(
            "Derivative sidecars absent: "
            f"*_task-eyesclosed_eeg.json for {len(missing_eeg_json)}/65 participants and "
            f"*_task-eyesclosed_channels.tsv for {len(missing_channels_tsv)}/65 participants. "
            "Original source-unit provenance is unavailable. MNE consistently reports SI volts; "
            "no unit conversion was applied."
        )
    k = min(k_candidates)
    if k < 5:
        raise IntegrityError(f"Protocol stop: common K={k} is below the required minimum of 5")

    # Pass 2: process one participant at a time and retain only the compact feature table.
    feature_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    group_by_id = participants.set_index("participant_id")["Group"].to_dict()
    label_by_id = participants.set_index("participant_id")["label"].to_dict()
    for pid in EXPECTED_IDS:
        path = derivatives / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set"
        raw, data = _load_one(path)
        runs, finite = _longest_runs(data)
        if not finite:
            raw.close()
            raise IntegrityError(f"Signal changed or became non-finite on second load: {path.as_posix()}")
        for condition in WINDOW_STEPS:
            longest = runs[condition][2]
            selected_starts = centered_window_starts(longest, k)
            windows = _window_tensor(data, selected_starts)
            features = extract_bandpower_features(windows, float(raw.info["sfreq"]))
            for window_index, (start, vector) in enumerate(zip(selected_starts, features)):
                window_rows.append({
                    "participant_id": pid,
                    "condition": condition,
                    "window_index": window_index,
                    "start_sample": int(start),
                    "end_sample_exclusive": int(start + WINDOW_SAMPLES),
                    "start_seconds": float(start / FS),
                })
                row = {
                    "participant_id": pid,
                    "Group": group_by_id[pid],
                    "label": int(label_by_id[pid]),
                    "condition": condition,
                    "window_index": window_index,
                    "start_sample": int(start),
                }
                column_index = 0
                for channel in CANONICAL_CHANNELS:
                    for band, _, _ in BANDS:
                        row[f"{channel}_{band}_log10_power"] = float(vector[column_index])
                        column_index += 1
                feature_rows.append(row)
        raw.close()
        del data

    data_manifest = pd.DataFrame([integrity[pid] for pid in EXPECTED_IDS])
    window_manifest = pd.DataFrame(window_rows)
    feature_frame = pd.DataFrame(feature_rows)
    if len(window_manifest) != len(EXPECTED_IDS) * 2 * k:
        raise AssertionError("window manifest does not contain exactly K windows per participant/condition")
    if len(feature_frame) != len(window_manifest):
        raise AssertionError("feature and window manifests have different row counts")
    return PreparedData(participants, feature_frame, data_manifest, window_manifest, k, warnings, version)

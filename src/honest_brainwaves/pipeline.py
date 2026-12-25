"""End-to-end execution of the locked Honest Brainwaves protocol."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import mne
import matplotlib

from .data import IntegrityError, prepare_dataset
from .evaluation import (
    baseline_predictions,
    fake_participant_labels,
    grouped_predictions,
    make_participant_folds,
    metric_record,
    prediction_frame,
    segment_predictions,
)
from .protocol import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CLASSIFIER_C,
    CLASSIFIER_MAX_ITER,
    EXPECTED_IDS,
    FAKE_LABEL_SEEDS,
    OBSERVED_GROUP_SEED,
    SEGMENT_SEEDS,
)
from .reporting import write_plots, write_report, write_run_metadata


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "mne": mne.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _append_predictions(
    destination: list[pd.DataFrame],
    labels_by_id: dict[str, int],
    probabilities: dict[str, float],
    *,
    model: str,
    condition: str,
    evaluation: str,
    seed: int | None,
    permutation_seed: int | None = None,
) -> None:
    frame = prediction_frame(labels_by_id, probabilities)
    frame["model"] = model
    frame["condition"] = condition
    frame["evaluation"] = evaluation
    frame["seed"] = seed
    frame["permutation_seed"] = permutation_seed
    destination.append(frame)


def _with_meta(
    metrics: dict[str, float | int],
    *, model: str, condition: str, evaluation: str,
    seed: int | None, permutation_seed: int | None = None,
) -> dict[str, Any]:
    return {
        "model": model,
        "condition": condition,
        "evaluation": evaluation,
        "seed": seed,
        "permutation_seed": permutation_seed,
        **metrics,
    }


def run_analysis(data_dir: str | Path, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise IntegrityError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Validating dataset and preparing fixed windows/features...", flush=True)
    prepared = prepare_dataset(data_dir)
    if sklearn.__version__.startswith("1.10"):
        prepared.warnings.append(
            "scikit-learn 1.10 deprecates LogisticRegression C and solver='liblinear'. "
            "The locked C=1.0 and liblinear settings remain supported here; l1_ratio=0.0 "
            "specifies the protocol's L2 penalty. Future scikit-learn versions may remove these APIs."
        )
    prepared.data_manifest.to_csv(output_dir / "data_manifest.csv", index=False)
    prepared.window_manifest.to_csv(output_dir / "window_manifest.csv", index=False)
    prepared.features.to_csv(output_dir / "window_features.csv", index=False)

    participants = prepared.participants
    participant_ids = participants["participant_id"].astype(str).tolist()
    observed_labels = participants["label"].astype(int).to_numpy()
    observed_label_map = dict(zip(participant_ids, observed_labels.tolist()))
    observed_folds = make_participant_folds(participant_ids, observed_labels, OBSERVED_GROUP_SEED)
    observed_metrics: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    observed_predictions: dict[tuple[str, str], dict[str, float]] = {}

    print("[2/5] Running observed-label grouped and segment evaluations...", flush=True)
    for condition in ("nonoverlap", "overlap_50"):
        frame = prepared.features.loc[prepared.features["condition"] == condition].reset_index(drop=True)
        probabilities = grouped_predictions(frame, observed_label_map, observed_folds)
        observed_predictions[(condition, "grouped")] = probabilities
        observed_metrics.append(_with_meta(
            metric_record(observed_label_map, probabilities),
            model="EEG", condition=condition, evaluation="grouped", seed=OBSERVED_GROUP_SEED,
        ))
        _append_predictions(prediction_frames, observed_label_map, probabilities,
                            model="EEG", condition=condition, evaluation="grouped", seed=OBSERVED_GROUP_SEED)
        for seed in SEGMENT_SEEDS:
            probabilities = segment_predictions(frame, observed_label_map, seed)
            observed_predictions[(condition, f"segment_{seed}")] = probabilities
            observed_metrics.append(_with_meta(
                metric_record(observed_label_map, probabilities),
                model="EEG", condition=condition, evaluation="segment", seed=seed,
            ))
            _append_predictions(prediction_frames, observed_label_map, probabilities,
                                model="EEG", condition=condition, evaluation="segment", seed=seed)

    print("[3/5] Running age/Gender baseline...", flush=True)
    schema_gender = prepared.participants.attrs.get("gender_categories")
    if not schema_gender:
        # Metadata order is the order declared in participants.json, verified in prepare_dataset.
        schema = json.loads((Path(data_dir) / "participants.json").read_text(encoding="utf-8-sig"))
        schema_gender = list(schema["Gender"]["Levels"].keys())
    baseline = baseline_predictions(participants, observed_folds, schema_gender)
    observed_predictions[("participant", "baseline")] = baseline
    observed_metrics.append(_with_meta(
        metric_record(observed_label_map, baseline),
        model="age_gender", condition="participant", evaluation="grouped", seed=OBSERVED_GROUP_SEED,
    ))
    _append_predictions(prediction_frames, observed_label_map, baseline,
                        model="age_gender", condition="participant", evaluation="grouped", seed=OBSERVED_GROUP_SEED)

    print("[4/5] Running 100 participant-level fake-label permutations...", flush=True)
    fake_metric_rows: list[dict[str, Any]] = []
    fake_segment_means: dict[tuple[int, str], list[float]] = {}
    original_group_ba = {
        condition: next(row["balanced_accuracy"] for row in observed_metrics
                        if row["model"] == "EEG" and row["condition"] == condition and row["evaluation"] == "grouped")
        for condition in ("nonoverlap", "overlap_50")
    }
    for permutation_seed in FAKE_LABEL_SEEDS:
        fake_values = fake_participant_labels(observed_labels, permutation_seed)
        fake_label_map = dict(zip(participant_ids, fake_values.tolist()))
        # Rebuild each permutation's grouped folds from its own shuffled participant labels.
        fake_folds = make_participant_folds(participant_ids, fake_values, OBSERVED_GROUP_SEED)
        for condition in ("nonoverlap", "overlap_50"):
            frame = prepared.features.loc[prepared.features["condition"] == condition].reset_index(drop=True)
            grouped = grouped_predictions(frame, fake_label_map, fake_folds)
            grouped_record = _with_meta(
                metric_record(fake_label_map, grouped, include_bootstrap=False),
                model="EEG_fake", condition=condition, evaluation="grouped",
                seed=OBSERVED_GROUP_SEED, permutation_seed=permutation_seed,
            )
            grouped_record["at_least_observed_grouped"] = grouped_record["balanced_accuracy"] >= original_group_ba[condition]
            fake_metric_rows.append(grouped_record)
            _append_predictions(prediction_frames, fake_label_map, grouped,
                                model="EEG_fake", condition=condition, evaluation="grouped",
                                seed=OBSERVED_GROUP_SEED, permutation_seed=permutation_seed)
            segment_scores: list[float] = []
            for seed in SEGMENT_SEEDS:
                probabilities = segment_predictions(frame, fake_label_map, seed)
                record = _with_meta(
                    metric_record(fake_label_map, probabilities, include_bootstrap=False),
                    model="EEG_fake", condition=condition, evaluation="segment_seed",
                    seed=seed, permutation_seed=permutation_seed,
                )
                fake_metric_rows.append(record)
                segment_scores.append(float(record["balanced_accuracy"]))
                _append_predictions(prediction_frames, fake_label_map, probabilities,
                                    model="EEG_fake", condition=condition, evaluation="segment",
                                    seed=seed, permutation_seed=permutation_seed)
            fake_segment_means[(permutation_seed, condition)] = segment_scores
        if (permutation_seed - FAKE_LABEL_SEEDS[0] + 1) % 10 == 0:
            print(f"  completed {permutation_seed - FAKE_LABEL_SEEDS[0] + 1}/100 permutations", flush=True)

    for permutation_seed in FAKE_LABEL_SEEDS:
        for condition in ("nonoverlap", "overlap_50"):
            scores = fake_segment_means[(permutation_seed, condition)]
            fake_metric_rows.append({
                "model": "EEG_fake", "condition": condition, "evaluation": "segment_mean",
                "seed": None, "permutation_seed": permutation_seed,
                "balanced_accuracy": float(np.mean(scores)),
                "segment_seed_min": float(np.min(scores)),
                "segment_seed_max": float(np.max(scores)),
                "n_participants": len(participant_ids),
            })

    observed_frame = pd.DataFrame(observed_metrics)
    fake_frame = pd.DataFrame(fake_metric_rows)
    predictions_frame = pd.concat(prediction_frames, ignore_index=True)
    observed_frame.to_csv(output_dir / "observed_metrics.csv", index=False)
    fake_frame.to_csv(output_dir / "fake_label_metrics.csv", index=False)
    predictions_frame.to_csv(output_dir / "participant_predictions.csv", index=False)

    package_versions = _versions()
    run_metadata = {
        "dataset": "OpenNeuro ds004504",
        "dataset_version": prepared.version,
        "cohort": {"n": len(participant_ids), "AD": int((participants.Group == "A").sum()), "HC": int((participants.Group == "C").sum())},
        "K": prepared.k,
        "windowing": {"nonoverlap_step_samples": 2000, "overlap_50_step_samples": 1000, "window_samples": 2000},
        "features": {"method": "Welch log10 absolute band power", "n_features": 95, "bands_hz": {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30], "low_gamma": [30, 45]}, "welch_nperseg": 1000, "welch_noverlap": 500},
        "classifier": {"name": "LogisticRegression", "penalty": "l2", "C": CLASSIFIER_C, "class_weight": "balanced", "solver": "liblinear", "max_iter": CLASSIFIER_MAX_ITER},
        "seeds": {"grouped_folds": OBSERVED_GROUP_SEED, "segment": list(SEGMENT_SEEDS), "fake_label_permutations": list(FAKE_LABEL_SEEDS), "bootstrap": BOOTSTRAP_SEED},
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "package_versions": package_versions,
        "warnings": prepared.warnings,
        "excluded_participants": [],
    }
    write_run_metadata(output_dir / "run_metadata.json", run_metadata)
    plots = write_plots(output_dir, observed_frame, predictions_frame, fake_frame)
    write_report(output_dir, prepared.version, prepared.k, participants,
                 observed_frame, fake_frame, prepared.warnings, package_versions, plots)
    print("[5/5] Analysis complete.", flush=True)
    return output_dir

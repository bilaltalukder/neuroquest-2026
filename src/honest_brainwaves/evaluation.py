"""Participant-level model evaluation and fixed negative controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .protocol import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CLASSIFIER_C,
    CLASSIFIER_MAX_ITER,
    OBSERVED_GROUP_SEED,
    PREDICTION_THRESHOLD,
)


def make_model() -> Pipeline:
    """Fixed EEG model; scaler is fit only by Pipeline.fit on training rows."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=CLASSIFIER_C,
                    l1_ratio=0.0,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=CLASSIFIER_MAX_ITER,
                ),
            ),
        ]
    )


def make_participant_folds(
    participant_ids: Sequence[str],
    labels: Sequence[int],
    seed: int = OBSERVED_GROUP_SEED,
    n_splits: int = 5,
) -> dict[str, int]:
    """Create folds from one label per participant, never from EEG windows."""
    participant_ids = np.asarray(participant_ids, dtype=object)
    labels = np.asarray(labels, dtype=int)
    if participant_ids.ndim != 1 or labels.shape != participant_ids.shape:
        raise ValueError("participant IDs and labels must be aligned one-dimensional arrays")
    if len(set(participant_ids.tolist())) != len(participant_ids):
        raise ValueError("participant-level table contains duplicate IDs")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_by_id: dict[str, int] = {}
    for fold, (_, test_index) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        for index in test_index:
            fold_by_id[str(participant_ids[index])] = fold
    if set(fold_by_id) != set(map(str, participant_ids)):
        raise AssertionError("fold assignment does not cover every participant exactly once")
    return fold_by_id


def fake_participant_labels(labels: Sequence[int], seed: int) -> np.ndarray:
    """Shuffle participant labels while preserving the exact class counts."""
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("fake-label control requires one binary label per participant")
    rng = np.random.default_rng(seed)
    return labels[rng.permutation(len(labels))]


def participant_segment_split(
    participant_ids: Sequence[str], seed: int, test_fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly split windows within every participant, forcing participant overlap."""
    participant_ids = np.asarray(participant_ids, dtype=object)
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    train_indices: list[int] = []
    test_indices: list[int] = []
    ordered_ids = list(dict.fromkeys(map(str, participant_ids.tolist())))
    for participant_index, pid in enumerate(ordered_ids):
        indices = np.flatnonzero(participant_ids == pid)
        if indices.size < 2:
            raise ValueError(f"participant {pid} has fewer than two windows")
        test_count = max(1, int(np.ceil(indices.size * test_fraction)))
        if test_count >= indices.size:
            raise ValueError(f"participant {pid} has no training windows")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), participant_index]))
        shuffled = rng.permutation(indices)
        test_indices.extend(shuffled[:test_count].tolist())
        train_indices.extend(shuffled[test_count:].tolist())
    return np.asarray(train_indices, dtype=int), np.asarray(test_indices, dtype=int)


def aggregate_participant_probabilities(
    participant_ids: Sequence[str], probabilities: Sequence[float]
) -> dict[str, float]:
    participant_ids = np.asarray(participant_ids, dtype=object)
    probabilities = np.asarray(probabilities, dtype=float)
    if participant_ids.shape != probabilities.shape or participant_ids.ndim != 1:
        raise ValueError("participant IDs and probabilities must be aligned vectors")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    frame = pd.DataFrame({"participant_id": participant_ids, "probability": probabilities})
    return frame.groupby("participant_id", sort=False)["probability"].mean().to_dict()


def participant_metrics(labels: Sequence[int], probabilities: Sequence[float]) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.shape != probabilities.shape or labels.ndim != 1:
        raise ValueError("labels and probabilities must be aligned vectors")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("participant metrics require both classes")
    predictions = (probabilities >= PREDICTION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "n_participants": int(labels.size),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "sensitivity_ad": float(sensitivity),
        "specificity_hc": float(specificity),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def stratified_bootstrap_ci(
    labels: Sequence[int],
    probabilities: Sequence[float],
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float]]:
    """Percentile CIs resampling participants within each diagnosis group."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.shape != probabilities.shape or labels.ndim != 1:
        raise ValueError("labels and probabilities must be aligned vectors")
    class_indices = [np.flatnonzero(labels == label) for label in (0, 1)]
    if any(len(indices) == 0 for indices in class_indices):
        raise ValueError("bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    metrics = {name: np.empty(n_replicates, dtype=float) for name in (
        "balanced_accuracy", "sensitivity_ad", "specificity_hc", "auroc"
    )}
    for replicate in range(n_replicates):
        sample = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True) for indices in class_indices
        ])
        replicate_metrics = participant_metrics(labels[sample], probabilities[sample])
        for name in metrics:
            metrics[name][replicate] = float(replicate_metrics[name])
    return {name: (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
            for name, values in metrics.items()}


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.endswith("_log10_power")]


def grouped_predictions(
    frame: pd.DataFrame,
    labels_by_id: Mapping[str, int],
    fold_by_id: Mapping[str, int],
) -> dict[str, float]:
    """Return one pooled out-of-fold probability per participant."""
    feature_columns = _feature_columns(frame)
    if len(feature_columns) != 95:
        raise ValueError(f"expected 95 EEG features, found {len(feature_columns)}")
    ids = frame["participant_id"].astype(str).to_numpy()
    fold_values = np.array([fold_by_id[pid] for pid in ids], dtype=int)
    probabilities: dict[str, float] = {}
    for fold in sorted(set(fold_by_id.values())):
        train_mask = fold_values != fold
        test_mask = fold_values == fold
        train_ids, test_ids = set(ids[train_mask]), set(ids[test_mask])
        if train_ids & test_ids:
            raise AssertionError("participant leakage across grouped fold")
        train_y = np.array([labels_by_id[pid] for pid in ids[train_mask]], dtype=int)
        model = make_model()
        model.fit(frame.loc[train_mask, feature_columns], train_y)
        window_prob = model.predict_proba(frame.loc[test_mask, feature_columns])[:, 1]
        part_probs = aggregate_participant_probabilities(ids[test_mask], window_prob)
        if set(part_probs) != test_ids:
            raise AssertionError("grouped test fold did not yield every participant prediction")
        probabilities.update(part_probs)
    if set(probabilities) != set(labels_by_id):
        raise AssertionError("pooled out-of-fold predictions do not cover every participant")
    return probabilities


def segment_predictions(
    frame: pd.DataFrame,
    labels_by_id: Mapping[str, int],
    seed: int,
) -> dict[str, float]:
    """Return participant means from a random within-participant window split."""
    feature_columns = _feature_columns(frame)
    if len(feature_columns) != 95:
        raise ValueError(f"expected 95 EEG features, found {len(feature_columns)}")
    ids = frame["participant_id"].astype(str).to_numpy()
    train_idx, test_idx = participant_segment_split(ids, seed)
    train_ids = set(ids[train_idx]); test_ids = set(ids[test_idx])
    if train_ids != test_ids or train_ids != set(labels_by_id):
        raise AssertionError("segment split must put every participant in both sets")
    train_y = np.array([labels_by_id[pid] for pid in ids[train_idx]], dtype=int)
    model = make_model()
    model.fit(frame.iloc[train_idx][feature_columns], train_y)
    window_prob = model.predict_proba(frame.iloc[test_idx][feature_columns])[:, 1]
    probabilities = aggregate_participant_probabilities(ids[test_idx], window_prob)
    if set(probabilities) != set(labels_by_id):
        raise AssertionError("segment test set did not yield every participant prediction")
    return probabilities


def baseline_predictions(
    participants: pd.DataFrame,
    fold_by_id: Mapping[str, int],
    gender_categories: Sequence[str],
) -> dict[str, float]:
    """Age/Gender-only grouped OOF predictions with train-fold transforms."""
    if participants[["Age", "Gender"]].isna().any().any():
        raise ValueError("age/Gender baseline has missing metadata; no imputation is permitted")
    ids = participants["participant_id"].astype(str).to_numpy()
    labels = participants["label"].to_numpy(dtype=int)
    fold_values = np.array([fold_by_id[pid] for pid in ids], dtype=int)
    model = Pipeline(
        [
            (
                "encode_scale",
                ColumnTransformer(
                    [
                        ("age", StandardScaler(), ["Age"]),
                        (
                            "Gender",
                            OneHotEncoder(categories=[list(gender_categories)], handle_unknown="error"),
                            ["Gender"],
                        ),
                    ],
                    remainder="drop",
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=CLASSIFIER_C,
                    l1_ratio=0.0,
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=CLASSIFIER_MAX_ITER,
                ),
            ),
        ]
    )
    output: dict[str, float] = {}
    for fold in sorted(set(fold_by_id.values())):
        train_mask, test_mask = fold_values != fold, fold_values == fold
        x_train = participants.loc[train_mask, ["Age", "Gender"]]
        x_test = participants.loc[test_mask, ["Age", "Gender"]]
        model.fit(x_train, labels[train_mask])
        fold_prob = model.predict_proba(x_test)[:, 1]
        output.update(dict(zip(ids[test_mask], fold_prob.astype(float))))
    if set(output) != set(ids):
        raise AssertionError("baseline did not predict every participant exactly once")
    return output


def prediction_frame(
    labels_by_id: Mapping[str, int], probabilities: Mapping[str, float]
) -> pd.DataFrame:
    if set(labels_by_id) != set(probabilities):
        raise ValueError("participant labels and predictions have different IDs")
    rows = []
    for pid in sorted(labels_by_id):
        probability = float(probabilities[pid])
        rows.append({
            "participant_id": pid,
            "label": int(labels_by_id[pid]),
            "probability_ad": probability,
            "prediction_ad": int(probability >= PREDICTION_THRESHOLD),
        })
    return pd.DataFrame(rows)


def metric_record(
    labels_by_id: Mapping[str, int],
    probabilities: Mapping[str, float],
    include_bootstrap: bool = True,
) -> dict[str, float | int]:
    ordered_ids = sorted(labels_by_id)
    labels = np.array([labels_by_id[pid] for pid in ordered_ids], dtype=int)
    probs = np.array([probabilities[pid] for pid in ordered_ids], dtype=float)
    result = participant_metrics(labels, probs)
    if include_bootstrap:
        cis = stratified_bootstrap_ci(labels, probs)
        for name, (low, high) in cis.items():
            result[f"{name}_ci95_low"] = low
            result[f"{name}_ci95_high"] = high
    return result

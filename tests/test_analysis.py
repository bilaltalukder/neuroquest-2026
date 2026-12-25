from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.honest_brainwaves.evaluation import (
    aggregate_participant_probabilities,
    baseline_predictions,
    fake_participant_labels,
    grouped_predictions,
    make_participant_folds,
    participant_metrics,
    participant_segment_split,
    stratified_bootstrap_ci,
)
from src.honest_brainwaves.features import extract_bandpower_features
from src.honest_brainwaves.protocol import BANDS, CANONICAL_CHANNELS
from src.honest_brainwaves.windows import (
    centered_window_starts,
    longest_valid_window_run,
    valid_window_mask,
)


class WindowTests(unittest.TestCase):
    def test_window_validity_and_longest_run(self) -> None:
        finite = np.ones(11, dtype=bool)
        finite[4] = False
        starts, valid = valid_window_mask(finite, window_samples=4, step_samples=2)
        self.assertEqual(starts.tolist(), [0, 2, 4, 6])
        self.assertEqual(valid.tolist(), [True, False, False, True])
        self.assertEqual(longest_valid_window_run(starts, valid).tolist(), [0])

    def test_centered_selection_is_fixed_and_centered(self) -> None:
        starts = np.arange(0, 20, 2)
        self.assertEqual(centered_window_starts(starts, 4).tolist(), [6, 8, 10, 12])
        with self.assertRaises(ValueError):
            centered_window_starts(starts[:3], 4)


class FeatureTests(unittest.TestCase):
    def test_protocol_feature_count_and_finiteness(self) -> None:
        fs = 500.0
        time = np.arange(2000) / fs
        signal = np.sin(2 * np.pi * 10 * time)
        windows = np.tile(signal, (3, len(CANONICAL_CHANNELS), 1))
        features = extract_bandpower_features(windows, fs)
        self.assertEqual(features.shape, (3, 19 * len(BANDS)))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.allclose(features[0], features[1]))


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ids = [f"sub-{index:03d}" for index in range(1, 11)]
        self.labels = np.array([0] * 5 + [1] * 5)

    def test_participant_folds_cover_each_subject_once_and_stratify(self) -> None:
        folds = make_participant_folds(self.ids, self.labels, seed=2026)
        self.assertEqual(set(folds), set(self.ids))
        self.assertEqual(set(folds.values()), set(range(5)))
        for fold in range(5):
            test = [i for i, pid in enumerate(self.ids) if folds[pid] == fold]
            self.assertEqual(len(test), 2)
            self.assertEqual(len(set(self.labels[test])), 2)

    def test_grouped_folds_are_participant_disjoint_after_mapping_to_windows(self) -> None:
        folds = make_participant_folds(self.ids, self.labels, seed=2026)
        window_ids = np.repeat(self.ids, 4)
        window_folds = np.array([folds[pid] for pid in window_ids])
        for fold in range(5):
            train_ids = set(window_ids[window_folds != fold])
            test_ids = set(window_ids[window_folds == fold])
            self.assertTrue(test_ids)
            self.assertFalse(train_ids & test_ids)
            self.assertTrue(all(folds[pid] == fold for pid in test_ids))

    def test_fake_label_folds_are_participant_disjoint(self) -> None:
        fake_labels = fake_participant_labels(self.labels, 3000)
        folds = make_participant_folds(self.ids, fake_labels, seed=2026)
        window_ids = np.repeat(self.ids, 4)
        window_folds = np.array([folds[pid] for pid in window_ids])
        for fold in range(5):
            train_ids = set(window_ids[window_folds != fold])
            test_ids = set(window_ids[window_folds == fold])
            test_labels = {int(fake_labels[self.ids.index(pid)]) for pid in test_ids}
            self.assertTrue(test_ids)
            self.assertFalse(train_ids & test_ids)
            self.assertEqual(test_labels, {0, 1})

    def test_fake_labels_are_deterministic_and_preserve_counts(self) -> None:
        a = fake_participant_labels(self.labels, 3000)
        b = fake_participant_labels(self.labels, 3000)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(np.bincount(a).tolist(), np.bincount(self.labels).tolist())

    def test_segment_split_places_each_participant_in_train_and_test(self) -> None:
        ids = np.repeat(self.ids, 10)
        train, test = participant_segment_split(ids, 2026)
        self.assertEqual(set(ids[train]), set(self.ids))
        self.assertEqual(set(ids[test]), set(self.ids))
        for pid in self.ids:
            self.assertEqual(np.sum(ids[test] == pid), 2)
        train2, test2 = participant_segment_split(ids, 2026)
        self.assertTrue(np.array_equal(train, train2))
        self.assertTrue(np.array_equal(test, test2))

    def test_grouped_prediction_uses_participant_fold_mapping(self) -> None:
        rng = np.random.default_rng(42)
        fold_map = make_participant_folds(self.ids, self.labels, seed=2026)
        rows = []
        for pid, label in zip(self.ids, self.labels):
            for window in range(4):
                features = rng.normal(0, 0.1, size=95)
                features[0] += float(label) * 2
                row = {f"f{i}_log10_power": features[i] for i in range(95)}
                row.update(participant_id=pid, window_index=window)
                rows.append(row)
        frame = pd.DataFrame(rows)
        predicted = grouped_predictions(frame, dict(zip(self.ids, self.labels)), fold_map)
        self.assertEqual(set(predicted), set(self.ids))
        self.assertTrue(np.isfinite(list(predicted.values())).all())

    def test_age_gender_baseline_returns_oof_subject_predictions(self) -> None:
        folds = make_participant_folds(self.ids, self.labels, seed=2026)
        participants = pd.DataFrame({
            "participant_id": self.ids,
            "label": self.labels,
            "Age": np.linspace(60, 79, 10),
            "Gender": ["F", "M"] * 5,
        })
        output = baseline_predictions(participants, folds, ["M", "F"])
        self.assertEqual(set(output), set(self.ids))
        self.assertTrue(np.isfinite(list(output.values())).all())

    def test_metrics_and_bootstrap(self) -> None:
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.7, 0.6, 0.9])
        metrics = participant_metrics(labels, probabilities)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["sensitivity_ad"], 1.0)
        self.assertAlmostEqual(metrics["specificity_hc"], 0.5)
        ci1 = stratified_bootstrap_ci(labels, probabilities, n_replicates=50, seed=2026)
        ci2 = stratified_bootstrap_ci(labels, probabilities, n_replicates=50, seed=2026)
        self.assertEqual(ci1, ci2)
        for low, high in ci1.values():
            self.assertLessEqual(low, high)

    def test_probability_aggregation_is_participant_level_mean(self) -> None:
        result = aggregate_participant_probabilities(
            ["sub-001", "sub-001", "sub-002"], [0.2, 0.8, 0.4]
        )
        self.assertEqual(result, {"sub-001": 0.5, "sub-002": 0.4})


if __name__ == "__main__":
    unittest.main()

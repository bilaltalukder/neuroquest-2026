"""CSV, JSON, Markdown, and static figures for the approved analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def _metric_table(metrics: pd.DataFrame) -> str:
    columns = [
        "model", "condition", "evaluation", "seed", "balanced_accuracy",
        "balanced_accuracy_ci95_low", "balanced_accuracy_ci95_high",
        "sensitivity_ad", "specificity_hc", "auroc",
    ]
    present = [column for column in columns if column in metrics.columns]
    display = metrics[present].copy()
    for column in display.select_dtypes(include="number").columns:
        display[column] = display[column].map(lambda value: f"{value:.3f}" if pd.notna(value) else "")
    header = "| " + " | ".join(present) + " |"
    divider = "| " + " | ".join("---" for _ in present) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in display.itertuples(index=False, name=None)]
    return "\n".join([header, divider, *body])


def write_plots(
    output_dir: Path,
    observed_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    fake_metrics: pd.DataFrame,
) -> list[str]:
    paths: list[str] = []
    conditions = ["nonoverlap", "overlap_50"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_positions = np.arange(len(conditions), dtype=float)
    for condition_index, condition in enumerate(conditions):
        grouped = observed_metrics[
            (observed_metrics["model"] == "EEG")
            & (observed_metrics["condition"] == condition)
            & (observed_metrics["evaluation"] == "grouped")
        ].iloc[0]
        ax.errorbar(
            condition_index - 0.12,
            grouped["balanced_accuracy"],
            yerr=[[grouped["balanced_accuracy"] - grouped["balanced_accuracy_ci95_low"]],
                  [grouped["balanced_accuracy_ci95_high"] - grouped["balanced_accuracy"]]],
            fmt="o", capsize=5, color="#1f77b4", label="Grouped, 95% participant bootstrap" if condition_index == 0 else None,
        )
        segment = observed_metrics[
            (observed_metrics["model"] == "EEG")
            & (observed_metrics["condition"] == condition)
            & (observed_metrics["evaluation"] == "segment")
        ]
        jitter = np.linspace(-0.04, 0.04, len(segment))
        ax.scatter(
            np.full(len(segment), condition_index + 0.12) + jitter,
            segment["balanced_accuracy"],
            marker="x", color="#d95f02", label="Segment split, fixed seeds" if condition_index == 0 else None,
        )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance reference")
    ax.set_xticks(x_positions, ["Non-overlapping", "50% overlapping"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Participant-level balanced accuracy")
    ax.set_title("EEG evaluation split comparison")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = output_dir / "performance_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, condition in zip(axes, conditions):
        fake_group = fake_metrics[
            (fake_metrics["condition"] == condition)
            & (fake_metrics["evaluation"] == "grouped")
        ]["balanced_accuracy"].to_numpy()
        fake_segment = fake_metrics[
            (fake_metrics["condition"] == condition)
            & (fake_metrics["evaluation"] == "segment_mean")
        ]["balanced_accuracy"].to_numpy()
        actual = observed_metrics[
            (observed_metrics["model"] == "EEG")
            & (observed_metrics["condition"] == condition)
            & (observed_metrics["evaluation"] == "grouped")
        ]["balanced_accuracy"].iloc[0]
        ax.hist(fake_group, bins=np.linspace(0, 1, 21), alpha=0.65, label="Fake labels: grouped")
        ax.hist(fake_segment, bins=np.linspace(0, 1, 21), alpha=0.55, label="Fake labels: segment mean")
        ax.axvline(actual, color="black", linestyle="--", label="Observed-label grouped")
        ax.axvline(0.5, color="gray", linestyle=":", label="Chance reference")
        ax.set_title("Non-overlapping" if condition == "nonoverlap" else "50% overlapping")
        ax.set_xlabel("Participant-level balanced accuracy")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Permutation count (100)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Participant-level fake-label negative control")
    fig.tight_layout()
    path = output_dir / "fake_label_control.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)

    selected = predictions[
        (predictions["evaluation"] == "grouped")
        & ((predictions["model"] == "EEG") | (predictions["model"] == "age_gender"))
    ]
    panels = [
        ("EEG non-overlapping", "EEG", "nonoverlap"),
        ("EEG 50% overlapping", "EEG", "overlap_50"),
        ("Age/Gender baseline", "age_gender", "participant"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (title, model, condition) in zip(axes, panels):
        panel = selected[(selected["model"] == model) & (selected["condition"] == condition)]
        cm = np.zeros((2, 2), dtype=int)
        for _, row in panel.iterrows():
            cm[int(row["label"]), int(row["prediction_ad"])] += 1
        ConfusionMatrixDisplay(cm, display_labels=["HC", "AD"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d"
        )
        ax.set_title(title)
    fig.suptitle("Grouped out-of-fold participant confusion matrices")
    fig.tight_layout()
    path = output_dir / "grouped_confusion_matrices.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path.name)
    return paths


def write_report(
    output_dir: Path,
    version: str,
    k: int,
    participants: pd.DataFrame,
    observed_metrics: pd.DataFrame,
    fake_metrics: pd.DataFrame,
    warnings: list[str],
    package_versions: dict[str, str],
    plots: list[str],
) -> None:
    lines = [
        "# Honest Brainwaves — Scientific Results",
        "",
        "## Scope and provenance",
        "",
        f"Dataset: OpenNeuro ds004504 v{version}; required cohort: {len(participants)} participants "
        f"({int((participants['Group'] == 'A').sum())} AD, {int((participants['Group'] == 'C').sum())} HC).",
        f"Common fixed windows per participant and window condition: **K = {k}**.",
        "Positive class is AD (Group A); negative class is HC (Group C). MMSE and participant ID were not model inputs.",
        "The analysis uses preprocessed derivatives. MNE exposed channel values in SI volts; no unit conversion was applied. "
        "Original source-unit provenance is unavailable because the derivative EEG sidecars are absent.",
        "",
        "This is a methods demonstration, not a clinical diagnostic tool. The cohort is small, from one dataset, and has no independent external validation. "
        "Age, sex, medication, recording, and other group differences may confound results. Segment-level results intentionally allow participant overlap and are not estimates for unseen participants.",
        "",
        "## Observed-label participant-level results",
        "",
        _metric_table(observed_metrics),
        "",
        "Balanced accuracy is the primary metric. Confidence intervals are stratified participant bootstrap percentile intervals (2,000 replicates, seed 2026). "
        "For segment splits, each fixed split seed is reported separately; the five seeds are not independent datasets.",
        "",
        "## Fake-label negative control",
        "",
        "Each permutation shuffles labels once across participants, preserves class counts, and constructs new participant-level folds stratified on the shuffled labels. "
        "The table contains 100 grouped scores and 100 means of the five fixed segment-seed scores for each window condition.",
    ]
    for condition in ("nonoverlap", "overlap_50"):
        observed = observed_metrics[
            (observed_metrics.model == "EEG")
            & (observed_metrics.condition == condition)
            & (observed_metrics.evaluation == "grouped")
        ]["balanced_accuracy"].iloc[0]
        fake = fake_metrics[
            (fake_metrics.condition == condition)
            & (fake_metrics.evaluation == "grouped")
        ]["balanced_accuracy"].to_numpy()
        exceedance = float(np.mean(fake >= observed))
        label = "non-overlapping" if condition == "nonoverlap" else "50% overlapping"
        lines.append(f"- {label}: {int(np.sum(fake >= observed))}/100 fake-label grouped scores were at least the observed grouped score (fraction {exceedance:.3f}).")
    lines += [
        "",
        "## Warnings and exclusions",
        "",
        "- No participants were excluded.",
    ]
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- No additional warnings were recorded.")
    lines += [
        "",
        "## Reproducibility",
        "",
        f"Package versions: `{json.dumps(package_versions, sort_keys=True)}`.",
        "Seeds: grouped folds 2026; segment splits 2026–2030; fake-label permutations 3000–3099; participant bootstrap 2026.",
        "Classifier: L2 logistic regression, C=1.0, class_weight=balanced, solver=liblinear, max_iter=1000. "
        "Feature scaling was fitted within each training split. No tuning or feature selection was performed.",
        "",
        "## Figures",
        "",
    ]
    lines.extend(f"- `{plot}`" for plot in plots)
    lines += [
        "",
        "AI assistance was used in implementation and should be disclosed in the final submission.",
    ]
    (output_dir / "scientific_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

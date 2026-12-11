# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Scoring feature stats, and their drift from the model's data and the previous run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyspark.sql import functions as F

from overture_matchers.metrics import MetricRow, round_half_up

if TYPE_CHECKING:
    from pyspark.sql import DataFrame

    from overture_matchers.places.metrics.inputs import PlacesMetricInputs

FEATURE_STAT_PREFIX = "MatchFeature."


def compute_z_score(
    current_mean: float,
    baseline_mean: float,
    baseline_standard_deviation: float,
) -> float:
    """Return how many standard deviations the current mean is from the baseline's."""
    return round_half_up(
        (current_mean - baseline_mean) / baseline_standard_deviation, 4
    )


def compute_feature_stats(inputs: PlacesMetricInputs) -> list[MetricRow]:
    """Compute mean, std, median, p10 and p90 per scoring feature, and drift z-scores.

    Drift is measured against the model's reference dataset and against the previous
    run's metrics, when each is available. Features with no values get no drift.
    """
    if inputs.score_sample is None or not inputs.feature_order:
        return []
    feature_names = inputs.feature_order
    sample = inputs.score_sample.select(
        *(
            F.col(feature_name).cast("double").alias(feature_name)
            for feature_name in feature_names
        )
    )
    aggregations = []
    for index, feature_name in enumerate(feature_names):
        aggregations += [
            F.mean(feature_name).alias(f"mean{index}"),
            F.stddev(feature_name).alias(f"std{index}"),
            F.percentile(feature_name, 0.5).alias(f"median{index}"),
            F.percentile(feature_name, 0.1).alias(f"p10{index}"),
            F.percentile(feature_name, 0.9).alias(f"p90{index}"),
        ]
    row = sample.agg(*aggregations).first()
    assert row is not None
    rows: list[MetricRow] = []
    current_means = {}
    for index, feature_name in enumerate(feature_names):
        if row[f"mean{index}"] is not None:
            current_means[feature_name] = float(row[f"mean{index}"])
        for stat in ("mean", "std", "median", "p10", "p90"):
            value = row[f"{stat}{index}"]
            if value is not None:
                rows.append(
                    (f"{FEATURE_STAT_PREFIX}{feature_name}", float(value), stat)
                )
    rows += _compute_reference_z_scores(
        inputs.reference_dataset, feature_names, current_means
    )
    if inputs.previous_metrics is not None:
        rows += build_previous_release_z_scores(
            _read_previous_feature_stats(inputs.previous_metrics),
            feature_names,
            current_means,
        )
    return rows


def _compute_reference_z_scores(
    reference_dataset: DataFrame | None,
    feature_names: tuple[str, ...],
    current_means: dict[str, float],
) -> list[MetricRow]:
    if reference_dataset is None:
        return []
    available_features = [
        feature_name
        for feature_name in feature_names
        if feature_name in reference_dataset.columns and feature_name in current_means
    ]
    if not available_features:
        return []
    aggregations = []
    for index, feature_name in enumerate(available_features):
        feature_column = F.col(feature_name).cast("double")
        aggregations += [
            F.avg(feature_column).alias(f"mean{index}"),
            F.stddev(feature_column).alias(f"std{index}"),
        ]
    row = reference_dataset.agg(*aggregations).first()
    assert row is not None
    rows = []
    for index, feature_name in enumerate(available_features):
        standard_deviation = row[f"std{index}"]
        if standard_deviation is not None and standard_deviation > 0:
            rows.append(
                (
                    "MatchFeatureZScore",
                    compute_z_score(
                        current_means[feature_name],
                        float(row[f"mean{index}"]),
                        float(standard_deviation),
                    ),
                    feature_name,
                )
            )
    return rows


def _read_previous_feature_stats(
    previous_metrics: DataFrame,
) -> dict[str, dict[str, float]]:
    """Return the previous run's stats for each feature, keyed by stat name."""
    stats_by_feature: dict[str, dict[str, float]] = {}
    previous_rows = previous_metrics.where(
        F.startswith(F.col("metric_id"), F.lit(FEATURE_STAT_PREFIX))
    ).collect()
    for row in previous_rows:
        feature_name = row["metric_id"][len(FEATURE_STAT_PREFIX) :]
        stats_by_feature.setdefault(feature_name, {})[row["sub_partition"]] = float(
            row["value"]
        )
    return stats_by_feature


def build_previous_release_z_scores(
    previous_stats_by_feature: dict[str, dict[str, float]],
    feature_names: tuple[str, ...],
    current_means: dict[str, float],
) -> list[MetricRow]:
    """Compare each feature's mean with the previous run's mean and std.

    Features are skipped when either run has no mean, or the previous std is not
    positive.
    """
    rows = []
    for feature_name in feature_names:
        previous_stats = previous_stats_by_feature.get(feature_name, {})
        if (
            feature_name in current_means
            and "mean" in previous_stats
            and previous_stats.get("std", 0.0) > 0
        ):
            rows.append(
                (
                    "MatchFeatureZScorePrevRelease",
                    compute_z_score(
                        current_means[feature_name],
                        previous_stats["mean"],
                        previous_stats["std"],
                    ),
                    feature_name,
                )
            )
    return rows

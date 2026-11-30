# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Places metrics: cluster shape, match rates, blocking, and score profiles."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from pyspark.sql import functions as F

from overture_matchers.metrics import (
    SHARED_METRICS,
    MetricInputs,
    MetricRow,
    compute_percentage,
    round_half_up,
)
from overture_matchers.places.selection import (
    BASELINE_BASELINE,
    CANDIDATE,
    CANDIDATE_CANDIDATE,
    NO_MATCH,
)

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame, Row


@dataclass(frozen=True)
class PlacesMetricInputs(MetricInputs):
    """Everything a places metric can read.

    The places fields are optional: a metric that needs a missing one has no rows.
    """

    blocking_pairs: DataFrame | None = None
    scores: DataFrame | None = None
    # A sample of ``scores`` that is small enough to profile feature by feature.
    score_sample: DataFrame | None = None
    feature_order: tuple[str, ...] = ()
    reference_dataset: DataFrame | None = None

    @classmethod
    def from_shared_inputs(
        cls, shared: MetricInputs, **places_fields: object
    ) -> PlacesMetricInputs:
        """Add the places fields to ``shared``. Fields passed here replace shared ones."""
        shared_fields = {
            field.name: getattr(shared, field.name) for field in fields(shared)
        }
        return cls(**(shared_fields | places_fields))


PlacesMetric = Callable[[PlacesMetricInputs], list[MetricRow]]

SCORE_BUCKETS = (
    ("clear_no_match", 0.0, 0.1),
    ("uncertain_no_match", 0.1, 0.3),
    ("uncertain", 0.3, 0.7),
    ("uncertain_match", 0.7, 0.9),
    # The upper bound is above 1 so that a score of 1.0 lands in the last bucket.
    ("clear_match", 0.9, 1.01),
)


def _coerce_to_float(value: object) -> float:
    return 0.0 if value is None else float(value)


def _build_stat_metric_rows(
    metric_id_prefix: str,
    row: Row,
    field_names: Iterable[str],
    sub_partition: str = "",
) -> list[MetricRow]:
    """Build one metric row per field, with the capitalized field name as suffix."""
    return [
        (
            metric_id_prefix + field.capitalize(),
            _coerce_to_float(row[field]),
            sub_partition,
        )
        for field in field_names
    ]


def _count_distinct_pair_ids(pairs: DataFrame) -> int:
    return (
        pairs.select("id")
        .union(pairs.select(F.col("base_id").alias("id")))
        .distinct()
        .count()
    )


def compute_match_type_distribution(inputs: MetricInputs) -> list[MetricRow]:
    """Compute pairs by sub-type, and the share of IDs duplicated on their own side."""
    by_type = (
        inputs.matches.groupBy("match_sub_type")
        .agg(F.count(F.lit(1)).alias("count"))
        .collect()
    )
    candidate_duplicate_count = _count_distinct_pair_ids(
        inputs.matches.where(F.col("match_sub_type") == CANDIDATE_CANDIDATE)
    )
    baseline_duplicate_count = _count_distinct_pair_ids(
        inputs.matches.where(F.col("match_sub_type") == BASELINE_BASELINE)
    )
    return [
        ("MatchTypeDistribution", float(row["count"]), row["match_sub_type"] or "")
        for row in by_type
    ] + [
        ("MatchCandidateDuplicates", float(candidate_duplicate_count), ""),
        ("MatchBaselineDuplicates", float(baseline_duplicate_count), ""),
        (
            "MatchCandidateDuplicateShare",
            compute_percentage(
                candidate_duplicate_count, inputs.finalized_candidates.count()
            ),
            "",
        ),
        (
            "MatchBaselineDuplicateShare",
            compute_percentage(baseline_duplicate_count, inputs.baseline.count()),
            "",
        ),
    ]


def summarize_match_clusters(matches: DataFrame) -> DataFrame:
    """Summarize ``matches`` to one row per cluster.

    Columns: ``cluster_id``, ``type`` (baseline-only, candidates-only, no-match or
    match), ``cluster_size`` (distinct IDs on either side, a null ``base_id``
    included), ``candidate_ids``, ``candidate_entity_count`` and ``first_id``.
    """

    def all_rows_have_sub_type(sub_type: str) -> Column:
        return F.bool_and(F.col("match_sub_type").eqNullSafe(sub_type))

    # Structs keep a null candidate ID apart from a non-candidate side.
    candidate_side = F.array(
        F.struct(
            (F.col("record_type") == CANDIDATE).alias("is_candidate"),
            F.col("id").alias("entity_id"),
        ),
        F.struct(
            (F.col("base_record_type") == CANDIDATE).alias("is_candidate"),
            F.col("base_id").alias("entity_id"),
        ),
    )
    return (
        matches.groupBy("cluster_id")
        .agg(
            F.when(all_rows_have_sub_type(BASELINE_BASELINE), "baseline-only")
            .when(all_rows_have_sub_type(CANDIDATE_CANDIDATE), "candidates-only")
            .when(all_rows_have_sub_type(NO_MATCH), "no-match")
            .otherwise("match")
            .alias("type"),
            F.array_distinct(F.flatten(F.collect_list(F.array("id", "base_id")))).alias(
                "entities"
            ),
            F.flatten(F.collect_list(candidate_side)).alias("candidate_entries"),
            F.min("id").alias("first_id"),
        )
        .select(
            "cluster_id",
            "type",
            F.size("entities").alias("cluster_size"),
            F.array_distinct(
                F.transform(
                    F.filter("candidate_entries", lambda entry: entry["is_candidate"]),
                    lambda entry: entry["entity_id"],
                )
            ).alias("candidate_ids"),
            "first_id",
        )
        .withColumn("candidate_entity_count", F.size("candidate_ids"))
    )


def _build_size_stat_columns(
    column_name: str, percentiles: Iterable[int], extra_columns: dict[str, Column]
) -> dict[str, Column]:
    """Map each stat's field name to its column: percentiles, avg, min, max, extras."""
    column = F.col(column_name)
    return {
        **{f"p{p}": F.percentile(column_name, p / 100) for p in percentiles},
        "avg": F.avg(column),
        "min": F.min(column),
        "max": F.max(column),
        **extra_columns,
    }


def _alias_stat_columns(stat_columns: dict[str, Column]) -> list[Column]:
    return [column.alias(name) for name, column in stat_columns.items()]


def compute_cluster_stats(inputs: MetricInputs) -> list[MetricRow]:
    """Compute clusters by type, singleton rate, duplicated IDs and size profiles."""
    clusters_df = summarize_match_clusters(inputs.matches).cache()
    by_type = {
        row["type"]: row["count"]
        for row in clusters_df.groupBy("type")
        .agg(F.count(F.lit(1)).alias("count"))
        .collect()
    }
    relevant = clusters_df.where(F.col("type").isin("match", "candidates-only"))
    duplicated = clusters_df.where(
        F.col("cluster_size") - F.col("candidate_entity_count") > 1
    ).count()
    rows: list[MetricRow] = [
        ("MatchClusterCountByType", float(count), cluster_type)
        for cluster_type, count in by_type.items()
    ]
    rows.append(
        (
            "MatchSingletonRate",
            compute_percentage(
                by_type.get("no-match", 0), inputs.finalized_candidates.count()
            ),
            "",
        )
    )
    rows.append(("MatchDuplicatedIdCount", float(duplicated), ""))
    for metric_id_prefix, column_name in (
        ("MatchClusterSizeStats", "cluster_size"),
        ("MatchClusterCandidateSizeStats", "candidate_entity_count"),
    ):
        stat_columns = _build_size_stat_columns(
            column_name, (99, 75, 50, 25), {"std": F.stddev(column_name)}
        )
        stats = relevant.agg(*_alias_stat_columns(stat_columns)).first()
        rows += _build_stat_metric_rows(metric_id_prefix, stats, stat_columns)
    return rows


def compute_cluster_size_by_country(inputs: MetricInputs) -> list[MetricRow]:
    """Profile candidate count per cluster by the country of its smallest ID.

    Null and empty countries form one group. An ID in both candidates and baseline has
    two country rows, so its cluster is counted once per row.
    """
    countries = inputs.finalized_candidates.select("id", "country").unionByName(
        inputs.finalized_baseline.select("id", "country")
    )
    stat_columns = _build_size_stat_columns(
        "candidate_entity_count", (99, 95, 75, 50, 25), {"total": F.count(F.lit(1))}
    )
    relevant = (
        summarize_match_clusters(inputs.matches)
        .cache()
        .where(F.col("type").isin("match", "candidates-only"))
    )
    stats = (
        relevant.join(countries, relevant["first_id"] == countries["id"])
        .groupBy(F.coalesce("country", F.lit("")).alias("country"))
        .agg(*_alias_stat_columns(stat_columns))
        .collect()
    )
    rows: list[MetricRow] = []
    for row in stats:
        rows += _build_stat_metric_rows(
            "MatchClusterStatsByCountry", row, stat_columns, row["country"]
        )
    return rows


def compute_gers_id_uniqueness(inputs: MetricInputs) -> list[MetricRow]:
    """Return 1 if every result row has a distinct GERS ID, else 0."""
    unique = inputs.results.count() == inputs.results.select("id").distinct().count()
    return [("MatchGERSIdUniquenessCheck", 1.0 if unique else 0.0, "")]


def _filter_non_history_candidates(inputs: MetricInputs) -> DataFrame:
    """Filter to candidates that setup did not already match through history."""
    return inputs.finalized_candidates.where(F.col("base_ids").isNull())


def _filter_candidates_passing_blocking(
    candidate_feed: DataFrame, blocking_pairs: DataFrame
) -> DataFrame:
    """Filter ``candidate_feed`` to IDs appearing on either side of ``blocking_pairs``."""
    passing_ids = (
        blocking_pairs.where(F.col("record_type") == CANDIDATE)
        .select("id")
        .union(
            blocking_pairs.where(F.col("base_record_type") == CANDIDATE).select(
                F.col("base_id").alias("id")
            )
        )
        .distinct()
    )
    return candidate_feed.join(passing_ids, "id", "left_semi")


def compute_blocking_metrics(inputs: PlacesMetricInputs) -> list[MetricRow]:
    """Compute pass and block rates of the candidate feed, and partners per candidate."""
    if inputs.blocking_pairs is None:
        return []
    candidate_feed = _filter_non_history_candidates(inputs)
    total = candidate_feed.count()
    passed = _filter_candidates_passing_blocking(
        candidate_feed, inputs.blocking_pairs
    ).count()
    blocked_rate = (total - passed) / total if total > 0 else 0.0

    blocking_pairs = inputs.blocking_pairs
    candidate_partners = (
        blocking_pairs.where(F.col("record_type") == CANDIDATE)
        .select("id", F.col("base_id").alias("partner_id"))
        .unionByName(
            blocking_pairs.where(F.col("base_record_type") == CANDIDATE).select(
                F.col("base_id").alias("id"), F.col("id").alias("partner_id")
            )
        )
    )
    per_candidate = (
        candidate_partners.groupBy("id")
        .agg(F.count("partner_id").alias("partner_count"))
        .join(candidate_feed.select("id"), "id")
    )
    partners = per_candidate.agg(
        F.avg("partner_count").alias("mean"),
        F.stddev("partner_count").alias("std"),
        F.percentile("partner_count", 0.5).alias("median"),
        F.percentile("partner_count", 0.99).alias("p99"),
        F.max("partner_count").alias("max"),
    ).first()
    rows: list[MetricRow] = [
        ("MatchBlockingTotalCandidates", float(total), ""),
        ("MatchBlockingPassedCandidates", float(passed), ""),
        ("MatchBlockingBlockedCandidates", float(total - passed), ""),
        ("MatchBlockingBlockedRate", blocked_rate, ""),
        ("MatchBlockingPassedRate", 1.0 - blocked_rate, ""),
        ("MatchBlockingVolume", float(blocking_pairs.count()), ""),
    ]
    for stat in ("mean", "std", "median", "p99", "max"):
        rows.append(
            ("MatchBlockingClusterDistribution", _coerce_to_float(partners[stat]), stat)
        )
    return rows


def _count_distinct_ids(frame: DataFrame) -> int:
    return frame.select("id").distinct().count()


def compute_match_rates(inputs: PlacesMetricInputs) -> list[MetricRow]:
    """Compute the share of candidates that matched a baseline record.

    The ingest rate is over every candidate. The relative rate leaves out history
    matches and candidates that did not pass blocking, so it needs ``blocking``.
    """
    candidates = _count_distinct_ids(inputs.finalized_candidates)
    history = _count_distinct_ids(
        inputs.finalized_candidates.where(F.col("base_ids").isNotNull())
    )
    matched = (
        summarize_match_clusters(inputs.matches)
        .cache()
        .where(F.col("type") == "match")
        .select(F.explode("candidate_ids").alias("id"))
        .distinct()
        .count()
    )
    rows: list[MetricRow] = [
        ("MatchRateIngest", compute_percentage(matched, candidates), "")
    ]
    if inputs.blocking_pairs is not None:
        passed = _count_distinct_ids(
            _filter_candidates_passing_blocking(
                _filter_non_history_candidates(inputs), inputs.blocking_pairs
            )
        )
        rows.append(
            ("MatchRateRelative", compute_percentage(matched - history, passed), "")
        )
    return rows


def _compute_z_score(
    current_mean: float,
    baseline_mean: float,
    baseline_standard_deviation: float,
) -> float:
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
    rows: list[MetricRow] = []
    current_means = {}
    for index, feature_name in enumerate(feature_names):
        if row[f"mean{index}"] is not None:
            current_means[feature_name] = float(row[f"mean{index}"])
        for stat in ("mean", "std", "median", "p10", "p90"):
            value = row[f"{stat}{index}"]
            if value is not None:
                rows.append((f"MatchFeature.{feature_name}", float(value), stat))
    rows += _compute_reference_z_scores(
        inputs.reference_dataset, feature_names, current_means
    )
    rows += _compute_previous_release_z_scores(
        inputs.previous_metrics, feature_names, current_means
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
    rows = []
    for index, feature_name in enumerate(available_features):
        standard_deviation = _coerce_to_float(row[f"std{index}"])
        if standard_deviation > 0:
            rows.append(
                (
                    "MatchFeatureZScore",
                    _compute_z_score(
                        current_means[feature_name],
                        _coerce_to_float(row[f"mean{index}"]),
                        standard_deviation,
                    ),
                    feature_name,
                )
            )
    return rows


def _compute_previous_release_z_scores(
    previous_metrics: DataFrame | None,
    feature_names: tuple[str, ...],
    current_means: dict[str, float],
) -> list[MetricRow]:
    if previous_metrics is None:
        return []
    prefix = "MatchFeature."
    stats_by_feature: dict[str, dict[str, float]] = {}
    for row in previous_metrics.where(F.col("metric_id").startswith(prefix)).collect():
        stats_by_feature.setdefault(row["metric_id"][len(prefix) :], {})[
            row["sub_partition"]
        ] = float(row["value"])
    rows = []
    for feature_name in feature_names:
        previous_stats = stats_by_feature.get(feature_name)
        if (
            feature_name in current_means
            and previous_stats is not None
            and "mean" in previous_stats
            and previous_stats.get("std", 0.0) > 0
        ):
            rows.append(
                (
                    "MatchFeatureZScorePrevRelease",
                    _compute_z_score(
                        current_means[feature_name],
                        previous_stats["mean"],
                        previous_stats["std"],
                    ),
                    feature_name,
                )
            )
    return rows


def compute_score_distribution(inputs: PlacesMetricInputs) -> list[MetricRow]:
    """Compute pair counts and shares in each ``composite_score`` bucket."""
    if inputs.scores is None:
        return []
    score = F.col("composite_score")
    row = inputs.scores.agg(
        F.count(F.lit(1)).alias("total"),
        *(
            F.count(F.when((score >= low) & (score < high), 1)).alias(name)
            for name, low, high in SCORE_BUCKETS
        ),
    ).first()
    total = row["total"]
    if total == 0:
        return []
    counts = [(name, float(row[name])) for name, _, _ in SCORE_BUCKETS]
    return [("MatchScoreDistribution", count, name) for name, count in counts] + [
        ("MatchScoreDistributionShare", count / total * 100, name)
        for name, count in counts
    ]


PLACES_METRICS: tuple[tuple[str, PlacesMetric], ...] = (
    ("Places Match Type Distribution", compute_match_type_distribution),
    ("Places Cluster Stats", compute_cluster_stats),
    ("Cluster Sizes By Country", compute_cluster_size_by_country),
    ("GERS ID Uniqueness", compute_gers_id_uniqueness),
    ("Places Blocking Metrics", compute_blocking_metrics),
    ("Places Match Rates", compute_match_rates),
    ("Places Feature Stats", compute_feature_stats),
    ("Places Score Distribution", compute_score_distribution),
)

METRICS: tuple[tuple[str, PlacesMetric], ...] = SHARED_METRICS + PLACES_METRICS

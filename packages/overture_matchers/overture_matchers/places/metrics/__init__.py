# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Places metrics: cluster shape, match rates, blocking, and score distribution."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from pyspark.sql import functions as F

from overture_matchers.clustering import (
    BASELINE_BASELINE,
    CANDIDATE_CANDIDATE,
    NO_MATCH,
)
from overture_matchers.metrics import (
    SHARED_METRICS,
    MetricRow,
    compute_percentage,
)
from overture_matchers.places.metrics.feature_drift import compute_feature_stats
from overture_matchers.places.metrics.inputs import PlacesMetricInputs
from overture_matchers.prematch import CANDIDATE

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame, Row

    from overture_matchers.metrics import MetricInputs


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


def compute_candidate_only_counts(inputs: MetricInputs) -> list[MetricRow]:
    """Compute input, deduplicated result, and reduction counts without a baseline."""
    input_count = inputs.candidates.count()
    result_count = inputs.results.count()
    return [
        ("MatchCandidateInputCount", float(input_count), ""),
        ("MatchResultsCount", float(result_count), ""),
        ("MatchReductionCount", float(input_count - result_count), ""),
    ]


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
    rows: list[MetricRow] = [
        ("MatchTypeDistribution", float(row["count"]), row["match_sub_type"] or "")
        for row in by_type
    ] + [
        ("MatchCandidateDuplicates", float(candidate_duplicate_count), ""),
        (
            "MatchCandidateDuplicateShare",
            compute_percentage(
                candidate_duplicate_count, inputs.finalized_candidates.count()
            ),
            "",
        ),
    ]
    if inputs.baseline is not None:
        baseline_duplicate_count = _count_distinct_pair_ids(
            inputs.matches.where(F.col("match_sub_type") == BASELINE_BASELINE)
        )
        rows += [
            ("MatchBaselineDuplicates", float(baseline_duplicate_count), ""),
            (
                "MatchBaselineDuplicateShare",
                compute_percentage(baseline_duplicate_count, inputs.baseline.count()),
                "",
            ),
        ]
    return rows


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
    countries = inputs.finalized_candidates.select("id", "country")
    if inputs.finalized_baseline is not None:
        countries = countries.unionByName(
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
    if "base_ids" not in inputs.finalized_candidates.columns:
        return inputs.finalized_candidates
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

CANDIDATE_ONLY_METRICS: tuple[tuple[str, PlacesMetric], ...] = (
    ("Candidate Counts", compute_candidate_only_counts),
    ("Places Match Type Distribution", compute_match_type_distribution),
    ("Places Cluster Stats", compute_cluster_stats),
    ("Cluster Sizes By Country", compute_cluster_size_by_country),
    ("Places Blocking Metrics", compute_blocking_metrics),
    ("Places Feature Stats", compute_feature_stats),
    ("Places Score Distribution", compute_score_distribution),
)

METRICS: tuple[tuple[str, PlacesMetric], ...] = SHARED_METRICS + PLACES_METRICS

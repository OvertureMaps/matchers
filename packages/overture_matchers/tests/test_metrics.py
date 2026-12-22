# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests the shared and places metrics on a few rows."""

from dataclasses import replace

import pytest

from overture_matchers import metrics as shared
from overture_matchers.places import metrics as places

PAIRS = [
    "cluster_id",
    "id",
    "base_id",
    "match_type",
    "match_sub_type",
    "record_type",
    "base_record_type",
]


def build_metric_inputs(spark, **optional):
    candidates = spark.createDataFrame([("a",), ("b",), ("c",)], "id string")
    baseline = spark.createDataFrame([("B1",), ("B2",)], "id string")
    finalized_candidates = spark.createDataFrame(
        [("a", ["B1"]), ("b", None), ("c", None)], "id string, base_ids array<string>"
    )
    finalized_baseline = spark.createDataFrame(
        [("B1", "acme", 1), ("B2", "other", 1), ("B3", "acme", 0)],
        "id string, provider string, active int",
    )
    matches = spark.createDataFrame(
        [
            ("1", "a", "B1", "match", "candidate_baseline", "candidate", "baseline"),
            ("2", "b", "c", "match", "candidate_candidate", "candidate", "candidate"),
            ("3", "z", None, "nomatch", "nomatch", "candidate", None),
        ],
        PAIRS,
    )
    results = spark.createDataFrame(
        [("B1", "acme"), ("new", "acme")], "id string, provider string"
    )
    return places.PlacesMetricInputs(
        candidates,
        baseline,
        finalized_candidates,
        finalized_baseline,
        matches,
        results,
        "acme",
        **optional,
    )


def index_metrics_by_key(rows):
    return {
        (metric_id, sub_partition): value for metric_id, value, sub_partition in rows
    }


def test_total_counts(spark):
    counts = index_metrics_by_key(
        shared.compute_total_counts(build_metric_inputs(spark))
    )
    assert counts[("MatchCandidateInputCount", "")] == 3
    assert counts[("MatchBaselineInputCount", "")] == 2
    assert counts[("MatchProviderBaselineInputCount", "")] == 2
    assert counts[("MatchActiveBaselineEntityCount", "")] == 2
    assert counts[("MatchResultsCount", "")] == 2


def test_history_match(spark):
    assert index_metrics_by_key(
        shared.compute_history_match_metrics(build_metric_inputs(spark))
    ) == {
        ("MatchHistoryMatchCount", ""): 1,
        ("MatchHistoryMatchRate", ""): 33.33,
    }


def test_match_type_distribution(spark):
    rows = index_metrics_by_key(
        places.compute_match_type_distribution(build_metric_inputs(spark))
    )
    assert rows[("MatchTypeDistribution", "candidate_baseline")] == 1
    assert rows[("MatchCandidateDuplicates", "")] == 2


def test_match_result_breakdown(spark):
    rows = index_metrics_by_key(
        shared.compute_match_result_breakdown(build_metric_inputs(spark))
    )
    assert rows[("MatchNewEntityCount", "")] == 1
    assert rows[("MatchRetainedEntityCount", "")] == 1
    assert rows[("MatchResurrectedEntityCount", "")] == 0
    assert rows[("MatchNewProviderRecordCount", "")] == 1
    assert rows[("MatchReductionCount", "")] == 1


def test_cluster_stats(spark):
    rows = index_metrics_by_key(
        places.compute_cluster_stats(build_metric_inputs(spark))
    )
    for kind in ("match", "candidates-only", "no-match"):
        assert rows[("MatchClusterCountByType", kind)] == 1
    assert rows[("MatchClusterSizeStatsAvg", "")] == 2
    assert rows[("MatchClusterCandidateSizeStatsMax", "")] == 2


def test_cluster_size_by_country(spark):
    inputs = build_metric_inputs(spark)
    inputs = replace(
        inputs,
        finalized_candidates=spark.createDataFrame(
            [("a", "US"), ("b", "CA"), ("c", "CA")], "id string, country string"
        ),
        finalized_baseline=spark.createDataFrame(
            [("B1", "US")], "id string, country string"
        ),
    )
    rows = index_metrics_by_key(places.compute_cluster_size_by_country(inputs))
    assert rows[("MatchClusterStatsByCountryTotal", "US")] == 1
    assert rows[("MatchClusterStatsByCountryMax", "CA")] == 2


def test_cluster_size_by_country_groups_null_and_empty_countries(spark):
    inputs = replace(
        build_metric_inputs(spark),
        finalized_candidates=spark.createDataFrame(
            [("a", None), ("b", "")], "id string, country string"
        ),
        finalized_baseline=spark.createDataFrame([], "id string, country string"),
    )
    rows = places.compute_cluster_size_by_country(inputs)
    assert ("MatchClusterStatsByCountryTotal", 2.0, "") in rows


def test_gers_uniqueness(spark):
    inputs = build_metric_inputs(spark)
    assert places.compute_gers_id_uniqueness(inputs) == [
        ("MatchGERSIdUniquenessCheck", 1.0, "")
    ]
    duplicated_results = inputs.results.unionByName(inputs.results)
    assert (
        places.compute_gers_id_uniqueness(replace(inputs, results=duplicated_results))[
            0
        ][1]
        == 0.0
    )


def test_match_rate_without_blocking(spark):
    inputs = build_metric_inputs(spark)
    repeated_candidates = inputs.finalized_candidates.unionByName(
        inputs.finalized_candidates
    )
    rows = index_metrics_by_key(
        places.compute_match_rates(
            replace(inputs, finalized_candidates=repeated_candidates)
        )
    )
    assert rows == {("MatchRateIngest", ""): pytest.approx(100 / 3)}


def test_blocking_metrics_need_blocking(spark):
    assert places.compute_blocking_metrics(build_metric_inputs(spark)) == []


def test_round_half_up():
    assert shared.round_half_up(0.125, 2) == 0.13


def test_compute_metrics_skips_a_failing_metric(spark):
    def raise_error(_):
        raise ValueError

    rows = shared.compute_metrics(
        build_metric_inputs(spark),
        [("boom", raise_error), ("History", shared.compute_history_match_metrics)],
    )
    assert len(rows) == 2


def test_build_metrics_dataframe_keeps_first_row_per_key(spark):
    frame = shared.build_metrics_dataframe(
        spark,
        [("M", 1.0, ""), ("M", 2.0, ""), ("M", 3.0, "x")],
        "places",
        "place",
        "acme",
    )
    rows = {(row["metric_id"], row["sub_partition"]): row for row in frame.collect()}
    assert {key: row["value"] for key, row in rows.items()} == {
        ("M", ""): 1.0,
        ("M", "x"): 3.0,
    }
    assert {row["primary_partition"] for row in rows.values()} == {"acme-places"}


def test_build_metrics_dataframe_builds_one_partition_without_coalescing(spark):
    frame = shared.build_metrics_dataframe(
        spark, [("M", 1.0, "")], "places", "place", "acme"
    )
    # Coalescing many slices into one task made the metrics write take minutes.
    assert "Coalesce" not in frame._jdf.queryExecution().optimizedPlan().toString()
    assert frame.rdd.getNumPartitions() == 1


def test_summarize_match_clusters_keeps_a_null_candidate_id(spark):
    matches = spark.createDataFrame(
        [
            ("k", None, "candidate", "b", "baseline", "match", "candidate_baseline"),
            ("k", "b", "baseline", "c", "candidate", "match", "candidate_baseline"),
        ],
        "cluster_id string, id string, record_type string, base_id string, "
        "base_record_type string, match_type string, match_sub_type string",
    )
    [row] = places.summarize_match_clusters(matches).collect()
    assert sorted(row["candidate_ids"], key=str) == [None, "c"]
    assert row["candidate_entity_count"] == 2


def test_blocking_metrics_and_relative_match_rate(spark):
    blocking_pairs = spark.createDataFrame(
        [("b", "candidate", "B1", "baseline"), ("b", "candidate", "c", "candidate")],
        "id string, record_type string, base_id string, base_record_type string",
    )
    inputs = build_metric_inputs(spark, blocking_pairs=blocking_pairs)
    rows = index_metrics_by_key(places.compute_blocking_metrics(inputs))
    assert rows[("MatchBlockingTotalCandidates", "")] == 2
    assert rows[("MatchBlockingPassedRate", "")] == 1.0
    assert rows[("MatchBlockingVolume", "")] == 2
    assert rows[("MatchBlockingClusterDistribution", "mean")] == 1.5
    assert rows[("MatchBlockingClusterDistribution", "max")] == 2
    # The one match is a history match, so none is left for the relative rate.
    assert (
        index_metrics_by_key(places.compute_match_rates(inputs))[
            ("MatchRateRelative", "")
        ]
        == 0.0
    )


def test_score_distribution(spark):
    scores = spark.createDataFrame([(0.05,), (0.5,), (1.0,)], "composite_score double")
    rows = index_metrics_by_key(
        places.compute_score_distribution(build_metric_inputs(spark, scores=scores))
    )
    assert rows[("MatchScoreDistribution", "clear_no_match")] == 1
    assert rows[("MatchScoreDistribution", "uncertain_no_match")] == 0
    assert rows[("MatchScoreDistributionShare", "uncertain")] == pytest.approx(100 / 3)
    assert (
        sum(
            count
            for (metric_id, _), count in rows.items()
            if metric_id == "MatchScoreDistribution"
        )
        == 3
    )
    empty = scores.limit(0)
    assert (
        places.compute_score_distribution(build_metric_inputs(spark, scores=empty))
        == []
    )
    assert places.compute_score_distribution(build_metric_inputs(spark)) == []


def test_candidate_only_metrics_run_without_baseline_or_base_ids(spark):
    candidates = spark.createDataFrame(
        [("c1",), ("c2",), ("c3",)],
        "id string",
    )
    finalized_candidates = spark.createDataFrame(
        [("c1", "US"), ("c2", "US"), ("c3", "CA")],
        "id string, country string",
    )
    matches = spark.createDataFrame(
        [
            (
                "k1",
                "c1",
                "candidate",
                "c2",
                "candidate",
                "match",
                "candidate_candidate",
            ),
            ("k2", "c3", "candidate", None, None, "nomatch", "nomatch"),
        ],
        "cluster_id string, id string, record_type string, base_id string, "
        "base_record_type string, match_type string, match_sub_type string",
    )
    final = spark.createDataFrame([("c1",), ("c3",)], "id string")
    blocking_pairs = spark.createDataFrame(
        [("c1", "candidate", "c2", "candidate")],
        "id string, record_type string, base_id string, base_record_type string",
    )
    scores = spark.createDataFrame([(0.95,)], "composite_score double")

    inputs = places.PlacesMetricInputs.from_shared_inputs(
        shared.MetricInputs(
            candidates=candidates,
            baseline=None,
            finalized_candidates=finalized_candidates,
            finalized_baseline=None,
            matches=matches,
            results=final,
            provider="acme",
        ),
        blocking_pairs=blocking_pairs,
        scores=scores,
    )
    rows = index_metrics_by_key(
        shared.compute_metrics(inputs, places.CANDIDATE_ONLY_METRICS)
    )
    assert rows[("MatchCandidateInputCount", "")] == 3
    assert rows[("MatchResultsCount", "")] == 2
    assert rows[("MatchReductionCount", "")] == 1
    assert rows[("MatchCandidateDuplicates", "")] == 2
    assert rows[("MatchCandidateDuplicateShare", "")] == pytest.approx(200 / 3)
    assert rows[("MatchBlockingTotalCandidates", "")] == 3
    assert rows[("MatchBlockingPassedRate", "")] == pytest.approx(2 / 3)
    assert rows[("MatchScoreDistribution", "clear_match")] == 1
    assert ("MatchBaselineInputCount", "") not in rows
    assert ("MatchBaselineDuplicates", "") not in rows
    assert ("MatchGERSIdUniquenessCheck", "") not in rows
    assert rows[("MatchClusterStatsByCountryTotal", "US")] == 1
    assert rows[("MatchClusterStatsByCountryMax", "US")] == 2

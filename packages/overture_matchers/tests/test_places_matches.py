# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests for accepted place pairs, their clusters and the NO_MATCH rows."""

import pyarrow.parquet as pq
import pytest
from pyspark.sql import functions as F

from overture_matchers.clustering import MATCH_RESULT_COLUMNS
from overture_matchers.places.matches import (
    build_clustered_match_rows,
    build_linkage_match_results,
    build_match_results,
    build_no_match_rows,
    extract_accepted_pairs_from_matches,
    select_accepted_pairs,
)
from overture_matchers.prematch import BASELINE, CANDIDATE

EXPECTED_SCORED_PAIR_DTYPES = {
    "id": "string",
    "record_type": "string",
    "base_id": "string",
    "base_record_type": "string",
    "composite_score": "double",
    "prediction": "int",
    "provider": "string",
    "base_provider": "string",
}
PAIR_SCHEMA = ", ".join(
    f"{column_name} {column_type}"
    for column_name, column_type in EXPECTED_SCORED_PAIR_DTYPES.items()
)


def build_accepted_pairs(spark, *rows):
    """Build accepted pairs from ``(id, record_type, base_id, base_record_type)``."""
    return spark.createDataFrame(
        [
            (
                left_id,
                left_type,
                right_id,
                right_type,
                0.5,
                1,
                f"p{left_id}",
                f"p{right_id}",
            )
            for left_id, left_type, right_id, right_type in rows
        ],
        PAIR_SCHEMA,
    )


def collect_cluster_sets(rows):
    """Collect the set of ID sets that share a ``cluster_id``."""
    members_by_cluster = {}
    for row in rows:
        members_by_cluster.setdefault(row.cluster_id, set()).update(
            {row.id, row.base_id} - {None}
        )
    return {frozenset(members) for members in members_by_cluster.values()}


def test_select_accepted_pairs_keeps_predicted_matches_and_history(spark):
    scores = spark.createDataFrame(
        [
            ("a", CANDIDATE, "b", BASELINE, 0.9, 1, "p", "q", "x"),
            ("c", CANDIDATE, "d", BASELINE, 0.2, 0, "p", "q", "x"),
        ],
        "id string, record_type string, base_id string, base_record_type string,"
        "composite_score float, prediction long, provider string,"
        "base_provider string, other string",
    )
    history_pairs = spark.createDataFrame(
        [("e", CANDIDATE, "f", BASELINE, 1.0, 1, "p", "p")], PAIR_SCHEMA
    )
    out = select_accepted_pairs(scores, history_pairs)
    assert dict(out.dtypes) == EXPECTED_SCORED_PAIR_DTYPES
    assert sorted(row.id for row in out.collect()) == ["a", "e"]

    without_history = select_accepted_pairs(scores, None)
    assert dict(without_history.dtypes) == EXPECTED_SCORED_PAIR_DTYPES
    assert [row.id for row in without_history.collect()] == ["a"]


def test_extract_accepted_pairs_from_matches_projects_match_rows_only(spark):
    accepted = build_accepted_pairs(
        spark,
        ("c1", CANDIDATE, "c2", CANDIDATE),
    )
    candidates = spark.createDataFrame(
        [("c1", "p"), ("c2", "p"), ("c3", "p")], "id string, provider string"
    )
    matches = build_match_results(accepted, candidates)
    extracted = extract_accepted_pairs_from_matches(matches)
    assert dict(extracted.dtypes) == EXPECTED_SCORED_PAIR_DTYPES
    rows = extracted.collect()
    assert len(rows) == 1
    assert (
        rows[0].id,
        rows[0].record_type,
        rows[0].base_id,
        rows[0].base_record_type,
        rows[0].composite_score,
        rows[0].prediction,
    ) == ("c1", CANDIDATE, "c2", CANDIDATE, 0.5, 1)


def test_build_clustered_match_rows_swaps_baseline_candidate_pairs_and_sets_sub_types(
    spark,
):
    accepted_pairs = build_accepted_pairs(
        spark,
        ("b1", BASELINE, "c1", CANDIDATE),
        ("c2", CANDIDATE, "b2", BASELINE),
        ("b3", BASELINE, "b4", BASELINE),
        ("c3", CANDIDATE, "c4", CANDIDATE),
    )
    components = spark.createDataFrame(
        [
            (entity_id, index)
            for index, entity_id in enumerate(["b1", "c2", "b3", "c3"])
        ],
        "id string, component long",
    )
    out = build_clustered_match_rows(accepted_pairs, components)
    assert out.columns == list(MATCH_RESULT_COLUMNS)
    rows = {row.id: row for row in out.collect()}
    assert rows["c1"].asDict() == {
        "id": "c1",
        "provider": "pc1",
        "record_type": CANDIDATE,
        "base_id": "b1",
        "base_provider": "pb1",
        "base_record_type": BASELINE,
        "composite_score": 0.5,
        "cluster_id": "0",
        "match_type": "match",
        "match_sub_type": "candidate_baseline",
        "base_active": 1,
    }
    assert (rows["c2"].base_id, rows["c2"].match_sub_type) == (
        "b2",
        "candidate_baseline",
    )
    assert rows["b3"].match_sub_type == "baseline_baseline"
    assert rows["c3"].match_sub_type == "candidate_candidate"


def build_components(spark, *entity_ids):
    return spark.createDataFrame(
        [(entity_id, 0) for entity_id in entity_ids], "id string, component long"
    )


def test_build_clustered_match_rows_raises_on_an_unknown_record_type(spark):
    out = build_clustered_match_rows(
        build_accepted_pairs(spark, ("x", "other", "y", BASELINE)),
        build_components(spark, "x"),
    )
    with pytest.raises(
        Exception, match="unknown record types for id x: other, baseline"
    ):
        out.collect()


def test_build_clustered_match_rows_raises_on_a_null_score(spark):
    accepted_pairs = build_accepted_pairs(
        spark, ("c1", CANDIDATE, "b1", BASELINE)
    ).withColumn("composite_score", F.lit(None).cast("double"))
    out = build_clustered_match_rows(accepted_pairs, build_components(spark, "c1"))
    with pytest.raises(Exception, match="null composite_score for id c1"):
        out.collect()


def test_build_no_match_rows_covers_candidates_in_no_pair(spark):
    candidates = spark.createDataFrame(
        [("c1", "p"), ("c2", "p"), ("c3", "p"), ("c4", "p")],
        "id string, provider string",
    )
    accepted_pairs = build_accepted_pairs(
        spark,
        ("c1", CANDIDATE, "b1", BASELINE),
        ("b2", BASELINE, "c2", CANDIDATE),
        ("c3", BASELINE, "b3", BASELINE),
    )
    out = build_no_match_rows(candidates, accepted_pairs)
    assert out.columns == list(MATCH_RESULT_COLUMNS)
    rows = out.collect()
    assert sorted(row.id for row in rows) == ["c3", "c4"]
    assert {
        (
            row.record_type,
            row.base_id,
            row.composite_score,
            row.match_type,
            row.match_sub_type,
            row.base_active,
        )
        for row in rows
    } == {(CANDIDATE, None, 0.0, "nomatch", "nomatch", 1)}
    assert len({row.cluster_id for row in rows}) == 2


def test_build_match_results_clusters_connected_pairs(spark, tmp_path):
    candidates = spark.createDataFrame(
        [("c1", "p"), ("c2", "p"), ("c3", "p")], "id string, provider string"
    )
    accepted_pairs = build_accepted_pairs(
        spark,
        ("c1", CANDIDATE, "b1", BASELINE),
        ("b1", BASELINE, "b2", BASELINE),
        ("b3", BASELINE, "c2", CANDIDATE),
    )
    out = build_match_results(accepted_pairs, candidates)
    out.write.parquet(str(tmp_path / "matches"))
    written = pq.read_schema(next((tmp_path / "matches").glob("*.parquet")))
    required = {field.name for field in written if not field.nullable}
    assert required == {"composite_score", "base_active"}
    rows = out.collect()
    assert collect_cluster_sets(row for row in rows if row.match_type == "match") == {
        frozenset({"c1", "b1", "b2"}),
        frozenset({"c2", "b3"}),
    }
    assert [row.id for row in rows if row.match_type == "nomatch"] == ["c3"]


def test_build_match_results_without_pairs_returns_all_no_match(spark):
    candidates = spark.createDataFrame([("c1", "p")], "id string, provider string")
    out = build_match_results(build_accepted_pairs(spark), candidates).collect()
    assert [(row.id, row.match_type) for row in out] == [("c1", "nomatch")]


def test_build_linkage_match_results_picks_best_base_id_per_candidate(
    spark, monkeypatch
):
    def fail_clustering(_edges):
        raise AssertionError("GraphFrames should not run in linkage mode")

    monkeypatch.setattr(
        "overture_matchers.places.matches.compute_connected_components",
        fail_clustering,
    )
    candidates = spark.createDataFrame(
        [("c0", "p"), ("c1", "p"), ("c2", "p"), ("c3", "p"), ("c4", "p")],
        "id string, provider string",
    )
    accepted_pairs = spark.createDataFrame(
        [
            # Active baseline beats inactive even with a lower score
            ("c0", CANDIDATE, "B-inactive", BASELINE, 0.99, 1, "p", "b"),
            ("c0", CANDIDATE, "B-active", BASELINE, 0.7, 1, "p", "b"),
            # Highest score wins among active
            ("c1", CANDIDATE, "B-low", BASELINE, 0.7, 1, "p", "b"),
            ("c1", CANDIDATE, "B-high", BASELINE, 0.9, 1, "p", "b"),
            # Score tie breaks by descending base_id, then descending base_provider
            ("c2", CANDIDATE, "B-2", BASELINE, 0.8, 1, "p", "prov-a"),
            ("c2", CANDIDATE, "B-2", BASELINE, 0.8, 1, "p", "prov-b"),
            ("c2", CANDIDATE, "B-1", BASELINE, 0.8, 1, "p", "prov-z"),
            # ID-ordered pair with baseline on left swaps back; shared base_id kept
            ("B-1", BASELINE, "c3", CANDIDATE, 0.85, 1, "b", "p"),
        ],
        PAIR_SCHEMA,
    )
    baseline = spark.createDataFrame(
        [
            ("B-inactive", 0),
            ("B-active", 1),
            ("B-low", 1),
            ("B-high", 1),
            ("B-1", 1),
            ("B-2", 1),
        ],
        "id string, active int",
    )
    out = build_linkage_match_results(accepted_pairs, candidates, baseline)
    assert out.columns == list(MATCH_RESULT_COLUMNS)
    rows = {
        row.id: (
            row.base_id,
            row.base_provider,
            row.match_type,
            row.base_active,
            row.cluster_id,
        )
        for row in out.collect()
    }
    assert {k: (v[0], v[2], v[3]) for k, v in rows.items()} == {
        "c0": ("B-active", "match", 1),
        "c1": ("B-high", "match", 1),
        "c2": ("B-2", "match", 1),
        "c3": ("B-1", "match", 1),
        "c4": (None, "nomatch", 1),
    }
    assert rows["c2"][1] == "prov-b"
    assert rows["c3"][4] == "c3"

    empty_out = build_linkage_match_results(
        build_accepted_pairs(spark), candidates, baseline
    ).collect()
    assert sorted((row.id, row.match_type) for row in empty_out) == [
        (f"c{i}", "nomatch") for i in range(5)
    ]

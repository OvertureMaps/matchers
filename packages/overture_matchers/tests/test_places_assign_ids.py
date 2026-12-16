# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests best match selection and ID assignment on a few clusters."""

import pytest

from overture_matchers.ids import assign_ids
from overture_matchers.places.selection import (
    select_best_linkage_matches,
    select_best_matches_and_fallout,
)

PAIR_COLUMNS = [
    "cluster_id",
    "id",
    "record_type",
    "base_id",
    "base_record_type",
    "match_type",
    "match_sub_type",
    "composite_score",
]
NO_MATCH_KIND = ("nomatch", "nomatch")
BASELINE_BASELINE_KIND = ("match", "baseline_baseline")
CANDIDATE_CANDIDATE_KIND = ("match", "candidate_candidate")
CANDIDATE_BASELINE_KIND = ("match", "candidate_baseline")


def build_match_pair(cluster_id, entity_id, base_id, kind, score=0.5):
    left_type = "baseline" if kind == BASELINE_BASELINE_KIND else "candidate"
    right_type = "candidate" if kind == CANDIDATE_CANDIDATE_KIND else "baseline"
    if kind == NO_MATCH_KIND:
        right_type = None
    return (cluster_id, entity_id, left_type, base_id, right_type, *kind, score)


MATCHES = [
    build_match_pair("nomatch", "n", None, NO_MATCH_KIND, -1.0),
    build_match_pair("baseline_only", "b1", "b2", BASELINE_BASELINE_KIND),
    build_match_pair("cc", "c1", "c2", CANDIDATE_CANDIDATE_KIND, 0.8),
    build_match_pair("cc", "c2", "c3", CANDIDATE_CANDIDATE_KIND, 0.9),
    # B-active beats B-deleted, though the deleted one has the higher score
    build_match_pair("active", "x", "B-active", CANDIDATE_BASELINE_KIND, 0.6),
    build_match_pair("active", "y", "B-active", CANDIDATE_BASELINE_KIND, 0.7),
    build_match_pair("active", "x", "B-deleted", CANDIDATE_BASELINE_KIND, 0.95),
    # occurrences beat score
    build_match_pair("occurrences", "z", "B-one", CANDIDATE_BASELINE_KIND, 0.9),
    build_match_pair("occurrences", "z", "B-two", CANDIDATE_BASELINE_KIND, 0.4),
    build_match_pair("occurrences", "w", "B-two", CANDIDATE_BASELINE_KIND, 0.3),
    build_match_pair("occurrences", "z", "B-two", BASELINE_BASELINE_KIND, 0.1),
    # a baseline ID with no candidate pair is never selected
    build_match_pair("no_candidate_pair", "q", "B-q", CANDIDATE_BASELINE_KIND, 0.5),
    build_match_pair("no_candidate_pair", "B-r", "B-s", BASELINE_BASELINE_KIND, 0.5),
    # a null candidate ID is still fallout
    build_match_pair("null_id", None, "d1", CANDIDATE_CANDIDATE_KIND, 0.5),
    build_match_pair("null_id", "d1", "d2", CANDIDATE_CANDIDATE_KIND, 0.5),
    # in candidate-only clusters, IDs without a record type are fallout too
    ("untyped", "e1", None, "e2", None, *CANDIDATE_CANDIDATE_KIND, 0.4),
    # a null cluster_id is one cluster
    build_match_pair(None, "m", "B-m", CANDIDATE_BASELINE_KIND, 0.5),
]
BASELINE = [("B-active", 1), ("B-deleted", 0), ("B-q", 1)]


@pytest.fixture
def selected(spark):
    matches = spark.createDataFrame(MATCHES, PAIR_COLUMNS)
    baseline = spark.createDataFrame(BASELINE, "id string, active int")
    selected_matches, fallout = select_best_matches_and_fallout(matches, baseline)
    return (
        {tuple(row) for row in selected_matches.collect()},
        {tuple(row) for row in fallout.collect()},
    )


def test_selected_matches(selected):
    selected_matches, _ = selected
    assert selected_matches == {
        ("n", None),
        ("c2", None),
        ("y", "B-active"),
        ("z", "B-two"),
        ("q", "B-q"),
        ("d1", None),
        ("e2", None),
        ("m", "B-m"),
    }


def test_a_cluster_without_a_selected_match_raises(spark):
    # "s" is both a candidate and a baseline ID, so the cluster has no CB pair.
    matches = spark.createDataFrame(
        [
            build_match_pair("orphan", "c1", "s", CANDIDATE_CANDIDATE_KIND),
            build_match_pair("orphan", "s", "b1", BASELINE_BASELINE_KIND),
        ],
        PAIR_COLUMNS,
    )
    baseline = spark.createDataFrame([("b1", 1)], "id string, active int")
    with pytest.raises(ValueError, match="orphan"):
        select_best_matches_and_fallout(matches, baseline)


def test_fallout_maps_other_candidates_to_the_selected_match(selected):
    _, fallout = selected
    assert fallout == {
        ("c1", "c2"),
        ("c3", "c2"),
        ("x", "y"),
        ("w", "z"),
        (None, "d1"),
        ("d2", "d1"),
        ("e1", "e2"),
    }


def test_assign_ids_reuses_baseline_ids_and_mints_uuids(spark, tmp_path):
    # "ghost" is selected but is not a raw candidate.
    candidates = spark.createDataFrame(
        [("A", "a"), ("B", "b"), ("D", "d"), ("C", "c")], "name string, id string"
    )
    selected_matches = spark.createDataFrame(
        [("a", "B-1"), ("b", None), ("d", None), ("ghost", None)],
        "id string, base_id string",
    )
    run = str(tmp_path / "run")
    final = assign_ids(candidates, selected_matches, "acme", "place", run)
    rows = {r["name"]: r for r in final.collect()}
    assert final.columns == ["name", "id", "provider"]
    assert set(rows) == {"A", "B", "D"}
    assert rows["A"]["id"] == "B-1"
    assert len(rows["B"]["id"]) == 36
    assert rows["B"]["id"] != rows["D"]["id"]
    assert {r["provider"] for r in rows.values()} == {"acme"}
    id_map = sorted(
        tuple(r) for r in spark.read.parquet(f"{run}/idMap/type=place").collect()
    )
    assert id_map == sorted(
        [("a", "B-1"), ("b", rows["B"]["id"]), ("d", rows["D"]["id"])]
    )


@pytest.mark.parametrize("ids", [["a", "a"], ["a", None]])
def test_assign_ids_rejects_null_or_repeated_candidate_ids(spark, tmp_path, ids):
    candidates = spark.createDataFrame([(i,) for i in ids], "id string")
    selected_matches = spark.createDataFrame([("a", None)], "id string, base_id string")
    with pytest.raises(ValueError, match="candidates have"):
        assign_ids(candidates, selected_matches, "acme", "place", str(tmp_path))


def test_select_best_linkage_matches_ranks_by_active_score_and_base_id(spark):
    matches = spark.createDataFrame(
        [
            # Active baseline beats inactive even with a lower score
            build_match_pair("c0", "c0", "B-inactive", CANDIDATE_BASELINE_KIND, 0.99),
            build_match_pair("c0", "c0", "B-active", CANDIDATE_BASELINE_KIND, 0.7),
            # Highest score wins among active
            build_match_pair("c1", "c1", "B-low", CANDIDATE_BASELINE_KIND, 0.7),
            build_match_pair("c1", "c1", "B-high", CANDIDATE_BASELINE_KIND, 0.9),
            # Tie on score breaks by ascending base_id
            build_match_pair("c2", "c2", "B-2", CANDIDATE_BASELINE_KIND, 0.8),
            build_match_pair("c2", "c2", "B-1", CANDIDATE_BASELINE_KIND, 0.8),
            # Two candidates matching the same base_id both keep it
            build_match_pair("c3", "c3", "B-1", CANDIDATE_BASELINE_KIND, 0.85),
            # Unmatched candidate gets null base_id
            build_match_pair("c4", "c4", None, NO_MATCH_KIND, 0.0),
        ],
        PAIR_COLUMNS,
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
    selected_matches = {
        tuple(row) for row in select_best_linkage_matches(matches, baseline).collect()
    }
    assert selected_matches == {
        ("c0", "B-active"),
        ("c1", "B-high"),
        ("c2", "B-1"),
        ("c3", "B-1"),
        ("c4", None),
    }


def test_assign_ids_without_minting_keeps_unmatched_null_and_allows_shared_base_ids(
    spark, tmp_path
):
    candidates = spark.createDataFrame(
        [("A", "c1"), ("B", "c2"), ("C", "c3")], "name string, id string"
    )
    selected_matches = spark.createDataFrame(
        [("c1", "B-1"), ("c2", "B-1"), ("c3", None)],
        "id string, base_id string",
    )
    run = str(tmp_path / "run")
    final = assign_ids(
        candidates, selected_matches, "acme", "place", run, mint_new_ids=False
    )
    rows = {r["name"]: r for r in final.collect()}
    assert set(rows) == {"A", "B", "C"}
    assert rows["A"]["id"] == "B-1"
    assert rows["B"]["id"] == "B-1"
    assert rows["C"]["id"] is None
    assert {r["provider"] for r in rows.values()} == {"acme"}
    id_map = sorted(
        tuple(r) for r in spark.read.parquet(f"{run}/idMap/type=place").collect()
    )
    assert id_map == [("c1", "B-1"), ("c2", "B-1"), ("c3", None)]

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Best match selection: one selected match per cluster."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyspark.sql import Window
from pyspark.sql import functions as F

from overture_matchers.clustering import (
    BASELINE_BASELINE,
    CANDIDATE_BASELINE,
    CANDIDATE_CANDIDATE,
    NO_MATCH,
)
from overture_matchers.prematch import CANDIDATE

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def add_base_active(matches: DataFrame, baseline: DataFrame) -> DataFrame:
    """Check if any of the providers for a given GERS ID are active.

    If they are, or the GERS ID is missing from the baseline, set base_active=1 on the
    matches to that GERS ID.
    """
    active_by_id = baseline.groupBy(F.col("id").alias("_active_id")).agg(
        F.max("active").alias("_active")
    )
    return (
        matches.drop("base_active")
        .join(active_by_id, F.col("base_id") == F.col("_active_id"), "left")
        .withColumn("base_active", F.coalesce("_active", F.lit(1)).cast("int"))
        .drop("_active_id", "_active")
    )


def _classify_clusters(matches: DataFrame) -> DataFrame:
    """Add ``_cluster_type``: nomatch, baseline_only, candidate_only or best_match."""
    cluster_window = Window.partitionBy("cluster_id")
    cluster_size = F.count(F.lit(1)).over(cluster_window)
    all_baseline_baseline = F.bool_and(
        F.col("match_sub_type").eqNullSafe(BASELINE_BASELINE)
    ).over(cluster_window)
    all_candidate_candidate = F.bool_and(
        F.col("match_sub_type").eqNullSafe(CANDIDATE_CANDIDATE)
    ).over(cluster_window)
    cluster_type = (
        F.when(
            (cluster_size == 1) & F.col("match_type").eqNullSafe(NO_MATCH),
            "nomatch",
        )
        .when(all_baseline_baseline, "baseline_only")
        .when(all_candidate_candidate, "candidate_only")
        .otherwise("best_match")
    )
    return matches.withColumn("_cluster_type", cluster_type)


def _select_no_matches(classified_matches: DataFrame) -> DataFrame:
    return classified_matches.where(F.col("_cluster_type") == "nomatch").select(
        "cluster_id", "id", F.lit(None).cast("string").alias("base_id")
    )


def _select_best_inner_candidate(classified_matches: DataFrame) -> DataFrame:
    """Select the ID seen most often on either side, then by max score, then by ID."""
    candidate_pairs = classified_matches.where(
        F.col("_cluster_type") == "candidate_only"
    )
    sides = candidate_pairs.select("cluster_id", "id", "composite_score").unionByName(
        candidate_pairs.select(
            "cluster_id", F.col("base_id").alias("id"), "composite_score"
        )
    )
    per_id = sides.groupBy("cluster_id", "id").agg(
        F.count(F.lit(1)).alias("occurrences"),
        F.max("composite_score").alias("score"),
    )
    return (
        per_id.groupBy("cluster_id")
        .agg(F.max(F.struct("occurrences", "score", "id")).alias("survivor"))
        .select(
            "cluster_id",
            F.col("survivor.id").alias("id"),
            F.lit(None).cast("string").alias("base_id"),
        )
    )


def _select_best_baseline_match(classified_matches: DataFrame) -> DataFrame:
    """Select the best baseline ID in each cluster, and its best candidate.

    Each baseline ID's best candidate comes from its candidate-baseline pairs. Higher
    scores rank higher, then larger candidate IDs. Baseline IDs without
    candidate-baseline pairs are never selected.

    Baseline IDs are then ranked by these keys, in order of priority:

    1. Active baseline IDs rank above inactive ones.
    2. Baseline IDs that appear in more of the cluster's pairs rank higher.
    3. Higher best-candidate scores rank higher.
    4. Larger baseline IDs rank higher, then larger candidate IDs.
    """
    best_match_pairs = classified_matches.where(F.col("_cluster_type") == "best_match")
    is_candidate_baseline_pair = F.col("match_sub_type").eqNullSafe(CANDIDATE_BASELINE)
    per_baseline_id = (
        best_match_pairs.groupBy("cluster_id", "base_id")
        .agg(
            F.count(F.lit(1)).alias("occurrences"),
            F.max(
                F.when(
                    is_candidate_baseline_pair,
                    F.struct("composite_score", "id", "base_active"),
                )
            ).alias("best"),
        )
        .where(F.col("best").isNotNull())
    )
    ranked = per_baseline_id.select(
        "cluster_id",
        "base_id",
        F.struct(
            F.col("best.base_active").alias("active"),
            "occurrences",
            F.col("best.composite_score").alias("score"),
            "base_id",
            F.col("best.id").alias("id"),
        ).alias("rank"),
    )
    return (
        ranked.groupBy("cluster_id")
        .agg(F.max("rank").alias("best_match"))
        .select(
            "cluster_id",
            F.col("best_match.id").alias("id"),
            F.col("best_match.base_id").alias("base_id"),
        )
    )


def _extract_pair_side_ids(
    matches: DataFrame, candidates_only: bool = True
) -> DataFrame:
    """Extract distinct ``(cluster_id, id)`` from either side of each pair."""
    left, right = matches, matches
    if candidates_only:
        left = matches.where(F.col("record_type") == CANDIDATE)
        right = matches.where(F.col("base_record_type") == CANDIDATE)
    return (
        left.select("cluster_id", "id")
        .unionByName(right.select("cluster_id", F.col("base_id").alias("id")))
        .distinct()
    )


def _join_on_cluster_id(
    left: DataFrame, right: DataFrame, how: str = "inner"
) -> DataFrame:
    """Join on ``cluster_id``, treating a null ``cluster_id`` as one cluster."""
    joined = left.alias("left").join(
        right.alias("right"),
        F.col("left.cluster_id").eqNullSafe(F.col("right.cluster_id")),
        how,
    )
    return joined.drop(F.col("right.cluster_id")) if how != "left_anti" else joined


def select_best_matches_and_fallout(
    matches: DataFrame, baseline: DataFrame
) -> tuple[DataFrame, DataFrame]:
    """Select one match per cluster, and map the other candidates to it as fallout.

    Args:
        matches: Match pairs with a ``cluster_id``.
        baseline: The prepared baseline, which gives each ID its ``active`` state.

    Returns:
        ``(selected_matches, fallout)``. ``selected_matches`` has ``id`` and
        ``base_id``: the candidate that survives and the baseline ID it reuses, or
        null if it needs a new ID. ``fallout`` has ``id`` and ``duplicate_of``: each
        other candidate in the cluster, and the selected candidate it duplicates.
        Clusters with only baseline records have no selected match.

    Raises:
        ValueError: A cluster with candidates has no selected match, so its
            candidates would be in neither output. This happens when a cluster mixes
            baseline and candidate records without a candidate-baseline pair, or
            when two nomatch rows share a ``cluster_id``.
    """
    classified = _classify_clusters(add_base_active(matches, baseline)).cache()
    selected_matches = (
        _select_no_matches(classified)
        .unionByName(_select_best_inner_candidate(classified))
        .unionByName(_select_best_baseline_match(classified))
        .cache()
    )
    orphan_clusters = [
        row["cluster_id"]
        for row in _join_on_cluster_id(
            _extract_pair_side_ids(
                classified.where(F.col("_cluster_type") == "best_match")
            )
            .select("cluster_id")
            .distinct(),
            selected_matches,
            "left_anti",
        )
        .limit(5)
        .collect()
    ]
    if orphan_clusters:
        raise ValueError(
            "clusters have candidates but no candidate-baseline pair, or repeat a "
            "nomatch cluster_id, so no match can be selected, for example "
            f"{orphan_clusters}. Check matches/ for these cluster_ids."
        )
    # In candidate-only clusters, every other ID is fallout, whatever its record type.
    candidate_ids_by_cluster = _extract_pair_side_ids(
        classified.where(F.col("_cluster_type").isin("nomatch", "best_match"))
    ).unionByName(
        _extract_pair_side_ids(
            classified.where(F.col("_cluster_type") == "candidate_only"),
            candidates_only=False,
        )
    )
    fallout = (
        _join_on_cluster_id(
            candidate_ids_by_cluster,
            selected_matches.select("cluster_id", F.col("id").alias("duplicate_of")),
        )
        .where(~F.col("id").eqNullSafe(F.col("duplicate_of")))
        .select("id", "duplicate_of")
        .distinct()
    )
    return selected_matches.select("id", "base_id"), fallout


def select_candidate_clusters_and_map(
    matches: DataFrame,
) -> tuple[DataFrame, DataFrame]:
    """Select one surviving candidate per candidate-only cluster and build the full map.

    Args:
        matches: Match pairs from candidate-candidate matching (only
            ``candidate_candidate`` and ``nomatch`` rows).

    Returns:
        ``(selected_ids, candidate_cluster_map)``. ``selected_ids`` has ``id``
        for each cluster's surviving candidate. ``candidate_cluster_map`` has
        ``id``, ``selected_id``, and ``cluster_id`` for every input candidate
        (singletons and selected candidates map to themselves).

    Raises:
        ValueError: ``matches`` contains a cluster with non-candidate pairs or
            a repeated ``nomatch`` ``cluster_id``.
    """
    classified = _classify_clusters(matches).cache()
    unexpected_clusters = [
        row["cluster_id"]
        for row in classified.where(
            ~F.col("_cluster_type").isin("nomatch", "candidate_only")
        )
        .select("cluster_id")
        .distinct()
        .limit(5)
        .collect()
    ]
    if unexpected_clusters:
        raise ValueError(
            "candidate-candidate clusters may only contain candidate_candidate or "
            f"nomatch rows, found unexpected clusters {unexpected_clusters}"
        )
    selected_by_cluster = (
        _select_no_matches(classified)
        .unionByName(_select_best_inner_candidate(classified))
        .select("cluster_id", F.col("id").alias("selected_id"))
        .cache()
    )
    candidate_ids_by_cluster = _extract_pair_side_ids(
        classified.where(F.col("_cluster_type") == "nomatch")
    ).unionByName(
        _extract_pair_side_ids(
            classified.where(F.col("_cluster_type") == "candidate_only"),
            candidates_only=False,
        )
    )
    candidate_cluster_map = (
        _join_on_cluster_id(candidate_ids_by_cluster, selected_by_cluster)
        .select("id", "selected_id", "cluster_id")
        .distinct()
    )
    selected_ids = selected_by_cluster.select(F.col("selected_id").alias("id"))
    return selected_ids, candidate_cluster_map


def validate_candidate_cluster_map(
    candidate_cluster_map: DataFrame, candidates: DataFrame
) -> None:
    """Validate that ``candidate_cluster_map`` is well-formed and matches ``candidates``.

    Checks that ``id`` and ``selected_id`` are present and non-null, ``id`` is
    unique, every ``selected_id`` maps to itself, and the distinct
    ``selected_id`` values match ``candidates.id`` exactly.
    """
    missing_columns = {"id", "selected_id"} - set(candidate_cluster_map.columns)
    if missing_columns:
        raise ValueError(
            f"candidateClusterMap is missing required columns: {sorted(missing_columns)}"
        )
    counts = candidate_cluster_map.agg(
        F.count(F.lit(1)).alias("rows"),
        F.count("id").alias("non_null_ids"),
        F.count_distinct("id").alias("distinct_ids"),
        F.count("selected_id").alias("non_null_selected_ids"),
    ).first()
    null_ids = counts["rows"] - counts["non_null_ids"]
    repeated_ids = counts["non_null_ids"] - counts["distinct_ids"]
    null_selected_ids = counts["rows"] - counts["non_null_selected_ids"]
    if null_ids or repeated_ids or null_selected_ids:
        raise ValueError(
            f"candidateClusterMap has {null_ids} null ids, "
            f"{repeated_ids} repeated ids, and {null_selected_ids} null selected_ids"
        )
    selected_ids = candidate_cluster_map.select(
        F.col("selected_id").alias("id")
    ).distinct()
    self_mapped = candidate_cluster_map.where(
        F.col("id") == F.col("selected_id")
    ).select("id")
    non_self_selected = [
        row["id"]
        for row in selected_ids.join(self_mapped, "id", "left_anti").limit(5).collect()
    ]
    if non_self_selected:
        raise ValueError(
            "candidateClusterMap selected_ids must map to themselves, for example "
            f"{non_self_selected}"
        )
    candidate_ids = candidates.select("id")
    missing_from_candidates = [
        row["id"]
        for row in selected_ids.join(candidate_ids, "id", "left_anti")
        .limit(5)
        .collect()
    ]
    if missing_from_candidates:
        raise ValueError(
            "candidateClusterMap selected_ids are missing from input candidates, "
            f"for example {missing_from_candidates}"
        )
    unmapped_candidates = [
        row["id"]
        for row in candidate_ids.join(selected_ids, "id", "left_anti")
        .limit(5)
        .collect()
    ]
    if unmapped_candidates:
        raise ValueError(
            "input candidates are not selected_ids in candidateClusterMap, "
            f"for example {unmapped_candidates}"
        )


def compose_fallout_with_candidate_cluster_map(
    selected_matches: DataFrame,
    fallout: DataFrame,
    candidate_cluster_map: DataFrame,
) -> DataFrame:
    """Compose candidate-baseline ``fallout`` with a prior candidate-candidate map.

    Every non-selected candidate from candidate-candidate maps transitively to
    the surviving candidate selected in candidate-baseline: if ``c4`` mapped to
    ``c3`` in candidate-candidate and ``c3`` fell out to ``c1`` in
    candidate-baseline, the composed fallout maps ``c4`` to ``c1``.
    """
    cb_resolution = selected_matches.select(
        F.col("id").alias("_cb_id"),
        F.col("id").alias("duplicate_of"),
    ).unionByName(
        fallout.select(
            F.col("id").alias("_cb_id"),
            F.col("duplicate_of"),
        )
    )
    cc_duplicates = candidate_cluster_map.where(
        F.col("id") != F.col("selected_id")
    ).select("id", "selected_id")
    resolved_cc_fallout = cc_duplicates.join(
        cb_resolution,
        cc_duplicates["selected_id"] == cb_resolution["_cb_id"],
        "inner",
    ).select(cc_duplicates["id"], cb_resolution["duplicate_of"])
    return (
        fallout.select("id", "duplicate_of").unionByName(resolved_cc_fallout).distinct()
    )

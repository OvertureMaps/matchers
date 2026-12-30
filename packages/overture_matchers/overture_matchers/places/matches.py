# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Accepted place pairs, their clusters and the NO_MATCH rows of ``matches``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from overture_core.uuids_sql import generate_uuid4_sql
from pyspark.sql import Window
from pyspark.sql import functions as F

from overture_matchers.clustering import (
    BASELINE_BASELINE,
    CANDIDATE_BASELINE,
    CANDIDATE_CANDIDATE,
    MATCH,
    MATCH_RESULT_COLUMNS,
    NO_MATCH,
    compute_connected_components,
)
from overture_matchers.places.selection import add_base_active
from overture_matchers.prematch import BASELINE, CANDIDATE

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame


def select_accepted_pairs(
    scores: DataFrame, history_pairs: DataFrame | None = None
) -> DataFrame:
    """Select scored pairs and optional history pairs with ``prediction`` of at least 1.

    Args:
        scores: Scored pairs, with at least the scored-pair columns.
        history_pairs: Optional history pairs, with the scored-pair columns.

    Returns:
        Accepted pairs with the eight scored-pair columns cast to their
        expected types.
    """
    scored_pair_column_types = {
        "id": "string",
        "record_type": "string",
        "base_id": "string",
        "base_record_type": "string",
        "composite_score": "double",
        "prediction": "int",
        "provider": "string",
        "base_provider": "string",
    }
    columns = [
        F.col(column_name).cast(column_type).alias(column_name)
        for column_name, column_type in scored_pair_column_types.items()
    ]
    selected = scores.select(*columns)
    if history_pairs is not None:
        selected = selected.unionByName(history_pairs.select(*columns))
    return selected.where(F.col("prediction") >= 1)


def extract_accepted_pairs_from_matches(matches: DataFrame) -> DataFrame:
    """Project accepted ``match`` rows from ``matches`` back to the scored-pair schema."""
    return select_accepted_pairs(
        matches.where(F.col("match_type") == MATCH).withColumn("prediction", F.lit(1))
    )


def _classify_match_sub_type(
    pair_id: Column, record_type: Column, base_record_type: Column
) -> Column:
    """Classify the pair's sub-type, raising on an unknown record type."""
    return (
        F.when(
            ((record_type == CANDIDATE) & (base_record_type == BASELINE))
            | ((record_type == BASELINE) & (base_record_type == CANDIDATE)),
            CANDIDATE_BASELINE,
        )
        .when(
            (record_type == BASELINE) & (base_record_type == BASELINE),
            BASELINE_BASELINE,
        )
        .when(
            (record_type == CANDIDATE) & (base_record_type == CANDIDATE),
            CANDIDATE_CANDIDATE,
        )
        .otherwise(
            F.raise_error(
                F.format_string(
                    "unknown record types for id %s: %s, %s",
                    pair_id,
                    record_type,
                    base_record_type,
                )
            )
        )
    )


def _require_non_null_score(pair_id: Column, composite_score: Column) -> Column:
    """Return ``composite_score`` as non-nullable, raising on a null."""
    # coalesce is non-nullable when its last argument is. raise_error fires first.
    checked = F.when(
        composite_score.isNull(),
        F.raise_error(F.format_string("null composite_score for id %s", pair_id)),
    )
    return F.coalesce(checked.otherwise(composite_score), F.lit(0.0))


def _build_match_rows(
    accepted_pairs: DataFrame, cluster_id: Column | None = None
) -> DataFrame:
    """Build one MATCH row per accepted pair, defaulting ``cluster_id`` to ``id``."""
    should_swap = (F.col("record_type") == BASELINE) & (
        F.col("base_record_type") == CANDIDATE
    )
    sides = {}
    for left_column, right_column in (
        ("id", "base_id"),
        ("record_type", "base_record_type"),
        ("provider", "base_provider"),
    ):
        sides[left_column] = F.when(should_swap, F.col(right_column)).otherwise(
            F.col(left_column)
        )
        sides[right_column] = F.when(should_swap, F.col(left_column)).otherwise(
            F.col(right_column)
        )
    sub_type = _classify_match_sub_type(
        F.col("id"),
        F.col("record_type"),
        F.col("base_record_type"),
    )
    columns = {
        **sides,
        "composite_score": _require_non_null_score(
            F.col("id"), F.col("composite_score")
        ),
        "cluster_id": sides["id"] if cluster_id is None else cluster_id,
        # Always MATCH. Deriving it from the data keeps it nullable in the
        # written schema, where a literal would be folded to non-nullable.
        "match_type": F.when(sub_type.isNotNull(), F.lit(MATCH)),
        "match_sub_type": sub_type,
        "base_active": F.lit(1),
    }
    return accepted_pairs.select(
        *(
            columns[column_name].alias(column_name)
            for column_name in MATCH_RESULT_COLUMNS
        )
    )


def build_clustered_match_rows(
    accepted_pairs: DataFrame, components: DataFrame
) -> DataFrame:
    """Build one MATCH row per accepted pair, in the cluster of its ``id``.

    Blocking self-joins on ``id < base_id``, so baseline-candidate pairs can
    arrive with the baseline record on the ``id`` side. This function swaps
    those pairs so candidates always land on ``id`` and baseline records on
    ``base_id``, as downstream ID selection expects.

    Args:
        accepted_pairs: Accepted pairs, in the scored-pair columns.
        components: ``id`` and ``component`` for every ID in ``accepted_pairs``.

    Returns:
        ``matches`` rows for all accepted pairs.
    """
    joined = accepted_pairs.join(components, "id")
    return _build_match_rows(joined, F.col("component").cast("string"))


def build_no_match_rows(candidates: DataFrame, accepted_pairs: DataFrame) -> DataFrame:
    """Build one NO_MATCH row, in a new random cluster, per unpaired candidate.

    Args:
        candidates: Candidates with ``id`` and ``provider``.
        accepted_pairs: Accepted pairs. A candidate ID on either side counts as
            paired.

    Returns:
        ``matches`` rows without a baseline side and a score of 0.
    """
    paired_ids = (
        accepted_pairs.where(F.col("record_type") == CANDIDATE)
        .select("id")
        .union(
            accepted_pairs.where(F.col("base_record_type") == CANDIDATE).select(
                F.col("base_id").alias("id")
            )
        )
    )
    columns = {
        "id": F.col("id"),
        "provider": F.col("provider"),
        "record_type": F.lit(CANDIDATE),
        "base_id": F.lit(None).cast("string"),
        "base_provider": F.lit(None).cast("string"),
        "base_record_type": F.lit(None).cast("string"),
        "composite_score": F.lit(0.0),
        "cluster_id": F.expr(generate_uuid4_sql(engine="spark")),
        "match_type": F.lit(NO_MATCH),
        "match_sub_type": F.lit(NO_MATCH),
        "base_active": F.lit(1),
    }
    return (
        candidates.select("id", "provider")
        .join(paired_ids, "id", "left_anti")
        .select(
            *(
                columns[column_name].alias(column_name)
                for column_name in MATCH_RESULT_COLUMNS
            )
        )
    )


def build_match_results(accepted_pairs: DataFrame, candidates: DataFrame) -> DataFrame:
    """Build the ``matches`` output from clustered pairs and unpaired candidates.

    Args:
        accepted_pairs: Accepted pairs, in the scored-pair columns.
        candidates: Every candidate, with ``id`` and ``provider``.

    Returns:
        NO_MATCH rows, then MATCH rows. Unpaired baseline records don't get a row.
    """
    edges = accepted_pairs.select(
        F.col("id").alias("src"), F.col("base_id").alias("dst")
    )
    return build_no_match_rows(candidates, accepted_pairs).unionByName(
        build_clustered_match_rows(accepted_pairs, compute_connected_components(edges))
    )


def build_linkage_match_results(
    accepted_pairs: DataFrame, candidates: DataFrame, baseline: DataFrame
) -> DataFrame:
    """Build linkage ``matches``: one row per input candidate.

    Matched candidates keep their single best baseline match (preferring active
    baseline records, then highest ``composite_score``, then descending
    ``base_id`` and ``base_provider``) without running GraphFrames. Unmatched
    candidates get a ``nomatch`` row with a null ``base_id``.
    """
    match_rows = _build_match_rows(accepted_pairs)
    ranking = Window.partitionBy("id").orderBy(
        F.col("base_active").desc(),
        F.col("composite_score").desc(),
        F.col("base_id").desc_nulls_last(),
        F.col("base_provider").desc_nulls_last(),
    )
    best_matches = (
        add_base_active(match_rows, baseline)
        .withColumn("_rank", F.row_number().over(ranking))
        .where(F.col("_rank") == 1)
        .select(*MATCH_RESULT_COLUMNS)
    )
    return build_no_match_rows(candidates, accepted_pairs).unionByName(best_matches)

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""GERS ID assignment for selected matches."""

from __future__ import annotations

from typing import TYPE_CHECKING

from overture_core.uuids_sql import generate_uuid4_sql
from pyspark.sql import functions as F

from overture_matchers.core import io

if TYPE_CHECKING:
    from pyspark.sql import DataFrame

ID_MAP = "idMap"


def check_candidate_ids_are_unique(candidates: DataFrame) -> None:
    """Raise if a candidate ``id`` is null or repeats.

    The join on ``id`` would drop null IDs, and give repeated IDs the same baseline ID.
    """
    counts = candidates.agg(
        F.count(F.lit(1)).alias("rows"),
        F.count_distinct("id").alias("distinct_ids"),
        F.count("id").alias("non_null_ids"),
    ).first()
    null_ids = counts["rows"] - counts["non_null_ids"]
    repeated_ids = counts["non_null_ids"] - counts["distinct_ids"]
    if null_ids or repeated_ids:
        raise ValueError(
            f"candidates have {null_ids} rows with a null ID and {repeated_ids} extra rows "
            "for repeated IDs"
        )


def assign_ids(
    candidates: DataFrame,
    selected_matches: DataFrame,
    provider: str,
    feature_type: str,
    output_path: str | None = None,
) -> DataFrame:
    """Give each selected candidate its baseline ID, or a new UUID if it has none.

    If a candidate is not in ``selected_matches``, we drop it. We checkpoint the
    rows before writing ``idMap``, so ``idMap`` and the returned rows have the same
    UUIDs.

    Args:
        candidates: Raw candidates.
        selected_matches: ``id`` and ``base_id`` of each selected match.
        provider: The provider written to the result.
        feature_type: Feature type of the ``idMap`` folder.
        output_path: Run folder for ``idMap``, or None to stay in memory. With a
            run folder, the SparkContext needs a checkpoint directory.

    Returns:
        The selected candidates with their assigned ``id`` and ``provider``.

    Raises:
        ValueError: A candidate ``id`` is null or repeats.
    """
    check_candidate_ids_are_unique(candidates)
    assigned = (
        candidates.alias("candidates")
        .join(
            selected_matches.alias("selected_matches"),
            F.col("candidates.id") == F.col("selected_matches.id"),
        )
        .select(
            "candidates.*",
            F.coalesce(
                "selected_matches.base_id", F.expr(generate_uuid4_sql(engine="spark"))
            ).alias("assigned_id"),
        )
    )
    if output_path is None:
        assigned = assigned.cache()
    else:
        assigned = assigned.checkpoint()
        io.write_output(
            output_path, ID_MAP, feature_type, assigned.select("id", "assigned_id")
        )
    return (
        assigned.withColumn("id", F.col("assigned_id"))
        .drop("assigned_id")
        .withColumn("provider", F.lit(provider))
    )

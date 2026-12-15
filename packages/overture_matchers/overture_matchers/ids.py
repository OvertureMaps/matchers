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
    output_path: str,
    mint_new_ids: bool = True,
) -> DataFrame:
    """Give each selected candidate its baseline ID, or a new UUID if it has none.

    If a candidate is not in ``selected_matches``, we drop it when ``mint_new_ids``
    is true. When ``mint_new_ids`` is false (linkage mode), unmatched candidates
    keep a null ``id`` instead of minting a new UUID. The returned rows join the
    candidates to the written ``idMap``, so ``idMap`` and the returned rows have
    the same UUIDs. A cached ``idMap`` could not promise this, because Spark draws
    new UUIDs when it recomputes an evicted partition.

    Args:
        candidates: Raw candidates.
        selected_matches: ``id`` and ``base_id`` of each selected match.
        provider: The provider written to the result.
        feature_type: Feature type of the ``idMap`` folder.
        output_path: Run folder for ``idMap``.
        mint_new_ids: Whether unmatched candidates receive a new UUID.

    Returns:
        The selected candidates with their assigned ``id`` and ``provider``.

    Raises:
        ValueError: A candidate ``id`` is null or repeats.
    """
    check_candidate_ids_are_unique(candidates)
    join_how = "inner" if mint_new_ids else "left"
    assigned_id = (
        F.coalesce("base_id", F.expr(generate_uuid4_sql(engine="spark")))
        if mint_new_ids
        else F.col("base_id").cast("string")
    )
    id_map = (
        candidates.select("id")
        .join(selected_matches.select("id", "base_id"), "id", join_how)
        .select("id", assigned_id.alias("assigned_id"))
    )
    id_map = io.checkpoint(id_map, output_path, ID_MAP, feature_type)
    return (
        candidates.join(id_map, "id")
        .select(
            *(
                F.col("assigned_id").alias("id") if column == "id" else column
                for column in candidates.columns
            )
        )
        .withColumn("provider", F.lit(provider))
    )

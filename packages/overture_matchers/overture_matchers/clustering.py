# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Match-result vocabulary and connected components over accepted pairs."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from overture_matchers.prematch import BASELINE, CANDIDATE

MATCH = "match"
NO_MATCH = "nomatch"
BASELINE_BASELINE = f"{BASELINE}_{BASELINE}"
CANDIDATE_CANDIDATE = f"{CANDIDATE}_{CANDIDATE}"
CANDIDATE_BASELINE = f"{CANDIDATE}_{BASELINE}"
MATCH_RESULT_COLUMNS = (
    "id",
    "provider",
    "record_type",
    "base_id",
    "base_provider",
    "base_record_type",
    "composite_score",
    "cluster_id",
    "match_type",
    "match_sub_type",
    "base_active",
)


def compute_connected_components(edges: DataFrame) -> DataFrame:
    """Compute the connected component of every vertex in ``edges``.

    Runs GraphFrames ``connectedComponents`` through py4j using the
    GraphFrames 0.11.0 bundled with Sedona 1.9.1, with local checkpoints
    enabled so Spark does not require a checkpoint directory.

    Args:
        edges: ``src`` and ``dst`` vertex IDs.

    Returns:
        ``id`` and ``component``, a long shared by the vertices of one
        component. Its value depends on the vertices' partition order, so
        compare components by membership.
    """
    spark = edges.sparkSession
    vertices = (
        edges.select(F.col("src").alias("id"))
        .union(edges.select(F.col("dst").alias("id")))
        .distinct()
    )
    jvm = spark._jvm  # noqa: SLF001
    assert jvm is not None
    graph = jvm.org.graphframes.GraphFrame(
        vertices._jdf,  # noqa: SLF001
        edges._jdf,  # noqa: SLF001
    )
    return DataFrame(
        graph.connectedComponents().setUseLocalCheckpoints(True).run(),
        spark,
    )

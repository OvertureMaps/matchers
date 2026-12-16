# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Build spatial candidate pairs and filter them with the blocking model.

Union candidates without history with the whole baseline, then self-join within
the model's radius. The blocking booster scores each pair on a few cheap
features. Keep only pairs above its threshold for scoring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyspark.sql import functions as F

from overture_matchers.places import features
from overture_matchers.prematch import BASELINE, CANDIDATE

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyspark.sql import Column, DataFrame, SparkSession

    from overture_matchers.places.model import PlacesModel

# Columns each side carries into scoring.
PAIR_COLUMNS = (
    "longitude",
    "latitude",
    "house_number",
    "address",
    "address_clean",
    "address_clean_tokens",
    "country",
    "normalized_phone",
    "name",
    "name_clean",
    "name_clean_tokens",
    "name_clean_stripped",
    "name_clean_stripped_tokens",
    "taxonomy_primary",
    "website_domains",
    "website_urls",
)
RECORD_KEY = ("id", "provider")
SHUFFLE_PARTITIONS_CONF = "spark.sql.shuffle.partitions"
DEFAULT_SHUFFLE_PARTITIONS = "1920"
SPATIAL_PARTITIONS_PER_CORE = 20
# Session settings ``get_spatial_blocking_pairs`` needs so Sedona partitions
# and indexes the unexpanded right side of the distance join.
SPATIAL_JOIN_CONF = {
    "sedona.join.spatitionside": "right",
    "sedona.join.indexbuildside": "right",
}


def set_default_shuffle_partitions(spark: SparkSession) -> None:
    """Set ``spark.sql.shuffle.partitions`` to 1,920 unless the session sets it."""
    session_conf = spark._jsparkSession.sessionState().conf()  # noqa: SLF001
    if not session_conf.contains(SHUFFLE_PARTITIONS_CONF):
        spark.conf.set(SHUFFLE_PARTITIONS_CONF, DEFAULT_SHUFFLE_PARTITIONS)


def repartition_by_pair_key(df: DataFrame, num_partitions: int) -> DataFrame:
    """Hash-partition ``df`` on both sides' ``id`` and ``provider``."""
    return df.repartition(
        num_partitions, F.expr("xxhash64(id, provider, base_id, base_provider)")
    )


def get_spatial_blocking_pairs(
    records: DataFrame,
    carried_columns: list[str],
    radius_meters: float,
    num_partitions: int,
    right_records: DataFrame | None = None,
) -> DataFrame:
    """Get pairs of records closer than ``radius_meters``.

    When ``right_records`` is omitted, self-joins ``records`` and keeps pairs
    ordered by ``id < base_id``. When ``right_records`` is given, spatial-joins
    ``records`` on the left against ``right_records`` on the right in role order
    (without an ``id < base_id`` filter). Because greedy fuzzy token features
    depend on input order, a pair oriented in role order can score differently
    from the same pair oriented by ID.

    Keep the distance test as ``ST_DistanceSphere(a, b) < radius``. Otherwise
    Sedona plans a cartesian product instead of a distance join. The session
    needs ``SPATIAL_JOIN_CONF``.

    Args:
        records: Left-side records with ``id``, ``provider``, ``longitude``,
            ``latitude`` and ``carried_columns``.
        carried_columns: Columns to carry to both sides of each pair.
        radius_meters: Radius in meters.
        num_partitions: Partitions of the records going into the join.
        right_records: Optional right-side records for candidate-to-baseline
            linkage.

    Returns:
        DataFrame with ``id``, ``provider``, ``base_id``, ``base_provider``,
        ``geo_distance``, and each carried column on the left and as
        ``base_<name>`` on the right.
    """
    selected_columns = [
        *RECORD_KEY,
        F.expr("ST_Point(longitude, latitude)").alias("geometry"),
        *carried_columns,
    ]
    left_points = records.select(*selected_columns).repartition(num_partitions)
    distance = F.expr("ST_DistanceSphere(s.geometry, t.geometry)")
    if right_records is None:
        right_points = left_points
        join_condition = (distance < radius_meters) & (F.col("s.id") < F.col("t.id"))
    else:
        right_points = right_records.select(*selected_columns).repartition(
            num_partitions
        )
        join_condition = distance < radius_meters
    return (
        left_points.alias("s")
        .join(right_points.alias("t"), join_condition, "inner")
        .select(
            F.col("s.id").alias("id"),
            F.col("s.provider").alias("provider"),
            F.col("t.id").alias("base_id"),
            F.col("t.provider").alias("base_provider"),
            distance.alias(features.GEO_DISTANCE),
            *[
                column
                for column_name in carried_columns
                for column in (
                    F.col(f"s.{column_name}").alias(column_name),
                    F.col(f"t.{column_name}").alias(f"base_{column_name}"),
                )
            ],
        )
    )


def prune_blocking_pairs(
    spatial_pairs: DataFrame,
    model: PlacesModel,
    score_pairs: Callable[[list[Column]], Column],
) -> DataFrame:
    """Score spatial pairs and return the keys that meet the blocking threshold.

    Args:
        spatial_pairs: Spatial pairs from ``get_spatial_blocking_pairs``.
        model: Blocking model configuration (feature order and threshold).
        score_pairs: Function that scores each pair from its feature columns.

    Returns:
        DataFrame of ``id``, ``provider``, ``base_id``, and ``base_provider``.
    """
    feature_columns: list[Column] = [
        features.BLOCKING_FEATURES[feature_name]()
        for feature_name in model.blocking_features
    ]
    scored_keys = spatial_pairs.select(
        "id",
        "provider",
        "base_id",
        "base_provider",
        score_pairs(feature_columns).alias("score"),
    )
    surviving_keys = scored_keys.filter(
        F.col("score") >= model.blocking_threshold
    ).drop("score")
    return surviving_keys


def _tag_blocking_records(records: DataFrame, record_type: str) -> DataFrame:
    return records.select(*RECORD_KEY, *PAIR_COLUMNS).withColumn(
        "record_type", F.lit(record_type)
    )


def _block_pairs(
    left_records: DataFrame,
    right_records: DataFrame | None,
    model: PlacesModel,
    compute_name_idf: Callable[[Column], Column],
    score_pairs: Callable[[list[Column]], Column],
) -> DataFrame:
    spark = left_records.sparkSession
    shuffle_partitions = int(spark.conf.get(SHUFFLE_PARTITIONS_CONF))
    num_spatial_partitions = (
        spark.sparkContext.defaultParallelism * SPATIAL_PARTITIONS_PER_CORE
    )

    feature_inputs = [
        column_name
        for feature_name in model.blocking_features
        for column_name in features.BLOCKING_FEATURE_INPUTS[feature_name]
    ]
    needs_idf = features.NAME_IDF in feature_inputs
    carried_columns = list(dict.fromkeys(feature_inputs))

    def add_name_idf(records: DataFrame) -> DataFrame:
        return (
            records.withColumn(
                features.NAME_IDF, compute_name_idf(F.col("name_clean_tokens"))
            )
            if needs_idf
            else records
        )

    spatial_pairs = get_spatial_blocking_pairs(
        add_name_idf(left_records),
        carried_columns,
        model.blocking_radius_meters,
        num_spatial_partitions,
        right_records=None if right_records is None else add_name_idf(right_records),
    )

    surviving_keys = prune_blocking_pairs(spatial_pairs, model, score_pairs)

    output_columns = [*RECORD_KEY, "record_type", *PAIR_COLUMNS]
    right_side = left_records if right_records is None else right_records
    joined = (
        surviving_keys.alias("pairs")
        .join(
            left_records.alias("left"),
            (F.col("left.id") == F.col("pairs.id"))
            & F.col("left.provider").eqNullSafe(F.col("pairs.provider")),
        )
        .join(
            right_side.alias("right"),
            (F.col("right.id") == F.col("pairs.base_id"))
            & F.col("right.provider").eqNullSafe(F.col("pairs.base_provider")),
        )
        .select(
            *[
                F.col(f"right.{column_name}").alias(f"base_{column_name}")
                for column_name in output_columns
            ],
            *[F.col(f"left.{column_name}") for column_name in output_columns],
        )
    )
    return repartition_by_pair_key(joined, shuffle_partitions)


def get_blocking_pairs(
    candidates: DataFrame,
    baseline: DataFrame,
    model: PlacesModel,
    compute_name_idf: Callable[[Column], Column],
    score_pairs: Callable[[list[Column]], Column],
) -> DataFrame:
    """Get conflation pairs that pass blocking, with columns from both sides.

    Unions ``candidates`` and ``baseline`` and self-joins on ``id < base_id``.

    Args:
        candidates: Candidates without history matches, from setup.
        baseline: Baseline records, including inactive ones.
        model: Blocking model configuration.
        compute_name_idf: Function mapping name tokens to IDF weights.
        score_pairs: Function that scores each pair from its feature columns.

    Returns:
        DataFrame with ``base_``-prefixed columns for the right side followed
        by the same columns for the left side (``id``, ``provider``,
        ``record_type``, and ``PAIR_COLUMNS``). Checkpoint the result so
        blocking runs once.
    """
    unioned = _tag_blocking_records(candidates, CANDIDATE).unionByName(
        _tag_blocking_records(baseline, BASELINE)
    )
    return _block_pairs(unioned, None, model, compute_name_idf, score_pairs)


def get_linkage_blocking_pairs(
    candidates: DataFrame,
    baseline: DataFrame,
    model: PlacesModel,
    compute_name_idf: Callable[[Column], Column],
    score_pairs: Callable[[list[Column]], Column],
) -> DataFrame:
    """Get candidate-to-baseline pairs that pass blocking for linkage mode.

    Spatial-joins ``candidates`` on the left against ``baseline`` on the right
    in role order (candidate as ``id``, baseline as ``base_id``), excluding
    candidate-candidate and baseline-baseline pairs. Because greedy fuzzy token
    features depend on input order, pairs can score differently here than under
    conflation's ``id < base_id`` order.
    """
    return _block_pairs(
        _tag_blocking_records(candidates, CANDIDATE),
        _tag_blocking_records(baseline, BASELINE),
        model,
        compute_name_idf,
        score_pairs,
    )

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Score blocking pairs with the places matcher model.

Computes the scoring features the model expects and runs the booster to add
Spark ML vector columns: ``features`` (feature values with nulls as NaN),
``rawPrediction`` (``[-margin, margin]``), and ``probability``
(``[1 - p, p]``). Sets ``composite_score`` to ``p`` and ``prediction`` to 1
when ``p`` reaches the model threshold.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pyspark.ml.functions import array_to_vector
from pyspark.sql import functions as F

from overture_matchers.places import features
from overture_matchers.places.model import MARGIN_COLUMN, PROBABILITY_COLUMN

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame


@dataclass(frozen=True)
class PlacesPairScorer:
    """Configuration and worker callbacks for scoring candidate place pairs.

    Attributes:
        feature_order: Feature names in the order the model expects.
        prediction_threshold: Minimum probability for a pair to be predicted as
            a match.
        get_token_idf_lookups: Return the token IDF lookups on workers.
        compute_unique_name_bin: Return the H3 resolution-5 name-frequency bin
            (0, 1, or 2) from a place's name, latitude, and longitude.
        predict_scores: Return a struct of ``MARGIN_COLUMN`` and
            ``PROBABILITY_COLUMN`` given the feature columns in
            ``feature_order``.
    """

    feature_order: tuple[str, ...]
    prediction_threshold: float
    get_token_idf_lookups: Callable[[], features.TokenIdfLookups]
    compute_unique_name_bin: Callable[[Column, Column, Column], Column]
    predict_scores: Callable[[list[Column]], Column]

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        get_token_idf_lookups: Callable[[], features.TokenIdfLookups],
        compute_unique_name_bin: Callable[[Column, Column, Column], Column],
        predict_scores: Callable[[list[Column]], Column],
    ) -> PlacesPairScorer:
        """Build a scorer from parsed model config and worker callbacks.

        Raises:
            ValueError: If ``feature_order`` asks for a feature that
                ``features.py`` does not define.
        """
        feature_order = tuple(config["feature_order"])
        unknown_features = [
            feature_name
            for feature_name in feature_order
            if feature_name not in features.SCORING_FEATURES
        ]
        if unknown_features:
            raise ValueError(
                f"scoring feature_order needs {unknown_features}, but features.py "
                f"produces only {sorted(features.SCORING_FEATURES)}"
            )
        return cls(
            feature_order=feature_order,
            prediction_threshold=float(config["prediction_threshold"]),
            get_token_idf_lookups=get_token_idf_lookups,
            compute_unique_name_bin=compute_unique_name_bin,
            predict_scores=predict_scores,
        )

    @property
    def scoring_features(self) -> list[features.ScoringFeature]:
        """Return the model's features in ``feature_order``."""
        return [features.SCORING_FEATURES[name] for name in self.feature_order]

    @property
    def needs_embeddings(self) -> bool:
        """Return True when the model reads an embedding column.

        The scorer loads the embedding cache only when this is True.
        """
        vector_columns = {vector_column for vector_column, *_ in _EMBEDDING_SPECS}
        return any(
            column in vector_columns
            for feature in self.scoring_features
            for column in feature.input_columns
        )

    @property
    def needs_unique_name_bin(self) -> bool:
        """Return True when the model uses the unique-name H3 bin feature."""
        return any(
            feature.kind == "unique_name_bin" for feature in self.scoring_features
        )


# The cache row of an embedding: a SHA-256 of the normalized text, keyed by field type.
EMBEDDING_CACHE_FIELD_TYPE = "field_type"
EMBEDDING_CACHE_HASH = "input_hash"
EMBEDDING_CACHE_VECTOR = "embedding"


def _normalize_name_for_hash(name: Column) -> Column:
    return F.trim(F.lower(name))


def _normalize_taxonomy_for_hash(taxonomy: Column) -> Column:
    return F.regexp_replace(taxonomy, "_", " ")


# Feature column, text column, cache field type and hash normalization.
_EMBEDDING_SPECS = (
    ("name_vector", "name", "name", _normalize_name_for_hash),
    (
        "taxonomy_vector",
        "taxonomy_primary",
        "taxonomy",
        _normalize_taxonomy_for_hash,
    ),
)


def _compute_text_hash(text: Column) -> Column:
    """Return the SHA-256 hex digest of ``text``, or null if it is null or blank."""
    return F.when(
        F.isnull(text) | (F.length(F.trim(text)) == 0), F.lit(None).cast("string")
    ).otherwise(F.sha2(text, 256))


def _attach_cached_embeddings(
    pairs: DataFrame, embeddings_cache: DataFrame
) -> DataFrame:
    """Join cached name and taxonomy embeddings onto both sides of each pair.

    Missing cache entries produce null embeddings.
    """
    for vector_column, text_column, field_type, normalize_text in _EMBEDDING_SPECS:
        hash_columns = {
            side_prefix: f"_{side_prefix}{vector_column}_hash"
            for side_prefix in ("", "base_")
        }
        for side_prefix, hash_column in hash_columns.items():
            pairs = pairs.withColumn(
                hash_column,
                _compute_text_hash(normalize_text(F.col(side_prefix + text_column))),
            )
        needed_hashes = (
            pairs.select(F.col(hash_columns[""]).alias("hash"))
            .unionByName(pairs.select(F.col(hash_columns["base_"]).alias("hash")))
            .filter(F.isnotnull(F.col("hash")))
            .distinct()
        )
        # One vector per hash, so a cache holding a hash twice cannot duplicate
        # pairs. The smallest vector wins, so reruns agree.
        embeddings = (
            embeddings_cache.filter(F.col(EMBEDDING_CACHE_FIELD_TYPE) == field_type)
            .select(
                F.col(EMBEDDING_CACHE_HASH).cast("string").alias("hash"),
                F.col(EMBEDDING_CACHE_VECTOR).cast("binary").alias("vector"),
            )
            .join(needed_hashes, "hash")
            .groupBy("hash")
            .agg(F.min("vector").alias("vector"))
        )
        if field_type == "taxonomy":
            embeddings = F.broadcast(embeddings)
        for side_prefix, hash_column in hash_columns.items():
            pairs = pairs.join(
                embeddings.select(
                    F.col("hash").alias(hash_column),
                    F.col("vector").alias(side_prefix + vector_column),
                ),
                hash_column,
                "left",
            ).drop(hash_column)
    return pairs


def _build_scoring_feature_column(
    feature: features.ScoringFeature, udf_column: str, scorer: PlacesPairScorer
) -> Column:
    if feature.kind == "python_udf":
        column = F.col(f"{udf_column}.{feature.name}")
    elif feature.kind == "unique_name_bin":
        column = features.calculate_unique_name_h3_cell_count_bin(
            scorer.compute_unique_name_bin
        )
    else:
        assert feature.build_column is not None
        column = feature.build_column()
    return column.alias(feature.name)


def score_pairs(
    pairs: DataFrame,
    scorer: PlacesPairScorer,
    embeddings_cache: DataFrame | None,
) -> DataFrame:
    """Compute scoring features and model predictions for each blocking pair.

    Args:
        pairs: Blocking pairs DataFrame.
        scorer: Scoring model configuration and callbacks.
        embeddings_cache: Cached name and taxonomy embeddings. Required when
            the model uses cosine features, and unread otherwise.

    Returns:
        ``pairs`` with one column per scoring feature, followed by ``features``,
        ``rawPrediction``, ``probability``, ``prediction`` (int), and
        ``composite_score`` (match probability).
    """
    feature_order = scorer.feature_order
    udf_column = "_python_udf_features"
    scored = pairs
    if scorer.needs_embeddings:
        assert embeddings_cache is not None
        scored = _attach_cached_embeddings(scored, embeddings_cache)
    udf_features = [f for f in scorer.scoring_features if f.kind == "python_udf"]
    if udf_features:
        scored = scored.withColumn(
            udf_column,
            features.compute_python_udf_features(
                udf_features, scorer.get_token_idf_lookups
            ),
        )
    feature_columns = [
        _build_scoring_feature_column(feature, udf_column, scorer)
        for feature in scorer.scoring_features
    ]
    # Selecting only the input columns drops the helper columns added above.
    scored = scored.select(
        *[
            column_name
            for column_name in pairs.columns
            if column_name not in feature_order
        ],
        *feature_columns,
    )
    output_column = "_model_output"
    margin = F.col(f"{output_column}.{MARGIN_COLUMN}")
    probability = F.col(f"{output_column}.{PROBABILITY_COLUMN}")
    nan = F.lit(float("nan"))
    feature_values = [
        F.coalesce(F.col(feature_name).cast("double"), nan)
        for feature_name in feature_order
    ]
    return (
        scored.withColumn(
            output_column,
            scorer.predict_scores(
                [F.col(feature_name) for feature_name in feature_order]
            ),
        )
        .withColumn("features", array_to_vector(F.array(*feature_values)))
        .withColumn("rawPrediction", array_to_vector(F.array(-margin, margin)))
        .withColumn(
            "probability",
            array_to_vector(F.array(F.lit(1.0) - probability, probability)),
        )
        .withColumn(
            "prediction", (probability >= scorer.prediction_threshold).cast("int")
        )
        .withColumn("composite_score", probability)
        .drop(output_column)
    )

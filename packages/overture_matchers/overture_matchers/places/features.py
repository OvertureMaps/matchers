# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Build place-pair features for blocking and scoring.

Each feature reads the left side from its column name and the right side from
``base_<name>``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from pyspark.sql import Column
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DataType,
    DoubleType,
    IntegerType,
    StructField,
    StructType,
)

from overture_matchers.places import similarity

if TYPE_CHECKING:
    from pyspark.sql import Row

# This column is supplied by the spatial join during blocking
GEO_DISTANCE = "geo_distance"
# Also supplied by blocking
NAME_IDF = "name_idf"


class TokenIdfLookups(NamedTuple):
    """Token IDF lookup functions used by Python UDF scoring features.

    Attributes:
        compute_name_idf: Return the IDF weight for a name token.
        compute_address_idf: Return the IDF weight for an address token.
    """

    compute_name_idf: Callable[[str], float]
    compute_address_idf: Callable[[str], float]


class CandidatePairRow:
    """Class for a candidate pair row (just one row!) and the shared token IDF lookups.

    Each Python UDF feature receives a ``CandidatePairRow`` in ``feature_function``.

    Attributes:
        pair_row: Spark ``Row`` with left columns ``x`` and right columns ``base_x``.
        token_idf_lookups: Token IDF lookup functions shared across features.
    """

    def __init__(self, pair_row: Row, token_idf_lookups: TokenIdfLookups):
        """Store the pair row and the token IDF lookups."""
        self.pair_row = pair_row
        self.token_idf_lookups = token_idf_lookups

    def get_column_pair(self, column: str) -> tuple[Any, Any]:
        """Read ``column`` from both sides of the pair.

        Args:
            column: Column name without the ``base_`` prefix.

        Returns:
            Tuple of ``(left_value, right_value)``.
        """
        return self.pair_row[column], self.pair_row[f"base_{column}"]

    @cached_property
    def name_similarity(self) -> float:
        """Compute the normalized similarity of the two clean names.

        Returns:
            Similarity score for ``name_clean`` on both sides.
        """
        return similarity.compute_normalized_similarity(
            *self.get_column_pair("name_clean")
        )

    @property
    def name_difference(self) -> float:
        """Compute how much the two clean names differ.

        Returns:
            ``1.0 - name_similarity``, so 0.0 for identical names.
        """
        return 1.0 - self.name_similarity


class ScoringFeature(NamedTuple):
    """Describes a feature used in the place-matching model.

    Attributes:
        name: Feature name used in the model and in ``SCORING_FEATURES``.
        kind: How the scorer computes the feature. ``spark_expression`` features
            run as Spark column expressions. ``python_udf`` features run together
            in one Python UDF per candidate pair. ``unique_name_bin`` runs in a
            JVM UDF passed to the scorer.
        dtype: Spark data type of a ``python_udf`` feature's value, or ``None``
            for other kinds.
        build_column: Function that returns the Spark column expression for a
            ``spark_expression`` feature, or ``None`` for other kinds.
        feature_function: Function that returns a ``python_udf`` feature's value
            from a ``CandidatePairRow``, or ``None`` for other kinds.
        input_columns: Columns a ``python_udf`` feature reads from both sides of
            a pair.
    """

    name: str
    kind: Literal["spark_expression", "python_udf", "unique_name_bin"]
    dtype: DataType | None = None
    build_column: Callable[[], Column] | None = None
    feature_function: Callable[[CandidatePairRow], float | None] | None = None
    input_columns: tuple[str, ...] = ()


def _calculate_equality_or_unavailable(
    left_column: str, right_column: str, equality_condition: Column | None = None
) -> Column:
    """Return 1.0 or 0.0 for present values, and -1.0 when either side is null or empty."""
    left, right = F.col(left_column), F.col(right_column)
    unavailable = F.isnull(left) | F.isnull(right) | (left == "") | (right == "")
    same = equality_condition if equality_condition is not None else left == right
    return F.when(unavailable, F.lit(-1.0)).when(same, F.lit(1.0)).otherwise(F.lit(0.0))


def calculate_phone_number_similarity_availability() -> Column:
    """Compare full phone numbers, or compare their trailing digits when either country is missing."""
    # Phone numbers of unknown country match on this many trailing digits.
    suffix_length = 6
    left, right = F.col("normalized_phone"), F.col("base_normalized_phone")
    country_unknown = (
        F.isnull(F.col("country"))
        | F.isnull(F.col("base_country"))
        | (F.col("country") == "")
        | (F.col("base_country") == "")
    )
    suffixes_match = left.substr(-suffix_length, suffix_length) == (
        right.substr(-suffix_length, suffix_length)
    )
    return _calculate_equality_or_unavailable(
        "normalized_phone",
        "base_normalized_phone",
        F.when(country_unknown, suffixes_match).otherwise(left == right),
    )


def calculate_house_number_similarity_availability() -> Column:
    """Match house numbers."""
    return _calculate_equality_or_unavailable("house_number", "base_house_number")


def calculate_name_similarity() -> Column:
    """Return one minus edit distance over the longer length, or 1.0 for two empty names."""
    left = F.coalesce(F.col("name_clean"), F.lit(""))
    right = F.coalesce(F.col("base_name_clean"), F.lit(""))
    longest = F.greatest(F.length(left), F.length(right))
    return F.when(longest == 0, F.lit(1.0)).otherwise(
        1.0 - F.levenshtein(left, right) / longest
    )


def calculate_name_tfidf_overlap() -> Column:
    """Return the IDF weight of shared name tokens over the smaller token count.

    Reads the ``name_idf`` maps from both sides.
    """
    left, right = F.col(NAME_IDF), F.col(f"base_{NAME_IDF}")
    shared = F.array_intersect(F.map_keys(left), F.map_keys(right))
    weight = F.aggregate(shared, F.lit(0.0), lambda total, token: total + left[token])
    smaller = F.least(F.size(left), F.size(right))
    return F.when(smaller > 0, weight / smaller).otherwise(F.lit(0.0))


def calculate_phone_last_digits_match() -> Column:
    """Return 1.0 if the last four phone digits match, 0.0 if they differ, or null if either phone is missing."""
    left, right = F.col("normalized_phone"), F.col("base_normalized_phone")
    missing = F.isnull(left) | F.isnull(right) | (left == "") | (right == "")
    return F.when(missing, F.lit(None).cast("double")).otherwise(
        (left.substr(-4, 4) == right.substr(-4, 4)).cast("double")
    )


def calculate_website_domain_match() -> Column:
    """Return 1 if both places share a website domain, 0 if they do not, or -1 if either has none."""
    left, right = F.col("website_domains"), F.col("base_website_domains")
    missing = (
        F.isnull(left) | F.isnull(right) | (F.size(left) <= 0) | (F.size(right) <= 0)
    )
    return (
        F.when(missing, F.lit(-1))
        .when(F.arrays_overlap(left, right), F.lit(1))
        .otherwise(F.lit(0))
    )


def calculate_geo_distance() -> Column:
    """Return the great-circle distance between the two places in meters."""
    return F.expr(
        "ST_DistanceSphere(ST_Point(longitude, latitude), "
        "ST_Point(base_longitude, base_latitude))"
    )


def calculate_unique_name_h3_cell_count_bin(
    compute_unique_name_bin: Callable[[Column, Column, Column], Column],
) -> Column:
    """Return the higher H3 resolution-5 name-frequency bin (0, 1, or 2) of the two places."""
    left_bin = compute_unique_name_bin(
        F.col("name"), F.col("latitude"), F.col("longitude")
    )
    right_bin = compute_unique_name_bin(
        F.col("base_name"), F.col("base_latitude"), F.col("base_longitude")
    )
    return F.greatest(left_bin, right_bin).cast("double")


_INT8_SCALE = 1.0 / (127.0 * 127.0)


def _compute_cosine_similarity(
    left_vector: bytes | None, right_vector: bytes | None
) -> float | None:
    """Compute the cosine similarity between two unit-scaled int8 embeddings.

    Returns None if either vector is missing or their lengths differ.
    """
    if (
        left_vector is None
        or right_vector is None
        or not left_vector
        or len(left_vector) != len(right_vector)
    ):
        return None
    dot = int(
        np.dot(
            np.frombuffer(left_vector, np.int8).astype(np.int32),
            np.frombuffer(right_vector, np.int8).astype(np.int32),
        )
    )
    return min(1.0, max(-1.0, dot * _INT8_SCALE))


def _compute_address_similarity_availability(pair: CandidatePairRow) -> float:
    if not all(pair.get_column_pair("address_clean")):
        return -1.0
    return similarity.compute_normalized_similarity(
        *pair.get_column_pair("address_clean")
    )


_get_name_idf = attrgetter("compute_name_idf")
_get_address_idf = attrgetter("compute_address_idf")


def _build_python_udf_feature(
    name: str,
    function: Callable[..., Any],
    column: str,
    *,
    idf: Callable[[TokenIdfLookups], Callable[[str], float]] | None = None,
    weigh_by_name_difference: bool = False,
    dtype: DataType | None = None,
) -> ScoringFeature:
    """Build a ``python_udf`` feature that runs ``function`` on both sides of ``column``.

    Args:
        name: Output column name for the feature.
        function: Callable that scores the ``(left, right)`` values of ``column``.
        column: Column to read from both sides of the pair.
        idf: Picks the token IDF lookup to pass as the last argument to ``function``.
        weigh_by_name_difference: Multiply the result by
            ``CandidatePairRow.name_difference`` when true.
        dtype: Spark type of the feature. Defaults to ``DoubleType``. Cast the
            result to ``int`` when it is ``IntegerType``.

    Returns:
        A ``ScoringFeature`` of kind ``python_udf``.
    """

    def compute_feature_for_row(pair: CandidatePairRow) -> float | None:
        extra = [idf(pair.token_idf_lookups)] if idf else []
        value: Any = function(*pair.get_column_pair(column), *extra)
        if value is None:
            return None
        if weigh_by_name_difference:
            return float(value * pair.name_difference)
        return int(value) if isinstance(dtype, IntegerType) else float(value)

    input_columns = (column, "name_clean") if weigh_by_name_difference else (column,)
    return ScoringFeature(
        name,
        "python_udf",
        dtype or DoubleType(),
        feature_function=compute_feature_for_row,
        input_columns=input_columns,
    )


BLOCKING_FEATURES = {
    GEO_DISTANCE: lambda: F.col(GEO_DISTANCE),
    "name_similarity": calculate_name_similarity,
    "phone_number_similarity_availability": calculate_phone_number_similarity_availability,
    "house_number_similarity_availability": calculate_house_number_similarity_availability,
    "name_tfidf": calculate_name_tfidf_overlap,
}
# Input columns each side needs to compute a blocking feature.
# GEO_DISTANCE is computed by the spatial join, so it needs none.
BLOCKING_FEATURE_INPUTS = {
    GEO_DISTANCE: (),
    "name_similarity": ("name_clean",),
    "phone_number_similarity_availability": ("normalized_phone", "country"),
    "house_number_similarity_availability": ("house_number",),
    "name_tfidf": (NAME_IDF,),
}


SCORING_FEATURES = {
    feature.name: feature
    for feature in (
        ScoringFeature(
            "phone_number_similarity_availability",
            "spark_expression",
            build_column=calculate_phone_number_similarity_availability,
        ),
        ScoringFeature(
            "house_number_similarity_availability",
            "spark_expression",
            build_column=calculate_house_number_similarity_availability,
        ),
        ScoringFeature(
            "phone_last_digits_match",
            "spark_expression",
            build_column=calculate_phone_last_digits_match,
        ),
        ScoringFeature(
            "website_domain_match",
            "spark_expression",
            build_column=calculate_website_domain_match,
        ),
        ScoringFeature(
            GEO_DISTANCE, "spark_expression", build_column=calculate_geo_distance
        ),
        ScoringFeature("unique_name_h3_cell_count_bin", "unique_name_bin"),
        ScoringFeature(
            "name_similarity",
            "python_udf",
            DoubleType(),
            feature_function=lambda pair: pair.name_similarity,
            input_columns=("name_clean",),
        ),
        _build_python_udf_feature(
            "name_jaccard_similarity",
            similarity.compute_fuzzy_jaccard_similarity,
            "name_clean_tokens",
        ),
        _build_python_udf_feature(
            "name_strict_prefix_score",
            similarity.get_string_prefix_score,
            "name_clean",
            weigh_by_name_difference=True,
        ),
        _build_python_udf_feature(
            "name_strict_suffix_score",
            similarity.get_string_suffix_score,
            "name_clean",
            weigh_by_name_difference=True,
        ),
        _build_python_udf_feature(
            "name_strict_shared_token_ratio",
            similarity.compute_shared_token_ratio,
            "name_clean_tokens",
            weigh_by_name_difference=True,
        ),
        _build_python_udf_feature(
            "name_strict_token_subset",
            similarity.is_token_subset,
            "name_clean_tokens",
            weigh_by_name_difference=True,
        ),
        ScoringFeature(
            "address_similarity_availability",
            "python_udf",
            DoubleType(),
            feature_function=_compute_address_similarity_availability,
            input_columns=("address_clean",),
        ),
        _build_python_udf_feature(
            "address_prefix_score",
            similarity.get_string_prefix_score,
            "address_clean",
        ),
        _build_python_udf_feature(
            "address_suffix_score",
            similarity.get_string_suffix_score,
            "address_clean",
        ),
        _build_python_udf_feature(
            "address_jaccard_similarity",
            similarity.compute_fuzzy_jaccard_similarity,
            "address_clean_tokens",
        ),
        _build_python_udf_feature(
            "address_shared_token_ratio",
            similarity.compute_shared_token_ratio,
            "address_clean_tokens",
        ),
        _build_python_udf_feature(
            "address_token_subset",
            similarity.is_token_subset,
            "address_clean_tokens",
            dtype=IntegerType(),
        ),
        _build_python_udf_feature(
            "name_similarity_stripped",
            similarity.compute_normalized_similarity,
            "name_clean_stripped",
        ),
        _build_python_udf_feature(
            "name_jaccard_similarity_stripped",
            similarity.compute_fuzzy_jaccard_similarity,
            "name_clean_stripped_tokens",
        ),
        _build_python_udf_feature(
            "name_prefix_score_stripped",
            similarity.get_string_prefix_score,
            "name_clean_stripped",
        ),
        _build_python_udf_feature(
            "name_suffix_score_stripped",
            similarity.get_string_suffix_score,
            "name_clean_stripped",
        ),
        _build_python_udf_feature(
            "website_path_similarity",
            similarity.compute_website_path_similarity,
            "website_urls",
        ),
        _build_python_udf_feature(
            "name_tfidf",
            similarity.get_tfidf_overlap,
            "name_clean_tokens",
            idf=_get_name_idf,
        ),
        _build_python_udf_feature(
            "residual_idf_max",
            similarity.compute_residual_idf_max,
            "name_clean_tokens",
            idf=_get_name_idf,
        ),
        _build_python_udf_feature(
            "address_tfidf",
            similarity.get_tfidf_overlap,
            "address_clean_tokens",
            idf=_get_address_idf,
        ),
        _build_python_udf_feature(
            "name_tfidf_stripped",
            similarity.get_tfidf_overlap,
            "name_clean_stripped_tokens",
            idf=_get_name_idf,
        ),
        _build_python_udf_feature(
            "residual_idf_max_stripped",
            similarity.compute_residual_idf_max,
            "name_clean_stripped_tokens",
            idf=_get_name_idf,
        ),
        _build_python_udf_feature(
            "name_cosine_similarity",
            _compute_cosine_similarity,
            "name_vector",
        ),
        _build_python_udf_feature(
            "taxonomy_cosine_similarity",
            _compute_cosine_similarity,
            "taxonomy_vector",
        ),
    )
}


def compute_python_udf_features(
    udf_features: Sequence[ScoringFeature],
    get_token_idf_lookups: Callable[[], TokenIdfLookups],
) -> Column:
    """Compute ``udf_features`` in a single Python UDF call per pair.

    Reads each feature's ``input_columns`` from both sides of the pair and
    returns a struct column with one field per feature.

    Args:
        udf_features: Features of kind ``python_udf`` to compute.
        get_token_idf_lookups: Return the token IDF lookups. Called on workers
            for each pair, so it should cache its result.
    """
    input_columns = list(
        dict.fromkeys(
            column for feature in udf_features for column in feature.input_columns
        )
    )
    feature_specs: list[
        tuple[str, DataType, Callable[[CandidatePairRow], float | None]]
    ] = []
    for feature in udf_features:
        assert feature.dtype is not None
        assert feature.feature_function is not None
        feature_specs.append((feature.name, feature.dtype, feature.feature_function))
    schema = StructType([StructField(name, dtype) for name, dtype, _ in feature_specs])
    inputs = F.struct(
        *input_columns, *[f"base_{column_name}" for column_name in input_columns]
    )

    def compute_features_for_row(pair_row: Row) -> dict[str, float | None]:
        pair = CandidatePairRow(pair_row, get_token_idf_lookups())
        return {name: feature_fn(pair) for name, _, feature_fn in feature_specs}

    return F.udf(compute_features_for_row, schema)(inputs)

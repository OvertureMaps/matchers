# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Loads the places metric inputs that a run may lack."""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING

from overture_matchers.core import io
from overture_matchers.places import model_jar
from overture_matchers.places.metrics import PlacesMetricInputs

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypeVar

    from pyspark.sql import DataFrame, SparkSession

    from overture_matchers.core.config import RunConfig
    from overture_matchers.metrics import MetricInputs

    T = TypeVar("T")

logger = logging.getLogger(__name__)

# Sampled score files stop once they add up to this many bytes.
SAMPLE_BYTES = 200 * 1024 * 1024
SAMPLE_SEED = 42


def sample_score_files(spark: SparkSession, scores: DataFrame) -> DataFrame:
    """Read a random subset of the score files, about ``SAMPLE_BYTES`` in total.

    Scores are hash-partitioned by pair, so any subset of files is representative.
    Reads every file if the whole table is smaller than the target.
    """
    parquet_files = [
        file_uri for file_uri in scores.inputFiles() if file_uri.endswith(".parquet")
    ]
    random.Random(SAMPLE_SEED).shuffle(parquet_files)
    # overture_spark has no file size helper yet. See OvertureMaps/overture-core#179.
    jvm = spark._jvm  # noqa: SLF001
    hadoop_conf = spark._jsc.hadoopConfiguration()  # noqa: SLF001
    selected_files, accumulated_bytes = [], 0
    for file_uri in parquet_files:
        if accumulated_bytes >= SAMPLE_BYTES:
            break
        path = jvm.org.apache.hadoop.fs.Path(file_uri)
        accumulated_bytes += (
            path.getFileSystem(hadoop_conf).getFileStatus(path).getLen()
        )
        selected_files.append(file_uri)
    return spark.read.parquet(*(selected_files or parquet_files))


def _try_load_optional_input(description: str, loader: Callable[[], T]) -> T | None:
    """Return ``loader()``, or log a warning and return None if it raises."""
    try:
        return loader()
    except Exception:
        logger.exception("Skipping %s", description)
        return None


def _read_model_jar_inputs(
    spark: SparkSession, config: RunConfig
) -> tuple[tuple[str, ...], DataFrame | None]:
    """Read the feature order and the reference dataset, opening the jar once."""
    jar = _try_load_optional_input(
        "feature stats", lambda: model_jar.open_model_jar(spark, config.model_jar)
    )
    if jar is None:
        return (), None
    with jar:
        feature_order = _try_load_optional_input(
            "feature stats", lambda: model_jar.read_feature_order(jar)
        )
        reference_dataset = _try_load_optional_input(
            "reference z-scores",
            lambda: model_jar.read_reference_dataset(spark, jar, config.output_path),
        )
    if reference_dataset is None:
        logger.warning("The model jar has no reference dataset; skipping z-scores")
    return feature_order or (), reference_dataset


def load_places_metric_inputs(
    spark: SparkSession, config: RunConfig, feature_type: str, shared: MetricInputs
) -> PlacesMetricInputs:
    """Add the inputs that this run has to ``shared``. Anything missing stays unset.

    The model jar feeds only the feature stats, so it is read only when the run has
    scores.
    """
    scores = _try_load_optional_input(
        "score metrics",
        lambda: io.read_output_if_present(
            spark, config.output_path, "scores", feature_type
        ),
    )
    score_sample, feature_order, reference_dataset = None, (), None
    if scores is not None:
        score_sample = _try_load_optional_input(
            "feature stats", lambda: sample_score_files(spark, scores)
        )
        feature_order, reference_dataset = _read_model_jar_inputs(spark, config)
    return PlacesMetricInputs.from_shared_inputs(
        shared,
        blocking_pairs=_try_load_optional_input(
            "blocking metrics",
            lambda: io.read_output_if_present(
                spark, config.output_path, "blocking", feature_type
            ),
        ),
        scores=scores,
        score_sample=score_sample,
        feature_order=feature_order,
        reference_dataset=reference_dataset,
        previous_metrics=_try_load_optional_input(
            "previous release z-scores",
            lambda: spark.read.parquet(config.previous_metrics_path),
        )
        if config.previous_metrics_path
        else None,
    )

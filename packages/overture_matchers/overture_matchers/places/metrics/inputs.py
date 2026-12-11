# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""The inputs places metrics read, and loading the ones a run may lack."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

from overture_matchers.core import io
from overture_matchers.metrics import MetricInputs
from overture_matchers.places import model_jar

if TYPE_CHECKING:
    import zipfile
    from collections.abc import Callable
    from typing import TypeVar

    from pyspark.sql import DataFrame, SparkSession

    from overture_matchers.core.config import RunConfig

    T = TypeVar("T")

logger = logging.getLogger(__name__)

# Sampled score files stop once they add up to this many bytes.
SAMPLE_BYTES = 200 * 1024 * 1024
SAMPLE_SEED = 42


@dataclass(frozen=True)
class PlacesMetricInputs(MetricInputs):
    """Everything a places metric can read.

    The places fields are optional: a metric that needs a missing one has no rows.
    """

    blocking_pairs: DataFrame | None = None
    scores: DataFrame | None = None
    # A sample of ``scores`` that is small enough to profile feature by feature.
    score_sample: DataFrame | None = None
    feature_order: tuple[str, ...] = ()
    reference_dataset: DataFrame | None = None

    @classmethod
    def from_shared_inputs(
        cls,
        shared: MetricInputs,
        *,
        blocking_pairs: DataFrame | None = None,
        scores: DataFrame | None = None,
        score_sample: DataFrame | None = None,
        feature_order: tuple[str, ...] = (),
        reference_dataset: DataFrame | None = None,
        previous_metrics: DataFrame | None = None,
    ) -> PlacesMetricInputs:
        """Add the places fields to ``shared``. ``previous_metrics`` overrides ``shared`` when set."""
        return cls(
            candidates=shared.candidates,
            baseline=shared.baseline,
            finalized_candidates=shared.finalized_candidates,
            finalized_baseline=shared.finalized_baseline,
            matches=shared.matches,
            results=shared.results,
            provider=shared.provider,
            previous_metrics=(
                shared.previous_metrics
                if previous_metrics is None
                else previous_metrics
            ),
            blocking_pairs=blocking_pairs,
            scores=scores,
            score_sample=score_sample,
            feature_order=feature_order,
            reference_dataset=reference_dataset,
        )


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
    jsc = spark._jsc  # noqa: SLF001
    assert jvm is not None
    assert jsc is not None
    hadoop_conf = jsc.hadoopConfiguration()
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


def _read_reference_dataset(
    spark: SparkSession, jar: zipfile.ZipFile, output_path: str
) -> DataFrame | None:
    return _try_load_optional_input(
        "reference z-scores",
        lambda: model_jar.read_reference_dataset(spark, jar, output_path),
    )


def _read_model_jar_inputs(
    spark: SparkSession, config: RunConfig
) -> tuple[tuple[str, ...], DataFrame | None]:
    """Read the feature order and the reference dataset, opening each jar once.

    The reference dataset comes from ``model_tests_jar`` when it is set, and from
    ``model_jar`` otherwise.
    """
    model_jar_path = config.model_jar
    if model_jar_path is None:
        return (), None
    jar = _try_load_optional_input(
        "feature stats", lambda: model_jar.open_model_jar(spark, model_jar_path)
    )
    if jar is None:
        return (), None
    reference_dataset = None
    model_tests_jar = config.model_tests_jar
    with jar:
        feature_order = (
            _try_load_optional_input(
                "feature stats", lambda: model_jar.read_feature_order(jar)
            )
            or ()
        )
        if feature_order and model_tests_jar is None:
            reference_dataset = _read_reference_dataset(spark, jar, config.output_path)
    if feature_order and model_tests_jar is not None:
        tests_jar = _try_load_optional_input(
            "reference z-scores",
            lambda: model_jar.open_model_jar(spark, model_tests_jar),
        )
        if tests_jar is not None:
            with tests_jar:
                reference_dataset = _read_reference_dataset(
                    spark, tests_jar, config.output_path
                )
    if feature_order and reference_dataset is None:
        logger.warning("Found no reference dataset; skipping reference z-scores")
    return feature_order, reference_dataset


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
    previous_metrics_path = config.previous_metrics_path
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
            lambda: spark.read.parquet(previous_metrics_path),
        )
        if previous_metrics_path is not None
        else None,
    )

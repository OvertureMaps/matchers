# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Reads resources from the places model jar."""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

CONFIG_RESOURCE = "places_matcher_model/metadata/config"
REFERENCE_RESOURCE = "places_matcher_model/combined_test_dataset.parquet"


def open_model_jar(spark: SparkSession, model_jar: str) -> zipfile.ZipFile:
    """Open the model jar on the driver without mutating Spark session state."""
    content = spark.read.format("binaryFile").load(model_jar).first()["content"]
    return zipfile.ZipFile(io.BytesIO(content))


def read_feature_order(jar: zipfile.ZipFile) -> tuple[str, ...]:
    """Read the scoring feature names in model order."""
    return tuple(json.loads(jar.read(CONFIG_RESOURCE))["feature_order"])


def read_reference_dataset(
    spark: SparkSession, jar: zipfile.ZipFile, output_path: str
) -> DataFrame | None:
    """Read the model's reference feature table, or None if the jar has none.

    The file is copied into the run folder first, so executors can read it.
    """
    if REFERENCE_RESOURCE not in jar.namelist():
        return None
    with tempfile.TemporaryDirectory() as temp_dir:
        local_path = jar.extract(REFERENCE_RESOURCE, temp_dir)
        # overture_spark has no copy helper yet. See OvertureMaps/overture-core#179.
        jvm = spark.sparkContext._jvm  # noqa: SLF001
        destination_path = jvm.org.apache.hadoop.fs.Path(
            f"{output_path}/{REFERENCE_RESOURCE}"
        )
        filesystem = destination_path.getFileSystem(
            spark.sparkContext._jsc.hadoopConfiguration()  # noqa: SLF001
        )
        filesystem.copyFromLocalFile(
            False,
            True,
            jvm.org.apache.hadoop.fs.Path(local_path),
            destination_path,
        )
    return spark.read.parquet(destination_path.toString())

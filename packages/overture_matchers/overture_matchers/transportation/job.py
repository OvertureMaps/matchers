# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Transportation matching job: link road lines to Overture segments.

Run locally with ``python -m overture_matchers.transportation.job <params.json>``.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, NamedTuple

from overture_spark.hadoop_fs import read_text
from overture_spark.job import SparkSedonaJob
from overture_transportation_matcher.model import (
    MANIFEST_FILE,
    MODEL_FILE,
    MatchModel,
    pinned_model_paths,
)
from overture_transportation_matcher.spark import (
    find_nearby_pairs,
    pick_links_by_tile,
    score_nearby_pairs,
)
from overture_transportation_matcher.tiles import DEFAULT_HALO_M
from pyspark.sql import functions as F
from pyspark.sql.types import BinaryType

from overture_matchers.core import io
from overture_matchers.core.config import RunConfig
from overture_matchers.core.local import run_local
from overture_matchers.core.stages import run_stage

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

FEATURE_TYPE = "segment"
THEME = "transportation"

# How far from a road to look for segments, in metres, when searchRadiusM is unset.
SEARCH_RADIUS_M = 50.0

# Score columns the link picker reads besides the scores, where the inputs have them.
_PICKER_COLUMNS = (
    "geometry",
    "base_geometry",
    "class",
    "base_class",
    "base_subtype",
    "oneway",
    "base_oneway",
)


class ScoringOutput(NamedTuple):
    """Every candidate pair with its score."""

    scores: DataFrame


class LinkingOutput(NamedTuple):
    """The accepted links, with the interval along each line."""

    links: DataFrame


def read_lines(spark: SparkSession, paths: list[str]) -> DataFrame:
    """Read a table of lines, with ``geometry`` as a Sedona geometry.

    Overture's parquet holds WKB, which the matcher's Spark functions don't take.
    """
    lines = spark.read.parquet(*paths)
    if isinstance(lines.schema["geometry"].dataType, BinaryType):
        lines = lines.withColumn("geometry", F.expr("ST_GeomFromWKB(geometry)"))
    return lines


def load_model(spark: SparkSession, model_path: str | None) -> tuple[str, str]:
    """Return the model file and its manifest as text, checked to load.

    With ``model_path``, a folder that holds ``spark_model.json`` and
    ``spark_manifest.json``, the files are read through Hadoop, so the folder can be on S3.
    Otherwise the model pinned by overture-transportation-matcher is downloaded on the
    driver. Either way the workers receive the text and need no network access.
    """
    if model_path is None:
        model_json, manifest_json = (
            path.read_text(encoding="utf-8") for path in pinned_model_paths()
        )
    else:
        model_json = read_text(spark, io.run_uri(model_path, MODEL_FILE))
        manifest_json = read_text(spark, io.run_uri(model_path, MANIFEST_FILE))
    # Fail here, on the driver, if the files don't go together or with this code.
    MatchModel.load(model_json.encode("utf-8"), json.loads(manifest_json))
    return model_json, manifest_json


def scoring(
    roads: DataFrame,
    segments: DataFrame,
    model_json: str,
    manifest_json: str,
    search_radius_m: float = SEARCH_RADIUS_M,
) -> ScoringOutput:
    """Pair each road with the segments near it and score every pair."""
    pairs = find_nearby_pairs(roads, segments, radius_m=search_radius_m)
    return ScoringOutput(
        score_nearby_pairs(
            pairs,
            model_json,
            manifest_json,
            pass_through=[name for name in _PICKER_COLUMNS if name in pairs.columns],
        )
    )


def halo_m(search_radius_m: float) -> float:
    """Return the link picker's halo for a search radius.

    The picker needs a halo of at least twice the radius the pairs were found with, so
    that a tile sees every candidate of the roads it decides. Its default covers radii
    up to half of it.
    """
    return max(DEFAULT_HALO_M, 2 * search_radius_m)


def linking(
    scored: ScoringOutput,
    roads: DataFrame,
    segments: DataFrame,
    search_radius_m: float = SEARCH_RADIUS_M,
) -> LinkingOutput:
    """Pick the links that fit together across each network."""
    return LinkingOutput(
        pick_links_by_tile(
            scored.scores,
            roads=roads,
            segments=segments,
            halo_m=halo_m(search_radius_m),
        )
    )


def run(spark: SparkSession, config: RunConfig) -> None:
    """Run the transportation stages, skipping completed ones."""
    if FEATURE_TYPE not in config.input or FEATURE_TYPE not in config.baseline:
        raise ValueError(f"input and baseline need a {FEATURE_TYPE!r} entry")
    roads = read_lines(spark, config.input[FEATURE_TYPE])
    segments = read_lines(spark, config.baseline[FEATURE_TYPE])
    if io.stage_is_done(spark, config.output_path, scoring.__name__, FEATURE_TYPE):
        model_json = manifest_json = ""  # the stage is skipped and reads neither
    else:
        model_json, manifest_json = load_model(spark, config.model_path)
    search_radius_m = config.search_radius_m or SEARCH_RADIUS_M
    scored = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        scoring,
        roads,
        segments,
        model_json,
        manifest_json,
        search_radius_m=search_radius_m,
    )
    run_stage(
        spark,
        config,
        FEATURE_TYPE,
        linking,
        scored,
        roads,
        segments,
        search_radius_m=search_radius_m,
    )


class TransportationMatchingJob(SparkSedonaJob):
    """The two-stage road matching job."""

    def execute_job(self) -> None:
        """Run with the job params."""
        run(self.spark, RunConfig.for_run(self.spark, self.result.params))


if __name__ == "__main__":
    run_local(run, sys.argv[1])

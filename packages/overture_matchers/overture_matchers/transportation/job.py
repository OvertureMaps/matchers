# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Transportation matching job: link road lines to Overture segments.

Run locally with ``python -m overture_matchers.transportation.job <params.json>``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from overture_spark.hadoop_fs import read_text
from overture_spark.job import SparkSedonaJob
from overture_transportation_matcher.model import (
    MANIFEST_FILE,
    MODEL_FILE,
    MatchModel,
    pinned_model_paths,
)
from overture_transportation_matcher.projection import (
    MAX_AREA_EASTING_M,
    line_utm_zones,
    project_to_zone,
)
from overture_transportation_matcher.spark import (
    find_nearby_pairs,
    pick_links_by_tile,
    score_nearby_pairs,
)
from overture_transportation_matcher.tiles import DEFAULT_HALO_M
from pyspark.sql import functions as F
from pyspark.sql.types import BinaryType, StructType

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
    "subtype",
    "oneway",
    "base_oneway",
)


# Why a pair is in the skipped output: its road or its segment is too wide to measure.
TOO_WIDE = "too_wide"

# A pair whose two lines span fewer degrees of longitude than this is never too wide: its
# road's first point is at most 3 degrees from its zone's meridian, and 8 degrees are under
# 900 km anywhere.
_SAFE_SPAN_DEGREES = 5.0

# The subtype of a line that gives none, and of every line in a table without the column.
ROAD_SUBTYPE = "road"


class PairingOutput(NamedTuple):
    """Every road with each segment near it, before scoring."""

    pairs: DataFrame


class ScoringOutput(NamedTuple):
    """Every candidate pair with its score, and the pairs left out."""

    scores: DataFrame
    skipped: DataFrame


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


def subtypes_of(roads: DataFrame) -> list[str]:
    """Return the subtypes the roads have, a road for a line that gives none."""
    if "subtype" not in roads.columns:
        return [ROAD_SUBTYPE]
    subtype = F.coalesce(F.col("subtype"), F.lit(ROAD_SUBTYPE))
    found = sorted(row[0] for row in roads.select(subtype).distinct().collect())
    return found or [ROAD_SUBTYPE]  # an empty input still writes its empty outputs


def of_subtype(table: DataFrame, subtype: str, name: str) -> DataFrame:
    """Return the lines of one subtype, without the column.

    The matcher works on one network at a time: it takes every line it is given as part
    of it, and drops segments whose subtype isn't a road. So each subtype is matched on
    its own, as if it were the only one: a railway is never paired with the road beside
    it, and a level crossing doesn't split the road.
    """
    if "subtype" not in table.columns:
        if subtype != ROAD_SUBTYPE:
            raise ValueError(
                f"the input has {subtype!r} lines, and the {name} have no subtype column "
                "to find theirs by"
            )
        return table
    own = F.coalesce(F.col("subtype"), F.lit(ROAD_SUBTYPE)) == F.lit(subtype)
    return table.where(own).drop("subtype")


def by_subtype(roads: DataFrame, function: Callable[[str], DataFrame]) -> DataFrame:
    """Return the union of ``function(subtype)`` over the roads' subtypes."""
    result = None
    for subtype in subtypes_of(roads):
        part = function(subtype).withColumn("subtype", F.lit(subtype))
        result = part if result is None else result.unionByName(part)
    return result


def pairing(
    roads: DataFrame, segments: DataFrame, search_radius_m: float = SEARCH_RADIUS_M
) -> PairingOutput:
    """Pair each road with the segments of its subtype near it.

    The pairs are a stage output of their own so that scoring, the costly step, starts
    from a written table: it doesn't inherit the spatial join's query plan or its
    partitions, and a rerun after a failed scoring stage doesn't repeat the join.
    """

    def pairs(subtype: str) -> DataFrame:
        return find_nearby_pairs(
            of_subtype(roads, subtype, "input"),
            of_subtype(segments, subtype, "baseline"),
            radius_m=search_radius_m,
        )

    return PairingOutput(by_subtype(roads, pairs))


def candidate_counts(pairs: DataFrame) -> dict[str, float]:
    """Return how many segments a road is paired with: the spread over the roads.

    One road with very many candidates, such as a long line through a dense area, is the
    usual reason a scoring task runs far longer than the rest.
    """
    per_road = pairs.groupBy("id").count()
    row = per_road.agg(
        F.count("*").alias("roads"),
        F.sum("count").alias("pairs"),
        F.expr("percentile_approx(`count`, 0.5)").alias("median"),
        F.expr("percentile_approx(`count`, 0.99)").alias("p99"),
        F.max("count").alias("max"),
    ).first()
    return {
        name: (row[name] or 0) for name in ("roads", "pairs", "median", "p99", "max")
    }


def scoring(
    paired: PairingOutput, model_json: str, manifest_json: str
) -> ScoringOutput:
    """Score every pair the link picker can measure, and list the others."""
    pairs = paired.pairs
    # Counted on the pairs as written: counting after the joins below would run them.
    written_partitions = pairs.rdd.getNumPartitions()
    # A few rows, read by both joins: kept, and sent whole to every task.
    too_wide = F.broadcast(too_wide_pairs(pairs).cache())
    skipped = (
        pairs.join(too_wide, on=["id", "base_id"], how="left_semi")
        .select("id", "base_id", "subtype")
        .withColumn("reason", F.lit(TOO_WIDE))
    )
    pairs = pairs.join(too_wide, on=["id", "base_id"], how="left_anti")
    # The pairs' files follow the spatial join's partitions, which follow where the roads
    # are: a few can hold most of the pairs. Spread them evenly before scoring, unless
    # they are in more partitions already.
    partitions = pairs.sparkSession.conf.get("spark.sql.shuffle.partitions", "200")
    if partitions.isdigit() and int(partitions) > written_partitions:
        pairs = pairs.repartition(int(partitions))
    return ScoringOutput(
        score_nearby_pairs(
            pairs,
            model_json,
            manifest_json,
            pass_through=[name for name in _PICKER_COLUMNS if name in pairs.columns],
        ),
        skipped,
    )


def halo_m(search_radius_m: float) -> float:
    """Return the link picker's halo for a search radius.

    The picker needs a halo of at least twice the radius the pairs were found with, so
    that a tile sees every candidate of the roads it decides. Its default covers radii
    up to half of it.
    """
    return max(DEFAULT_HALO_M, 2 * search_radius_m)


def too_wide_pairs(pairs: DataFrame) -> DataFrame:
    """Return the ``id`` and ``base_id`` of the pairs the link picker can't measure.

    They are left out before scoring, so that link picking reads the scores as written.

    The picker measures a pair in metres in the UTM zone of its road's first point, and
    stops the run when the road or the segment reaches more than 1,000 km east or west of
    that zone's meridian, where lengths are over 1.2% too long. A ferry route across an
    ocean does. Most pairs are ruled out by their span in degrees, and the rest are
    projected as the picker projects them.
    """
    road = "ST_GeomFromWKB(geometry)"
    segment = "ST_GeomFromWKB(base_geometry)"
    span = F.expr(
        f"greatest(ST_XMax({road}), ST_XMax({segment}))"
        f" - least(ST_XMin({road}), ST_XMin({segment}))"
    )
    # A pair with no line on either side has no span and can't be too wide. With one line
    # missing the span is the other's, and ``measure`` takes the missing one as no reach.
    wide = pairs.where(span >= _SAFE_SPAN_DEGREES).select(
        "id", "base_id", "geometry", "base_geometry"
    )
    schema = StructType([pairs.schema["id"], pairs.schema["base_id"]])

    def measure(batches):
        import numpy as np
        import shapely

        for batch in batches:
            lines = [
                shapely.from_wkb(
                    np.array(
                        [None if wkb is None else bytes(wkb) for wkb in batch[name]],
                        dtype=object,
                    )
                )
                for name in ("geometry", "base_geometry")
            ]
            zones = line_utm_zones(lines[0])
            reach = np.zeros(len(batch))
            for zone in np.unique(zones[zones != 0]):
                rows = np.flatnonzero(zones == zone)
                for side in lines:
                    reach[rows] = np.fmax(
                        reach[rows], project_to_zone(side[rows], int(zone))[1]
                    )
            yield batch.loc[reach > MAX_AREA_EASTING_M, ["id", "base_id"]]

    return wide.mapInPandas(measure, schema)


def linking(
    scored: ScoringOutput,
    roads: DataFrame,
    segments: DataFrame,
    search_radius_m: float = SEARCH_RADIUS_M,
) -> LinkingOutput:
    """Pick the links that fit together across each subtype's network."""
    scores = scored.scores
    if "subtype" not in scores.columns:  # scores written before the job read subtypes
        scores = scores.withColumn("subtype", F.lit(ROAD_SUBTYPE))

    def links(subtype: str) -> DataFrame:
        return pick_links_by_tile(
            scores.where(F.col("subtype") == F.lit(subtype)).drop("subtype"),
            roads=of_subtype(roads, subtype, "input"),
            segments=of_subtype(segments, subtype, "baseline"),
            halo_m=halo_m(search_radius_m),
        )

    return LinkingOutput(by_subtype(roads, links))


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
    paired = run_stage(
        spark,
        config,
        FEATURE_TYPE,
        pairing,
        roads,
        segments,
        search_radius_m=search_radius_m,
    )
    if not io.stage_is_done(spark, config.output_path, scoring.__name__, FEATURE_TYPE):
        print(f"Candidate segments per road: {candidate_counts(paired.pairs)}")
    scored = run_stage(
        spark, config, FEATURE_TYPE, scoring, paired, model_json, manifest_json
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
    """The three-stage road matching job."""

    def execute_job(self) -> None:
        """Run with the job params."""
        run(self.spark, RunConfig.for_run(self.spark, self.result.params))


if __name__ == "__main__":
    run_local(run, sys.argv[1])

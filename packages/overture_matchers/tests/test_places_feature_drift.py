# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests the scoring feature stats and their drift on a few rows."""

import json
import zipfile
from typing import Any

from overture_matchers.places import model_jar
from overture_matchers.places.metrics.feature_drift import (
    build_previous_release_z_scores,
    compute_feature_stats,
)
from overture_matchers.places.metrics.inputs import PlacesMetricInputs

_UNUSED_DF: Any = None


def build_feature_inputs(**feature_inputs):
    return PlacesMetricInputs(
        _UNUSED_DF,
        _UNUSED_DF,
        _UNUSED_DF,
        _UNUSED_DF,
        _UNUSED_DF,
        _UNUSED_DF,
        "acme",
        **feature_inputs,
    )


def index_rows_by_key(rows):
    return {
        (metric_id, sub_partition): value for metric_id, value, sub_partition in rows
    }


def test_previous_release_z_scores_skip_features_without_usable_stats():
    previous_stats = {
        "f": {"mean": 2.0, "std": 1.0},
        "g": {"mean": 2.0, "std": 0.0},
        "h": {"std": 1.0},
    }
    rows = build_previous_release_z_scores(
        previous_stats, ("f", "g", "h", "i"), {"f": 3.5, "g": 3.0, "h": 3.0, "i": 3.0}
    )
    assert rows == [("MatchFeatureZScorePrevRelease", 1.5, "f")]


def test_feature_stats_with_a_model_jar(spark, tmp_path):
    reference = tmp_path / "reference"
    spark.createDataFrame([(0.0,), (2.0,)], "f double").coalesce(1).write.parquet(
        str(reference)
    )
    jar_path = tmp_path / "model.jar"
    with zipfile.ZipFile(jar_path, "w") as jar_file:
        jar_file.writestr(
            model_jar.CONFIG_RESOURCE, json.dumps({"feature_order": ["f"]})
        )
        jar_file.write(next(reference.glob("*.parquet")), model_jar.REFERENCE_RESOURCE)
    sample = spark.createDataFrame([(3.0,), (5.0,)], "f double")
    with model_jar.open_model_jar(spark, str(jar_path)) as jar:
        inputs = build_feature_inputs(
            score_sample=sample,
            feature_order=model_jar.read_feature_order(jar),
            reference_dataset=model_jar.read_reference_dataset(
                spark, jar, str(tmp_path / "run")
            ),
        )
    rows = index_rows_by_key(compute_feature_stats(inputs))
    assert rows[("MatchFeature.f", "mean")] == 4.0
    # (4 - 1) / sqrt(2)
    assert rows[("MatchFeatureZScore", "f")] == 2.1213


def test_feature_stats_against_the_previous_run(spark):
    sample = spark.createDataFrame([(3.0, None), (5.0, None)], "f double, g double")
    previous_metrics = spark.createDataFrame(
        [
            ("MatchFeature.f", "mean", 2.0),
            ("MatchFeature.f", "std", 1.0),
            ("MatchFeature.g", "mean", 2.0),
            ("MatchFeature.g", "std", 1.0),
        ],
        "metric_id string, sub_partition string, value double",
    )
    reference_dataset = spark.createDataFrame([(1.0,)], "other double")
    rows = index_rows_by_key(
        compute_feature_stats(
            build_feature_inputs(
                score_sample=sample,
                feature_order=("f", "g"),
                previous_metrics=previous_metrics,
                reference_dataset=reference_dataset,
            )
        )
    )
    assert rows[("MatchFeatureZScorePrevRelease", "f")] == 2.0
    assert ("MatchFeatureZScorePrevRelease", "g") not in rows
    assert ("MatchFeature.g", "mean") not in rows
    assert not any(metric_id == "MatchFeatureZScore" for metric_id, _ in rows)
    assert compute_feature_stats(build_feature_inputs(score_sample=sample)) == []

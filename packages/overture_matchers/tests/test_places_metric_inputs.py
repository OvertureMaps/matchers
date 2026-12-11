# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests loading the optional places metric inputs from a run folder."""

import json
import zipfile
from typing import Any

from overture_matchers.core import io
from overture_matchers.core.config import RunConfig
from overture_matchers.metrics import MetricInputs
from overture_matchers.places import model_jar
from overture_matchers.places.metrics import inputs as metric_inputs
from overture_matchers.places.metrics.inputs import PlacesMetricInputs

_UNUSED_DF: Any = None


def _write_model_jar(path, features=("f",)):
    with zipfile.ZipFile(path, "w") as jar_file:
        jar_file.writestr(
            model_jar.CONFIG_RESOURCE, json.dumps({"feature_order": features})
        )
    return str(path)


def _write_model_tests_jar(spark, path, scratch):
    spark.createDataFrame([(1.0,)], "f double").coalesce(1).write.parquet(str(scratch))
    with zipfile.ZipFile(path, "w") as jar_file:
        jar_file.write(next(scratch.glob("*.parquet")), model_jar.REFERENCE_RESOURCE)
    return str(path)


SHARED = MetricInputs(
    _UNUSED_DF, _UNUSED_DF, _UNUSED_DF, _UNUSED_DF, _UNUSED_DF, _UNUSED_DF, "acme"
)


def test_loads_what_the_run_folder_has(spark, tmp_path, monkeypatch):
    run = str(tmp_path / "run")
    scores = spark.createDataFrame([(float(i),) for i in range(4)], "f double")
    io.write_output(run, "scores", "place", scores.repartition(4))
    previous_metrics = tmp_path / "previous"
    spark.createDataFrame(
        [("M", "", 1.0)], "metric_id string, sub_partition string, value double"
    ).write.parquet(str(previous_metrics))
    config = RunConfig(
        output_path=run,
        input={},
        baseline={},
        provider="acme",
        model_jar=_write_model_jar(tmp_path / "model.jar"),
        model_tests_jar=_write_model_tests_jar(
            spark, tmp_path / "model-tests.jar", tmp_path / "reference"
        ),
        previous_metrics_path=str(previous_metrics),
    )
    # One file is enough to reach the target.
    monkeypatch.setattr(metric_inputs, "SAMPLE_BYTES", 1)
    found = metric_inputs.load_places_metric_inputs(spark, config, "place", SHARED)
    assert found.provider == "acme"
    assert found.blocking_pairs is None
    assert found.reference_dataset is not None
    assert found.reference_dataset.count() == 1
    assert found.scores is not None
    assert found.scores.count() == 4
    assert found.score_sample is not None
    assert len(found.score_sample.inputFiles()) == 1
    assert found.feature_order == ("f",)
    assert found.previous_metrics is not None
    assert found.previous_metrics.count() == 1


def test_skips_the_model_jar_without_scores(spark, tmp_path):
    config = RunConfig(
        output_path=str(tmp_path / "run"),
        input={},
        baseline={},
        provider="acme",
        model_jar=_write_model_jar(tmp_path / "model.jar"),
        model_tests_jar=None,
        previous_metrics_path=None,
    )
    found = metric_inputs.load_places_metric_inputs(spark, config, "place", SHARED)
    assert found == PlacesMetricInputs.from_shared_inputs(SHARED)

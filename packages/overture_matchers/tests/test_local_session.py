# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Smoke tests that the local session loads Sedona and GraphFrames."""

import pytest
from pyspark.sql import DataFrame

from overture_matchers.clustering import (
    CONNECTED_COMPONENTS_CONF,
    compute_connected_components,
)


def test_sedona_functions_blocking_uses(spark):
    row = spark.sql(
        "SELECT ST_DistanceSphere(ST_Point(0, 0), ST_Point(0, 1)) AS meters,"
        " ST_H3CellIDs(ST_Point(0, 0), 9, false) AS cells"
    ).first()
    assert row.meters == pytest.approx(111_195, rel=1e-3)
    assert len(row.cells) == 1


def test_graphframes_connected_components(graph_session):
    edges = graph_session.createDataFrame(
        [("a", "b"), ("b", "c"), ("d", "e")], ["src", "dst"]
    )
    component = {
        row.id: row.component for row in compute_connected_components(edges).collect()
    }
    assert component["a"] == component["b"] == component["c"] != component["d"]
    assert component["d"] == component["e"]


@pytest.fixture
def restore_connected_components_conf(spark):
    saved_conf = {key: spark.conf.get(key, None) for key in CONNECTED_COMPONENTS_CONF}
    yield
    for key, value in saved_conf.items():
        if value is None:
            spark.conf.unset(key)
        else:
            spark.conf.set(key, value)


def test_connected_components_turns_aqe_off_only_while_it_runs(
    graph_session, monkeypatch, restore_connected_components_conf
):
    graph_session.conf.set("spark.sql.adaptive.enabled", "true")
    graph_session.conf.unset("spark.graphframes.useLocalCheckpoints")
    conf_at_checkpoint = {}
    local_checkpoint = DataFrame.localCheckpoint

    def record_conf_then_checkpoint(df, *args, **kwargs):
        conf_at_checkpoint.update(
            {key: graph_session.conf.get(key) for key in CONNECTED_COMPONENTS_CONF}
        )
        return local_checkpoint(df, *args, **kwargs)

    monkeypatch.setattr(DataFrame, "localCheckpoint", record_conf_then_checkpoint)
    edges = graph_session.createDataFrame([("a", "b")], ["src", "dst"])
    assert compute_connected_components(edges).count() == 2
    assert conf_at_checkpoint == CONNECTED_COMPONENTS_CONF
    assert graph_session.conf.get("spark.sql.adaptive.enabled") == "true"
    assert graph_session.conf.get("spark.graphframes.useLocalCheckpoints", None) is None

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fixtures for the engine's tests. Like the tests, they need only the engine."""

import gc
import json

import pytest
from helpers import make_grid_pairs, sedona_session

from overture_transportation_matcher.model import pinned_model_files


def pytest_configure(config):
    # Registered here too, so the tests need no other pytest configuration.
    config.addinivalue_line("markers", "spark: needs pyspark, apache-sedona and a JDK")


@pytest.fixture(scope="module")
def grid_pairs():
    return make_grid_pairs()


@pytest.fixture(scope="module")
def model_files():
    model_json, manifest = pinned_model_files()
    return [model_json.decode("utf-8"), json.dumps(manifest)]


@pytest.fixture(scope="module")
def sedona(tmp_path_factory):
    """A local single-worker SparkSession with Sedona registered."""
    session = sedona_session(tmp_path_factory.mktemp("spark-warehouse"))
    try:
        yield session
    finally:
        session.stop()


@pytest.fixture(autouse=True)
def _free_spark_memory(request):
    """After each Spark test, let Spark free what the test left behind.

    One JVM runs a module's Spark tests. A local checkpoint or broadcast stays on its heap
    until both Python and the JVM collect the objects that refer to it; late in a long run,
    the heap ran out. Collecting both after each test frees them.
    """
    yield
    if "sedona" in request.fixturenames:
        gc.collect()
        request.getfixturevalue("sedona")._jvm.System.gc()

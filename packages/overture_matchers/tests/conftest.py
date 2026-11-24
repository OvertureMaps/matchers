# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Shared pytest fixtures: one local Sedona session and a tiny places model jar."""

import io
import json
import os
import sys
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xgboost
from overture_spark import SparkPlatform, getSparkSedonaSession

from overture_matchers.clustering import CONNECTED_COMPONENTS_CONF
from overture_matchers.places.job import PACKAGES

# Optional private inputs. Tests that need them skip when they are unset.
MODEL_JAR = os.environ.get("PLACES_MATCHER_MODEL_JAR")
LIBPOSTAL_DATA = os.environ.get("LIBPOSTAL_DATA_DIR")


def pytest_collection_modifyitems(items):
    # Set REQUIRE_PRIVATE_INPUTS where the inputs exist, so a missing one fails.
    if os.environ.get("REQUIRE_PRIVATE_INPUTS"):
        return
    skips = {
        "normalizer": (MODEL_JAR, "set PLACES_MATCHER_MODEL_JAR"),
        "libpostal": (LIBPOSTAL_DATA, "set LIBPOSTAL_DATA_DIR"),
    }
    for item in items:
        for marker, (value, reason) in skips.items():
            if marker in item.keywords and not value:
                item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="session")
def model_jar():
    return MODEL_JAR


@pytest.fixture(scope="session")
def spark():
    # UDF workers must run under this venv's interpreter, which is
    # sys.executable here.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    session = getSparkSedonaSession(
        spark_platform=SparkPlatform.LOCAL,
        extra_packages=list(PACKAGES),
        extra_spark_conf={
            "spark.master": "local[1]",
            "spark.app.name": "overture-matchers-tests",
            # The driver binds to loopback, because the hostname often fails to
            # resolve on laptops and VPNs.
            "spark.driver.bindAddress": "127.0.0.1",
            "spark.driver.host": "127.0.0.1",
            "spark.sql.shuffle.partitions": "1",
            "spark.ui.enabled": "false",
            # UTC keeps timestamp results independent of the machine's timezone.
            "spark.sql.session.timeZone": "UTC",
            **({"spark.jars": MODEL_JAR} if MODEL_JAR else {}),
            **(
                {"spark.sedona.libpostal.dataDir": LIBPOSTAL_DATA}
                if LIBPOSTAL_DATA
                else {}
            ),
        },
    )
    yield session
    session.stop()


@pytest.fixture
def graph_session(spark, tmp_path):
    """``spark`` ready for ``compute_connected_components``, restored afterwards."""
    spark.sparkContext.setCheckpointDir(str(tmp_path / "checkpoints"))
    saved_conf = {key: spark.conf.get(key, None) for key in CONNECTED_COMPONENTS_CONF}
    for key, value in CONNECTED_COMPONENTS_CONF.items():
        spark.conf.set(key, value)
    yield spark
    for key, value in saved_conf.items():
        if value is None:
            spark.conf.unset(key)
        else:
            spark.conf.set(key, value)


FEATURES = ["name_tfidf", "name_similarity", "geo_distance"]
NUM_DOCUMENTS = 100
SKETCH = {"cafe": 100, "rare": 1}
CONFIG = {
    "feature_order": FEATURES,
    "prediction_threshold": 0.5,
    "spatial_radius_m": 400.0,
}


def train_xgboost_booster(feature_matrix, labels):
    """Train a tiny binary XGBoost booster and return it serialized as JSON."""
    booster = xgboost.train(
        {"objective": "binary:logistic", "max_depth": 2},
        xgboost.DMatrix(feature_matrix, label=labels),
        num_boost_round=10,
    )
    return bytes(booster.save_raw(raw_format="json"))


@pytest.fixture(scope="session")
def jar(spark, tmp_path_factory):
    """Build a model jar with a blocking booster that keeps pairs with similar names."""
    rng = np.random.default_rng(0)
    feature_matrix = rng.random((400, 3)) * [2.0, 1.0, 400.0]
    booster = train_xgboost_booster(
        feature_matrix, (feature_matrix[:, 1] > 0.5).astype(int)
    )
    words = spark.createDataFrame(
        [(word,) for word, count in SKETCH.items() for _ in range(count)], ["word"]
    )
    sketch = words._jdf.stat().countMinSketch("word", 5, 1000, 1)
    cms = pa.table(
        {"cms_bytes": [bytes(sketch.toByteArray())], "num_docs": [NUM_DOCUMENTS]}
    )
    out = io.BytesIO()
    pq.write_table(cms, out)
    path = tmp_path_factory.mktemp("jar") / "tiny-model.jar"
    with zipfile.ZipFile(path, "w") as jar_file:
        jar_file.writestr(
            "places_matcher_model/metadata/blocking_config",
            json.dumps(CONFIG),
        )
        jar_file.writestr("places_matcher_model/data/blocking_model", booster)
        jar_file.writestr("config/places/cms-names.parquet", out.getvalue())
    return str(path)

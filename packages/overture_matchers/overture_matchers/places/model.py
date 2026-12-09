# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Read places model settings from the model jar and bind worker functions.

The driver loads blocking settings once into ``PlacesModel``. The binding
functions return ``Column`` callables or lookups that load boosters and
sketches once per worker process from the jar shipped via ``sc.addFile``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark import SparkFiles
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    MapType,
    StringType,
    StructField,
    StructType,
)

from overture_matchers.places import features
from overture_matchers.places.model_jar import open_model_jar
from overture_matchers.sketches import CountMinSketch

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyspark.sql import Column, SparkSession

BLOCKING_CONFIG_RESOURCE = "places_matcher_model/metadata/blocking_config"
BLOCKING_BOOSTER_RESOURCE = "places_matcher_model/data/blocking_model"
SCORING_BOOSTER_RESOURCE = "places_matcher_model/data/model"
NAME_SKETCH_RESOURCE = "config/places/cms-names.parquet"
ADDRESS_SKETCH_RESOURCE = "config/places/cms-address.parquet"
# Keys of names repeated at least 2 and 10 times in one H3 cell.
UNIQUE_NAME_H3_BIN_GE2_RESOURCE = "config/places/unique_name_h3_bin_ge_2.bin"
UNIQUE_NAME_H3_BIN_GE10_RESOURCE = "config/places/unique_name_h3_bin_ge_10.bin"


@dataclass(frozen=True)
class PlacesModel:
    """Blocking settings read from the model jar.

    Attributes:
        blocking_features: Blocking features in booster order.
        blocking_threshold: Smallest blocking score that keeps a pair.
        blocking_radius_meters: Largest distance in meters between the places of a pair.
    """

    blocking_features: tuple[str, ...]
    blocking_threshold: float
    blocking_radius_meters: float

    @classmethod
    def load(cls, spark: SparkSession, model_jar: str) -> PlacesModel:
        """Read settings from ``model_jar`` and check its booster's XGBoost version."""
        with open_model_jar(spark, model_jar) as jar:
            return cls.load_from_jar(jar)

    @classmethod
    def load_from_jar(cls, jar: zipfile.ZipFile) -> PlacesModel:
        """Read blocking settings from an open jar and check the booster's XGBoost version."""
        check_jar_booster_version(jar, BLOCKING_BOOSTER_RESOURCE)
        return cls.from_config(json.loads(jar.read(BLOCKING_CONFIG_RESOURCE)))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> PlacesModel:
        """Build ``PlacesModel`` from the jar's parsed blocking config.

        Raises:
            ValueError: The blocking feature order names a feature that
                ``features.py`` does not produce.
        """
        feature_order = tuple(config["feature_order"])
        unknown_features = [
            feature_name
            for feature_name in feature_order
            if feature_name not in features.BLOCKING_FEATURES
        ]
        if unknown_features:
            raise ValueError(
                f"blocking feature_order needs {unknown_features}, but features.py "
                f"produces only {sorted(features.BLOCKING_FEATURES)}"
            )
        return cls(
            blocking_features=feature_order,
            blocking_threshold=float(config["prediction_threshold"]),
            blocking_radius_meters=float(config["spatial_radius_m"]),
        )


def _read_jar_resource(resource_path: str, jar_name: str) -> bytes:
    with zipfile.ZipFile(SparkFiles.get(jar_name)) as jar:
        return jar.read(resource_path)


@cache
def load_xgboost_booster(jar_name: str, resource_path: str):
    """Load the single-threaded XGBoost booster at ``resource_path`` in the jar."""
    import xgboost

    model_bytes = _read_jar_resource(resource_path, jar_name)
    check_xgboost_version(model_bytes, xgboost.__version__)
    booster = xgboost.Booster({"nthread": 1})
    booster.load_model(bytearray(model_bytes))
    return booster


def check_jar_booster_version(jar: zipfile.ZipFile, resource_path: str) -> None:
    """Check on the driver that the installed XGBoost can read the booster at ``resource_path``."""
    import xgboost

    check_xgboost_version(jar.read(resource_path), xgboost.__version__)


def check_xgboost_version(model_bytes: bytes, installed_version: str) -> None:
    """Verify that ``installed_version`` can read the JSON booster ``model_bytes``.

    XGBoost reads models from older versions only. Older readers can misread
    newer fields and silently shift scores.
    """
    try:
        writer_version = tuple(json.loads(model_bytes)["version"][:2])
    except ValueError as error:
        raise RuntimeError("The booster must be saved as XGBoost JSON.") from error
    reader_version = tuple(int(part) for part in installed_version.split(".")[:2])
    if reader_version < writer_version or reader_version[0] != writer_version[0]:
        raise RuntimeError(
            f"The model was saved by XGBoost {writer_version[0]}.{writer_version[1]}, "
            f"but XGBoost {installed_version} is installed. "
            f"Install XGBoost {writer_version[0]}.x at {writer_version[0]}.{writer_version[1]} or newer."
        )


def _get_sketch_cache_dir(jar_path: str) -> str:
    # Keep extracted sketches inside Spark's managed SparkFiles directory so
    # they are scoped to the run and cleaned up when the executor exits.
    return os.path.join(
        os.path.dirname(os.path.abspath(jar_path)), ".overture_matchers_sketches"
    )


def _validate_cache_dir(target_dir: str) -> None:
    info = os.lstat(target_dir)
    if not stat.S_ISDIR(info.st_mode):
        raise PermissionError(f"Sketch cache path is not a directory: {target_dir}")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise PermissionError(
            f"Sketch cache directory is not owned by the current user: {target_dir}"
        )
    if stat.S_IMODE(info.st_mode) & 0o022:
        raise PermissionError(
            f"Sketch cache directory is group- or world-writable: {target_dir}"
        )


def _compute_sketch_cache_key(jar_path: str, resource_path: str) -> str:
    jar_size = os.stat(jar_path).st_size
    with zipfile.ZipFile(jar_path) as jar:
        info = jar.getinfo(resource_path)
    identity = f"{resource_path}:{jar_size}:{info.file_size}:{info.compress_size}:{info.CRC:08x}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def _write_file_atomically(path: str, data: bytes | pa.Buffer) -> None:
    directory = os.path.dirname(path)
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as temp_file:
            temp_file.write(data)
        os.replace(temp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)
        raise


def _extract_sketch_to_cache(
    jar_path: str, resource_path: str, sketch_path: str, meta_path: str
) -> None:
    with zipfile.ZipFile(jar_path) as jar:
        parquet_bytes = jar.read(resource_path)
    table = pq.read_table(io.BytesIO(parquet_bytes))
    num_documents = int(table.column("num_docs")[0].as_py())
    cms_buffer = table.column("cms_bytes")[0].as_buffer()
    _write_file_atomically(meta_path, str(num_documents).encode("ascii"))
    _write_file_atomically(sketch_path, cms_buffer)
    del cms_buffer, table, parquet_bytes
    pa.default_memory_pool().release_unused()


def _load_count_min_sketch_in_memory(
    jar_path: str, resource_path: str
) -> tuple[CountMinSketch, int]:
    with zipfile.ZipFile(jar_path) as jar:
        parquet_bytes = jar.read(resource_path)
    table = pq.read_table(io.BytesIO(parquet_bytes))
    num_documents = int(table.column("num_docs")[0].as_py())
    cms_bytes = table.column("cms_bytes")[0].as_py()
    return CountMinSketch(cms_bytes), num_documents


def _ensure_cached_sketch_files(
    jar_path: str, resource_path: str, cache_dir: str | None = None
) -> tuple[str, str]:
    target_dir = cache_dir or _get_sketch_cache_dir(jar_path)
    os.makedirs(target_dir, mode=0o700, exist_ok=True)
    _validate_cache_dir(target_dir)
    cache_key = _compute_sketch_cache_key(jar_path, resource_path)
    sketch_path = os.path.join(target_dir, f"{cache_key}.cms")
    meta_path = os.path.join(target_dir, f"{cache_key}.meta")
    if os.path.exists(sketch_path) and os.path.exists(meta_path):
        return sketch_path, meta_path
    lock_path = os.path.join(target_dir, f"{cache_key}.lock")
    assert fcntl is not None
    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not (os.path.exists(sketch_path) and os.path.exists(meta_path)):
            _extract_sketch_to_cache(jar_path, resource_path, sketch_path, meta_path)
    return sketch_path, meta_path


@cache
def load_count_min_sketch(
    jar_name: str, resource_path: str
) -> tuple[CountMinSketch, int]:
    """Load a memory-mapped Count-Min Sketch and its document count from the shipped jar."""
    jar_path = SparkFiles.get(jar_name)
    if fcntl is None:
        return _load_count_min_sketch_in_memory(jar_path, resource_path)
    sketch_path, meta_path = _ensure_cached_sketch_files(jar_path, resource_path)
    with open(meta_path, "rb") as meta_file:
        num_documents = int(meta_file.read().decode("ascii"))
    return CountMinSketch.from_file(sketch_path), num_documents


def load_name_idf_sketch(jar_name: str) -> tuple[CountMinSketch, int]:
    """Load the name token sketch and its document count from the jar."""
    return load_count_min_sketch(jar_name, NAME_SKETCH_RESOURCE)


def compute_token_idf(sketch: CountMinSketch, num_documents: int, token: str) -> float:
    """Compute the inverse document frequency of ``token``."""
    return math.log(num_documents / max(1, sketch.estimate_count(token))) + 1.0


def compute_name_idf(
    sketch: CountMinSketch, num_documents: int, tokens: Sequence[str | None] | None
) -> dict[str, float]:
    """Compute inverse document frequency for each distinct token, or an empty map for null."""
    return {
        token: compute_token_idf(sketch, num_documents, token)
        for token in tokens or ()
        if token is not None
    }


_TOKEN_IDF_CACHE_SIZE = 100_000


@cache
def load_token_idf_lookups(jar_name: str) -> features.TokenIdfLookups:
    """Return lazy, cached name and address token IDF lookups backed by the shipped jar."""

    def bind_token_idf(resource_path: str) -> Callable[[str], float]:
        @lru_cache(maxsize=_TOKEN_IDF_CACHE_SIZE)
        def compute_idf(token: str) -> float:
            sketch, num_documents = load_count_min_sketch(jar_name, resource_path)
            return compute_token_idf(sketch, num_documents, token)

        return compute_idf

    return features.TokenIdfLookups(
        compute_name_idf=bind_token_idf(NAME_SKETCH_RESOURCE),
        compute_address_idf=bind_token_idf(ADDRESS_SKETCH_RESOURCE),
    )


def bind_name_idf_udf(jar_name: str) -> Callable[[Column], Column]:
    """Bind ``compute_name_idf`` over a string-array column using the shipped jar's sketch."""

    def compute_idf_map(tokens: list[str] | None) -> dict[str, float]:
        return compute_name_idf(*load_name_idf_sketch(jar_name), tokens)

    return F.udf(compute_idf_map, MapType(StringType(), DoubleType(), False))


def _build_feature_matrix(feature_columns: Sequence[pd.Series]):
    import numpy as np

    return np.column_stack(feature_columns).astype(np.float32)


def predict_match_probability(
    booster, feature_columns: Sequence[pd.Series]
) -> pd.Series:
    """Predict the positive-class probability for each row, treating NaN as missing."""
    import numpy as np

    return pd.Series(
        booster.inplace_predict(_build_feature_matrix(feature_columns)).astype(
            np.float64
        )
    )


def bind_match_probability_udf(
    jar_name: str, resource_path: str
) -> Callable[[list[Column]], Column]:
    """Bind ``predict_match_probability`` over feature columns in booster order.

    Args:
        jar_name: File name of the shipped model jar.
        resource_path: Booster path inside the jar.
    """

    def score_batch(*feature_columns: pd.Series) -> pd.Series:
        return predict_match_probability(
            load_xgboost_booster(jar_name, resource_path), feature_columns
        )

    udf: Callable[..., Column] = F.pandas_udf(  # ty: ignore[no-matching-overload]  # PySpark stubs lack a varargs pandas_udf overload
        score_batch, DoubleType()
    )
    return lambda feature_inputs: udf(*feature_inputs)


MARGIN_COLUMN = "margin"
PROBABILITY_COLUMN = "probability"


def predict_margin_and_probability(
    booster, feature_columns: Sequence[pd.Series]
) -> pd.DataFrame:
    """Predict the raw margin and positive-class probability for each row as doubles."""
    import numpy as np

    matrix = _build_feature_matrix(feature_columns)
    return pd.DataFrame(
        {
            MARGIN_COLUMN: booster.inplace_predict(matrix, predict_type="margin"),
            PROBABILITY_COLUMN: booster.inplace_predict(matrix),
        }
    ).astype(np.float64)


def bind_margin_and_probability_udf(
    jar_name: str, resource_path: str
) -> Callable[[list[Column]], Column]:
    """Bind ``predict_margin_and_probability`` as a pandas UDF using the shipped booster.

    Args:
        jar_name: File name of the shipped model jar.
        resource_path: Path to the booster inside the jar.
    """

    def score_batch(*feature_columns: pd.Series) -> pd.DataFrame:
        return predict_margin_and_probability(
            load_xgboost_booster(jar_name, resource_path), feature_columns
        )

    schema = StructType(
        [
            StructField(MARGIN_COLUMN, DoubleType()),
            StructField(PROBABILITY_COLUMN, DoubleType()),
        ]
    )
    udf = F.pandas_udf(score_batch, schema, F.PandasUDFType.SCALAR)
    return lambda feature_inputs: udf(*feature_inputs)

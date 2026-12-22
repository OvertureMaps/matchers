# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Test history pairs and place blocking on small inputs and a tiny model.

Blocking tests use stand-in engines. The jar fixture tests the real engines.
"""

import io
import json
import math
import os
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import xgboost
from conftest import CONFIG, FEATURES, NUM_DOCUMENTS
from pyspark.sql import Row
from pyspark.sql import functions as F

from overture_matchers.places import features
from overture_matchers.places.blocking import (
    PAIR_COLUMNS,
    SHUFFLE_PARTITIONS_CONF,
    get_blocking_pairs,
    get_candidate_baseline_blocking_pairs,
    get_candidate_candidate_blocking_pairs,
    get_linkage_blocking_pairs,
    set_default_shuffle_partitions,
)
from overture_matchers.places.model import (
    BLOCKING_BOOSTER_RESOURCE,
    PlacesModel,
    check_xgboost_version,
    compute_name_idf,
    load_name_idf_sketch,
    load_xgboost_booster,
    predict_match_probability,
)
from overture_matchers.prematch import generate_history_pairs
from overture_matchers.sketches import CountMinSketch, murmur3_32


@pytest.fixture(scope="module")
def shipped_jar_name(spark, jar):
    """Ship the model jar to workers and return its file name."""
    spark.sparkContext.addFile(jar)
    return os.path.basename(jar)


def compute_unit_idf(tokens):
    return F.map_from_entries(
        F.transform(F.array_distinct(tokens), lambda token: F.struct(token, F.lit(1.0)))
    )


def select_name_similarity_score(feature_columns):
    return feature_columns[FEATURES.index("name_similarity")]


def build_place_record(record_id, name, longitude=0.0, latitude=0.0, **extra):
    tokens = name.split() if name else None
    return Row(
        id=record_id,
        provider="p",
        longitude=longitude,
        latitude=latitude,
        house_number=None,
        address=None,
        address_clean=None,
        address_clean_tokens=None,
        country=None,
        normalized_phone=None,
        name=name,
        name_clean=name,
        name_clean_tokens=tokens,
        name_clean_stripped=name,
        name_clean_stripped_tokens=tokens,
        taxonomy_primary=None,
        website_domains=None,
        website_urls=None,
        **extra,
    )


def build_places_dataframe(spark, rows):
    return spark.createDataFrame(
        rows,
        "id string, provider string, longitude double, latitude double,"
        "house_number string, address string, address_clean string,"
        "address_clean_tokens array<string>, country string,"
        "normalized_phone string, name string, name_clean string,"
        "name_clean_tokens array<string>, name_clean_stripped string,"
        "name_clean_stripped_tokens array<string>, taxonomy_primary string,"
        "website_domains array<string>, website_urls array<string>",
    )


def test_count_min_sketch_matches_the_jvm_estimate(jar, tmp_path):
    with zipfile.ZipFile(jar) as jar_file:
        table = pq.read_table(
            io.BytesIO(jar_file.read("config/places/cms-names.parquet"))
        )
    cms_bytes = table.to_pylist()[0]["cms_bytes"]
    sketch = CountMinSketch(cms_bytes)
    assert [sketch.estimate_count(word) for word in ("cafe", "rare", "absent")] == [
        100,
        1,
        0,
    ]
    sketch.close()

    sketch_file = tmp_path / "names.cms"
    sketch_file.write_bytes(cms_bytes)
    mapped = CountMinSketch.from_file(sketch_file)
    try:
        assert [mapped.estimate_count(word) for word in ("cafe", "rare", "absent")] == [
            100,
            1,
            0,
        ]
    finally:
        mapped.close()

    with pytest.raises(ValueError, match="version 2"):
        CountMinSketch(b"\x00\x00\x00\x02" + bytes(20))

    bad_file = tmp_path / "bad.cms"
    bad_file.write_bytes(b"\x00\x00\x00\x02" + bytes(20))
    with pytest.raises(ValueError, match="version 2"):
        CountMinSketch.from_file(bad_file)


def test_ensure_cached_sketch_files_extracts_once_across_concurrent_callers(
    jar, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from overture_matchers.places import model

    extract_calls = 0
    original_extract = model._extract_sketch_to_cache

    def counting_extract(*args, **kwargs):
        nonlocal extract_calls
        extract_calls += 1
        return original_extract(*args, **kwargs)

    monkeypatch.setattr(model, "_extract_sketch_to_cache", counting_extract)
    cache_dir = str(tmp_path / "sketch-cache")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: model._ensure_cached_sketch_files(
                    jar, model.NAME_SKETCH_RESOURCE, cache_dir=cache_dir
                ),
                range(8),
            )
        )

    assert extract_calls == 1
    assert len(set(results)) == 1
    sketch_path, meta_path = results[0]
    with open(meta_path, encoding="ascii") as meta_file:
        assert int(meta_file.read()) == NUM_DOCUMENTS
    mapped = CountMinSketch.from_file(sketch_path)
    try:
        assert [mapped.estimate_count(word) for word in ("cafe", "rare", "absent")] == [
            100,
            1,
            0,
        ]
    finally:
        mapped.close()


def test_sketch_cache_uses_jar_directory_and_rejects_unsafe_cache_dirs(
    jar, tmp_path, monkeypatch
):
    import stat

    from overture_matchers.places import model

    default_dir = model._get_sketch_cache_dir(jar)
    assert os.path.dirname(default_dir) == os.path.dirname(os.path.abspath(jar))

    # Symlink cache directory is rejected.
    real_dir = tmp_path / "real"
    real_dir.mkdir(mode=0o700)
    symlink_dir = tmp_path / "link"
    symlink_dir.symlink_to(real_dir)
    with pytest.raises(PermissionError, match="not a directory"):
        model._ensure_cached_sketch_files(
            jar, model.NAME_SKETCH_RESOURCE, cache_dir=str(symlink_dir)
        )

    # Group- or world-writable directory is rejected.
    writable_dir = tmp_path / "writable"
    writable_dir.mkdir()
    writable_dir.chmod(0o777)
    with pytest.raises(PermissionError, match="group- or world-writable"):
        model._ensure_cached_sketch_files(
            jar, model.NAME_SKETCH_RESOURCE, cache_dir=str(writable_dir)
        )

    # Foreign-owned directory is rejected.
    foreign_dir = tmp_path / "foreign"
    foreign_dir.mkdir(mode=0o700)
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(foreign_dir).st_uid + 1)
    with pytest.raises(PermissionError, match="not owned by the current user"):
        model._ensure_cached_sketch_files(
            jar, model.NAME_SKETCH_RESOURCE, cache_dir=str(foreign_dir)
        )
    monkeypatch.undo()

    # Newly created directory gets restrictive permissions.
    fresh_dir = tmp_path / "fresh"
    model._ensure_cached_sketch_files(
        jar, model.NAME_SKETCH_RESOURCE, cache_dir=str(fresh_dir)
    )
    assert stat.S_IMODE(os.lstat(fresh_dir).st_mode) & 0o077 == 0


def test_load_count_min_sketch_falls_back_to_in_memory_without_fcntl(jar, monkeypatch):
    from pyspark import SparkFiles

    from overture_matchers.places import model

    model.load_count_min_sketch.cache_clear()
    monkeypatch.setattr(model, "fcntl", None)
    monkeypatch.setattr(SparkFiles, "get", lambda _: jar)
    try:
        sketch, num_documents = model.load_count_min_sketch(
            "fallback-test.jar", model.NAME_SKETCH_RESOURCE
        )
        assert num_documents == NUM_DOCUMENTS
        assert [sketch.estimate_count(word) for word in ("cafe", "rare", "absent")] == [
            100,
            1,
            0,
        ]
    finally:
        model.load_count_min_sketch.cache_clear()


def test_name_tfidf_overlap_weights_shared_tokens_by_the_smaller_map(spark):
    schema = "name_idf map<string,double>, base_name_idf map<string,double>"
    rows = [
        ({"a": 2.0, "b": 1.0, "c": 4.0}, {"a": 2.0, "z": 9.0}),
        ({"a": 1.0}, {"b": 1.0}),
        ({}, {"a": 1.0}),
    ]
    values = (
        spark.createDataFrame(rows, schema)
        .select(features.calculate_name_tfidf_overlap().alias("value"))
        .collect()
    )
    assert [row.value for row in values] == [1.0, 0.0, 0.0]


def test_murmur3_matches_spark_for_every_tail_length(spark):
    words = ["abcd", "a", "ab", "abc", "é", "日本", "café", "日本語", "\U0001f600x"]
    spark_hashes = (
        spark.createDataFrame([(w,) for w in words], "word string")
        .select(F.hash("word").alias("hash"))
        .collect()
    )
    assert [murmur3_32(w.encode("utf-8"), 42) for w in words] == [
        row.hash for row in spark_hashes
    ]


def test_model_rejects_an_unknown_blocking_feature(monkeypatch):
    monkeypatch.delitem(features.BLOCKING_FEATURES, "name_similarity")
    with pytest.raises(ValueError, match="name_similarity"):
        PlacesModel.from_config(CONFIG)


def test_model_reads_the_jar_config(spark, jar):
    assert PlacesModel.load(spark, jar) == PlacesModel(tuple(FEATURES), 0.5, 400.0)


def test_booster_from_a_newer_xgboost_is_rejected():
    model = json.loads(
        xgboost.train({}, xgboost.DMatrix([[0.0]], label=[0])).save_raw("json")
    )
    major, minor = (int(part) for part in xgboost.__version__.split(".")[:2])
    model["version"] = [major, minor, 0]
    check_xgboost_version(json.dumps(model).encode(), xgboost.__version__)
    for newer in ([major, minor + 1, 0], [major + 1, 0, 0]):
        model["version"] = newer
        with pytest.raises(RuntimeError, match="saved by XGBoost"):
            check_xgboost_version(json.dumps(model).encode(), xgboost.__version__)
    with pytest.raises(RuntimeError, match="JSON"):
        check_xgboost_version(b"binf", xgboost.__version__)


def test_generate_history_pairs_explodes_base_ids(spark):
    candidates = spark.createDataFrame(
        [("a", "p", ["x", "y"]), ("b", "p", None)],
        "id string, provider string, base_ids array<string>",
    )
    rows = generate_history_pairs(candidates).collect()
    assert [
        (row.id, row.base_id, row.composite_score, row.prediction) for row in rows
    ] == [
        ("a", "x", 1.0, 1),
        ("a", "y", 1.0, 1),
    ]
    assert {
        (row.record_type, row.base_record_type, row.base_provider) for row in rows
    } == {("candidate", "baseline", "p")}


def test_get_blocking_pairs_keeps_close_similar_pairs_in_id_order(spark):
    candidates = build_places_dataframe(
        spark,
        [
            build_place_record("b", "blue cafe", 0.0, 0.0),
            build_place_record("c", "blue cafe", 0.0, 0.001),  # 111 m away
            build_place_record("d", "blue cafe", 0.0, 1.0),  # too far
        ],
    )
    baseline = build_places_dataframe(
        spark,
        [
            build_place_record("a", "blue cafe", 0.0, 0.0005),
            build_place_record("e", "zzzzzz", 0.0, 0.0),  # close, but a different name
        ],
    )
    out = get_blocking_pairs(
        candidates,
        baseline,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
    )
    out.collect()
    plan = out._jdf.queryExecution().executedPlan().toString()
    assert "DistanceJoin" in plan
    assert out.columns[:3] == ["base_id", "base_provider", "base_record_type"]
    assert out.columns[-len(PAIR_COLUMNS) :] == list(PAIR_COLUMNS)
    pairs = {
        (row.id, row.base_id): (row.record_type, row.base_record_type)
        for row in out.collect()
    }
    assert pairs == {
        ("a", "b"): ("baseline", "candidate"),
        ("a", "c"): ("baseline", "candidate"),
        ("b", "c"): ("candidate", "candidate"),
    }


def test_get_linkage_blocking_pairs_joins_candidates_to_baseline_in_id_order(spark):
    candidates = build_places_dataframe(
        spark,
        [
            build_place_record("a0", "blue cafe", 0.0, 0.0),  # id < base_id
            build_place_record("z1", "blue cafe", 0.0, 0.001),  # id > base_id
            build_place_record("c3", "blue cafe", 0.0, 1.0),  # too far
        ],
    )
    baseline = build_places_dataframe(
        spark,
        [
            build_place_record("b1", "blue cafe", 0.0, 0.0005),
            build_place_record("b2", "zzzzzz", 0.0, 0.0),
        ],
    )
    out = get_linkage_blocking_pairs(
        candidates,
        baseline,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
    )
    rows = out.collect()
    assert "DistanceJoin" in out._jdf.queryExecution().executedPlan().toString()
    assert {
        (row.id, row.base_id): (row.record_type, row.base_record_type) for row in rows
    } == {
        ("a0", "b1"): ("candidate", "baseline"),
        ("b1", "z1"): ("baseline", "candidate"),
    }


def test_get_candidate_candidate_blocking_pairs_self_joins_candidates_only(spark):
    candidates = build_places_dataframe(
        spark,
        [
            build_place_record("c1", "blue cafe", 0.0, 0.0),
            build_place_record("c2", "blue cafe", 0.0, 0.001),
            build_place_record("c3", "blue cafe", 0.0, 1.0),  # too far
            build_place_record("c4", "zzzzzz", 0.0, 0.0),  # different name
        ],
    )
    out = get_candidate_candidate_blocking_pairs(
        candidates,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
    )
    rows = out.collect()
    assert "DistanceJoin" in out._jdf.queryExecution().executedPlan().toString()
    assert {
        (row.id, row.base_id): (row.record_type, row.base_record_type) for row in rows
    } == {
        ("c1", "c2"): ("candidate", "candidate"),
    }


def test_get_candidate_baseline_blocking_pairs_controls_baseline_baseline_and_excludes_cc(
    spark,
):
    candidates = build_places_dataframe(
        spark,
        [
            build_place_record("c1", "blue cafe", 0.0, 0.0),
            build_place_record("c2", "blue cafe", 0.0, 0.0004),
        ],
    )
    baseline = build_places_dataframe(
        spark,
        [
            build_place_record("b1", "blue cafe", 0.0, 0.0002),
            build_place_record("b2", "blue cafe", 0.0, 0.0006),
        ],
    )
    cb_only = get_candidate_baseline_blocking_pairs(
        candidates,
        baseline,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
        include_baseline_baseline=False,
    )
    assert {
        (row.id, row.base_id): (row.record_type, row.base_record_type)
        for row in cb_only.collect()
    } == {
        ("b1", "c1"): ("baseline", "candidate"),
        ("b1", "c2"): ("baseline", "candidate"),
        ("b2", "c1"): ("baseline", "candidate"),
        ("b2", "c2"): ("baseline", "candidate"),
    }

    cb_and_bb = get_candidate_baseline_blocking_pairs(
        candidates,
        baseline,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
        include_baseline_baseline=True,
    )
    assert {
        (row.id, row.base_id): (row.record_type, row.base_record_type)
        for row in cb_and_bb.collect()
    } == {
        ("b1", "b2"): ("baseline", "baseline"),
        ("b1", "c1"): ("baseline", "candidate"),
        ("b1", "c2"): ("baseline", "candidate"),
        ("b2", "c1"): ("baseline", "candidate"),
        ("b2", "c2"): ("baseline", "candidate"),
    }


def test_get_linkage_blocking_pairs_does_not_fan_out_shared_id_and_provider(spark):
    candidates = build_places_dataframe(
        spark,
        [build_place_record("shared", "blue cafe", 0.0, 0.0)],
    )
    baseline = build_places_dataframe(
        spark,
        [
            build_place_record("shared", "blue cafe", 0.0, 0.0),
            build_place_record("b1", "blue cafe", 0.0, 0.0005),
        ],
    )
    out = get_linkage_blocking_pairs(
        candidates,
        baseline,
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
    )
    rows = [
        (row.id, row.record_type, row.base_id, row.base_record_type)
        for row in out.collect()
    ]
    assert sorted(rows) == [
        ("b1", "baseline", "shared", "candidate"),
        ("shared", "candidate", "shared", "baseline"),
    ]


def test_get_blocking_pairs_keeps_pairs_with_null_providers(spark):
    records = build_places_dataframe(
        spark,
        [
            build_place_record("a", "blue cafe", 0.0, 0.0),
            build_place_record("b", "blue cafe", 0.0, 0.001),
        ],
    ).withColumn("provider", F.lit(None).cast("string"))
    out = get_blocking_pairs(
        records,
        records.limit(0),
        PlacesModel.from_config(CONFIG),
        compute_unit_idf,
        select_name_similarity_score,
    )
    assert [(row.id, row.base_id) for row in out.collect()] == [("a", "b")]


def test_set_default_shuffle_partitions_applies_only_when_unset(spark):
    session = spark.newSession()
    session.conf.unset(SHUFFLE_PARTITIONS_CONF)
    set_default_shuffle_partitions(session)
    assert session.conf.get(SHUFFLE_PARTITIONS_CONF) == "1920"
    session.conf.set(SHUFFLE_PARTITIONS_CONF, "64")
    set_default_shuffle_partitions(session)
    assert session.conf.get(SHUFFLE_PARTITIONS_CONF) == "64"


def test_compute_name_idf_weighs_rare_tokens_more(shipped_jar_name):
    sketch, num_documents = load_name_idf_sketch(shipped_jar_name)
    got = compute_name_idf(sketch, num_documents, ["cafe", "rare", "cafe", None])
    assert got == pytest.approx(
        {
            "cafe": math.log(NUM_DOCUMENTS / 100) + 1,
            "rare": math.log(NUM_DOCUMENTS / 1) + 1,
        }
    )
    assert compute_name_idf(sketch, num_documents, None) == {}


def test_predict_match_probability_matches_the_booster(shipped_jar_name):
    booster = load_xgboost_booster(shipped_jar_name, BLOCKING_BOOSTER_RESOURCE)
    feature_columns = [
        pd.Series([0.5, 0.0]),
        pd.Series([1.0, float("nan")]),
        pd.Series([10.0, 300.0]),
    ]
    expected = booster.inplace_predict(
        np.column_stack(feature_columns).astype(np.float32)
    )
    assert predict_match_probability(
        booster, feature_columns
    ).tolist() == pytest.approx(expected.tolist())


@pytest.mark.parametrize("name", sorted(features.BLOCKING_FEATURES))
def test_features_read_only_their_declared_inputs(spark, name):
    inputs = features.BLOCKING_FEATURE_INPUTS[name]
    types = {features.NAME_IDF: "map<string,double>"}
    schema = ", ".join(
        [
            f"{features.GEO_DISTANCE} double",
            *(
                f"{side}{column_name} {types.get(column_name, 'string')}"
                for column_name in inputs
                for side in ("", "base_")
            ),
        ]
    )
    df = spark.createDataFrame([], schema)
    df.select(features.BLOCKING_FEATURES[name]()).collect()


def test_calculate_pair_features(spark):
    column_names = [
        "name_clean",
        "base_name_clean",
        "normalized_phone",
        "base_normalized_phone",
        "country",
        "base_country",
        "house_number",
        "base_house_number",
    ]
    rows = [
        ("abcd", "abce", "123456789", "000456789", "US", "US", "1", "1"),
        (None, "", "123456789", "000456789", None, "US", "1", "2"),
        ("x", "x", "", "5", "US", "US", None, "2"),
    ]
    df = spark.createDataFrame(
        rows, ", ".join(f"{column_name} string" for column_name in column_names)
    )
    got = df.select(
        features.calculate_name_similarity().alias("n"),
        features.calculate_phone_number_similarity_availability().alias("p"),
        features.calculate_house_number_similarity_availability().alias("h"),
    ).collect()
    assert [tuple(row) for row in got] == [
        (0.75, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, -1.0, -1.0),
    ]

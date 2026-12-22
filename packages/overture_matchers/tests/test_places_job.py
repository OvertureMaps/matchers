# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests the places job wiring: stage chaining, output names, local runner and job."""

import json
import zipfile

import numpy as np
import pytest
from conftest import train_xgboost_booster
from pyspark.sql import functions as F

from overture_matchers.core.local import run_local
from overture_matchers.core.stages import (
    AssignIdsOutput,
    CandidateClusterOutput,
    MatchingOutput,
    MetricsOutput,
    RawInputs,
    SetupOutput,
)
from overture_matchers.places import job
from overture_matchers.places.blocking import SPATIAL_JOIN_CONF
from overture_matchers.places.metrics.inputs import PlacesMetricInputs


def test_output_names_match_scala_postfixes_and_are_unique():
    fields = [
        f
        for t in (SetupOutput, MatchingOutput, AssignIdsOutput, MetricsOutput)
        for f in t._fields
    ]
    assert sorted(fields) == sorted(
        ["candidates", "baseline", "matches", "final", "fallout", "metrics"]
    )


@pytest.fixture
def params(spark, tmp_path):
    for side in ("candidates", "baseline"):
        spark.range(2).write.parquet(str(tmp_path / side))
    return {
        "outputPath": str(tmp_path / "run"),
        "input": {"place": [str(tmp_path / "candidates")]},
        "baseline": {"place": [str(tmp_path / "baseline")]},
        "provider": "acme",
        "modelJar": "/tmp/model.jar",
    }


@pytest.fixture
def restore_job_conf(spark):
    saved = {key: spark.conf.get(key, None) for key in SPATIAL_JOIN_CONF}
    yield
    for key, value in saved.items():
        if value is None:
            spark.conf.unset(key)
        else:
            spark.conf.set(key, value)


@pytest.fixture
def stub_stages(spark, monkeypatch, restore_job_conf):
    def setup(
        raw,
        provider,
        baseline_provider=None,
        match_history=True,
        blocking_resolution=16,
    ) -> SetupOutput:
        return SetupOutput(spark.range(1), spark.range(1))

    def matching(prepared, model_jar, **kwargs) -> MatchingOutput:
        raise NotImplementedError("matching is not ported")

    monkeypatch.setattr(job, "setup", setup)
    monkeypatch.setattr(job, "matching", matching)


def test_job_writes_config_then_stops_at_first_stub(
    spark, tmp_path, params, stub_stages
):
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    runner = job.PlacesMatchingJob()
    runner.spark = spark
    result = runner.run(params)
    assert isinstance(result.exception, NotImplementedError)
    assert (tmp_path / "run" / "config.json").is_file()
    assert {key: spark.conf.get(key) for key in SPATIAL_JOIN_CONF} == SPATIAL_JOIN_CONF
    assert spark.conf.get("spark.sql.adaptive.enabled") == "true"
    assert "matching" in str(result.exception)
    assert not (tmp_path / "run" / "_completed_stages" / "matching").exists()


def test_run_rejects_inputs_without_a_place_entry(spark, tmp_path, params):
    params["input"] = {"building": params["input"]["place"]}
    with pytest.raises(ValueError, match="'place' entry"):
        job.run(spark, job.RunConfig.from_params(params))


def test_run_rejects_a_missing_model_jar(spark, params):
    del params["modelJar"]
    with pytest.raises(ValueError, match="modelJar"):
        job.run(spark, job.RunConfig.from_params(params))


def test_matching_rejects_output_debug_without_output_path(spark):
    prepared = SetupOutput(spark.range(1), spark.range(1))
    with pytest.raises(ValueError, match="output_debug requires output_path"):
        job.matching(prepared, "/tmp/model.jar", output_path=None, output_debug=True)


def test_run_chains_stage_outputs_and_skips_on_rerun(
    spark, params, monkeypatch, restore_job_conf
):
    calls = {}

    def setup(
        raw,
        provider,
        baseline_provider=None,
        match_history=True,
        blocking_resolution=16,
    ) -> SetupOutput:
        calls["setup"] = (raw.candidates.count(), match_history, blocking_resolution)
        return SetupOutput(spark.range(3), spark.range(4))

    def matching(
        prepared,
        model_jar,
        output_path=None,
        embeddings_cache_table=None,
        output_debug=True,
    ) -> MatchingOutput:
        calls["matching"] = (
            prepared.candidates.count(),
            prepared.baseline.count(),
            model_jar,
            output_path,
            output_debug,
        )
        return MatchingOutput(spark.range(5))

    def assign_ids(
        raw, prepared, matched, provider, output_path=None
    ) -> AssignIdsOutput:
        calls["assign_ids"] = (matched.matches.count(), provider, output_path)
        return AssignIdsOutput(spark.range(6), spark.range(7))

    def metrics(
        raw, prepared, matched, assigned, provider, add_places_inputs=None
    ) -> MetricsOutput:
        calls["metrics"] = (
            assigned.final.count(),
            assigned.fallout.count(),
            add_places_inputs("shared"),
        )
        return MetricsOutput(spark.range(1))

    def load_places_metric_inputs(spark, config, feature_type, shared):
        return (shared, "loaded")

    for fake in (setup, matching, assign_ids, metrics, load_places_metric_inputs):
        monkeypatch.setattr(job, fake.__name__, fake)
    config = job.RunConfig.from_params(
        params
        | {"matchHistory": "false", "blockingResolution": 14, "outputDebug": "false"}
    )
    job.run(spark, config)
    run = params["outputPath"]
    assert calls == {
        "setup": (2, False, 14),
        "matching": (3, 4, config.model_jar, run, False),
        "assign_ids": (5, config.provider, run),
        "metrics": (6, 7, ("shared", "loaded")),
    }
    calls.clear()
    job.run(spark, config)
    assert calls == {}


def test_run_local_reads_params_file(spark, tmp_path, params, stub_stages):
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))
    with pytest.raises(NotImplementedError, match="matching"):
        run_local(job.run, str(params_file), spark=spark)
    assert (tmp_path / "run" / "config.json").is_file()


def test_run_local_passes_model_jar_to_new_session(
    spark, tmp_path, params, monkeypatch
):
    seen = []

    def fake_session(**kwargs):
        seen.append(kwargs["extra_spark_conf"])
        return spark

    monkeypatch.setattr(
        "overture_matchers.core.local.getSparkSedonaSession", fake_session
    )
    local_jar = tmp_path / "model.jar"
    local_jar.write_bytes(b"")

    with_remote_jar = tmp_path / "with_jar.json"
    with_remote_jar.write_text(json.dumps(params | {"modelJar": "s3://b/model.jar"}))
    run_local(lambda s, c: None, str(with_remote_jar))

    with_file_uri = tmp_path / "with_file_uri.json"
    with_file_uri.write_text(
        json.dumps(
            params
            | {"modelJar": local_jar.as_uri(), "outputPath": str(tmp_path / "run_uri")}
        )
    )
    run_local(lambda s, c: None, str(with_file_uri))

    without_jar = tmp_path / "without_jar.json"
    without_jar.write_text(
        json.dumps(
            {k: v for k, v in params.items() if k != "modelJar"}
            | {"outputPath": str(tmp_path / "run2")}
        )
    )
    run_local(lambda s, c: None, str(without_jar))

    assert seen == [
        {"spark.jars": "s3a://b/model.jar"},
        {"spark.jars": local_jar.as_uri()},
        {},
    ]


@pytest.mark.parametrize("bad_jar", ["/no/such.jar", "file:///no/such.jar"])
def test_run_local_rejects_missing_local_model_jar(tmp_path, params, bad_jar):
    params_file = tmp_path / "bad_jar.json"
    params_file.write_text(json.dumps(params | {"modelJar": bad_jar}))
    with pytest.raises(FileNotFoundError):
        run_local(lambda s, c: None, str(params_file))


def test_assign_ids_and_metrics_stages(spark, tmp_path):
    raw = RawInputs(
        spark.createDataFrame([("a", "x"), ("b", "y")], "id string, name string"),
        spark.createDataFrame([("B1", "acme")], "id string, provider string"),
    )
    prepared = SetupOutput(
        spark.createDataFrame(
            [("a", None), ("b", None)], "id string, base_ids array<string>"
        ),
        spark.createDataFrame(
            [("B1", "acme", 1)], "id string, provider string, active int"
        ),
    )
    matched = MatchingOutput(
        spark.createDataFrame(
            [
                (
                    "1",
                    "a",
                    "candidate",
                    "B1",
                    "baseline",
                    "match",
                    "candidate_baseline",
                    0.9,
                ),
                ("2", "b", "candidate", None, None, "nomatch", "nomatch", -1.0),
            ],
            "cluster_id string, id string, record_type string, base_id string, "
            "base_record_type string, match_type string, match_sub_type string, "
            "composite_score double",
        )
    )
    assigned = job.assign_ids(raw, prepared, matched, "acme", str(tmp_path))
    final = {r["name"]: r["id"] for r in assigned.final.collect()}
    assert final["x"] == "B1"
    assert final["y"] not in ("b", "B1")
    assert assigned.fallout.count() == 0

    scores = spark.createDataFrame([(0.9,)], "composite_score double")
    out = job.metrics(
        raw,
        prepared,
        matched,
        assigned,
        "acme",
        add_places_inputs=lambda shared: PlacesMetricInputs.from_shared_inputs(
            shared, scores=scores
        ),
    )
    rows = {
        (r["metric_id"], r["sub_partition"]): r["value"] for r in out.metrics.collect()
    }
    assert rows[("MatchGERSIdUniquenessCheck", "")] == 1.0
    assert rows[("MatchScoreDistribution", "clear_match")] == 1


def test_get_jar_file_name_decodes_uris_but_not_plain_paths():
    assert job.get_jar_file_name("s3a://b/dir/places%20model.jar") == "places model.jar"
    assert job.get_jar_file_name("/tmp/places%20model.jar") == "places%20model.jar"


def test_run_linkage_mode_runs_match_by_linkage_and_stops(
    spark, params, monkeypatch, restore_job_conf
):
    ran = []

    def setup(raw, provider, **_kwargs) -> SetupOutput:
        ran.append("setup")
        return SetupOutput(spark.range(1), spark.range(1))

    def match_by_linkage(prepared, model_jar, **_kwargs) -> MatchingOutput:
        ran.append("match_by_linkage")
        return MatchingOutput(spark.range(1))

    def matching(*_args, **_kwargs) -> MatchingOutput:
        raise AssertionError("conflation matching should not run in linkage mode")

    def assign_ids(*_args, **_kwargs) -> AssignIdsOutput:
        raise AssertionError("assign_ids should not run in linkage mode")

    def metrics(*_args, **_kwargs) -> MetricsOutput:
        raise AssertionError("metrics should not run in linkage mode")

    for fake in (setup, match_by_linkage, matching, assign_ids, metrics):
        monkeypatch.setattr(job, fake.__name__, fake)

    config = job.RunConfig.from_params(params | {"mode": "linkage"})
    job.run(spark, config)
    assert ran == ["setup", "match_by_linkage"]

    job.run(spark, config)
    assert ran == ["setup", "match_by_linkage"]


def test_match_by_linkage_rejects_null_or_repeated_candidate_ids(spark):
    baseline = spark.createDataFrame([("b1",)], "id string")
    for rows in ([("c1",), ("c1",)], [(None,)]):
        candidates = spark.createDataFrame(rows, "id string")
        with pytest.raises(ValueError, match="null ID|repeated IDs"):
            job.match_by_linkage(SetupOutput(candidates, baseline), "unused.jar")


def test_run_candidate_candidate_mode_chains_stages_and_skips_on_rerun(
    spark, tmp_path, monkeypatch, restore_job_conf
):
    spark.range(3).write.parquet(str(tmp_path / "candidates"))
    calls = {}

    def setup_candidates(
        raw_candidates, provider, blocking_resolution=16
    ) -> SetupOutput:
        calls["setup_candidates"] = (
            raw_candidates.count(),
            provider,
            blocking_resolution,
        )
        return SetupOutput(spark.range(3), spark.range(0))

    def match_candidate_candidate(
        prepared,
        model_jar,
        output_path=None,
        embeddings_cache_table=None,
        output_debug=True,
    ) -> MatchingOutput:
        calls["match_candidate_candidate"] = (
            prepared.candidates.count(),
            model_jar,
            output_path,
            output_debug,
        )
        return MatchingOutput(spark.range(4))

    def select_candidate_clusters(raw_candidates, matched) -> CandidateClusterOutput:
        calls["select_candidate_clusters"] = (
            raw_candidates.count(),
            matched.matches.count(),
        )
        return CandidateClusterOutput(spark.range(2), spark.range(3))

    def metrics_candidate_candidate(
        raw_candidates,
        prepared,
        matched,
        clustered,
        provider,
        add_places_inputs=None,
    ) -> MetricsOutput:
        calls["metrics_candidate_candidate"] = (
            clustered.final.count(),
            clustered.candidate_cluster_map.count(),
            add_places_inputs("shared"),
        )
        return MetricsOutput(spark.range(1))

    def load_places_metric_inputs(spark, config, feature_type, shared):
        return (shared, "loaded")

    for fake in (
        setup_candidates,
        match_candidate_candidate,
        select_candidate_clusters,
        metrics_candidate_candidate,
        load_places_metric_inputs,
    ):
        monkeypatch.setattr(job, fake.__name__, fake)

    run_path = str(tmp_path / "cc_run")
    config = job.RunConfig.from_params(
        {
            "outputPath": run_path,
            "input": {"place": [str(tmp_path / "candidates")]},
            "provider": "acme",
            "modelJar": "/tmp/model.jar",
            "mode": "candidate_candidate",
            "blockingResolution": 14,
            "outputDebug": "false",
        }
    )
    job.run(spark, config)
    assert calls == {
        "setup_candidates": (3, "acme", 14),
        "match_candidate_candidate": (3, "/tmp/model.jar", run_path, False),
        "select_candidate_clusters": (3, 4),
        "metrics_candidate_candidate": (2, 3, ("shared", "loaded")),
    }
    calls.clear()
    job.run(spark, config)
    assert calls == {}


def test_run_candidate_baseline_mode_chains_stages_and_validates_cluster_map(
    spark, tmp_path, params, monkeypatch, restore_job_conf
):
    spark.createDataFrame([("c1",), ("c3",)], "id string").write.mode(
        "overwrite"
    ).parquet(str(tmp_path / "candidates"))
    cluster_map_path = tmp_path / "cluster_map"
    spark.createDataFrame(
        [("c1", "c1", "k1"), ("c2", "c1", "k1"), ("c3", "c3", "k2")],
        "id string, selected_id string, cluster_id string",
    ).write.parquet(str(cluster_map_path))

    calls = {}

    def setup(
        raw,
        provider,
        baseline_provider=None,
        match_history=True,
        blocking_resolution=16,
    ) -> SetupOutput:
        calls["setup"] = (raw.candidates.count(), match_history)
        return SetupOutput(spark.range(2), spark.range(2))

    def match_candidate_baseline(
        prepared,
        model_jar,
        output_path=None,
        embeddings_cache_table=None,
        output_debug=True,
        include_baseline_baseline=False,
    ) -> MatchingOutput:
        calls["match_candidate_baseline"] = (include_baseline_baseline, output_debug)
        return MatchingOutput(spark.range(3))

    def assign_ids(
        raw,
        prepared,
        matched,
        provider,
        output_path=None,
        candidate_cluster_map=None,
    ) -> AssignIdsOutput:
        calls["assign_ids"] = (
            matched.matches.count(),
            None if candidate_cluster_map is None else candidate_cluster_map.count(),
        )
        return AssignIdsOutput(spark.range(2), spark.range(1))

    def metrics(
        raw, prepared, matched, assigned, provider, add_places_inputs=None
    ) -> MetricsOutput:
        calls["metrics"] = (assigned.final.count(), assigned.fallout.count())
        return MetricsOutput(spark.range(1))

    for fake in (setup, match_candidate_baseline, assign_ids, metrics):
        monkeypatch.setattr(job, fake.__name__, fake)

    cb_params = params | {
        "mode": "candidate_baseline",
        "includeBaselineBaseline": "true",
        "candidateClusterMap": {"place": [str(cluster_map_path)]},
    }
    config = job.RunConfig.from_params(cb_params)
    job.run(spark, config)
    assert calls == {
        "setup": (2, True),
        "match_candidate_baseline": (True, True),
        "assign_ids": (3, 3),
        "metrics": (2, 1),
    }

    calls.clear()
    job.run(spark, config)
    assert calls == {}

    # Mismatched cluster map fails fast before setup runs.
    bad_map_path = tmp_path / "bad_cluster_map"
    spark.createDataFrame(
        [("c1", "c1", "k1")],
        "id string, selected_id string, cluster_id string",
    ).write.parquet(str(bad_map_path))
    bad_config = job.RunConfig.from_params(
        params
        | {
            "outputPath": str(tmp_path / "bad_cb_run"),
            "mode": "candidate_baseline",
            "candidateClusterMap": {"place": [str(bad_map_path)]},
        }
    )
    with pytest.raises(ValueError, match="not selected_ids"):
        job.run(spark, bad_config)
    assert calls == {}


def _build_full_model_jar(base_jar_path: str, destination) -> str:
    """Copy the blocking model jar and add a tiny scoring config and booster."""
    rng = np.random.default_rng(7)
    feature_matrix = rng.random((400, 2)) * [1.0, 400.0]
    labels = ((feature_matrix[:, 0] > 0.7) & (feature_matrix[:, 1] < 250.0)).astype(int)
    scoring_booster = train_xgboost_booster(feature_matrix, labels)
    scoring_config = {
        "feature_order": ["name_similarity", "geo_distance"],
        "prediction_threshold": 0.5,
    }
    with (
        zipfile.ZipFile(base_jar_path, "r") as src,
        zipfile.ZipFile(destination, "w") as dst,
    ):
        for entry in src.infolist():
            dst.writestr(entry, src.read(entry.filename))
        dst.writestr("places_matcher_model/metadata/config", json.dumps(scoring_config))
        dst.writestr("places_matcher_model/data/model", scoring_booster)
    return str(destination)


def _make_prepared_place_df(spark, rows, include_base_ids=False, include_active=False):
    schema = (
        "id string, name string, address string, name_clean string, "
        "name_clean_tokens array<string>, name_clean_stripped string, "
        "name_clean_stripped_tokens array<string>, address_clean string, "
        "address_clean_tokens array<string>, latitude double, longitude double, "
        "house_number string, country string, normalized_phone string, "
        "blocking_keys array<string>, primary_source string, signature string, "
        "provider string, taxonomy_primary string, "
        "website_domains array<string>, website_urls array<string>"
    )
    data = [
        (
            record_id,
            name,
            "1 main st",
            name,
            name.split(),
            name,
            name.split(),
            "1 main st",
            ["1", "main", "st"],
            lat,
            lon,
            "1",
            country,
            None,
            ["0"],
            "acme",
            f"acme@0@{name}",
            provider,
            "cafe",
            [],
            [],
        )
        for record_id, name, lat, lon, country, provider in rows
    ]
    df = spark.createDataFrame(data, schema)
    if include_base_ids:
        df = df.withColumn("base_ids", F.lit(None).cast("array<string>"))
    if include_active:
        df = df.withColumn("active", F.lit(1))
    return df


def test_candidate_candidate_mode_matches_conflation_with_empty_baseline(
    spark, jar, tmp_path, monkeypatch, restore_job_conf
):
    """End-to-end equivalence: candidate_candidate == conflation with empty baseline."""
    full_jar = _build_full_model_jar(jar, tmp_path / "full-model.jar")

    # 3-record cluster (c1, c2, c3), 2-record cluster (c4, c5), 2 singletons (c6, c7)
    candidate_rows = [
        ("c1", "blue cafe", 0.0, 0.0, "US", "acme"),
        ("c2", "blue cafe", 0.0, 0.0005, "US", "acme"),
        ("c3", "blue cafe", 0.0, 0.0010, "US", "acme"),
        ("c4", "green bakery", 1.0, 1.0, "CA", "acme"),
        ("c5", "green bakery", 1.0, 1.0005, "CA", "acme"),
        ("c6", "solo diner", 2.0, 2.0, "US", "acme"),
        ("c7", "unique bookstore", 0.0, 0.0002, "US", "acme"),
    ]
    raw_candidates = spark.createDataFrame(
        [(r[0], r[1], r[4]) for r in candidate_rows],
        "id string, raw_name string, raw_country string",
    )
    raw_baseline_empty = spark.createDataFrame(
        [], "id string, raw_name string, raw_country string"
    )
    candidates_path = tmp_path / "raw_candidates"
    empty_baseline_path = tmp_path / "empty_baseline"
    raw_candidates.write.parquet(str(candidates_path))
    raw_baseline_empty.write.parquet(str(empty_baseline_path))

    # Stub only setup / setup_candidates so libpostal data is not needed;
    # blocking, scoring, GraphFrames clustering, selection, ID assignment,
    # cluster mapping, and metrics all run end-to-end.
    def fake_setup(
        raw,
        provider,
        baseline_provider=None,
        match_history=True,
        blocking_resolution=16,
    ) -> SetupOutput:
        return SetupOutput(
            _make_prepared_place_df(spark, candidate_rows, include_base_ids=True),
            _make_prepared_place_df(spark, [], include_active=True),
        )

    def fake_setup_candidates(raw_df, provider, blocking_resolution=16) -> SetupOutput:
        return SetupOutput(
            _make_prepared_place_df(spark, candidate_rows),
            _make_prepared_place_df(spark, [], include_active=True),
        )

    monkeypatch.setattr(job, "setup", fake_setup)
    monkeypatch.setattr(job, "setup_candidates", fake_setup_candidates)

    conflation_out = tmp_path / "conflation_empty_baseline"
    cc_out = tmp_path / "candidate_candidate_run"

    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(conflation_out),
                "input": {"place": [str(candidates_path)]},
                "baseline": {"place": [str(empty_baseline_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "conflation",
            }
        ),
    )
    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(cc_out),
                "input": {"place": [str(candidates_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "candidate_candidate",
            }
        ),
    )

    # 0. Empty baseline/type=place is written with the exact prepare_baseline schema
    conf_baseline = spark.read.parquet(str(conflation_out / "baseline/type=place"))
    cc_baseline = spark.read.parquet(str(cc_out / "baseline/type=place"))
    assert cc_baseline.count() == 0
    assert cc_baseline.dtypes == conf_baseline.dtypes

    # 1. Blocking pairs are identical
    conf_blocking = {
        (r.id, r.base_id, r.record_type, r.base_record_type)
        for r in spark.read.parquet(
            str(conflation_out / "blocking/type=place")
        ).collect()
    }
    cc_blocking = {
        (r.id, r.base_id, r.record_type, r.base_record_type)
        for r in spark.read.parquet(str(cc_out / "blocking/type=place")).collect()
    }
    assert cc_blocking == conf_blocking
    assert len(cc_blocking) > 0

    # 2. Scores are identical
    conf_scores = {
        (r.id, r.base_id): (r.composite_score, r.prediction)
        for r in spark.read.parquet(str(conflation_out / "scores/type=place")).collect()
    }
    cc_scores = {
        (r.id, r.base_id): (r.composite_score, r.prediction)
        for r in spark.read.parquet(str(cc_out / "scores/type=place")).collect()
    }
    assert cc_scores.keys() == conf_scores.keys()
    for pair_key, (score, pred) in conf_scores.items():
        assert cc_scores[pair_key][0] == pytest.approx(score)
        assert cc_scores[pair_key][1] == pred

    # 3. Matches pairs and connected-component cluster memberships are identical
    conf_matches = spark.read.parquet(
        str(conflation_out / "matches/type=place")
    ).collect()
    cc_matches = spark.read.parquet(str(cc_out / "matches/type=place")).collect()
    assert {(r.id, r.base_id, r.match_type, r.match_sub_type) for r in cc_matches} == {
        (r.id, r.base_id, r.match_type, r.match_sub_type) for r in conf_matches
    }

    def cluster_memberships(rows):
        groups: dict[str, set[str]] = {}
        for row in rows:
            members = groups.setdefault(row.cluster_id, set())
            if row.id is not None:
                members.add(row.id)
            if row.base_id is not None:
                members.add(row.base_id)
        return {frozenset(m) for m in groups.values()}

    assert cluster_memberships(cc_matches) == cluster_memberships(conf_matches)
    assert cluster_memberships(cc_matches) == {
        frozenset({"c1", "c2", "c3"}),
        frozenset({"c4", "c5"}),
        frozenset({"c6"}),
        frozenset({"c7"}),
    }

    # 4. Surviving candidates match conflation idMap.id, preserving original IDs & schema
    conf_id_map = spark.read.parquet(str(conflation_out / "idMap/type=place"))
    conf_surviving_ids = {r.id for r in conf_id_map.collect()}
    cc_final = spark.read.parquet(str(cc_out / "final/type=place"))
    assert cc_final.columns == raw_candidates.columns
    cc_surviving_ids = {r.id for r in cc_final.collect()}
    assert cc_surviving_ids == conf_surviving_ids
    assert len(cc_surviving_ids) == 4
    # No new UUIDs generated: every id in cc_final is an original candidate id
    assert cc_surviving_ids.issubset({r[0] for r in candidate_rows})

    # 5. candidate_cluster_map covers all candidates, selected == surviving,
    #    non-selected == conflation fallout
    cc_map_rows = spark.read.parquet(
        str(cc_out / "candidate_cluster_map/type=place")
    ).collect()
    assert {r.id for r in cc_map_rows} == {r[0] for r in candidate_rows}
    assert {r.id for r in cc_map_rows if r.id == r.selected_id} == conf_surviving_ids
    cc_duplicates = {
        (r.id, r.selected_id) for r in cc_map_rows if r.id != r.selected_id
    }
    conf_fallout = {
        (r.id, r.duplicate_of)
        for r in spark.read.parquet(
            str(conflation_out / "fallout/type=place")
        ).collect()
    }
    assert cc_duplicates == conf_fallout
    assert len(cc_duplicates) == 3

    # 6. Every metric emitted by candidate_candidate matches conflation's metric value
    conf_metrics = {
        (r.metric_id, r.sub_partition): r.value
        for r in spark.read.parquet(
            str(conflation_out / "metrics/type=place")
        ).collect()
    }
    cc_metrics = {
        (r.metric_id, r.sub_partition): r.value
        for r in spark.read.parquet(str(cc_out / "metrics/type=place")).collect()
    }
    assert len(cc_metrics) > 0
    for key, cc_value in cc_metrics.items():
        assert key in conf_metrics, f"metric {key} missing from conflation output"
        assert cc_value == pytest.approx(conf_metrics[key]), (
            f"metric {key} diverged: cc={cc_value}, conflation={conf_metrics[key]}"
        )


def test_two_process_candidate_candidate_then_candidate_baseline_composes_fallout(
    spark, jar, tmp_path, monkeypatch, restore_job_conf
):
    """Feed candidate_candidate outputs or full candidates into candidate_baseline."""
    full_jar = _build_full_model_jar(jar, tmp_path / "full-model-2step.jar")

    # Distances at equator (1 deg ~ 111.3 km), blocking radius 400m, scoring < 250m:
    # - c1 (0.0) & c2 (0.0002): ~22m apart -> cluster in CC.
    # - c3 (0.0039): >400m from c1 & c2 (separate in CC), ~211m from b1 (merges in CB).
    # - b1 (0.0020) & b2 (0.0022): ~22m apart -> BB match only when enabled.
    candidate_rows = [
        ("c1", "blue cafe", 0.0, 0.0, "US", "acme"),
        ("c2", "blue cafe", 0.0, 0.0002, "US", "acme"),
        ("c3", "blue cafe", 0.0, 0.0039, "US", "acme"),
        ("c4", "solo diner", 2.0, 2.0, "US", "acme"),
    ]
    baseline_rows = [
        ("b1", "blue cafe", 0.0, 0.0020, "US", "overture"),
        ("b2", "blue cafe", 0.0, 0.0022, "US", "overture"),
    ]
    candidates_by_id = {r[0]: r for r in candidate_rows}

    raw_candidates = spark.createDataFrame(
        [(r[0], r[1]) for r in candidate_rows], "id string, raw_name string"
    )
    raw_baseline = spark.createDataFrame(
        [(r[0], r[1]) for r in baseline_rows], "id string, raw_name string"
    )
    candidates_path = tmp_path / "raw_candidates"
    baseline_path = tmp_path / "raw_baseline"
    raw_candidates.write.parquet(str(candidates_path))
    raw_baseline.write.parquet(str(baseline_path))

    def fake_setup_candidates(raw_df, provider, blocking_resolution=16) -> SetupOutput:
        ids = {r.id for r in raw_df.select("id").collect()}
        return SetupOutput(
            _make_prepared_place_df(spark, [candidates_by_id[i] for i in sorted(ids)]),
            _make_prepared_place_df(spark, [], include_active=True),
        )

    def fake_setup(
        raw,
        provider,
        baseline_provider=None,
        match_history=True,
        blocking_resolution=16,
    ) -> SetupOutput:
        ids = {r.id for r in raw.candidates.select("id").collect()}
        return SetupOutput(
            _make_prepared_place_df(
                spark,
                [candidates_by_id[i] for i in sorted(ids)],
                include_base_ids=True,
            ),
            _make_prepared_place_df(spark, baseline_rows, include_active=True),
        )

    monkeypatch.setattr(job, "setup_candidates", fake_setup_candidates)
    monkeypatch.setattr(job, "setup", fake_setup)

    cc_out = tmp_path / "cc_step"
    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(cc_out),
                "input": {"place": [str(candidates_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "candidate_candidate",
            }
        ),
    )
    # CC merges {c1, c2} and keeps c3 & c4 separate (3 surviving candidates).
    assert spark.read.parquet(str(cc_out / "final/type=place")).count() == 3

    for include_bb in (False, True):
        cb_out = tmp_path / f"cb_step_bb_{include_bb}"
        job.run(
            spark,
            job.RunConfig.from_params(
                {
                    "outputPath": str(cb_out),
                    "input": {"place": [str(cc_out / "final/type=place")]},
                    "baseline": {"place": [str(baseline_path)]},
                    "candidateClusterMap": {
                        "place": [str(cc_out / "candidate_cluster_map/type=place")]
                    },
                    "includeBaselineBaseline": str(include_bb).lower(),
                    "provider": "acme",
                    "modelJar": full_jar,
                    "mode": "candidate_baseline",
                }
            ),
        )
        blocking_types = {
            (r.record_type, r.base_record_type)
            for r in spark.read.parquet(str(cb_out / "blocking/type=place")).collect()
        }
        assert ("candidate", "candidate") not in blocking_types
        assert (("baseline", "baseline") in blocking_types) is include_bb

        id_map_ids = {
            r.id for r in spark.read.parquet(str(cb_out / "idMap/type=place")).collect()
        }
        fallout_rows = spark.read.parquet(str(cb_out / "fallout/type=place")).collect()
        fallout_ids = {r.id for r in fallout_rows}
        # Transitive composition: {c1, c2, c3} collapse to 1 winner, c4 survives.
        assert len(id_map_ids) == 2
        assert len(fallout_rows) == 2
        assert id_map_ids | fallout_ids == {"c1", "c2", "c3", "c4"}
        assert id_map_ids & fallout_ids == set()
        assert {r.duplicate_of for r in fallout_rows}.issubset(id_map_ids)

    # Full un-deduplicated candidates can also be fed directly without a cluster map.
    cb_direct_out = tmp_path / "cb_direct"
    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(cb_direct_out),
                "input": {"place": [str(candidates_path)]},
                "baseline": {"place": [str(baseline_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "candidate_baseline",
            }
        ),
    )
    direct_blocking_types = {
        (r.record_type, r.base_record_type)
        for r in spark.read.parquet(
            str(cb_direct_out / "blocking/type=place")
        ).collect()
    }
    assert direct_blocking_types == {("baseline", "candidate")}
    direct_id_map = {
        r.id
        for r in spark.read.parquet(str(cb_direct_out / "idMap/type=place")).collect()
    }
    direct_fallout = {
        r.id
        for r in spark.read.parquet(str(cb_direct_out / "fallout/type=place")).collect()
    }
    assert direct_id_map | direct_fallout == {"c1", "c2", "c3", "c4"}
    assert direct_id_map & direct_fallout == set()


def test_setup_candidates_returns_empty_baseline_with_active_column(spark, monkeypatch):
    prepared_candidates = _make_prepared_place_df(
        spark, [("c1", "blue cafe", 0.0, 0.0, "US", "acme")]
    )
    monkeypatch.setattr(job, "ship_libpostal_data_to_workers", lambda _spark: None)
    monkeypatch.setattr(job, "register_text_udfs", lambda _spark: None)
    monkeypatch.setattr(job, "bind_jvm_text_functions", lambda: object())
    monkeypatch.setattr(
        job,
        "prepare_candidates",
        lambda _df, _provider, _tf, _res: prepared_candidates,
    )

    out = job.setup_candidates(spark.range(1), "acme")
    assert out.candidates.count() == 1
    assert out.baseline.count() == 0
    assert out.baseline.dtypes == [*prepared_candidates.dtypes, ("active", "int")]


def test_match_candidate_baseline_rejects_half_specified_prior_cc_args(spark):
    prepared = SetupOutput(spark.range(1), spark.range(1))
    with pytest.raises(ValueError, match="both be set or both be None"):
        job.match_candidate_baseline(
            prepared,
            "unused.jar",
            prior_cc_cluster_map=spark.range(1),
            prior_cc_matches=None,
        )
    with pytest.raises(ValueError, match="both be set or both be None"):
        job.match_candidate_baseline(
            prepared,
            "unused.jar",
            prior_cc_cluster_map=None,
            prior_cc_matches=spark.range(1),
        )


def test_candidate_baseline_with_candidate_candidate_run_path_produces_self_contained_run(
    spark, jar, tmp_path, monkeypatch, restore_job_conf
):
    """candidateCandidateRunPath carries forward CC candidates, unifies matches, and computes full-corpus metrics."""
    full_jar = _build_full_model_jar(jar, tmp_path / "full-model-cc-run-path.jar")

    candidate_rows = [
        ("c1", "blue cafe", 0.0, 0.0, "US", "acme"),
        ("c2", "blue cafe", 0.0, 0.0002, "US", "acme"),
        ("c3", "blue cafe", 0.0, 0.0039, "US", "acme"),
        ("c4", "solo diner", 2.0, 2.0, "US", "acme"),
    ]
    baseline_rows = [
        ("b1", "blue cafe", 0.0, 0.0020, "US", "overture"),
        ("b2", "blue cafe", 0.0, 0.0022, "US", "overture"),
    ]
    candidates_by_id = {r[0]: r for r in candidate_rows}

    raw_candidates = spark.createDataFrame(
        [(r[0], r[1]) for r in candidate_rows], "id string, raw_name string"
    )
    raw_baseline = spark.createDataFrame(
        [(r[0], r[1]) for r in baseline_rows], "id string, raw_name string"
    )
    candidates_path = tmp_path / "raw_candidates"
    baseline_path = tmp_path / "raw_baseline"
    raw_candidates.write.parquet(str(candidates_path))
    raw_baseline.write.parquet(str(baseline_path))

    normalized_candidate_ids: list[set[str]] = []

    def fake_prepare_candidates(df, _provider, _tf, _res):
        ids = {r.id for r in df.select("id").collect()}
        normalized_candidate_ids.append(ids)
        return _make_prepared_place_df(
            spark, [candidates_by_id[i] for i in sorted(ids)]
        )

    def fake_prepare_baseline(_df, _provider_col, _tf, _res):
        return _make_prepared_place_df(spark, baseline_rows, include_active=True)

    monkeypatch.setattr(job, "ship_libpostal_data_to_workers", lambda _spark: None)
    monkeypatch.setattr(job, "register_text_udfs", lambda _spark: None)
    monkeypatch.setattr(job, "bind_jvm_text_functions", lambda: object())
    monkeypatch.setattr(
        job, "get_baseline_provider_column", lambda _df, _p: F.lit("overture")
    )
    monkeypatch.setattr(job, "prepare_candidates", fake_prepare_candidates)
    monkeypatch.setattr(job, "prepare_baseline", fake_prepare_baseline)

    # Step 1: candidate_candidate
    cc_out = tmp_path / "cc_step"
    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(cc_out),
                "input": {"place": [str(candidates_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "candidate_candidate",
            }
        ),
    )
    cc_map_rows = spark.read.parquet(
        str(cc_out / "candidate_cluster_map/type=place")
    ).collect()
    cc_surviving_ids = {r.id for r in cc_map_rows if r.id == r.selected_id}
    cc_dropped_ids = {r.id for r in cc_map_rows if r.id != r.selected_id}
    assert len(cc_surviving_ids) == 3
    assert len(cc_dropped_ids) == 1

    # Monolithic conflation baseline for comparison
    conflation_out = tmp_path / "conflation_ref"
    job.run(
        spark,
        job.RunConfig.from_params(
            {
                "outputPath": str(conflation_out),
                "input": {"place": [str(candidates_path)]},
                "baseline": {"place": [str(baseline_path)]},
                "provider": "acme",
                "modelJar": full_jar,
                "mode": "conflation",
            }
        ),
    )

    def cluster_memberships(rows):
        groups: dict[str, set[str]] = {}
        for row in rows:
            members = groups.setdefault(row.cluster_id, set())
            if row.id is not None:
                members.add(row.id)
            if row.base_id is not None:
                members.add(row.base_id)
        return {frozenset(m) for m in groups.values()}

    conf_matches = spark.read.parquet(
        str(conflation_out / "matches/type=place")
    ).collect()

    for include_bb in (False, True):
        normalized_candidate_ids.clear()
        cb_out = tmp_path / f"cb_run_path_bb_{include_bb}"
        job.run(
            spark,
            job.RunConfig.from_params(
                {
                    "outputPath": str(cb_out),
                    "input": {"place": [str(cc_out / "final/type=place")]},
                    "baseline": {"place": [str(baseline_path)]},
                    "candidateCandidateRunPath": str(cc_out),
                    "includeBaselineBaseline": str(include_bb).lower(),
                    "provider": "acme",
                    "modelJar": full_jar,
                    "mode": "candidate_baseline",
                }
            ),
        )

        # 1. Setup normalized only surviving candidates, yet candidates/type=place has all 4
        assert normalized_candidate_ids == [cc_surviving_ids]
        cb_candidates = spark.read.parquet(str(cb_out / "candidates/type=place"))
        assert {r.id for r in cb_candidates.select("id").collect()} == {
            "c1",
            "c2",
            "c3",
            "c4",
        }
        dropped_base_ids = [
            r.base_ids
            for r in cb_candidates.where(F.col("id").isin(list(cc_dropped_ids)))
            .select("base_ids")
            .collect()
        ]
        assert dropped_base_ids == [None]

        # 2. Blocking only ran on surviving candidates (never CC-dropped, never CC pairs)
        cb_blocking = spark.read.parquet(str(cb_out / "blocking/type=place")).collect()
        blocking_types = {(r.record_type, r.base_record_type) for r in cb_blocking}
        assert ("candidate", "candidate") not in blocking_types
        assert (("baseline", "baseline") in blocking_types) is include_bb
        blocked_ids = {r.id for r in cb_blocking} | {r.base_id for r in cb_blocking}
        assert blocked_ids.isdisjoint(cc_dropped_ids)

        # 3. Unified matches contains CC + CB (+ optional BB) edges and nomatch singletons
        cb_matches = spark.read.parquet(str(cb_out / "matches/type=place")).collect()
        sub_types = {r.match_sub_type for r in cb_matches}
        assert {"candidate_candidate", "candidate_baseline", "nomatch"}.issubset(
            sub_types
        )
        assert ("baseline_baseline" in sub_types) is include_bb
        assert cluster_memberships(cb_matches) == {
            frozenset({"c1", "c2", "c3", "b1", "b2"}),
            frozenset({"c4"}),
        }
        if include_bb:
            assert cluster_memberships(cb_matches) == cluster_memberships(conf_matches)

        # 4. idMap + fallout cover all 4 original candidates
        id_map_ids = {
            r.id for r in spark.read.parquet(str(cb_out / "idMap/type=place")).collect()
        }
        fallout_rows = spark.read.parquet(str(cb_out / "fallout/type=place")).collect()
        fallout_ids = {r.id for r in fallout_rows}
        assert len(id_map_ids) == 2
        assert len(fallout_rows) == 2
        assert id_map_ids | fallout_ids == {"c1", "c2", "c3", "c4"}
        assert id_map_ids & fallout_ids == set()
        assert {r.duplicate_of for r in fallout_rows}.issubset(id_map_ids)

        # 5. Metrics reflect the full 4-candidate original corpus, not 3 survivors
        cb_metrics = {
            (r.metric_id, r.sub_partition): r.value
            for r in spark.read.parquet(str(cb_out / "metrics/type=place")).collect()
        }
        assert cb_metrics[("MatchCandidateInputCount", "")] == 4.0
        assert cb_metrics[("MatchReductionCount", "")] == 2.0
        assert cb_metrics[("MatchCandidateDuplicates", "")] == 2.0
        assert cb_metrics[("MatchResultsCount", "")] == 2.0

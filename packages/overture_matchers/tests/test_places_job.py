# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests the places job wiring: stage chaining, output names, local runner and job."""

import json

import pytest

from overture_matchers.core.local import run_local
from overture_matchers.core.stages import (
    AssignIdsOutput,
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

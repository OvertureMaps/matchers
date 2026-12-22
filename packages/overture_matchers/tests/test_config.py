# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests RunConfig param parsing and the config.json write and mismatch check."""

import json

import pytest

from overture_matchers.core import io
from overture_matchers.core.config import MatchingMode, RunConfig

PARAMS = {
    "outputPath": "/tmp/run",
    "input": {"place": ["/tmp/in"]},
    "baseline": '{"place": "/tmp/base"}',
    "provider": "acme",
}


def test_from_params_fills_defaults_and_parses_types():
    config = RunConfig.from_params(
        PARAMS | {"matchHistory": "true", "outputResultFile": "ignored.json"}
    )
    assert config.baseline == {"place": ["/tmp/base"]}
    assert config.match_history is True
    assert config.output_debug is True
    assert config.embeddings_cache_table is None
    assert config.model_jar is None
    assert config.blocking_resolution is None
    assert config.mode is MatchingMode.CONFLATION
    assert (
        RunConfig.from_params(PARAMS | {"mode": "linkage"}).mode is MatchingMode.LINKAGE
    )
    cc_params = {k: v for k, v in PARAMS.items() if k != "baseline"} | {
        "mode": "candidate_candidate"
    }
    cc_config = RunConfig.from_params(cc_params)
    assert cc_config.mode is MatchingMode.CANDIDATE_CANDIDATE
    assert cc_config.baseline is None
    assert cc_config.include_baseline_baseline is False
    assert cc_config.candidate_cluster_map is None
    assert cc_config.candidate_candidate_run_path is None

    cb_config = RunConfig.from_params(
        PARAMS
        | {
            "mode": "candidate_baseline",
            "includeBaselineBaseline": "true",
            "candidateClusterMap": '{"place": "s3://b/cc/candidate_cluster_map/type=place"}',
        }
    )
    assert cb_config.mode is MatchingMode.CANDIDATE_BASELINE
    assert cb_config.include_baseline_baseline is True
    assert cb_config.candidate_cluster_map == {
        "place": ["s3a://b/cc/candidate_cluster_map/type=place"]
    }
    assert cb_config.candidate_candidate_run_path is None

    cb_run_path_config = RunConfig.from_params(
        PARAMS
        | {
            "mode": "candidate_baseline",
            "candidateCandidateRunPath": "s3://b/cc_run/",
        }
    )
    assert cb_run_path_config.candidate_candidate_run_path == "s3a://b/cc_run"
    assert cb_run_path_config.candidate_cluster_map is None
    assert (
        RunConfig.from_params(PARAMS | {"outputDebug": "false"}).output_debug is False
    )
    assert RunConfig.from_params(PARAMS | {"modelJar": "/m.jar"}).model_jar == "/m.jar"
    assert (
        RunConfig.from_params(PARAMS | {"blockingResolution": "14"}).blocking_resolution
        == 14
    )
    assert (
        RunConfig.from_params(PARAMS | {"blockingResolution": 12}).blocking_resolution
        == 12
    )
    assert RunConfig.from_params(PARAMS | {"outputPath": "/r/"}).output_path == "/r"
    s3 = RunConfig.from_params(
        PARAMS
        | {
            "outputPath": "s3://b/run/",
            "input": {"place": "s3://b/in"},
            "previousMetricsPath": "s3://b/m",
            "modelJar": "s3://b/model.jar",
            "modelTestsJar": "s3://b/model-tests.jar",
        }
    )
    assert (
        s3.output_path,
        s3.input,
        s3.previous_metrics_path,
        s3.model_jar,
        s3.model_tests_jar,
    ) == (
        "s3a://b/run",
        {"place": ["s3a://b/in"]},
        "s3a://b/m",
        "s3a://b/model.jar",
        "s3a://b/model-tests.jar",
    )


def test_from_params_treats_empty_and_none_strings_as_unset():
    config = RunConfig.from_params(
        PARAMS
        | {
            "previousMetricsPath": "",
            "embeddingsCacheTable": " None ",
            "matchHistory": "none",
        }
    )
    assert config.previous_metrics_path is None
    assert config.embeddings_cache_table is None
    assert config.match_history is True


def test_from_params_rejects_missing_required_bad_bool_and_bad_map():
    with pytest.raises(ValueError, match="provider"):
        RunConfig.from_params({k: v for k, v in PARAMS.items() if k != "provider"})
    with pytest.raises(ValueError, match="true or false"):
        RunConfig.from_params(PARAMS | {"matchHistory": "maybe"})
    with pytest.raises(ValueError, match="mode must be one of"):
        RunConfig.from_params(PARAMS | {"mode": "invalid"})
    for bad_resolution in (True, "abc", 0, 24):
        with pytest.raises(ValueError, match="blockingResolution"):
            RunConfig.from_params(PARAMS | {"blockingResolution": bad_resolution})
    with pytest.raises(TypeError, match="input must be a"):
        RunConfig.from_params(PARAMS | {"input": '["s3://bucket/a/"]'})
    with pytest.raises(TypeError, match="input must be a"):
        RunConfig.from_params(PARAMS | {"input": {"place": {"path": "/tmp/in"}}})
    with pytest.raises(TypeError, match="baseline must be a"):
        RunConfig.from_params(PARAMS | {"baseline": '{"place": '})
    with pytest.raises(ValueError, match="baseline"):
        RunConfig.from_params(
            {k: v for k, v in PARAMS.items() if k != "baseline"}
            | {"mode": "candidate_baseline"}
        )
    cc_base = {k: v for k, v in PARAMS.items() if k != "baseline"} | {
        "mode": "candidate_candidate"
    }
    with pytest.raises(ValueError, match="baseline cannot be set"):
        RunConfig.from_params(cc_base | {"baseline": {"place": "/tmp/base"}})
    with pytest.raises(ValueError, match="baselineProvider cannot be set"):
        RunConfig.from_params(cc_base | {"baselineProvider": "overture"})
    for non_cb_params in (
        PARAMS,
        PARAMS | {"mode": "linkage"},
        cc_base,
    ):
        with pytest.raises(ValueError, match="includeBaselineBaseline"):
            RunConfig.from_params(non_cb_params | {"includeBaselineBaseline": "true"})
        with pytest.raises(ValueError, match="candidateClusterMap"):
            RunConfig.from_params(
                non_cb_params | {"candidateClusterMap": {"place": "/tmp/map"}}
            )
        with pytest.raises(ValueError, match="candidateCandidateRunPath"):
            RunConfig.from_params(
                non_cb_params | {"candidateCandidateRunPath": "/tmp/cc_run"}
            )
    with pytest.raises(ValueError, match="mutually exclusive"):
        RunConfig.from_params(
            PARAMS
            | {
                "mode": "candidate_baseline",
                "candidateClusterMap": {"place": "/tmp/map"},
                "candidateCandidateRunPath": "/tmp/cc_run",
            }
        )


def test_for_run_writes_config_json_with_lineage(spark, tmp_path):
    previous_data_dir = spark.conf.get("spark.sedona.libpostal.dataDir", None)
    spark.conf.set("spark.sedona.libpostal.dataDir", "/data/libpostal")
    try:
        RunConfig.for_run(spark, PARAMS | {"outputPath": str(tmp_path)})
    finally:
        if previous_data_dir is None:
            spark.conf.unset("spark.sedona.libpostal.dataDir")
        else:
            spark.conf.set("spark.sedona.libpostal.dataDir", previous_data_dir)
    record = json.loads((tmp_path / "config.json").read_text())
    assert record["provider"] == "acme"
    assert record["match_history"] is True
    assert record["libpostal_data_dir"] == "/data/libpostal"
    assert set(record["versions"]) == {"overture-matchers", "phonenumbers", "sedona"}
    assert record["versions"]["sedona"].startswith("org.apache.sedona:")
    assert record["versions"]["sedona"].endswith(":1.9.1")


def test_for_run_rejects_changed_params_only_once_a_stage_is_done(spark, tmp_path):
    params = PARAMS | {"outputPath": str(tmp_path)}
    RunConfig.for_run(spark, params | {"matchHistory": False})
    RunConfig.for_run(spark, params)
    io.mark_stage_done(spark, str(tmp_path), "setup", "place")
    RunConfig.for_run(spark, params)
    with pytest.raises(
        ValueError, match=r"differs in \['match_history'\]; start a new run folder"
    ):
        RunConfig.for_run(spark, params | {"matchHistory": False})


def test_for_run_rejects_a_new_matcher_version_once_a_stage_is_done(
    spark, tmp_path, monkeypatch
):
    params = PARAMS | {"outputPath": str(tmp_path)}
    RunConfig.for_run(spark, params)
    io.mark_stage_done(spark, str(tmp_path), "setup", "place")
    monkeypatch.setattr("overture_matchers.core.config.version", lambda _: "99")
    with pytest.raises(ValueError, match=r"differs in \['versions'\]"):
        RunConfig.for_run(spark, params)

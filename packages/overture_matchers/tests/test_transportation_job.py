# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""The transportation job, end to end on two short streets."""

import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from overture_transportation_matcher.model import pinned_model_paths
from shapely import LineString

from overture_matchers.core import io
from overture_matchers.core.config import RunConfig
from overture_matchers.core.local import run_local
from overture_matchers.transportation import job


def _write(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


@pytest.fixture
def params(tmp_path):
    """A street that two segments cover half each, and a segment a block away."""
    street = LineString([(-71.06, 42.36), (-71.056, 42.36)])
    west = LineString([(-71.06, 42.36), (-71.058, 42.36)])
    east = LineString([(-71.058, 42.36), (-71.056, 42.36)])
    far = LineString([(-71.06, 42.37), (-71.056, 42.37)])
    roads = [{"id": "road-1", "geometry": street.wkb, "names": "Main Street"}]
    segments = [
        {"id": name, "geometry": line.wkb, "names": "Main Street", "subtype": "road"}
        for name, line in (("west", west), ("east", east), ("far", far))
    ]
    return {
        "outputPath": str(tmp_path / "run"),
        "input": {"segment": _write(tmp_path / "roads.parquet", roads)},
        "baseline": {"segment": _write(tmp_path / "segments.parquet", segments)},
        "provider": "city",
    }


def test_the_job_links_a_street_to_the_segments_along_it(spark, tmp_path, params):
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))
    run_local(job.run, str(params_file), spark=spark)
    run_folder = params["outputPath"]
    pairs = io.read_output(spark, run_folder, "pairs", job.FEATURE_TYPE)
    assert job.candidate_counts(pairs) == {
        "roads": 1,
        "pairs": 2,
        "median": 2,
        "p99": 2,
        "max": 2,
    }
    scores = io.read_output(spark, run_folder, "scores", job.FEATURE_TYPE)
    assert {row.base_id for row in scores.collect()} == {"west", "east"}
    links = io.read_output(spark, run_folder, "links", job.FEATURE_TYPE)
    found = {row.base_id: row for row in links.collect()}
    assert set(found) == {"west", "east"}
    assert found["west"]["start"] == pytest.approx(0.0, abs=0.01)
    assert found["west"]["end"] == pytest.approx(0.5, abs=0.01)
    assert found["east"]["end"] == pytest.approx(1.0, abs=0.01)


def test_a_rerun_skips_every_stage_and_needs_no_model(
    spark, tmp_path, params, monkeypatch
):
    config = RunConfig.for_run(spark, params)
    job.run(spark, config)

    def fail(*args, **kwargs):
        raise AssertionError("a finished stage ran again")

    for name in ("load_model", "find_nearby_pairs", "pick_links_by_tile"):
        monkeypatch.setattr(job, name, fail)
    job.run(spark, config)


def test_a_model_folder_is_read_in_place_of_the_pinned_model(spark, tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    for path in pinned_model_paths():
        shutil.copyfile(path, folder / path.name)
    model_json, manifest_json = job.load_model(spark, str(folder))
    assert (model_json, manifest_json) == job.load_model(spark, None)
    (folder / "spark_model.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        job.load_model(spark, str(folder))


def test_run_rejects_inputs_without_a_segment_entry(spark, params):
    config = RunConfig.from_params(params | {"input": {"place": "/in.parquet"}})
    with pytest.raises(ValueError, match="'segment' entry"):
        job.run(spark, config)


def test_transportation_params():
    base = {"outputPath": "/r", "input": {}, "baseline": {}, "provider": "p"}
    config = RunConfig.from_params(
        base | {"searchRadiusM": "30", "modelPath": "s3://bucket/models/v1/"}
    )
    assert config.search_radius_m == 30.0
    assert config.model_path == "s3a://bucket/models/v1"
    assert RunConfig.from_params(base).search_radius_m is None
    for bad in ("0", "-5", "wide", True):
        with pytest.raises(ValueError, match="searchRadiusM"):
            RunConfig.from_params(base | {"searchRadiusM": bad})


def test_the_halo_is_at_least_twice_the_search_radius():
    assert job.halo_m(50) == 250
    assert job.halo_m(125) == 250
    assert job.halo_m(200) == 400


def test_linking_passes_the_halo_for_a_wide_search(spark, monkeypatch):
    seen = {}

    def pick(scores, **kwargs):
        seen.update(kwargs)
        return scores

    monkeypatch.setattr(job, "pick_links_by_tile", pick)
    lines = spark.createDataFrame([("a",)], "id string")
    scores = lines.withColumn("subtype", job.F.lit("road"))
    job.linking(job.ScoringOutput(scores, scores), lines, lines, search_radius_m=200)
    assert seen["halo_m"] == 400


@pytest.fixture
def mixed_params(tmp_path):
    """A street and a railway 6 m apart, each with a segment of its own along it."""
    street = LineString([(-71.06, 42.36), (-71.056, 42.36)])
    track = LineString([(-71.06, 42.36005), (-71.056, 42.36005)])
    roads = [
        {"id": "street", "geometry": street.wkb, "subtype": None},
        {"id": "track", "geometry": track.wkb, "subtype": "rail"},
    ]
    segments = [
        {"id": "street-segment", "geometry": street.wkb, "subtype": "road"},
        {"id": "track-segment", "geometry": track.wkb, "subtype": "rail"},
    ]
    return {
        "outputPath": str(tmp_path / "run"),
        "input": {"segment": _write(tmp_path / "roads.parquet", roads)},
        "baseline": {"segment": _write(tmp_path / "segments.parquet", segments)},
        "provider": "city",
    }


def test_each_subtype_is_matched_with_its_own_segments(spark, mixed_params):
    job.run(spark, RunConfig.for_run(spark, mixed_params))
    run_folder = mixed_params["outputPath"]
    pairs = io.read_output(spark, run_folder, "pairs", job.FEATURE_TYPE)
    assert {(row.id, row.base_id) for row in pairs.collect()} == {
        ("street", "street-segment"),
        ("track", "track-segment"),
    }
    links = io.read_output(spark, run_folder, "links", job.FEATURE_TYPE)
    assert {(row.id, row.base_id, row.subtype) for row in links.collect()} == {
        ("street", "street-segment", "road"),
        ("track", "track-segment", "rail"),
    }


def test_a_subtype_needs_the_segments_subtype_column(spark, tmp_path, mixed_params):
    track = LineString([(-71.06, 42.36005), (-71.056, 42.36005)])
    segments = [{"id": "track-segment", "geometry": track.wkb}]
    mixed_params["baseline"] = {"segment": _write(tmp_path / "plain.parquet", segments)}
    with pytest.raises(ValueError, match="'rail' lines"):
        job.run(spark, RunConfig.for_run(spark, mixed_params))


def test_a_subtype_without_segments_and_an_empty_input_write_empty_links(
    spark, tmp_path, mixed_params
):
    """A water line with no water segment gets no pairs, and an input with a subtype
    column and no rows has no subtype to run: both still write their outputs."""
    ferry = LineString([(-71.06, 42.35), (-71.056, 42.35)])
    rows = [{"id": "ferry", "geometry": ferry.wkb, "subtype": "water"}]
    for name, lines in (("water", rows), ("empty", rows[:0])):
        table = pa.Table.from_pylist(
            lines,
            schema=pa.schema(
                [
                    ("id", pa.string()),
                    ("geometry", pa.binary()),
                    ("subtype", pa.string()),
                ]
            ),
        )
        pq.write_table(table, tmp_path / f"{name}.parquet")
        params = mixed_params | {
            "outputPath": str(tmp_path / f"run-{name}"),
            "input": {"segment": str(tmp_path / f"{name}.parquet")},
        }
        job.run(spark, RunConfig.for_run(spark, params))
        links = io.read_output(spark, params["outputPath"], "links", job.FEATURE_TYPE)
        assert links.count() == 0
        assert "subtype" in links.columns


def test_a_pair_too_wide_to_measure_is_skipped_and_listed(spark, tmp_path, params):
    """A ferry route 50 degrees of longitude long, with a segment along all of it. The
    link picker stops the run on such a pair: the job leaves it out and says so."""
    # A vertex every half degree, as a mapped route has: the picker pads the box of a long
    # straight edge by how far it bows from the great circle.
    ferry = LineString([(-71.06 + step / 2, 42.3) for step in range(101)])
    roads = pq.read_table(params["input"]["segment"]).to_pylist()
    segments = pq.read_table(params["baseline"]["segment"]).to_pylist()
    roads.append({"id": "ferry", "geometry": ferry.wkb, "names": None})
    segments.append(
        {"id": "ferry-segment", "geometry": ferry.wkb, "names": None, "subtype": "road"}
    )
    params["input"] = {"segment": _write(tmp_path / "wide-roads.parquet", roads)}
    params["baseline"] = {
        "segment": _write(tmp_path / "wide-segments.parquet", segments)
    }
    job.run(spark, RunConfig.for_run(spark, params))
    run_folder = params["outputPath"]
    links = io.read_output(spark, run_folder, "links", job.FEATURE_TYPE)
    assert {row.base_id for row in links.collect()} == {"west", "east"}
    skipped = io.read_output(spark, run_folder, "skipped", job.FEATURE_TYPE)
    assert [tuple(row) for row in skipped.collect()] == [
        ("ferry", "ferry-segment", "road", "too_wide")
    ]


def test_a_missing_line_does_not_stop_the_too_wide_check(spark):
    wide = LineString([(-71.06 + step / 2, 42.3) for step in range(101)]).wkb
    rows = [("no-segment", "a", wide, None), ("no-lines", "b", None, None)]
    pairs = spark.createDataFrame(
        rows, "id string, base_id string, geometry binary, base_geometry binary"
    )
    # The first pair's road alone is too wide; the second has nothing to measure.
    assert [tuple(row) for row in job.too_wide_pairs(pairs).collect()] == [
        ("no-segment", "a")
    ]

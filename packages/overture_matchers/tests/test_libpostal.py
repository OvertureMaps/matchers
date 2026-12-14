# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Tests for shipping libpostal data to workers, against a stub session."""

import zipfile
from unittest.mock import MagicMock

import pytest

from overture_matchers.core.libpostal import (
    LIBPOSTAL_DATA_DIR_CONF,
    SPARK_ARCHIVES_CONF,
    ship_libpostal_data_to_workers,
)


def _scala_seq(items):
    seq = MagicMock()
    seq.size.return_value = len(items)
    seq.apply.side_effect = items.__getitem__
    return seq


def _session(data_dir, archives=None, runtime_archives=()):
    conf = {
        LIBPOSTAL_DATA_DIR_CONF: data_dir,
        SPARK_ARCHIVES_CONF: archives,
    }
    spark = MagicMock()
    spark.conf.get.side_effect = lambda key, default=None: (
        conf[key] if key in conf and conf[key] is not None else default
    )
    spark.sparkContext._jsc.sc.return_value.listArchives.return_value = _scala_seq(
        list(runtime_archives)
    )
    return spark


def test_libpostal_data_dir_is_required():
    with pytest.raises(ValueError, match=LIBPOSTAL_DATA_DIR_CONF):
        ship_libpostal_data_to_workers(_session(None))


@pytest.mark.parametrize(
    "data_dir",
    [
        "/local/libpostal",
        "file:///local/libpostal",
    ],
)
def test_local_libpostal_data_is_not_shipped(data_dir):
    spark = _session(data_dir)
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_not_called()


@pytest.mark.parametrize(
    "data_dir",
    [
        "/local/libpostal.tar.gz",
        "file:///local/libpostal.tar.gz",
    ],
)
def test_local_archive_raises(data_dir):
    spark = _session(data_dir)
    with pytest.raises(ValueError, match="local archive"):
        ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_not_called()


@pytest.mark.parametrize(
    ("data_dir", "expected_uri"),
    [
        ("s3://b/lp", "s3a://b/lp"),
        ("s3a://b/lp", "s3a://b/lp"),
        ("s3://b/lp/", "s3a://b/lp/"),
    ],
)
def test_remote_directory_is_shipped_with_add_file(data_dir, expected_uri):
    spark = _session(data_dir)
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_called_once_with(expected_uri, recursive=True)


@pytest.mark.parametrize(
    ("data_dir", "expected_uri"),
    [
        ("s3://b/libpostal-v1.0.0.tar.gz", "s3a://b/libpostal-v1.0.0.tar.gz"),
        ("s3a://b/libpostal-v1.0.0.tgz", "s3a://b/libpostal-v1.0.0.tgz"),
        ("s3://b/libpostal.zip", "s3a://b/libpostal.zip"),
        ("s3a://b/libpostal.TAR.GZ", "s3a://b/libpostal.TAR.GZ"),
    ],
)
def test_remote_archive_is_shipped_with_add_archive(data_dir, expected_uri):
    spark = _session(data_dir)
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_called_once_with(expected_uri)
    spark.sparkContext.addFile.assert_not_called()


@pytest.mark.parametrize(
    "data_dir",
    [
        "s3://b/libpostal-v1.0.0.tar.gz#libpostal",
        "file:///local/libpostal#other",
        "file:///local/libpostal#libpostal",
        "/local/libpostal#other",
        "/local/libpostal#libpostal",
    ],
)
def test_disallowed_fragment_on_data_dir_raises(data_dir):
    spark = _session(data_dir)
    with pytest.raises(ValueError, match="#"):
        ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_not_called()


@pytest.mark.parametrize(
    ("data_dir", "archives"),
    [
        ("s3a://b/libpostal", "s3a://b/libpostal-v1.0.0.tar.gz#libpostal"),
        ("s3://b/libpostal/", "s3a://b/other.zip#other, s3a://b/lp.tar.gz#libpostal"),
        ("s3://b/libpostal-v1.0.0.tar.gz", "s3a://b/libpostal-v1.0.0.tar.gz"),
    ],
)
def test_archive_already_in_spark_archives_is_not_shipped_again(data_dir, archives):
    spark = _session(data_dir, archives=archives)
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_not_called()


def test_unrelated_spark_archives_still_ships_libpostal_data():
    spark = _session("s3://b/libpostal.tar.gz", archives="s3a://b/other.zip#other")
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_called_once_with("s3a://b/libpostal.tar.gz")
    spark.sparkContext.addFile.assert_not_called()


@pytest.mark.parametrize(
    ("data_dir", "runtime_archives"),
    [
        ("s3a://b/libpostal_data", ("s3a://b/libpostal-v1.0.0.tar.gz#libpostal_data",)),
        (
            "s3://b/libpostal_data/",
            ("s3a://b/other.zip#other", "s3a://b/lp.tar.gz#libpostal_data"),
        ),
        ("s3://b/libpostal-v1.0.0.tar.gz", ("s3a://b/libpostal-v1.0.0.tar.gz",)),
    ],
)
def test_archive_already_in_list_archives_is_not_shipped_again(
    data_dir, runtime_archives
):
    spark = _session(data_dir, runtime_archives=runtime_archives)
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_not_called()
    spark.sparkContext.addFile.assert_not_called()


def test_unrelated_runtime_archives_still_ships_libpostal_data():
    spark = _session(
        "s3://b/libpostal.tar.gz",
        runtime_archives=("s3a://b/other.zip#other",),
    )
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_called_once_with("s3a://b/libpostal.tar.gz")
    spark.sparkContext.addFile.assert_not_called()


def test_missing_jsc_falls_back_to_shipping():
    spark = _session("s3://b/libpostal.tar.gz")
    spark.sparkContext._jsc = None
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_called_once_with("s3a://b/libpostal.tar.gz")
    spark.sparkContext.addFile.assert_not_called()


def test_unconfigured_mock_list_archives_falls_back_to_shipping():
    spark = _session("s3://b/libpostal.tar.gz")
    spark.sparkContext._jsc.sc.return_value.listArchives.return_value = MagicMock()
    ship_libpostal_data_to_workers(spark)
    spark.sparkContext.addArchive.assert_called_once_with("s3a://b/libpostal.tar.gz")
    spark.sparkContext.addFile.assert_not_called()


def test_real_spark_session_detects_add_archive(spark, tmp_path):
    archive_path = tmp_path / "lp.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("placeholder.txt", "data")

    previous = spark.conf.get(LIBPOSTAL_DATA_DIR_CONF, None)
    try:
        spark.sparkContext.addArchive(f"file://{archive_path}#libpostal_test_data")
        spark.conf.set(LIBPOSTAL_DATA_DIR_CONF, "s3a://bucket/libpostal_test_data")
        ship_libpostal_data_to_workers(spark)
        files = spark.sparkContext._jsc.sc().listFiles()
        registered_files = [str(files.apply(i)) for i in range(files.size())]
        assert "s3a://bucket/libpostal_test_data" not in registered_files
    finally:
        if previous is None:
            spark.conf.unset(LIBPOSTAL_DATA_DIR_CONF)
        else:
            spark.conf.set(LIBPOSTAL_DATA_DIR_CONF, previous)

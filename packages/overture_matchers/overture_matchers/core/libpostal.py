# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Ship libpostal model data to Spark workers for Sedona's ``ParseAddress``.

Any theme that parses addresses calls this once per session, before parsing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlparse

from overture_matchers.core.config import LIBPOSTAL_DATA_DIR_CONF, rewrite_s3_to_s3a

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

SPARK_ARCHIVES_CONF = "spark.archives"
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip", ".jar")


def _extract_uri_basename(uri: str) -> str:
    stripped = uri.rstrip("/")
    path = urlparse(stripped).path.rstrip("/")
    return (path or stripped).rsplit("/", 1)[-1]


def _extract_archive_name(entry: str) -> str:
    fragment = urlparse(entry).fragment
    return fragment or _extract_uri_basename(entry)


def _get_runtime_archive_uris(spark: SparkSession) -> list[str]:
    jsc = getattr(spark.sparkContext, "_jsc", None)
    if jsc is None:
        return []
    archives = jsc.sc().listArchives()
    size = archives.size() if hasattr(archives, "size") else None
    if not isinstance(size, int):
        return []
    return [str(archives.apply(i)) for i in range(size)]


def _get_registered_archive_names(spark: SparkSession) -> set[str]:
    names: set[str] = set()
    raw = spark.conf.get(SPARK_ARCHIVES_CONF, None)
    if raw:
        for entry in raw.split(","):
            entry = entry.strip()
            if entry:
                names.add(_extract_archive_name(entry))
    for entry in _get_runtime_archive_uris(spark):
        entry = entry.strip()
        if entry:
            names.add(_extract_archive_name(entry))
    return names


def ship_libpostal_data_to_workers(spark: SparkSession) -> None:
    """Send remote libpostal data to the workers.

    Args:
        spark: The session. ``spark.sedona.libpostal.dataDir`` must point to
            the libpostal v1.0.0 data, as an unpacked local directory, a remote
            directory, or a remote archive (``.tar.gz``, ``.tgz``, ``.tar``,
            ``.zip``, or ``.jar``) packed flat without a top-level folder.

    Raises:
        ValueError: ``spark.sedona.libpostal.dataDir`` is unset, points to a
            local archive, or carries a ``#alias`` fragment.
    """
    data_dir = spark.conf.get(LIBPOSTAL_DATA_DIR_CONF, None)
    if not data_dir:
        raise ValueError(f"set {LIBPOSTAL_DATA_DIR_CONF} to the libpostal v1.0.0 data")
    parsed = urlparse(data_dir)
    # Sedona resolves SparkFiles by the URI path basename and ignores #fragments.
    if parsed.fragment:
        raise ValueError(
            f"{LIBPOSTAL_DATA_DIR_CONF} cannot use #{parsed.fragment}; "
            f"omit the fragment or ship the archive via {SPARK_ARCHIVES_CONF}"
        )
    target_name = _extract_uri_basename(data_dir)
    is_archive = target_name.lower().endswith(_ARCHIVE_SUFFIXES)
    if parsed.scheme in ("", "file"):
        if is_archive:
            raise ValueError(
                f"{LIBPOSTAL_DATA_DIR_CONF} cannot be a local archive ({data_dir!r}); "
                "unpack it locally or use a remote archive URI"
            )
        return
    if target_name in _get_registered_archive_names(spark):
        return
    uri = rewrite_s3_to_s3a(data_dir)
    if is_archive:
        spark.sparkContext.addArchive(uri)
    else:
        spark.sparkContext.addFile(uri, recursive=True)

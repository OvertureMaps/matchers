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


def _get_configured_archive_names(spark: SparkSession) -> set[str]:
    raw = spark.conf.get(SPARK_ARCHIVES_CONF, None)
    if not raw:
        return set()
    names = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        fragment = urlparse(entry).fragment
        names.add(fragment or _extract_uri_basename(entry))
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
            local archive, or carries a ``#alias`` fragment that differs from
            its path basename.
    """
    data_dir = spark.conf.get(LIBPOSTAL_DATA_DIR_CONF, None)
    if not data_dir:
        raise ValueError(f"set {LIBPOSTAL_DATA_DIR_CONF} to the libpostal v1.0.0 data")
    parsed = urlparse(data_dir)
    target_name = _extract_uri_basename(data_dir)
    is_archive = target_name.lower().endswith(_ARCHIVE_SUFFIXES)
    if parsed.scheme in ("", "file"):
        if is_archive:
            raise ValueError(
                f"{LIBPOSTAL_DATA_DIR_CONF} cannot be a local archive ({data_dir!r}); "
                "unpack it locally or use a remote archive URI"
            )
        if parsed.scheme == "file" and parsed.fragment:
            raise ValueError(
                f"{LIBPOSTAL_DATA_DIR_CONF} cannot use #{parsed.fragment} on a "
                "file:// URI"
            )
        return
    # Sedona resolves SparkFiles by the URI path basename and ignores #fragments.
    if parsed.fragment and parsed.fragment != target_name:
        raise ValueError(
            f"{LIBPOSTAL_DATA_DIR_CONF} cannot use #{parsed.fragment} because "
            f"Sedona looks up {target_name!r}; omit the fragment or ship the "
            f"archive via {SPARK_ARCHIVES_CONF}"
        )
    if target_name in _get_configured_archive_names(spark):
        return
    uri = rewrite_s3_to_s3a(data_dir)
    if is_archive:
        spark.sparkContext.addArchive(uri)
    else:
        spark.sparkContext.addFile(uri, recursive=True)

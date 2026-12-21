# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fetch pinned training inputs and S2 networks, verifying each file's SHA-256."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

# The S2 networks reuse a subset of the S1 snapshot objects, so the S2 inventory alone decides
# which files are fetched.
ARCHIVE_BASE_URL = "https://pub-1960acc8b68148ac82da2fd033be804f.r2.dev"
NETWORK_SNAPSHOTS_BASE_URL = f"{ARCHIVE_BASE_URL}/snapshots/S1"
# The tables use the same layout as the model files that pinned_model.json pins, so moving the
# tables and model files to another store changes only the base URL.
TABLES_BASE_URL = f"{ARCHIVE_BASE_URL}/transportation/road-matching/tables"
TABLES_BASE_URL_ENV = "TRANSPORTATION_MATCHER_TABLES_BASE"
LABELS_DIR_ENV = "OVERTURE_LABELS_DIR"
TRAINING_DIR = Path(__file__).resolve().parent


def verify_sha256(file_path, expected_digest):
    """Refuse a corrupt local file or download."""
    with file_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
            raise ValueError(f"SHA-256 mismatch for {file_path.name}")


def fetch_verified_files(file_manifest, destination_dir, base_url):
    """Reuse verified files and install downloads only after checking their hashes."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    for relative_path, file_info in file_manifest.items():
        path_parts = relative_path.split("/")
        if not all(path_parts) or any(
            part in (".", "..") or "\\" in part for part in path_parts
        ):
            raise ValueError("Expected a file name or a relative path")
        target_path = destination_dir.joinpath(*path_parts)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            verify_sha256(target_path, file_info["sha256"])
            continue
        if not base_url.startswith("https://"):
            raise ValueError("Use an HTTPS mirror")
        download_url = f"{base_url.rstrip('/')}/{relative_path}"
        with TemporaryDirectory(dir=destination_dir) as temp_dir:
            staged_path = Path(temp_dir) / path_parts[-1]
            request = Request(
                download_url, headers={"User-Agent": "matcher-fetch-snapshot"}
            )
            with (
                urlopen(request, timeout=600) as response,
                staged_path.open("wb") as output_file,
            ):
                shutil.copyfileobj(response, output_file)
            verify_sha256(staged_path, file_info["sha256"])
            staged_path.replace(target_path)


def fetch_training_tables():
    """Return the verified folder of training tables."""
    tables_manifest = json.loads((TRAINING_DIR / "tables.json").read_text())
    tables_version = tables_manifest["tables_version"]
    if len(tables_version) != 12 or any(
        char not in "0123456789abcdef" for char in tables_version
    ):
        raise ValueError("Expected a 12-digit tables digest prefix")
    base_url = os.environ.get(
        TABLES_BASE_URL_ENV, f"{TABLES_BASE_URL}/{tables_version}"
    )
    destination_dir = TRAINING_DIR / "tables" / tables_version
    fetch_verified_files(tables_manifest["files"], destination_dir, base_url)
    return destination_dir


def fetch_pair_labels():
    """Return the verified folder of pair labels, one ``dataset=*/data.csv`` per dataset.

    Labels come from OvertureMaps/overture-labels at the commit that ``labels.json`` pins,
    with each file checked against its SHA-256. When ``OVERTURE_LABELS_DIR`` names a checkout
    of that repository, the labels are read from it and checked against the same hashes.
    Otherwise the files download once into ``labels/``.
    """
    labels_manifest = json.loads((TRAINING_DIR / "labels.json").read_text())
    labels_checkout_dir = os.environ.get(LABELS_DIR_ENV)
    if labels_checkout_dir:
        labels_dir = Path(labels_checkout_dir) / labels_manifest["path"]
        for relative_path, file_info in labels_manifest["files"].items():
            verify_sha256(
                labels_dir.joinpath(*relative_path.split("/")), file_info["sha256"]
            )
        return labels_dir
    commit_sha = labels_manifest["commit"]
    if len(commit_sha) != 40 or any(
        char not in "0123456789abcdef" for char in commit_sha
    ):
        raise ValueError("Expected a full commit hash")
    destination_dir = TRAINING_DIR / "labels" / commit_sha[:12]
    base_url = (
        f"https://raw.githubusercontent.com/{labels_manifest['repository']}"
        f"/{commit_sha}/{labels_manifest['path']}"
    )
    fetch_verified_files(labels_manifest["files"], destination_dir, base_url)
    return destination_dir


def main():
    """Check existing S2 network files and download the remainder from an HTTPS mirror."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--base",
        default=NETWORK_SNAPSHOTS_BASE_URL,
        help="HTTPS directory containing S2 files",
    )
    args = parser.parse_args()
    network_files = json.loads((TRAINING_DIR / "S2.json").read_text())["files"]
    fetch_verified_files(network_files, args.destination, args.base)
    print(f"Verified {len(network_files)} files")


if __name__ == "__main__":
    main()

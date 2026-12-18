# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fetch the training tables, pair labels or optional S2 networks by SHA-256."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

# S2 reuses a subset of S1 objects. Only the S2 inventory determines the files.
ARCHIVE = "https://pub-1960acc8b68148ac82da2fd033be804f.r2.dev"
BASE = f"{ARCHIVE}/snapshots/S1"
# The tables follow the layout of the model files (see the package's pinned_model.json), so
# moving both to another store changes only the base.
TABLES = f"{ARCHIVE}/transportation/road-matching/tables"
TABLES_ENV = "TRANSPORTATION_MATCHER_TABLES_BASE"
# A checkout of OvertureMaps/overture-labels to read the pair labels from.
LABELS_ENV = "OVERTURE_LABELS_DIR"
ROOT = Path(__file__).resolve().parent


def verify(path, digest):
    """Refuse a corrupt local file or download."""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch_files(files, destination, base):
    """Reuse verified files and install downloads only after checking their hashes."""
    destination.mkdir(parents=True, exist_ok=True)
    for name, info in files.items():
        parts = name.split("/")
        if not all(parts) or any(p in (".", "..") or "\\" in p for p in parts):
            raise ValueError("Expected a file name or a relative path")
        path = destination.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            verify(path, info["sha256"])
            continue
        if not base.startswith("https://"):
            raise ValueError("Use an HTTPS mirror")
        url = f"{base.rstrip('/')}/{name}"
        with TemporaryDirectory(dir=destination) as tmp:
            candidate = Path(tmp) / parts[-1]
            request = Request(url, headers={"User-Agent": "matcher-fetch-snapshot"})
            with urlopen(request, timeout=600) as source, candidate.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify(candidate, info["sha256"])
            candidate.replace(path)


def training_tables(*, include_inputs=False):
    """Return verified feature tables, optionally including the paired lines."""
    metadata = json.loads((ROOT / "tables.json").read_text())
    version = metadata["tables_version"]
    if len(version) != 12 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Expected a 12-digit tables digest prefix")
    base = os.environ.get(TABLES_ENV, f"{TABLES}/{version}")
    destination = ROOT / "tables" / version
    names = ["human.parquet", "auto.parquet"]
    if include_inputs:
        names.extend(["human_inputs.parquet", "auto_inputs.parquet"])
    fetch_files({name: metadata["files"][name] for name in names}, destination, base)
    return destination


def pair_labels():
    """Return the verified folder of pair labels, one ``dataset=*/data.csv`` per dataset.

    The labels live in OvertureMaps/overture-labels. ``labels.json`` pins the commit and
    each file's SHA-256. Set ``OVERTURE_LABELS_DIR`` to a checkout of that repository to
    read them from disk, checked against the same hashes. Otherwise they are downloaded
    once into ``labels/``.
    """
    pin = json.loads((ROOT / "labels.json").read_text())
    checkout = os.environ.get(LABELS_ENV)
    if checkout:
        folder = Path(checkout) / pin["path"]
        for name, info in pin["files"].items():
            verify(folder.joinpath(*name.split("/")), info["sha256"])
        return folder
    commit = pin["commit"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Expected a full commit hash")
    destination = ROOT / "labels" / commit[:12]
    base = (
        f"https://raw.githubusercontent.com/{pin['repository']}/{commit}/{pin['path']}"
    )
    fetch_files(pin["files"], destination, base)
    return destination


def main():
    """Check existing S2 network files and download the remainder from an HTTPS mirror."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--base", default=BASE, help="HTTPS directory containing S2 files"
    )
    args = parser.parse_args()
    files = json.loads((ROOT / "S2.json").read_text())["files"]
    fetch_files(files, args.destination, args.base)
    print(f"Verified {len(files)} files")


if __name__ == "__main__":
    main()

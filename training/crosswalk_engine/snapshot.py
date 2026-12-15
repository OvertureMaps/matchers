# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fetch optional S2 networks or the model's training tables by SHA-256."""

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
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Expected a file name")
        path = destination / name
        if path.exists():
            verify(path, info["sha256"])
            continue
        if not base.startswith("https://"):
            raise ValueError("Use an HTTPS mirror")
        url = f"{base.rstrip('/')}/{name}"
        with TemporaryDirectory(dir=destination) as tmp:
            candidate = Path(tmp) / name
            request = Request(url, headers={"User-Agent": "crosswalk-fetch-snapshot"})
            with urlopen(request, timeout=600) as source, candidate.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify(candidate, info["sha256"])
            candidate.replace(path)


def training_tables(*, include_inputs=False):
    """Return verified feature tables, optionally including the paired lines."""
    metadata = json.loads((ROOT / "tables.json").read_text())
    version = metadata["model_version"]
    if len(version) != 12 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Expected a 12-digit model digest prefix")
    base = os.environ.get(
        "CROSSWALK_TRAINING_BASE", f"{ARCHIVE}/training/crosswalk_engine/{version}"
    )
    destination = ROOT / "tables" / version
    names = ["human.parquet", "auto.parquet"]
    if include_inputs:
        names.extend(["human_inputs.parquet", "auto_inputs.parquet"])
    fetch_files({name: metadata["files"][name] for name in names}, destination, base)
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

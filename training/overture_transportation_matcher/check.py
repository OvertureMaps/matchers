# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Check training inputs, split boundaries and the full reference refit."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from snapshot import pair_labels, training_tables
from train import KEYS, PIN, ROOT, read_rows


class CheckFailed(Exception):
    """A training input, split or refit output differs from the reference."""


def require(condition, message):
    """Fail with ``message`` unless ``condition`` holds, also under ``python -O``."""
    if not condition:
        raise CheckFailed(message)


def main():
    """Run the training recipe in a temporary directory and compare its outputs."""
    directory = training_tables(include_inputs=True)
    rows = read_rows(directory)
    require(not rows.duplicated(KEYS).any(), f"Duplicate {KEYS} rows")
    human = rows.osm_group == "human"
    human_splits = rows[human].split.value_counts().to_dict()
    require(
        human_splits == {"development": 3617, "test": 851, "refit_only": 45},
        f"Unexpected human splits: {human_splits}",
    )
    auto_splits = rows[~human].split.value_counts().to_dict()
    require(
        auto_splits == {"development": 43776, "refit_only": 3},
        f"Unexpected automatic splits: {auto_splits}",
    )
    require(
        rows.dev_group.notna().equals(rows.split == "development"),
        "Development groups don't match the development split",
    )
    credits = json.loads((ROOT / "sources.json").read_text())
    for part in ("human", "auto"):
        inputs = pd.read_parquet(directory / f"{part}_inputs.parquet", columns=KEYS)
        require(
            inputs.equals(pd.read_parquet(directory / f"{part}.parquet", columns=KEYS)),
            f"{part}_inputs.parquet rows don't match {part}.parquet",
        )
    for path in pair_labels().glob("dataset=*/data.csv"):
        dataset = path.parent.name.split("=", 1)[1]
        require(
            dataset in credits["datasets"], f"{dataset} has no entry in sources.json"
        )
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "model"
        subprocess.run(
            [sys.executable, str(ROOT / "train.py"), str(target), "--full"], check=True
        )
        pin = json.loads(PIN.read_text())["files"]
        for name in ("spark_model.json", "spark_manifest.json"):
            digest = hashlib.sha256((target / name).read_bytes()).hexdigest()
            require(
                digest == pin[name]["sha256"],
                f"The refit {name} differs from the pinned model's",
            )


if __name__ == "__main__":
    main()

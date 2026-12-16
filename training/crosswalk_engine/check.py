# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Check training inputs, split boundaries and the full reference refit."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from snapshot import training_tables
from train import BUNDLE, KEYS, ROOT, read_rows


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
        human_splits == {"development": 3760, "test": 881, "refit_only": 48},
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
    for path in (ROOT / "labels").glob("*/dataset=*/data.csv"):
        dataset = path.parent.name.split("=", 1)[1]
        require(
            dataset in credits["datasets"], f"{dataset} has no entry in sources.json"
        )
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "model"
        subprocess.run(
            [sys.executable, str(ROOT / "train.py"), str(target), "--full"], check=True
        )
        require(
            (target / "spark_model.json").read_bytes()
            == (BUNDLE / "spark_model.json").read_bytes(),
            "The refit booster differs from the bundled spark_model.json",
        )
        actual = json.loads((target / "spark_manifest.json").read_text())
        reference = json.loads((BUNDLE / "spark_manifest.json").read_text())
        require(
            actual["calibration"] == reference["calibration"],
            "The refit calibration differs from the bundled manifest",
        )


if __name__ == "__main__":
    main()

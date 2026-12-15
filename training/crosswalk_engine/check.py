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


def main():
    """Run the training recipe in a temporary directory and compare its outputs."""
    directory = training_tables(include_inputs=True)
    rows = read_rows(directory)
    assert not rows.duplicated(KEYS).any()
    human = rows.osm_group == "human"
    assert rows[human].split.value_counts().to_dict() == {
        "development": 3760,
        "test": 881,
        "refit_only": 48,
    }
    assert rows[~human].split.value_counts().to_dict() == {
        "development": 43776,
        "refit_only": 3,
    }
    assert rows.dev_group.notna().equals(rows.split == "development")
    credits = json.loads((ROOT / "sources.json").read_text())
    for part in ("human", "auto"):
        inputs = pd.read_parquet(directory / f"{part}_inputs.parquet", columns=KEYS)
        assert inputs.equals(
            pd.read_parquet(directory / f"{part}.parquet", columns=KEYS)
        )
    for path in (ROOT / "labels").glob("*/dataset=*/data.csv"):
        assert path.parent.name.split("=", 1)[1] in credits["datasets"]
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "model"
        subprocess.run(
            [sys.executable, str(ROOT / "train.py"), str(target), "--full"], check=True
        )
        assert (target / "spark_model.json").read_bytes() == (
            BUNDLE / "spark_model.json"
        ).read_bytes()
        actual = json.loads((target / "spark_manifest.json").read_text())
        reference = json.loads((BUNDLE / "spark_manifest.json").read_text())
        assert actual["calibration"] == reference["calibration"]


if __name__ == "__main__":
    main()

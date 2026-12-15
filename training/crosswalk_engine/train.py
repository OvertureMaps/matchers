# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fit and evaluate Crosswalk's road pair model from its versioned inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from snapshot import training_tables

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT.parents[1] / "packages/crosswalk_engine/crosswalk_engine/_model"
KEYS = ["dataset", "gers_id", "target_id"]


def read_rows(directory):
    """Join eligible feature rows to curated labels and preserve training order."""
    labels = pd.concat(
        pd.read_csv(path, dtype=str, keep_default_na=False).assign(
            dataset=path.parent.name.split("=", 1)[1]
        )
        for path in sorted((ROOT / "labels/human").glob("dataset=*/data.csv"))
    )
    human = pd.read_parquet(directory / "human.parquet")
    auto = pd.read_parquet(directory / "auto.parquet")
    human = human.drop(columns="label").merge(
        labels[KEYS + ["label"]], how="left", on=KEYS, validate="one_to_one"
    )
    rows = pd.concat([human.assign(osm_group="human"), auto], ignore_index=True)
    if not rows.label.isin(["match", "no_match"]).all():
        raise ValueError("Missing or non-binary verdict for a training row")
    if not rows.osm_group.isin(["human", "drift", "source_linked"]).all():
        raise ValueError("Unknown example source")
    if not rows.split.isin(["development", "test", "refit_only"]).all():
        raise ValueError("Unknown split")
    return rows


def sample_weights(source):
    """Give automatic rows the human total, divided evenly across OSM sources."""
    weights = np.ones(len(source), dtype=np.float32)
    count = (source == "human").sum()
    automatic = set(source) - {"human"}
    for group in automatic:
        mask = source == group
        weights[mask] = count / len(automatic) / mask.sum()
    return weights


def fit_model(rows, recipe, full):
    """Calibrate grouped out-of-fold human scores and fit the final classifier."""
    x = rows[recipe["features"]].to_numpy(dtype=np.float32)
    y = (rows.label == "match").to_numpy(dtype=int)
    source = rows.osm_group.to_numpy()
    groups = rows["group" if full else "dev_group"].to_numpy()
    params = dict(recipe["hyperparams"], n_jobs=2)
    predictions = np.full(len(x), np.nan)
    for train, valid in GroupKFold(n_splits=5).split(x, y, groups):
        fold = XGBClassifier(**params)
        fold.fit(x[train], y[train], sample_weight=sample_weights(source[train]))
        predictions[valid] = fold.predict_proba(x[valid])[:, 1]
    human = source == "human"
    iso = IsotonicRegression(out_of_bounds="clip").fit(predictions[human], y[human])
    calibration = {
        "method": "isotonic",
        "x_thresholds": iso.X_thresholds_.tolist(),
        "y_thresholds": iso.y_thresholds_.tolist(),
        "applied": False,
    }
    classifier = XGBClassifier(**params)
    classifier.fit(x, y, sample_weight=sample_weights(source))
    return classifier, calibration


def evaluate(classifier, test, features):
    """Report pooled human test pairs at the reference raw threshold."""
    matrix = test[features].to_numpy(dtype=np.float32)
    positive = classifier.predict_proba(matrix)[:, 1] >= 0.5
    actual = (test.label == "match").to_numpy()
    return {
        "pairs": len(test),
        "true_matches": int((positive & actual).sum()),
        "wrong": int((positive & ~actual).sum()),
        "missed": int((~positive & actual).sum()),
    }


def main():
    """Write a candidate to a fresh directory, leaving the bundle untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--tables",
        type=Path,
        help="Use experimental feature tables instead of the pinned inputs",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--full", action="store_true", help="Include test rows in the fit"
    )
    mode.add_argument(
        "--evaluate", action="store_true", help="Read the release test split"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    recipe = json.loads((BUNDLE / "spark_manifest.json").read_text())
    rows = read_rows(args.tables or training_tables())
    if not rows.feature_version.eq(recipe["feature_version"]).fillna(False).all():
        raise ValueError("Cached features and model have different feature versions")
    if rows.loc[rows.split == "development", "dev_group"].isna().any():
        raise ValueError("Missing development group")
    train = rows if args.full else rows[rows.split == "development"]
    model, calibration = fit_model(train, recipe, args.full)
    booster = bytes(model.get_booster().save_raw("json"))
    digest = hashlib.sha256(booster).hexdigest()
    provenance = {
        "split": "full" if args.full else "development",
        "rows": len(train),
        "sources": train.osm_group.value_counts().to_dict(),
        "matches_reference_booster": digest == recipe["model_sha256"],
        "matches_reference_calibration": calibration == recipe["calibration"],
    }
    if args.evaluate:
        test = rows[(rows.split == "test") & (rows.osm_group == "human")]
        provenance["evaluation"] = evaluate(model, test, recipe["features"])
    manifest = {
        key: recipe[key]
        for key in (
            "features",
            "feature_version",
            "contract_version",
            "n_features",
            "n_estimators",
            "is_binary",
            "threshold",
            "label_encoder",
        )
    }
    manifest.update(
        model_sha256=digest,
        calibration=calibration,
        hyperparams=dict(recipe["hyperparams"], n_jobs=2),
        training_metadata=provenance,
    )
    args.output.mkdir(parents=True)
    (args.output / "spark_model.json").write_bytes(booster)
    (args.output / "spark_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()

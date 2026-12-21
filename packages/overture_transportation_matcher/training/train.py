# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Fit and evaluate the road pair model from its versioned inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from snapshot import fetch_pair_labels, fetch_training_tables
from xgboost import XGBClassifier

from overture_transportation_matcher.contract import (
    FEATURE_VERSION,
    MODEL_FEATURE_NAMES,
)
from overture_transportation_matcher.features import Roads, compute_features
from overture_transportation_matcher.model import (
    MANIFEST_FILE,
    MODEL_FILE,
    pinned_model,
)

TRAINING_DIR = Path(__file__).resolve().parent
PAIR_KEY_COLUMNS = ["dataset", "gers_id", "target_id"]
SPLIT_COLUMNS = ["split", "dev_group", "group"]
AUTOMATIC_LABEL_COLUMNS = ["label", "osm_group"]
# The legacy drift pairs lack names and baseline physical rules, so their features can't be
# computed and they stay out of the fit.
LEGACY_DRIFT_DATASET = "osm_drift"
PAIRS_PER_BATCH = 2000


def decode_stored_value(value):
    """Decode JSON-encoded Overture structs and return plain source names unchanged."""
    if isinstance(value, str) and (value == "null" or value.startswith(("{", "["))):
        return json.loads(value)
    return value


def compute_pair_features(pair_inputs, is_human):
    """Compute features for each pair from geometries stored in UTM."""

    def decode_column(column_name):
        if column_name not in pair_inputs:
            return None
        column_values = (
            pair_inputs[column_name]
            .astype(object)
            .where(pair_inputs[column_name].notna(), None)
        )
        return [decode_stored_value(value) for value in column_values]

    reference_segments = Roads(
        shapely.from_wkb(pair_inputs["ref_geometry"].to_numpy()),
        decode_column("ref_names"),
        decode_column("ref_class"),
        decode_column("ref_subclass"),
        road_flags=decode_column("base_road_flags"),
        level_rules=decode_column("base_level_rules"),
    )
    target_roads = Roads(
        shapely.from_wkb(pair_inputs["target_geometry"].to_numpy()),
        decode_column("target_names"),
        decode_column("target_class"),
        decode_column("target_subclass"),
        bridge=decode_column("osm_bridge"),
        tunnel=decode_column("osm_tunnel"),
        layer=decode_column("osm_layer"),
        # The human pairs' inputs don't carry bridge, tunnel or layer tags.
        physical_domains=None
        if is_human
        else [
            None if is_physical_hidden else "bridge,tunnel,layer"
            for is_physical_hidden in pair_inputs["physical_hidden"]
        ],
    )
    return compute_features(reference_segments, target_roads).model_matrix


def load_pairs_with_features(inputs_path, is_human):
    """Read one inputs table and return its keys beside the features computed from it."""
    pair_inputs = pd.read_parquet(inputs_path)
    pair_inputs = pair_inputs[pair_inputs.dataset != LEGACY_DRIFT_DATASET].reset_index(
        drop=True
    )
    feature_matrix = np.vstack(
        [
            compute_pair_features(
                pair_inputs.iloc[batch_start : batch_start + PAIRS_PER_BATCH], is_human
            )
            for batch_start in range(0, len(pair_inputs), PAIRS_PER_BATCH)
        ]
    )
    features_df = pd.DataFrame(feature_matrix, columns=list(MODEL_FEATURE_NAMES))
    return pd.concat([pair_inputs[PAIR_KEY_COLUMNS], features_df], axis=1)


def load_training_rows(tables_dir):
    """Compute features for every eligible pair and attach its label, split and groups."""
    label_files = sorted(fetch_pair_labels().glob("dataset=*/data.csv"))
    credited_datasets = json.loads((TRAINING_DIR / "sources.json").read_text())[
        "datasets"
    ]
    uncredited_datasets = {
        path.parent.name.split("=", 1)[1] for path in label_files
    } - set(credited_datasets)
    if uncredited_datasets:
        raise ValueError(
            f"Datasets without an entry in sources.json: {uncredited_datasets}"
        )
    human_labels = pd.concat(
        pd.read_csv(path, dtype=str, keep_default_na=False).assign(
            dataset=path.parent.name.split("=", 1)[1]
        )
        for path in label_files
    )
    human_pairs = (
        load_pairs_with_features(tables_dir / "human_inputs.parquet", is_human=True)
        .merge(
            pd.read_parquet(
                tables_dir / "human.parquet",
                columns=PAIR_KEY_COLUMNS + SPLIT_COLUMNS,
            ),
            how="left",
            on=PAIR_KEY_COLUMNS,
            validate="one_to_one",
        )
        .merge(
            human_labels[PAIR_KEY_COLUMNS + ["label"]],
            how="left",
            on=PAIR_KEY_COLUMNS,
            validate="one_to_one",
        )
    )
    automatic_pairs = load_pairs_with_features(
        tables_dir / "auto_inputs.parquet", is_human=False
    ).merge(
        pd.read_parquet(
            tables_dir / "auto.parquet",
            columns=PAIR_KEY_COLUMNS + SPLIT_COLUMNS + AUTOMATIC_LABEL_COLUMNS,
        ),
        how="left",
        on=PAIR_KEY_COLUMNS,
        validate="one_to_one",
    )
    training_rows = pd.concat(
        [human_pairs.assign(osm_group="human"), automatic_pairs], ignore_index=True
    )
    if training_rows.duplicated(PAIR_KEY_COLUMNS).any():
        raise ValueError(f"Duplicate {PAIR_KEY_COLUMNS} rows")
    if not training_rows.label.isin(["match", "no_match"]).all():
        raise ValueError("Missing or non-binary verdict for a training row")
    if not training_rows.osm_group.isin(["human", "drift", "source_linked"]).all():
        raise ValueError("Unknown example source")
    if not training_rows.split.isin(["development", "test", "refit_only"]).all():
        raise ValueError("Unknown split")
    return training_rows


def compute_labels_digest():
    """Return one SHA-256 over the pinned label files' digests, naming the labels a model saw."""
    pinned_label_files = json.loads((TRAINING_DIR / "labels.json").read_text())["files"]
    hash_listing = "".join(
        f"{pinned_label_files[relative_path]['sha256']}  {relative_path}\n"
        for relative_path in sorted(pinned_label_files)
    )
    return hashlib.sha256(hash_listing.encode()).hexdigest()


def compute_sample_weights(example_sources):
    """Weight automatic rows so their total equals the human row count.

    The total is split evenly across OSM sources.
    """
    weights = np.ones(len(example_sources), dtype=np.float32)
    human_count = (example_sources == "human").sum()
    automatic_sources = set(example_sources) - {"human"}
    for source_name in automatic_sources:
        source_mask = example_sources == source_name
        weights[source_mask] = human_count / len(automatic_sources) / source_mask.sum()
    return weights


def fit_model(training_rows, recipe, include_test_split):
    """Calibrate grouped out-of-fold human scores and fit the final classifier."""
    feature_matrix = training_rows[recipe["features"]].to_numpy(dtype=np.float32)
    is_match = (training_rows.label == "match").to_numpy(dtype=int)
    example_sources = training_rows.osm_group.to_numpy()
    fold_groups = training_rows[
        "group" if include_test_split else "dev_group"
    ].to_numpy()
    hyperparams = dict(recipe["hyperparams"], n_jobs=2)
    out_of_fold_predictions = np.full(len(feature_matrix), np.nan)
    for train_indices, validation_indices in GroupKFold(n_splits=5).split(
        feature_matrix, is_match, fold_groups
    ):
        fold_classifier = XGBClassifier(**hyperparams)
        fold_classifier.fit(
            feature_matrix[train_indices],
            is_match[train_indices],
            sample_weight=compute_sample_weights(example_sources[train_indices]),
        )
        out_of_fold_predictions[validation_indices] = fold_classifier.predict_proba(
            feature_matrix[validation_indices]
        )[:, 1]
    human_mask = example_sources == "human"
    isotonic_calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        out_of_fold_predictions[human_mask], is_match[human_mask]
    )
    calibration = {
        "method": "isotonic",
        "x_thresholds": isotonic_calibrator.X_thresholds_.tolist(),
        "y_thresholds": isotonic_calibrator.y_thresholds_.tolist(),
        "applied": False,
    }
    classifier = XGBClassifier(**hyperparams)
    classifier.fit(
        feature_matrix,
        is_match,
        sample_weight=compute_sample_weights(example_sources),
    )
    return classifier, calibration


def evaluate_test_split(classifier, test_rows, feature_names):
    """Score the pooled human test pairs with the uncalibrated classifier at a 0.5 threshold."""
    feature_matrix = test_rows[feature_names].to_numpy(dtype=np.float32)
    predicted_match = classifier.predict_proba(feature_matrix)[:, 1] >= 0.5
    actual_match = (test_rows.label == "match").to_numpy()
    return {
        "pairs": len(test_rows),
        "true_matches": int((predicted_match & actual_match).sum()),
        "wrong": int((predicted_match & ~actual_match).sum()),
        "missed": int((~predicted_match & actual_match).sum()),
    }


def main():
    """Write a candidate model to a new directory, leaving the bundle untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--full", action="store_true", help="Include test rows in the fit"
    )
    mode_group.add_argument(
        "--evaluate", action="store_true", help="Read the release test split"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    recipe = json.loads((TRAINING_DIR / "recipe.json").read_text())
    if recipe["feature_version"] != FEATURE_VERSION:
        raise ValueError(
            f"recipe.json names feature version {recipe['feature_version']!r}, "
            f"the package computes {FEATURE_VERSION!r}"
        )
    if tuple(recipe["features"]) != MODEL_FEATURE_NAMES:
        raise ValueError("recipe.json's features differ from the package's")
    all_rows = load_training_rows(fetch_training_tables())
    if all_rows.loc[all_rows.split == "development", "dev_group"].isna().any():
        raise ValueError("Missing development group")
    training_rows = all_rows if args.full else all_rows[all_rows.split == "development"]
    classifier, calibration = fit_model(training_rows, recipe, args.full)
    booster_bytes = bytes(classifier.get_booster().save_raw("json"))
    # The manifest records nothing that varies between runs of one recipe on the same inputs.
    # That keeps both files byte-for-byte reproducible, so the package can pin their hashes.
    training_metadata = {
        "split": "full" if args.full else "development",
        "rows": len(training_rows),
        "sources": {
            source_name: int(count)
            for source_name, count in sorted(
                training_rows.osm_group.value_counts().items()
            )
        },
        "tables_version": json.loads((TRAINING_DIR / "tables.json").read_text())[
            "tables_version"
        ],
        "labels_sha256": compute_labels_digest(),
    }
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
        model_sha256=hashlib.sha256(booster_bytes).hexdigest(),
        calibration=calibration,
        hyperparams=dict(recipe["hyperparams"], n_jobs=2),
        training_metadata=training_metadata,
    )
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    report = dict(training_metadata)
    pinned_files = pinned_model()["files"]
    report["matches_pinned_model"] = (
        manifest["model_sha256"] == pinned_files[MODEL_FILE]["sha256"]
    )
    report["matches_pinned_manifest"] = (
        hashlib.sha256(manifest_text.encode()).hexdigest()
        == pinned_files[MANIFEST_FILE]["sha256"]
    )
    if args.evaluate:
        human_test_rows = all_rows[
            (all_rows.split == "test") & (all_rows.osm_group == "human")
        ]
        report["evaluation"] = evaluate_test_split(
            classifier, human_test_rows, recipe["features"]
        )
    args.output.mkdir(parents=True)
    (args.output / MODEL_FILE).write_bytes(booster_bytes)
    (args.output / MANIFEST_FILE).write_text(manifest_text)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

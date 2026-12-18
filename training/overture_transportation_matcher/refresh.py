# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Recompute pair features from archived lines into a separate experiment directory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from overture_transportation_matcher.contract import (
    FEATURE_VERSION,
    MODEL_FEATURE_NAMES,
    PHYSICAL_FEATURE_NAMES,
)
from overture_transportation_matcher.features import Roads, compute_features

from snapshot import training_tables


def decode(value):
    """Unpack stored Overture structs while retaining plain source names."""
    if isinstance(value, str) and (value == "null" or value.startswith(("{", "["))):
        return json.loads(value)
    return value


def compute_batch(data, human):
    """Use the stored projected pair in its snapshot or OSM area UTM zone."""
    ref, target = [
        shapely.from_wkb(data[name].to_numpy())
        for name in ("ref_geometry", "target_geometry")
    ]

    def values(name):
        if name not in data:
            return None
        return [
            decode(v) for v in data[name].astype(object).where(data[name].notna(), None)
        ]

    segments = Roads(
        ref,
        values("ref_names"),
        values("ref_class"),
        values("ref_subclass"),
        road_flags=values("base_road_flags"),
        level_rules=values("base_level_rules"),
    )
    roads = Roads(
        target,
        values("target_names"),
        values("target_class"),
        values("target_subclass"),
        bridge=values("osm_bridge"),
        tunnel=values("osm_tunnel"),
        layer=values("osm_layer"),
        physical_domains=None
        if human
        else [
            None if hidden else "bridge,tunnel,layer" for hidden in data.physical_hidden
        ],
    )
    return compute_features(segments, roads).model_matrix


def main():
    """Write candidate feature tables and report differences from the fitted inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = training_tables(include_inputs=True)
    args.output.mkdir(parents=True)
    keys = ["dataset", "target_id", "gers_id"]
    for part in ["human", "auto"]:
        stored = pd.read_parquet(directory / f"{part}.parquet")
        data = pd.read_parquet(directory / f"{part}_inputs.parquet")
        if not stored[keys].equals(data[keys]):
            raise ValueError(f"Pair order differs in {part}")
        values = np.vstack(
            [
                compute_batch(data.iloc[start : start + 2000], part == "human")
                for start in range(0, len(data), 2000)
            ]
        ).astype(np.float32)
        columns = list(MODEL_FEATURE_NAMES)
        before = stored.reindex(columns=columns).to_numpy(dtype=np.float32)
        # The older drift archive has projected lines but lacks names and
        # baseline flag ranges. Missing evidence would silently score as absent.
        legacy = stored.dataset.eq("osm_drift").to_numpy(dtype=bool)
        if legacy.any():
            if (
                FEATURE_VERSION != "2026-12-10.3"
                or not stored.loc[legacy, "feature_version"].eq(FEATURE_VERSION).all()
            ):
                raise ValueError(
                    "Rebuild drift inputs before changing the feature version"
                )
            cached = [
                name.startswith(("name_", "has_name_"))
                or name in PHYSICAL_FEATURE_NAMES
                for name in columns
            ]
            cells = np.ix_(legacy, cached)
            values[cells] = before[cells]
            print(
                f"Reused name and physical features for {int(legacy.sum())} drift pairs"
            )
        changed = ~np.isclose(before, values, equal_nan=True)
        print(part, "pairs with differences", int(changed.any(axis=1).sum()))
        stored[columns] = values
        stored["feature_version"] = FEATURE_VERSION
        stored.to_parquet(
            args.output / f"{part}.parquet", index=False, compression="zstd"
        )


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""The batch feature function on hand-worked pairs.

Crosswalk tests training parity in its tests/test_spark_feature_expansion.py.
"""

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import LineString, MultiLineString, Point

from overture_transportation_matcher.contract import FEATURE_NAMES
from overture_transportation_matcher.features import Roads, compute_features
from overture_transportation_matcher.geometry import compute_sinuosity
from overture_transportation_matcher.names import (
    compute_name_similarity,
    extract_name_variants,
    normalize_street_name,
)

STREET = LineString([(0, 0), (60, 0), (100, 0)])
BENT = LineString([(0, 0), (80, 5), (120, 60), (200, 70)])


def _row(ref: Roads, target: Roads) -> dict[str, float]:
    return dict(
        zip(FEATURE_NAMES, compute_features(ref, target).matrix[0], strict=True)
    )


def test_parallel_street():
    row = _row(
        Roads([STREET], ["Main Street"], ["residential"]),
        Roads([LineString([(0, 2), (100, 2)])], ["Main St"], ["residential"]),
    )
    assert row["lateral_offset_m"] == pytest.approx(2.0)
    assert row["hausdorff_distance_m"] == pytest.approx(2.0)
    assert row["offset_over_expected_halfwidth"] == pytest.approx(2.0 / 3.5, abs=1e-5)
    assert row["heading_delta"] == pytest.approx(0.0)
    assert row["ref_coverage"] == pytest.approx(1.0, abs=0.01)
    assert row["aligned_length_m"] == pytest.approx(100.0, abs=1.0)
    assert (
        row["name_levenshtein"] == row["name_soundex"] == row["class_similarity"] == 1.0
    )


def test_classes_are_read_the_same_for_width_and_similarity():
    """Case and surrounding spaces change neither the expected width nor the tier."""
    target = Roads([LineString([(0, 2), (100, 2)])], [None], ["motorway"])
    clean = _row(Roads([STREET], [None], ["motorway"]), target)
    padded = _row(Roads([STREET], [None], [" Motorway "]), target)
    assert padded == pytest.approx(clean, nan_ok=True)
    assert clean["offset_over_expected_halfwidth"] == pytest.approx(
        2.0 / 14.0, abs=1e-5
    )


def test_names_can_be_strings_or_structs():
    target = Roads([STREET], ["Main St"])
    plain = _row(Roads([STREET], ["Main Street"]), target)
    struct = _row(Roads([STREET], [{"primary": "Main Street", "common": None}]), target)
    assert plain == pytest.approx(struct, nan_ok=True)
    translated = {"primary": "中央大街", "common": [("en", "Main Street")]}
    assert _row(Roads([STREET], [translated]), target)["name_levenshtein"] == 1.0


def test_missing_names_and_classes_are_nan_not_zero():
    row = _row(Roads([STREET]), Roads([STREET]))
    assert np.isnan([row["name_levenshtein"], row["name_numeric_match"]]).all()
    assert np.isnan(row["class_similarity"])
    assert row["has_name_ref"] == row["has_name_target"] == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        LineString(),
        LineString([(5, 5), (5, 5)]),
        LineString([(0, 0), (np.nan, 1)]),
        Point(0, 0),
        MultiLineString([STREET]),
    ],
    ids=["missing", "empty", "zero_length", "nan", "point", "multi"],
)
def test_unusable_lines_give_nan_rows_and_leave_the_others_alone(bad):
    result = compute_features(
        Roads([STREET, bad, BENT, STREET]), Roads([BENT, STREET, BENT, bad])
    )
    assert [a is None for a in result.alignments] == [False, True, False, True]
    assert np.isnan(result.matrix[[1, 3]]).all()
    alone = compute_features(Roads([STREET, BENT]), Roads([BENT, BENT]))
    np.testing.assert_array_equal(result.matrix[[0, 2]], alone.matrix)


def test_empty_batch():
    result = compute_features(Roads([]), Roads([]))
    assert result.matrix.shape == (0, len(FEATURE_NAMES))
    assert result.alignments == []


def test_column_lengths_must_agree():
    with pytest.raises(ValueError, match="one entry per line"):
        Roads([STREET], names=[])
    with pytest.raises(ValueError, match="same number of lines"):
        compute_features(Roads([STREET]), Roads([]))


def test_elevation_is_ignored():
    raised = LineString([(x, y, 50.0) for x, y in BENT.coords])
    np.testing.assert_array_equal(
        compute_features(Roads([raised]), Roads([STREET])).matrix,
        compute_features(Roads([BENT]), Roads([STREET])).matrix,
    )


COLUMNS = {
    "names": ["Main Street", "Oak Road", "Elm Avenue"],
    "classes": ["residential", "footway", "motorway"],
    "subclasses": [None, "sidewalk", None],
}
LINES = [STREET, BENT, STREET]


def _from_lists():
    roads = Roads(LINES, *COLUMNS.values())
    return compute_features(roads, roads).matrix


def test_pandas_columns_are_read_by_position():
    table = pd.DataFrame(
        {"line": LINES, "name": COLUMNS["names"], "class": COLUMNS["classes"]}
        | {"subclass": COLUMNS["subclasses"]},
        index=[2, 0, 1],
    )
    roads = Roads(table["line"], table["name"], table["class"], table["subclass"])
    np.testing.assert_array_equal(compute_features(roads, roads).matrix, _from_lists())


def test_arrow_columns_are_read_by_position():
    pa = pytest.importorskip(
        "pyarrow", reason="pyarrow isn't one of the engine's dependencies"
    )
    roads = Roads(LINES, *(pa.array(column) for column in COLUMNS.values()))
    np.testing.assert_array_equal(compute_features(roads, roads).matrix, _from_lists())


def test_subclasses_are_compared():
    def similarity(ref_subclass, target_subclass):
        ref = Roads([STREET], classes=["footway"], subclasses=[ref_subclass])
        target = Roads([STREET], classes=["footway"], subclasses=[target_subclass])
        return _row(ref, target)["class_similarity"]

    assert similarity("sidewalk", "sidewalk") == 1.0
    assert similarity("sidewalk", "crosswalk") == 0.85
    assert similarity("sidewalk", None) == 0.9


@pytest.mark.parametrize(
    "gap", [{"primary": np.nan}, {"primary": None, "rules": np.nan}, np.nan]
)
def test_gaps_in_names_count_as_missing(gap):
    row = _row(Roads([STREET], [gap]), Roads([STREET], ["Main St"]))
    assert (row["has_name_ref"], row["has_name_target"]) == (0.0, 1.0)


def test_malformed_rules_do_not_hide_the_primary_name():
    assert extract_name_variants({"primary": "Main Street", "rules": np.nan}) == [
        "Main Street"
    ]


def test_sinuosity_ignores_elevation():
    climbing = LineString([(0, 0, 0), (50, 20, 40), (100, 0, 80)])
    assert compute_sinuosity(climbing) == compute_sinuosity(shapely.force_2d(climbing))


@pytest.mark.parametrize(
    ("name_a", "name_b"),
    [("1420 East", "1440 E"), ("12th Street", "15th Street"), ("4780", "4000 Road")],
)
def test_numbers_have_no_soundex_code(name_a, name_b):
    """jellyfish.soundex("4780") is "4000", so any two numbers seemed to sound alike."""
    assert np.isnan(compute_name_similarity(name_a, name_b)["soundex_match"])


def test_soundex_still_compares_words():
    assert compute_name_similarity("Smith Street", "Smyth St")["soundex_match"] == 1.0
    assert compute_name_similarity("Smith Street", "Jones St")["soundex_match"] == 0.0


@pytest.mark.parametrize("apostrophe", ["'", "’"])
def test_apostrophes_are_dropped(apostrophe):
    assert normalize_street_name(f"King{apostrophe}s Road") == "kings road"
    similarity = compute_name_similarity(f"King{apostrophe}s Road", "Kings Rd")
    assert similarity["soundex_match"] == similarity["levenshtein_ratio"] == 1.0


@pytest.mark.parametrize(
    "common",
    [
        [{"key": "en", "value": "Main Street"}],  # Spark's map_entries
        [("en", "Main Street")],  # Arrow's map
        {"en": "Main Street"},
    ],
    ids=["key-value-structs", "pairs", "mapping"],
)
def test_common_names_in_every_shape(common):
    names = {"primary": "中央大街", "common": common}
    assert extract_name_variants(names) == ["中央大街", "Main Street"]


@pytest.mark.parametrize("entry", ["Main Street", ("en",), {"key": "en"}])
def test_unreadable_common_names_are_refused(entry):
    with pytest.raises(ValueError, match="names.common"):
        extract_name_variants({"primary": "Main Street", "common": [entry]})


def _bulge(height: float) -> LineString:
    """A 1 km road 1 m off the reference that swings out ``height`` metres in the middle."""
    xs = np.linspace(0.0, 1000.0, 201)
    ys = np.where(
        (xs > 350) & (xs < 650), height * np.sin(np.pi * (xs - 350) / 300), 0.0
    )
    return LineString(np.c_[xs, ys + 1.0])


def test_a_gentle_bulge_stays_inside_the_interval_and_the_shape_features_see_it():
    """Only the ends are trimmed: lines that separate in the middle and rejoin keep one
    full interval, and the Hausdorff and offset features measure the separation."""
    result = compute_features(
        Roads([LineString([(0, 0), (1000, 0)])]), Roads([_bulge(40.0)])
    )
    alignment = result.alignments[0]
    assert alignment.overture_start_frac == pytest.approx(0.0, abs=0.01)
    assert alignment.overture_end_frac == pytest.approx(1.0, abs=0.01)
    row = dict(zip(FEATURE_NAMES, result.matrix[0], strict=True))
    assert row["hausdorff_distance_m"] == pytest.approx(41.0, abs=1.0)
    assert row["lateral_offset_p95_m"] > 35.0


def test_a_detour_ends_the_interval_where_it_starts():
    """A detour that makes the road much longer ends its one interval at the detour; the
    stretch after it is not reported."""
    reference = LineString([(0, 0), (400, 0)])
    detour = LineString([(0, 1), (150, 1), (170, 60), (230, 60), (250, 1), (400, 1)])
    alignment = compute_features(Roads([reference]), Roads([detour])).alignments[0]
    assert alignment.overture_start_frac == pytest.approx(0.0, abs=0.01)
    assert 0.35 < alignment.overture_end_frac < 0.4  # the detour starts at 150 m

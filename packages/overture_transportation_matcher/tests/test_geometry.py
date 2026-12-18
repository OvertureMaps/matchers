# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""The geometry helpers' answers for degenerate input: no length, no lines, no alignment."""

import math

import numpy as np
import shapely
from shapely import LineString, MultiLineString

from overture_transportation_matcher.geometry import (
    MAX_DISTANCE_METERS,
    compute_collinear_gap_ratio,
    compute_edge_distance_rmse,
    compute_intersection_overlap_features,
    compute_offset_stats,
    compute_perpendicular_offset_batch,
    compute_sinuosity,
    percentile_sorted,
    points_along,
)

LINE = LineString([(0, 0), (100, 0)])
POINT_LIKE = LineString([(5, 5), (5, 5)])  # no length


def test_percentiles_of_one_value_and_at_the_top():
    assert percentile_sorted(np.array([4.0]), 25.0) == 4.0
    values = np.array([1.0, 2.0, 3.0])
    assert percentile_sorted(values, 100.0) == np.percentile(values, 100.0) == 3.0


def test_a_line_without_length_is_straight():
    assert compute_sinuosity(POINT_LIKE) == 1.0


def test_lines_without_length_neither_overlap_nor_are_near():
    for a, b in ((POINT_LIKE, LINE), (LINE, POINT_LIKE)):
        assert compute_collinear_gap_ratio(a, b) == 1.0
        assert compute_edge_distance_rmse(a, b) == MAX_DISTANCE_METERS


def test_offsets_that_include_nan_give_nan_statistics():
    stats = compute_offset_stats(np.array([1.0, 2.0, np.nan]))
    assert all(math.isnan(value) for value in stats)


def test_no_usable_lines_give_infinite_offsets():
    lines = np.array([None, LineString()], dtype=object)
    anchors = np.array([LINE, LINE], dtype=object)
    stats = compute_perpendicular_offset_batch(lines, anchors)
    assert all(np.isinf(value).all() for value in stats)
    empty = compute_perpendicular_offset_batch(np.array([], dtype=object), np.array([]))
    assert all(len(value) == 0 for value in empty)


def test_no_alignment_means_nothing_is_known_where_the_overlap_ends():
    features = compute_intersection_overlap_features(LINE, LINE, None)
    assert features.keys() == {
        "post_node_continuation_m",
        "endpoint_heading_divergence",
    }
    assert all(math.isnan(value) for value in features.values())


def test_points_along_a_line_match_shapely():
    # Repeated vertices, a sharp turn, and distances at both ends and on vertices.
    line = LineString(
        [(0, 0), (30, 0), (30, 0), (30, 40), (30, 40), (-5, 41.5), (-5, 0)]
    )
    distances = np.concatenate([np.linspace(0, line.length, 500), [30.0, 70.0]])
    distances.sort()
    expected = shapely.get_coordinates(shapely.line_interpolate_point(line, distances))
    np.testing.assert_allclose(points_along(line, distances), expected, atol=1e-9)
    np.testing.assert_array_equal(points_along(line, np.array([0.0])), [[0, 0]])
    np.testing.assert_array_equal(
        points_along(line, np.array([line.length])), [[-5, 0]]
    )


def test_points_along_several_lines_are_left_to_shapely():
    lines = MultiLineString([[(0, 0), (10, 0)], [(20, 0), (30, 0)]])
    np.testing.assert_array_equal(points_along(lines, np.array([5.0])), [[5, 0]])

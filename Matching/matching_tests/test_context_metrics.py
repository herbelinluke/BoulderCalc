"""Tests for density context + uniqueness heuristics."""

import math

import numpy as np
from shapely.geometry import Point, box
from shapely.ops import unary_union

from matching.context_metrics import (
    DENSITY_DENSE,
    DENSITY_EDGE,
    DENSITY_ISOLATED,
    DISTINCT_HIGH,
    DISTINCT_LOW,
    DISTINCT_MED,
    classify_density,
    deposit_relation,
    neighbor_context,
    shape_uniqueness_metrics,
    suggest_distinct,
    uniqueness_score,
)


def _l_shape():
    # Classic L: unique corners
    a = box(0, 0, 4, 1)
    b = box(0, 0, 1, 4)
    return unary_union([a, b])


def _diskish():
    return Point(0, 0).buffer(1.5, resolution=32)


def test_l_more_unique_than_disk():
    l_m = shape_uniqueness_metrics(_l_shape())
    d_m = shape_uniqueness_metrics(_diskish())
    assert l_m["shape_irregularity"] > d_m["shape_irregularity"]
    assert l_m["turn_sharp_frac"] > d_m["turn_sharp_frac"]
    l_score = uniqueness_score(l_m)
    d_score = uniqueness_score(d_m)
    assert l_score > d_score
    assert suggest_distinct(l_score) in {DISTINCT_HIGH, DISTINCT_MED}
    assert suggest_distinct(d_score) == DISTINCT_LOW


def test_disk_high_circularity():
    m = shape_uniqueness_metrics(_diskish())
    assert m["circularity"] > 0.9
    assert m["convexity"] > 0.95


def test_neighbor_isolated_vs_dense():
    # One isolated + a tight clump of 6
    pts = [(0.0, 0.0)]  # isolated
    for i in range(6):
        ang = 2 * math.pi * i / 6
        pts.append((20.0 + 1.2 * math.cos(ang), 20.0 + 1.2 * math.sin(ang)))
    cents = np.asarray(pts, dtype=float)
    stats = neighbor_context(cents, near_m=3.0, mid_m=6.0, far_m=12.0)
    assert classify_density(stats[0]) == DENSITY_ISOLATED
    # Center of ring clump: pick index 1
    assert classify_density(stats[1]) in {DENSITY_DENSE, DENSITY_EDGE}


def test_edge_has_open_side():
    # Line of rocks → ends are edge/isolated, middle has neighbors one-sided
    pts = [(float(i * 2.0), 0.0) for i in range(5)]
    cents = np.asarray(pts, dtype=float)
    stats = neighbor_context(cents, near_m=3.0, mid_m=6.0, far_m=12.0)
    mid = classify_density(stats[2])
    assert mid in {DENSITY_EDGE, DENSITY_DENSE}
    # End should not be dense-interior surround
    assert stats[0]["surround_frac"] < stats[2]["surround_frac"] or stats[0]["n_mid"] < stats[2]["n_mid"]


def test_deposit_relation_inside_edge_isolated():
    deposit = box(0, 0, 20, 20)
    # Deep interior
    interior = box(8, 8, 10, 10)
    r = deposit_relation(interior, deposit, edge_inside_m=2.0, edge_outside_m=2.5)
    assert r["in_deposit"] is True
    assert r["density"] == DENSITY_DENSE
    assert r["deposit_signed_dist_m"] > 2.0

    # Inside near rim
    rim = box(0.2, 8, 1.2, 9)
    r = deposit_relation(rim, deposit, edge_inside_m=2.0, edge_outside_m=2.5)
    assert r["in_deposit"] is True
    assert r["density"] == DENSITY_EDGE

    # Just outside
    outside_near = box(20.5, 8, 21.5, 9)
    r = deposit_relation(outside_near, deposit, edge_inside_m=2.0, edge_outside_m=2.5)
    assert r["in_deposit"] is False
    assert r["density"] == DENSITY_EDGE

    # Far away
    far = box(40, 40, 42, 42)
    r = deposit_relation(far, deposit, edge_inside_m=2.0, edge_outside_m=2.5)
    assert r["density"] == DENSITY_ISOLATED

# test_matcher.py
#
# Tests the matching logic using small synthetic GeoDataFrames.
# No DSM / rasterio / Detectron2 needed for most of these -- volume
# is injected directly as a column so we can control it precisely.
#
# Run with:  pytest matching_tests/test_matcher.py -v

import geopandas as gpd
import numpy as np
import pytest
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon

from matching.attributes import angle_difference_deg, compute_basic_attributes, safe_log_ratio
from matching.matcher import BoulderMatcher
from matching.survey import filter_boulder_class, filter_min_volume


def make_square(cx, cy, size=1.0):
    """Square polygon centered at (cx, cy) with given side length."""
    h = size / 2
    return Polygon(
        [
            (cx - h, cy - h),
            (cx + h, cy - h),
            (cx + h, cy + h),
            (cx - h, cy + h),
        ]
    )


def make_triangle(cx, cy, size=2.0):
    return Polygon(
        [
            (cx, cy + size * 0.7),
            (cx - size * 0.6, cy - size * 0.5),
            (cx + size * 0.6, cy - size * 0.5),
        ]
    )


class FakeSurvey:
    """Minimal stand-in for BoulderSurvey -- just needs a .polygons attribute."""

    def __init__(self, polygons, surfaces=None):
        self.polygons = polygons
        self.surfaces = surfaces or {}


def gdf_from_boulders(boulders, crs="EPSG:32633"):
    """
    boulders: list of dicts, e.g.
        {"cx": 0, "cy": 0, "size": 1.0, "volume": 2.0, "shape": "square"|"triangle"}
    """
    rows = []
    for b in boulders:
        kind = b.get("shape", "square")
        if kind == "triangle":
            geom = make_triangle(b["cx"], b["cy"], b.get("size", 2.0))
        else:
            geom = make_square(b["cx"], b["cy"], b.get("size", 1.0))
        if b.get("rotate"):
            geom = rotate(geom, b["rotate"], origin="centroid")
        rows.append({"geometry": geom, "volume": b.get("volume", np.nan)})
    gdf = gpd.GeoDataFrame(rows, crs=crs)
    return compute_basic_attributes(gdf)


# ---------------------------------------------------------------------
# attributes.py unit tests
# ---------------------------------------------------------------------

def test_safe_log_ratio_identical_values_is_zero():
    assert safe_log_ratio(5.0, 5.0) == pytest.approx(0.0, abs=1e-6)


def test_safe_log_ratio_is_symmetric():
    assert safe_log_ratio(2.0, 8.0) == pytest.approx(safe_log_ratio(8.0, 2.0))


def test_angle_difference_wraps_correctly():
    assert angle_difference_deg(10, 170) == pytest.approx(20.0)
    assert angle_difference_deg(5, 5) == pytest.approx(0.0)
    assert angle_difference_deg(0, 90) == pytest.approx(90.0)


def test_compute_basic_attributes_fills_defaults():
    gdf = gpd.GeoDataFrame(
        {"geometry": [make_square(0, 0)]}, crs="EPSG:32633"
    )
    out = compute_basic_attributes(gdf)
    assert out.loc[0, "area"] == pytest.approx(1.0)
    assert np.isnan(out.loc[0, "orientation"])
    assert np.isnan(out.loc[0, "volume"])
    assert out.loc[0, "confidence"] == 1.0


# ---------------------------------------------------------------------
# filter helpers
# ---------------------------------------------------------------------

def test_filter_boulder_class():
    gdf = gpd.GeoDataFrame(
        {
            "Class": [0, 1, 0],
            "geometry": [make_square(0, 0), make_square(2, 0), make_square(4, 0)],
        },
        crs="EPSG:32633",
    )
    out = filter_boulder_class(gdf)
    assert len(out) == 2


def test_filter_boulder_class_string_labels():
    """july14_24 stores Class as object strings; must still filter."""
    gdf = gpd.GeoDataFrame(
        {
            "Class": ["0", "1", "0"],
            "geometry": [make_square(0, 0), make_square(2, 0), make_square(4, 0)],
        },
        crs="EPSG:32633",
    )
    out = filter_boulder_class(gdf)
    assert len(out) == 2


def test_filter_min_volume():
    gdf = gpd.GeoDataFrame(
        {
            "volume": [0.2, 1.5, np.nan],
            "geometry": [make_square(0, 0, 2), make_square(3, 0, 2), make_square(6, 0, 2)],
        },
        crs="EPSG:32633",
    )
    gdf = compute_basic_attributes(gdf)
    out = filter_min_volume(gdf, min_volume=0.5, min_area_fallback=0.5)
    # 0.2 dropped; 1.5 kept; NaN kept via area fallback (area=4)
    assert len(out) == 2
    assert set(out["volume"].fillna(-1).tolist()) == {1.5, -1.0}


# ---------------------------------------------------------------------
# matcher.py integration tests (synthetic data, no DSM)
# ---------------------------------------------------------------------

def test_simple_one_to_one_match():
    """A boulder that barely moved should match with high confidence."""
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])
    after = gdf_from_boulders([{"cx": 0.2, "cy": 0.1, "volume": 2.1}])

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert len(result["appeared"]) == 0
    assert len(result["disappeared"]) == 0
    assert result["matches"].iloc[0]["match_score"] > 0.8


def test_boulder_outside_search_radius_is_not_matched():
    """Two boulders too far apart should show up as disappeared + appeared."""
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])
    after = gdf_from_boulders([{"cx": 50, "cy": 50, "volume": 2.0}])

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    assert len(result["matches"]) == 0
    assert len(result["appeared"]) == 1
    assert len(result["disappeared"]) == 1


def test_far_mover_within_200m_gate_is_matched():
    """Storm transport: same shape ~150 m away should still match at 200 m gate."""
    before = gdf_from_boulders(
        [{"cx": 0, "cy": 0, "size": 2.0, "shape": "triangle", "volume": 3.0}]
    )
    after = gdf_from_boulders(
        [{"cx": 150, "cy": 20, "size": 2.0, "shape": "triangle", "volume": 3.1, "rotate": 25}]
    )

    matcher = BoulderMatcher(
        FakeSurvey(before), FakeSurvey(after), search_radius=200.0, min_score=0.5
    )
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert result["matches"].iloc[0]["distance_m"] > 100


def test_shape_prefers_true_match_over_nearby_wrong_shape():
    """Nearby wrong silhouette should lose to a farther same-shape twin."""
    before = gdf_from_boulders(
        [{"cx": 0, "cy": 0, "size": 2.5, "shape": "triangle", "volume": 4.0}]
    )
    after = gdf_from_boulders(
        [
            {"cx": 2, "cy": 0, "size": 2.5, "shape": "square", "volume": 4.0},
            {"cx": 30, "cy": 5, "size": 2.5, "shape": "triangle", "volume": 4.1},
        ]
    )

    matcher = BoulderMatcher(
        FakeSurvey(before), FakeSurvey(after), search_radius=50.0, min_score=0.45
    )
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert result["matches"].iloc[0]["after_id"] == 1


def test_no_candidates_does_not_crash_and_has_geometry_column():
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])
    after = gdf_from_boulders([{"cx": 100, "cy": 100, "volume": 2.0}])

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=1.0)
    result = matcher.match()

    assert result["matches"].empty
    assert "geometry" in result["matches"].columns
    assert result["vectors"].empty
    assert "geometry" in result["vectors"].columns
    result["matches"].set_geometry("geometry")


def test_new_boulder_appears():
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])
    after = gdf_from_boulders(
        [
            {"cx": 0, "cy": 0, "volume": 2.0},
            {"cx": 20, "cy": 20, "volume": 1.5},
        ]
    )

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert len(result["appeared"]) == 1


def test_boulder_disappears():
    before = gdf_from_boulders(
        [
            {"cx": 0, "cy": 0, "volume": 2.0},
            {"cx": 20, "cy": 20, "volume": 1.5},
        ]
    )
    after = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert len(result["disappeared"]) == 1


def test_hungarian_prefers_globally_best_assignment():
    before = gdf_from_boulders(
        [
            {"cx": 0, "cy": 0, "volume": 2.0, "size": 1.0},
            {"cx": 3, "cy": 0, "volume": 5.0, "size": 2.0},
        ]
    )
    after = gdf_from_boulders(
        [
            {"cx": 0.5, "cy": 0, "volume": 2.0, "size": 1.0},
            {"cx": 3.5, "cy": 0, "volume": 5.0, "size": 2.0},
        ]
    )

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    matches = result["matches"].sort_values("before_id")
    assert len(matches) == 2
    assert matches.iloc[0]["before_volume"] == pytest.approx(2.0)
    assert matches.iloc[0]["after_volume"] == pytest.approx(2.0)


def test_stationary_prepass_prevents_far_impostor_theft():
    """Local twin must lock before a far same-shape rock can steal it.

    Layout (2D): A at origin with local twin T; B far away with no good local
    partner. Without a stationary pass, B can claim T while A is pushed to a
    distant impostor F that shares A's silhouette.
    """
    before = gdf_from_boulders(
        [
            {"cx": 0, "cy": 0, "size": 2.0, "shape": "triangle", "volume": 3.0},
            {"cx": 40, "cy": 0, "size": 2.0, "shape": "triangle", "volume": 3.0},
        ]
    )
    after = gdf_from_boulders(
        [
            {"cx": 0.2, "cy": 0.1, "size": 2.0, "shape": "triangle", "volume": 3.0},  # T
            {"cx": 90, "cy": 5, "size": 2.0, "shape": "triangle", "volume": 3.1},  # F
        ]
    )

    # With stationary lock: A→T, B may or may not get F
    locked = BoulderMatcher(
        FakeSurvey(before),
        FakeSurvey(after),
        search_radius=200.0,
        min_score=0.50,
        stationary_radius=0.75,
    ).match()["matches"]
    assert len(locked) >= 1
    a_row = locked[locked["before_id"] == 0].iloc[0]
    assert a_row["after_id"] == 0
    assert a_row["match_stage"] == "stationary"
    assert a_row["distance_m"] < 1.0

    # Disabled stationary: allow the long-range assignment path
    free = BoulderMatcher(
        FakeSurvey(before),
        FakeSurvey(after),
        search_radius=200.0,
        min_score=0.50,
        stationary_radius=0.0,
    ).match()["matches"]
    assert len(free) >= 1


def test_min_score_threshold_rejects_weak_match():
    """Dissimilar shape + size/volume should fall below min_score."""
    before = gdf_from_boulders(
        [{"cx": 0, "cy": 0, "size": 1.0, "shape": "triangle", "volume": 1.0}]
    )
    after = gdf_from_boulders(
        [{"cx": 4.9, "cy": 0, "size": 10.0, "shape": "square", "volume": 50.0}]
    )

    matcher = BoulderMatcher(
        FakeSurvey(before), FakeSurvey(after), search_radius=5.0, min_score=0.55
    )
    result = matcher.match()

    assert len(result["matches"]) == 0
    assert len(result["appeared"]) == 1
    assert len(result["disappeared"]) == 1


def test_volume_missing_falls_back_to_neutral_score():
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": np.nan}])
    after = gdf_from_boulders([{"cx": 0.1, "cy": 0.1, "volume": np.nan}])

    matcher = BoulderMatcher(FakeSurvey(before), FakeSurvey(after), search_radius=5.0)
    result = matcher.match()

    assert len(result["matches"]) == 1
    assert not np.isnan(result["matches"].iloc[0]["match_score"])


def test_surface3d_prefers_matching_relief_over_identical_footprint():
    """Identical 2D outlines: only the surface-matched candidate should win."""
    from matching.surface3d import SurfaceRecord, compute_descriptors

    # Same square footprints; candidate 0 has wrong relief, candidate 1 matches
    before = gdf_from_boulders(
        [{"cx": 0, "cy": 0, "size": 1.5, "volume": 1.0}]
    )
    after = gdf_from_boulders(
        [
            {"cx": 1.0, "cy": 0, "size": 1.5, "volume": 1.0},
            {"cx": 5.0, "cy": 0, "size": 1.5, "volume": 1.0},
        ]
    )
    before["source_fid"] = [10]
    after["source_fid"] = [20, 21]

    rng = np.random.default_rng(0)

    def _pts(seed, bump=True):
        r = np.random.default_rng(seed)
        xy = r.uniform(-0.6, 0.6, size=(400, 2))
        z = 0.4 * np.exp(-(xy[:, 0] ** 2 + xy[:, 1] ** 2) * 3)
        if bump:
            z = z + 0.3 * np.exp(-((xy[:, 0] - 0.3) ** 2 + xy[:, 1] ** 2) * 20)
        return np.column_stack([xy, np.maximum(z, 0.0)])

    def _rec(pts):
        hg = np.full((10, 10), np.nan)
        rec = SurfaceRecord(
            points=pts,
            height_grid=hg,
            grid_res=0.05,
            volume=float(pts[:, 2].sum() * 0.01),
            max_height=float(pts[:, 2].max()),
            mean_height=float(pts[:, 2].mean()),
            surface_area_3d=2.0,
            rugosity=1.2,
            has_surface=True,
            coverage=1.0,
            centroid_xy=(0.0, 0.0),
        )
        rec.descriptors = compute_descriptors(rec, rng=rng)
        return rec

    src_pts = _pts(1, bump=True)
    before_surfaces = {10: _rec(src_pts)}
    after_surfaces = {
        20: _rec(_pts(2, bump=False)),  # wrong relief
        21: _rec(_pts(1, bump=True).copy()),  # twin
    }

    matcher = BoulderMatcher(
        FakeSurvey(before, surfaces=before_surfaces),
        FakeSurvey(after, surfaces=after_surfaces),
        search_radius=20.0,
        min_score=0.40,
        use_surface3d=True,
        shortlist_k=5,
    )
    result = matcher.match()
    assert len(result["matches"]) == 1
    assert int(result["matches"].iloc[0]["after_fid"]) == 21
    assert bool(result["matches"].iloc[0]["used_3d"]) is True


def test_use_surface3d_false_keeps_2d_behaviour():
    before = gdf_from_boulders([{"cx": 0, "cy": 0, "volume": 2.0}])
    after = gdf_from_boulders([{"cx": 0.2, "cy": 0.1, "volume": 2.1}])
    matcher = BoulderMatcher(
        FakeSurvey(before), FakeSurvey(after), search_radius=5.0, use_surface3d=False
    )
    result = matcher.match()
    assert len(result["matches"]) == 1
    assert "used_3d" not in result["matches"].columns

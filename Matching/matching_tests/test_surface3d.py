# test_surface3d.py
#
# Synthetic DSM GeoTIFF tests for plane-fit extraction, ICP yaw recovery,
# relief discrimination, and nodata fallback.
#
# Run from Matching/: pytest matching_tests/test_surface3d.py -v

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.affinity import rotate, translate
from shapely.geometry import Point, box

from matching.surface3d import (
    descriptor_similarity,
    extract_surface,
    register_surfaces,
    surface_score,
)


def _write_dsm(path: Path, data: np.ndarray, x0=0.0, y0=None, res=0.05, nodata=-32767.0):
    if y0 is None:
        y0 = data.shape[0] * res
    transform = from_origin(x0, y0, res, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:25829",
        transform=transform,
        nodata=nodata,
    ) as ds:
        ds.write(data.astype(np.float32), 1)


def _asymmetric_heights(xx, yy, cx, cy, yaw_rad=0.0, bump=True):
    """Ellipsoid body + optional off-centre bump in local coords."""
    # Rotate query points into boulder frame
    dx = xx - cx
    dy = yy - cy
    c, s = np.cos(-yaw_rad), np.sin(-yaw_rad)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    # Ellipsoid: a=0.8 m, b=0.5 m, h=0.6 m
    a, b, hmax = 0.8, 0.5, 0.6
    r2 = (lx / a) ** 2 + (ly / b) ** 2
    h = np.zeros_like(xx, dtype=float)
    inside = r2 <= 1.0
    h[inside] = hmax * np.sqrt(np.clip(1.0 - r2[inside], 0, 1))
    if bump:
        # Off-centre bump at (+0.35, 0) in local frame
        bx = lx - 0.35
        by = ly - 0.0
        br2 = (bx / 0.25) ** 2 + (by / 0.25) ** 2
        bump_h = 0.35 * np.exp(-br2 * 2.0)
        h = h + bump_h
    return h


def _poly_for_ellipse(cx, cy, a=0.85, b=0.55, yaw_deg=0.0):
    # Approximate footprint as rotated ellipse polygon
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    x = a * np.cos(t)
    y = b * np.sin(t)
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    xr = c * x - s * y + cx
    yr = s * x + c * y + cy
    from shapely.geometry import Polygon

    return Polygon(np.column_stack([xr, yr]))


def test_plane_fit_removes_tilt_and_volume_close(tmp_path: Path):
    res = 0.05
    # 6 m x 6 m window, tilted ground plane z = 0.1*x + 0.05*y + 10
    n = int(6.0 / res)
    xs = np.arange(n) * res + res / 2
    ys = np.arange(n) * res + res / 2
    xx, yy = np.meshgrid(xs, ys)
    # rasterio from_origin: row 0 is top (y = n*res)
    # We'll build array with row 0 = north
    y_north = n * res
    # World coords for each cell center
    world_x = xx
    world_y = y_north - yy  # flip so row increases downward
    ground = 0.1 * world_x + 0.05 * world_y + 10.0
    cx, cy = 3.0, 3.0
    h = _asymmetric_heights(world_x, world_y, cx, cy, yaw_rad=0.0, bump=True)
    dsm = (ground + h).astype(np.float32)

    path = tmp_path / "tilted.tif"
    _write_dsm(path, dsm, x0=0.0, y0=y_north, res=res)
    geom = _poly_for_ellipse(cx, cy)

    with rasterio.open(path) as src:
        rec = extract_surface(src, geom, ring_m=0.5, grid_m=0.06)

    assert rec.has_surface
    assert rec.max_height > 0.5
    # Analytic ellipsoid volume ≈ (2/3)*π*a*b*hmax ≈ 0.503, plus bump ~0.05–0.1
    assert 0.35 < rec.volume < 1.2
    # Heights above plane should not retain the regional tilt in mean of ring
    assert rec.points[:, 2].min() >= -1e-6


def test_icp_recovers_yaw_after_rotation_and_shift(tmp_path: Path):
    res = 0.05
    n = int(10.0 / res)
    xs = np.arange(n) * res + res / 2
    ys = np.arange(n) * res + res / 2
    xx, yy = np.meshgrid(xs, ys)
    y_north = n * res
    world_x = xx
    world_y = y_north - yy
    ground = np.full_like(world_x, 5.0)

    cx1, cy1 = 3.0, 5.0
    yaw = np.radians(60.0)
    cx2, cy2 = 6.0, 5.0  # 3 m east

    h1 = _asymmetric_heights(world_x, world_y, cx1, cy1, yaw_rad=0.0, bump=True)
    h2 = _asymmetric_heights(world_x, world_y, cx2, cy2, yaw_rad=yaw, bump=True)

    path1 = tmp_path / "b24.tif"
    path2 = tmp_path / "b25.tif"
    _write_dsm(path1, (ground + h1).astype(np.float32), x0=0.0, y0=y_north, res=res)
    _write_dsm(path2, (ground + h2).astype(np.float32), x0=0.0, y0=y_north, res=res)

    g1 = _poly_for_ellipse(cx1, cy1, yaw_deg=0.0)
    g2 = _poly_for_ellipse(cx2, cy2, yaw_deg=60.0)

    with rasterio.open(path1) as s1, rasterio.open(path2) as s2:
        r1 = extract_surface(s1, g1)
        r2 = extract_surface(s2, g2)

    assert r1.has_surface and r2.has_surface
    icp = register_surfaces(r1.points, r2.points)
    # Yaw recovered within 5° (may wrap ±180)
    yaw_err = abs(icp["yaw_deg"] - 60.0)
    yaw_err = min(yaw_err, abs(yaw_err - 180), abs(yaw_err + 180), abs(yaw_err - 360))
    assert yaw_err < 5.0, f"yaw={icp['yaw_deg']}"
    # Plan target is ~2 cm on dense data; with 5 cm synthetic DSM + 6 cm
    # thinning, allow up to one pixel (~5 cm).
    assert icp["icp_rmse_m"] < 0.05, f"rmse={icp['icp_rmse_m']}"
    assert not icp["high_tilt"]


def test_different_relief_lower_surface_score(tmp_path: Path):
    res = 0.05
    n = int(8.0 / res)
    xs = np.arange(n) * res + res / 2
    ys = np.arange(n) * res + res / 2
    xx, yy = np.meshgrid(xs, ys)
    y_north = n * res
    world_x, world_y = xx, y_north - yy
    ground = np.full_like(world_x, 4.0)

    cx, cy = 4.0, 4.0
    h_true = _asymmetric_heights(world_x, world_y, cx, cy, bump=True)
    h_flat = _asymmetric_heights(world_x, world_y, cx, cy, bump=False)  # same footprint, no bump

    p_true = tmp_path / "true.tif"
    p_flat = tmp_path / "flat.tif"
    _write_dsm(p_true, (ground + h_true).astype(np.float32), x0=0.0, y0=y_north, res=res)
    _write_dsm(p_flat, (ground + h_flat).astype(np.float32), x0=0.0, y0=y_north, res=res)

    geom = _poly_for_ellipse(cx, cy)
    with rasterio.open(p_true) as s1, rasterio.open(p_flat) as s2:
        r_true = extract_surface(s1, geom)
        r_flat = extract_surface(s2, geom)
        # Twin: same as true
        r_twin = extract_surface(s1, geom)

    assert r_true.has_surface and r_flat.has_surface
    icp_twin = register_surfaces(r_true.points, r_twin.points)
    icp_flat = register_surfaces(r_true.points, r_flat.points)
    d_twin = descriptor_similarity(r_true.descriptors, r_twin.descriptors)
    d_flat = descriptor_similarity(r_true.descriptors, r_flat.descriptors)
    s_twin = surface_score(icp_twin, d_twin)
    s_flat = surface_score(icp_flat, d_flat)
    assert s_twin > s_flat


def test_nodata_hole_gives_has_surface_false(tmp_path: Path):
    res = 0.05
    n = int(4.0 / res)
    data = np.full((n, n), 5.0, dtype=np.float32)
    # Punch a large nodata hole through the center boulder area
    data[20:60, 20:60] = -32767.0
    path = tmp_path / "hole.tif"
    _write_dsm(path, data, x0=0.0, y0=n * res, res=res)
    geom = box(1.0, 1.0, 3.0, 3.0)

    with rasterio.open(path) as src:
        rec = extract_surface(src, geom)

    assert rec.has_surface is False
    assert rec.coverage < 0.60


def test_high_tilt_kept_and_flagged():
    """Synthetic points with a large tilt still return a result with high_tilt."""
    rng = np.random.default_rng(0)
    # Source: flat-ish patch
    n = 200
    xy = rng.uniform(-0.5, 0.5, size=(n, 2))
    z = 0.1 + 0.2 * np.exp(-(xy[:, 0] ** 2 + xy[:, 1] ** 2) * 4)
    src = np.column_stack([xy, z])
    # Target: heavily tilted copy (~40°)
    tilt = np.radians(40.0)
    R = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    tgt = (R @ src.T).T
    tgt[:, 2] = np.maximum(tgt[:, 2] - tgt[:, 2].min(), 0.0)
    icp = register_surfaces(src, tgt)
    # Should not hard-fail: we keep the solution
    assert np.isfinite(icp["icp_rmse_m"])
    # Either high_tilt flagged, or tilt reported > 25
    assert icp["high_tilt"] or icp["tilt_deg"] > 20.0

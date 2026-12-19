"""DSM-based 2.5D surface extraction, descriptors, and ICP registration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from .attributes import safe_log_ratio

# Extraction defaults
DEFAULT_RING_M = 0.5
DEFAULT_GRID_M = 0.06
MAX_POINTS = 2000
MIN_COVERAGE = 0.60
NODATA_SENTINELS = (-32767.0, -9999.0)

# Descriptor defaults
HEIGHT_BINS = np.linspace(0.0, 3.0, 13)
SLOPE_BINS = np.linspace(0.0, 90.0, 10)
D2_BINS = np.linspace(0.0, 5.0, 21)
D2_PAIRS = 2000

# ICP defaults
ICP_COARSE_N = 500
ICP_MAX_ITERS = 30
ICP_INLIER_M = 0.05
ICP_TILT_MAX_DEG = 25.0
ICP_RMSE_SCALE = 0.06


@dataclass
class SurfaceRecord:
    """Per-boulder DSM surface above a locally fitted ground plane."""

    points: np.ndarray  # (N, 3) in local coords (x-cx, y-cy, h)
    height_grid: np.ndarray  # 2D float array (nan where invalid)
    grid_res: float
    volume: float
    max_height: float
    mean_height: float
    surface_area_3d: float
    rugosity: float
    has_surface: bool
    coverage: float
    centroid_xy: tuple[float, float]
    descriptors: dict[str, Any] = field(default_factory=dict)


def _valid_elevations(arr: np.ndarray, nodata) -> np.ndarray:
    """Boolean mask of finite, non-nodata elevations."""
    mask = np.isfinite(arr)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        mask &= arr != nodata
    for s in NODATA_SENTINELS:
        mask &= arr != s
    return mask


def _fit_plane_robust(xy: np.ndarray, z: np.ndarray, trim_frac: float = 0.20):
    """
    Fit z = a*x + b*y + c with two-pass least squares, trimming the top
    ``trim_frac`` of absolute residuals after the first fit.
    Returns (a, b, c) or None.
    """
    if len(z) < 6:
        return None

    def _lstsq(xy_, z_):
        A = np.column_stack([xy_[:, 0], xy_[:, 1], np.ones(len(z_))])
        try:
            coef, *_ = np.linalg.lstsq(A, z_, rcond=None)
            return coef  # a, b, c
        except np.linalg.LinAlgError:
            return None

    coef = _lstsq(xy, z)
    if coef is None:
        return None

    resid = np.abs(xy[:, 0] * coef[0] + xy[:, 1] * coef[1] + coef[2] - z)
    keep_n = max(6, int(len(z) * (1.0 - trim_frac)))
    order = np.argsort(resid)[:keep_n]
    coef2 = _lstsq(xy[order], z[order])
    return coef2 if coef2 is not None else coef


def _plane_height(coef, x, y):
    return coef[0] * x + coef[1] * y + coef[2]


def _surface_area_from_grid(h: np.ndarray, res: float) -> float:
    """Approximate 3D surface area from a height grid via finite differences."""
    if h.size == 0 or not np.isfinite(h).any():
        return 0.0
    gy, gx = np.gradient(np.nan_to_num(h, nan=0.0), res)
    valid = np.isfinite(h)
    # cell area ≈ res^2 * sqrt(1 + gx^2 + gy^2)
    cell = res * res * np.sqrt(1.0 + gx * gx + gy * gy)
    return float(np.sum(cell[valid]))


def extract_surface(
    src: rasterio.DatasetReader,
    geom: BaseGeometry,
    ring_m: float = DEFAULT_RING_M,
    grid_m: float = DEFAULT_GRID_M,
    rng: np.random.Generator | None = None,
) -> SurfaceRecord:
    """
    Extract a boulder surface from an open DSM dataset.

    Heights are measured above a robust plane fit to a buffer ring around
    the polygon (removes regional slope and vertical-datum differences).
    """
    empty = SurfaceRecord(
        points=np.zeros((0, 3), dtype=float),
        height_grid=np.full((1, 1), np.nan),
        grid_res=grid_m,
        volume=float("nan"),
        max_height=float("nan"),
        mean_height=float("nan"),
        surface_area_3d=float("nan"),
        rugosity=float("nan"),
        has_surface=False,
        coverage=0.0,
        centroid_xy=(float("nan"), float("nan")),
    )
    if geom is None or geom.is_empty:
        return empty

    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)

    cx, cy = float(geom.centroid.x), float(geom.centroid.y)
    empty = SurfaceRecord(
        points=np.zeros((0, 3), dtype=float),
        height_grid=np.full((1, 1), np.nan),
        grid_res=grid_m,
        volume=float("nan"),
        max_height=float("nan"),
        mean_height=float("nan"),
        surface_area_3d=float("nan"),
        rugosity=float("nan"),
        has_surface=False,
        coverage=0.0,
        centroid_xy=(cx, cy),
    )

    outer = geom.buffer(ring_m)
    minx, miny, maxx, maxy = outer.bounds
    try:
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        data = src.read(1, window=window, boundless=True, fill_value=src.nodata or -32767)
        transform = src.window_transform(window)
    except Exception:
        return empty

    if data.size == 0:
        return empty

    valid = _valid_elevations(data.astype(float), src.nodata)
    rows, cols = np.indices(data.shape)
    xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
    # rasterio may return nested lists; force back to the window shape
    xs = np.asarray(xs, dtype=float).reshape(data.shape)
    ys = np.asarray(ys, dtype=float).reshape(data.shape)

    # Pixel-center masks for polygon and ring
    poly_mask = ~geometry_mask(
        [mapping(geom)], out_shape=data.shape, transform=transform, invert=False
    )
    outer_mask = ~geometry_mask(
        [mapping(outer)], out_shape=data.shape, transform=transform, invert=False
    )
    ring_mask = outer_mask & ~poly_mask & valid

    ring_xy = np.column_stack([xs[ring_mask], ys[ring_mask]])
    ring_z = data.astype(float)[ring_mask]
    if len(ring_z) < 6:
        return empty

    plane = _fit_plane_robust(ring_xy, ring_z)
    if plane is None:
        return empty

    boulder_mask = poly_mask & valid
    n_poly = int(poly_mask.sum())
    n_valid = int(boulder_mask.sum())
    coverage = float(n_valid / n_poly) if n_poly > 0 else 0.0
    if coverage < MIN_COVERAGE or n_valid < 4:
        empty.coverage = coverage
        return empty

    bx = xs[boulder_mask]
    by = ys[boulder_mask]
    bz = data.astype(float)[boulder_mask]
    h = bz - _plane_height(plane, bx, by)
    h = np.maximum(h, 0.0)

    # Build local height grid for descriptors (resample onto grid_m)
    # Use native pixel spacing for volume; grid_m for point density.
    pixel_area = abs(src.res[0] * src.res[1])
    volume = float(np.sum(h) * pixel_area)
    max_h = float(np.max(h)) if len(h) else 0.0
    mean_h = float(np.mean(h)) if len(h) else 0.0

    # Height grid in window coords for slope / rugosity
    h_grid = np.full(data.shape, np.nan, dtype=float)
    h_grid[boulder_mask] = h
    res = float(abs(src.res[0]))
    surf_area = _surface_area_from_grid(h_grid, res)
    plan_area = float(geom.area) if geom.area > 0 else 1e-12
    rugosity = float(surf_area / plan_area) if plan_area > 0 else float("nan")

    # Build 3D points; optionally thin to ~grid_m spacing then cap at MAX_POINTS
    pts = np.column_stack([bx - cx, by - cy, h])
    if grid_m > res * 1.1 and len(pts) > 50:
        # Quantize to grid_m bins and keep one point per bin (mean)
        qx = np.round(pts[:, 0] / grid_m)
        qy = np.round(pts[:, 1] / grid_m)
        keys = np.stack([qx, qy], axis=1)
        # unique rows
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        thinned = []
        for i in range(inv.max() + 1):
            sel = pts[inv == i]
            thinned.append(sel.mean(axis=0))
        pts = np.asarray(thinned, dtype=float)

    if len(pts) > MAX_POINTS:
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(len(pts), size=MAX_POINTS, replace=False)
        pts = pts[idx]

    # Compact height grid for descriptors: crop to boulder bbox
    rows_idx = np.where(boulder_mask.any(axis=1))[0]
    cols_idx = np.where(boulder_mask.any(axis=0))[0]
    if len(rows_idx) and len(cols_idx):
        r0, r1 = int(rows_idx[0]), int(rows_idx[-1]) + 1
        c0, c1 = int(cols_idx[0]), int(cols_idx[-1]) + 1
        height_grid = h_grid[r0:r1, c0:c1].copy()
    else:
        height_grid = h_grid

    rec = SurfaceRecord(
        points=pts.astype(float),
        height_grid=height_grid,
        grid_res=res,
        volume=volume,
        max_height=max_h,
        mean_height=mean_h,
        surface_area_3d=surf_area,
        rugosity=rugosity,
        has_surface=True,
        coverage=coverage,
        centroid_xy=(cx, cy),
    )
    rec.descriptors = compute_descriptors(rec, rng=rng)
    return rec


def _hist_intersection(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.sum() <= 0 or b.sum() <= 0:
        return 0.0
    a = a / a.sum()
    b = b / b.sum()
    return float(np.minimum(a, b).sum())


def compute_descriptors(
    rec: SurfaceRecord,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Rotation-invariant surface descriptors."""
    if not rec.has_surface or len(rec.points) == 0:
        return {
            "height_hist": np.zeros(len(HEIGHT_BINS) - 1),
            "slope_hist": np.zeros(len(SLOPE_BINS) - 1),
            "d2_hist": np.zeros(len(D2_BINS) - 1),
            "max_height": float("nan"),
            "volume": float("nan"),
            "rugosity": float("nan"),
        }

    h = rec.points[:, 2]
    height_hist, _ = np.histogram(h, bins=HEIGHT_BINS)
    height_hist = height_hist.astype(float)

    # Slope from height grid
    hg = rec.height_grid
    if min(hg.shape) >= 2 and np.isfinite(hg).sum() > 4:
        filled = np.nan_to_num(hg, nan=0.0)
        gy, gx = np.gradient(filled, rec.grid_res)
        slope_deg = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy)))
        slope_deg = slope_deg[np.isfinite(hg)]
        slope_hist, _ = np.histogram(slope_deg, bins=SLOPE_BINS)
        slope_hist = slope_hist.astype(float)
    else:
        slope_hist = np.zeros(len(SLOPE_BINS) - 1)

    # D2: pairwise 3D distances
    rng = rng or np.random.default_rng(0)
    pts = rec.points
    n = len(pts)
    if n >= 2:
        n_pairs = min(D2_PAIRS, n * (n - 1) // 2)
        i1 = rng.integers(0, n, size=n_pairs)
        i2 = rng.integers(0, n, size=n_pairs)
        same = i1 == i2
        i2[same] = (i2[same] + 1) % n
        d = np.linalg.norm(pts[i1] - pts[i2], axis=1)
        d2_hist, _ = np.histogram(d, bins=D2_BINS)
        d2_hist = d2_hist.astype(float)
    else:
        d2_hist = np.zeros(len(D2_BINS) - 1)

    return {
        "height_hist": height_hist,
        "slope_hist": slope_hist,
        "d2_hist": d2_hist,
        "max_height": rec.max_height,
        "volume": rec.volume,
        "rugosity": rec.rugosity,
    }


def descriptor_similarity(desc_a: dict, desc_b: dict) -> float:
    """Weighted histogram / scalar similarity in [0, 1]."""
    if not desc_a or not desc_b:
        return 0.5

    d2 = _hist_intersection(desc_a.get("d2_hist", []), desc_b.get("d2_hist", []))
    hh = _hist_intersection(desc_a.get("height_hist", []), desc_b.get("height_hist", []))
    sh = _hist_intersection(desc_a.get("slope_hist", []), desc_b.get("slope_hist", []))

    mh_a = desc_a.get("max_height", float("nan"))
    mh_b = desc_b.get("max_height", float("nan"))
    if np.isnan(mh_a) or np.isnan(mh_b) or mh_a <= 0 or mh_b <= 0:
        mh_score = 0.5
    else:
        mh_score = math.exp(-safe_log_ratio(mh_a, mh_b))

    return 0.40 * d2 + 0.30 * hh + 0.15 * sh + 0.15 * mh_score


def _rotation_matrix_yaw(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _pca_yaw(pts: np.ndarray) -> float:
    """Yaw angle (rad) of the XY major principal axis."""
    if len(pts) < 2:
        return 0.0
    xy = pts[:, :2]
    cov = np.cov(xy.T)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        return 0.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    return math.atan2(major[1], major[0])


def _kabsch(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform (R, t) mapping src -> tgt. Both (N, 3)."""
    cs = src.mean(axis=0)
    ct = tgt.mean(axis=0)
    A = src - cs
    B = tgt - ct
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = ct - R @ cs
    return R, t


def _apply_rt(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R @ pts.T).T + t


def _tilt_deg(R: np.ndarray) -> float:
    """Angle between R's z-axis and world z."""
    z = R @ np.array([0.0, 0.0, 1.0])
    cosang = float(np.clip(z[2], -1.0, 1.0))
    return math.degrees(math.acos(cosang))


def _yaw_from_R(R: np.ndarray) -> float:
    """Extract yaw (degrees) from rotation matrix."""
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def _icp_once(
    src: np.ndarray,
    tgt: np.ndarray,
    R0: np.ndarray,
    t0: np.ndarray,
    max_iters: int = ICP_MAX_ITERS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Point-to-point ICP. Returns (R, t, rmse)."""
    R, t = R0.copy(), t0.copy()
    tree = cKDTree(tgt)
    prev = float("inf")
    for _ in range(max_iters):
        transformed = _apply_rt(src, R, t)
        dists, idx = tree.query(transformed, k=1)
        R_new, t_new = _kabsch(src, tgt[idx])
        R, t = R_new, t_new
        rmse = float(np.sqrt(np.mean(dists ** 2)))
        if abs(prev - rmse) < 1e-5:
            break
        prev = rmse
    transformed = _apply_rt(src, R, t)
    dists, _ = tree.query(transformed, k=1)
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    return R, t, rmse


def register_surfaces(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """
    Multi-start yaw ICP between two local height-above-ground point sets.

    Returns icp_rmse_m, inlier_frac, yaw_deg, tilt_deg, icp_score,
    high_tilt (True when tilt > 25°), and translation components.

    High-tilt solutions are **kept** (not rejected) so they can be reviewed
    manually against the orthomosaic and DSM-of-difference; ``high_tilt``
    flags them and ``icp_score`` is softly down-weighted.
    """
    fail = {
        "icp_rmse_m": float("inf"),
        "inlier_frac": 0.0,
        "yaw_deg": float("nan"),
        "tilt_deg": float("nan"),
        "icp_score": 0.0,
        "high_tilt": False,
        "tx": float("nan"),
        "ty": float("nan"),
        "tz": float("nan"),
    }
    if src_pts is None or tgt_pts is None or len(src_pts) < 4 or len(tgt_pts) < 4:
        return fail

    rng = rng or np.random.default_rng(0)

    def _subsample(pts, n):
        if len(pts) <= n:
            return pts
        idx = rng.choice(len(pts), size=n, replace=False)
        return pts[idx]

    src_c = _subsample(src_pts, ICP_COARSE_N)
    tgt_c = _subsample(tgt_pts, ICP_COARSE_N)

    yaw_src = _pca_yaw(src_c)
    yaw_tgt = _pca_yaw(tgt_c)
    # Starts: PCA align, PCA+180, and every 45°
    starts = []
    for d_yaw in (yaw_tgt - yaw_src, yaw_tgt - yaw_src + math.pi):
        starts.append(d_yaw)
    for k in range(8):
        starts.append(k * math.pi / 4.0)

    # Prefer low-tilt solutions when RMSE is comparable; never discard high-tilt.
    best = None  # (R, t, rmse, tilt)
    for yaw in starts:
        R0 = _rotation_matrix_yaw(yaw)
        src_rot = _apply_rt(src_c, R0, np.zeros(3))
        t0 = tgt_c.mean(axis=0) - src_rot.mean(axis=0)
        R, t, rmse = _icp_once(src_c, tgt_c, R0, t0)
        tilt = _tilt_deg(R)
        # Ranking key: soft penalty for high tilt so low-tilt wins ties
        rank = rmse + (0.05 if tilt > ICP_TILT_MAX_DEG else 0.0)
        if best is None or rank < best[4]:
            best = (R, t, rmse, tilt, rank)

    if best is None:
        return fail

    # Refine with all points from best start
    R0, t0, _, _, _ = best
    R, t, rmse = _icp_once(src_pts, tgt_pts, R0, t0)
    tilt = _tilt_deg(R)
    high_tilt = bool(tilt > ICP_TILT_MAX_DEG)

    transformed = _apply_rt(src_pts, R, t)
    tree = cKDTree(tgt_pts)
    d_fwd, _ = tree.query(transformed, k=1)
    tree_s = cKDTree(transformed)
    d_bwd, _ = tree_s.query(tgt_pts, k=1)
    inlier_fwd = float(np.mean(d_fwd <= ICP_INLIER_M))
    inlier_bwd = float(np.mean(d_bwd <= ICP_INLIER_M))
    inlier_frac = 0.5 * (inlier_fwd + inlier_bwd)
    rmse = float(np.sqrt(np.mean(d_fwd ** 2)))

    icp_score = 0.6 * math.exp(-rmse / ICP_RMSE_SCALE) + 0.4 * inlier_frac
    # Soft down-weight (not reject) so Hungarian still prefers upright matches
    # when available, while high-tilt pairs remain reviewable.
    if high_tilt:
        icp_score *= 0.7

    return {
        "icp_rmse_m": rmse,
        "inlier_frac": inlier_frac,
        "yaw_deg": _yaw_from_R(R),
        "tilt_deg": tilt,
        "icp_score": float(icp_score),
        "high_tilt": high_tilt,
        "tx": float(t[0]),
        "ty": float(t[1]),
        "tz": float(t[2]),
    }


def surface_score(icp_result: dict, desc_sim: float) -> float:
    """Combine ICP registration quality with descriptor similarity."""
    icp = float(icp_result.get("icp_score", 0.0))
    if not math.isfinite(icp):
        icp = 0.0
    return 0.65 * icp + 0.35 * float(desc_sim)


def extract_surfaces_for_gdf(
    gdf,
    dsm_path: str | Path,
    ring_m: float = DEFAULT_RING_M,
    grid_m: float = DEFAULT_GRID_M,
    progress: bool = True,
) -> list[SurfaceRecord]:
    """Extract a SurfaceRecord for every geometry in ``gdf``."""
    records: list[SurfaceRecord] = []
    n = len(gdf)
    report_every = max(1, n // 20)
    with rasterio.open(dsm_path) as src:
        for i, geom in enumerate(gdf.geometry):
            if progress and i % report_every == 0:
                print(f"  surface {i}/{n} …", flush=True)
            records.append(extract_surface(src, geom, ring_m=ring_m, grid_m=grid_m))
    return records


def save_surface_cache(path: Path, records: list[SurfaceRecord], fids: list[int]) -> None:
    """Save surface point sets + descriptors keyed by fid to an npz archive."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"fids": np.asarray(fids, dtype=np.int64)}
    for fid, rec in zip(fids, records):
        key = f"fid_{int(fid)}"
        payload[f"{key}_points"] = rec.points
        payload[f"{key}_height_grid"] = rec.height_grid
        payload[f"{key}_meta"] = np.asarray(
            [
                rec.grid_res,
                rec.volume,
                rec.max_height,
                rec.mean_height,
                rec.surface_area_3d,
                rec.rugosity,
                float(rec.has_surface),
                rec.coverage,
                rec.centroid_xy[0],
                rec.centroid_xy[1],
            ],
            dtype=float,
        )
        desc = rec.descriptors or {}
        payload[f"{key}_height_hist"] = np.asarray(desc.get("height_hist", []), dtype=float)
        payload[f"{key}_slope_hist"] = np.asarray(desc.get("slope_hist", []), dtype=float)
        payload[f"{key}_d2_hist"] = np.asarray(desc.get("d2_hist", []), dtype=float)
    np.savez_compressed(path, **payload)


def load_surface_cache(path: Path) -> dict[int, SurfaceRecord]:
    """Load fid -> SurfaceRecord map from npz cache."""
    path = Path(path)
    data = np.load(path, allow_pickle=False)
    fids = data["fids"]
    out: dict[int, SurfaceRecord] = {}
    for fid in fids:
        fid = int(fid)
        key = f"fid_{fid}"
        meta = data[f"{key}_meta"]
        desc = {
            "height_hist": data[f"{key}_height_hist"],
            "slope_hist": data[f"{key}_slope_hist"],
            "d2_hist": data[f"{key}_d2_hist"],
            "max_height": float(meta[2]),
            "volume": float(meta[1]),
            "rugosity": float(meta[5]),
        }
        out[fid] = SurfaceRecord(
            points=data[f"{key}_points"],
            height_grid=data[f"{key}_height_grid"],
            grid_res=float(meta[0]),
            volume=float(meta[1]),
            max_height=float(meta[2]),
            mean_height=float(meta[3]),
            surface_area_3d=float(meta[4]),
            rugosity=float(meta[5]),
            has_surface=bool(meta[6] >= 0.5),
            coverage=float(meta[7]),
            centroid_xy=(float(meta[8]), float(meta[9])),
            descriptors=desc,
        )
    return out

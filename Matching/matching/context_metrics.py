"""Local density context and shape/surface uniqueness for boulder tagging.

Density is inferred from neighbor counts + angular surround (isolated /
deposit edge / dense deposit). Uniqueness combines planform irregularity
(circularity, convexity, turning angles, elongation) with optional DSM
rugosity and a size prior so large L-shapes score higher than round pebbles.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .shape import resample_exterior

DENSITY_ISOLATED = "isolated"
DENSITY_EDGE = "deposit_edge"
DENSITY_DENSE = "deposit_dense"
VALID_DENSITY = {DENSITY_ISOLATED, DENSITY_EDGE, DENSITY_DENSE}

DISTINCT_LOW = "low"
DISTINCT_MED = "medium"
DISTINCT_HIGH = "high"
VALID_DISTINCT = {DISTINCT_LOW, DISTINCT_MED, DISTINCT_HIGH}

FEATURE_YES = "yes"
FEATURE_NO = "no"
FEATURE_UNSURE = "unsure"
VALID_FEATURE = {FEATURE_YES, FEATURE_NO, FEATURE_UNSURE}


def _as_polygon(geom: BaseGeometry) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    if not isinstance(geom, Polygon):
        try:
            geom = geom.convex_hull
        except Exception:
            return None
    return geom if isinstance(geom, Polygon) and not geom.is_empty else None


def _turning_angles_from_pts(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 3:
        return np.zeros(0, dtype=float)
    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    v1 = pts - prev
    v2 = nxt - pts
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    ok = (n1 > 1e-12) & (n2 > 1e-12)
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    ang = np.degrees(np.arctan2(cross, dot))
    return ang[ok]


def turning_angles_deg(geom: BaseGeometry, n: int = 64) -> np.ndarray:
    """Exterior turning angles (degrees) on a resampled ring."""
    return _turning_angles_from_pts(resample_exterior(geom, n=n))


def _vertex_turning_angles_deg(geom: BaseGeometry) -> np.ndarray:
    """Turning angles at original exterior vertices (preserves sharp corners)."""
    poly = _as_polygon(geom)
    if poly is None:
        return np.zeros(0, dtype=float)
    coords = np.asarray(poly.exterior.coords, dtype=float)
    if len(coords) >= 2 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return _turning_angles_from_pts(coords)


def shape_uniqueness_metrics(geom: BaseGeometry, n: int = 64) -> dict[str, float]:
    """Planform irregularity / distinctiveness cues."""
    poly = _as_polygon(geom)
    empty = {
        "area_m2": float("nan"),
        "perimeter_m": float("nan"),
        "circularity": float("nan"),
        "convexity": float("nan"),
        "elongation": float("nan"),
        "hull_perimeter_ratio": float("nan"),
        "turn_abs_mean_deg": float("nan"),
        "turn_abs_p90_deg": float("nan"),
        "turn_sharp_frac": float("nan"),
        "shape_irregularity": float("nan"),
    }
    if poly is None:
        return empty

    area = float(poly.area)
    peri = float(poly.length)
    hull = poly.convex_hull
    hull_area = float(hull.area) if hull is not None and not hull.is_empty else area
    hull_peri = float(hull.length) if hull is not None and not hull.is_empty else peri

    circularity = float(4.0 * math.pi * area / (peri * peri)) if peri > 0 else float("nan")
    convexity = float(area / hull_area) if hull_area > 0 else float("nan")
    hull_peri_ratio = float(peri / hull_peri) if hull_peri > 0 else float("nan")

    # PCA elongation from exterior samples
    pts = resample_exterior(poly, n=n)
    elong = float("nan")
    if len(pts) >= 3:
        cov = np.cov((pts - pts.mean(axis=0)).T)
        if cov.shape == (2, 2) and np.isfinite(cov).all():
            ev = np.linalg.eigvalsh(cov)
            ev = np.clip(ev, 1e-12, None)
            elong = float(math.sqrt(ev.max() / ev.min()))

    turns = turning_angles_deg(poly, n=n)
    vert_turns = _vertex_turning_angles_deg(poly)
    if len(turns):
        abs_t = np.abs(turns)
        turn_mean = float(np.mean(abs_t))
        turn_p90 = float(np.percentile(abs_t, 90))
    else:
        turn_mean = turn_p90 = float("nan")
    # Prefer original vertices for sharp-corner fraction (L / notches)
    sharp_src = np.abs(vert_turns) if len(vert_turns) else (
        np.abs(turns) if len(turns) else np.zeros(0)
    )
    sharp_frac = float(np.mean(sharp_src > 60.0)) if len(sharp_src) else float("nan")

    # Irregularity in [0, ~1+]: low for round/convex, high for jagged/L
    circ_term = 1.0 - (circularity if math.isfinite(circularity) else 0.5)
    conv_term = 1.0 - (convexity if math.isfinite(convexity) else 0.9)
    fringe = max(0.0, (hull_peri_ratio if math.isfinite(hull_peri_ratio) else 1.0) - 1.0)
    elong_term = 0.0
    if math.isfinite(elong):
        elong_term = min(1.0, max(0.0, (elong - 1.0) / 3.0))
    sharp = sharp_frac if math.isfinite(sharp_frac) else 0.0
    irregularity = (
        0.28 * max(0.0, circ_term)
        + 0.22 * max(0.0, conv_term)
        + 0.12 * min(1.0, fringe * 2.0)
        + 0.28 * sharp
        + 0.10 * elong_term
    )

    return {
        "area_m2": area,
        "perimeter_m": peri,
        "circularity": circularity,
        "convexity": convexity,
        "elongation": elong,
        "hull_perimeter_ratio": hull_peri_ratio,
        "turn_abs_mean_deg": turn_mean,
        "turn_abs_p90_deg": turn_p90,
        "turn_sharp_frac": sharp_frac,
        "shape_irregularity": float(irregularity),
    }


def surface_uniqueness_metrics(surface: Any | None) -> dict[str, float]:
    """Optional DSM surface cues (rugosity / height relief)."""
    out = {
        "max_height_m": float("nan"),
        "rugosity": float("nan"),
        "surface_relief": float("nan"),
    }
    if surface is None:
        return out
    mh = getattr(surface, "max_height", None)
    rug = getattr(surface, "rugosity", None)
    if mh is None and isinstance(surface, dict):
        mh = surface.get("max_height")
        rug = surface.get("rugosity")
    try:
        mh_f = float(mh) if mh is not None else float("nan")
    except (TypeError, ValueError):
        mh_f = float("nan")
    try:
        rug_f = float(rug) if rug is not None else float("nan")
    except (TypeError, ValueError):
        rug_f = float("nan")
    # Soft [0,1] relief: rugosity above 1 and height
    relief = 0.0
    if math.isfinite(rug_f):
        relief += 0.6 * min(1.0, max(0.0, (rug_f - 1.0) / 0.25))
    if math.isfinite(mh_f):
        relief += 0.4 * min(1.0, max(0.0, mh_f / 1.5))
    out["max_height_m"] = mh_f
    out["rugosity"] = rug_f
    out["surface_relief"] = float(relief)
    return out


def uniqueness_score(
    shape_m: dict[str, float],
    surf_m: dict[str, float] | None = None,
    ref_area_m2: float = 2.0,
) -> float:
    """
    Combined uniqueness in roughly [0, 1+].

    Size prior: larger rocks are easier to call distinctive
    (``log1p(area/ref)`` soft weight).
    """
    irreg = shape_m.get("shape_irregularity", float("nan"))
    if not math.isfinite(irreg):
        irreg = 0.0
    area = shape_m.get("area_m2", float("nan"))
    size_w = 1.0
    if math.isfinite(area) and area > 0:
        size_w = 0.55 + 0.45 * min(1.5, math.log1p(area / max(ref_area_m2, 1e-6)) / math.log1p(8.0))
    relief = 0.0
    if surf_m is not None:
        r = surf_m.get("surface_relief", float("nan"))
        if math.isfinite(r):
            relief = float(r)
    # Scale so typical field boulders land ~0.05–0.35 (see july14 matched pool).
    raw = (0.75 * irreg + 0.25 * relief) * size_w
    return float(raw)


def suggest_distinct(score: float) -> str:
    # Calibrated on july14 Class=0 matched pool (p90≈0.14, p95≈0.16, max≈0.26).
    if score >= 0.15:
        return DISTINCT_HIGH
    if score >= 0.10:
        return DISTINCT_MED
    return DISTINCT_LOW


def suggest_feature_face(shape_m: dict[str, float], score: float) -> str:
    """Heuristic: sharp corners + high uniqueness → likely a distinctive face."""
    sharp = shape_m.get("turn_sharp_frac", float("nan"))
    elong = shape_m.get("elongation", float("nan"))
    if math.isfinite(sharp) and sharp >= 0.20 and score >= 0.12:
        return FEATURE_YES
    if math.isfinite(elong) and elong >= 2.2 and score >= 0.12:
        return FEATURE_YES
    if score < 0.08:
        return FEATURE_NO
    return FEATURE_UNSURE


def neighbor_context(
    centroids: np.ndarray,
    areas: np.ndarray | None = None,
    near_m: float = 3.0,
    mid_m: float = 6.0,
    far_m: float = 12.0,
) -> list[dict[str, float]]:
    """Per-boulder neighbor counts and angular surround fraction."""
    n = len(centroids)
    out: list[dict[str, float]] = []
    if n == 0:
        return out
    tree = cKDTree(centroids)
    for i in range(n):
        # Exclude self with a tiny inner radius
        idxs = tree.query_ball_point(centroids[i], far_m)
        idxs = [j for j in idxs if j != i]
        d_near = d_mid = d_far = 0
        angs = []
        cx, cy = centroids[i]
        for j in idxs:
            dx = centroids[j, 0] - cx
            dy = centroids[j, 1] - cy
            dist = math.hypot(dx, dy)
            if dist <= near_m:
                d_near += 1
            if dist <= mid_m:
                d_mid += 1
            if dist <= far_m:
                d_far += 1
            if dist <= mid_m and dist > 1e-6:
                angs.append(math.atan2(dy, dx))
        nn_dist = float("nan")
        if idxs:
            dists, _ = tree.query(centroids[i], k=min(2, n))
            if np.ndim(dists) == 0:
                nn_dist = float(dists) if n == 1 else float("nan")
            else:
                # k=2 → [self≈0, neighbor]
                nn_dist = float(dists[1]) if len(dists) > 1 else float(dists[0])

        surround = 0.0
        if len(angs) >= 2:
            # Fraction of the circle covered by neighbor azimuths (gap-based)
            a = np.sort(np.asarray(angs, dtype=float))
            # Duplicate with +2π to measure circular gaps
            a2 = np.concatenate([a, a[:1] + 2 * math.pi])
            gaps = np.diff(a2)
            max_gap = float(gaps.max()) if len(gaps) else 2 * math.pi
            surround = float(1.0 - max_gap / (2 * math.pi))
        elif len(angs) == 1:
            surround = 0.15

        # Local area density proxy: neighbors / π r²
        dens_mid = d_mid / (math.pi * mid_m * mid_m)
        out.append(
            {
                "n_near": float(d_near),
                "n_mid": float(d_mid),
                "n_far": float(d_far),
                "nn_dist_m": nn_dist,
                "surround_frac": surround,
                "density_mid": float(dens_mid),
                "own_area_m2": float(areas[i]) if areas is not None else float("nan"),
            }
        )
    return out


def classify_density(stats: dict[str, float]) -> str:
    """Map neighbor stats → isolated / deposit_edge / deposit_dense."""
    n_near = stats.get("n_near", 0.0) or 0.0
    n_mid = stats.get("n_mid", 0.0) or 0.0
    nn = stats.get("nn_dist_m", float("nan"))
    surround = stats.get("surround_frac", 0.0) or 0.0

    isolated = (n_mid <= 1 and (not math.isfinite(nn) or nn > 4.0)) or (
        n_near == 0 and n_mid <= 1 and (not math.isfinite(nn) or nn > 3.0)
    )
    if isolated:
        return DENSITY_ISOLATED

    # Dense: many neighbors and surrounded
    if n_mid >= 5 or (n_near >= 3 and surround >= 0.55) or (n_mid >= 4 and surround >= 0.45):
        return DENSITY_DENSE

    # Edge: some neighbors but open on one side
    if n_mid >= 2 and surround < 0.40:
        return DENSITY_EDGE
    if n_near >= 1 and surround < 0.35:
        return DENSITY_EDGE

    # Moderate clump without clear surround → edge of deposit
    if n_mid >= 2:
        return DENSITY_EDGE
    return DENSITY_ISOLATED


def attach_context_metrics(
    gdf,
    surfaces: dict[int, Any] | None = None,
    fid_col: str = "source_fid",
    near_m: float = 3.0,
    mid_m: float = 6.0,
    far_m: float = 12.0,
):
    """
    Return a copy of ``gdf`` with density/uniqueness columns and auto tags.

    ``surfaces`` is optional ``{source_fid: SurfaceRecord|dict}``.
    """
    gdf = gdf.copy()
    n = len(gdf)
    if n == 0:
        return gdf

    centroids = np.column_stack(
        [gdf.geometry.centroid.x.to_numpy(), gdf.geometry.centroid.y.to_numpy()]
    )
    areas = gdf.geometry.area.to_numpy(dtype=float)
    neigh = neighbor_context(centroids, areas=areas, near_m=near_m, mid_m=mid_m, far_m=far_m)

    rows = []
    for i, (_, row) in enumerate(gdf.iterrows()):
        shape_m = shape_uniqueness_metrics(row.geometry)
        surf = None
        if surfaces is not None and fid_col in gdf.columns:
            try:
                fid = int(row[fid_col])
                surf = surfaces.get(fid)
            except (TypeError, ValueError):
                surf = None
        surf_m = surface_uniqueness_metrics(surf)
        score = uniqueness_score(shape_m, surf_m)
        dens_stats = neigh[i]
        auto_density = classify_density(dens_stats)
        auto_distinct = suggest_distinct(score)
        auto_feature = suggest_feature_face(shape_m, score)
        rows.append(
            {
                **{f"ctx_{k}": v for k, v in dens_stats.items()},
                **{f"ctx_{k}": v for k, v in shape_m.items()},
                **{f"ctx_{k}": v for k, v in surf_m.items()},
                "ctx_uniqueness": score,
                "auto_density": auto_density,
                "auto_distinct": auto_distinct,
                "auto_feature_face": auto_feature,
            }
        )

    extra = pd.DataFrame(rows, index=gdf.index)
    # Avoid overwriting if re-run
    for c in extra.columns:
        gdf[c] = extra[c]
    return gdf


def metrics_summary(gdf) -> dict[str, Any]:
    """Quick counts of auto tags for logging."""
    out: dict[str, Any] = {"n": len(gdf)}
    for col in ("auto_density", "auto_distinct", "auto_feature_face"):
        if col in gdf.columns:
            out[col] = gdf[col].value_counts().to_dict()
    if "ctx_uniqueness" in gdf.columns:
        s = gdf["ctx_uniqueness"].dropna()
        if len(s):
            out["uniqueness"] = {
                "median": float(s.median()),
                "p25": float(s.quantile(0.25)),
                "p75": float(s.quantile(0.75)),
            }
    return out

"""Interactive labeling UI for building a matcher evaluation dataset.

Flip through matches (same layout as ``visualize.run_gui``), label each
with a coarse class (confirmed / not_match / unsure) plus an optional
``reason`` code, and append records to a JSON file.

Each record stores centroids, bbox, WKT polygons, matcher score, and GPKG
``before_fid`` / ``after_fid`` when matching manual annotations (GT↔GT).
For detection matches, optional intersect checks vs july14 GPKGs are also stored.

Example (manual GT↔GT run):
  python -m matching.evaluate_matches \\
    --outdir ../../segmentation/manual_match_2024_2025 \\
    --gt-gt

Then export confirmed pairs:
  python -m matching.export_verified \\
    --outdir ../../segmentation/manual_match_2024_2025

Keys:
  n / →     next match
  p / ←     previous match
  y         confirmed — same rock (clean outlines)
  3         confirmed — same rock, but outlines differ / split / shadow cut
  x         not_match — different rock (generic)
  1         not_match — local twin still in 2025 at the 2024 site
  2         not_match — local twin still in 2024 at the 2025 site
  8         not_match — local twins in BOTH years (each rock still at its site)
  ? / u     unsure — could be a match, can't confirm (meaningful size)
  4         unsure — too small / don't care
  5         unsure — likely not a match
  6         unsure — dense clutter / can't see well
  7         unsure — possible flip
  backspace clear label for current match
  o         toggle overview zoom
  h         toggle DSM hillshade (vs orthomosaic)
  j         jump to next unlabeled
  c         print QGIS-friendly extent / centroids to terminal
  s / Ctrl+s save JSON (+ companion GeoJSON for QGIS)
  q         save and quit
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from .visualize import (
    COLORS,
    _draw_displacement_vector,
    _match_pair_geoms,
    load_inputs,
    load_results,
    plot_match_detail,
    plot_overview,
)

LABEL_CONFIRMED = "confirmed_match"
LABEL_NOT = "not_match"
LABEL_UNSURE = "unsure"
VALID_LABELS = {LABEL_CONFIRMED, LABEL_NOT, LABEL_UNSURE}

# Fine-grained reasons. Coarse ``label`` stays confirmed/not/unsure for
# benchmark + export compatibility; ``reason`` distinguishes why.
REASON_SAME_ROCK = "same_rock"
REASON_SEG_MISMATCH = "seg_mismatch"  # same rock; year outlines differ
REASON_DIFFERENT_ROCK = "different_rock"
REASON_LOCAL_TWIN_2025 = "local_twin_2025"  # 2024 site still occupied in 2025
REASON_LOCAL_TWIN_2024 = "local_twin_2024"  # 2025 rock still visible in 2024
REASON_LOCAL_TWIN_BOTH = "local_twin_both"  # both rocks look stationary locally
REASON_AMBIGUOUS = "ambiguous"  # could be match; meaningful size
REASON_TOO_SMALL = "too_small"
REASON_LIKELY_NOT = "likely_not"
REASON_CLUTTER = "clutter"
REASON_POSSIBLE_FLIP = "possible_flip"

REASON_META: dict[str, dict] = {
    REASON_SAME_ROCK: {
        "label": LABEL_CONFIRMED,
        "short": "same rock",
        "key": "y",
    },
    REASON_SEG_MISMATCH: {
        "label": LABEL_CONFIRMED,
        "short": "same rock; outlines differ / split / shadow cut",
        "key": "3",
    },
    REASON_DIFFERENT_ROCK: {
        "label": LABEL_NOT,
        "short": "different rock",
        "key": "x",
    },
    REASON_LOCAL_TWIN_2025: {
        "label": LABEL_NOT,
        "short": "local twin in 2025 (old site still occupied)",
        "key": "1",
    },
    REASON_LOCAL_TWIN_2024: {
        "label": LABEL_NOT,
        "short": "local twin in 2024 (2025 rock seen in 2024)",
        "key": "2",
    },
    REASON_LOCAL_TWIN_BOTH: {
        "label": LABEL_NOT,
        "short": "local twins in both years (each rock still at its site)",
        "key": "8",
    },
    REASON_AMBIGUOUS: {
        "label": LABEL_UNSURE,
        "short": "could be match; can't confirm",
        "key": "?",
    },
    REASON_TOO_SMALL: {
        "label": LABEL_UNSURE,
        "short": "too small / don't care",
        "key": "4",
    },
    REASON_LIKELY_NOT: {
        "label": LABEL_UNSURE,
        "short": "likely not a match",
        "key": "5",
    },
    REASON_CLUTTER: {
        "label": LABEL_UNSURE,
        "short": "dense clutter / can't see",
        "key": "6",
    },
    REASON_POSSIBLE_FLIP: {
        "label": LABEL_UNSURE,
        "short": "possible flip",
        "key": "7",
    },
}

VALID_REASONS = set(REASON_META)

# Default reason when only a coarse label is set (legacy / simple keys)
DEFAULT_REASON = {
    LABEL_CONFIRMED: REASON_SAME_ROCK,
    LABEL_NOT: REASON_DIFFERENT_ROCK,
    LABEL_UNSURE: REASON_AMBIGUOUS,
}

LABEL_COLORS = {
    LABEL_CONFIRMED: "#2ecc71",
    LABEL_NOT: "#e74c3c",
    LABEL_UNSURE: "#f1c40f",
}

REASON_COLORS = {
    REASON_SAME_ROCK: "#2ecc71",
    REASON_SEG_MISMATCH: "#1abc9c",  # confirmed, but outline quality note
    REASON_DIFFERENT_ROCK: "#e74c3c",
    REASON_LOCAL_TWIN_2025: "#c0392b",
    REASON_LOCAL_TWIN_2024: "#e67e22",
    REASON_LOCAL_TWIN_BOTH: "#a04000",
    REASON_AMBIGUOUS: "#f1c40f",
    REASON_TOO_SMALL: "#bdc3c7",
    REASON_LIKELY_NOT: "#d35400",
    REASON_CLUTTER: "#8e44ad",
    REASON_POSSIBLE_FLIP: "#2980b9",
}


def normalize_reason(label: str | None, reason: str | None) -> str | None:
    """Return a valid reason for ``label``, filling defaults for legacy records."""
    if label not in VALID_LABELS:
        return None
    if reason in VALID_REASONS and REASON_META[reason]["label"] == label:
        return reason
    return DEFAULT_REASON[label]


def label_help_text() -> str:
    lines = ["Label keys:"]
    for reason, meta in REASON_META.items():
        lines.append(f"  {meta['key']:3s}  {meta['label']:16s}  {reason:20s}  {meta['short']}")
    return "\n".join(lines)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_manual_annotations(path: Path, target_crs: str = "EPSG:25829") -> gpd.GeoDataFrame:
    """Load a GPKG/GeoJSON, keep GeoPackage ``fid`` when present, reproject."""
    if not path.exists():
        raise FileNotFoundError(path)

    # Prefer pyogrio so GPKG fid is preserved as the index.
    try:
        gdf = gpd.read_file(path, engine="pyogrio", fid_as_index=True)
        gdf = gdf.reset_index()
        if "fid" in gdf.columns:
            gdf = gdf.rename(columns={"fid": "ann_fid"})
        elif "ann_fid" not in gdf.columns:
            gdf["ann_fid"] = np.arange(1, len(gdf) + 1)
    except Exception:
        gdf = gpd.read_file(path)
        gdf = gdf.copy()
        gdf["ann_fid"] = np.arange(1, len(gdf) + 1)

    if gdf.crs is None:
        gdf = gdf.set_crs(target_crs)
    elif str(gdf.crs) != target_crs:
        gdf = gdf.to_crs(target_crs)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.map(
        lambda g: make_valid(g) if g is not None and not g.is_valid else g
    )
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
    gdf["ann_fid"] = gdf["ann_fid"].astype(int)
    return gdf


def _iou(a, b) -> float:
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    union = a.union(b).area
    return float(inter / union) if union > 0 else 0.0


def annotation_hits(
    geom,
    ann_gdf: gpd.GeoDataFrame,
    min_iou: float = 0.05,
) -> dict:
    """Return intersect flag + overlapping annotation fids / best IoU."""
    empty = {
        "intersects": False,
        "fids": [],
        "best_iou": 0.0,
        "best_fid": None,
    }
    if geom is None or geom.is_empty or ann_gdf is None or ann_gdf.empty:
        return empty

    try:
        cand = ann_gdf[ann_gdf.intersects(geom)]
    except Exception:
        return empty

    if cand.empty:
        return empty

    hits = []
    best_iou = 0.0
    best_fid = None
    for _, row in cand.iterrows():
        iou = _iou(geom, row.geometry)
        fid = int(row["ann_fid"]) if "ann_fid" in row.index and row["ann_fid"] is not None else None
        if iou >= min_iou or geom.intersects(row.geometry):
            if fid is not None and iou >= min_iou:
                hits.append({"fid": fid, "iou": round(iou, 4)})
            if iou > best_iou:
                best_iou = iou
                best_fid = fid

    # Always mark intersects if any spatial intersect, even with low IoU
    intersects = True
    # Prefer fids that meet min_iou; if none, still list any intersecting fid
    if not hits:
        for _, row in cand.iterrows():
            fid = int(row["ann_fid"]) if "ann_fid" in row.index and row["ann_fid"] is not None else None
            if fid is not None:
                hits.append({"fid": fid, "iou": round(_iou(geom, row.geometry), 4)})

    hits = sorted(hits, key=lambda h: h["iou"], reverse=True)
    return {
        "intersects": intersects,
        "fids": [h["fid"] for h in hits],
        "fid_ious": hits,
        "best_iou": round(best_iou, 4),
        "best_fid": best_fid,
    }


def match_key(before_id, after_id) -> str:
    return f"b{int(before_id)}_a{int(after_id)}"


def geom_record(geom, crs: str = "EPSG:25829") -> dict | None:
    if geom is None or geom.is_empty:
        return None
    c = geom.centroid
    minx, miny, maxx, maxy = geom.bounds
    return {
        "centroid_x": float(c.x),
        "centroid_y": float(c.y),
        "bbox": [float(minx), float(miny), float(maxx), float(maxy)],
        "area_m2": float(geom.area),
        "wkt": geom.wkt,
        "geojson": mapping(geom),
        "crs": crs,
    }


def qgis_extent_string(bounds, pad_m: float = 5.0) -> str:
    minx, miny, maxx, maxy = bounds
    return (
        f"{minx - pad_m:.3f},{miny - pad_m:.3f},"
        f"{maxx + pad_m:.3f},{maxy + pad_m:.3f} [EPSG:25829]"
    )


def build_pair_record(
    match_row,
    before_geom,
    after_geom,
    ann24: gpd.GeoDataFrame | None,
    ann25: gpd.GeoDataFrame | None,
    label: str | None,
    note: str = "",
    min_iou: float = 0.05,
    reason: str | None = None,
) -> dict:
    before_id = int(match_row["before_id"])
    after_id = int(match_row["after_id"])
    key = match_key(before_id, after_id)

    before_rec = geom_record(before_geom)
    after_rec = geom_record(after_geom)

    geoms = [g for g in (before_geom, after_geom) if g is not None]
    if geoms:
        union = unary_union(geoms)
        bbox = list(union.bounds)
    else:
        bbox = [np.nan, np.nan, np.nan, np.nan]

    hit24 = (
        annotation_hits(before_geom, ann24, min_iou=min_iou)
        if ann24 is not None
        else {
            "intersects": None,
            "fids": [],
            "best_iou": None,
            "best_fid": None,
            "fid_ious": [],
        }
    )
    hit25 = (
        annotation_hits(after_geom, ann25, min_iou=min_iou)
        if ann25 is not None
        else {
            "intersects": None,
            "fids": [],
            "best_iou": None,
            "best_fid": None,
            "fid_ious": [],
        }
    )

    before_fid = match_row.get("before_fid")
    after_fid = match_row.get("after_fid")
    # Fallback: when matching manual GPKGs themselves, best ann fid is identity.
    if before_fid is None and hit24.get("best_fid") is not None:
        before_fid = hit24.get("best_fid")
    if after_fid is None and hit25.get("best_fid") is not None:
        after_fid = hit25.get("best_fid")

    reason = normalize_reason(label, reason) if label else None

    return {
        "label_id": key,
        "before_id": before_id,
        "after_id": after_id,
        "before_fid": int(before_fid) if before_fid is not None else None,
        "after_fid": int(after_fid) if after_fid is not None else None,
        "label": label,
        "reason": reason,
        "note": note,
        "labeled_at": _utc_now() if label else None,
        "match_score": float(match_row.get("match_score", np.nan)),
        "distance_m": float(match_row.get("distance_m", np.nan)),
        "dx": float(match_row.get("dx", np.nan)) if match_row.get("dx") is not None else None,
        "dy": float(match_row.get("dy", np.nan)) if match_row.get("dy") is not None else None,
        "before_area": float(match_row.get("before_area", np.nan))
        if match_row.get("before_area") is not None
        else None,
        "after_area": float(match_row.get("after_area", np.nan))
        if match_row.get("after_area") is not None
        else None,
        "before_volume": _maybe_float(match_row.get("before_volume")),
        "after_volume": _maybe_float(match_row.get("after_volume")),
        "surface_score": _maybe_float(match_row.get("surface_score")),
        "icp_rmse_m": _maybe_float(match_row.get("icp_rmse_m")),
        "inlier_frac": _maybe_float(match_row.get("inlier_frac")),
        "yaw_deg": _maybe_float(match_row.get("yaw_deg")),
        "tilt_deg": _maybe_float(match_row.get("tilt_deg")),
        "high_tilt": bool(match_row.get("high_tilt", False))
        if match_row.get("high_tilt") is not None
        else False,
        "descriptor_sim": _maybe_float(match_row.get("descriptor_sim")),
        "footprint_score": _maybe_float(match_row.get("footprint_score")),
        "used_3d": bool(match_row.get("used_3d", False))
        if match_row.get("used_3d") is not None
        else False,
        "before_max_height": _maybe_float(match_row.get("before_max_height")),
        "after_max_height": _maybe_float(match_row.get("after_max_height")),
        "before": before_rec,
        "after": after_rec,
        "pair_bbox": bbox,
        "qgis_extent": qgis_extent_string(bbox) if geoms else None,
        "manual_ann_24": {
            "intersects": hit24["intersects"],
            "fids": hit24.get("fids", []),
            "best_fid": hit24.get("best_fid"),
            "best_iou": hit24.get("best_iou"),
            "note": (
                "fid values come from GeoPackage and stay stable when appending "
                "features; they can change if features are deleted/recreated. "
                "For GT↔GT matching, before_fid/after_fid on the record are authoritative."
            ),
        },
        "manual_ann_25": {
            "intersects": hit25["intersects"],
            "fids": hit25.get("fids", []),
            "best_fid": hit25.get("best_fid"),
            "best_iou": hit25.get("best_iou"),
        },
    }


def _maybe_float(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if np.isnan(f):
        return None
    return f


def load_labels_db(path: Path) -> dict:
    if path.exists():
        data = json.loads(path.read_text())
        if "labels" not in data:
            data["labels"] = {}
        # Support list or dict form
        if isinstance(data["labels"], list):
            data["labels"] = {r["label_id"]: r for r in data["labels"] if "label_id" in r}
        return data
    return {
        "schema_version": 2,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "description": (
            "Human labels for boulder matcher evaluation. "
            "Coarse label: confirmed_match / not_match / unsure. "
            "Optional reason codes: local_twin_2025, local_twin_2024, "
            "local_twin_both, too_small, ambiguous, likely_not, clutter, "
            "possible_flip, seg_mismatch, different_rock, same_rock."
        ),
        "labels": {},
    }


def save_labels_db(db: dict, path: Path, also_geojson: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = deepcopy(db)
    db["updated_at"] = _utc_now()
    db["schema_version"] = max(int(db.get("schema_version") or 1), 2)
    # Persist labels as a sorted list for readability / diffs
    labels_dict = db.get("labels", {})
    if isinstance(labels_dict, dict):
        # Normalize legacy records missing reason
        for rec in labels_dict.values():
            if rec.get("label") in VALID_LABELS:
                rec["reason"] = normalize_reason(rec.get("label"), rec.get("reason"))
        db["labels"] = [labels_dict[k] for k in sorted(labels_dict.keys())]
        db["n_labels"] = len(db["labels"])
        db["counts"] = {
            LABEL_CONFIRMED: sum(1 for r in db["labels"] if r.get("label") == LABEL_CONFIRMED),
            LABEL_NOT: sum(1 for r in db["labels"] if r.get("label") == LABEL_NOT),
            LABEL_UNSURE: sum(1 for r in db["labels"] if r.get("label") == LABEL_UNSURE),
        }
        reason_counts: dict[str, int] = {}
        for r in db["labels"]:
            reason = r.get("reason") or "none"
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        db["reason_counts"] = dict(sorted(reason_counts.items()))

    path.write_text(json.dumps(db, indent=2))
    print(f"Saved {path}  ({db.get('n_labels', 0)} labels  {db.get('counts')})")
    if db.get("reason_counts"):
        print(f"  reasons: {db['reason_counts']}")

    if also_geojson:
        _export_qgis_geojson(db, path.with_suffix(".geojson"))


def _export_qgis_geojson(db: dict, path: Path) -> None:
    """Write labeled pairs as after-centroid points + properties for QGIS."""
    features = []
    labels = db.get("labels", [])
    if isinstance(labels, dict):
        labels = list(labels.values())
    for rec in labels:
        after = rec.get("after") or {}
        before = rec.get("before") or {}
        cx = after.get("centroid_x")
        cy = after.get("centroid_y")
        if cx is None or cy is None:
            cx = before.get("centroid_x")
            cy = before.get("centroid_y")
        if cx is None or cy is None:
            continue
        props = {
            "label_id": rec.get("label_id"),
            "label": rec.get("label"),
            "reason": rec.get("reason"),
            "before_id": rec.get("before_id"),
            "after_id": rec.get("after_id"),
            "before_fid": rec.get("before_fid"),
            "after_fid": rec.get("after_fid"),
            "match_score": rec.get("match_score"),
            "distance_m": rec.get("distance_m"),
            "before_cx": before.get("centroid_x"),
            "before_cy": before.get("centroid_y"),
            "after_cx": after.get("centroid_x"),
            "after_cy": after.get("centroid_y"),
            "qgis_extent": rec.get("qgis_extent"),
            "intersects_manual_24": (rec.get("manual_ann_24") or {}).get("intersects"),
            "intersects_manual_25": (rec.get("manual_ann_25") or {}).get("intersects"),
            "manual_24_fids": ",".join(
                str(f) for f in (rec.get("manual_ann_24") or {}).get("fids", [])
            ),
            "manual_25_fids": ",".join(
                str(f) for f in (rec.get("manual_ann_25") or {}).get("fids", [])
            ),
            "labeled_at": rec.get("labeled_at"),
        }
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Point", "coordinates": [cx, cy]},
            }
        )

    fc = {
        "type": "FeatureCollection",
        "name": "match_eval_labels",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25829"}},
        "features": features,
    }
    path.write_text(json.dumps(fc, indent=2))
    print(f"Wrote QGIS layer {path}")


def _ensure_ids(gdf: gpd.GeoDataFrame | None, col: str) -> gpd.GeoDataFrame | None:
    if gdf is None:
        return None
    if col not in gdf.columns:
        gdf = gdf.copy()
        gdf[col] = gdf.index
    return gdf


def seed_labels_from_files(
    seed_paths: list[Path],
    matches: gpd.GeoDataFrame,
) -> dict[str, dict]:
    """
    Prefill labels from earlier match_labels.json files keyed by
    (before_fid, after_fid). Returns label_id -> record fragments with
    ``seeded_from`` set.
    """
    # Build fid-pair → label_id for current matches
    fid_to_key: dict[tuple[int, int], str] = {}
    for _, row in matches.iterrows():
        bf = row.get("before_fid")
        af = row.get("after_fid")
        if bf is None or af is None or (isinstance(bf, float) and np.isnan(bf)):
            continue
        try:
            fid_to_key[(int(bf), int(af))] = match_key(row["before_id"], row["after_id"])
        except (TypeError, ValueError):
            continue

    seeded: dict[str, dict] = {}
    for path in seed_paths:
        path = Path(path)
        if not path.exists():
            print(f"Warning: seed labels not found: {path}")
            continue
        db = load_labels_db(path)
        src_labels = db.get("labels", {})
        if isinstance(src_labels, list):
            src_labels = {r["label_id"]: r for r in src_labels if "label_id" in r}
        n = 0
        for rec in src_labels.values():
            lab = rec.get("label")
            if lab not in VALID_LABELS:
                continue
            bf, af = rec.get("before_fid"), rec.get("after_fid")
            if bf is None or af is None:
                continue
            try:
                pair = (int(bf), int(af))
            except (TypeError, ValueError):
                continue
            key = fid_to_key.get(pair)
            if key is None:
                continue
            if key in seeded:
                continue  # first seed wins
            seeded[key] = {
                "label": lab,
                "reason": normalize_reason(lab, rec.get("reason")),
                "note": rec.get("note", ""),
                "labeled_at": rec.get("labeled_at"),
                "seeded_from": str(path.resolve()),
            }
            n += 1
        print(f"Seeded {n} labels from {path}")
    return seeded


def run_eval_gui(
    results: dict[str, gpd.GeoDataFrame],
    before: gpd.GeoDataFrame | None,
    after: gpd.GeoDataFrame | None,
    labels_path: Path,
    ann24: gpd.GeoDataFrame | None = None,
    ann25: gpd.GeoDataFrame | None = None,
    before_raster: Path | None = None,
    after_raster: Path | None = None,
    before_dsm: Path | None = None,
    after_dsm: Path | None = None,
    pair_tiles: list[tuple[str, str]] | None = None,
    pad_m: float = 8.0,
    overview_pad_m: float = 25.0,
    meta: dict | None = None,
    min_iou: float = 0.05,
    seed_paths: list[Path] | None = None,
):
    matches = results["matches"].sort_values("match_score", ascending=False).reset_index(drop=True)
    if matches.empty:
        raise SystemExit("No matches to evaluate.")

    before = _ensure_ids(before, "before_id")
    after = _ensure_ids(after, "after_id")

    db = load_labels_db(labels_path)
    if meta:
        db.update({k: v for k, v in meta.items() if v is not None})
    labels: dict = db.setdefault("labels", {})
    if isinstance(labels, list):
        labels = {r["label_id"]: r for r in labels}
        db["labels"] = labels

    # Prefill from prior label DBs when current labels are empty for that pair
    seeded = seed_labels_from_files(seed_paths or [], matches) if seed_paths else {}

    # Precompute annotation hits for status display speed
    cache: dict[str, dict] = {}

    def _record_for(row, label=None, note="", seeded_from=None, reason=None):
        before_geom, after_geom = _match_pair_geoms(row, before, after)
        rec = build_pair_record(
            row,
            before_geom,
            after_geom,
            ann24,
            ann25,
            label=label,
            note=note,
            min_iou=min_iou,
            reason=reason,
        )
        if seeded_from:
            rec["seeded_from"] = seeded_from
        return rec

    for _, row in matches.iterrows():
        key = match_key(row["before_id"], row["after_id"])
        if key not in cache:
            existing = labels.get(key)
            seed = seeded.get(key)
            if existing and existing.get("label"):
                lab = existing.get("label")
                note = existing.get("note", "")
                reason = existing.get("reason")
                cache[key] = _record_for(row, label=lab, note=note, reason=reason)
                if existing.get("labeled_at"):
                    cache[key]["labeled_at"] = existing["labeled_at"]
                if existing.get("seeded_from"):
                    cache[key]["seeded_from"] = existing["seeded_from"]
                labels[key] = cache[key]
            elif seed:
                cache[key] = _record_for(
                    row,
                    label=seed["label"],
                    note=seed.get("note", ""),
                    reason=seed.get("reason"),
                    seeded_from=seed.get("seeded_from"),
                )
                if seed.get("labeled_at"):
                    cache[key]["labeled_at"] = seed["labeled_at"]
                labels[key] = cache[key]
            else:
                cache[key] = _record_for(row)

    state = {"idx": 0, "overview_zoomed": True, "dirty": False, "hillshade": False}

    # Leave a tall bottom band for the status strip so it never covers plot
    # titles / x-labels (that was clipping text under the 2025 panel).
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(
        1,
        3,
        left=0.04,
        right=0.99,
        top=0.96,
        bottom=0.30,
        wspace=0.22,
    )
    ax_overview = fig.add_subplot(gs[0, 0])
    ax_before = fig.add_subplot(gs[0, 1])
    ax_after = fig.add_subplot(gs[0, 2])
    detail_axes = [ax_before, ax_after]
    fig.canvas.manager.set_window_title("Matcher evaluation — label matches")

    status_ax = fig.add_axes([0.03, 0.02, 0.94, 0.25])
    status_ax.set_facecolor("#f0f0f0")
    status_ax.set_xticks([])
    status_ax.set_yticks([])
    for spine in status_ax.spines.values():
        spine.set_visible(False)
    status_text = status_ax.text(
        0.01,
        0.98,
        "",
        va="top",
        ha="left",
        family="monospace",
        fontsize=8,
        linespacing=1.35,
        transform=status_ax.transAxes,
        clip_on=True,
    )

    def _full_extent():
        geoms = []
        for key in ("matches", "appeared", "disappeared", "vectors"):
            gdf = results.get(key)
            if gdf is not None and not gdf.empty:
                geoms.extend(list(gdf.geometry))
        if not geoms:
            return None
        minx = min(g.bounds[0] for g in geoms)
        miny = min(g.bounds[1] for g in geoms)
        maxx = max(g.bounds[2] for g in geoms)
        maxy = max(g.bounds[3] for g in geoms)
        pad = max(5.0, 0.05 * max(maxx - minx, maxy - miny))
        return (minx - pad, miny - pad, maxx + pad, maxy + pad)

    full_extent = _full_extent()

    def _current_row():
        return matches.iloc[state["idx"]]

    def _current_key():
        row = _current_row()
        return match_key(row["before_id"], row["after_id"])

    def _fmt_qty(v, unit: str) -> str:
        if v is None:
            return "n/a"
        try:
            f = float(v)
        except (TypeError, ValueError):
            return "n/a"
        if np.isnan(f):
            return "n/a"
        return f"{f:.2f} {unit}"

    def _status_lines(row, rec) -> str:
        lab = rec.get("label") or "UNLABELED"
        reason = rec.get("reason")
        reason_bit = f"/{reason}" if reason else ""
        n_done = sum(1 for r in labels.values() if r.get("label") in VALID_LABELS)
        m24 = rec.get("manual_ann_24") or {}
        m25 = rec.get("manual_ann_25") or {}
        b = rec.get("before") or {}
        a = rec.get("after") or {}
        f24 = ",".join(str(f) for f in m24.get("fids", [])[:6]) or "-"
        f25 = ",".join(str(f) for f in m25.get("fids", [])[:6]) or "-"
        v24 = rec.get("before_volume", row.get("before_volume"))
        v25 = rec.get("after_volume", row.get("after_volume"))
        a24 = rec.get("before_area", row.get("before_area"))
        a25 = rec.get("after_area", row.get("after_area"))
        vol_delta = ""
        try:
            if v24 is not None and v25 is not None and not (
                np.isnan(float(v24)) or np.isnan(float(v25))
            ):
                vol_delta = f"  ΔV={float(v25) - float(v24):+.2f} m³"
        except (TypeError, ValueError):
            pass
        fid24 = rec.get("before_fid")
        fid25 = rec.get("after_fid")
        fid_bit = ""
        if fid24 is not None or fid25 is not None:
            fid_bit = f"  fid {fid24} → {fid25}"

        # 3D surface metrics (when present)
        surf = rec.get("surface_score", row.get("surface_score"))
        rmse = rec.get("icp_rmse_m", row.get("icp_rmse_m"))
        inl = rec.get("inlier_frac", row.get("inlier_frac"))
        yaw = rec.get("yaw_deg", row.get("yaw_deg"))
        tilt = rec.get("tilt_deg", row.get("tilt_deg"))
        mh24 = rec.get("before_max_height", row.get("before_max_height"))
        mh25 = rec.get("after_max_height", row.get("after_max_height"))
        used_3d = rec.get("used_3d", row.get("used_3d", False))
        high_tilt = bool(rec.get("high_tilt", row.get("high_tilt", False)))
        seed_bit = "  [seeded]" if rec.get("seeded_from") else ""
        tilt_flag = "  HIGH_TILT" if high_tilt else ""
        three_d = ""
        if used_3d or (surf is not None and not (isinstance(surf, float) and np.isnan(surf))):
            three_d = (
                f"\n3D: surf={_fmt_qty(surf, '').strip() or 'n/a'}  "
                f"rmse={_fmt_qty(rmse, 'm')}  inlier={_fmt_qty(inl, '')}  "
                f"yaw={_fmt_qty(yaw, '°')}  tilt={_fmt_qty(tilt, '°')}{tilt_flag}  "
                f"hmax={_fmt_qty(mh24, 'm')}→{_fmt_qty(mh25, 'm')}"
            )
        elif high_tilt:
            three_d = f"\n3D: HIGH_TILT tilt={_fmt_qty(tilt, '°')} (kept for review)"

        hs = "hillshade" if state["hillshade"] else "ortho"
        return (
            f"[{state['idx']+1}/{len(matches)}]  {rec['label_id']}  "
            f"LABEL={lab}{reason_bit}{seed_bit}  "
            f"scored={n_done}/{len(matches)}  score={rec.get('match_score', float('nan')):.3f}  "
            f"dist={rec.get('distance_m', float('nan')):.2f}m{fid_bit}  view={hs}\n"
            f"volume: {_fmt_qty(v24, 'm³')} → {_fmt_qty(v25, 'm³')}{vol_delta}   "
            f"area: {_fmt_qty(a24, 'm²')} → {_fmt_qty(a25, 'm²')}"
            f"{three_d}\n"
            f"centroids 24: {b.get('centroid_x', float('nan')):.2f}, "
            f"{b.get('centroid_y', float('nan')):.2f}   "
            f"25: {a.get('centroid_x', float('nan')):.2f}, "
            f"{a.get('centroid_y', float('nan')):.2f}   "
            f"extent: {rec.get('qgis_extent')}\n"
            f"ann24={m24.get('intersects')} fids=[{f24}] iou={m24.get('best_iou')}   "
            f"ann25={m25.get('intersects')} fids=[{f25}] iou={m25.get('best_iou')}\n"
            f"keys: y=ok  3=ok+segOff  x=diff  1=twin25  2=twin24  8=twinBoth  "
            f"?=ambig  4=small  5=likelyNo  6=clutter  7=flip  Bksp  j  h  s  q"
        )

    def _apply_overview_zoom(row):
        if state["overview_zoomed"]:
            before_geom, after_geom = _match_pair_geoms(row, before, after)
            geoms = [g for g in (before_geom, after_geom, row.geometry) if g is not None]
            if geoms:
                minx = min(g.bounds[0] for g in geoms) - overview_pad_m
                miny = min(g.bounds[1] for g in geoms) - overview_pad_m
                maxx = max(g.bounds[2] for g in geoms) + overview_pad_m
                maxy = max(g.bounds[3] for g in geoms) + overview_pad_m
                ax_overview.set_xlim(minx, maxx)
                ax_overview.set_ylim(miny, maxy)
                return
        if full_extent is not None:
            ax_overview.set_xlim(full_extent[0], full_extent[2])
            ax_overview.set_ylim(full_extent[1], full_extent[3])

    def redraw():
        row = _current_row()
        key = _current_key()
        rec = labels.get(key) or cache.get(key) or _record_for(row)
        cache[key] = rec

        ax_overview.cla()
        lab = rec.get("label")
        reason = rec.get("reason")
        title = f"Overview  label={lab or 'UNLABELED'}" + (f"/{reason}" if reason else "")
        plot_overview(results, ax=ax_overview, title=title)
        before_geom, after_geom = _match_pair_geoms(row, before, after)
        edge = REASON_COLORS.get(reason) or LABEL_COLORS.get(lab, "yellow")
        if before_geom is not None:
            gpd.GeoSeries([before_geom], crs="EPSG:25829").plot(
                ax=ax_overview, facecolor="none", edgecolor=edge, linewidth=2.5, zorder=6
            )
        if after_geom is not None:
            gpd.GeoSeries([after_geom], crs="EPSG:25829").plot(
                ax=ax_overview, facecolor="none", edgecolor="cyan", linewidth=2.5, zorder=6
            )
        if before_geom is not None and after_geom is not None:
            _draw_displacement_vector(ax_overview, before_geom, after_geom, color=edge)
        _apply_overview_zoom(row)

        for a in detail_axes:
            a.cla()
        plot_match_detail(
            row,
            before=before,
            after=after,
            before_raster=before_raster,
            after_raster=after_raster,
            before_dsm=before_dsm,
            after_dsm=after_dsm,
            pad_m=pad_m,
            side_by_side=True,
            pair_tiles=pair_tiles,
            axes=detail_axes,
            draw_vector=True,
            use_hillshade=state["hillshade"],
            show_suptitle=False,
        )
        # Keep tick labels from colliding with the status strip.
        for a in detail_axes:
            a.set_xlabel("")
            a.tick_params(axis="x", labelbottom=False)
            a.tick_params(axis="y", labelleft=False)
        # Overlay manual annotation outlines (thin) if present in view
        bounds = None
        if before_geom is not None or after_geom is not None:
            from .visualize import _match_bounds

            bounds = _match_bounds(before_geom, after_geom, pad_m)
        if bounds is not None:
            box = shape(
                {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [bounds[0], bounds[1]],
                            [bounds[2], bounds[1]],
                            [bounds[2], bounds[3]],
                            [bounds[0], bounds[3]],
                            [bounds[0], bounds[1]],
                        ]
                    ],
                }
            )
            if ann24 is not None and not ann24.empty:
                near24 = ann24[ann24.intersects(box)]
                if not near24.empty:
                    near24.plot(
                        ax=detail_axes[0],
                        facecolor="none",
                        edgecolor="#9b59b6",
                        linewidth=1.0,
                        alpha=0.8,
                        zorder=4,
                    )
            if ann25 is not None and not ann25.empty:
                near25 = ann25[ann25.intersects(box)]
                if not near25.empty:
                    near25.plot(
                        ax=detail_axes[1],
                        facecolor="none",
                        edgecolor="#9b59b6",
                        linewidth=1.0,
                        alpha=0.8,
                        zorder=4,
                    )

        status_text.set_text(_status_lines(row, rec))
        color = REASON_COLORS.get(reason) or LABEL_COLORS.get(lab)
        status_text.set_color(color if color else "0.15")
        fig.canvas.draw_idle()

    def set_label(label: str | None, reason: str | None = None):
        row = _current_row()
        key = _current_key()
        if label is None:
            if key in labels:
                # Keep geometry cache but clear label
                rec = cache.get(key) or _record_for(row)
                rec = dict(rec)
                rec["label"] = None
                rec["reason"] = None
                rec["labeled_at"] = None
                cache[key] = rec
                labels.pop(key, None)
            state["dirty"] = True
            redraw()
            return

        note = (labels.get(key) or {}).get("note", "")
        rec = _record_for(row, label=label, note=note, reason=reason)
        cache[key] = rec
        labels[key] = rec
        short = REASON_META.get(rec.get("reason") or "", {}).get("short", "")
        print(f"  → {rec.get('label')}/{rec.get('reason')}  {short}".rstrip())
        state["dirty"] = True
        redraw()
        # Auto-advance to next unlabeled after labeling
        _goto_next_unlabeled(prefer_advance=True)

    def set_reason(reason: str):
        meta = REASON_META[reason]
        set_label(meta["label"], reason=reason)

    def _goto_next_unlabeled(prefer_advance: bool = False):
        start = state["idx"]
        n = len(matches)
        begin = (start + 1) % n if prefer_advance else start
        for k in range(n):
            i = (begin + k) % n
            row = matches.iloc[i]
            key = match_key(row["before_id"], row["after_id"])
            lab = (labels.get(key) or {}).get("label")
            if lab not in VALID_LABELS:
                state["idx"] = i
                redraw()
                return
        print("All matches labeled.")
        redraw()

    def do_save():
        db["labels"] = labels
        save_labels_db(db, labels_path, also_geojson=True)
        state["dirty"] = False

    def print_coords():
        key = _current_key()
        rec = labels.get(key) or cache.get(key)
        if not rec:
            return
        b = rec.get("before") or {}
        a = rec.get("after") or {}
        row = _current_row()
        v24 = rec.get("before_volume", row.get("before_volume"))
        v25 = rec.get("after_volume", row.get("after_volume"))
        print("\n—— QGIS lookup ——")
        print(
            f"label_id: {rec['label_id']}  label={rec.get('label')}"
            f"  reason={rec.get('reason')}"
        )
        print(f"extent:   {rec.get('qgis_extent')}")
        print(
            f"before:   {b.get('centroid_x'):.3f}, {b.get('centroid_y'):.3f}  "
            f"(EPSG:25829)  V={_fmt_qty(v24, 'm³')}  "
            f"fid={rec.get('before_fid')}"
        )
        print(
            f"after:    {a.get('centroid_x'):.3f}, {a.get('centroid_y'):.3f}  "
            f"(EPSG:25829)  V={_fmt_qty(v25, 'm³')}  "
            f"fid={rec.get('after_fid')}"
        )
        print(f"manual24: intersects={rec['manual_ann_24'].get('intersects')} "
              f"fids={rec['manual_ann_24'].get('fids')}")
        print(f"manual25: intersects={rec['manual_ann_25'].get('intersects')} "
              f"fids={rec['manual_ann_25'].get('fids')}")
        print("Paste extent into QGIS: View → Set Extent… (or paste into Python console)\n")

    def on_key(event):
        if event.key in ("n", "right"):
            state["idx"] = (state["idx"] + 1) % len(matches)
            redraw()
        elif event.key in ("p", "left"):
            state["idx"] = (state["idx"] - 1) % len(matches)
            redraw()
        elif event.key in ("y", "Y"):
            set_reason(REASON_SAME_ROCK)
        elif event.key in ("x", "X"):
            set_reason(REASON_DIFFERENT_ROCK)
        elif event.key == "1":
            set_reason(REASON_LOCAL_TWIN_2025)
        elif event.key == "2":
            set_reason(REASON_LOCAL_TWIN_2024)
        elif event.key == "8":
            set_reason(REASON_LOCAL_TWIN_BOTH)
        elif event.key == "3":
            set_reason(REASON_SEG_MISMATCH)
        elif event.key in ("?", "u", "U"):
            set_reason(REASON_AMBIGUOUS)
        elif event.key == "4":
            set_reason(REASON_TOO_SMALL)
        elif event.key == "5":
            set_reason(REASON_LIKELY_NOT)
        elif event.key == "6":
            set_reason(REASON_CLUTTER)
        elif event.key == "7":
            set_reason(REASON_POSSIBLE_FLIP)
        elif event.key in ("backspace", "delete"):
            set_label(None)
        elif event.key in ("o", "O"):
            state["overview_zoomed"] = not state["overview_zoomed"]
            redraw()
        elif event.key in ("h", "H"):
            if before_dsm and after_dsm:
                state["hillshade"] = not state["hillshade"]
                redraw()
            else:
                print("No DSM paths — cannot toggle hillshade.")
        elif event.key in ("j", "J"):
            _goto_next_unlabeled(prefer_advance=True)
        elif event.key in ("c", "C"):
            print_coords()
        elif event.key in ("s", "S", "ctrl+s"):
            do_save()
        elif event.key in ("q", "Q"):
            do_save()
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    # Start at first unlabeled if any
    _goto_next_unlabeled(prefer_advance=False)
    n_seeded = sum(1 for r in labels.values() if r.get("seeded_from"))
    print(
        f"Evaluating {len(matches)} matches → {labels_path}"
        + (f"  ({n_seeded} seeded)" if n_seeded else "")
    )
    print(label_help_text())
    print("Nav: j=next unlabeled  h=hillshade  c=coords  s=save  q=save+quit")
    plt.show()
    if state["dirty"]:
        do_save()


def main():
    root = _project_root()
    try:
        from .paths import load_paths

        paths = load_paths()
        root = paths["project_root"]
        default_ann24 = paths["annotations_24"]
        default_ann25 = paths["annotations_25"]
        default_ortho24 = paths["ortho_24"]
        default_ortho25 = paths["ortho_25"]
    except Exception:
        default_ann24 = root / "segmentation" / "annotations" / "july14_24.gpkg"
        default_ann25 = root / "segmentation" / "annotations" / "july14_25.gpkg"
        default_ortho24 = root / "2024" / "Sites1and2_2024_Orthomosaic.tif"
        default_ortho25 = root / "2025" / "25IniSouthOrt.tif"

    manual_outdir = root / "segmentation" / "manual_match_2024_2025"
    legacy_outdir = root / "segmentation" / "training_run_rgb_dsm_4000" / "matching"
    default_outdir = manual_outdir if (manual_outdir / "results").exists() else legacy_outdir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=default_outdir,
        help="Matching run directory (contains results/ + predictions/)",
    )
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=None,
        help="Output JSON database (default: <outdir>/eval/match_labels.json)",
    )
    parser.add_argument("--ann-24", type=Path, default=default_ann24)
    parser.add_argument("--ann-25", type=Path, default=default_ann25)
    parser.add_argument(
        "--gt-gt",
        action="store_true",
        help="GT↔GT mode: pairs already are manual polygons; skip ann overlay load "
        "(before_fid/after_fid from matcher are used).",
    )
    parser.add_argument("--no-ann", action="store_true", help="Skip manual annotation intersect checks")
    parser.add_argument("--before-ortho", type=Path, default=None)
    parser.add_argument("--after-ortho", type=Path, default=None)
    parser.add_argument("--before-dsm", type=Path, default=None)
    parser.add_argument("--after-dsm", type=Path, default=None)
    parser.add_argument("--pad-m", type=float, default=8.0)
    parser.add_argument("--min-iou", type=float, default=0.05, help="Min IoU to list an ann fid")
    parser.add_argument(
        "--seed-labels",
        type=Path,
        nargs="+",
        default=None,
        help="Prior match_labels.json file(s); prefill by (before_fid, after_fid)",
    )
    args = parser.parse_args()

    outdir = args.outdir
    results_dir = outdir / "results"
    summary_path = outdir / "match_summary.json"
    before_path = outdir / "predictions" / "before_inferred_boulders.geojson"
    after_path = outdir / "predictions" / "after_inferred_boulders.geojson"
    labels_path = args.labels_json or (outdir / "eval" / "match_labels.json")

    if not (results_dir / "matched_boulders.geojson").exists():
        # CLI also writes matched_boulders.geojson at outdir root.
        if (outdir / "matched_boulders.geojson").exists():
            results_dir = outdir
        else:
            raise SystemExit(f"No matched_boulders.geojson under {outdir}/results")

    results = load_results(results_dir)
    before, after = load_inputs(before_path, after_path)

    pair_tiles = None
    before_raster = after_raster = None
    before_dsm = after_dsm = None
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        tiles = summary.get("tiles") or []
        if tiles:
            pair_tiles = [(t["tile_24"], t["tile_25"]) for t in tiles]
            before_raster = Path(tiles[0]["tile_24"])
            after_raster = Path(tiles[0]["tile_25"])
        if summary.get("before_dsm"):
            before_dsm = Path(summary["before_dsm"])
        if summary.get("after_dsm"):
            after_dsm = Path(summary["after_dsm"])

    # Prefer full orthos from path config / flags (useful for GT↔GT).
    if args.before_ortho:
        before_raster = args.before_ortho
    elif before_raster is None and default_ortho24 and Path(default_ortho24).exists():
        before_raster = Path(default_ortho24)
    if args.after_ortho:
        after_raster = args.after_ortho
    elif after_raster is None and default_ortho25 and Path(default_ortho25).exists():
        after_raster = Path(default_ortho25)

    # DSMs for hillshade toggle
    try:
        from .paths import load_paths as _lp

        _paths = _lp()
        if args.before_dsm:
            before_dsm = args.before_dsm
        elif before_dsm is None and _paths.get("dsm_24"):
            before_dsm = Path(_paths["dsm_24"])
        if args.after_dsm:
            after_dsm = args.after_dsm
        elif after_dsm is None and _paths.get("dsm_25"):
            after_dsm = Path(_paths["dsm_25"])
    except Exception:
        if args.before_dsm:
            before_dsm = args.before_dsm
        if args.after_dsm:
            after_dsm = args.after_dsm

    gt_mode = args.gt_gt or summary.get("mode") in (
        "manual_gt_gt",
        "manual_gt_gt_3d",
    )
    ann24 = ann25 = None
    if not args.no_ann and not gt_mode:
        if args.ann_24.exists():
            print(f"Loading manual 2024 annotations: {args.ann_24}")
            ann24 = load_manual_annotations(args.ann_24)
            print(f"  {len(ann24)} polygons")
        else:
            print(f"Warning: missing {args.ann_24}")
        if args.ann_25.exists():
            print(f"Loading manual 2025 annotations: {args.ann_25}")
            ann25 = load_manual_annotations(args.ann_25)
            print(f"  {len(ann25)} polygons")
        else:
            print(f"Warning: missing {args.ann_25}")
    elif gt_mode:
        print("GT↔GT mode: using matcher before_fid/after_fid (no ann overlay).")

    # Default seed from prior 2D manual + stationary review labels if none given
    seed_paths = args.seed_labels
    if seed_paths is None:
        defaults = [
            root / "segmentation" / "manual_match_2024_2025" / "eval" / "match_labels.json",
            root / "segmentation" / "stationary_review" / "eval" / "match_labels.json",
        ]
        seed_paths = [p for p in defaults if p.exists() and p.resolve() != labels_path.resolve()]
        if seed_paths:
            print(f"Auto-seeding from: {[str(p) for p in seed_paths]}")

    meta = {
        "source_matching_outdir": str(outdir.resolve()),
        "manual_ann_24": str(args.ann_24.resolve()) if args.ann_24 else None,
        "manual_ann_25": str(args.ann_25.resolve()) if args.ann_25 else None,
        "crs": "EPSG:25829",
        "min_iou_for_fid": args.min_iou,
        "gt_gt": bool(gt_mode),
    }

    run_eval_gui(
        results=results,
        before=before,
        after=after,
        labels_path=labels_path,
        ann24=ann24,
        ann25=ann25,
        before_raster=before_raster,
        after_raster=after_raster,
        before_dsm=before_dsm,
        after_dsm=after_dsm,
        pair_tiles=pair_tiles,
        pad_m=args.pad_m,
        meta=meta,
        min_iou=args.min_iou,
        seed_paths=seed_paths,
    )


if __name__ == "__main__":
    main()

"""Build an eye-review set of unlabeled local (stationary) twins.

Finds Class=0 2024↔2025 pairs that sit near each other (centroid + IoU gates)
and have never been labeled confirmed / not_match / unsure in any known
label DB. Writes a mini matching outdir for ``evaluate_matches --gt-gt``.

Example:
  python -m matching.build_unlabeled_local_review

  python -m matching.evaluate_matches \\
    --outdir ../../segmentation/manual_match_2024_2025_3d/unlabeled_local_review \\
    --gt-gt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .attributes import compute_basic_attributes
from .evaluate_matches import LABEL_CONFIRMED, LABEL_NOT, LABEL_UNSURE, load_labels_db
from .shape import attach_shape_signatures, shape_similarity
from .survey import filter_boulder_class, load_polygons


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _iou(a, b) -> float:
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    union = a.union(b).area
    return float(inter / union) if union > 0 else 0.0


def _load_all_labeled(paths: list[Path]) -> dict[tuple[int, int], str]:
    labeled: dict[tuple[int, int], str] = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        db = load_labels_db(path)
        labs = db.get("labels", {})
        if isinstance(labs, list):
            labs = {r["label_id"]: r for r in labs}
        for rec in labs.values():
            lab = rec.get("label")
            if lab not in (LABEL_CONFIRMED, LABEL_NOT, LABEL_UNSURE):
                continue
            bf, af = rec.get("before_fid"), rec.get("after_fid")
            if bf is None or af is None:
                continue
            key = (int(bf), int(af))
            if key not in labeled:
                labeled[key] = lab
    return labeled


def main():
    root = _project_root()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=root
        / "segmentation"
        / "manual_match_2024_2025_3d"
        / "unlabeled_local_review",
    )
    parser.add_argument(
        "--local-m",
        type=float,
        default=0.5,
        help="Max centroid distance (default 0.5 m)",
    )
    parser.add_argument(
        "--min-iou",
        type=float,
        default=0.5,
        help="Min polygon IoU (default 0.5)",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.0,
        help="Min min(area)/max(area) (default 0 = off)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        default=None,
        help="Label JSONs that count as already reviewed",
    )
    parser.add_argument(
        "--one-per-before",
        action="store_true",
        default=True,
        help="Keep only the best (highest IoU) after per before fid (default on)",
    )
    parser.add_argument("--allow-multi-after", action="store_true")
    args = parser.parse_args()
    if args.allow_multi_after:
        args.one_per_before = False

    outdir = args.outdir
    results_dir = outdir / "results"
    pred_dir = outdir / "predictions"
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    label_paths = args.labels or [
        root / "segmentation" / "manual_match_2024_2025" / "eval" / "match_labels.json",
        root
        / "segmentation"
        / "manual_match_2024_2025"
        / "stationary_review"
        / "eval"
        / "match_labels.json",
        root / "segmentation" / "manual_match_2024_2025_3d" / "eval" / "match_labels.json",
        root
        / "segmentation"
        / "manual_match_2024_2025_3d"
        / "local_twin_review"
        / "eval"
        / "match_labels.json",
        outdir / "eval" / "match_labels.json",
    ]
    labeled = _load_all_labeled(label_paths)
    print(f"Already labeled fid-pairs: {len(labeled)}")

    try:
        from .paths import load_paths

        paths = load_paths()
        ann24_path = Path(paths["annotations_24"])
        ann25_path = Path(paths["annotations_25"])
    except Exception:
        ann24_path = root / "segmentation" / "annotations" / "july14_24.gpkg"
        ann25_path = root / "segmentation" / "annotations" / "july14_25.gpkg"

    ann24 = filter_boulder_class(load_polygons(ann24_path))
    ann25 = filter_boulder_class(load_polygons(ann25_path))
    ann24 = compute_basic_attributes(ann24)
    ann25 = compute_basic_attributes(ann25)
    ann24 = attach_shape_signatures(ann24)
    ann25 = attach_shape_signatures(ann25)
    print(f"Class=0: before={len(ann24)} after={len(ann25)}")

    c24 = np.column_stack([ann24.geometry.centroid.x, ann24.geometry.centroid.y])
    c25 = np.column_stack([ann25.geometry.centroid.x, ann25.geometry.centroid.y])
    tree25 = cKDTree(c25)
    # A few neighbors in dense packs
    dists, idxs = tree25.query(c24, k=5)

    fids24 = ann24["source_fid"].astype(int).to_numpy()
    fids25 = ann25["source_fid"].astype(int).to_numpy()
    geoms24 = list(ann24.geometry)
    geoms25 = list(ann25.geometry)
    by24 = {int(r.source_fid): r for _, r in ann24.iterrows()}
    by25 = {int(r.source_fid): r for _, r in ann25.iterrows()}

    rows = []
    for i in range(len(ann24)):
        bf = int(fids24[i])
        brow = by24[bf]
        for slot in range(idxs.shape[1]):
            j = int(idxs[i, slot])
            d = float(dists[i, slot])
            if not np.isfinite(d) or d > args.local_m:
                continue
            af = int(fids25[j])
            if (bf, af) in labeled:
                continue
            iv = _iou(geoms24[i], geoms25[j])
            if iv < args.min_iou:
                continue
            a24 = float(geoms24[i].area)
            a25 = float(geoms25[j].area)
            area_ratio = min(a24, a25) / max(a24, a25)
            if area_ratio < args.min_area_ratio:
                continue
            arow = by25[af]
            shape = shape_similarity(
                brow.geometry,
                arow.geometry,
                n=64,
                sig_a=(brow["shape_sig"], brow.get("orientation", float("nan"))),
                sig_b=(arow["shape_sig"], arow.get("orientation", float("nan"))),
            )
            dx = float(arow.geometry.centroid.x - brow.geometry.centroid.x)
            dy = float(arow.geometry.centroid.y - brow.geometry.centroid.y)
            rows.append(
                {
                    "before_fid": bf,
                    "after_fid": af,
                    "match_score": float(shape),
                    "shape_score": float(shape),
                    "iou": float(iv),
                    "dx": dx,
                    "dy": dy,
                    "distance_m": d,
                    "rotation_deg": np.nan,
                    "before_area": a24,
                    "after_area": a25,
                    "area_ratio": area_ratio,
                    "before_volume": float(brow["volume"])
                    if "volume" in brow.index and pd.notna(brow["volume"])
                    else np.nan,
                    "after_volume": float(arow["volume"])
                    if "volume" in arow.index and pd.notna(arow["volume"])
                    else np.nan,
                    "candidate_reason": "unlabeled_local_twin",
                    "geometry": arow.geometry,
                    "_before_geom": brow.geometry,
                }
            )

    if not rows:
        print("No unlabeled local twins at these gates.")
        return

    df = pd.DataFrame(rows).sort_values(
        ["iou", "match_score"], ascending=[False, False]
    )
    # Prefer unique after, then unique before
    df = df.drop_duplicates("after_fid", keep="first")
    if args.one_per_before:
        df = df.drop_duplicates("before_fid", keep="first")
    df = df.reset_index(drop=True)
    df["before_id"] = np.arange(len(df))
    df["after_id"] = np.arange(len(df))

    matches_gdf = gpd.GeoDataFrame(df.drop(columns=["_before_geom"]), crs="EPSG:25829")
    vectors = gpd.GeoDataFrame(
        {
            "before_id": matches_gdf["before_id"],
            "after_id": matches_gdf["after_id"],
            "match_score": matches_gdf["match_score"],
            "distance_m": matches_gdf["distance_m"],
            "geometry": [
                LineString([b.centroid, a.centroid])
                for b, a in zip(df["_before_geom"], matches_gdf.geometry)
            ],
        },
        crs="EPSG:25829",
    )

    before_fids = set(matches_gdf["before_fid"].astype(int))
    after_fids = set(matches_gdf["after_fid"].astype(int))
    before_pred = ann24[ann24["source_fid"].isin(before_fids)].copy()
    after_pred = ann25[ann25["source_fid"].isin(after_fids)].copy()
    fid_to_bid = {
        int(r.before_fid): int(r.before_id) for _, r in matches_gdf.iterrows()
    }
    fid_to_aid = {
        int(r.after_fid): int(r.after_id) for _, r in matches_gdf.iterrows()
    }
    before_pred["before_id"] = before_pred["source_fid"].map(fid_to_bid)
    after_pred["after_id"] = after_pred["source_fid"].map(fid_to_aid)
    for gdf in (before_pred, after_pred):
        if "shape_sig" in gdf.columns:
            gdf.drop(columns=["shape_sig"], inplace=True)

    empty = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:25829")
    matches_gdf.to_file(results_dir / "matched_boulders.geojson", driver="GeoJSON")
    vectors.to_file(results_dir / "movement_vectors.geojson", driver="GeoJSON")
    empty.to_file(results_dir / "appeared_boulders.geojson", driver="GeoJSON")
    empty.to_file(results_dir / "disappeared_boulders.geojson", driver="GeoJSON")
    before_pred.to_file(pred_dir / "before_inferred_boulders.geojson", driver="GeoJSON")
    after_pred.to_file(pred_dir / "after_inferred_boulders.geojson", driver="GeoJSON")
    matches_gdf.drop(columns="geometry").to_csv(outdir / "candidates.csv", index=False)

    summary = {
        "mode": "unlabeled_local_review",
        "n_matches": len(matches_gdf),
        "local_m": args.local_m,
        "min_iou": args.min_iou,
        "min_area_ratio": args.min_area_ratio,
        "one_per_before": args.one_per_before,
        "n_labeled_excluded": len(labeled),
        "note": (
            "Class=0 pairs with centroid distance ≤ local_m and IoU ≥ min_iou "
            "that have never been labeled in prior eval DBs. Confirm if the "
            "same boulder; reject if a different rock."
        ),
        "iou_stats": {
            "min": float(matches_gdf["iou"].min()),
            "median": float(matches_gdf["iou"].median()),
            "max": float(matches_gdf["iou"].max()),
        },
        "distance_stats_m": {
            "min": float(matches_gdf["distance_m"].min()),
            "median": float(matches_gdf["distance_m"].median()),
            "max": float(matches_gdf["distance_m"].max()),
        },
    }
    try:
        from .paths import load_paths

        paths = load_paths()
        summary["before"] = str(paths.get("annotations_24"))
        summary["after"] = str(paths.get("annotations_25"))
        summary["before_dsm"] = str(paths.get("dsm_24")) if paths.get("dsm_24") else None
        summary["after_dsm"] = str(paths.get("dsm_25")) if paths.get("dsm_25") else None
    except Exception:
        pass
    (outdir / "match_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nUnlabeled local twins to review: {len(matches_gdf)}")
    print(
        f"  IoU median={matches_gdf['iou'].median():.3f}  "
        f"dist median={matches_gdf['distance_m'].median():.3f} m"
    )
    print(f"Wrote {outdir}")
    print(
        "\nReview with:\n"
        f"  python -m matching.evaluate_matches --outdir {outdir} --gt-gt"
    )


if __name__ == "__main__":
    main()

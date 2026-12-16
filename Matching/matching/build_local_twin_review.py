"""Build an eye-review set of local twins the 3D matcher skipped.

For each 3D match that moved the 2024 rock away while a 2025 Class=0 polygon
still sits near the old site, propose that **local** pair instead.

Skips local pairs you have already **confirmed**. Prior not_match / unsure
labels are kept as metadata so you can still re-check them.

Writes a mini matching outdir consumable by ``evaluate_matches --gt-gt``.

Example:
  python -m matching.build_local_twin_review \\
    --match-outdir ../../segmentation/manual_match_2024_2025_3d

  python -m matching.evaluate_matches \\
    --outdir ../../segmentation/manual_match_2024_2025_3d/local_twin_review \\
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


def _load_confirmed_and_labeled(paths: list[Path]) -> tuple[set[tuple[int, int]], dict[tuple[int, int], str]]:
    """Return (confirmed fid pairs, all labeled fid pairs → label)."""
    confirmed: set[tuple[int, int]] = set()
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
            bf, af = rec.get("before_fid"), rec.get("after_fid")
            if bf is None or af is None or lab is None:
                continue
            pair = (int(bf), int(af))
            if pair not in labeled:
                labeled[pair] = lab
            if lab == LABEL_CONFIRMED:
                confirmed.add(pair)
    return confirmed, labeled


def main():
    root = _project_root()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--match-outdir",
        type=Path,
        default=root / "segmentation" / "manual_match_2024_2025_3d",
        help="3D matcher run to mine far-move + local-twin cases from",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Review outdir (default: <match-outdir>/local_twin_review)",
    )
    parser.add_argument(
        "--local-m",
        type=float,
        default=0.5,
        help="Max centroid distance for a local twin at the old site (default 0.5 m)",
    )
    parser.add_argument(
        "--min-move-m",
        type=float,
        default=2.0,
        help="Only keep matcher proposals that moved farther than this (default 2 m)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        default=None,
        help="Label JSONs used to skip already-confirmed local pairs",
    )
    parser.add_argument(
        "--include-labeled",
        action="store_true",
        help="Also include local pairs already labeled not_match/unsure (still skips confirmed)",
    )
    parser.add_argument(
        "--vol-pool-only",
        action="store_true",
        help="Only keep local twins that are in the matcher's volume-filtered after pool",
    )
    args = parser.parse_args()

    match_outdir = args.match_outdir
    outdir = args.outdir or (match_outdir / "local_twin_review")
    results_dir = outdir / "results"
    pred_dir = outdir / "predictions"
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    matches_path = match_outdir / "results" / "matched_boulders.geojson"
    if not matches_path.exists():
        matches_path = match_outdir / "matched_boulders.geojson"
    matches = gpd.read_file(matches_path)
    print(f"Loaded {len(matches)} matcher proposals from {matches_path}")

    label_paths = args.labels or [
        match_outdir / "eval" / "match_labels.json",
        root / "segmentation" / "manual_match_2024_2025" / "eval" / "match_labels.json",
        root
        / "segmentation"
        / "manual_match_2024_2025"
        / "stationary_review"
        / "eval"
        / "match_labels.json",
    ]
    confirmed, labeled = _load_confirmed_and_labeled(label_paths)
    print(f"Prior confirmed pairs: {len(confirmed)}  (any label: {len(labeled)})")

    # Full Class=0 annotations (local twin may be outside the volume pool)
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
    by24 = {int(r.source_fid): r for _, r in ann24.iterrows() if pd.notna(r.source_fid)}
    by25 = {int(r.source_fid): r for _, r in ann25.iterrows() if pd.notna(r.source_fid)}

    c25 = np.column_stack([ann25.geometry.centroid.x, ann25.geometry.centroid.y])
    tree25 = cKDTree(c25)
    fids25 = [int(f) for f in ann25["source_fid"]]

    vol_after_fids: set[int] = set()
    pred_after = match_outdir / "predictions" / "after_inferred_boulders.geojson"
    if pred_after.exists():
        g = gpd.read_file(pred_after)
        if "source_fid" in g.columns:
            vol_after_fids = {int(f) for f in g["source_fid"] if pd.notna(f)}

    rows = []
    skipped_confirmed = 0
    skipped_labeled = 0
    skipped_same_as_matcher = 0
    skipped_no_local = 0
    skipped_vol = 0

    for _, m in matches.iterrows():
        dist_moved = float(m.get("distance_m", np.nan))
        if not np.isfinite(dist_moved) or dist_moved < args.min_move_m:
            continue
        bf = m.get("before_fid")
        af_far = m.get("after_fid")
        if bf is None or (isinstance(bf, float) and np.isnan(bf)):
            continue
        bf = int(bf)
        af_far = int(af_far) if af_far == af_far else None
        if bf not in by24:
            continue
        brow = by24[bf]
        bx, by = float(brow.geometry.centroid.x), float(brow.geometry.centroid.y)
        d_local, i_local = tree25.query([bx, by], k=1)
        if float(d_local) > args.local_m:
            skipped_no_local += 1
            continue
        af_local = fids25[int(i_local)]
        if af_far is not None and af_local == af_far:
            skipped_same_as_matcher += 1
            continue

        pair = (bf, af_local)
        if pair in confirmed:
            skipped_confirmed += 1
            continue
        prior_lab = labeled.get(pair)
        if prior_lab is not None and not args.include_labeled:
            # already reviewed as not_match / unsure — skip unless opted in
            skipped_labeled += 1
            continue
        if args.vol_pool_only and af_local not in vol_after_fids:
            skipped_vol += 1
            continue
        if af_local not in by25:
            continue

        arow = by25[af_local]
        iou = _iou(brow.geometry, arow.geometry)
        shape = shape_similarity(
            brow.geometry,
            arow.geometry,
            n=64,
            sig_a=(brow["shape_sig"], brow.get("orientation", float("nan"))),
            sig_b=(arow["shape_sig"], arow.get("orientation", float("nan"))),
        )
        dx = float(arow.geometry.centroid.x - brow.geometry.centroid.x)
        dy = float(arow.geometry.centroid.y - brow.geometry.centroid.y)
        in_pool = af_local in vol_after_fids
        reason = (
            "local_twin_in_vol_pool"
            if in_pool
            else "local_twin_outside_vol_pool"
        )

        rows.append(
            {
                "before_fid": bf,
                "after_fid": af_local,
                "match_score": float(shape),  # GUI ranks by this
                "shape_score": float(shape),
                "iou": float(iou),
                "dx": dx,
                "dy": dy,
                "distance_m": float(d_local),
                "rotation_deg": np.nan,
                "before_area": float(brow.geometry.area),
                "after_area": float(arow.geometry.area),
                "before_volume": float(brow["volume"])
                if "volume" in brow.index and pd.notna(brow["volume"])
                else np.nan,
                "after_volume": float(arow["volume"])
                if "volume" in arow.index and pd.notna(arow["volume"])
                else np.nan,
                "candidate_reason": reason,
                "local_twin_in_vol_pool": bool(in_pool),
                "prior_matcher_after_fid": af_far,
                "prior_matcher_dist": dist_moved,
                "prior_matcher_score": float(m.get("match_score", np.nan)),
                "prior_local_label": prior_lab,
                "geometry": arow.geometry,
                "_before_geom": brow.geometry,
            }
        )

    if not rows:
        print("No local-twin candidates left to review.")
        print(
            f"  skipped: confirmed={skipped_confirmed} labeled={skipped_labeled} "
            f"no_local={skipped_no_local} same_as_matcher={skipped_same_as_matcher} "
            f"vol_pool={skipped_vol}"
        )
        return

    # One local twin per before_fid (nearest already); drop duplicate after_fids
    # keeping higher shape score if two befores claim the same after.
    df = pd.DataFrame(rows).sort_values("match_score", ascending=False)
    df = df.drop_duplicates("after_fid", keep="first")
    df = df.drop_duplicates("before_fid", keep="first").reset_index(drop=True)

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

    # Predictions: only the polygons involved (for GUI outlines)
    before_fids = set(matches_gdf["before_fid"].astype(int))
    after_fids = set(matches_gdf["after_fid"].astype(int))
    before_pred = ann24[ann24["source_fid"].isin(before_fids)].copy()
    after_pred = ann25[ann25["source_fid"].isin(after_fids)].copy()
    before_pred["before_id"] = before_pred["source_fid"].map(
        {int(r.before_fid): int(r.before_id) for _, r in matches_gdf.iterrows()}
    )
    after_pred["after_id"] = after_pred["source_fid"].map(
        {int(r.after_fid): int(r.after_id) for _, r in matches_gdf.iterrows()}
    )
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

    breakdown = matches_gdf["candidate_reason"].value_counts().to_dict()
    summary = {
        "mode": "local_twin_review",
        "source_match_outdir": str(match_outdir.resolve()),
        "n_matches": len(matches_gdf),
        "local_m": args.local_m,
        "min_move_m": args.min_move_m,
        "vol_pool_only": args.vol_pool_only,
        "include_labeled": args.include_labeled,
        "breakdown": breakdown,
        "skipped": {
            "already_confirmed_local_pair": skipped_confirmed,
            "already_labeled_local_pair": skipped_labeled,
            "no_local_within_radius": skipped_no_local,
            "local_same_as_matcher": skipped_same_as_matcher,
            "outside_vol_pool": skipped_vol,
        },
        "note": (
            "Each pair is a 2024 rock whose 3D matcher proposal moved away, "
            "with a Class=0 twin still at the old site. Confirm if the local "
            "twin is the same boulder; reject if it is a different rock."
        ),
    }
    # Carry ortho/dsm paths from parent summary if present
    parent_sum = match_outdir / "match_summary.json"
    if parent_sum.exists():
        ps = json.loads(parent_sum.read_text())
        for k in ("before_dsm", "after_dsm", "before", "after"):
            if ps.get(k):
                summary[k] = ps[k]
    (outdir / "match_summary.json").write_text(json.dumps(summary, indent=2))

    csv_path = outdir / "candidates.csv"
    matches_gdf.drop(columns="geometry").to_csv(csv_path, index=False)

    print(f"\nLocal-twin review candidates: {len(matches_gdf)}")
    print(f"  breakdown: {breakdown}")
    print(
        f"  skipped: confirmed={skipped_confirmed} labeled={skipped_labeled} "
        f"no_local={skipped_no_local} same={skipped_same_as_matcher} vol={skipped_vol}"
    )
    print(f"Wrote {outdir}")
    print(
        "\nReview with:\n"
        f"  python -m matching.evaluate_matches --outdir {outdir} --gt-gt"
    )


if __name__ == "__main__":
    main()

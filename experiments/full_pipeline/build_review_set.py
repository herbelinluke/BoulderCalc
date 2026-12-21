#!/usr/bin/env python3
"""Turn full-pipeline matches into a GT<->GT review set for matching.evaluate_matches.

A pipeline match becomes a candidate when both of its detections overlap a manual
Class=0 polygon (mask IoU >= --min-iou) and that (before_fid, after_fid) pair has
not been labeled confirmed / not_match in any existing label DB. The review set
is written in the matcher's output layout (results/ + predictions/), with the
manual polygons as geometry, so ``evaluate_matches --gt-gt`` can label it and
the labels carry the GPKG fids.

Example:
  python BoulderCalc/experiments/full_pipeline/build_review_set.py \\
    --match-run segmentation/pipeline_test_lr_v2_recall:0.2 \\
    --match-run segmentation/pipeline_test_lr_v2:0.4 \\
    --match-run segmentation/pipeline_test_lr_v2:0.8 \\
    --outdir segmentation/pipeline_review_lr_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_pipeline import DSM, GT, LABEL_DBS, best_iou  # noqa: E402
from matching.benchmark_labels import load_eye_labels  # noqa: E402
from matching.evaluate_matches import load_labels_db  # noqa: E402
from matching.survey import filter_boulder_class, load_polygons  # noqa: E402
from matching.attributes import compute_basic_attributes  # noqa: E402
from matching.benchmark_labels import _SurveyLike  # noqa: E402
from matching.matcher import BoulderMatcher  # noqa: E402
from matching.shape import attach_shape_signatures  # noqa: E402
from matching.surface3d import (  # noqa: E402
    descriptor_similarity,
    extract_surface,
    register_surfaces,
    surface_score,
)

PIPELINE_COLS = ["match_score", "match_stage"]
EXTRA_LABEL_DBS = [
    LABEL_DBS[2].parent.parent / "local_twin_review" / "eval" / "match_labels.json",
    LABEL_DBS[2].parent.parent / "unlabeled_local_review" / "eval" / "match_labels.json",
]
SEARCH_RADIUS = 200.0


def score_gt_pair_3d(scorer, before_row, after_row, sb, sa, distance: float) -> dict:
    """The matcher's 3D pair score, recomputed on the manual polygons."""
    footprint = scorer._footprint_score(before_row, after_row)
    distance_score = max(0.0, 1.0 - distance / SEARCH_RADIUS)
    out = {"footprint_score": footprint, "descriptor_sim": 0.5, "surface_score": float("nan"),
           "icp_rmse_m": float("nan"), "inlier_frac": float("nan"), "yaw_deg": float("nan"),
           "tilt_deg": float("nan"), "high_tilt": False, "used_3d": False}
    if sb.has_surface and sa.has_surface and len(sb.points) and len(sa.points):
        desc = descriptor_similarity(sb.descriptors, sa.descriptors)
        icp = register_surfaces(sb.points, sa.points)
        out.update({"descriptor_sim": desc, "surface_score": surface_score(icp, desc),
                    "icp_rmse_m": icp["icp_rmse_m"], "inlier_frac": icp["inlier_frac"],
                    "yaw_deg": icp["yaw_deg"], "tilt_deg": icp["tilt_deg"],
                    "high_tilt": bool(icp["high_tilt"]), "used_3d": True})
    if out["used_3d"]:
        out["match_score"] = 0.55 * out["surface_score"] + 0.30 * footprint + 0.15 * distance_score
    else:
        out["match_score"] = 0.85 * footprint + 0.15 * distance_score
    return out


def candidates_from_run(run_dir: Path, thresh: float, gt: dict, min_iou: float) -> pd.DataFrame:
    tag = f"t{thresh:g}"
    det_paths = {y: run_dir / f"detections_{y}_{tag}.geojson" for y in (24, 25)}
    fid_to_det, det_to_gt = {}, {}
    for y in (24, 25):
        loaded = load_polygons(det_paths[y])
        fid_to_det[y] = dict(zip(loaded["source_fid"].astype(int), loaded["det_id"].astype(int)))
        a = best_iou(gt[y], gpd.read_file(det_paths[y]))
        a = a[a["iou"] >= min_iou]
        det_to_gt[y] = {int(d): (int(g), float(i)) for g, d, i in zip(a["gt_fid"], a["det_id"], a["iou"])}
    matches = gpd.read_file(run_dir / f"match_{tag}" / "results" / "matched_boulders.geojson")
    rows = []
    for m in matches.to_dict("records"):
        d24, d25 = fid_to_det[24][int(m["before_fid"])], fid_to_det[25][int(m["after_fid"])]
        if d24 not in det_to_gt[24] or d25 not in det_to_gt[25]:
            continue
        (bf, iou24), (af, iou25) = det_to_gt[24][d24], det_to_gt[25][d25]
        rows.append({"before_fid": bf, "after_fid": af, "iou_24": iou24, "iou_25": iou25,
                     "det_24": d24, "det_25": d25, "run": f"{run_dir.name}:{thresh:g}",
                     **{f"pipeline_{c}": m.get(c) for c in PIPELINE_COLS}})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match-run", action="append", required=True,
                        help="PIPELINE_OUTDIR:SCORE_THRESH (repeatable)")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--min-iou", type=float, default=0.3)
    parser.add_argument("--keep-confirmed-rocks", action="store_true",
                        help="Also review pairs where either rock already has a confirmed partner")
    args = parser.parse_args()

    gt = {y: filter_boulder_class(load_polygons(GT[y])) for y in (24, 25)}
    parts = []
    for spec in args.match_run:
        path, thresh = spec.rsplit(":", 1)
        parts.append(candidates_from_run(Path(path).resolve(), float(thresh), gt, args.min_iou))
    cand = pd.concat(parts, ignore_index=True)

    label_dbs = [p for p in LABEL_DBS + EXTRA_LABEL_DBS if p.exists()]
    labels = load_eye_labels(label_dbs)
    labeled = set(zip(labels["before_fid"], labels["after_fid"]))
    prior_label = {}
    confirmed_before, confirmed_after = set(), set()
    for path in label_dbs:
        for rec in load_labels_db(path)["labels"].values():
            pair = (rec.get("before_fid"), rec.get("after_fid"))
            if rec.get("label") and pair not in prior_label:
                prior_label[pair] = f"{rec['label']}/{rec.get('reason') or ''}"
            if rec.get("label") == "confirmed_match":
                confirmed_before.add(pair[0])
                confirmed_after.add(pair[1])
    n_all = cand[["before_fid", "after_fid"]].drop_duplicates().shape[0]
    cand = cand[[(b, a) not in labeled for b, a in zip(cand["before_fid"], cand["after_fid"])]]
    n_unlabeled = cand[["before_fid", "after_fid"]].drop_duplicates().shape[0]
    if not args.keep_confirmed_rocks:
        cand = cand[[b not in confirmed_before and a not in confirmed_after
                     for b, a in zip(cand["before_fid"], cand["after_fid"])]]
    cand = cand.sort_values("pipeline_match_score", ascending=False)
    found_in = cand.groupby(["before_fid", "after_fid"])["run"].apply(lambda s: ",".join(sorted(set(s))))
    cand = cand.drop_duplicates(["before_fid", "after_fid"]).set_index(["before_fid", "after_fid"])
    cand["found_in_runs"] = found_in
    cand = cand.reset_index()

    gt_idx = {y: gt[y].set_index("source_fid") for y in (24, 25)}
    sides, surfaces = {}, {}
    for y, col, id_col in ((24, "before_fid", "before_id"), (25, "after_fid", "after_id")):
        fids = sorted(cand[col].unique())
        side = gt_idx[y].loc[fids].reset_index()[["source_fid", "Class", "geometry"]]
        side = gpd.GeoDataFrame(side, geometry="geometry", crs="EPSG:25829")
        with rasterio.open(DSM[y]) as src:
            recs = [extract_surface(src, g) for g in side.geometry]
        side = attach_shape_signatures(compute_basic_attributes(side))
        side["volume"] = [r.volume for r in recs]
        side["max_height"] = [r.max_height for r in recs]
        side[id_col] = range(len(side))
        sides[y] = side
        surfaces[y] = dict(zip(side["source_fid"].astype(int), recs))
    b = sides[24].set_index("source_fid", drop=False)
    a = sides[25].set_index("source_fid", drop=False)
    scorer = BoulderMatcher(_SurveyLike(gpd.GeoDataFrame()), _SurveyLike(gpd.GeoDataFrame()),
                            search_radius=SEARCH_RADIUS, use_surface3d=False)

    rows, geoms, vecs = [], [], []
    for r in cand.to_dict("records"):
        bg, ag = b.loc[r["before_fid"]], a.loc[r["after_fid"]]
        bc, ac = bg.geometry.centroid, ag.geometry.centroid
        s3d = score_gt_pair_3d(scorer, bg, ag, surfaces[24][int(r["before_fid"])],
                               surfaces[25][int(r["after_fid"])], bc.distance(ac))
        rows.append({
            "before_id": int(bg["before_id"]), "after_id": int(ag["after_id"]),
            "before_fid": int(r["before_fid"]), "after_fid": int(r["after_fid"]),
            **s3d,
            "pipeline_match_score": r["pipeline_match_score"], "match_stage": r["pipeline_match_stage"],
            "dx": ac.x - bc.x, "dy": ac.y - bc.y, "distance_m": bc.distance(ac),
            "before_area": bg["area"], "after_area": ag["area"],
            "before_volume": bg["volume"], "after_volume": ag["volume"],
            "before_max_height": bg["max_height"], "after_max_height": ag["max_height"],
            "iou_det_gt_24": r["iou_24"], "iou_det_gt_25": r["iou_25"],
            "found_in_runs": r["found_in_runs"],
            "prior_label": prior_label.get((int(r["before_fid"]), int(r["after_fid"])), ""),
        })
        geoms.append(ag.geometry)
        vecs.append(LineString([bc, ac]))
    matches = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:25829")

    out = args.outdir
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    matches.to_file(out / "results" / "matched_boulders.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(matches[["before_id", "after_id", "match_score", "distance_m", "match_stage"]],
                     geometry=vecs, crs="EPSG:25829").to_file(out / "results" / "movement_vectors.geojson", driver="GeoJSON")
    empty = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:25829")
    empty.to_file(out / "results" / "appeared_boulders.geojson", driver="GeoJSON")
    empty.to_file(out / "results" / "disappeared_boulders.geojson", driver="GeoJSON")
    sides[24].to_file(out / "predictions" / "before_inferred_boulders.geojson", driver="GeoJSON")
    sides[25].to_file(out / "predictions" / "after_inferred_boulders.geojson", driver="GeoJSON")
    matches.drop(columns="geometry").to_csv(out / "candidates.csv", index=False)
    summary = {
        "mode": "pipeline_review_gt_gt",
        "before": str(GT[24]), "after": str(GT[25]),
        "before_dsm": str(DSM[24]), "after_dsm": str(DSM[25]),
        "match_runs": args.match_run, "min_iou_det_gt": args.min_iou,
        "gt_pairs_from_pipeline": int(n_all),
        "already_labeled_skipped": int(n_all - n_unlabeled),
        "confirmed_rock_skipped": int(n_unlabeled - len(matches)),
        "label_dbs": [str(p) for p in label_dbs],
        "n_candidates": int(len(matches)),
        "n_matches": int(len(matches)),
    }
    (out / "match_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

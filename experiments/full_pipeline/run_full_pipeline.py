#!/usr/bin/env python3
"""Full detect -> volume -> match pipeline test against eye-confirmed match pairs.

Stages (each cached under --outdir, rerun-safe):

  infer     4-band Mask R-CNN on every annotated tile of each survey
            (detections_{24,25}_raw.geojson, score >= --store-thresh)
  filter    score >= --score-thresh, DSM surface present, max height >= --min-max-height
            (detections_{24,25}_t{T}.geojson)
  match     matching.cli with the manual 3D recipe (volume >= 0.5 m3, 200 m,
            stationary pre-pass, shortlist 5) on the filtered detections
  evaluate  compare with the eye-confirmed (before_fid, after_fid) GT pairs:
            are both rocks detected (mask IoU >= 0.5 with the GT polygon), do both
            survive the volume gate, and does the matcher pair them again?

Example:
  python BoulderCalc/experiments/full_pipeline/run_full_pipeline.py \\
    --model segmentation/training_run_strat_crowd_lr_v2/model_best.pth \\
    --tile-dir-24 segmentation/tiling_rgb_dsm_lr_v2_all_24 \\
    --tile-dir-25 segmentation/tiling_rgb_dsm_lr_v2_all_25 \\
    --outdir segmentation/pipeline_test_lr_v2 --score-thresh 0.4 0.8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[3]
MATCH_DIR = ROOT / "BoulderCalc" / "Matching"
sys.path.insert(0, str(MATCH_DIR))
sys.path.insert(0, str(ROOT / "BoulderCalc_geo_split_weekend" / "scripts"))

from matching.benchmark_labels import load_eye_labels  # noqa: E402
from matching.survey import filter_boulder_class, load_polygons  # noqa: E402

DSM = {
    24: ROOT / "2024" / "Sites1and2_2024_DSM_30mm.tif",
    25: ROOT / "2025" / "25IniSouthDSM.tif",
}
GT = {
    24: ROOT / "segmentation" / "annotations" / "july14_24.gpkg",
    25: ROOT / "segmentation" / "annotations" / "july14_25.gpkg",
}
LABEL_DBS = [
    ROOT / "segmentation" / "manual_match_2024_2025" / "eval" / "match_labels.json",
    ROOT / "segmentation" / "manual_match_2024_2025" / "stationary_review" / "eval" / "match_labels.json",
    ROOT / "segmentation" / "manual_match_2024_2025_3d" / "eval" / "match_labels.json",
]
MANUAL_3D_MATCHES = ROOT / "segmentation" / "manual_match_2024_2025_3d" / "results" / "matched_boulders.geojson"
SPLIT_YAML = ROOT / "BoulderCalc_geo_split_weekend" / "experiments" / "geo_splits" / "stratified_coastal.yaml"
IOU_FOUND = 0.5
IOU_LENIENT = 0.3


def split_of_tiles() -> dict[str, str]:
    import gpkg_to_coco as g

    cfg = g.load_split_config(SPLIT_YAML)
    tiles_by_year = g.resolve_tiles_by_year(ROOT / "segmentation", None)
    train, valid, test = g.expand_year_keys([24, 25], tiles_by_year, split_config=cfg)
    out = {k: "train" for k in train}
    out.update({k: "valid" for k in valid})
    out.update({k: "test" for k in test})
    for year in (24, 25):
        for k in cfg["excluded"].get(year, []):
            out[g.year_key(year, k)] = "buffer"
    return out


def tile_year_key(year: int, path: Path) -> str:
    row, col = path.stem.split("_")[-2:]
    return f"{year}_{int(row):02d}_{int(col):02d}"


def stage_infer(args, outdir: Path) -> None:
    from matching.run_inference_match import build_predictor, predict_tile_geojson

    predictor = None
    splits = split_of_tiles()
    for year, tile_dir in ((24, args.tile_dir_24), (25, args.tile_dir_25)):
        out = outdir / f"detections_{year}_raw.geojson"
        if out.exists():
            print(f"[skip] {out.name} exists")
            continue
        if predictor is None:
            predictor = build_predictor(Path(args.model), args.store_thresh, args.device)
        parts = []
        tiles = sorted(Path(tile_dir).glob("*.tif"))
        for i, tile in enumerate(tiles, 1):
            yk = tile_year_key(year, tile)
            gdf = predict_tile_geojson(predictor, tile, args.store_thresh, year_tag=str(year), tile_key=yk)
            gdf["split"] = splits.get(yk, "unknown")
            parts.append(gdf)
            print(f"  {year} [{i}/{len(tiles)}] {tile.name}: {len(gdf)} dets", flush=True)
        dets = gpd.GeoDataFrame(pd.concat([p for p in parts if len(p)], ignore_index=True), crs="EPSG:25829")
        dets["det_id"] = np.arange(len(dets))
        dets.to_file(out, driver="GeoJSON")
        print(f"wrote {out} ({len(dets)} dets)")


def stage_filter(args, outdir: Path, thresh: float) -> dict[int, Path]:
    from matching.surface3d import extract_surface

    paths = {}
    for year in (24, 25):
        out = outdir / f"detections_{year}_t{thresh:g}.geojson"
        paths[year] = out
        if out.exists():
            continue
        raw = gpd.read_file(outdir / f"detections_{year}_raw.geojson")
        cache = outdir / f"surface_cache_{year}.csv"
        surf = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["det_id"])
        todo = raw[(raw["score"] >= min(args.score_thresh)) & ~raw["det_id"].isin(surf["det_id"])]
        if len(todo):
            rows = []
            with rasterio.open(DSM[year]) as src:
                for det_id, geom in zip(todo["det_id"], todo.geometry):
                    rec = extract_surface(src, geom)
                    rows.append(
                        {
                            "det_id": det_id,
                            "has_surface": rec.has_surface,
                            "max_height": rec.max_height,
                            "volume": rec.volume,
                        }
                    )
            surf = pd.concat([surf, pd.DataFrame(rows)], ignore_index=True)
            surf.to_csv(cache, index=False)
        d = raw.merge(surf, on="det_id", how="left")
        keep = (
            (d["score"] >= thresh)
            & d["has_surface"].fillna(False).astype(bool)
            & (d["max_height"].fillna(0) >= args.min_max_height)
        )
        d[keep].to_file(out, driver="GeoJSON")
        print(f"{out.name}: {int(keep.sum())} / {int((d['score'] >= thresh).sum())} kept after surface filter")
    return paths


def stage_match(outdir: Path, thresh: float, det_paths: dict[int, Path]) -> Path:
    mdir = outdir / f"match_t{thresh:g}"
    if (mdir / "match_summary.json").exists():
        return mdir
    cmd = [
        sys.executable, "-m", "matching.cli",
        "--before", str(det_paths[24]), "--after", str(det_paths[25]),
        "--before-dsm", str(DSM[24]), "--after-dsm", str(DSM[25]),
        "--outdir", str(mdir),
        "--min-volume", "0.5", "--search-radius", "200", "--min-score", "0.55",
        "--surface3d", "--shortlist-k", "5", "--no-dedupe", "--no-dod-qc",
    ]
    subprocess.run(cmd, check=True, cwd=MATCH_DIR, env={**os.environ, "MPLBACKEND": "Agg"})
    return mdir


def best_iou(gt: gpd.GeoDataFrame, det: gpd.GeoDataFrame) -> pd.DataFrame:
    """Best-IoU detection per GT polygon (one-to-one, greedy by IoU)."""
    pairs = gpd.sjoin(
        gt[["source_fid", "geometry"]].rename(columns={"source_fid": "gt_fid"}),
        det[["det_id", "geometry"]],
        predicate="intersects",
    )
    det_geom = det.set_index("det_id").geometry
    gt_geom = gt.set_index("source_fid").geometry
    ious = []
    for gt_fid, det_id in zip(pairs["gt_fid"], pairs["det_id"]):
        a, b = gt_geom[gt_fid], det_geom[det_id]
        inter = a.intersection(b).area
        ious.append(inter / (a.area + b.area - inter) if inter > 0 else 0.0)
    pairs = pd.DataFrame({"gt_fid": pairs["gt_fid"].values, "det_id": pairs["det_id"].values, "iou": ious})
    pairs = pairs.sort_values("iou", ascending=False)
    used_gt, used_det, rows = set(), set(), []
    for r in pairs.itertuples():
        if r.gt_fid in used_gt or r.det_id in used_det:
            continue
        used_gt.add(r.gt_fid)
        used_det.add(r.det_id)
        rows.append({"gt_fid": r.gt_fid, "det_id": r.det_id, "iou": r.iou})
    return pd.DataFrame(rows, columns=["gt_fid", "det_id", "iou"])


def gt_split(gt: gpd.GeoDataFrame, year: int, tile_dir: Path, splits: dict[str, str]) -> pd.Series:
    rows = []
    for tile in sorted(Path(tile_dir).glob("*.tif")):
        with rasterio.open(tile) as src:
            b = src.bounds
        from shapely.geometry import box

        rows.append({"tile": tile_year_key(year, tile), "geometry": box(*b)})
    tiles = gpd.GeoDataFrame(rows, crs="EPSG:25829")
    pts = gt[["source_fid"]].copy()
    pts = gpd.GeoDataFrame(pts, geometry=gt.geometry.centroid, crs=gt.crs)
    j = gpd.sjoin(pts, tiles, predicate="within").drop_duplicates("source_fid")
    region = j.set_index("source_fid")["tile"].map(splits)
    return region.reindex(gt["source_fid"]).fillna("outside_tiles")


def stage_evaluate(args, outdir: Path, thresh: float, det_paths: dict[int, Path], mdir: Path) -> dict:
    splits = split_of_tiles()
    gt = {y: filter_boulder_class(load_polygons(GT[y])) for y in (24, 25)}
    det = {y: gpd.read_file(det_paths[y]) for y in (24, 25)}
    pool = {
        y: gpd.read_file(mdir / "predictions" / f"{n}_inferred_boulders.geojson")
        for y, n in ((24, "before"), (25, "after"))
    }
    region = {y: gt_split(gt[y], y, getattr(args, f"tile_dir_{y}"), splits) for y in (24, 25)}

    assign = {}
    for y in (24, 25):
        a = best_iou(gt[y], det[y]).set_index("gt_fid")
        assign[y] = a

    # matcher fids are row positions of the filtered input -> map back to det_id
    fid_to_det = {}
    for y, name in ((24, "before"), (25, "after")):
        loaded = load_polygons(det_paths[y])
        fid_to_det[y] = dict(zip(loaded["source_fid"].astype(int), loaded["det_id"].astype(int)))
    matches = gpd.read_file(mdir / "results" / "matched_boulders.geojson")
    match_pairs = {
        (fid_to_det[24][int(b)], fid_to_det[25][int(a)]): r
        for b, a, r in zip(matches["before_fid"], matches["after_fid"], matches.to_dict("records"))
    }
    det24_partner = {d24: d25 for d24, d25 in match_pairs}
    pool_ids = {y: set(pool[y]["det_id"].astype(int)) for y in (24, 25)}

    labels = load_eye_labels(LABEL_DBS)
    confirmed = labels[labels["y"] == 1][["before_fid", "after_fid"]].drop_duplicates()
    rejected = set(map(tuple, labels[labels["y"] == 0][["before_fid", "after_fid"]].to_numpy()))
    manual = gpd.read_file(MANUAL_3D_MATCHES)
    stage_of = {(int(b), int(a)): s for b, a, s in zip(manual["before_fid"], manual["after_fid"], manual["match_stage"])}

    rows = []
    for bf, af in confirmed.itertuples(index=False):
        r = {"before_fid": int(bf), "after_fid": int(af),
             "region_24": region[24].get(bf, "not_in_gt"), "region_25": region[25].get(af, "not_in_gt"),
             "manual_stage": stage_of.get((int(bf), int(af)), "not_in_current_manual_run")}
        for y, fid in ((24, bf), (25, af)):
            hit = assign[y].loc[fid] if fid in assign[y].index else None
            r[f"iou_{y}"] = float(hit["iou"]) if hit is not None else 0.0
            r[f"det_{y}"] = int(hit["det_id"]) if hit is not None and hit["iou"] >= IOU_FOUND else None
            r[f"found_{y}"] = r[f"det_{y}"] is not None
            r[f"found_lenient_{y}"] = r[f"iou_{y}"] >= IOU_LENIENT
            r[f"in_pool_{y}"] = r[f"found_{y}"] and r[f"det_{y}"] in pool_ids[y]
        r["found_both"] = r["found_24"] and r["found_25"]
        r["found_both_lenient"] = r["found_lenient_24"] and r["found_lenient_25"]
        r["in_pool_both"] = r["in_pool_24"] and r["in_pool_25"]
        pair = (r["det_24"], r["det_25"])
        r["rematched"] = r["found_both"] and pair in match_pairs
        r["det24_matched_elsewhere"] = (
            r["found_24"] and r["det_24"] in det24_partner and not r["rematched"]
        )
        if r["rematched"]:
            m = match_pairs[pair]
            r["pipeline_score"] = m.get("match_score")
            r["pipeline_stage"] = m.get("match_stage")
            r["pipeline_distance_m"] = m.get("distance_m")
        rows.append(r)
    ref = pd.DataFrame(rows)

    # classify every pipeline match by the GT rocks its two detections cover
    det_to_gt = {y: {int(d): int(g) for g, d in zip(assign[y].index, assign[y]["det_id"])
                     if assign[y].loc[g, "iou"] >= IOU_FOUND} for y in (24, 25)}
    confirmed_set = set(map(tuple, confirmed.to_numpy().astype(int)))
    kinds = {"confirmed_pair": 0, "rejected_pair": 0, "both_gt_unlabeled_pair": 0,
             "one_side_not_gt": 0, "neither_side_gt": 0}
    for d24, d25 in match_pairs:
        g24, g25 = det_to_gt[24].get(d24), det_to_gt[25].get(d25)
        if g24 is None and g25 is None:
            kinds["neither_side_gt"] += 1
        elif g24 is None or g25 is None:
            kinds["one_side_not_gt"] += 1
        elif (g24, g25) in confirmed_set:
            kinds["confirmed_pair"] += 1
        elif (g24, g25) in rejected:
            kinds["rejected_pair"] += 1
        else:
            kinds["both_gt_unlabeled_pair"] += 1

    def rate(df, col):
        return {"n": int(len(df)), "hits": int(df[col].sum()), "rate": float(df[col].mean()) if len(df) else None}

    by_region = {}
    for reg in ("train", "valid", "test", "buffer"):
        sub = ref[(ref["region_24"] == reg) & (ref["region_25"] == reg)]
        by_region[reg] = {c: rate(sub, c) for c in ("found_both", "in_pool_both", "rematched")}
    mixed = ref[ref["region_24"] != ref["region_25"]]
    by_region["mixed_regions"] = {c: rate(mixed, c) for c in ("found_both", "in_pool_both", "rematched")}
    by_stage = {s: {c: rate(ref[ref["manual_stage"] == s], c) for c in ("found_both", "rematched")}
                for s in ("stationary", "search")}

    det_quality = {}
    for y in (24, 25):
        g = gt[y].assign(region=region[y].values)
        hits = assign[y][assign[y]["iou"] >= IOU_FOUND]
        g["found"] = g["source_fid"].isin(hits.index)
        dq = {}
        for reg in ("train", "valid", "test", "buffer"):
            sub = g[(g["region"] == reg) & (g.geometry.area >= 1.5)]
            dets_reg = det[y][det[y]["split"] == reg]
            tp = int(sub["found"].sum())
            dq[reg] = {"gt_boulders_ge_1p5m2": int(len(sub)), "found": tp,
                       "recall": tp / len(sub) if len(sub) else None, "detections": int(len(dets_reg))}
        det_quality[str(y)] = dq

    summary = {
        "model": args.model,
        "score_thresh": thresh,
        "min_max_height_m": args.min_max_height,
        "iou_found": IOU_FOUND,
        "n_detections_after_filter": {str(y): int(len(det[y])) for y in (24, 25)},
        "n_in_match_pool_vol_ge_0p5": {str(y): int(len(pool[y])) for y in (24, 25)},
        "pipeline_matches": int(len(match_pairs)),
        "pipeline_match_kinds": kinds,
        "reference_confirmed_pairs": int(len(ref)),
        "reference": {c: rate(ref, c) for c in
                      ("found_24", "found_25", "found_both", "found_both_lenient", "in_pool_both",
                       "rematched", "det24_matched_elsewhere")},
        "reference_by_region": by_region,
        "reference_by_manual_stage": by_stage,
        "detection_recall_all_gt": det_quality,
        "match_summary": json.loads((mdir / "match_summary.json").read_text()),
    }
    ref.to_csv(outdir / f"reference_pairs_t{thresh:g}.csv", index=False)
    (outdir / f"pipeline_metrics_t{thresh:g}.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tile-dir-24", type=Path, required=True)
    parser.add_argument("--tile-dir-25", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--score-thresh", type=float, nargs="+", default=[0.4])
    parser.add_argument("--store-thresh", type=float, default=0.3)
    parser.add_argument("--min-max-height", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stages", default="infer,filter,match,evaluate")
    args = parser.parse_args()
    args.outdir = args.outdir.resolve()
    args.tile_dir_24 = args.tile_dir_24.resolve()
    args.tile_dir_25 = args.tile_dir_25.resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)
    stages = set(args.stages.split(","))

    if "infer" in stages:
        stage_infer(args, args.outdir)
    for t in args.score_thresh:
        det_paths = stage_filter(args, args.outdir, t) if stages & {"filter", "match", "evaluate"} else None
        mdir = stage_match(args.outdir, t, det_paths) if stages & {"match", "evaluate"} else None
        if "evaluate" in stages:
            s = stage_evaluate(args, args.outdir, t, det_paths, mdir)
            ref = s["reference"]
            print(
                f"t={t:g}: {s['pipeline_matches']} pipeline matches; confirmed pairs: found both "
                f"{ref['found_both']['hits']}/{ref['found_both']['n']}, in pool {ref['in_pool_both']['hits']}, "
                f"re-matched {ref['rematched']['hits']} | kinds {s['pipeline_match_kinds']}"
            )


if __name__ == "__main__":
    main()

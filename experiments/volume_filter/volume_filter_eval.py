#!/usr/bin/env python3
"""Does dropping detections with no DSM boulder signal raise COCO scores?

For each run's saved valid/test predictions (``eval_valid_at_best`` /
``eval_test``), every predicted mask is georeferenced and passed through the
matcher's ``extract_surface`` (ring plane fit, height above plane). Filters:

  surface   drop detections where no surface could be computed
            (DSM coverage < 60 % or too few valid ring pixels)
  maxh{t}   surface AND max height above the ring plane >= t m
  vol{v}    surface AND volume >= v m^3

The filter is chosen on **valid** (best segm F1* = 2*AP50*AR100/(AP50+AR100))
and only then applied to **test**.

Example:
  python BoulderCalc/experiments/volume_filter/volume_filter_eval.py \\
    --runs elevation,lr_v2,lr_tile10,rgb
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "BoulderCalc" / "Matching"))
from matching.run_inference_match import mask_to_polygon  # noqa: E402
from matching.surface3d import extract_surface  # noqa: E402

DSM = {
    24: ROOT / "2024" / "Sites1and2_2024_DSM_30mm.tif",
    25: ROOT / "2025" / "25IniSouthDSM.tif",
}
SPLITS = {
    "valid": ("validation_annotations.json", "eval_valid_at_best"),
    "test": ("testing_annotations.json", "eval_test"),
}
MAXH = [0.05, 0.10, 0.15, 0.20, 0.30]
VOL = [0.01, 0.02, 0.05, 0.10, 0.20]


def coco_dir_for(run: str) -> Path:
    name = "coco_strat_crowd" if run == "rgb" else f"coco_strat_crowd_{run}"
    return ROOT / "segmentation" / name


def surface_table(run: str, split: str, cache_dir: Path) -> pd.DataFrame:
    cache = cache_dir / f"{run}_{split}_surfaces.csv"
    if cache.exists():
        return pd.read_csv(cache)
    ann_name, eval_dir = SPLITS[split]
    coco_dir = coco_dir_for(run)
    gt = json.loads((coco_dir / ann_name).read_text())
    images = {im["id"]: im for im in gt["images"]}
    dets = json.loads(
        (ROOT / "segmentation" / f"training_run_strat_crowd_{run}" / eval_dir / "coco_instances_results.json").read_text()
    )
    dsms = {y: rasterio.open(p) for y, p in DSM.items()}
    transforms = {}
    rows = []
    for i, det in enumerate(dets):
        im = images[det["image_id"]]
        year = int(im["file_name"][:2])
        if im["id"] not in transforms:
            split_dir = {"valid": "valid", "test": "test"}[split]
            with rasterio.open(coco_dir / split_dir / im["file_name"]) as src:
                transforms[im["id"]] = src.transform
        mask = mask_utils.decode(det["segmentation"]).astype(bool)
        poly = mask_to_polygon(mask, transforms[im["id"]])
        rec = extract_surface(dsms[year], poly) if poly is not None else None
        rows.append(
            {
                "det_index": i,
                "image_id": det["image_id"],
                "score": det["score"],
                "area_m2": poly.area if poly is not None else 0.0,
                "has_surface": bool(rec is not None and rec.has_surface),
                "coverage": rec.coverage if rec is not None else 0.0,
                "max_height": rec.max_height if rec is not None else np.nan,
                "volume": rec.volume if rec is not None else np.nan,
            }
        )
    for ds in dsms.values():
        ds.close()
    df = pd.DataFrame(rows)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def evaluate(gt: COCO, dets: list[dict], iou_type: str = "segm") -> tuple[dict, COCOeval | None]:
    if not dets:
        return {"AP": 0.0, "AP50": 0.0, "AR100": 0.0, "F1*": 0.0}, None
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, iou_type)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    ap, ap50, ar100 = (100 * ev.stats[0], 100 * ev.stats[1], 100 * ev.stats[8])
    f1 = 2 * ap50 * ar100 / (ap50 + ar100) if ap50 + ar100 > 0 else 0.0
    return {"AP": ap, "AP50": ap50, "AR100": ar100, "F1*": f1}, ev


def tp_flags(ev: COCOeval, dets: list[dict]) -> np.ndarray:
    """1 = TP, 0 = FP, -1 = matched a crowd/ignore region, at IoU 0.5 (all areas, 100 dets)."""
    flag = np.full(len(dets), -2, dtype=int)
    id_to_idx = {d["id"]: i for i, d in enumerate(ev.cocoDt.dataset["annotations"])}
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[0] or e["maxDet"] != 100:
            continue
        for k, dt_id in enumerate(e["dtIds"]):
            i = id_to_idx[dt_id]
            if e["dtIgnore"][0, k]:
                flag[i] = -1
            else:
                flag[i] = 1 if e["dtMatches"][0, k] > 0 else 0
    return flag


def filters(df: pd.DataFrame) -> dict[str, np.ndarray]:
    surf = df["has_surface"].to_numpy(bool)
    mh = df["max_height"].to_numpy(float)
    vol = df["volume"].to_numpy(float)
    out = {"none": np.ones(len(df), bool), "surface": surf}
    for t in MAXH:
        out[f"maxh{t:g}"] = surf & (np.nan_to_num(mh) >= t)
    for v in VOL:
        out[f"vol{v:g}"] = surf & (np.nan_to_num(vol) >= v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="elevation,lr_v2,lr_tile10,rgb")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "segmentation" / "experiments" / "volume_filter")
    args = parser.parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep_rows, summary, det_rows = [], {}, []
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        run_dir = ROOT / "segmentation" / f"training_run_strat_crowd_{run}"
        if not (run_dir / "eval_test" / "coco_instances_results.json").exists():
            print(f"[skip] {run}: no test predictions yet")
            continue
        per_split = {}
        for split, (ann_name, eval_dir) in SPLITS.items():
            df = surface_table(run, split, out_dir / "cache")
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO(str(coco_dir_for(run) / ann_name))
            dets = json.loads((run_dir / eval_dir / "coco_instances_results.json").read_text())
            _, ev = evaluate(gt, dets)
            df["tp"] = tp_flags(ev, dets)
            det_rows.append(df.assign(run=run, split=split))
            per_split[split] = {}
            for name, keep in filters(df).items():
                kept = [d for d, k in zip(dets, keep) if k]
                m, _ = evaluate(gt, kept)
                mb, _ = evaluate(gt, kept, "bbox")
                per_split[split][name] = m
                sweep_rows.append(
                    {
                        "run": run,
                        "split": split,
                        "filter": name,
                        "kept_frac": float(keep.mean()),
                        **{f"segm_{k}": v for k, v in m.items()},
                        **{f"bbox_{k}": v for k, v in mb.items()},
                    }
                )
        best = max(per_split["valid"], key=lambda n: per_split["valid"][n]["F1*"])
        summary[run] = {
            "chosen_on_valid": best,
            "valid_none": per_split["valid"]["none"],
            "valid_chosen": per_split["valid"][best],
            "test_none": per_split["test"]["none"],
            "test_chosen": per_split["test"][best],
            "test_surface_only": per_split["test"]["surface"],
        }
        print(
            f"{run:10s} chosen={best:9s} test segm AP50 {summary[run]['test_none']['AP50']:.1f}->"
            f"{summary[run]['test_chosen']['AP50']:.1f}  AR100 {summary[run]['test_none']['AR100']:.1f}->"
            f"{summary[run]['test_chosen']['AR100']:.1f}  F1* {summary[run]['test_none']['F1*']:.1f}->"
            f"{summary[run]['test_chosen']['F1*']:.1f}"
        )

    pd.DataFrame(sweep_rows).to_csv(out_dir / "filter_sweep.csv", index=False)
    if det_rows:
        pd.concat(det_rows).to_csv(out_dir / "detections_with_surface.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

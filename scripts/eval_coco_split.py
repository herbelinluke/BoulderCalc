#!/usr/bin/env python3
"""COCO-evaluate a trained checkpoint on one split (default: test).

Uses the same dataset registration, 4-band mapper and evaluator (AP + AR) as
train_boulder_local.py, and writes ``metrics_{split}.json`` next to the model.
Also reports F1* = harmonic mean of AP50 and AR100 per IoU type.

Example:
  python BoulderCalc/scripts/eval_coco_split.py \\
    --dataset-dir segmentation/coco_dataset_local_relief_v2 \\
    --run-dir segmentation/training_run_local_relief_v2 --four-band
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from detectron2.checkpoint import DetectionCheckpointer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_boulder_local import BoulderTrainer, build_cfg, register_datasets  # noqa: E402

SPLIT_NAMES = {"train": "boulder_train", "valid": "boulder_valid", "test": "boulder_test"}


def f1_star(metrics: dict) -> float:
    ap50, ar100 = metrics.get("AP50", 0.0), metrics.get("AR100", 0.0)
    return 2 * ap50 * ar100 / (ap50 + ar100) if ap50 + ar100 > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Non-augmented COCO dir.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Default: model_best.pth in --run-dir if present, else model_final.pth.",
    )
    parser.add_argument("--split", choices=sorted(SPLIT_NAMES), default="test")
    parser.add_argument("--four-band", action="store_true")
    parser.add_argument("--image-size", type=int, default=2000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()

    weights = args.weights
    if weights is None:
        best = args.run_dir / "model_best.pth"
        weights = best if best.exists() else args.run_dir / "model_final.pth"

    class_names = register_datasets(args.dataset_dir)
    out_dir = args.run_dir / f"eval_{args.split}"
    cfg = build_cfg(
        args.dataset_dir,
        out_dir,
        max_iter=1,
        batch_size=1,
        num_workers=2,
        device=args.device,
        num_classes=len(class_names),
        four_band=args.four_band,
        image_size=args.image_size,
        eval_during_train=False,
    )
    dataset_name = SPLIT_NAMES[args.split]
    cfg.DATASETS.TEST = (dataset_name,)

    BoulderTrainer.four_band = args.four_band
    model = BoulderTrainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(weights))
    model.eval()
    evaluator = BoulderTrainer.build_evaluator(cfg, dataset_name, str(out_dir))
    results = BoulderTrainer.test(cfg, model, evaluators=[evaluator])

    summary = {
        "weights": str(weights),
        "dataset_dir": str(args.dataset_dir),
        "split": args.split,
        **{iou: {**results[iou], "F1*": f1_star(results[iou])} for iou in ("bbox", "segm") if iou in results},
    }
    out_path = args.run_dir / f"metrics_{args.split}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for iou in ("bbox", "segm"):
        if iou in summary:
            m = summary[iou]
            print(f"{iou}: AP {m['AP']:.1f}  AP50 {m['AP50']:.1f}  AR100 {m['AR100']:.1f}  F1* {m['F1*']:.1f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Diff a training run's setup and metrics against a reference run.

Compares ``training_run_provenance.json`` (command flags, dataset summary,
resample parent flags), headline test/valid metrics, and the periodic
validation curve in ``metrics.json``. Optionally fingerprints band 4 of
local-relief tiles so you can tell which relief encoding built them.

Example (from project root)::

  python BoulderCalculator/experiments/geo_splits/compare_run_setup.py \\
      --reference BoulderCalculator/experiments/geo_splits/reference_runs/training_run_coastal_rgb_relief \\
      --candidate segmentation/training_run_geo_stratified_coastal_rgb_local_relief_balanced \\
      --tiles segmentation/tiling_rgb_dsm_local_relief_25

Band-4 fingerprint (same 25_04_35 / 25_11_14 tiles, see reference_runs/README.md):
  opening 5 m + fixed 0.5 m clip, positive-only  -> median ~35, zero fraction ~0.1-0.2
  gaussian sigma 10 m + percentile stretch        -> median ~125-160, almost no zeros
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HEADLINE = ("AP", "AP50", "AR100", "ARm", "ARl")
IGNORED_FLAGS = {"device", "num_workers", "dataset_dir", "output_dir"}


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def segm(metrics: dict | None) -> dict:
    if not metrics:
        return {}
    if "metrics" in metrics:
        metrics = metrics["metrics"]
    return metrics.get("segm", {})


def val_curve(run_dir: Path) -> list[tuple[int, float, float]]:
    path = run_dir / "metrics.json"
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "segm/AP50" in r:
                rows.append((r["iteration"], r["segm/AP50"], r.get("segm/AR100", float("nan"))))
    return rows


def print_diff(title: str, ref: dict, cand: dict, skip: set[str] = frozenset()) -> None:
    keys = sorted((set(ref) | set(cand)) - skip)
    diffs = [(k, ref.get(k, "<missing>"), cand.get(k, "<missing>")) for k in keys if ref.get(k) != cand.get(k)]
    print(f"\n== {title}: {'identical' if not diffs else f'{len(diffs)} difference(s)'}")
    for k, a, b in diffs:
        print(f"  {k}:\n    reference: {a}\n    candidate: {b}")


def band4_fingerprint(tile_dir: Path, limit: int) -> None:
    import numpy as np
    import rasterio

    tiles = sorted(p for p in tile_dir.glob("*.tif") if not p.name.endswith(".aux.xml"))[:limit]
    print(f"\n== Band-4 fingerprint: {tile_dir} ({len(tiles)} tiles)")
    prov = load_json(tile_dir / "tiling_provenance.json")
    if prov:
        flags = {k: v for k, v in prov.get("flags", {}).items() if "relief" in k or k == "dsm_mode"}
        print(f"  provenance flags: {flags}")
        print(f"  provenance created: {prov.get('created_utc')}")
    else:
        print("  no tiling_provenance.json (encoding unknown; rely on stats below)")
    for t in tiles:
        with rasterio.open(t) as src:
            if src.count < 4:
                print(f"  {t.name}: only {src.count} bands")
                continue
            b4 = src.read(4)
        p10, p50, p90 = np.percentile(b4, [10, 50, 90])
        print(
            f"  {t.name}: mean {b4.mean():6.1f}  p10/p50/p90 {p10:5.0f}/{p50:5.0f}/{p90:5.0f}"
            f"  zero {np.mean(b4 == 0):.2f}  sat255 {np.mean(b4 == 255):.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, required=True, help="Reference run dir")
    ap.add_argument("--candidate", type=Path, help="Run dir to compare against the reference")
    ap.add_argument("--tiles", type=Path, nargs="*", default=[], help="4-band tile dirs to fingerprint")
    ap.add_argument("--max-tiles", type=int, default=5)
    args = ap.parse_args()

    ref_prov = load_json(args.reference / "training_run_provenance.json") or {}
    if args.candidate:
        cand_prov = load_json(args.candidate / "training_run_provenance.json") or {}
        print_diff("Training flags", ref_prov.get("flags", {}), cand_prov.get("flags", {}), IGNORED_FLAGS)
        print_diff("Dataset summary", ref_prov.get("dataset_summary", {}), cand_prov.get("dataset_summary", {}))
        ref_parent = (ref_prov.get("parents") or [{}])[0]
        cand_parent = (cand_prov.get("parents") or [{}])[0]
        print_diff(
            "Dataset parent (resample) flags",
            {"parent_tool": ref_parent.get("parent_tool"), **(ref_parent.get("parent_flags") or {})},
            {"parent_tool": cand_parent.get("parent_tool"), **(cand_parent.get("parent_flags") or {})},
            {"audit_dir", "tile_extents"},
        )

        print("\n== Headline segm metrics (reference -> candidate)")
        for name in ("metrics_test.json", "metrics_valid_at_best.json"):
            a = segm(load_json(args.reference / name))
            b = segm(load_json(args.candidate / name))
            parts = [f"{k} {a.get(k, float('nan')):.1f}->{b.get(k, float('nan')):.1f}" for k in HEADLINE]
            print(f"  {name:28s} " + "  ".join(parts))

        print("\n== Periodic validation segm AP50 / AR100 (reference | candidate)")
        ra, rb = val_curve(args.reference), val_curve(args.candidate)
        for i in range(max(len(ra), len(rb))):
            a = f"it {ra[i][0]:5d} {ra[i][1]:5.1f} {ra[i][2]:5.1f}" if i < len(ra) else " " * 22
            b = f"it {rb[i][0]:5d} {rb[i][1]:5.1f} {rb[i][2]:5.1f}" if i < len(rb) else ""
            print(f"  {a} | {b}")

    for tile_dir in args.tiles:
        band4_fingerprint(tile_dir, args.max_tiles)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure how much boulder signal survives in local-relief band 4.

For every trainable annotated boulder (Class 0, area >= --min-area-m2) in the
COCO tile set, compares the boulder against a ring of surrounding ground
(--ring-m wide, other annotations excluded) under each combination of

  background  legacy10 (pre-fix code: DSM nodata blurred as -32767),
              tile{R}  (Gaussian of the tile's own DSM, nodata ignored),
              full{R}  (Gaussian of the whole DSM, see build_full_background)
  scale       percentile (per-tile p2-p98), linear3 (fixed ±3 m clip),
              asinh025 / asinh05 / asinh1 (fixed asinh, soft 0.25 / 0.5 / 1 m,
              max 10 m)

Per boulder it records relief contrast (m), band-4 contrast (grey levels),
band saturation, and the terrain context: DSM p98-p2 within ±10 m of the
boulder (flat < 2 m, moderate 2-5 m, steep > 5 m). It also measures the
relief / band-4 jump across shared edges of adjacent tiles, and checks the
coarse full-DSM background against an exact full-resolution padded Gaussian.

Run from the project root:
  python BoulderCalculator/experiments/local_relief/relief_band_quality.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import fiona
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import box, mapping, shape
from shapely.strtree import STRtree

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from build_rgb_dsm_tiles import (  # noqa: E402
    build_full_background,
    compute_local_relief,
    default_background_path,
    default_dsm,
    gaussian_ignore_nan,
    keys_from_coco,
    relief_to_uint8,
    warp_dem_to_tile,
    warp_to_tile,
)
from gpkg_to_coco import parse_class_value, resolve_tile_path  # noqa: E402

DEFAULT_SCALES = "percentile,linear3,asinh0.25_10,asinh0.5_10,asinh1_10"
CONTEXT_BINS = ((0.0, 2.0, "flat <2 m"), (2.0, 5.0, "moderate 2-5 m"), (5.0, 1e9, "steep >5 m"))
WEAK_LEVELS = 8

_ANN: dict[int, tuple[list, list, STRtree]] = {}
_CFG: dict = {}


def scale_band(relief: np.ndarray, scale: str) -> np.ndarray:
    """``percentile`` | ``linear{M}`` (fixed ±M m clip) | ``asinh{soft}_{max}`` (metres)."""
    if scale == "percentile":
        return relief_to_uint8(relief, "percentile")
    if scale.startswith("linear"):
        max_m = float(scale[len("linear"):])
        valid = np.isfinite(relief)
        scaled = np.where(valid, 0.5 + relief / (2.0 * max_m), 0.5)
        return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    if scale.startswith("asinh"):
        soft, max_m = (float(v) for v in scale[len("asinh"):].split("_"))
        return relief_to_uint8(relief, "asinh", soft_m=soft, max_m=max_m)
    raise ValueError(f"Unknown scale spec: {scale}")


def legacy_band(dem: np.ndarray, pixel_size: float, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the pre-fix pipeline: nodata stays -32767 and is blurred."""
    dem = np.where(np.isfinite(dem), dem, -32767.0).astype(np.float32)
    relief = dem - gaussian_filter(dem, sigma=max(1.0, radius_m / pixel_size))
    lo, hi = np.percentile(relief, [2, 98])
    band = np.clip((relief - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return relief, band


def load_annotations(gpkg: Path, dst_crs) -> tuple[list, list, STRtree]:
    geoms, classes = [], []
    with fiona.open(gpkg) as src:
        src_crs = src.crs_wkt
        for feat in src:
            if feat.geometry is None:
                continue
            geom = shape(feat.geometry)
            if geom.is_empty:
                continue
            geoms.append(shape(transform_geom(src_crs, dst_crs, mapping(geom))).buffer(0))
            classes.append(parse_class_value(feat["properties"].get("Class")))
    return geoms, classes, STRtree(geoms)


def init_worker(cfg: dict) -> None:
    _CFG.update(cfg)
    for year, (gpkg, crs_wkt) in cfg["annotations"].items():
        _ANN[year] = load_annotations(Path(gpkg), crs_wkt)


def edges(arr: np.ndarray) -> dict[str, np.ndarray]:
    return {"top": arr[0].copy(), "bottom": arr[-1].copy(), "left": arr[:, 0].copy(), "right": arr[:, -1].copy()}


def process_tile(task: tuple[int, str]) -> dict:
    year, key = task
    cfg = _CFG
    ortho_path = resolve_tile_path(Path(cfg["ortho_dir"]), key, year)
    dsm_path = Path(cfg["dsm"][year])
    dem, profile = warp_dem_to_tile(ortho_path, dsm_path)
    transform = profile["transform"]
    px = abs(transform.a)
    height, width = dem.shape
    valid = np.isfinite(dem)

    reliefs: dict[str, np.ndarray] = {}
    bands: dict[tuple[str, str], np.ndarray] = {}
    for r in cfg["radii"]:
        reliefs[f"tile{r:g}"] = compute_local_relief(dem, pixel_size=px, radius_m=r)
        bg = warp_to_tile(ortho_path, Path(cfg["backgrounds"][year][r]))[0]
        reliefs[f"full{r:g}"] = compute_local_relief(dem, pixel_size=px, radius_m=r, background=bg)
    for name, relief in reliefs.items():
        for scale in cfg["scales"]:
            bands[(name, scale)] = scale_band(relief, scale)
    legacy_r = cfg["radii"][0]
    if valid.all():
        reliefs["legacy10"] = reliefs[f"tile{legacy_r:g}"]
        bands[("legacy10", "percentile")] = bands[(f"tile{legacy_r:g}", "percentile")]
    else:
        reliefs["legacy10"], bands[("legacy10", "percentile")] = legacy_band(dem, px, legacy_r)

    bounds = rasterio.transform.array_bounds(height, width, transform)
    tile_box = box(*bounds)
    geoms, classes, tree = _ANN[year]
    idx = [i for i in tree.query(tile_box) if geoms[i].intersects(tile_box)]
    all_ann = [geoms[i].intersection(tile_box) for i in idx]
    any_ann = (
        rasterize(all_ann, out_shape=(height, width), transform=transform, fill=0, default_value=1).astype(bool)
        if all_ann
        else np.zeros((height, width), dtype=bool)
    )

    ring_px = cfg["ring_m"] / px
    ctx_px = int(round(10.0 / px))
    rows = []
    for i in idx:
        if classes[i] != 0 or geoms[i].area < cfg["min_area_m2"]:
            continue
        geom = geoms[i].intersection(tile_box)
        if geom.is_empty or geom.area < 0.25:
            continue
        inside = rasterize([geom], out_shape=(height, width), transform=transform, fill=0, default_value=1).astype(bool)
        rr, cc = np.nonzero(inside)
        if rr.size < 20:
            continue
        pad = int(ring_px) + 2
        r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, height)
        c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, width)
        win = (slice(r0, r1), slice(c0, c1))
        ins = inside[win] & valid[win]
        ring = (distance_transform_edt(~inside[win]) <= ring_px) & ~any_ann[win] & valid[win]
        if ins.sum() < 20 or ring.sum() < 20:
            continue
        cr, cc_ = int(rr.mean()), int(cc.mean())
        ctx = dem[max(cr - ctx_px, 0): cr + ctx_px, max(cc_ - ctx_px, 0): cc_ + ctx_px]
        ctx = ctx[np.isfinite(ctx)]
        context_m = float(np.percentile(ctx, 98) - np.percentile(ctx, 2)) if ctx.size else float("nan")
        row = {
            "year": year,
            "tile": key,
            "boulder": int(i),
            "area_m2": round(float(geoms[i].area), 3),
            "context_m": round(context_m, 3),
            "tile_nodata": round(float(1 - valid.mean()), 4),
        }
        for name, relief in reliefs.items():
            sub = relief[win]
            row[f"{name}_relief_m"] = float(np.median(sub[ins]) - np.median(sub[ring]))
            row[f"{name}_ring_m"] = float(np.median(sub[ring]))
        for (name, scale), band in bands.items():
            sub = band[win].astype(np.float32)
            row[f"{name}_{scale}_levels"] = float(np.median(sub[ins]) - np.median(sub[ring]))
            vals = sub[ins]
            row[f"{name}_{scale}_sat"] = float(np.mean((vals <= 0) | (vals >= 255)))
        rows.append(row)

    return {
        "year": year,
        "tile": key,
        "bounds": bounds,
        "px": px,
        "rows": rows,
        "relief_edges": {name: edges(rel) for name, rel in reliefs.items()},
        "band_edges": {f"{n}_{s}": edges(b) for (n, s), b in bands.items()},
    }


def seam_stats(results: list[dict]) -> dict[str, dict[str, float]]:
    """Mean |a - b| between facing edges of adjacent tiles (same year)."""
    diffs: dict[str, list[float]] = {}
    by_year: dict[int, list[dict]] = {}
    for res in results:
        by_year.setdefault(res["year"], []).append(res)
    pairs = 0
    for tiles in by_year.values():
        for a in tiles:
            tol = a["px"] * 0.5
            ax0, ay0, ax1, ay1 = a["bounds"]
            for b in tiles:
                bx0, by0, bx1, by1 = b["bounds"]
                if abs(ax1 - bx0) < tol and abs(ay1 - by1) < tol and abs(ay0 - by0) < tol:
                    sides = ("right", "left")
                elif abs(ay0 - by1) < tol and abs(ax0 - bx0) < tol and abs(ax1 - bx1) < tol:
                    sides = ("bottom", "top")
                else:
                    continue
                pairs += 1
                for kind in ("relief_edges", "band_edges"):
                    for name in a[kind]:
                        ea = a[kind][name][sides[0]].astype(np.float64)
                        eb = b[kind][name][sides[1]].astype(np.float64)
                        ok = np.isfinite(ea) & np.isfinite(eb)
                        if ok.sum():
                            diffs.setdefault(f"{kind[:-6]}:{name}", []).append(float(np.mean(np.abs(ea[ok] - eb[ok]))))
    return {"pairs": pairs, **{k: {"mean": float(np.mean(v)), "p90": float(np.percentile(v, 90))} for k, v in diffs.items()}}


def exactness_check(ortho_path: Path, dsm_path: Path, radius_m: float, background_path: Path) -> dict:
    """Coarse full-DSM background vs exact full-res Gaussian on a 4-sigma padded window."""
    dem, profile = warp_dem_to_tile(ortho_path, dsm_path)
    px = abs(profile["transform"].a)
    approx = warp_to_tile(ortho_path, background_path)[0]
    pad = 4.0 * radius_m
    with rasterio.open(ortho_path) as o:
        b = o.bounds
    with rasterio.open(dsm_path) as dsm:
        win = from_bounds(b.left - pad, b.bottom - pad, b.right + pad, b.top + pad, dsm.transform)
        big = dsm.read(1, window=win, boundless=True, masked=True, fill_value=dsm.nodata)
        big = big.astype(np.float32).filled(np.nan)
        win_transform = dsm.window_transform(win)
    exact_big = gaussian_ignore_nan(big, radius_m / px)
    exact = np.full(dem.shape, np.nan, dtype=np.float32)
    rasterio.warp.reproject(
        exact_big, exact, src_transform=win_transform, src_crs=profile["crs"], src_nodata=np.nan,
        dst_transform=profile["transform"], dst_crs=profile["crs"], dst_nodata=np.nan,
        resampling=rasterio.enums.Resampling.bilinear,
    )
    diff = (approx - exact)[np.isfinite(approx) & np.isfinite(exact) & np.isfinite(dem)]
    tile_bg = gaussian_ignore_nan(dem, radius_m / px)
    tdiff = (tile_bg - exact)[np.isfinite(tile_bg) & np.isfinite(exact) & np.isfinite(dem)]
    return {
        "tile": ortho_path.name,
        "radius_m": radius_m,
        "full_vs_exact_rms_m": float(np.sqrt(np.mean(diff**2))),
        "full_vs_exact_max_m": float(np.max(np.abs(diff))),
        "tile_vs_exact_rms_m": float(np.sqrt(np.mean(tdiff**2))),
        "tile_vs_exact_max_m": float(np.max(np.abs(tdiff))),
    }


def summarize(rows: list[dict], names: list[str], all_scales: list[str]) -> list[dict]:
    out = []
    for lo, hi, label in CONTEXT_BINS + ((0.0, 1e9, "all"),):
        sel = [r for r in rows if lo <= r["context_m"] < hi]
        if not sel:
            continue
        for name in names:
            scales = ("percentile",) if name == "legacy10" else all_scales
            rel = np.array([r[f"{name}_relief_m"] for r in sel])
            ring = np.array([abs(r[f"{name}_ring_m"]) for r in sel])
            for scale in scales:
                lev = np.array([r[f"{name}_{scale}_levels"] for r in sel])
                sat = np.array([r[f"{name}_{scale}_sat"] for r in sel])
                with np.errstate(divide="ignore", invalid="ignore"):
                    per_m = lev / rel
                per_m = per_m[np.isfinite(per_m) & (rel > 0.1)]
                out.append({
                    "context": label,
                    "n": len(sel),
                    "background": name,
                    "scale": scale,
                    "median_relief_m": round(float(np.median(rel)), 3),
                    "median_abs_ring_m": round(float(np.median(ring)), 3),
                    "median_levels": round(float(np.median(lev)), 1),
                    "pct_weak": round(float(np.mean(lev < WEAK_LEVELS) * 100), 1),
                    "pct_saturated_px": round(float(np.mean(sat) * 100), 2),
                    "levels_per_m_cv": round(float(np.std(per_m) / np.mean(per_m)), 2) if per_m.size else None,
                })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", type=Path, default=Path("segmentation/coco_dataset_both_13"))
    parser.add_argument("--ortho-dir", type=Path, default=Path("segmentation/tiling"))
    parser.add_argument("--annotations-dir", type=Path, default=Path("segmentation/annotations"))
    parser.add_argument("--radii", default="10,3", help="Gaussian sigmas (m); first is the legacy one.")
    parser.add_argument(
        "--scales",
        default=DEFAULT_SCALES,
        help="Comma-separated: percentile, linear{M}, asinh{soft}_{max} (metres).",
    )
    parser.add_argument("--skip-exact-check", action="store_true")
    parser.add_argument("--min-area-m2", type=float, default=1.5)
    parser.add_argument("--ring-m", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-tiles", type=int, default=0, help="Debug: limit tiles per year.")
    parser.add_argument("--tiles", default="", help="Debug: only these tiles, e.g. 24:08_37,25:04_35")
    parser.add_argument("--exact-check-tile", default="24:08_37")
    parser.add_argument("--output-dir", type=Path, default=Path("segmentation/experiments/relief_band_quality"))
    args = parser.parse_args()

    radii = [float(r) for r in args.radii.split(",")]
    dsm = {y: str(default_dsm(Path("."), y)) for y in (24, 25)}
    backgrounds = {}
    for y in (24, 25):
        backgrounds[y] = {}
        for r in radii:
            path = default_background_path(Path(dsm[y]), r)
            build_full_background(Path(dsm[y]), r, path)
            backgrounds[y][r] = str(path)

    tasks = []
    annotations = {}
    picked = [t.split(":") for t in args.tiles.split(",") if t.strip()]
    for y in (24, 25):
        keys = keys_from_coco(args.coco, y)
        if picked:
            keys = [k for py, k in picked if int(py) == y] or keys[:1]
        if args.max_tiles:
            keys = keys[: args.max_tiles]
        for k in keys:
            try:
                resolve_tile_path(args.ortho_dir, k, y)
            except FileNotFoundError:
                print(f"[skip] {y} {k}: ortho tile not found", flush=True)
                continue
            tasks.append((y, k))
        with rasterio.open(resolve_tile_path(args.ortho_dir, keys[0], y)) as o:
            annotations[y] = (str(args.annotations_dir / f"july14_{y}.gpkg"), o.crs.to_wkt())

    cfg = {
        "ortho_dir": str(args.ortho_dir),
        "dsm": dsm,
        "backgrounds": backgrounds,
        "radii": radii,
        "scales": [s.strip() for s in args.scales.split(",") if s.strip()],
        "annotations": annotations,
        "min_area_m2": args.min_area_m2,
        "ring_m": args.ring_m,
    }
    t0 = time.time()
    results = []
    pool = Pool(args.workers, initializer=init_worker, initargs=(cfg,))
    try:
        for n, res in enumerate(pool.imap_unordered(process_tile, tasks), 1):
            results.append(res)
            print(f"[{n}/{len(tasks)}] {res['year']} {res['tile']}: {len(res['rows'])} boulders "
                  f"({time.time() - t0:.0f}s)", flush=True)
    finally:
        pool.close()
        pool.join()

    rows = [r for res in results for r in res["rows"]]
    if not rows:
        raise SystemExit("No trainable boulders found in the selected tiles.")
    names = ["legacy10"] + [f"{kind}{r:g}" for r in radii for kind in ("tile", "full")]
    summary = summarize(rows, names, cfg["scales"])
    seams = seam_stats(results)

    exact = []
    if not args.skip_exact_check:
        ey, ek = args.exact_check_tile.split(":")
        exact = [
            exactness_check(resolve_tile_path(args.ortho_dir, ek, int(ey)), Path(dsm[int(ey)]), r,
                            Path(backgrounds[int(ey)][r]))
            for r in radii
        ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "boulders.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(args.output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output_dir / "summary.json").write_text(
        json.dumps({"tiles": len(results), "boulders": len(rows), "seams": seams, "exactness": exact,
                    "config": {k: v for k, v in cfg.items() if k != "annotations"}}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"tiles": len(results), "boulders": len(rows), "exactness": exact}, indent=2))
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()

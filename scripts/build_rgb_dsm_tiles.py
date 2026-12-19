#!/usr/bin/env python3
"""Clip DSM to each ortho tile grid and write 4-band RGB+DSM GeoTIFFs.

Band order:
  1-3  RGB from the orthomosaic tile (uint8)
  4    DSM warped to the ortho grid, scaled to uint8

DSM scaling modes:
  elevation     per-tile 2–98 percentile stretch of absolute elevation (default)
  local_relief  DSM minus Gaussian-smoothed DSM (sigma = --relief-radius-m), then
                scaled to uint8 by --relief-scale:
                  percentile  per-tile 2–98 percentile stretch (default)
                  asinh       fixed signed asinh curve shared by all tiles: 0 m -> 127,
                              ~linear within ±--relief-soft-m, compressed (never
                              clipped) out to ±--relief-max-m

Local-relief background (--relief-background):
  tile  Gaussian of the tile's own DSM (default; reflects at tile edges)
  full  Gaussian of the whole DSM on a coarse grid (cached under
        segmentation/dsm_background/), resampled onto each tile; continuous
        across tile seams

DSM nodata pixels are ignored by the Gaussian and written as zero relief.

Run from the project root (directory that contains ``segmentation/`` and
``2024/`` / ``2025/``). Paths are relative so the same commands work on
Linux and Windows.

Example:
  python BoulderCalculator/scripts/build_rgb_dsm_tiles.py --year 25
  python BoulderCalculator/scripts/build_rgb_dsm_tiles.py --year 24 --tile-keys 14_15,15_10
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpkg_to_coco import TILES_24, TILES_25, resolve_tile_path, tile_filename  # noqa: E402
from skip_existing import add_force_argument, should_skip_file  # noqa: E402


def fill_dem(dem: np.ndarray) -> np.ndarray:
    dem = dem.astype(np.float32)
    if not np.any(np.isfinite(dem)):
        return np.zeros_like(dem, dtype=np.float32)
    fill = float(np.nanmedian(dem[np.isfinite(dem)]))
    return np.where(np.isfinite(dem), dem, fill)


def gaussian_ignore_nan(dem: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian smooth that ignores NaN pixels (normalized convolution)."""
    valid = np.isfinite(dem)
    if valid.all():
        return gaussian_filter(dem.astype(np.float32), sigma=sigma_px)
    weight = gaussian_filter(valid.astype(np.float32), sigma=sigma_px)
    total = gaussian_filter(np.where(valid, dem, 0.0).astype(np.float32), sigma=sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 1e-4, total / weight, np.nan).astype(np.float32)


def compute_local_relief(
    dem: np.ndarray,
    pixel_size: float,
    radius_m: float = 10.0,
    background: np.ndarray | None = None,
) -> np.ndarray:
    """DSM minus Gaussian background (metres). NaN where the DSM has no data.

    ``background`` overrides the per-tile Gaussian (e.g. from the full DSM).
    """
    dem = dem.astype(np.float32)
    if background is None:
        background = gaussian_ignore_nan(dem, max(1.0, radius_m / pixel_size))
    return dem - background


def relief_to_uint8(
    relief: np.ndarray,
    scale: str = "percentile",
    soft_m: float = 0.5,
    max_m: float = 10.0,
) -> np.ndarray:
    valid = np.isfinite(relief)
    if scale == "percentile":
        if not valid.any():
            return np.full(relief.shape, 127, dtype=np.uint8)
        lo, hi = np.percentile(relief[valid], [2, 98])
        span = max(hi - lo, 1e-6)
        scaled = (relief - lo) / span
        neutral = -lo / span
    elif scale == "asinh":
        scaled = 0.5 + 0.5 * np.arcsinh(relief / soft_m) / np.arcsinh(max_m / soft_m)
        neutral = 0.5
    else:
        raise ValueError(f"Unknown relief scale: {scale}")
    scaled = np.where(valid, scaled, neutral)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def warp_to_tile(ortho_path: Path, src_path: Path) -> tuple[np.ndarray, rasterio.profiles.Profile]:
    """Bilinear-warp band 1 of ``src_path`` onto the ortho tile grid; nodata -> NaN."""
    with rasterio.open(ortho_path) as ortho:
        out = np.full((ortho.height, ortho.width), np.nan, dtype=np.float32)
        with rasterio.open(src_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=out,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=ortho.transform,
                dst_crs=ortho.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        return out, ortho.profile.copy()


def warp_dem_to_tile(ortho_path: Path, dsm_path: Path) -> tuple[np.ndarray, rasterio.profiles.Profile]:
    return warp_to_tile(ortho_path, dsm_path)


def default_background_path(dsm_path: Path, radius_m: float) -> Path:
    return Path("segmentation/dsm_background") / f"{dsm_path.stem}_sigma{radius_m:g}m.tif"


def build_full_background(
    dsm_path: Path,
    radius_m: float,
    out_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Gaussian background of the whole DSM, computed on a grid of ~radius/8 cells.

    The Gaussian removes everything finer than ~sigma, so averaging the DSM
    down to sigma/8 before smoothing changes the result by millimetres while
    keeping memory small (a full-resolution float32 copy of the 2024 DSM is
    ~10 GB).
    """
    if out_path.exists() and not force:
        return out_path
    with rasterio.open(dsm_path) as dsm:
        factor = max(1, int(round((radius_m / 8.0) / abs(dsm.transform.a))))
        height = math.ceil(dsm.height / factor)
        width = math.ceil(dsm.width / factor)
        coarse = dsm.read(
            1, out_shape=(height, width), resampling=Resampling.average, masked=True
        )
        transform = dsm.transform * Affine.scale(dsm.width / width, dsm.height / height)
        crs = dsm.crs
    coarse = coarse.astype(np.float32).filled(np.nan)
    background = gaussian_ignore_nan(coarse, radius_m / abs(transform.a))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
        compress="deflate",
    ) as out:
        out.write(background, 1)
        out.update_tags(dsm=str(dsm_path), sigma_m=str(radius_m), cell_m=str(abs(transform.a)))
    return out_path


def elevation_to_uint8(dem: np.ndarray) -> np.ndarray:
    valid = np.isfinite(dem)
    if not valid.any():
        return np.zeros(dem.shape, dtype=np.uint8)
    lo, hi = np.percentile(dem[valid], [2, 98])
    scaled = (fill_dem(dem) - lo) / max(hi - lo, 1e-6)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def read_rgb_uint8(ortho_path: Path) -> np.ndarray:
    with rasterio.open(ortho_path) as ds:
        if ds.count < 3:
            raise ValueError(f"{ortho_path} has {ds.count} bands; need RGB")
        rgb = ds.read([1, 2, 3])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_rgb_dsm_tile(
    ortho_path: Path,
    dsm_path: Path,
    output_path: Path,
    dsm_mode: str,
    relief_radius_m: float,
    relief_scale: str = "percentile",
    relief_soft_m: float = 0.5,
    relief_max_m: float = 10.0,
    background_path: Path | None = None,
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = read_rgb_uint8(ortho_path)
    dem, profile = warp_dem_to_tile(ortho_path, dsm_path)
    pixel_size = abs(profile["transform"].a)

    if dsm_mode == "elevation":
        dsm_u8 = elevation_to_uint8(dem)
    elif dsm_mode == "local_relief":
        background = warp_to_tile(ortho_path, background_path)[0] if background_path else None
        relief = compute_local_relief(
            dem, pixel_size=pixel_size, radius_m=relief_radius_m, background=background
        )
        dsm_u8 = relief_to_uint8(
            relief, scale=relief_scale, soft_m=relief_soft_m, max_m=relief_max_m
        )
    else:
        raise ValueError(f"Unknown dsm_mode: {dsm_mode}")

    profile.update(
        count=4,
        dtype="uint8",
        nodata=None,
        compress="deflate",
    )
    profile.pop("photometric", None)
    with rasterio.open(output_path, "w", **profile) as out:
        out.write(rgb[0], 1)
        out.write(rgb[1], 2)
        out.write(rgb[2], 3)
        out.write(dsm_u8, 4)
        out.set_band_description(1, "red")
        out.set_band_description(2, "green")
        out.set_band_description(3, "blue")
        out.set_band_description(4, f"dsm_{dsm_mode}")

    return {
        "ortho": str(ortho_path),
        "output": str(output_path),
        "dsm_mode": dsm_mode,
        "shape": [int(dsm_u8.shape[0]), int(dsm_u8.shape[1])],
        "bands": 4,
        "dsm_nodata_fraction": float(np.mean(~np.isfinite(dem))),
    }


def parse_tile_keys(value: str, year: int) -> list[str]:
    if not value:
        return list(TILES_24 if year == 24 else TILES_25)
    return [k.strip() for k in value.split(",") if k.strip()]


def keys_from_coco(coco_dir: Path, year: int) -> list[str]:
    """Derive RR_CC keys from COCO image file_names for the given year.

    Accepts both raw ortho names and gpkg_to_coco year-prefixed copies, e.g.:
      25IniSouthOrt_04_34.tif
      25_25IniSouthOrt_04_34.tif
      Sites1and2_2024_Orthomosaic_11_07.tif
      24_Sites1and2_2024_Orthomosaic_11_07.tif
    """
    if not any((coco_dir / n).exists() for n in ("train_annotations.json", "validation_annotations.json", "testing_annotations.json")):
        raise FileNotFoundError(
            f"No COCO annotation JSONs in {coco_dir} (does the directory exist?)"
        )
    keys: list[str] = []
    seen: set[str] = set()
    year_prefix = f"{year}_"
    for ann_name in (
        "train_annotations.json",
        "validation_annotations.json",
        "testing_annotations.json",
    ):
        path = coco_dir / ann_name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for image in data["images"]:
            name = image["file_name"]
            stem = Path(name).stem
            # COCO RGB copies are named ``{year}_{ortho_basename}``.
            if stem.startswith(year_prefix):
                stem = stem[len(year_prefix) :]
            parts = stem.split("_")
            if year == 25 and stem.startswith("25IniSouthOrt_") and len(parts) >= 3:
                key = f"{int(parts[-2])}_{int(parts[-1])}"
            elif year == 24 and "2024_Orthomosaic" in stem and len(parts) >= 2:
                key = f"{int(parts[-2])}_{int(parts[-1])}"
            else:
                continue
            if key not in seen:
                seen.add(key)
                keys.append(key)
    if not keys:
        raise ValueError(f"No year={year} tile names found under {coco_dir}")
    return keys


def default_dsm(project_root: Path, year: int) -> Path:
    if year == 24:
        return project_root / "2024" / "Sites1and2_2024_DSM_30mm.tif"
    return project_root / "2025" / "25IniSouthDSM.tif"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsm",
        type=Path,
        default=None,
        help="DSM GeoTIFF (default: year-matched file under project 2024/ or 2025/)",
    )
    parser.add_argument(
        "--ortho-dir",
        type=Path,
        default=Path("segmentation/tiling"),
        help="Ortho tile root (layout: tiling/{24,25}/...). Default: segmentation/tiling",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: segmentation/tiling_rgb_dsm_{year}",
    )
    parser.add_argument("--year", type=int, choices=[24, 25], required=True)
    parser.add_argument(
        "--dsm-mode",
        choices=["elevation", "local_relief"],
        default="elevation",
        help="How to scale DSM into band 4 uint8 (default: elevation).",
    )
    parser.add_argument(
        "--tile-keys",
        type=str,
        default="",
        help="Comma-separated tile keys (e.g. 14_15,15_10). Default: all tiles for --year.",
    )
    parser.add_argument(
        "--from-coco",
        type=Path,
        default=None,
        help="If set, only build tiles referenced by this COCO dataset dir for --year.",
    )
    parser.add_argument(
        "--relief-radius-m",
        type=float,
        default=10.0,
        help="Gaussian sigma (m) for local_relief mode.",
    )
    parser.add_argument(
        "--relief-scale",
        choices=["percentile", "asinh"],
        default="percentile",
        help="local_relief -> uint8: per-tile percentile stretch, or fixed asinh curve.",
    )
    parser.add_argument(
        "--relief-soft-m",
        type=float,
        default=0.5,
        help="asinh scale: relief (m) below which the mapping is ~linear (default 0.5).",
    )
    parser.add_argument(
        "--relief-max-m",
        type=float,
        default=10.0,
        help="asinh scale: relief (m) mapped to 0 / 255 (default 10).",
    )
    parser.add_argument(
        "--relief-background",
        choices=["tile", "full"],
        default="tile",
        help="Gaussian of each tile's DSM, or of the full DSM (cached coarse grid).",
    )
    parser.add_argument(
        "--background-path",
        type=Path,
        default=None,
        help="Cache for --relief-background full. "
        "Default: segmentation/dsm_background/{dsm_stem}_sigma{radius}m.tif",
    )
    add_force_argument(parser)
    args = parser.parse_args()

    # CWD is the project root (same relative layout on Linux/Windows).
    project_root = Path(".")
    if args.dsm is None:
        args.dsm = default_dsm(project_root, args.year)
    if not args.dsm.exists():
        raise FileNotFoundError(
            f"DSM not found: {args.dsm} (run from project root, or pass --dsm)"
        )

    seg_root = args.ortho_dir.parent if args.ortho_dir.name == "tiling" else args.ortho_dir
    if args.output_dir is None:
        if args.dsm_mode == "local_relief":
            variant = ""
            if args.relief_background == "full":
                variant += "_full"
            if args.relief_radius_m != 10.0:
                variant += f"_r{args.relief_radius_m:g}"
            if args.relief_scale == "asinh":
                variant += "_asinh"
            args.output_dir = seg_root / f"tiling_rgb_dsm_local_relief{variant}_{args.year}"
        else:
            args.output_dir = seg_root / f"tiling_rgb_dsm_{args.year}"

    background_path = None
    if args.dsm_mode == "local_relief" and args.relief_background == "full":
        background_path = args.background_path or default_background_path(
            args.dsm, args.relief_radius_m
        )
        print(f"Full-DSM background: {background_path}", flush=True)
        build_full_background(
            args.dsm, args.relief_radius_m, background_path, force=args.force
        )

    if args.from_coco is not None:
        keys = keys_from_coco(args.from_coco, args.year)
    else:
        keys = parse_tile_keys(args.tile_keys, args.year)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    n_built = 0
    n_skipped = 0
    for key in tqdm(keys, desc=f"rgb+dsm/{args.year}"):
        ortho_path = resolve_tile_path(args.ortho_dir, key, args.year)
        out_path = args.output_dir / tile_filename(key, args.year)
        if should_skip_file(out_path, force=args.force):
            n_skipped += 1
            summary.append(
                {
                    "tile": key,
                    "output": str(out_path),
                    "skipped": True,
                    "dsm_mode": args.dsm_mode,
                }
            )
            continue
        summary.append(
            build_rgb_dsm_tile(
                ortho_path,
                args.dsm,
                out_path,
                dsm_mode=args.dsm_mode,
                relief_radius_m=args.relief_radius_m,
                relief_scale=args.relief_scale,
                relief_soft_m=args.relief_soft_m,
                relief_max_m=args.relief_max_m,
                background_path=background_path,
            )
        )
        n_built += 1

    manifest = args.output_dir / "build_rgb_dsm_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "tiles": len(summary),
                "built": n_built,
                "skipped": n_skipped,
                "force": bool(args.force),
                "output_dir": str(args.output_dir),
                "manifest": str(manifest),
            },
            indent=2,
        )
    )

    from run_provenance import write_tiling_provenance

    # Parents are path references only; DSM is a binary GeoTIFF — do not open it
    # as text when writing provenance (Windows cp1252 / charmap decode crash).
    write_tiling_provenance(
        args.output_dir,
        tool="build_rgb_dsm_tiles.py",
        flags={
            "year": args.year,
            "dsm": str(args.dsm),
            "ortho_dir": str(args.ortho_dir),
            "dsm_mode": args.dsm_mode,
            "relief_radius_m": args.relief_radius_m,
            "relief_scale": args.relief_scale,
            "relief_soft_m": args.relief_soft_m,
            "relief_max_m": args.relief_max_m,
            "relief_background": args.relief_background,
            "background_path": str(background_path) if background_path else None,
            "nodata_handling": "nan_normalized_gaussian",
            "from_coco": str(args.from_coco) if args.from_coco else None,
            "tile_keys": args.tile_keys,
            "force": bool(args.force),
            "built": n_built,
            "skipped": n_skipped,
        },
        tiles_summary=summary,
        parents=[args.ortho_dir, args.dsm],
        extra={"legacy_manifest_file": "build_rgb_dsm_manifest.json"},
    )


if __name__ == "__main__":
    main()

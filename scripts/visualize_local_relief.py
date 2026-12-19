#!/usr/bin/env python3
"""Visualize the local_relief DSM band used for 4-band RGB+DSM tiles.

Recomputes band 4 for one ortho tile with the exact functions in
build_rgb_dsm_tiles.py and writes a diagnostic PNG:

  row 1  RGB (+ annotations, transect) | DSM hillshade | band 4 in elevation mode
  row 2  Gaussian background surface   | relief (m)    | band 4 in local_relief mode
  row 3  DSM/background/relief along the transect | relief histogram (boulder vs not)
  row 4  local_relief band 4 for every --radii value (only if more than one)

Run from the project root (directory that contains ``segmentation/`` and
``2024/`` / ``2025/``).

Example:
  python BoulderCalculator/scripts/visualize_local_relief.py --year 24 --tile-key 14_15
  python BoulderCalculator/scripts/visualize_local_relief.py --year 25 --tile-key 10_18 \\
      --radii 10,3,1 --crop 600,800,800
  python BoulderCalculator/scripts/visualize_local_relief.py --year 24 --tile-key 08_37 \\
      --radii 3,10 --relief-background full --relief-scale asinh
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import fiona
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.warp import transform_geom  # noqa: E402
from shapely.geometry import box, mapping, shape  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_rgb_dsm_tiles import (  # noqa: E402
    build_full_background,
    compute_local_relief,
    default_background_path,
    default_dsm,
    elevation_to_uint8,
    read_rgb_uint8,
    relief_to_uint8,
    warp_dem_to_tile,
    warp_to_tile,
)
from gpkg_to_coco import parse_class_value, resolve_tile_path  # noqa: E402


def load_annotations(gpkg: Path, dst_crs, bounds) -> tuple[list, list]:
    """Return (boulders, deposits) clipped to the tile, in the ortho CRS."""
    tile_box = box(*bounds)
    boulders, deposits = [], []
    with fiona.open(gpkg) as src:
        src_crs = src.crs_wkt
        for feat in src:
            if feat.geometry is None:
                continue
            geom = shape(feat.geometry)
            if geom.is_empty:
                continue
            geom = shape(transform_geom(src_crs, dst_crs, mapping(geom)))
            if geom.intersects(tile_box):
                cls = parse_class_value(feat["properties"].get("Class"))
                (deposits if cls == 1 else boulders).append(geom.intersection(tile_box))
    return boulders, deposits


def exterior_rings(geom):
    if geom.is_empty:
        return
    polys = [geom] if geom.geom_type == "Polygon" else getattr(geom, "geoms", [])
    for poly in polys:
        if poly.geom_type == "Polygon":
            yield np.asarray(poly.exterior.coords)


def parse_crop(value: str, height: int, width: int) -> tuple[int, int, int, int]:
    if not value:
        return 0, 0, height, width
    col, row, size = (int(v) for v in value.split(","))
    row = min(max(row, 0), height - 1)
    col = min(max(col, 0), width - 1)
    return row, col, min(row + size, height), min(col + size, width)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--year", type=int, choices=[24, 25], required=True)
    parser.add_argument("--tile-key", required=True, help="RR_CC tile key, e.g. 14_15")
    parser.add_argument("--dsm", type=Path, default=None, help="Default: year-matched DSM")
    parser.add_argument("--ortho-dir", type=Path, default=Path("segmentation/tiling"))
    parser.add_argument(
        "--annotations",
        default="",
        help="Boulder polygons (.gpkg). Default: segmentation/annotations/july14_{year}.gpkg "
        "if present. Pass 'none' to disable.",
    )
    parser.add_argument(
        "--radii",
        default="10",
        help="Comma-separated --relief-radius-m values (Gaussian sigma in metres). The first "
        "drives rows 1-3; extra values add a comparison row. Default: 10 (the pipeline default).",
    )
    parser.add_argument(
        "--relief-scale",
        choices=["percentile", "asinh"],
        default="percentile",
        help="Band 4 scaling, as in build_rgb_dsm_tiles.py --relief-scale.",
    )
    parser.add_argument("--relief-soft-m", type=float, default=0.5)
    parser.add_argument("--relief-max-m", type=float, default=10.0)
    parser.add_argument(
        "--relief-background",
        choices=["tile", "full"],
        default="tile",
        help="Gaussian of the tile, or of the whole DSM (as in build_rgb_dsm_tiles.py).",
    )
    parser.add_argument(
        "--crop",
        default="",
        help="Zoom image panels and transect to 'col,row,size' in tile pixels. Relief is "
        "still computed on the full tile, as in the pipeline.",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=None,
        help="Tile pixel row for the transect. Default: row crossing the most annotated "
        "pixels inside the crop, else the crop centre.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: segmentation/visualizations/local_relief/{year}_{key}[_crop].png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dsm_path = args.dsm or default_dsm(Path("."), args.year)
    ortho_path = resolve_tile_path(args.ortho_dir, args.tile_key, args.year)
    radii = [float(r) for r in args.radii.split(",") if r.strip()]

    rgb = read_rgb_uint8(ortho_path).transpose(1, 2, 0)
    dem_raw, profile = warp_dem_to_tile(ortho_path, dsm_path)
    transform = profile["transform"]
    px = abs(transform.a)
    height, width = dem_raw.shape
    nodata = ~np.isfinite(dem_raw)
    valid = ~nodata

    def tile_background(r: float) -> np.ndarray | None:
        if args.relief_background == "tile":
            return None
        path = build_full_background(dsm_path, r, default_background_path(dsm_path, r))
        return warp_to_tile(ortho_path, path)[0]

    def to_band(rel: np.ndarray) -> np.ndarray:
        return relief_to_uint8(
            rel, scale=args.relief_scale, soft_m=args.relief_soft_m, max_m=args.relief_max_m
        )

    def band_limits(rel: np.ndarray) -> tuple[float, float]:
        """Relief (m) mapped to band 4 = 0 and 255."""
        if args.relief_scale == "asinh":
            return -args.relief_max_m, args.relief_max_m
        return tuple(np.nanpercentile(rel, [2, 98]))

    reliefs = {
        r: compute_local_relief(dem_raw, pixel_size=px, radius_m=r, background=tile_background(r))
        for r in radii
    }
    radius = radii[0]
    relief = reliefs[radius]
    background = dem_raw - relief
    band4 = to_band(relief)
    elev_u8 = elevation_to_uint8(dem_raw)
    lo, hi = band_limits(relief)
    # Transect guide lines: stretch limits, or the asinh near-linear range.
    guide_lo, guide_hi = (
        (-args.relief_soft_m, args.relief_soft_m) if args.relief_scale == "asinh" else (lo, hi)
    )
    scale_label = (
        f"asinh, soft {args.relief_soft_m:g} m, ±{args.relief_max_m:g} m"
        if args.relief_scale == "asinh"
        else "per-tile p2-p98"
    )
    bg_label = "full-DSM" if args.relief_background == "full" else "tile"

    ann_path = args.annotations or f"segmentation/annotations/july14_{args.year}.gpkg"
    geoms, deposits = [], []
    if ann_path.lower() != "none" and Path(ann_path).exists():
        bounds = (
            transform.c,
            transform.f + transform.e * height,
            transform.c + transform.a * width,
            transform.f,
        )
        geoms, deposits = load_annotations(Path(ann_path), profile["crs"], bounds)

    def to_mask(shapes):
        if not shapes:
            return np.zeros((height, width), dtype=bool)
        return rasterize(
            shapes, out_shape=(height, width), transform=transform, fill=0, default_value=1
        ).astype(bool)

    ann_mask = to_mask(geoms)
    deposit_mask = to_mask(deposits) & ~ann_mask

    r0, c0, r1, c1 = parse_crop(args.crop, height, width)
    crop = (slice(r0, r1), slice(c0, c1))
    extent = (0, (c1 - c0) * px, (r1 - r0) * px, 0)
    if args.row is not None:
        row = min(max(args.row, r0), r1 - 1)
    elif ann_mask[crop].any():
        row = r0 + int(np.argmax(ann_mask[crop].sum(axis=1)))
    else:
        row = (r0 + r1) // 2
    row_m = (row - r0) * px

    sigma_px = max(1.0, radius / px)
    boulder_relief = relief[ann_mask & valid]
    deposit_relief = relief[deposit_mask & valid]
    other_relief = relief[~ann_mask & ~deposit_mask & valid]
    print(f"tile            {args.year} {args.tile_key}  ({ortho_path})")
    print(f"pixel size      {px:.4f} m  -> tile {width * px:.1f} x {height * px:.1f} m")
    print(f"sigma           {radius} m = {sigma_px:.0f} px (kernel support ~±{4 * radius:.0f} m)")
    print(f"nodata pixels   {nodata.mean() * 100:.1f}%")
    print(f"background      {bg_label}")
    print(f"band 4 scale    {scale_label}: {lo:+.3f} m / {hi:+.3f} m -> 0 / 255")
    print(
        f"annotations     {len(geoms)} boulders ({ann_mask.mean() * 100:.2f}% of tile), "
        f"{len(deposits)} deposits ({deposit_mask.mean() * 100:.2f}%)"
    )
    if boulder_relief.size and other_relief.size:
        dep = f", deposit {np.median(deposit_relief):+.3f} m" if deposit_relief.size else ""
        print(
            f"median relief   boulder {np.median(boulder_relief):+.3f} m, "
            f"unannotated {np.median(other_relief):+.3f} m{dep}"
        )
        print(
            f"band 4 saturated (255) inside boulders: "
            f"{(band4[ann_mask & valid] == 255).mean() * 100:.1f}%"
        )

    extra_row = len(radii) > 1
    fig = plt.figure(figsize=(19, 22 if extra_row else 16.5))
    gs = fig.add_gridspec(
        5 if extra_row else 4,
        3,
        height_ratios=[1, 1, 0.4, 0.4] + ([1] if extra_row else []),
        hspace=0.28,
        wspace=0.12,
        top=0.965,
        bottom=0.03,
    )

    def overlay(ax, outline_color="yellow", lw=0.6):
        for shapes, style in ((geoms, "-"), (deposits, "--")):
            for geom in shapes:
                for ring in exterior_rings(geom):
                    cols = (ring[:, 0] - transform.c) / transform.a - c0
                    rows = (ring[:, 1] - transform.f) / transform.e - r0
                    ax.plot(cols * px, rows * px, color=outline_color, lw=lw, ls=style)
        if nodata[crop].any():
            ax.contour(
                (np.arange(c1 - c0) + 0.5) * px,
                (np.arange(r1 - r0) + 0.5) * px,
                nodata[crop].astype(float),
                levels=[0.5],
                colors="red",
                linewidths=1.2,
            )
        ax.axhline(row_m, color="cyan", lw=0.8, ls="--")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("m")

    def image_panel(slot, data, title, outline_color="yellow", **kw):
        ax = fig.add_subplot(slot)
        im = ax.imshow(data[crop], extent=extent, interpolation="nearest", **kw)
        overlay(ax, outline_color)
        ax.set_title(title, fontsize=11)
        return ax, im

    image_panel(gs[0, 0], rgb, "RGB (boulders solid, deposits dashed, cyan = transect)")

    hill_dem = np.where(valid, dem_raw, np.nan)
    hillshade = LightSource(azdeg=315, altdeg=45).hillshade(hill_dem, dx=px, dy=px)
    image_panel(gs[0, 1], hillshade, "DSM hillshade (true shape, no filtering)", cmap="gray")

    _, im = image_panel(
        gs[0, 2], elev_u8, "band 4, elevation mode (p2-p98 of absolute DSM)", cmap="gray",
        vmin=0, vmax=255,
    )
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.02)

    bg_vmin, bg_vmax = np.percentile(background[valid], [2, 98]) if valid.any() else (0, 1)
    _, im = image_panel(
        gs[1, 0], background,
        f"{bg_label} Gaussian background (sigma = {radius:g} m = {sigma_px:.0f} px)",
        cmap="terrain", vmin=bg_vmin, vmax=bg_vmax,
    )
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.02, label="m")

    vlim = float(np.percentile(np.abs(relief[valid]), 98)) if valid.any() else 1.0
    _, im = image_panel(
        gs[1, 1], relief, "relief = DSM - background (m; red = above)", outline_color="k",
        cmap="RdBu_r", vmin=-vlim, vmax=vlim,
    )
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.02, label="m")

    _, im = image_panel(
        gs[1, 2], band4, f"band 4, local_relief mode (what the model sees)\n"
        f"{scale_label}: 0 = {lo:+.2f} m, 255 = {hi:+.2f} m", cmap="gray", vmin=0, vmax=255,
    )
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.02)

    x = np.arange(c1 - c0) * px
    in_boulder = ann_mask[row, c0:c1]
    ax_top = fig.add_subplot(gs[2, :2])
    dem_row = np.where(valid[row, c0:c1], dem_raw[row, c0:c1], np.nan)
    ax_top.plot(x, dem_row, color="k", lw=0.8, label="DSM")
    ax_top.plot(x, background[row, c0:c1], color="tab:orange", lw=1.5, label="background")
    ax_top.fill_between(x, 0, 1, where=in_boulder, transform=ax_top.get_xaxis_transform(),
                        color="gold", alpha=0.3, label="annotated boulder")
    ax_top.set_ylabel("elevation (m)")
    ax_top.set_title(f"transect along tile row {row} (cyan dashed line)", fontsize=11)
    ax_top.legend(loc="upper right", fontsize=9)
    ax_top.set_xlim(x[0], x[-1])

    ax_bot = fig.add_subplot(gs[3, :2], sharex=ax_top)
    ax_bot.plot(x, relief[row, c0:c1], color="tab:red", lw=0.8, label="relief")
    ax_bot.axhline(0, color="k", lw=0.5)
    guide = "asinh linear range" if args.relief_scale == "asinh" else "p2/p98 (band 4 = 0/255)"
    ax_bot.axhline(guide_hi, color="gray", ls="--", lw=0.8, label=guide)
    ax_bot.axhline(guide_lo, color="gray", ls="--", lw=0.8)
    ax_bot.fill_between(x, 0, 1, where=in_boulder, transform=ax_bot.get_xaxis_transform(),
                        color="gold", alpha=0.3)
    ax_bot.set_ylabel("relief (m)")
    ax_bot.set_xlabel("distance along transect (m)")
    ax_bot.legend(loc="upper right", fontsize=9)

    ax_hist = fig.add_subplot(gs[2:4, 2])
    bins = np.linspace(-vlim * 1.5, vlim * 1.5, 120)
    ax_hist.hist(other_relief, bins=bins, density=True, alpha=0.6, color="tab:blue",
                 label="unannotated pixels")
    if deposit_relief.size:
        ax_hist.hist(deposit_relief, bins=bins, density=True, histtype="step", lw=1.5,
                     color="tab:orange", label="deposit (crowd) pixels")
    if boulder_relief.size:
        ax_hist.hist(boulder_relief, bins=bins, density=True, alpha=0.6, color="gold",
                     label="annotated boulder pixels")
    ax_hist.axvline(guide_lo, color="gray", ls="--")
    ax_hist.axvline(guide_hi, color="gray", ls="--")
    ax_hist.set_xlabel("relief (m), whole tile")
    ax_hist.set_title("relief separability", fontsize=11)
    ax_hist.legend(fontsize=9)

    if extra_row:
        sub = gs[4, :].subgridspec(1, len(radii), wspace=0.08)
        for i, r in enumerate(radii):
            r_lo, r_hi = band_limits(reliefs[r])
            image_panel(
                sub[0, i], to_band(reliefs[r]),
                f"band 4, sigma = {r:g} m ({r_lo:+.2f} .. {r_hi:+.2f} m)", cmap="gray",
                vmin=0, vmax=255,
            )

    warn = f"   WARNING: {nodata.mean() * 100:.0f}% DSM nodata (red outline)" if nodata.any() else ""
    fig.suptitle(
        f"local_relief diagnostic: {args.year} tile {args.tile_key}, pixel {px * 100:.1f} cm, "
        f"{bg_label} background, {scale_label}{warn}",
        fontsize=14,
        y=0.995,
    )

    suffix = "_full" if args.relief_background == "full" else ""
    suffix += "_asinh" if args.relief_scale == "asinh" else ""
    suffix += f"_crop{c0}_{r0}_{c1 - c0}" if args.crop else ""
    out = args.output or Path(
        f"segmentation/visualizations/local_relief/{args.year}_{args.tile_key}{suffix}.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

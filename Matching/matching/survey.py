# survey.py

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .attributes import compute_basic_attributes, estimate_volume_from_dsm
from .surface3d import (
    extract_surfaces_for_gdf,
    load_surface_cache,
    save_surface_cache,
)


def load_polygons(polygon_path: str | Path, target_crs: str | None = "EPSG:25829"):
    """Load GPKG/GeoJSON, preserving GeoPackage fid as ``source_fid`` when possible."""
    path = Path(polygon_path)
    try:
        gdf = gpd.read_file(path, engine="pyogrio", fid_as_index=True)
        gdf = gdf.reset_index()
        if "fid" in gdf.columns:
            gdf = gdf.rename(columns={"fid": "source_fid"})
        elif "source_fid" not in gdf.columns:
            gdf["source_fid"] = np.arange(1, len(gdf) + 1)
    except Exception:
        gdf = gpd.read_file(path)
        gdf = gdf.copy()
        gdf["source_fid"] = np.arange(1, len(gdf) + 1)

    if target_crs is not None:
        if gdf.crs is None:
            gdf = gdf.set_crs(target_crs)
        elif str(gdf.crs) != target_crs:
            gdf = gdf.to_crs(target_crs)

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    return gdf.reset_index(drop=True)


def filter_boulder_class(gdf, class_value: int = 0, class_column: str = "Class"):
    """Keep rows where Class == class_value when the column exists.

    Handles mixed dtypes across years (e.g. july14_24 uses string ``'0'``/``'1'``,
    july14_25 uses int).
    """
    if class_column not in gdf.columns:
        matches = [c for c in gdf.columns if c.lower() == class_column.lower()]
        if not matches:
            return gdf
        class_column = matches[0]

    series = gdf[class_column]
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        mask = numeric == class_value
        mask = mask | (series.astype(str) == str(class_value))
    else:
        mask = series.astype(str) == str(class_value)
    return gdf.loc[mask].copy().reset_index(drop=True)


def filter_min_volume(
    gdf,
    min_volume: float | None = 0.5,
    min_area_fallback: float | None = 0.5,
):
    """
    Drop polygons below ``min_volume`` (m³) when volume is available.

    When volume is NaN for a row, optionally keep rows with plan area ≥
    ``min_area_fallback`` (m²). If ``min_area_fallback`` is None, NaN-volume
    rows are dropped when ``min_volume`` is set.
    """
    if min_volume is None:
        return gdf

    gdf = gdf.copy()
    if "volume" not in gdf.columns:
        gdf["volume"] = np.nan
    if "area" not in gdf.columns:
        gdf["area"] = gdf.geometry.area

    vol = gdf["volume"].to_numpy(dtype=float)
    area = gdf["area"].to_numpy(dtype=float)
    keep = np.zeros(len(gdf), dtype=bool)
    has_vol = ~np.isnan(vol)
    keep[has_vol] = vol[has_vol] >= min_volume
    if min_area_fallback is not None:
        keep[~has_vol] = area[~has_vol] >= min_area_fallback
    return gdf.loc[keep].reset_index(drop=True)


class BoulderSurvey:
    def __init__(self, name: str, polygon_path: str, dsm_path: str | None = None):
        self.name = name
        self.polygon_path = polygon_path
        self.dsm_path = dsm_path
        self.polygons = load_polygons(polygon_path)
        # fid -> SurfaceRecord (filled by compute_surfaces)
        self.surfaces: dict[int, object] = {}

    def compute_attributes(self):
        self.polygons = compute_basic_attributes(self.polygons)
        return self

    def compute_volume(self, buffer_distance: float = 0.5):
        """Legacy ring-median volume (prefer compute_surfaces when doing 3D)."""
        if self.dsm_path is None:
            raise ValueError(f"No DSM path provided for {self.name}")

        self.polygons = estimate_volume_from_dsm(
            self.polygons,
            self.dsm_path,
            buffer_distance=buffer_distance,
        )
        return self

    def compute_surfaces(
        self,
        cache_dir: str | Path | None = None,
        ring_m: float = 0.5,
        grid_m: float = 0.06,
        force: bool = False,
    ):
        """
        Extract DSM height-above-ground surfaces for every polygon.

        Fills ``volume``, ``max_height``, ``mean_height``, ``rugosity``,
        ``has_surface``, and ``coverage`` columns, and populates
        ``self.surfaces`` keyed by ``source_fid``.

        When ``cache_dir`` is set, results are cached to
        ``{cache_dir}/surfaces_{name}.npz`` and reused on subsequent runs.
        """
        if self.dsm_path is None:
            raise ValueError(f"No DSM path provided for {self.name}")

        cache_path = None
        if cache_dir is not None:
            cache_path = Path(cache_dir) / f"surfaces_{self.name}.npz"

        fids = [
            int(f) if pd.notna(f) else i
            for i, f in enumerate(
                self.polygons["source_fid"]
                if "source_fid" in self.polygons.columns
                else range(len(self.polygons))
            )
        ]

        if cache_path is not None and cache_path.exists() and not force:
            print(f"Loading surface cache: {cache_path}", flush=True)
            cached = load_surface_cache(cache_path)
            # Keep only fids still present; re-extract any missing
            missing_idx = [i for i, fid in enumerate(fids) if fid not in cached]
            if not missing_idx:
                self.surfaces = {fid: cached[fid] for fid in fids if fid in cached}
                self._apply_surface_columns(fids)
                return self
            print(
                f"  cache hit {len(fids) - len(missing_idx)}/{len(fids)}; "
                f"extracting {len(missing_idx)} missing …",
                flush=True,
            )

        print(f"Extracting DSM surfaces for {self.name} ({len(self.polygons)} polygons) …")
        records = extract_surfaces_for_gdf(
            self.polygons,
            self.dsm_path,
            ring_m=ring_m,
            grid_m=grid_m,
            progress=True,
        )
        self.surfaces = {fid: rec for fid, rec in zip(fids, records)}

        if cache_path is not None:
            print(f"Writing surface cache: {cache_path}", flush=True)
            save_surface_cache(cache_path, records, fids)

        self._apply_surface_columns(fids)
        n_ok = sum(1 for r in records if r.has_surface)
        print(f"  surfaces OK: {n_ok}/{len(records)}", flush=True)
        return self

    def _apply_surface_columns(self, fids: list[int]):
        """Copy surface scalars onto the polygons GeoDataFrame."""
        volumes, max_h, mean_h, rug, has, cov = [], [], [], [], [], []
        for fid in fids:
            rec = self.surfaces.get(fid)
            if rec is None:
                volumes.append(np.nan)
                max_h.append(np.nan)
                mean_h.append(np.nan)
                rug.append(np.nan)
                has.append(False)
                cov.append(0.0)
                continue
            volumes.append(rec.volume)
            max_h.append(rec.max_height)
            mean_h.append(rec.mean_height)
            rug.append(rec.rugosity)
            has.append(bool(rec.has_surface))
            cov.append(rec.coverage)

        self.polygons = self.polygons.copy()
        self.polygons["volume"] = volumes
        self.polygons["max_height"] = max_h
        self.polygons["mean_height"] = mean_h
        self.polygons["rugosity"] = rug
        self.polygons["has_surface"] = has
        self.polygons["coverage"] = cov

"""Tag boulder density context + distinctiveness (auto + manual override).

Precomputes neighbor density (isolated / deposit edge / dense deposit) and
shape/surface uniqueness, then opens a matplotlib GUI to accept or override
tags — same workflow feel as ``evaluate_matches``.

Example:
  python -m matching.tag_boulder_context \\
    --outdir ../../segmentation/manual_match_2024_2025_3d \\
    --compute-only

  python -m matching.tag_boulder_context \\
    --outdir ../../segmentation/manual_match_2024_2025_3d

Keys:
  i / e / d     density: isolated / deposit_edge / deposit_dense
  1 / 2 / 3     distinct: low / medium / high
  f / 0 / ?     feature face: yes / no / unsure
  a / Enter     accept all auto suggestions for current boulder
  y             accept auto for the empty fields only
  n/p ←→        next / previous
  j             next incomplete (missing any manual tag)
  t             toggle year filter (both / 24 / 25)
  o             toggle overview zoom
  h             DSM hillshade
  s             save
  q             save + quit
  backspace     clear manual tags (keep autos)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import shape

from .context_metrics import (
    DISTINCT_HIGH,
    DISTINCT_LOW,
    DISTINCT_MED,
    DENSITY_DENSE,
    DENSITY_EDGE,
    DENSITY_ISOLATED,
    FEATURE_NO,
    FEATURE_UNSURE,
    FEATURE_YES,
    VALID_DENSITY,
    VALID_DISTINCT,
    VALID_FEATURE,
    attach_context_metrics,
    metrics_summary,
)
from .survey import filter_boulder_class, load_polygons
from .visualize import (
    _draw_panel,
    _match_bounds,
    load_inputs,
    load_results,
    plot_overview,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def boulder_key(year: str, source_fid: int) -> str:
    return f"{year}_{int(source_fid)}"


DENSITY_COLORS = {
    DENSITY_ISOLATED: "#27ae60",
    DENSITY_EDGE: "#f39c12",
    DENSITY_DENSE: "#c0392b",
}
DISTINCT_COLORS = {
    DISTINCT_LOW: "#7f8c8d",
    DISTINCT_MED: "#2980b9",
    DISTINCT_HIGH: "#8e44ad",
}


def _load_surface_cache(cache_path: Path) -> dict[int, dict]:
    """Lightweight surface meta from matcher npz cache if present."""
    if not cache_path.exists():
        return {}
    try:
        from .surface3d import load_surface_cache

        return {int(k): v for k, v in load_surface_cache(cache_path).items()}
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not load surface cache {cache_path}: {exc}")
        return {}


def compute_year_context(
    gdf: gpd.GeoDataFrame,
    year: str,
    surfaces: dict | None = None,
    deposits: gpd.GeoDataFrame | None = None,
    edge_inside_m: float = 2.0,
    edge_outside_m: float = 2.5,
) -> gpd.GeoDataFrame:
    """Attach auto metrics and tag placeholders for one survey year."""
    gdf = gdf.copy()
    if "source_fid" not in gdf.columns:
        gdf["source_fid"] = gdf.index.astype(int)
    gdf = attach_context_metrics(
        gdf,
        surfaces=surfaces,
        deposits=deposits,
        fid_col="source_fid",
        edge_inside_m=edge_inside_m,
        edge_outside_m=edge_outside_m,
    )
    gdf["year"] = year
    gdf["boulder_id"] = [
        boulder_key(year, int(f)) for f in gdf["source_fid"].astype(int)
    ]
    return gdf


def write_auto_outputs(combined: gpd.GeoDataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Drop object cols that break GeoJSON
    drop = [c for c in combined.columns if c in ("shape_sig",)]
    gdf = combined.drop(columns=drop, errors="ignore")
    gdf.to_file(out_dir / "boulder_context_auto.geojson", driver="GeoJSON")
    # Flat CSV of metrics (no geometry)
    cols = [c for c in gdf.columns if c != "geometry"]
    gdf[cols].to_csv(out_dir / "boulder_context_auto.csv", index=False)
    summary = metrics_summary(gdf)
    (out_dir / "boulder_context_auto_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"Wrote auto context → {out_dir}")
    print(json.dumps(summary, indent=2))


def load_labels_db(path: Path) -> dict:
    if path.exists():
        data = json.loads(path.read_text())
        labels = data.get("labels", {})
        if isinstance(labels, list):
            labels = {r["boulder_id"]: r for r in labels if "boulder_id" in r}
        data["labels"] = labels
        return data
    return {
        "version": 1,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "labels": {},
        "meta": {},
    }


def save_labels_db(db: dict, path: Path, auto_gdf: gpd.GeoDataFrame | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = dict(db)
    db["updated_at"] = _utc_now()
    labels = db.get("labels") or {}
    # Persist as list for readability
    db["labels"] = list(labels.values()) if isinstance(labels, dict) else labels
    # Counts
    dens: dict[str, int] = {}
    dist: dict[str, int] = {}
    feat: dict[str, int] = {}
    for r in db["labels"]:
        if r.get("density"):
            dens[r["density"]] = dens.get(r["density"], 0) + 1
        if r.get("distinct"):
            dist[r["distinct"]] = dist.get(r["distinct"], 0) + 1
        if r.get("feature_face"):
            feat[r["feature_face"]] = feat.get(r["feature_face"], 0) + 1
    db["density_counts"] = dens
    db["distinct_counts"] = dist
    db["feature_face_counts"] = feat
    path.write_text(json.dumps(db, indent=2))
    print(f"Saved {len(db['labels'])} tags → {path}")
    print(f"  density: {dens}")
    print(f"  distinct: {dist}")
    print(f"  feature_face: {feat}")

    # Companion GeoJSON for QGIS
    if auto_gdf is not None and len(auto_gdf):
        rows = []
        lab_map = {r["boulder_id"]: r for r in db["labels"]}
        for _, row in auto_gdf.iterrows():
            bid = row["boulder_id"]
            rec = lab_map.get(bid, {})
            rows.append(
                {
                    "boulder_id": bid,
                    "year": row["year"],
                    "source_fid": int(row["source_fid"]),
                    "density": rec.get("density") or row.get("auto_density"),
                    "distinct": rec.get("distinct") or row.get("auto_distinct"),
                    "feature_face": rec.get("feature_face") or row.get("auto_feature_face"),
                    "auto_density": row.get("auto_density"),
                    "auto_distinct": row.get("auto_distinct"),
                    "auto_feature_face": row.get("auto_feature_face"),
                    "ctx_uniqueness": row.get("ctx_uniqueness"),
                    "ctx_n_mid": row.get("ctx_n_mid"),
                    "ctx_surround_frac": row.get("ctx_surround_frac"),
                    "manual": bool(rec.get("density") or rec.get("distinct") or rec.get("feature_face")),
                    "geometry": row.geometry,
                }
            )
        out = gpd.GeoDataFrame(rows, crs=auto_gdf.crs or "EPSG:25829")
        gj_path = path.parent / "boulder_context_tagged.geojson"
        out.to_file(gj_path, driver="GeoJSON")
        print(f"  QGIS layer: {gj_path}")


def _record_from_row(row, existing: dict | None = None) -> dict:
    existing = existing or {}
    return {
        "boulder_id": row["boulder_id"],
        "year": str(row["year"]),
        "source_fid": int(row["source_fid"]),
        "density": existing.get("density"),
        "distinct": existing.get("distinct"),
        "feature_face": existing.get("feature_face"),
        "auto_density": row.get("auto_density"),
        "auto_distinct": row.get("auto_distinct"),
        "auto_feature_face": row.get("auto_feature_face"),
        "ctx_uniqueness": float(row["ctx_uniqueness"])
        if pd.notna(row.get("ctx_uniqueness"))
        else None,
        "ctx_n_mid": float(row["ctx_n_mid"]) if pd.notna(row.get("ctx_n_mid")) else None,
        "ctx_surround_frac": float(row["ctx_surround_frac"])
        if pd.notna(row.get("ctx_surround_frac"))
        else None,
        "ctx_circularity": float(row["ctx_circularity"])
        if pd.notna(row.get("ctx_circularity"))
        else None,
        "ctx_turn_sharp_frac": float(row["ctx_turn_sharp_frac"])
        if pd.notna(row.get("ctx_turn_sharp_frac"))
        else None,
        "ctx_in_deposit": bool(row.get("ctx_in_deposit"))
        if pd.notna(row.get("ctx_in_deposit"))
        else None,
        "ctx_deposit_signed_dist_m": float(row["ctx_deposit_signed_dist_m"])
        if pd.notna(row.get("ctx_deposit_signed_dist_m"))
        else None,
        "ctx_deposit_overlap_frac": float(row["ctx_deposit_overlap_frac"])
        if pd.notna(row.get("ctx_deposit_overlap_frac"))
        else None,
        "ctx_density_source": row.get("ctx_density_source"),
        "area_m2": float(row.geometry.area),
        "centroid_x": float(row.geometry.centroid.x),
        "centroid_y": float(row.geometry.centroid.y),
        "wkt": row.geometry.wkt,
        "labeled_at": existing.get("labeled_at"),
        "note": existing.get("note", ""),
        "accepted_auto": existing.get("accepted_auto"),
    }


def _is_complete(rec: dict | None) -> bool:
    if not rec:
        return False
    return (
        rec.get("density") in VALID_DENSITY
        and rec.get("distinct") in VALID_DISTINCT
        and rec.get("feature_face") in VALID_FEATURE
    )


def run_tag_gui(
    catalog: gpd.GeoDataFrame,
    labels_path: Path,
    before: gpd.GeoDataFrame | None,
    after: gpd.GeoDataFrame | None,
    before_raster: Path | None,
    after_raster: Path | None,
    before_dsm: Path | None,
    after_dsm: Path | None,
    results: dict | None = None,
    deposits_24: gpd.GeoDataFrame | None = None,
    deposits_25: gpd.GeoDataFrame | None = None,
    pad_m: float = 10.0,
    overview_pad_m: float = 25.0,
    meta: dict | None = None,
):
    """Interactive tagging over the auto-metric catalog."""
    db = load_labels_db(labels_path)
    if meta:
        db["meta"] = {**(db.get("meta") or {}), **meta}
    labels: dict = db.get("labels") or {}
    if isinstance(labels, list):
        labels = {r["boulder_id"]: r for r in labels if "boulder_id" in r}
        db["labels"] = labels

    # Ensure every catalog row has a cache record
    cache: dict[str, dict] = {}
    for _, row in catalog.iterrows():
        bid = row["boulder_id"]
        cache[bid] = _record_from_row(row, labels.get(bid))
        if bid in labels:
            # Keep manual fields
            for k in ("density", "distinct", "feature_face", "note", "labeled_at", "accepted_auto"):
                if labels[bid].get(k) is not None:
                    cache[bid][k] = labels[bid].get(k)

    state = {
        "idx": 0,
        "year_filter": "both",  # both | 24 | 25
        "overview_zoomed": True,
        "hillshade": False,
        "dirty": False,
    }

    def _indices() -> list[int]:
        yf = state["year_filter"]
        idxs = []
        for i, (_, row) in enumerate(catalog.iterrows()):
            if yf == "both" or str(row["year"]) == yf:
                idxs.append(i)
        return idxs or list(range(len(catalog)))

    def _current_catalog_i() -> int:
        idxs = _indices()
        state["idx"] = state["idx"] % len(idxs)
        return idxs[state["idx"]]

    def _current_row():
        return catalog.iloc[_current_catalog_i()]

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[2.2, 3.4, 0.85],
        hspace=0.28,
        wspace=0.18,
    )
    ax_overview = fig.add_subplot(gs[0, :])
    ax_detail = fig.add_subplot(gs[1, 0])
    ax_neighbors = fig.add_subplot(gs[1, 1])
    status_ax = fig.add_subplot(gs[2, :])
    status_ax.set_axis_off()
    status_text = status_ax.text(
        0.01,
        0.98,
        "",
        va="top",
        ha="left",
        family="monospace",
        fontsize=8,
        linespacing=1.35,
        transform=status_ax.transAxes,
        clip_on=True,
    )

    def _full_extent():
        geoms = list(catalog.geometry)
        if results:
            for key in ("matches", "appeared", "disappeared"):
                gdf = results.get(key)
                if gdf is not None and not gdf.empty:
                    geoms.extend(list(gdf.geometry))
        if not geoms:
            return None
        minx = min(g.bounds[0] for g in geoms)
        miny = min(g.bounds[1] for g in geoms)
        maxx = max(g.bounds[2] for g in geoms)
        maxy = max(g.bounds[3] for g in geoms)
        pad = max(5.0, 0.05 * max(maxx - minx, maxy - miny))
        return (minx - pad, miny - pad, maxx + pad, maxy + pad)

    full_extent = _full_extent()

    def _neighbor_pool(year: str):
        if year == "24" and before is not None:
            return before
        if year == "25" and after is not None:
            return after
        return catalog[catalog["year"].astype(str) == str(year)]

    def _status(row, rec) -> str:
        idxs = _indices()
        n_done = sum(1 for i in idxs if _is_complete(labels.get(catalog.iloc[i]["boulder_id"])))
        dens = rec.get("density") or "—"
        dist = rec.get("distinct") or "—"
        feat = rec.get("feature_face") or "—"
        auto_bit = (
            f"auto dens={rec.get('auto_density')}  dist={rec.get('auto_distinct')}  "
            f"face={rec.get('auto_feature_face')}"
        )
        hs = "hillshade" if state["hillshade"] else "ortho"
        uniq = rec.get("ctx_uniqueness")
        uniq_s = f"{uniq:.3f}" if isinstance(uniq, (int, float)) and uniq == uniq else "n/a"
        return (
            f"[{state['idx']+1}/{len(idxs)}]  {rec['boulder_id']}  year={rec.get('year')}  "
            f"fid={rec.get('source_fid')}  tagged={n_done}/{len(idxs)}  "
            f"filter={state['year_filter']}  view={hs}\n"
            f"TAGS  density={dens}  distinct={dist}  feature_face={feat}"
            f"{'  [accepted auto]' if rec.get('accepted_auto') else ''}\n"
            f"{auto_bit}  uniqueness={uniq_s}  "
            f"n_mid={rec.get('ctx_n_mid')}  surround={rec.get('ctx_surround_frac')}\n"
            f"shape circ={rec.get('ctx_circularity')}  sharp={rec.get('ctx_turn_sharp_frac')}  "
            f"area={rec.get('area_m2'):.2f} m²  "
            f"deposit_dist={rec.get('ctx_deposit_signed_dist_m')} "
            f"src={rec.get('ctx_density_source') or row.get('ctx_density_source')}\n"
            f"keys: i/e/d dens  1/2/3 distinct  f/0/? face  a/Enter=accept auto  "
            f"y=fill empty  j=next incomplete  t=year  h  s  q"
        )

    def redraw():
        row = _current_row()
        bid = row["boulder_id"]
        rec = cache.get(bid) or _record_from_row(row, labels.get(bid))
        cache[bid] = rec
        year = str(row["year"])
        geom = row.geometry

        ax_overview.cla()
        if results is not None:
            plot_overview(results, ax=ax_overview, title=f"Overview  {bid}")
        else:
            ax_overview.set_title(f"Overview  {bid}")
            catalog.plot(ax=ax_overview, facecolor="none", edgecolor="0.7", linewidth=0.4)
        dens_col = DENSITY_COLORS.get(
            rec.get("density") or row.get("auto_density"), "yellow"
        )
        gpd.GeoSeries([geom], crs="EPSG:25829").plot(
            ax=ax_overview, facecolor="none", edgecolor=dens_col, linewidth=2.6, zorder=6
        )
        if state["overview_zoomed"]:
            minx, miny, maxx, maxy = geom.bounds
            ax_overview.set_xlim(minx - overview_pad_m, maxx + overview_pad_m)
            ax_overview.set_ylim(miny - overview_pad_m, maxy + overview_pad_m)
        elif full_extent is not None:
            ax_overview.set_xlim(full_extent[0], full_extent[2])
            ax_overview.set_ylim(full_extent[1], full_extent[3])

        # Detail: ortho/hillshade crop
        ax_detail.cla()
        bounds = _match_bounds(geom, geom, pad_m)
        raster = before_raster if year == "24" else after_raster
        dsm = before_dsm if year == "24" else after_dsm
        use_hs = bool(state["hillshade"] and dsm and Path(dsm).exists())
        edge = dens_col
        _draw_panel(
            ax_detail,
            Path(dsm) if use_hs else raster,
            geom,
            bounds,
            edgecolor=edge,
            title=f"{year} detail" + ("  hillshade" if use_hs else ""),
            use_hillshade=use_hs,
        )
        ax_detail.tick_params(labelbottom=False, labelleft=False)

        # Context panel: Class=1 deposits + Class=0 neighbors
        ax_neighbors.cla()
        pool = _neighbor_pool(year)
        deps = deposits_24 if year == "24" else deposits_25
        if bounds is not None:
            box = shape(
                {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [bounds[0], bounds[1]],
                            [bounds[2], bounds[1]],
                            [bounds[2], bounds[3]],
                            [bounds[0], bounds[3]],
                            [bounds[0], bounds[1]],
                        ]
                    ],
                }
            )
            if deps is not None and not deps.empty:
                near_dep = deps[deps.intersects(box)]
                if not near_dep.empty:
                    near_dep.plot(
                        ax=ax_neighbors,
                        facecolor="#f5cba7",
                        edgecolor="#d35400",
                        linewidth=1.2,
                        alpha=0.45,
                        zorder=2,
                    )
            if pool is not None and not pool.empty:
                near = pool[pool.intersects(box)]
                if not near.empty:
                    near.plot(
                        ax=ax_neighbors,
                        facecolor="#dddddd",
                        edgecolor="#555555",
                        linewidth=0.8,
                        alpha=0.7,
                        zorder=3,
                    )
            gpd.GeoSeries([geom], crs="EPSG:25829").plot(
                ax=ax_neighbors,
                facecolor="none",
                edgecolor=edge,
                linewidth=2.4,
                zorder=5,
            )
            ax_neighbors.set_xlim(bounds[0], bounds[2])
            ax_neighbors.set_ylim(bounds[1], bounds[3])
            ax_neighbors.set_aspect("equal")
        in_dep = row.get("ctx_in_deposit")
        d_signed = row.get("ctx_deposit_signed_dist_m")
        d_bit = f"{d_signed:.2f}m" if isinstance(d_signed, (int, float)) and d_signed == d_signed else "n/a"
        ax_neighbors.set_title(
            f"deposit Class=1 ({year})  in={in_dep}  signed_dist={d_bit}  "
            f"auto={row.get('auto_density')}"
        )
        ax_neighbors.tick_params(labelbottom=False, labelleft=False)

        status_text.set_text(_status(row, rec))
        status_text.set_color(
            DENSITY_COLORS.get(rec.get("density") or "", "0.15")
            if rec.get("density")
            else "0.15"
        )
        fig.canvas.draw_idle()

    def _persist(rec: dict):
        labels[rec["boulder_id"]] = rec
        cache[rec["boulder_id"]] = rec
        state["dirty"] = True

    def _goto_next_incomplete(prefer_advance: bool = False):
        idxs = _indices()
        start = state["idx"]
        begin = (start + 1) % len(idxs) if prefer_advance else start
        for k in range(len(idxs)):
            j = (begin + k) % len(idxs)
            bid = catalog.iloc[idxs[j]]["boulder_id"]
            if not _is_complete(labels.get(bid)):
                state["idx"] = j
                redraw()
                return
        print("All visible boulders fully tagged.")
        redraw()

    def accept_auto(fill_empty_only: bool = False):
        row = _current_row()
        bid = row["boulder_id"]
        rec = dict(cache.get(bid) or _record_from_row(row, labels.get(bid)))
        valid_for = {
            "density": VALID_DENSITY,
            "distinct": VALID_DISTINCT,
            "feature_face": VALID_FEATURE,
        }
        for field, auto_key in (
            ("density", "auto_density"),
            ("distinct", "auto_distinct"),
            ("feature_face", "auto_feature_face"),
        ):
            if fill_empty_only and rec.get(field) in valid_for[field]:
                continue
            rec[field] = row.get(auto_key)
        rec["accepted_auto"] = not fill_empty_only
        rec["labeled_at"] = _utc_now()
        _persist(rec)
        print(
            f"  → {bid}  dens={rec['density']}  dist={rec['distinct']}  "
            f"face={rec['feature_face']}"
        )
        redraw()
        if _is_complete(rec):
            _goto_next_incomplete(prefer_advance=True)

    def set_field(field: str, value: str):
        row = _current_row()
        bid = row["boulder_id"]
        rec = dict(cache.get(bid) or _record_from_row(row, labels.get(bid)))
        rec[field] = value
        rec["accepted_auto"] = False
        rec["labeled_at"] = _utc_now()
        _persist(rec)
        print(f"  → {bid}  {field}={value}")
        redraw()
        if _is_complete(rec):
            _goto_next_incomplete(prefer_advance=True)

    def clear_tags():
        row = _current_row()
        bid = row["boulder_id"]
        rec = dict(cache.get(bid) or _record_from_row(row))
        for k in ("density", "distinct", "feature_face", "labeled_at", "accepted_auto"):
            rec[k] = None
        labels.pop(bid, None)
        cache[bid] = rec
        state["dirty"] = True
        redraw()

    def do_save():
        db["labels"] = labels
        save_labels_db(db, labels_path, auto_gdf=catalog)
        state["dirty"] = False

    def on_key(event):
        idxs = _indices()
        if event.key in ("n", "right"):
            state["idx"] = (state["idx"] + 1) % len(idxs)
            redraw()
        elif event.key in ("p", "left"):
            state["idx"] = (state["idx"] - 1) % len(idxs)
            redraw()
        elif event.key in ("i", "I"):
            set_field("density", DENSITY_ISOLATED)
        elif event.key in ("e", "E"):
            set_field("density", DENSITY_EDGE)
        elif event.key in ("d", "D"):
            set_field("density", DENSITY_DENSE)
        elif event.key == "1":
            set_field("distinct", DISTINCT_LOW)
        elif event.key == "2":
            set_field("distinct", DISTINCT_MED)
        elif event.key == "3":
            set_field("distinct", DISTINCT_HIGH)
        elif event.key in ("f", "F"):
            set_field("feature_face", FEATURE_YES)
        elif event.key == "N":
            set_field("feature_face", FEATURE_NO)
        elif event.key in ("?",):
            set_field("feature_face", FEATURE_UNSURE)
        elif event.key in ("a", "A", "enter"):
            accept_auto(fill_empty_only=False)
        elif event.key in ("y", "Y"):
            accept_auto(fill_empty_only=True)
        elif event.key in ("j", "J"):
            _goto_next_incomplete(prefer_advance=True)
        elif event.key in ("t", "T"):
            order = ["both", "24", "25"]
            state["year_filter"] = order[(order.index(state["year_filter"]) + 1) % 3]
            state["idx"] = 0
            print(f"Year filter → {state['year_filter']}")
            redraw()
        elif event.key in ("o", "O"):
            state["overview_zoomed"] = not state["overview_zoomed"]
            redraw()
        elif event.key in ("h", "H"):
            if before_dsm or after_dsm:
                state["hillshade"] = not state["hillshade"]
                redraw()
            else:
                print("No DSM paths — cannot toggle hillshade.")
        elif event.key in ("backspace", "delete"):
            clear_tags()
        elif event.key in ("s", "S", "ctrl+s"):
            do_save()
        elif event.key in ("q", "Q"):
            do_save()
            plt.close(fig)

    # Fix feature-no: use '0' as well (no conflict with next)
    def on_key_wrapped(event):
        if event.key == "0":
            set_field("feature_face", FEATURE_NO)
            return
        on_key(event)

    fig.canvas.mpl_connect("key_press_event", on_key_wrapped)
    _goto_next_incomplete(prefer_advance=False)
    print(f"Tagging {len(catalog)} boulders → {labels_path}")
    print(
        "Density i/e/d | distinct 1/2/3 | face f/0/? | a=accept auto | "
        "j=incomplete | t=year | h | s | q"
    )
    plt.show()
    if state["dirty"]:
        do_save()


def main():
    root = _project_root()
    try:
        from .paths import load_paths

        paths = load_paths()
        root = paths["project_root"]
        default_ortho24 = paths.get("ortho_24")
        default_ortho25 = paths.get("ortho_25")
        default_dsm24 = paths.get("dsm_24")
        default_dsm25 = paths.get("dsm_25")
        default_ann24 = paths.get("annotations_24")
        default_ann25 = paths.get("annotations_25")
    except Exception:
        default_ortho24 = root / "2024" / "Sites1and2_2024_Orthomosaic.tif"
        default_ortho25 = root / "2025" / "25IniSouthOrt.tif"
        default_dsm24 = default_dsm25 = None
        default_ann24 = root / "segmentation" / "annotations" / "july14_24.gpkg"
        default_ann25 = root / "segmentation" / "annotations" / "july14_25.gpkg"

    default_outdir = root / "segmentation" / "manual_match_2024_2025_3d"

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--outdir", type=Path, default=default_outdir)
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=None,
        help="Default: <outdir>/context/boulder_context_labels.json",
    )
    parser.add_argument(
        "--compute-only",
        action="store_true",
        help="Write auto metrics GeoJSON/CSV/summary and exit (no GUI)",
    )
    parser.add_argument(
        "--from-annotations",
        action="store_true",
        help="Use july14 GPKGs (Class=0) instead of matcher predictions/",
    )
    parser.add_argument("--ann-24", type=Path, default=default_ann24)
    parser.add_argument("--ann-25", type=Path, default=default_ann25)
    parser.add_argument(
        "--deposit-class-value",
        type=int,
        default=1,
        help="Segmentation Class value for deposits (default 1)",
    )
    parser.add_argument(
        "--no-deposits",
        action="store_true",
        help="Ignore Class=1 deposits; fall back to boulder-neighbor density",
    )
    parser.add_argument(
        "--edge-inside-m",
        type=float,
        default=2.0,
        help="Inside deposit but within this distance of rim → deposit_edge",
    )
    parser.add_argument(
        "--edge-outside-m",
        type=float,
        default=2.5,
        help="Outside deposit but within this distance → deposit_edge",
    )
    parser.add_argument("--before-ortho", type=Path, default=None)
    parser.add_argument("--after-ortho", type=Path, default=None)
    parser.add_argument("--before-dsm", type=Path, default=None)
    parser.add_argument("--after-dsm", type=Path, default=None)
    parser.add_argument("--pad-m", type=float, default=10.0)
    parser.add_argument(
        "--matched-only",
        action="store_true",
        help="Only tag boulders that appear in matched_boulders.geojson",
    )
    parser.add_argument(
        "--sort",
        choices=["fid", "uniqueness", "density"],
        default="uniqueness",
        help="Browse order (default: uniqueness high→low)",
    )
    args = parser.parse_args()

    outdir = args.outdir
    ctx_dir = outdir / "context"
    labels_path = args.labels_json or (ctx_dir / "boulder_context_labels.json")
    pred_before = outdir / "predictions" / "before_inferred_boulders.geojson"
    pred_after = outdir / "predictions" / "after_inferred_boulders.geojson"

    # Always load full annotations when available — Class=1 deposits drive density.
    deposits_24 = deposits_25 = None
    ann24_all = ann25_all = None
    if args.ann_24 and Path(args.ann_24).exists():
        ann24_all = load_polygons(args.ann_24)
    if args.ann_25 and Path(args.ann_25).exists():
        ann25_all = load_polygons(args.ann_25)

    if args.from_annotations:
        print(f"Loading boulder Class=0 from: {args.ann_24} / {args.ann_25}")
        before = filter_boulder_class(ann24_all if ann24_all is not None else load_polygons(args.ann_24))
        after = filter_boulder_class(ann25_all if ann25_all is not None else load_polygons(args.ann_25))
    else:
        if not pred_before.exists() or not pred_after.exists():
            raise SystemExit(
                f"Missing predictions under {outdir}/predictions — "
                "run matcher first or pass --from-annotations"
            )
        before, after = load_inputs(pred_before, pred_after)

    if not args.no_deposits:
        if ann24_all is not None:
            deposits_24 = filter_boulder_class(
                ann24_all, class_value=args.deposit_class_value
            )
            print(f"Deposits 2024 (Class={args.deposit_class_value}): {len(deposits_24)}")
        else:
            print(f"Warning: no ann-24 at {args.ann_24} — density falls back to neighbors")
        if ann25_all is not None:
            deposits_25 = filter_boulder_class(
                ann25_all, class_value=args.deposit_class_value
            )
            print(f"Deposits 2025 (Class={args.deposit_class_value}): {len(deposits_25)}")
        else:
            print(f"Warning: no ann-25 at {args.ann_25} — density falls back to neighbors")

    # Optional surface caches from 3D match run
    surf24 = _load_surface_cache(outdir / "cache" / "before_surfaces.npz")
    surf25 = _load_surface_cache(outdir / "cache" / "after_surfaces.npz")

    print(f"Computing context metrics: before={len(before)} after={len(after)}")
    cat24 = compute_year_context(
        before,
        "24",
        surfaces=surf24 or None,
        deposits=deposits_24,
        edge_inside_m=args.edge_inside_m,
        edge_outside_m=args.edge_outside_m,
    )
    cat25 = compute_year_context(
        after,
        "25",
        surfaces=surf25 or None,
        deposits=deposits_25,
        edge_inside_m=args.edge_inside_m,
        edge_outside_m=args.edge_outside_m,
    )
    catalog = gpd.GeoDataFrame(
        pd.concat([cat24, cat25], ignore_index=True), crs=before.crs or "EPSG:25829"
    )

    results = None
    results_dir = outdir / "results"
    if (results_dir / "matched_boulders.geojson").exists():
        results = load_results(results_dir)
    elif (outdir / "matched_boulders.geojson").exists():
        results = load_results(outdir)

    if args.matched_only and results is not None:
        matches = results["matches"]
        keep = set()
        if "before_fid" in matches.columns:
            keep |= {("24", int(f)) for f in matches["before_fid"].dropna()}
        if "after_fid" in matches.columns:
            keep |= {("25", int(f)) for f in matches["after_fid"].dropna()}
        mask = [
            (str(y), int(f)) in keep
            for y, f in zip(catalog["year"], catalog["source_fid"])
        ]
        catalog = catalog.loc[mask].reset_index(drop=True)
        print(f"Matched-only filter → {len(catalog)} boulders")

    if args.sort == "uniqueness":
        catalog = catalog.sort_values("ctx_uniqueness", ascending=False).reset_index(drop=True)
    elif args.sort == "density":
        order = {DENSITY_DENSE: 0, DENSITY_EDGE: 1, DENSITY_ISOLATED: 2}
        catalog = catalog.assign(
            _d=catalog["auto_density"].map(order)
        ).sort_values(["_d", "ctx_uniqueness"], ascending=[True, False]).drop(
            columns="_d"
        ).reset_index(drop=True)
    else:
        catalog = catalog.sort_values(["year", "source_fid"]).reset_index(drop=True)

    write_auto_outputs(catalog, ctx_dir)

    if args.compute_only:
        return

    # Rasters
    summary = {}
    summary_path = outdir / "match_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    before_raster = args.before_ortho or default_ortho24
    after_raster = args.after_ortho or default_ortho25
    before_dsm = args.before_dsm or summary.get("before_dsm") or default_dsm24
    after_dsm = args.after_dsm or summary.get("after_dsm") or default_dsm25
    before_raster = Path(before_raster) if before_raster else None
    after_raster = Path(after_raster) if after_raster else None
    before_dsm = Path(before_dsm) if before_dsm else None
    after_dsm = Path(after_dsm) if after_dsm else None

    run_tag_gui(
        catalog=catalog,
        labels_path=labels_path,
        before=before,
        after=after,
        before_raster=before_raster,
        after_raster=after_raster,
        before_dsm=before_dsm,
        after_dsm=after_dsm,
        results=results,
        deposits_24=deposits_24,
        deposits_25=deposits_25,
        pad_m=args.pad_m,
        meta={
            "source_outdir": str(outdir.resolve()),
            "from_annotations": bool(args.from_annotations),
            "matched_only": bool(args.matched_only),
            "deposit_class_value": args.deposit_class_value,
            "density_from_deposits": not args.no_deposits,
            "edge_inside_m": args.edge_inside_m,
            "edge_outside_m": args.edge_outside_m,
        },
    )


if __name__ == "__main__":
    main()

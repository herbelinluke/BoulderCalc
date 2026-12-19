#!/usr/bin/env python3
"""Map train tiles that were oversampled / thinned / removed by resample_coco_train.

Joins ``resample_train_audit_parents*.geojson`` (or CSV) to
``tile_extents_stratified_coastal.geojson`` and writes presentation figures + a
QGIS-ready GeoJSON with geometries.

Example (from project root)::

  python BoulderCalculator/experiments/geo_splits/plot_resample_audit_map.py \\
    --audit-dir segmentation/resample_audits_stratified_coastal/A_rgb_dsm
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import shape

EXP_DIR = Path(__file__).resolve().parent
DEFAULT_EXTENTS = EXP_DIR / "tile_extents_stratified_coastal.geojson"
DEFAULT_OUT = EXP_DIR / "presentation_figs"

STATUS_STYLE = {
    "oversampled": dict(
        facecolor="#2F6F8F",
        edgecolor="#1a3d4f",
        label="Oversampled (+positives)",
        alpha=0.88,
    ),
    "thinned": dict(
        facecolor="#C47A2C",
        edgecolor="#7a4a16",
        label="Thinned (empties kept partially)",
        alpha=0.85,
    ),
    "removed": dict(
        facecolor="#A33B3B",
        edgecolor="#5c1f1f",
        label="Removed (all copies dropped)",
        alpha=0.9,
    ),
    "kept": dict(
        facecolor="#8A8A8A",
        edgecolor="#444444",
        label="Kept once (no change)",
        alpha=0.75,
    ),
}
HOLDOUT_STYLE = {
    "valid": dict(edgecolor="#2E7D4F", linewidth=1.6, linestyle="--"),
    "test": dict(edgecolor="#6B3FA0", linewidth=1.6, linestyle="--"),
    "excluded": dict(facecolor="#E5E5E5", edgecolor="#B0B0B0", alpha=0.7),
}


def plot_poly(ax, geom, **kwargs) -> None:
    if geom is None:
        return
    g = shape(geom)
    polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
    for poly in polys:
        xs, ys = poly.exterior.xy
        ax.fill(xs, ys, **kwargs)


def factor_color(f: float) -> tuple:
    if f <= 0:
        return "#A33B3B"
    if f < 1:
        t = 1.0 - f
        return (0.77 + 0.1 * (1 - t), 0.48 + 0.25 * (1 - t), 0.17 + 0.2 * (1 - t), 0.9)
    if abs(f - 1.0) < 1e-6:
        return "#9A9A9A"
    t = min(1.0, (f - 1.0) / 0.5)
    return (0.18 + 0.1 * (1 - t), 0.44 + 0.1 * (1 - t), 0.56 + 0.05 * (1 - t), 0.9)


def load_audit_features(audit_dir: Path) -> list[dict]:
    gj = audit_dir / "resample_train_audit_parents.geojson"
    if gj.is_file():
        return list(json.loads(gj.read_text(encoding="utf-8"))["features"])
    csv = audit_dir / "resample_train_audit_parents.csv"
    if not csv.is_file():
        raise SystemExit(f"No parent audit in {audit_dir}")
    df = pd.read_csv(csv)
    feats = []
    for row in df.to_dict(orient="records"):
        feats.append({"type": "Feature", "properties": row, "geometry": None})
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("segmentation/resample_audits_stratified_coastal/A_rgb_dsm"),
    )
    parser.add_argument("--extents", type=Path, default=DEFAULT_EXTENTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--title-suffix",
        default="variant A / RGB+DSM balanced",
        help="Short label in figure titles.",
    )
    args = parser.parse_args()

    if not args.extents.is_file():
        raise SystemExit(f"Missing extents: {args.extents}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    audit_feats = load_audit_features(args.audit_dir)
    extents = json.loads(args.extents.read_text(encoding="utf-8"))
    by_key = {f["properties"]["year_key"]: f for f in extents["features"]}

    joined = []
    missing = 0
    for feat in audit_feats:
        props = dict(feat["properties"])
        yk = props.get("year_key")
        src = by_key.get(str(yk)) if yk is not None else None
        if src is None:
            missing += 1
            geom = None
        else:
            geom = src["geometry"]
            props["split"] = src["properties"].get("split")
        joined.append({"type": "Feature", "properties": props, "geometry": geom})

    audit_keys = {f["properties"]["year_key"] for f in joined if f["properties"].get("year_key")}
    holdout_feats = [
        f
        for f in extents["features"]
        if f["properties"].get("split") in ("valid", "test", "excluded")
        and f["properties"]["year_key"] not in audit_keys
    ]

    out_gj = {
        "type": "FeatureCollection",
        "name": f"resample_train_audit_{args.audit_dir.name}",
        "crs": extents.get("crs"),
        "features": joined,
    }
    (args.out_dir / f"resample_map_{args.audit_dir.name}.geojson").write_text(
        json.dumps(out_gj), encoding="utf-8"
    )
    (args.audit_dir / "resample_train_audit_parents_with_geom.geojson").write_text(
        json.dumps(out_gj), encoding="utf-8"
    )
    print(f"Joined {len(joined)} parents ({missing} missing geom)")
    print("status", dict(Counter(f["properties"]["status"] for f in joined)))

    all_geoms = [shape(f["geometry"]) for f in joined if f["geometry"]]
    all_geoms += [shape(f["geometry"]) for f in holdout_feats]
    minx = min(g.bounds[0] for g in all_geoms)
    miny = min(g.bounds[1] for g in all_geoms)
    maxx = max(g.bounds[2] for g in all_geoms)
    maxy = max(g.bounds[3] for g in all_geoms)
    pad_x = (maxx - minx) * 0.03
    pad_y = (maxy - miny) * 0.03

    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 13,
            "figure.dpi": 160,
            "figure.facecolor": "white",
        }
    )
    counts = Counter(f["properties"]["status"] for f in joined)
    order = ["kept", "thinned", "oversampled", "removed"]

    legend_handles = []
    for status in ("oversampled", "thinned", "removed", "kept"):
        st = STATUS_STYLE[status]
        legend_handles.append(
            Patch(
                facecolor=st["facecolor"],
                edgecolor=st["edgecolor"],
                alpha=st["alpha"],
                label=f"{st['label']}  (n={counts.get(status, 0)})",
            )
        )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=HOLDOUT_STYLE["valid"]["edgecolor"],
            linestyle="--",
            linewidth=1.8,
            label="Validation hold-out",
        )
    )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=HOLDOUT_STYLE["test"]["edgecolor"],
            linestyle="--",
            linewidth=1.8,
            label="Test hold-out",
        )
    )
    legend_handles.append(
        Patch(
            facecolor=HOLDOUT_STYLE["excluded"]["facecolor"],
            edgecolor=HOLDOUT_STYLE["excluded"]["edgecolor"],
            alpha=0.7,
            label="Excluded buffer",
        )
    )

    # Dual panel
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8), constrained_layout=True)
    ax = axes[0]
    for f in extents["features"]:
        if f["properties"].get("split") == "excluded":
            plot_poly(ax, f["geometry"], **HOLDOUT_STYLE["excluded"], linewidth=0.3)
    for f in holdout_feats:
        spl = f["properties"].get("split")
        if spl in ("valid", "test"):
            st = HOLDOUT_STYLE[spl]
            plot_poly(
                ax,
                f["geometry"],
                facecolor="none",
                edgecolor=st["edgecolor"],
                linewidth=st["linewidth"],
                linestyle=st["linestyle"],
                alpha=0.95,
            )
    for status in order:
        st = STATUS_STYLE[status]
        for f in (x for x in joined if x["properties"]["status"] == status):
            plot_poly(
                ax,
                f["geometry"],
                facecolor=st["facecolor"],
                edgecolor=st["edgecolor"],
                linewidth=0.45,
                alpha=st["alpha"],
            )
    ax.set_aspect("equal")
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_title(f"Train resample actions (parent tiles)\n{args.title_suffix}")
    ax.set_xlabel("Easting (EPSG:25829)")
    ax.set_ylabel("Northing (EPSG:25829)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.locator_params(axis="both", nbins=5)
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    ax = axes[1]
    for f in extents["features"]:
        if f["properties"].get("split") == "train":
            plot_poly(
                ax,
                f["geometry"],
                facecolor="#ECECEC",
                edgecolor="#BBBBBB",
                linewidth=0.3,
            )
    for f in joined:
        fac = float(f["properties"]["oversample_factor"])
        plot_poly(
            ax,
            f["geometry"],
            facecolor=factor_color(fac),
            edgecolor="#333333",
            linewidth=0.35,
        )
    ax.set_aspect("equal")
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_title(
        "Oversample factor (images out / images in)\n"
        "1.0 = unchanged · 1.5 = +50% positives"
    )
    ax.set_xlabel("Easting (EPSG:25829)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.locator_params(axis="both", nbins=5)
    ax.legend(
        handles=[
            Patch(facecolor="#2F6F8F", edgecolor="#333", label="Oversampled (≈1.5)"),
            Patch(facecolor="#9A9A9A", edgecolor="#333", label="Kept (=1.0)"),
            Patch(facecolor="#C47A2C", edgecolor="#333", label="Thinned (<1)"),
            Patch(facecolor="#A33B3B", edgecolor="#333", label="Removed (=0)"),
        ],
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        fontsize=8,
    )

    summary_path = args.audit_dir / "resample_train_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tr = summary["train_resample"]
        policy = summary["audit"]["policy"]
        txt = (
            f"Policy: positives ×{policy['positive_oversample']:.1f}\n"
            f"keep deposit={policy['keep_deposit']:.0%}  "
            f"hilly={policy['keep_hilly']:.0%}\n"
            f"keep empty coast={policy['keep_empty_coast']:.0%}\n"
            f"Parents: {summary['audit']['n_parents']}  "
            f"(oversampled {summary['audit']['n_parents_oversampled']}, "
            f"removed {summary['audit']['n_parents_removed']})\n"
            f"Images: {tr['n_images_in']} → {tr['n_images_out']}"
        )
        ax.text(
            0.98,
            0.02,
            txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#CCCCCC",
                alpha=0.92,
            ),
        )

    fig.suptitle(
        f"Train-set resampling map — stratified coastal ({args.title_suffix})",
        fontsize=14,
        y=1.02,
    )
    stem = f"fig_resample_map_{args.audit_dir.name}"
    fig.savefig(args.out_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(args.out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)

    # Slide single panel
    fig2, ax = plt.subplots(figsize=(8.2, 6.2))
    for f in extents["features"]:
        if f["properties"].get("split") == "excluded":
            plot_poly(ax, f["geometry"], **HOLDOUT_STYLE["excluded"], linewidth=0.3)
    for f in holdout_feats:
        spl = f["properties"].get("split")
        if spl in ("valid", "test"):
            st = HOLDOUT_STYLE[spl]
            plot_poly(
                ax,
                f["geometry"],
                facecolor="#F7F7F7",
                edgecolor=st["edgecolor"],
                linewidth=1.5,
                linestyle="--",
                alpha=0.95,
            )
    for status in order:
        st = STATUS_STYLE[status]
        for f in (x for x in joined if x["properties"]["status"] == status):
            plot_poly(
                ax,
                f["geometry"],
                facecolor=st["facecolor"],
                edgecolor=st["edgecolor"],
                linewidth=0.5,
                alpha=st["alpha"],
            )
    ax.set_aspect("equal")
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_title(
        "Which train tiles were oversampled vs thinned?\n"
        "(stratified_coastal · positives ×1.5, empties thinned)"
    )
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.locator_params(axis="both", nbins=6)
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=9,
    )
    ax.text(
        0.98,
        0.02,
        f"Oversampled n={counts.get('oversampled', 0)}\n"
        f"Thinned n={counts.get('thinned', 0)}\n"
        f"Removed n={counts.get('removed', 0)}\n"
        f"Kept n={counts.get('kept', 0)}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#CCCCCC",
            alpha=0.95,
        ),
    )
    fig2.tight_layout()
    fig2.savefig(args.out_dir / f"{stem}_slide.png", bbox_inches="tight")
    fig2.savefig(args.out_dir / f"{stem}_slide.pdf", bbox_inches="tight")
    plt.close(fig2)

    # Bucket bar chart
    csv = args.audit_dir / "resample_train_audit_parents.csv"
    if csv.is_file():
        pdf = pd.read_csv(csv)
        ct = pd.crosstab(pdf["primary_bucket"], pdf["status"])
        for c in ("oversampled", "thinned", "removed", "kept"):
            if c not in ct.columns:
                ct[c] = 0
        ct_plot = ct[["oversampled", "thinned", "removed"]]
        fig3, ax = plt.subplots(figsize=(6.8, 3.8))
        ct_plot.plot(
            kind="barh",
            ax=ax,
            color=["#2F6F8F", "#C47A2C", "#A33B3B"],
            width=0.8,
        )
        ax.set_xlabel("Number of parent tiles")
        ax.set_ylabel("Tile class")
        ax.set_title("Resample action by tile class (train parents)")
        ax.legend(title="Action", frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig3.tight_layout()
        fig3.savefig(args.out_dir / f"fig_resample_by_bucket_{args.audit_dir.name}.png", bbox_inches="tight")
        fig3.savefig(args.out_dir / f"fig_resample_by_bucket_{args.audit_dir.name}.pdf", bbox_inches="tight")
        plt.close(fig3)

    print(f"Wrote figures under {args.out_dir}")


if __name__ == "__main__":
    main()

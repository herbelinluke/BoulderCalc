# cli.py

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .dedupe import dedupe_polygons
from .matcher import BoulderMatcher
from .qc import run_dod_qc, write_dod_qc
from .survey import (
    BoulderSurvey,
    filter_boulder_class,
    filter_min_volume,
)


def main():
    parser = argparse.ArgumentParser(
        description="Match boulder polygons between two surveys "
        "(2D footprint + optional DSM 3D surface)."
    )

    parser.add_argument("--before", default=None, help="Before survey polygon file")
    parser.add_argument("--after", default=None, help="After survey polygon file")
    parser.add_argument("--before-dsm", default=None, help="Before survey DSM")
    parser.add_argument("--after-dsm", default=None, help="After survey DSM")
    parser.add_argument("--outdir", required=True)
    parser.add_argument(
        "--use-path-config",
        action="store_true",
        help="Fill missing before/after/DSM paths from paths.local.yaml",
    )
    parser.add_argument(
        "--search-radius",
        type=float,
        default=200.0,
        help="Candidate centroid gate in meters (default 200)",
    )
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument(
        "--compute-volume",
        action="store_true",
        help="Compute DSM volumes (legacy ring-median unless --surface3d)",
    )
    parser.add_argument(
        "--surface3d",
        action="store_true",
        default=None,
        help="Enable DSM 3D surface matching (default on when both DSMs given)",
    )
    parser.add_argument(
        "--no-surface3d",
        action="store_true",
        help="Disable 3D surface matching (2D footprint only)",
    )
    parser.add_argument(
        "--shortlist-k",
        type=int,
        default=5,
        help="Top-K after candidates per before boulder for ICP (default 5)",
    )
    parser.add_argument(
        "--stationary-radius",
        type=float,
        default=0.75,
        help="Lock near-site pairs within this centroid distance (m) before "
        "long-range search (default 0.75). Set 0 to disable.",
    )
    parser.add_argument(
        "--no-stationary",
        action="store_true",
        help="Disable stationary pre-pass (equivalent to --stationary-radius 0)",
    )
    parser.add_argument(
        "--stationary-min-footprint",
        type=float,
        default=0.55,
        help="Min footprint score to lock a stationary pair (default 0.55)",
    )
    parser.add_argument(
        "--stationary-min-iou",
        type=float,
        default=0.15,
        help="Min polygon IoU to lock a stationary pair (default 0.15)",
    )
    parser.add_argument(
        "--min-volume",
        type=float,
        default=None,
        help="Drop boulders with DSM volume below this (m³). "
        "When volume is NaN, uses --min-area-fallback.",
    )
    parser.add_argument(
        "--min-area-fallback",
        type=float,
        default=0.5,
        help="Plan-area (m²) gate used when volume is missing (default 0.5)",
    )
    parser.add_argument(
        "--boulder-class-only",
        action="store_true",
        help="Keep only Class==0 (boulder) features when Class column exists",
    )
    parser.add_argument(
        "--boulder-class-value",
        type=int,
        default=0,
        help="Class value for boulders (default 0)",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        default=False,
        help="Collapse overlapping detections (off by default; for Mask R-CNN)",
    )
    parser.add_argument("--no-dedupe", action="store_true", help="Disable dedupe")
    parser.add_argument("--dedupe-iou", type=float, default=0.4)
    parser.add_argument("--dedupe-centroid-m", type=float, default=0.75)
    parser.add_argument(
        "--dod-qc",
        action="store_true",
        default=True,
        help="Write DSM-of-Difference QC layers when both DSMs are given (default on)",
    )
    parser.add_argument("--no-dod-qc", action="store_true")
    parser.add_argument("--dod-lod-m", type=float, default=0.08)
    parser.add_argument("--dod-min-change-m3", type=float, default=0.05)

    args = parser.parse_args()
    if args.no_dedupe:
        args.dedupe = False
    if args.no_dod_qc:
        args.dod_qc = False

    if args.use_path_config:
        from .paths import load_paths

        paths = load_paths()
        if args.before is None:
            args.before = str(paths["annotations_24"])
        if args.after is None:
            args.after = str(paths["annotations_25"])
        if args.before_dsm is None:
            args.before_dsm = str(paths["dsm_24"]) if paths["dsm_24"] else None
        if args.after_dsm is None:
            args.after_dsm = str(paths["dsm_25"]) if paths["dsm_25"] else None
        print(f"Path config: {paths.get('config_path')}")
        print(f"  before: {args.before}")
        print(f"  after:  {args.after}")
        print(f"  dsm24:  {args.before_dsm}")
        print(f"  dsm25:  {args.after_dsm}")

    if not args.before or not args.after:
        raise SystemExit("Need --before/--after or --use-path-config with annotations set")

    # Default: surface3d on when both DSMs present, unless --no-surface3d
    if args.no_surface3d:
        use_surface3d = False
    elif args.surface3d:
        use_surface3d = True
    else:
        use_surface3d = bool(args.before_dsm and args.after_dsm)

    outdir = Path(args.outdir)
    results_dir = outdir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    cache_dir = outdir / "cache"

    before = BoulderSurvey(
        name="before",
        polygon_path=args.before,
        dsm_path=args.before_dsm,
    ).compute_attributes()

    after = BoulderSurvey(
        name="after",
        polygon_path=args.after,
        dsm_path=args.after_dsm,
    ).compute_attributes()

    if args.boulder_class_only:
        n_b, n_a = len(before.polygons), len(after.polygons)
        before.polygons = filter_boulder_class(
            before.polygons, class_value=args.boulder_class_value
        )
        after.polygons = filter_boulder_class(
            after.polygons, class_value=args.boulder_class_value
        )
        print(
            f"Class filter ({args.boulder_class_value}): "
            f"before {n_b} → {len(before.polygons)}, "
            f"after {n_a} → {len(after.polygons)}"
        )

    if args.dedupe:
        n_b, n_a = len(before.polygons), len(after.polygons)
        before.polygons = dedupe_polygons(
            before.polygons,
            iou_thresh=args.dedupe_iou,
            centroid_dist_m=args.dedupe_centroid_m,
        )
        after.polygons = dedupe_polygons(
            after.polygons,
            iou_thresh=args.dedupe_iou,
            centroid_dist_m=args.dedupe_centroid_m,
        )
        print(
            f"Dedupe: before {n_b} → {len(before.polygons)}, "
            f"after {n_a} → {len(after.polygons)}"
        )
        before.polygons.to_file(outdir / "before_deduped.geojson", driver="GeoJSON")
        after.polygons.to_file(outdir / "after_deduped.geojson", driver="GeoJSON")

    # Area prefilter before expensive DSM work
    if (args.compute_volume or use_surface3d) and args.min_volume is not None and args.min_area_fallback is not None:
        n_b, n_a = len(before.polygons), len(after.polygons)
        before.polygons = before.polygons[
            before.polygons.geometry.area >= args.min_area_fallback
        ].reset_index(drop=True)
        after.polygons = after.polygons[
            after.polygons.geometry.area >= args.min_area_fallback
        ].reset_index(drop=True)
        print(
            f"Prefilter area ≥ {args.min_area_fallback} m²: "
            f"before {n_b} → {len(before.polygons)}, "
            f"after {n_a} → {len(after.polygons)}"
        )

    if use_surface3d:
        if not args.before_dsm or not args.after_dsm:
            raise SystemExit("--surface3d requires --before-dsm and --after-dsm")
        before.compute_surfaces(cache_dir=cache_dir)
        after.compute_surfaces(cache_dir=cache_dir)
    elif args.compute_volume:
        if not args.before_dsm or not args.after_dsm:
            raise SystemExit("--compute-volume requires --before-dsm and --after-dsm")
        print("Computing DSM volumes (legacy ring-median) …")
        before.compute_volume()
        after.compute_volume()

    if args.min_volume is not None:
        n_b, n_a = len(before.polygons), len(after.polygons)
        before.polygons = filter_min_volume(
            before.polygons,
            min_volume=args.min_volume,
            min_area_fallback=args.min_area_fallback,
        )
        after.polygons = filter_min_volume(
            after.polygons,
            min_volume=args.min_volume,
            min_area_fallback=args.min_area_fallback,
        )
        # Keep surface dict in sync with filtered polygons
        if before.surfaces:
            keep = set(
                int(f)
                for f in before.polygons["source_fid"]
                if f == f  # not NaN
            )
            before.surfaces = {k: v for k, v in before.surfaces.items() if k in keep}
        if after.surfaces:
            keep = set(
                int(f)
                for f in after.polygons["source_fid"]
                if f == f
            )
            after.surfaces = {k: v for k, v in after.surfaces.items() if k in keep}
        print(
            f"Min volume {args.min_volume} m³ "
            f"(area fallback {args.min_area_fallback} m²): "
            f"before {n_b} → {len(before.polygons)}, "
            f"after {n_a} → {len(after.polygons)}"
        )

    # Persist filtered inputs for the eval GUI.
    pred_dir = outdir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    # Drop non-JSON-serializable object columns before write
    for survey, name in ((before, "before"), (after, "after")):
        gdf = survey.polygons.copy()
        drop = [c for c in gdf.columns if c == "shape_sig"]
        if drop:
            gdf = gdf.drop(columns=drop)
        gdf.to_file(pred_dir / f"{name}_inferred_boulders.geojson", driver="GeoJSON")

    stationary_radius = 0.0 if args.no_stationary else args.stationary_radius
    matcher = BoulderMatcher(
        before=before,
        after=after,
        search_radius=args.search_radius,
        min_score=args.min_score,
        use_surface3d=use_surface3d,
        shortlist_k=args.shortlist_k,
        stationary_radius=stationary_radius,
        stationary_min_footprint=args.stationary_min_footprint,
        stationary_min_iou=args.stationary_min_iou,
    )

    results = matcher.match()

    for name, key in (
        ("matched_boulders.geojson", "matches"),
        ("appeared_boulders.geojson", "appeared"),
        ("disappeared_boulders.geojson", "disappeared"),
        ("movement_vectors.geojson", "vectors"),
    ):
        gdf = results[key]
        drop_cols = [c for c in gdf.columns if c == "shape_sig"]
        if drop_cols:
            gdf = gdf.drop(columns=drop_cols)
        gdf.to_file(results_dir / name, driver="GeoJSON")
        shutil.copy2(results_dir / name, outdir / name)

    # High-tilt review layer (kept for manual DoD/ortho inspection)
    matches = results["matches"]
    if use_surface3d and len(matches) and "high_tilt" in matches.columns:
        ht = matches[matches["high_tilt"] == True]  # noqa: E712
        if len(ht):
            ht.to_file(results_dir / "high_tilt_matches.geojson", driver="GeoJSON")
            print(f"High-tilt matches (review): {len(ht)}")

    summary = {
        "before": str(Path(args.before).resolve()),
        "after": str(Path(args.after).resolve()),
        "before_dsm": args.before_dsm,
        "after_dsm": args.after_dsm,
        "search_radius": args.search_radius,
        "min_score": args.min_score,
        "min_volume": args.min_volume,
        "boulder_class_only": args.boulder_class_only,
        "use_surface3d": use_surface3d,
        "shortlist_k": args.shortlist_k if use_surface3d else None,
        "stationary_radius": stationary_radius,
        "stationary_min_footprint": args.stationary_min_footprint,
        "stationary_min_iou": args.stationary_min_iou,
        "n_before": len(before.polygons),
        "n_after": len(after.polygons),
        "n_matches": len(results["matches"]),
        "n_appeared": len(results["appeared"]),
        "n_disappeared": len(results["disappeared"]),
        "n_stationary": int((matches["match_stage"] == "stationary").sum())
        if len(matches) and "match_stage" in matches.columns
        else 0,
        "n_search": int((matches["match_stage"] == "search").sum())
        if len(matches) and "match_stage" in matches.columns
        else 0,
        "n_high_tilt": int(matches["high_tilt"].sum())
        if use_surface3d and len(matches) and "high_tilt" in matches.columns
        else 0,
        "weights": matcher.weights,
        "mode": "manual_gt_gt_3d"
        if use_surface3d
        else ("manual_gt_gt" if args.use_path_config or args.boulder_class_only else "generic"),
    }
    (outdir / "match_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Matches: {len(results['matches'])}")
    print(f"Appeared: {len(results['appeared'])}")
    print(f"Disappeared: {len(results['disappeared'])}")
    print(f"Movement vectors: {len(results['vectors'])}")
    print(f"3D surface matching: {use_surface3d}")
    print(f"Wrote results to {results_dir}")

    if args.dod_qc and args.before_dsm and args.after_dsm:
        print("Running DoD QC …")
        qc = run_dod_qc(
            results,
            before_polygons=before.polygons,
            after_polygons=after.polygons,
            before_dsm=args.before_dsm,
            after_dsm=args.after_dsm,
            lod_m=args.dod_lod_m,
            min_change_m3=args.dod_min_change_m3,
        )
        qc_dir = outdir / "dod_qc"
        write_dod_qc(qc, qc_dir)
        print(json.dumps(qc["summary"], indent=2))
        print(f"DoD QC written to {qc_dir}")
    elif args.dod_qc:
        print("Skipping DoD QC (need --before-dsm and --after-dsm).")


if __name__ == "__main__":
    main()

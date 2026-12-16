"""Benchmark 2D vs 3D matcher scores against eye labels.

Ground truth: union of confirmed / rejected pairs from
``manual_match_2024_2025/eval`` and ``stationary_review/eval``, joined by fid.

Reports:
  - Pair discrimination: ROC AUC (Mann-Whitney) for 2D-only vs 3D scores
  - Confirm rate by score band
  - Assignment recall of confirmed pairs in a new matcher run
  - How many of the 44 reassignment cases now pick the confirmed near partner

Example:
  python -m matching.benchmark_labels \\
    --outdir ../../segmentation/manual_match_2024_2025_3d
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .evaluate_matches import LABEL_CONFIRMED, LABEL_NOT, load_labels_db
from .matcher import BoulderMatcher
from .shape import attach_shape_signatures
from .attributes import compute_basic_attributes
from .surface3d import (
    descriptor_similarity,
    load_surface_cache,
    register_surfaces,
    surface_score,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _mann_whitney_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC via Mann-Whitney U / (n_pos * n_neg). Higher score → more positive."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # For each pos, fraction of neg it beats (0.5 for ties)
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg) + 0.5 * np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _score_bands(scores: np.ndarray, labels: np.ndarray, edges=None) -> list[dict]:
    if edges is None:
        edges = [0.0, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (scores >= lo) & (scores < hi) & np.isfinite(scores)
        n = int(mask.sum())
        n_pos = int(((labels == 1) & mask).sum())
        out.append(
            {
                "band": f"[{lo:.2f},{hi:.2f})",
                "n": n,
                "n_confirmed": n_pos,
                "confirm_rate": (n_pos / n) if n else None,
            }
        )
    return out


def load_eye_labels(paths: list[Path]) -> pd.DataFrame:
    """Union of labeled pairs keyed by (before_fid, after_fid)."""
    rows = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            print(f"Warning: missing labels {path}")
            continue
        db = load_labels_db(path)
        labs = db.get("labels", {})
        if isinstance(labs, list):
            labs = {r["label_id"]: r for r in labs}
        for rec in labs.values():
            lab = rec.get("label")
            if lab not in (LABEL_CONFIRMED, LABEL_NOT):
                continue
            bf, af = rec.get("before_fid"), rec.get("after_fid")
            if bf is None or af is None:
                continue
            rows.append(
                {
                    "before_fid": int(bf),
                    "after_fid": int(af),
                    "label": lab,
                    "y": 1 if lab == LABEL_CONFIRMED else 0,
                    "match_score_at_label": rec.get("match_score"),
                    "distance_m": rec.get("distance_m"),
                    "source": str(path),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Prefer confirmed over rejected if same pair appears twice; then first source
    df = df.sort_values(["before_fid", "after_fid", "y"], ascending=[True, True, False])
    df = df.drop_duplicates(["before_fid", "after_fid"], keep="first").reset_index(drop=True)
    return df


def load_reassignment_cases(csv_path: Path) -> pd.DataFrame:
    """The 44 cases: matcher sent to far wrong partner; near twin exists."""
    df = pd.read_csv(csv_path)
    return df


class _SurveyLike:
    def __init__(self, polygons, surfaces=None):
        self.polygons = polygons
        self.surfaces = surfaces or {}


def _footprint_2d_score(before_row, after_row, search_radius: float = 200.0) -> float:
    """Legacy-ish 2D score used for discrimination (shape+volume+distance)."""
    matcher = BoulderMatcher(
        _SurveyLike(gpd.GeoDataFrame()),
        _SurveyLike(gpd.GeoDataFrame()),
        search_radius=search_radius,
        use_surface3d=False,
    )
    return matcher.score_pair(before_row, after_row)


def _score_pair_3d(
    before_row,
    after_row,
    before_surfaces: dict,
    after_surfaces: dict,
    search_radius: float = 200.0,
) -> dict:
    """Compute 3D surface score components for one fid pair."""
    from shapely.geometry import Point

    bf = int(before_row["source_fid"])
    af = int(after_row["source_fid"])
    distance = Point(before_row["centroid_x"], before_row["centroid_y"]).distance(
        Point(after_row["centroid_x"], after_row["centroid_y"])
    )
    distance_score = max(0.0, 1.0 - distance / search_radius)

    matcher = BoulderMatcher(
        _SurveyLike(gpd.GeoDataFrame()),
        _SurveyLike(gpd.GeoDataFrame()),
        search_radius=search_radius,
        use_surface3d=False,
    )
    footprint = matcher._footprint_score(before_row, after_row)

    sb = before_surfaces.get(bf)
    sa = after_surfaces.get(af)
    desc_sim = 0.5
    used_3d = False
    surf = float("nan")
    icp = {}
    if sb is not None and sa is not None and sb.has_surface and sa.has_surface:
        desc_sim = descriptor_similarity(sb.descriptors, sa.descriptors)
        if len(sb.points) and len(sa.points):
            icp = register_surfaces(sb.points, sa.points)
            surf = surface_score(icp, desc_sim)
            used_3d = True

    if used_3d and math.isfinite(surf):
        final = 0.55 * surf + 0.30 * footprint + 0.15 * distance_score
    else:
        final = 0.85 * footprint + 0.15 * distance_score

    return {
        "score_3d": final,
        "score_2d": 0.70 * footprint
        + 0.20
        * (
            math.exp(
                -abs(math.log(max(before_row["volume"], 1e-6) / max(after_row["volume"], 1e-6)))
            )
            if (
                not np.isnan(before_row.get("volume", np.nan))
                and not np.isnan(after_row.get("volume", np.nan))
                and before_row["volume"] > 0
                and after_row["volume"] > 0
            )
            else 0.5
        )
        + 0.10 * distance_score,
        "footprint": footprint,
        "descriptor_sim": desc_sim,
        "surface_score": surf,
        "used_3d": used_3d,
        "high_tilt": bool(icp.get("high_tilt", False)),
        "icp_rmse_m": icp.get("icp_rmse_m", float("nan")),
        "inlier_frac": icp.get("inlier_frac", float("nan")),
    }


def _load_survey_polygons(pred_path: Path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(pred_path)
    if "source_fid" not in gdf.columns and "before_fid" not in gdf.columns:
        # May already be present as fid-like
        if "fid" in gdf.columns:
            gdf = gdf.rename(columns={"fid": "source_fid"})
    gdf = compute_basic_attributes(gdf)
    gdf = attach_shape_signatures(gdf)
    return gdf


def main():
    root = _project_root()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=root / "segmentation" / "manual_match_2024_2025_3d",
        help="3D matcher run directory (results + cache)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        default=None,
        help="match_labels.json paths (default: manual + stationary_review)",
    )
    parser.add_argument(
        "--reassignment-csv",
        type=Path,
        default=root
        / "segmentation"
        / "manual_match_2024_2025"
        / "analysis"
        / "candidates_stationary_vs_rejected_matcher.csv",
    )
    parser.add_argument("--search-radius", type=float, default=200.0)
    parser.add_argument(
        "--skip-pair-rescore",
        action="store_true",
        help="Only use scores already on match GeoJSON / label records",
    )
    args = parser.parse_args()

    outdir = args.outdir
    analysis_dir = outdir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    label_paths = args.labels or [
        root / "segmentation" / "manual_match_2024_2025" / "eval" / "match_labels.json",
        root
        / "segmentation"
        / "manual_match_2024_2025"
        / "stationary_review"
        / "eval"
        / "match_labels.json",
    ]
    labels = load_eye_labels(label_paths)
    n_conf = int((labels["y"] == 1).sum()) if len(labels) else 0
    n_rej = int((labels["y"] == 0).sum()) if len(labels) else 0
    print(f"Eye labels: {n_conf} confirmed, {n_rej} rejected ({len(labels)} unique fid pairs)")

    # Assignment from new matcher run
    matches_path = outdir / "results" / "matched_boulders.geojson"
    if not matches_path.exists():
        matches_path = outdir / "matched_boulders.geojson"
    matches = gpd.read_file(matches_path) if matches_path.exists() else gpd.GeoDataFrame()
    print(f"New matcher matches: {len(matches)} from {matches_path}")

    assigned = {}
    if len(matches) and "before_fid" in matches.columns and "after_fid" in matches.columns:
        for _, row in matches.iterrows():
            if pd.isna(row.get("before_fid")) or pd.isna(row.get("after_fid")):
                continue
            assigned[int(row["before_fid"])] = {
                "after_fid": int(row["after_fid"]),
                "match_score": float(row.get("match_score", np.nan)),
                "surface_score": float(row.get("surface_score", np.nan))
                if "surface_score" in row.index
                else float("nan"),
                "used_3d": bool(row.get("used_3d", False))
                if "used_3d" in row.index
                else False,
                "high_tilt": bool(row.get("high_tilt", False))
                if "high_tilt" in row.index
                else False,
            }

    # Assignment recall of confirmed pairs
    confirmed = labels[labels["y"] == 1]
    hit = 0
    for _, row in confirmed.iterrows():
        a = assigned.get(int(row["before_fid"]))
        if a and a["after_fid"] == int(row["after_fid"]):
            hit += 1
    recall = hit / n_conf if n_conf else float("nan")

    rejected = labels[labels["y"] == 0]
    still_proposed = 0
    for _, row in rejected.iterrows():
        a = assigned.get(int(row["before_fid"]))
        if a and a["after_fid"] == int(row["after_fid"]):
            still_proposed += 1

    # 44 reassignment cases
    reassign = (
        load_reassignment_cases(args.reassignment_csv)
        if args.reassignment_csv.exists()
        else pd.DataFrame()
    )
    n_reassign_fixed = 0
    n_reassign = len(reassign)
    reassign_detail = []
    if n_reassign:
        # Near twin is after_fid; wrong matcher partner is matcher_after_fid
        for _, row in reassign.iterrows():
            bf = int(row["before_fid"])
            near = int(row["after_fid"])
            wrong = int(row["matcher_after_fid"]) if not pd.isna(row.get("matcher_after_fid")) else None
            a = assigned.get(bf)
            picked = a["after_fid"] if a else None
            fixed = picked == near
            if fixed:
                n_reassign_fixed += 1
            reassign_detail.append(
                {
                    "before_fid": bf,
                    "near_after_fid": near,
                    "old_matcher_after_fid": wrong,
                    "new_matcher_after_fid": picked,
                    "fixed": fixed,
                    "new_score": a["match_score"] if a else None,
                }
            )

    # Pair discrimination scores — prefer full annotation layers so labeled
    # pairs outside the volume-filtered match pool are still scored.
    score_rows = []
    if not args.skip_pair_rescore:
        before_path = outdir / "predictions" / "before_inferred_boulders.geojson"
        after_path = outdir / "predictions" / "after_inferred_boulders.geojson"
        cache_b = outdir / "cache" / "surfaces_before.npz"
        cache_a = outdir / "cache" / "surfaces_after.npz"
        try:
            from .paths import load_paths
            from .survey import load_polygons, filter_boulder_class

            paths = load_paths()
            if paths.get("annotations_24") and Path(paths["annotations_24"]).exists():
                before_path = Path(paths["annotations_24"])
            if paths.get("annotations_25") and Path(paths["annotations_25"]).exists():
                after_path = Path(paths["annotations_25"])
        except Exception:
            paths = {}

        if before_path.exists() and after_path.exists():
            if before_path.suffix.lower() in {".gpkg", ".shp"}:
                from .survey import load_polygons, filter_boulder_class

                before_gdf = filter_boulder_class(load_polygons(before_path))
                after_gdf = filter_boulder_class(load_polygons(after_path))
                before_gdf = compute_basic_attributes(before_gdf)
                after_gdf = compute_basic_attributes(after_gdf)
                before_gdf = attach_shape_signatures(before_gdf)
                after_gdf = attach_shape_signatures(after_gdf)
            else:
                before_gdf = _load_survey_polygons(before_path)
                after_gdf = _load_survey_polygons(after_path)
            before_by_fid = {
                int(r["source_fid"]): r
                for _, r in before_gdf.iterrows()
                if "source_fid" in r.index and pd.notna(r["source_fid"])
            }
            after_by_fid = {
                int(r["source_fid"]): r
                for _, r in after_gdf.iterrows()
                if "source_fid" in r.index and pd.notna(r["source_fid"])
            }
            before_surfaces = load_surface_cache(cache_b) if cache_b.exists() else {}
            after_surfaces = load_surface_cache(cache_a) if cache_a.exists() else {}
            print(
                f"Rescoring labeled pairs with surfaces "
                f"(before={len(before_surfaces)}, after={len(after_surfaces)}) …"
            )
            for i, row in labels.iterrows():
                bf, af = int(row["before_fid"]), int(row["after_fid"])
                if bf not in before_by_fid or af not in after_by_fid:
                    continue
                detail = _score_pair_3d(
                    before_by_fid[bf],
                    after_by_fid[af],
                    before_surfaces,
                    after_surfaces,
                    search_radius=args.search_radius,
                )
                # Also get pure 2D score
                score_2d = _footprint_2d_score(
                    before_by_fid[bf], after_by_fid[af], args.search_radius
                )
                score_rows.append(
                    {
                        "before_fid": bf,
                        "after_fid": af,
                        "y": int(row["y"]),
                        "label": row["label"],
                        "score_2d": score_2d,
                        **detail,
                    }
                )
                if len(score_rows) % 50 == 0:
                    print(f"  scored {len(score_rows)}/{len(labels)} …", flush=True)
        else:
            print("Missing predictions GeoJSON — skipping pair rescoring.")
    else:
        # Fall back to match_score on labels / matches
        for _, row in labels.iterrows():
            bf, af = int(row["before_fid"]), int(row["after_fid"])
            a = assigned.get(bf)
            s3 = a["match_score"] if a and a["after_fid"] == af else row.get("match_score_at_label")
            score_rows.append(
                {
                    "before_fid": bf,
                    "after_fid": af,
                    "y": int(row["y"]),
                    "label": row["label"],
                    "score_2d": row.get("match_score_at_label"),
                    "score_3d": s3,
                }
            )

    scores_df = pd.DataFrame(score_rows)
    auc_2d = auc_3d = float("nan")
    bands_2d = bands_3d = []
    if len(scores_df):
        pos = scores_df["y"] == 1
        if "score_2d" in scores_df.columns:
            auc_2d = _mann_whitney_auc(
                scores_df.loc[pos, "score_2d"].to_numpy(),
                scores_df.loc[~pos, "score_2d"].to_numpy(),
            )
            bands_2d = _score_bands(
                scores_df["score_2d"].to_numpy(dtype=float),
                scores_df["y"].to_numpy(dtype=int),
            )
        if "score_3d" in scores_df.columns:
            auc_3d = _mann_whitney_auc(
                scores_df.loc[pos, "score_3d"].to_numpy(),
                scores_df.loc[~pos, "score_3d"].to_numpy(),
            )
            bands_3d = _score_bands(
                scores_df["score_3d"].to_numpy(dtype=float),
                scores_df["y"].to_numpy(dtype=int),
            )
        scores_df.to_csv(analysis_dir / "pair_scores.csv", index=False)

    summary = {
        "n_confirmed": n_conf,
        "n_rejected": n_rej,
        "n_matches_new": len(matches),
        "assignment_recall_confirmed": recall,
        "n_confirmed_recovered": hit,
        "n_rejected_still_proposed": still_proposed,
        "n_reassignment_cases": n_reassign,
        "n_reassignment_fixed": n_reassign_fixed,
        "reassignment_fix_rate": (n_reassign_fixed / n_reassign) if n_reassign else None,
        "auc_2d": auc_2d,
        "auc_3d": auc_3d,
        "confirm_rate_by_band_2d": bands_2d,
        "confirm_rate_by_band_3d": bands_3d,
        "n_pairs_rescored": len(scores_df),
        "n_high_tilt_matches": int(matches["high_tilt"].sum())
        if len(matches) and "high_tilt" in matches.columns
        else 0,
    }
    (analysis_dir / "benchmark.json").write_text(json.dumps(summary, indent=2))
    if reassign_detail:
        pd.DataFrame(reassign_detail).to_csv(
            analysis_dir / "reassignment_cases.csv", index=False
        )

    # Console table
    print("\n======= Benchmark =======")
    print(f"Confirmed / rejected labels : {n_conf} / {n_rej}")
    print(f"New matcher matches         : {len(matches)}")
    print(f"Confirmed assignment recall : {hit}/{n_conf} = {recall:.3f}" if n_conf else "recall n/a")
    print(f"Rejected still proposed     : {still_proposed}/{n_rej}")
    print(
        f"Reassignment cases fixed    : {n_reassign_fixed}/{n_reassign}"
        + (f" ({n_reassign_fixed/n_reassign:.1%})" if n_reassign else "")
    )
    print(f"AUC 2D                      : {auc_2d:.4f}" if math.isfinite(auc_2d) else "AUC 2D: n/a")
    print(f"AUC 3D                      : {auc_3d:.4f}" if math.isfinite(auc_3d) else "AUC 3D: n/a")
    if bands_3d:
        print("\nConfirm rate by 3D score band:")
        for b in bands_3d:
            rate = b["confirm_rate"]
            rate_s = f"{rate:.2%}" if rate is not None else "n/a"
            print(f"  {b['band']:14s}  n={b['n']:4d}  confirmed={b['n_confirmed']:4d}  rate={rate_s}")
    print(f"\nWrote {analysis_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()

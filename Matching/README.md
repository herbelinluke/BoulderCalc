# Boulder Matching Module

> For the end-to-end model pipeline (dataset build, training, inference,
> evaluation) that produces the polygons matched here, see the canonical guide
> [`../MODEL_TRAINING.md`](../MODEL_TRAINING.md). Run the commands below from
> this `Matching/` directory.

## Overview

The **Boulder Matching Module** matches segmented boulder polygons
between two surveys (e.g., 2024 and 2025) to identify:

-   Matched boulders
-   Newly appeared boulders
-   Disappeared boulders
-   Movement vectors between matched boulders

When both DSMs are available, matching is **3D-surface dominant**: each boulder
is extracted as a height-above-ground 2.5D surface from the DSM, compared with
rotation-invariant descriptors, then rigidly registered with multi-start yaw
ICP. A 2D footprint score remains as a secondary term. Without DSMs (or with
`--no-surface3d`), the legacy shape-first 2D scorer is used.

## Features

-   DSM 3D surface matching (plane-fit heights, descriptors, multi-start ICP)
-   Two-stage shortlist (2D + descriptors → ICP on top-K)
-   High-tilt ICP solutions are **kept and flagged** (`high_tilt`) for manual review
-   Optional legacy 2D shape-first Hungarian assignment
-   Class filter for manual GPKGs (`Class == 0` boulders)
-   Portable `paths.local.yaml` for machine-specific orthos/DSMs/annotations
-   Eye-label GUI with DSM hillshade toggle (`h`) and `--seed-labels`
-   Benchmark vs confirmed / rejected eye labels
-   Synthetic unit tests

## Path configuration

Copy [`../paths.example.yaml`](../paths.example.yaml) to `../paths.local.yaml`
and point orthos/DSMs/annotations at your machine. The usual layout is
`project_root/{2024,2025,tiles,segmentation,BoulderCalc}/`.
`paths.local.yaml` is gitignored.

``` bash
# From Matching/
python -c "from matching.paths import load_paths; print(load_paths())"
```

Helper for manual 2024↔2025 GT matching **with 3D surfaces** (writes a new outdir,
leaving older 2D runs untouched):

``` bash
./run_manual_match.sh
# → segmentation/manual_match_2024_2025_3d/
```

## Installation

``` bash
pip install -r requirements.txt
```

## Inputs

Required:

-   Before-survey polygon layer (`.gpkg` or `.geojson`)
-   After-survey polygon layer (`.gpkg` or `.geojson`)

Optional (required for 3D):

-   Before DSM (`.tif`)
-   After DSM (`.tif`)

All datasets should use the same projected CRS (**EPSG:25829** at this site).

## Running the Matcher

### Manual GT ↔ GT with 3D surfaces (primary recipe)

Matches `july14_24.gpkg` ↔ `july14_25.gpkg`, Class=0, plane-fit volumes ≥ 0.5 m³,
search radius 200 m, shortlist K=5:

``` bash
./run_manual_match.sh
# equivalent:
python -m matching.cli \
  --use-path-config \
  --boulder-class-only \
  --min-volume 0.5 \
  --search-radius 200 \
  --surface3d \
  --shortlist-k 5 \
  --no-dedupe \
  --outdir ../../segmentation/manual_match_2024_2025_3d
```

`--surface3d` is the default whenever both DSMs are given; use `--no-surface3d`
for the legacy 2D scorer. Surfaces are cached under `<outdir>/cache/surfaces_*.npz`.

### Generic polygon layers

``` bash
python -m matching.cli \
  --before data/before.gpkg \
  --after data/after.gpkg \
  --outdir data/results \
  --search-radius 200
```

## Outputs

-   `results/matched_boulders.geojson` — includes `before_fid` / `after_fid`, and
    when 3D is on: `surface_score`, `icp_rmse_m`, `inlier_frac`, `yaw_deg`,
    `tilt_deg`, `high_tilt`, `descriptor_sim`, `footprint_score`, `used_3d`,
    `before_max_height` / `after_max_height`, `rugosity`
-   `results/high_tilt_matches.geojson` — subset with `high_tilt=True` (review)
-   `results/appeared_boulders.geojson` / `disappeared_…` / `movement_vectors.geojson`
-   `predictions/before_inferred_boulders.geojson` / `after_…`
-   `cache/surfaces_{before,after}.npz`
-   `match_summary.json`

## 3D surface method

1. **Extract** — windowed DSM read; robust ring plane fit (two-pass LS, trim top
   20% residuals); heights above plane inside the polygon (negatives → 0);
   resample to ~6 cm; cap at 2,000 points. `has_surface=False` if coverage < 60%.
2. **Descriptors** (rotation-invariant) — height hist, slope hist, D2 pairwise
   distance hist, plus `max_height` / volume / rugosity scalars.
3. **Stage 1** — 2D footprint + descriptor similarity; keep top `shortlist_k`
   partners per 2024 boulder.
4. **Stage 2** — multi-start yaw ICP (PCA ±180° + every 45°); Kabsch/SVD;
   tilt > 25° is **flagged** (`high_tilt`) and softly down-weighted, not dropped.
5. **Final score** — `0.55 * surface_score + 0.30 * footprint_2d + 0.15 * distance`
   (`surface_score = 0.65 * icp_score + 0.35 * descriptor_sim`). Fallback when
   either side lacks a surface: `0.85 * footprint + 0.15 * distance`.

### Limits

-   Surface is DSM-derived **2.5D** (top + slopes; no undercuts).
-   Flipped boulders (visible face changes) are not explicitly handled.
-   ICP tilt above 25° is kept for eye review against ortho + DoD, not rejected.

## Eye verification → verified dataset

``` bash
python -m matching.evaluate_matches \
  --outdir ../../segmentation/manual_match_2024_2025_3d \
  --gt-gt \
  --seed-labels \
    ../../segmentation/manual_match_2024_2025/eval/match_labels.json \
    ../../segmentation/manual_match_2024_2025/stationary_review/eval/match_labels.json
```

`--seed-labels` prefills labels by `(before_fid, after_fid)` so only new/changed
pairs need review. Seeded records carry `seeded_from`.

Keys (coarse label + reason code stored on each record):

| Key | Label | Reason |
|-----|-------|--------|
| `y` | confirmed | same rock (clean outlines) |
| `3` | confirmed | same rock, but outlines differ / split / shadow cut |
| `x` | not_match | different rock |
| `1` | not_match | local twin still in **2025** at the 2024 site |
| `2` | not_match | local twin still in **2024** at the 2025 site |
| `8` | not_match | local twins in **both** years (each rock still at its site) |
| `?` | unsure | could be match; can't confirm (meaningful size) |
| `4` | unsure | too small / don't care |
| `5` | unsure | likely not a match |
| `6` | unsure | dense clutter / can't see |
| `7` | unsure | possible flip |

Also: `j` next unlabeled, `h` DSM hillshade, `c` QGIS extent, `s` save,
`q` save+quit, `n`/`p` navigate, `o` overview zoom.

Status line shows label/reason, 3D metrics when present, and `HIGH_TILT`.

## Benchmark against eye labels

``` bash
python -m matching.benchmark_labels \
  --outdir ../../segmentation/manual_match_2024_2025_3d
```

Uses the union of confirmed (~220) and rejected (~90) pairs from the 2D manual
and stationary-review label DBs. Writes `analysis/benchmark.json` with:

-   ROC AUC (Mann-Whitney) for 2D vs 3D pair scores
-   Confirm rate by score band
-   Assignment recall of confirmed pairs
-   How many of the **44 reassignment cases** (far wrong partner vs near twin)
    now pick the confirmed near partner

**Compiled evaluation packaging** (metrics + checklist for matcher wrap-up and
later detect→match tests):

-   [`segmentation/manual_match_2024_2025_3d/analysis/EVALUATION.md`](../../segmentation/manual_match_2024_2025_3d/analysis/EVALUATION.md)
-   [`…/analysis/evaluation_package.json`](../../segmentation/manual_match_2024_2025_3d/analysis/evaluation_package.json)

## Stationary pre-pass (twin lock)

Before the 200 m Hungarian search, pairs with centroid distance ≤
`--stationary-radius` (default **0.75 m**) and adequate footprint/IoU are
locked 1–1. That stops far impostors from stealing local twins (the assignment
order bug). Matches carry `match_stage=stationary|search`. Disable with
`--no-stationary` or `--stationary-radius 0`.

## Matching Method (legacy 2D)

When `--no-surface3d`:

| Term | Weight | Notes |
|------|--------|-------|
| Shape | 0.70 | PCA-aligned contour Chamfer (+ area fold-in) |
| Volume | 0.20 | DSM log-ratio; 0.5 if missing |
| Distance | 0.10 | Soft prior inside `search_radius` |

## Testing

``` bash
pytest matching_tests/ -v
```

Includes synthetic DSM tests for plane fit, ICP yaw recovery, relief
discrimination, nodata fallback, and a 3D end-to-end matcher case.

## Boulder context tags (density + uniqueness)

Auto-labels each boulder as **isolated / deposit_edge / deposit_dense** primarily
from the segmentation **Class=1 deposit** polygons (inside the deposit → dense,
within ~2 m of the rim → edge, farther away → isolated). Class=0 boulder
neighbors alone under-count dense packs of small unsegmented rocks, so they are
kept only as secondary metrics / fallback. Also scores **uniqueness** from
contour irregularity (circularity, convexity, sharp turns, elongation), optional
DSM rugosity, and a size prior (large L-shapes ≫ round pebbles).

``` bash
# Write auto GeoJSON/CSV under <outdir>/context/ (no GUI)
python -m matching.tag_boulder_context \
  --outdir ../../segmentation/manual_match_2024_2025_3d \
  --compute-only

# Interactive accept / override (same feel as evaluate_matches)
python -m matching.tag_boulder_context \
  --outdir ../../segmentation/manual_match_2024_2025_3d \
  --matched-only
```

| Key | Tag |
|-----|-----|
| `i` / `e` / `d` | density: isolated / deposit_edge / deposit_dense |
| `1` / `2` / `3` | distinct: low / medium / high |
| `f` / `0` / `?` | feature face: yes / no / unsure |
| `a` / Enter | accept all auto suggestions |
| `y` | fill only empty fields from auto |
| `j` | next incomplete | `t` year filter | `h` hillshade | `s`/`q` save |

Outputs: `context/boulder_context_auto.{geojson,csv}`,
`context/boulder_context_labels.json`, `context/boulder_context_tagged.geojson`.

## Future Improvements

-   Staged search radii (50 → 100 → 200 m) for speed
-   Flip-aware matching
-   Short-radius stationary pre-pass / unmatched allowance
-   Confidence-weighted matching
-   Use density / uniqueness tags in matcher priors

# Local-relief background comparison

Pad used: **30.0 m**. Clip: **0.5 m** positive-only.

| method | dense n | dense p50 (m) | dense sat≥0.5 | iso n | iso p50 (m) | iso sat | ctrl p90 (m) | ctrl frac>0.25 | score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| open_d8 | 225 | 0.409 | 0.33 | 70 | 0.496 | 0.50 | 0.155 | 0.073 | 0.457 |
| open_d5 | 225 | 0.349 | 0.24 | 70 | 0.452 | 0.46 | 0.098 | 0.043 | 0.414 |
| open_d3 | 225 | 0.308 | 0.16 | 70 | 0.387 | 0.39 | 0.076 | 0.025 | 0.367 |
| open_d2 | 225 | 0.268 | 0.10 | 70 | 0.306 | 0.19 | 0.060 | 0.015 | 0.285 |
| gauss_s10 | 225 | 0.179 | 0.31 | 70 | 0.000 | 0.23 | 0.125 | 0.034 | 0.174 |

## Investigation anchors
- Dense NN p50: 1.7300959890875551 m
- Dense diam p90: 1.5345892568673447 m
- DSM GSD: {'24': {'gsd_m': 0.030699999999999932, 'nodata': -32767.0, 'size': [84666, 28568]}, '25': {'gsd_m': 0.03348010000000051, 'nodata': -32767.0, 'size': [77636, 25924]}}

Crops under `crops/`.

## Decision

**Adopt morphological opening (square SE 5 m) as the production default**
(`build_rgb_dsm_tiles.py --relief-background opening --relief-opening-se-m 5`).

Reasons (from table above, measured on dense tiles `25_04_35/04_36/05_32/11_14`
and control tiles without boulder annotations):

- Dense-deposit centroid relief p50 roughly **2×** the old Gaussian (0.35 vs 0.18 m).
- Isolated boulders also improve (iso p50 0.45 vs 0.00 m; iso sat 0.46 vs 0.23).
- Natural-terrain control false relief is **not worse** (ctrl p90 0.098 vs 0.125 m).
- `open_d8` scores highest on dense alone but raises control p90; **5 m** is the
  safer default. Use `--relief-opening-se-m 8` for an aggressive A/B.

Invariants kept: padded parent → crop; positive-only; fixed 0.5 m clip.
Gaussian retained via `--relief-background gaussian` (where `--relief-radius-m`
is Gaussian **sigma** in meters).

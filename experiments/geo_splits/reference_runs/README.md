# Stratified coastal reference runs

Metrics and provenance (no weights) for the July 28–29 stratified_coastal runs
trained on the Windows guest (`D:\REU 2026`). Use these as the baseline when
re-running on another machine:

```bash
python BoulderCalculator/experiments/geo_splits/compare_run_setup.py \
    --reference BoulderCalculator/experiments/geo_splits/reference_runs/training_run_coastal_rgb_relief \
    --candidate segmentation/<your_new_run> \
    --tiles segmentation/tiling_rgb_dsm_local_relief_24 segmentation/tiling_rgb_dsm_local_relief_25
```

| Run dir | Setup | Test segm AP50 | Test AR100 |
|---|---|---:|---:|
| `training_run_coastal_rgb_relief` | RGB + local relief, balanced (Run C) | 70.6 | 68.1 |
| `training_run_geo_stratified_coastal_rgb_dsm_balanced` | RGB + elevation DSM, balanced | 52.6 | 66.9 |
| `training_run_coastal_rgb_balanced` | RGB, balanced (Run A) | 52.7 | 64.8 |
| `training_run_coastal_rgb` | RGB, no resample (Run B) | 47.8 | 62.4 |

## How the 70.6 run was built

Produced by `run_stratified_coastal_windows_overnight.py` on `exp/geo-split-weekend`:

- Split `stratified_coastal.yaml`, `--min-area-m2 1.5`, deposits and sub-cutoff
  boulders as `iscrowd`.
- Offline 8× + `--jitter 0.15` on train only; `resample_coco_train.py` with
  `positive_oversample 1.5`, keep deposit/hilly/empty-other 0.15, empty-coast 0.30, seed 42.
- `train_boulder_local.py --four-band --no-rich-aug --max-iter 5000 --batch-size 1
  --image-size 2000 --eval-period 500 --early-stop-metric segm/AP`.
- Local-relief band 4: `build_rgb_dsm_tiles.py --dsm-mode local_relief
  --relief-background opening --relief-opening-se-m 5 --relief-stretch fixed
  --relief-clip-m 0.5 --relief-positive-only --relief-context-buffer-m 60`.

Dataset counts (train 1025 images / 6178 trainable, valid 24 / 101, test 30 / 89)
are identical to the RGB balanced run, so the +18 AP50 comparison is like-for-like.
Validation tracked test (70.3 vs 70.6 AP50) and the validation curve plateaued
smoothly from iteration ~2000, so the number is not a lucky checkpoint pick.

## Encoding matters

`relief_opening_study_comparison.md` shows the Gaussian σ = 10 m background leaves
isolated boulders at ~0 m median relief, while the 5 m opening gives ~0.45 m.
The `main` rewrite of `build_rgb_dsm_tiles.py` uses a Gaussian σ = 10 m background
with a percentile/asinh stretch, i.e. the weaker encoding.

`build_rgb_dsm_tiles.py` skips tiles that already exist without checking which
flags built them, so stale tiles from an earlier recipe can be silently reused
unless `--force` is passed. The `D:\REU 2026` tiling provenance was not copied
here, so confirm the encoding with the band-4 fingerprint printed by
`compare_run_setup.py --tiles`.

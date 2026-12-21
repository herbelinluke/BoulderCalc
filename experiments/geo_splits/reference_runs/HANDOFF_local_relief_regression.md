# Handoff: why can't we reproduce the 70.6 AP50 local-relief run?

Written for an AI assistant (or person) debugging on the second computer.
Read `README.md` in this folder first for the run table and recipe.

## The problem

The reference run `training_run_coastal_rgb_relief` (RGB + local-relief 4-band,
balanced resample, stratified_coastal split, 2000x2000 tiles) scored
**test segm AP50 70.6 / AR100 68.1**. Re-running the "same" setup on the second
computer gives clearly worse results, even after fixing a bug in how local
relief was computed. Goal: find out what differs, or whether 70.6 was inflated.

## Evidence the 70.6 is not inflated

All numbers are in `training_run_coastal_rgb_relief/` in this folder.

- **Same data as the RGB control.** Provenance dataset summaries are identical
  to `training_run_coastal_rgb_balanced`: train 1025 images / 6178 trainable,
  valid 24 / 101, test 30 images / 89 trainable (`iscrowd` ignore regions
  excluded). Resample flags are identical too (positive_oversample 1.5,
  keep_deposit 0.15, keep_hilly 0.15, keep_empty_coast 0.30,
  keep_empty_other 0.15, seed 42). So the +18 AP50 over RGB (52.7) is
  like-for-like.
- **Validation agrees with test.** Valid at best checkpoint: segm AP50 70.3,
  AR100 63.8. Test: AP50 70.6, AR100 68.1. Val-test gap -0.3. RGB balanced has
  a +8.9 gap in the other direction, so this run is not overfit to val.
- **Smooth, plateaued training curve (valid segm AP50).** 24.1 @500, 53.5 @1000,
  65.0 @1500, 69.7 @2000, 69.7 @2500, 70.3 @3000, then flat at 70.3-70.4 to
  iteration 5000. RGB balanced plateaus at 61.6 on valid; RGB+elevation DSM at
  59.6. The gap is present at every eval, not a single lucky checkpoint.
- **Not checkpoint cherry-picking.** `model_best` (chosen on valid segm/AP) and
  `model_final` give nearly the same valid numbers (70.3 vs 70.4).
- **Caveat that is real:** the test set has only 89 trainable instances and
  only ~4 "large" ones, so ARl (92.5) is very noisy. Quote AP50 / AR100 / ARm.
  Seed-to-seed variance on 89 test boulders is probably a few AP50 points, but
  not 18.

## How the 70.6 run was built

Script: `experiments/geo_splits/run_stratified_coastal_windows_overnight.py`
on branch `exp/geo-split-weekend` (Windows guest, `D:\REU 2026`, RTX 3060).

1. COCO from `stratified_coastal.yaml`, `--min-area-m2 1.5`, deposits and
   sub-cutoff boulders as `iscrowd`.
2. Offline 8x aug + `--jitter 0.15`, train only. Valid/test unaugmented.
3. `resample_coco_train.py` with the flags above.
4. Local-relief tiles (constants at the top of the overnight script):
   `build_rgb_dsm_tiles.py --dsm-mode local_relief --relief-background opening
   --relief-opening-se-m 5 --relief-radius-m 10 --relief-stretch fixed
   --relief-clip-m 0.5 --relief-positive-only --relief-context-buffer-m 60`.
   Band 4 = DEM minus a 5 m square morphological grey opening, positive only,
   clipped to [0, 0.5 m], scaled to uint8.
5. `train_boulder_local.py --four-band --no-rich-aug --max-iter 5000
   --batch-size 1 --image-size 2000 --checkpoint-period 1000 --eval-period 500
   --early-stop-patience-iters 1000 --early-stop-metric segm/AP --num-workers 2
   --device cuda`. Pixel mean `[103.53, 116.28, 123.675, 127.5]`, std 1.0.

Exact command and flags: `training_run_coastal_rgb_relief/training_run_provenance.json`.

## Leading hypotheses (most likely first)

1. **Different relief encoding.** The second computer's `main` has a rewritten
   `scripts/build_rgb_dsm_tiles.py` (commit 412df51 "getting metrics again") whose relief uses a **Gaussian sigma=10 m background
   with percentile or asinh stretch**. `relief_opening_study_comparison.md` in
   this folder measured this: the Gaussian leaves isolated boulders at median
   relief ~0.00 m versus ~0.45 m for the 5 m opening, and dense deposits at
   0.18 m versus 0.35 m. Fixing nodata handling in the Gaussian path would not
   restore that signal. The opening/fixed-clip code only exists on
   `exp/geo-split-weekend`.
2. **Stale tiles silently reused.** `build_rgb_dsm_tiles.py` skips tiles that
   already exist (`should_skip_file`) without checking which flags built them.
   Any existing `tiling_rgb_dsm_local_relief_24/25` from an older recipe will be
   reused unless `--force` is passed. The laptop copy of that directory was
   built 2026-07-23 with `--relief-radius-m 10` only, i.e. the old Gaussian
   recipe, so it is a good example of what stale tiles look like.
3. **Different dataset or split.** `main` lacks `stratified_coastal.yaml`,
   `resample_coco_train.py`, the coverage-ignore logic, and the newer
   `gpkg_to_coco.py`. If the second computer trained from a different COCO
   build, the numbers are not comparable. Check the dataset summary counts above.
4. **Different training knobs** (four_band, batch size 1, image size 2000,
   `--no-rich-aug`, pixel mean/std, offline aug on train only, jitter 0.15).
   Cheap to diff with the script below.
5. **Normalization/band mismatch at inference** vs training (band 4 scaling,
   or 3-band weights loaded into a 4-band model).

## Diagnosis steps for the second computer

```bash
git fetch origin
git checkout origin/exp/geo-split-weekend -- \
  experiments/geo_splits/reference_runs experiments/geo_splits/compare_run_setup.py

python BoulderCalculator/experiments/geo_splits/compare_run_setup.py \
  --reference BoulderCalculator/experiments/geo_splits/reference_runs/training_run_coastal_rgb_relief \
  --candidate segmentation/<new_run_dir> \
  --tiles segmentation/tiling_rgb_dsm_local_relief_24 segmentation/tiling_rgb_dsm_local_relief_25
```

The script diffs training flags, dataset counts, resample flags, headline
metrics, and the validation curve, and prints band-4 statistics per tile.

Band-4 fingerprint on 2025 tiles `04_35` and `11_14`, measured on the laptop:

| Encoding | mean | p10 / p50 / p90 | zero fraction |
|---|---:|---|---:|
| opening 5 m, fixed 0.5 m clip, positive-only (the 70.6 recipe) | 56-58 | 0-1 / 33-35 / 145-159 | 0.09-0.18 |
| gaussian sigma 10 m, percentile stretch, signed | 122-142 | 32-101 / 125-130 / 198-209 | 0.00-0.04 |

If the second computer's tiles look like the Gaussian row, that is the cause.
Then: rebuild with `--force` from `exp/geo-split-weekend` using the flags in
step 4, rebuild the 4-band COCO (`build_coco_rgb_dsm.py`), re-augment/resample,
and retrain.

Also check, in order:
- Does `tiling_provenance.json` in each relief tile dir list
  `relief_background: opening`, `relief_stretch: fixed`, `relief_clip_m: 0.5`,
  `relief_context_buffer_m: 60`? (Older dirs may have no provenance at all.)
- Are the dataset summary counts (train 1025 / 6178 trainable, valid 24 / 101,
  test 30 / 89) identical in the new run's `training_run_provenance.json`?
- Is `four_band` true, with pixel_mean/std of length 4?
- Is the evaluation using the same `testing_annotations.json` (89 trainable)?

## Merge note

`exp/geo-split-weekend` and `origin/main` conflict in `MODEL_TRAINING.md` and
`scripts/build_rgb_dsm_tiles.py` (main rewrote relief with a Gaussian
background and added full-DSM background caching). Do not resolve in favor of
main for relief without checking the opening recipe survives. The best merge
keeps the opening background, fixed clip, positive-only and context-buffer
options, and adds main's improvements (valid-mask NaN handling) on top.

## Suggested prompt for the other chat

> Read `experiments/geo_splits/reference_runs/HANDOFF_local_relief_regression.md`
> and `README.md` in that folder. Using `compare_run_setup.py`, find why my
> rgb + local-relief balanced run scores much lower than the 70.6 test AP50
> reference. Check the relief tile encoding first (band-4 fingerprint and
> tiling_provenance.json), then dataset counts and training flags.

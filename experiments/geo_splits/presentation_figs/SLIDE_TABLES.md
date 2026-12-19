# Segmentation results cheat sheet

All metrics are **segmentation (masks)**, not bounding boxes.
F1* = harmonic mean of AP50 and AR100 (percent scale).
Deltas = Method − RGB balanced (positive = better than baseline).

## Main leaderboard (test, model_best)
|   Rank | Method             |   AP50 |   AR100 |   F1* |   Test GT |
|-------:|:-------------------|-------:|--------:|------:|----------:|
|      1 | Local-relief + DSM |   70.6 |    68.1 |  69.3 |        89 |
|      2 | Elevation DSM      |   52.6 |    66.9 |  58.9 |        89 |
|      3 | Drop deposits      |   50.1 |    64.9 |  56.6 |        89 |
|      4 | RGB balanced       |   52.7 |    64.8 |  58.1 |        89 |
|      5 | Drop dep + small   |   44.4 |    64.6 |  52.6 |        89 |
|      6 | Min area 1.0 m²    |   55.1 |    63.2 |  58.8 |       163 |
|      7 | RGB no resample    |   47.8 |    62.4 |  54.1 |        89 |
|      8 | Chips 1024         |   22.4 |    58   |  32.3 |        96 |
|      9 | Chips 512          |   10.7 |    54.2 |  17.9 |       111 |

## Fair 2000² only
|   Rank | Method             | Theme      |   AP50 |   AR100 |   F1* |   Val AP50 |
|-------:|:-------------------|:-----------|-------:|--------:|------:|-----------:|
|      1 | Local-relief + DSM | Modality   |   70.6 |    68.1 |  69.3 |       70.3 |
|      2 | Elevation DSM      | Modality   |   52.6 |    66.9 |  58.9 |       59.6 |
|      3 | Drop deposits      | Annotation |   50.1 |    64.9 |  56.6 |       55.9 |
|      4 | RGB balanced       | Baseline   |   52.7 |    64.8 |  58.1 |       61.6 |
|      5 | Drop dep + small   | Annotation |   44.4 |    64.6 |  52.6 |       57   |
|      6 | RGB no resample    | Resample   |   47.8 |    62.4 |  54.1 |       59.3 |

## Deltas vs RGB balanced
| Method             |   AP50 |   AR100 |   F1* |   Δ AP50 |   Δ AR100 |   Δ F1* | Winner (F1*)       |
|:-------------------|-------:|--------:|------:|---------:|----------:|--------:|:-------------------|
| Local-relief + DSM |   70.6 |    68.1 |  69.3 |     17.9 |       3.3 |    11.2 | Local-relief + DSM |
| Elevation DSM      |   52.6 |    66.9 |  58.9 |     -0.1 |       2   |     0.8 | Elevation DSM      |
| RGB no resample    |   47.8 |    62.4 |  54.1 |     -4.9 |      -2.5 |    -4   | RGB balanced       |
| Drop deposits      |   50.1 |    64.9 |  56.6 |     -2.6 |       0.1 |    -1.6 | RGB balanced       |
| Drop dep + small   |   44.4 |    64.6 |  52.6 |     -8.3 |      -0.2 |    -5.5 | RGB balanced       |

## Older runs (context — different splits / no resample)
| Method                         | Split                           | Resample   |   Val AP50 |   Val AR100 |   F1* (val) | Metric source      | Note                                        |
|:-------------------------------|:--------------------------------|:-----------|-----------:|------------:|------------:|:-------------------|:--------------------------------------------|
| Old local-relief               | legacy coastal (not stratified) | no         |       52.9 |        53.8 |        53.3 | metrics_valid.json | Same holdout as old elevation DSM; val only |
| Old elevation DSM              | legacy coastal (not stratified) | no         |       55.1 |        52.9 |        54   | metrics_valid.json | Paired with old local-relief                |
| Old DSM + rich aug, no iscrowd | legacy / unclear                | no         |       26.7 |        48.6 |        34.5 | metrics_valid.json | Shows rich-aug + trainable deposits hurts   |
| Geo baseline (val)             | geo baseline blocks             | no         |       60.8 |        58.1 |        59.4 | metrics_valid.json | Weekend geo-split series; val only          |
| Geo sporadic aligned (val)     | sporadic_aligned                | no         |       42.1 |        58.8 |        49   | metrics_valid.json | Different holdout geography                 |
| Geo north–south (val)          | north_south                     | no         |       48.9 |        56.4 |        52.4 | metrics_valid.json | Different holdout geography                 |
| Geo blocks alt A (val)         | blocks_alt_a                    | no         |       60   |        57.9 |        58.9 | metrics_valid.json | Different holdout geography                 |
| Geo blocks alt B (val)         | blocks_alt_b                    | no         |       41.5 |        59.8 |        49   | metrics_valid.json | Different holdout geography                 |

## Old vs now (do not rank together)
| Setting                                           |   AP50 |   AR100 | Split              | Comparable?      |
|:--------------------------------------------------|-------:|--------:|:-------------------|:-----------------|
| NOW — stratified + resample — Local-relief (TEST) |   70.6 |    68.1 | stratified_coastal | primary result   |
| NOW — stratified + resample — RGB balanced (TEST) |   52.7 |    64.8 | stratified_coastal | primary baseline |
| OLD — legacy coastal — Local-relief (VAL only)    |   52.9 |    53.8 | legacy coastal     | context only     |
| OLD — legacy coastal — Elevation DSM (VAL only)   |   55.1 |    52.9 | legacy coastal     | context only     |
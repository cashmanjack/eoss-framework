# Why model v1 misses on real data (2026-12-03, tethys; predictions: model/predictions_diag_misses.md, committed first)

## Predictions scored

- P1 counts, recorder over replay C in [1.00, 1.15] in 20 of 24: MISSED (15 of 24; all 9 misses are the three space separated files). Against the points RTNN really built, 24 of 24 (1.005 to 1.11), found after the fact. Recorder over v1 mean q at least 3 in 18 of 24: HELD (18).
- P2 slow factor at most 3 in 18 cells: HELD (24, largest 1.53). Chain binds in at most 2: HELD (0). Warp maximum lowers the held out error by less than 0.15: HELD (0.59 to 0.56).
- P3 occupancy below 0.75 in 16 cells: HELD (21).
- P4 v2a mean abs ln at most 1.0, 10 within 2x, r at least 0.85: MISSED with the 3D counts the predictions assumed (1.70, 7, 0.865); HELD only with the as run points, which needed the reader fault found afterwards (0.70, 15, 0.979).
- P5 fitted cost, 16 within 2x and mean abs ln at most 0.6: MISSED narrowly on the second part (16, 0.61).
- M2 Mochi slow factor at most 2 in frames 0 and 9 and still 1.5x short with warp maxima: HELD (1.66, 1.84; 2.9 to 3.7x short).
- M3 Mochi mean lanes below 16 of 32 at frame 0: MISSED (19.23). Dividing the callback part by the occupancy cannot close the gap either way: callbacks are about 11 percent of warp time (F168).

## 1. Candidates per query: CPU replay against the recorder

RTNN reads each line with `sscanf "%lf,%lf,%lf"`. The three Arkade files are space separated, so RTNN built them as (x, 0, 0). "as run" is the replay of what RTNN built; "3D" is the data the table intended (and v1 used).

| dataset | K | replay C, 3D | replay C, as run | recorder calls/query | recorder / 3D | recorder / as run | v1 mean q | recorder / v1 q |
|---|---|---|---|---|---|---|---|---|
| 3DRoad | 5 | 154.2 | 154.2 | 162.1 | 1.05 | 1.051 | 7.6 | 21.3 |
| 3DRoad | 50 | 836.2 | 836.2 | 870.2 | 1.04 | 1.041 | 68.3 | 12.7 |
| 3DRoad | 128 | 1643.8 | 1643.8 | 1697.8 | 1.03 | 1.033 | 173.1 | 9.81 |
| Porto 1M | 5 | 1841.1 | 1841.1 | 1897.1 | 1.03 | 1.030 | 7.4 | 257 |
| Porto 1M | 50 | 30358.3 | 30358.3 | 30971.1 | 1.02 | 1.020 | 69.1 | 448 |
| Porto 1M | 128 | 110888.7 | 110888.7 | 112505.4 | 1.01 | 1.015 | 174.3 | 645 |
| uniform 1M | 5 | 23.8 | 23.8 | 26.3 | 1.11 | 1.107 | 11.0 | 2.39 |
| uniform 1M | 50 | 184.3 | 184.3 | 203.1 | 1.1 | 1.102 | 104.1 | 1.95 |
| uniform 1M | 128 | 458.8 | 458.8 | 502.1 | 1.09 | 1.094 | 264.4 | 1.9 |
| bunny | 5 | 33.0 | 33.0 | 35.5 | 1.08 | 1.075 | 9.0 | 3.93 |
| bunny | 50 | 387.0 | 387.0 | 414.3 | 1.07 | 1.071 | 85.3 | 4.86 |
| bunny | 128 | 984.3 | 984.3 | 1049.1 | 1.07 | 1.066 | 220.3 | 4.76 |
| dragon | 5 | 18.9 | 18.9 | 20.6 | 1.09 | 1.092 | 9.1 | 2.28 |
| dragon | 50 | 161.3 | 161.3 | 174.3 | 1.08 | 1.081 | 84.3 | 2.07 |
| dragon | 128 | 396.9 | 396.9 | 428.7 | 1.08 | 1.080 | 213.2 | 2.01 |
| Gowalla | 5 | 4154.2 | 11532.9 | 11618.9 | 2.8 | 1.007 | 8.6 | 1.36e+03 |
| Gowalla | 50 | 13457.6 | 39605.5 | 39806.9 | 2.96 | 1.005 | 75.4 | 528 |
| Gowalla | 128 | 21042.3 | 61319.0 | 61672.3 | 2.93 | 1.006 | 202.3 | 305 |
| Glove 3D | 5 | 1747.7 | 142129.2 | 143015.7 | 81.8 | 1.006 | 11.4 | 1.25e+04 |
| Glove 3D | 50 | 18060.8 | 309833.7 | 311442.8 | 17.2 | 1.005 | 105.0 | 2.97e+03 |
| Glove 3D | 128 | 38077.6 | 397232.1 | 400022.9 | 10.5 | 1.007 | 265.5 | 1.51e+03 |
| Manuscript | 5 | 7.0 | 4502.5 | 4543.0 | 646 | 1.009 | 6.5 | 696 |
| Manuscript | 50 | 77.1 | 14934.5 | 15058.1 | 195 | 1.008 | 75.1 | 200 |
| Manuscript | 128 | 203.4 | 24733.8 | 24955.5 | 123 | 1.009 | 181.8 | 137 |

## 2. Slowest warp in launch order, and 3. lane occupancy

Launch order is RTNN's default query sort. slow = sum of 32 x warp maximum over sum of calls. chain = largest per query calls x 575 cycles. Occupancy = mean active lanes per intersection callback.

| dataset | K | calls/query | warp max (mean over warps) | slow factor | largest query | chain ms | measured search ms | mean lanes of 32 | occupancy | callbacks with <= 8 lanes |
|---|---|---|---|---|---|---|---|---|---|---|
| 3DRoad | 5 | 162.1 | 205.5 | 1.27 | 1404 | 0.323 | 1.832 | 14.91 | 0.47 | 0.40 |
| 3DRoad | 50 | 870.2 | 976.8 | 1.12 | 5498 | 1.265 | 10.843 | 16.45 | 0.51 | 0.35 |
| 3DRoad | 128 | 1697.8 | 1848.4 | 1.09 | 9511 | 2.188 | 38.536 | 16.87 | 0.53 | 0.34 |
| Porto 1M | 5 | 1897.1 | 2903.1 | 1.53 | 13024 | 2.996 | 41.768 | 11.32 | 0.35 | 0.51 |
| Porto 1M | 50 | 30971.1 | 35450.4 | 1.14 | 108681 | 24.997 | 783.734 | 14.38 | 0.45 | 0.40 |
| Porto 1M | 128 | 112505.4 | 120689.8 | 1.07 | 271162 | 62.367 | 3914.070 | 15.11 | 0.47 | 0.37 |
| uniform 1M | 5 | 26.3 | 36.3 | 1.38 | 54 | 0.012 | 1.215 | 12.86 | 0.40 | 0.48 |
| uniform 1M | 50 | 203.1 | 231.9 | 1.14 | 289 | 0.066 | 9.341 | 14.45 | 0.45 | 0.43 |
| uniform 1M | 128 | 502.1 | 554.9 | 1.11 | 647 | 0.149 | 42.594 | 14.68 | 0.46 | 0.42 |
| bunny | 5 | 35.5 | 44.1 | 1.24 | 121 | 0.028 | 0.531 | 14.90 | 0.47 | 0.42 |
| bunny | 50 | 414.3 | 479.9 | 1.16 | 1365 | 0.314 | 5.500 | 15.87 | 0.50 | 0.38 |
| bunny | 128 | 1049.1 | 1184.9 | 1.13 | 3031 | 0.697 | 28.892 | 15.99 | 0.50 | 0.38 |
| dragon | 5 | 20.6 | 25.2 | 1.22 | 115 | 0.026 | 3.947 | 15.16 | 0.47 | 0.41 |
| dragon | 50 | 174.3 | 191.8 | 1.10 | 644 | 0.148 | 26.319 | 16.63 | 0.52 | 0.35 |
| dragon | 128 | 428.7 | 459.9 | 1.07 | 1216 | 0.280 | 138.763 | 16.69 | 0.52 | 0.36 |
| Gowalla | 5 | 11618.9 | 12515.4 | 1.08 | 44270 | 10.182 | 218.960 | 17.85 | 0.56 | 0.31 |
| Gowalla | 50 | 39806.9 | 40542.1 | 1.02 | 109703 | 25.232 | 813.474 | 20.43 | 0.64 | 0.24 |
| Gowalla | 128 | 61672.3 | 62426.8 | 1.01 | 147871 | 34.010 | 2563.450 | 19.69 | 0.62 | 0.24 |
| Glove 3D | 5 | 143015.7 | 143237.4 | 1.00 | 231430 | 53.229 | 1762.960 | 20.25 | 0.63 | 0.22 |
| Glove 3D | 50 | 311442.8 | 311792.6 | 1.00 | 486256 | 111.839 | 4640.540 | 22.61 | 0.71 | 0.17 |
| Glove 3D | 128 | 400022.9 | 400574.1 | 1.00 | 608969 | 140.063 | 7626.310 | 20.02 | 0.63 | 0.22 |
| Manuscript | 5 | 4543.0 | 4572.6 | 1.01 | 4965 | 1.142 | 76.409 | 23.92 | 0.75 | 0.15 |
| Manuscript | 50 | 15058.1 | 15101.8 | 1.00 | 16262 | 3.740 | 309.704 | 25.12 | 0.79 | 0.12 |
| Manuscript | 128 | 24955.5 | 25012.1 | 1.00 | 26847 | 6.175 | 974.101 | 26.20 | 0.82 | 0.10 |

## Models over the 24 cells (error of predicted against measured search time)

LODO = one cost per candidate fitted on the other seven datasets (110 fixed cycles kept), predicted on the held out one.

| model | mean abs ln error | typical factor | within 2x of 24 | mean abs error ms | r (ln) | r (linear) | fitted cycles per candidate |
|---|---|---|---|---|---|---|---|
| v1 frozen (3D replay, early stop rule) | 4.16 | 64.03 | 0 | 999.1 | 0.579 | 0.196 | - |
| v1 rule on as run points (S = C in 1D, so Ce = min(C, K)) | 4.39 | 80.97 | 0 | 999.7 | 0.583 | 0.145 | - |
| v1 + 3D replay counts, no early stop | 1.70 | 5.49 | 7 | 831.6 | 0.865 | 0.680 | - |
| v2a: as run points, no early stop (nothing fitted) | 0.70 | 2.01 | 15 | 285.2 | 0.979 | 0.947 | - |
| v2a + output buffer term (F220, post hoc) | 0.63 | 1.88 | 15 | 284.2 | 0.982 | 0.947 | - |
| LODO mean candidates (recorder) | 0.59 | 1.80 | 16 | 833.9 | 0.978 | 0.941 | 9.26 (folds 8.47 to 10.63) |
| LODO warp maximum (slowest lane) | 0.56 | 1.76 | 16 | 694.9 | 0.977 | 0.946 | 8.41 (folds 7.71 to 9.49) |
| LODO callbacks x 32 (occupancy) | 0.48 | 1.62 | 18 | 544.1 | 0.982 | 0.964 | 5.08 (folds 4.69 to 5.54) |
| v2b: LODO CPU replay as run | 0.61 | 1.85 | 16 | 880.7 | 0.977 | 0.940 | 8.73 (folds 7.93 to 10.07) |
| v2b + output buffer term | 0.57 | 1.77 | 16 | 794.0 | 0.979 | 0.940 | 8.12 (folds 7.47 to 9.40) |

## Expected error per cell

| dataset | K | measured ms | v1 ms | v1 pred/meas | v2a ms | v2a pred/meas | v2 proposed (v2a+buffer) ms | v2 pred/meas | v2b (held out) ms | v2b pred/meas | v2b+buffer ms | v2b+buffer pred/meas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3DRoad | 5 | 1.832 | 0.180 | 0.0985 | 1.159 | 0.633 | 1.191 | 0.65 | 1.893 | 1.03 | 1.787 | 0.975 |
| 3DRoad | 50 | 10.843 | 0.545 | 0.0502 | 5.662 | 0.522 | 5.984 | 0.552 | 9.623 | 0.887 | 9.197 | 0.848 |
| 3DRoad | 128 | 38.536 | 1.174 | 0.0305 | 10.995 | 0.285 | 11.818 | 0.307 | 18.777 | 0.487 | 18.131 | 0.471 |
| Porto 1M | 5 | 41.768 | 0.412 | 0.00986 | 28.277 | 0.677 | 28.351 | 0.679 | 50.043 | 1.2 | 45.999 | 1.1 |
| Porto 1M | 50 | 783.734 | 1.263 | 0.00161 | 461.256 | 0.589 | 461.996 | 0.589 | 819.991 | 1.05 | 752.852 | 0.961 |
| Porto 1M | 128 | 3914.070 | 2.716 | 0.000694 | 1683.958 | 0.43 | 1685.853 | 0.431 | 2994.267 | 0.765 | 2748.230 | 0.702 |
| uniform 1M | 5 | 1.215 | 0.462 | 0.38 | 0.685 | 0.564 | 0.759 | 0.625 | 0.917 | 0.754 | 0.956 | 0.787 |
| uniform 1M | 50 | 9.341 | 1.746 | 0.187 | 3.122 | 0.334 | 3.862 | 0.413 | 4.860 | 0.52 | 5.338 | 0.571 |
| uniform 1M | 128 | 42.594 | 3.959 | 0.0929 | 7.290 | 0.171 | 9.184 | 0.216 | 11.604 | 0.272 | 12.848 | 0.302 |
| bunny | 5 | 0.531 | 0.157 | 0.297 | 0.299 | 0.563 | 0.326 | 0.614 | 0.419 | 0.79 | 0.424 | 0.799 |
| bunny | 50 | 5.500 | 0.539 | 0.098 | 2.246 | 0.408 | 2.514 | 0.457 | 3.619 | 0.658 | 3.635 | 0.661 |
| bunny | 128 | 28.892 | 1.214 | 0.042 | 5.532 | 0.191 | 6.218 | 0.215 | 9.021 | 0.312 | 9.066 | 0.314 |
| dragon | 5 | 3.947 | 1.570 | 0.398 | 2.204 | 0.558 | 2.471 | 0.626 | 2.882 | 0.73 | 3.053 | 0.774 |
| dragon | 50 | 26.319 | 5.318 | 0.202 | 10.007 | 0.38 | 12.678 | 0.482 | 15.562 | 0.591 | 17.450 | 0.663 |
| dragon | 128 | 138.763 | 11.743 | 0.0846 | 22.921 | 0.165 | 29.759 | 0.214 | 36.547 | 0.263 | 41.464 | 0.299 |
| Gowalla | 5 | 218.960 | 0.548 | 0.0025 | 226.474 | 1.03 | 226.569 | 1.03 | 424.601 | 1.94 | 392.255 | 1.79 |
| Gowalla | 50 | 813.474 | 1.731 | 0.00213 | 776.722 | 0.955 | 777.678 | 0.956 | 1457.076 | 1.79 | 1346.629 | 1.66 |
| Gowalla | 128 | 2563.450 | 3.974 | 0.00155 | 1202.327 | 0.469 | 1204.772 | 0.47 | 2255.671 | 0.88 | 2085.641 | 0.814 |
| Glove 3D | 5 | 1762.960 | 0.558 | 0.000316 | 2597.528 | 1.47 | 2597.617 | 1.47 | 5226.289 | 2.96 | 4866.833 | 2.76 |
| Glove 3D | 50 | 4640.540 | 2.099 | 0.000452 | 5662.002 | 1.22 | 5662.893 | 1.22 | 11392.533 | 2.46 | 10609.639 | 2.29 |
| Glove 3D | 128 | 7626.310 | 4.744 | 0.000622 | 7259.040 | 0.952 | 7261.320 | 0.952 | 14606.043 | 1.92 | 13603.448 | 1.78 |
| Manuscript | 5 | 76.409 | 0.862 | 0.0113 | 148.745 | 1.95 | 148.906 | 1.95 | 305.092 | 3.99 | 285.013 | 3.73 |
| Manuscript | 50 | 309.704 | 2.904 | 0.00938 | 491.760 | 1.59 | 493.362 | 1.59 | 1010.285 | 3.26 | 944.765 | 3.05 |
| Manuscript | 128 | 974.101 | 6.078 | 0.00624 | 813.969 | 0.836 | 818.072 | 0.84 | 1672.704 | 1.72 | 1565.645 | 1.61 |

## Subsets (the 15 cells whose data RTNN read correctly)

| model | mean abs ln error, 15 cells | within 2x | r (ln) | mean abs ln error, 9 Arkade cells |
|---|---|---|---|---|
| v1 frozen (3D replay, early stop rule) | 2.92 | 0 | 0.615 | 6.22 |
| v1 rule on as run points (S = C in 1D, so Ce = min(C, K)) | 3.15 | 0 | 0.640 | 6.46 |
| v1 + 3D replay counts, no early stop | 0.94 | 7 | 0.979 | 2.98 |
| v2a: as run points, no early stop (nothing fitted) | 0.94 | 7 | 0.979 | 0.31 |
| v2a + output buffer term (F220, post hoc) | 0.83 | 7 | 0.984 | 0.31 |
| LODO mean candidates (recorder) | 0.48 | 11 | 0.981 | 0.76 |
| LODO warp maximum (slowest lane) | 0.49 | 11 | 0.975 | 0.69 |
| LODO callbacks x 32 (occupancy) | 0.44 | 12 | 0.976 | 0.55 |
| v2b: LODO CPU replay as run | 0.51 | 11 | 0.979 | 0.79 |
| v2b + output buffer term | 0.47 | 11 | 0.983 | 0.74 |

## Mochi (existing triton recorder files, F165 to F168; lane probe of F231)

Counts: the replay with true leaf slot contents is within 1.4 to 2.9 percent of the recorder in every frame (F166, not redone).

| frame | recorder calls/query | warp max (mean) | slow factor | measured span ms | F127 form with mean ms | same with warp maximum ms | chain of the largest query ms |
|---|---|---|---|---|---|---|---|
| 0 | 1.075 | 1.79 | 1.66 | 0.1055 | 0.0339 | 0.0348 | 0.0007 |
| 1 | 1.075 | 1.79 | 1.66 | 0.0993 | 0.0339 | 0.0348 | 0.0007 |
| 2 | 1.075 | 1.79 | 1.66 | 0.0993 | 0.0339 | 0.0348 | 0.0007 |
| 3 | 1.075 | 1.79 | 1.66 | 0.0993 | 0.0339 | 0.0348 | 0.0007 |
| 4 | 1.075 | 1.79 | 1.66 | 0.0993 | 0.0339 | 0.0348 | 0.0007 |
| 5 | 2.651 | 5.94 | 2.24 | 0.0993 | 0.0360 | 0.0406 | 0.0028 |
| 6 | 3.713 | 8.07 | 2.17 | 0.1126 | 0.0375 | 0.0435 | 0.0041 |
| 7 | 5.764 | 11.16 | 1.94 | 0.1393 | 0.0403 | 0.0478 | 0.0053 |
| 8 | 8.464 | 15.78 | 1.86 | 0.1812 | 0.0440 | 0.0541 | 0.0083 |
| 9 | 12.941 | 23.81 | 1.84 | 0.2386 | 0.0502 | 0.0652 | 0.0120 |

Mochi lane occupancy, frame 0 (three probe runs): 
- 20261117T184531_1_f0_launch1: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.08
- 20261117T184531_1_f0_launch2to400: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.00
- 20261117T184531_2_f0_launch1: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.08
- 20261117T184531_2_f0_launch2to400: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.00
- 20261117T184531_3_f0_launch1: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.08
- 20261117T184531_3_f0_launch2to400: mean lanes per callback 19.23 of 32 (0.60), callbacks with <= 8 lanes 0.44, callback share of warp time 0.00

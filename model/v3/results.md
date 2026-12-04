# Model v3 with replayed counts: results (2026-12-04, tethys; CPU fit, counts from OptiX built trees on the RTX 4090, times from the RTX 6000 Ada)

NOT BLIND. Form and constants were shaped on these 24 cells. Leave one dataset out does not remove the choice of the form, of c, or of the K term, so its errors are optimistic.

## Predictions scored
- C1 holds: slot record counts sum to the point count in all 24 trees, reading the low 6 bits of the slot type (F519). The first walk used 3 bits, as the committed prediction text and README had it, and failed on crowded trees; it was changed before any fit.
- C2 holds: replayed q over the recorder's calls per query is 0.985 to 1.019 on all 24. The first comparison failed on the 9 arkR cells because the 2026-12-03 recorder files for them were made on the (x, 0, 0) input of Finding 604; those 9 were recorded again on the comma files.
- C3 holds weakly: q / (n + l) is 0.50 to 5.71, median 1.75, inside 1.5 to 6 in 14 of 24.
- C4 FAILS for the frozen choice (better than predicted): 0.221 and 24 of 24 with c = 5.5. With c = 0.56 it is 0.354 and 22 of 24, inside the prediction.
- C5 holds: with c = 5.5 the node and leaf slot term is above 10 percent in 20 of 24 cells (median 22, max 63 percent); the chain term binds in none.

| model | constants | mean abs error ms | mean abs ln error | within 2x | r (ln) |
|---|---|---|---|---|---|
| v1 (frozen) | - | 380.1 | 3.308 | 1 of 24 | 0.571 |
| v2 (frozen) | - | 211.4 | 0.740 | 13 of 24 | 0.986 |
| v3 c = 0.56, in sample | a0 8.382, a1 0.0734 | 143.2 | 0.298 | 22 of 24 | 0.994 |
| v3 c = 0.56, leave one dataset out | a0 7.37 to 8.56, a1 0.063 to 0.095 | 149.8 | 0.354 | 22 of 24 | 0.993 |
| c = 0.56 without K term, leave one dataset out | - | 111.9 | 0.397 | 19 of 24 | 0.984 |
| v3 c = 5.5, in sample | a0 6.212, a1 0.0584 | 64.6 | 0.188 | 24 of 24 | 0.995 |
| v3 c = 5.5, leave one dataset out | a0 5.24 to 6.35, a1 0.061 to 0.090 | 121.9 | 0.221 | 24 of 24 | 0.995 |
| c = 5.5 without K term, leave one dataset out | - | 87.5 | 0.290 | 21 of 24 | 0.988 |

FREEZE: c = 5.5, a0 = 6.2123, a1 = 0.05840
c = 0.56: node and leaf slot term share of T_thr median 0.022, max 0.113, above 0.10 in 1 cells; chain binds in 0 cells
c = 5.5: node and leaf slot term share of T_thr median 0.221, max 0.628, above 0.10 in 20 cells; chain binds in 0 cells
q / (n + l): min 0.50, median 1.75, max 5.71; cells in 1.5 to 6: 14 of 24

| dataset | K | mean n | mean l | mean q | measured ms | v2 pred/meas | v3 in sample pred/meas | v3 LODO pred/meas |
|---|---|---|---|---|---|---|---|---|
| 3droad | 5 | 13.7 | 58.7 | 161.6 | 1.832 | 0.65 | 0.99 | 0.93 |
| 3droad | 50 | 30.5 | 209.9 | 871.6 | 10.843 | 0.55 | 1.08 | 1.05 |
| 3droad | 128 | 45.5 | 352.7 | 1701.3 | 38.536 | 0.31 | 0.83 | 0.84 |
| porto1m | 5 | 47.0 | 363.6 | 1867.9 | 41.768 | 0.68 | 0.97 | 0.87 |
| porto1m | 50 | 481.6 | 4913.5 | 30692.7 | 783.734 | 0.59 | 1.12 | 1.18 |
| porto1m | 128 | 1679.1 | 17833.5 | 111352.0 | 3914.070 | 0.43 | 1.17 | 1.42 |
| uni1m | 5 | 18.3 | 21.6 | 26.2 | 1.215 | 0.62 | 0.96 | 0.93 |
| uni1m | 50 | 48.6 | 149.2 | 201.7 | 9.341 | 0.41 | 0.96 | 0.95 |
| uni1m | 128 | 83.2 | 339.7 | 498.9 | 42.594 | 0.22 | 0.65 | 0.65 |
| bunny | 5 | 13.2 | 28.0 | 35.5 | 0.531 | 0.61 | 0.93 | 0.90 |
| bunny | 50 | 40.0 | 227.0 | 412.9 | 5.500 | 0.46 | 1.02 | 1.00 |
| bunny | 128 | 67.9 | 467.3 | 1044.6 | 28.892 | 0.22 | 0.63 | 0.63 |
| dragon | 5 | 12.1 | 17.5 | 20.4 | 3.947 | 0.63 | 0.83 | 0.81 |
| dragon | 50 | 27.1 | 118.0 | 173.4 | 26.319 | 0.48 | 1.02 | 1.01 |
| dragon | 128 | 42.2 | 242.7 | 426.8 | 138.763 | 0.21 | 0.59 | 0.59 |
| arkR_gowalla | 5 | 90.1 | 824.8 | 4292.1 | 107.197 | 0.76 | 1.12 | 1.15 |
| arkR_gowalla | 50 | 245.2 | 2503.1 | 13601.2 | 279.073 | 0.95 | 1.82 | 1.93 |
| arkR_gowalla | 128 | 375.9 | 3896.0 | 21199.3 | 807.637 | 0.51 | 1.42 | 1.55 |
| arkR_glove3d | 5 | 186.0 | 1048.9 | 1892.8 | 50.982 | 0.64 | 1.27 | 1.30 |
| arkR_glove3d | 50 | 934.4 | 7430.1 | 19339.3 | 673.432 | 0.49 | 1.12 | 1.18 |
| arkR_glove3d | 128 | 1575.7 | 13462.0 | 40537.5 | 2168.900 | 0.32 | 1.00 | 1.08 |
| arkR_manuscript | 5 | 8.6 | 6.6 | 7.6 | 1.552 | 0.70 | 0.63 | 0.61 |
| arkR_manuscript | 50 | 17.1 | 58.8 | 82.6 | 9.537 | 0.51 | 0.92 | 0.90 |
| arkR_manuscript | 128 | 26.9 | 134.6 | 216.6 | 33.152 | 0.35 | 0.83 | 0.84 |

| K | v2 | v3 LODO | (mean abs ln error)
|---|---|---|
| 5 | 0.41 | 0.18 |
| 50 | 0.62 | 0.15 |
| 128 | 1.19 | 0.33 |

# Model v3 CANDIDATE: POST HOC, NOT FROZEN, NOT BLIND (2026-12-04, tethys, CPU only; F615). Form and predictions predictions.md

## Verdict
- Leave one dataset out, v3 scores mean abs ln error 0.34 to 0.38 and 22 to 23 of 24 within a factor 2 (v2: 0.74, 13). It was fitted on these cells; v2 was not.
- **The measured node costs are not what helps.** The node term is under 7 percent of the throughput term with 0.56 (median 9 percent with 5.5), b = 3, 6, 12 hardly changes the score, and the latency term (40, 301 or 636) never binds. The gain comes from the two fitted candidate constants.
- The fitted level alone does most of it: without the K term 0.38 to 0.44 and 19 of 24. The K term adds 0.04 to 0.06 in ln error and 3 to 4 cells, but makes mean error in ms worse (106 to 143 without it, 185 to 191 with it).
- Helps: K 128 (ln error 1.19 to 0.41) and K 50 (0.62 to 0.31); uniform, bunny, dragon, 3DRoad at high K, Glove 3D. Does not help: Gowalla K 50 and 128 (over predicted 1.9 to 2.4 times; v2 was 0.95 and 0.51), Porto K 128 (1.6 over), and the small K 5 cells of Manuscript, dragon and uniform (still about 0.4 to 0.6).
- The fitted a0 is 6 to 8 cycles per candidate per SM against v1's 4.9, with 0.06 to 0.1 more per K.

## Tables
| model | fitted a0, a1 | mean abs error ms | mean abs ln error | within 2x | r (ln) |
|---|---|---|---|---|---|
| v1 (frozen) | - | 380.1 | 3.31 | 1 of 24 | 0.571 |
| v2 (frozen) | - | 211.4 | 0.74 | 13 of 24 | 0.986 |
| v3 node 0.56, b 6, latency 301, in sample | 8.29, 0.067 | 156.6 | 0.32 | 22 of 24 | 0.994 |
| v3 node 0.56, b 6, latency 301, leave one dataset out | a0 7.22 to 8.29, a1 0.060 to 0.099 | 184.8 | 0.38 | 22 of 24 | 0.993 |
| v3 node 0.56, b 3, latency 301, in sample | 7.92, 0.071 | 160.3 | 0.32 | 22 of 24 | 0.994 |
| v3 node 0.56, b 3, latency 301, leave one dataset out | a0 7.22 to 8.29, a1 0.060 to 0.094 | 173.8 | 0.37 | 22 of 24 | 0.993 |
| v3 node 0.56, b 12, latency 301, in sample | 8.29, 0.067 | 155.1 | 0.32 | 22 of 24 | 0.994 |
| v3 node 0.56, b 12, latency 301, leave one dataset out | a0 7.56 to 8.29, a1 0.060 to 0.089 | 183.1 | 0.37 | 22 of 24 | 0.993 |
| v3 node 0.56, b 6, latency 40, in sample | 8.29, 0.067 | 156.6 | 0.32 | 22 of 24 | 0.994 |
| v3 node 0.56, b 6, latency 40, leave one dataset out | a0 7.22 to 8.29, a1 0.060 to 0.099 | 184.8 | 0.38 | 22 of 24 | 0.993 |
| v3 node 0.56, b 6, latency 636, in sample | 8.29, 0.067 | 156.6 | 0.32 | 22 of 24 | 0.994 |
| v3 node 0.56, b 6, latency 636, leave one dataset out | a0 7.22 to 8.29, a1 0.060 to 0.099 | 184.8 | 0.38 | 22 of 24 | 0.993 |
| v3 node 5.5, b 6, latency 301, in sample | 6.90, 0.071 | 150.5 | 0.29 | 23 of 24 | 0.995 |
| v3 node 5.5, b 6, latency 301, leave one dataset out | a0 6.59 to 7.22, a1 0.060 to 0.089 | 191.1 | 0.34 | 23 of 24 | 0.993 |
| v3 node 5.5, b 3, latency 301, in sample | 6.01, 0.071 | 151.4 | 0.29 | 23 of 24 | 0.995 |
| v3 node 5.5, b 3, latency 301, leave one dataset out | a0 5.48 to 6.29, a1 0.060 to 0.094 | 190.6 | 0.34 | 23 of 24 | 0.994 |
| v3 node 5.5, b 12, latency 301, in sample | 7.56, 0.071 | 157.4 | 0.29 | 23 of 24 | 0.995 |
| v3 node 5.5, b 12, latency 301, leave one dataset out | a0 6.90 to 7.56, a1 0.060 to 0.094 | 187.0 | 0.34 | 23 of 24 | 0.994 |
| v3 node 5.5, b 6, latency 40, in sample | 6.90, 0.071 | 150.5 | 0.29 | 23 of 24 | 0.995 |
| v3 node 5.5, b 6, latency 40, leave one dataset out | a0 6.59 to 7.22, a1 0.060 to 0.089 | 191.1 | 0.34 | 23 of 24 | 0.993 |
| v3 node 5.5, b 6, latency 636, in sample | 6.90, 0.071 | 150.5 | 0.29 | 23 of 24 | 0.995 |
| v3 node 5.5, b 6, latency 636, leave one dataset out | a0 6.59 to 7.22, a1 0.060 to 0.089 | 191.1 | 0.34 | 23 of 24 | 0.993 |

node 0.56: node term share of T_thr median 0.009, max 0.066, cells under 0.10: 24 of 24; chain binds in 0 cells

node 5.5: node term share of T_thr median 0.086, max 0.451, cells under 0.10: 14 of 24; chain binds in 0 cells

| dataset | K | measured ms | v2 pred/meas | v3 (0.56) LODO pred/meas | v3 (5.5) LODO pred/meas |
|---|---|---|---|---|---|
| 3droad | 5 | 1.832 | 0.65 | 0.91 | 0.95 |
| 3droad | 50 | 10.843 | 0.55 | 1.31 | 1.28 |
| 3droad | 128 | 38.536 | 0.31 | 1.17 | 1.11 |
| porto1m | 5 | 41.768 | 0.68 | 1.20 | 1.17 |
| porto1m | 50 | 783.734 | 0.59 | 1.46 | 1.45 |
| porto1m | 128 | 3914.070 | 0.43 | 1.58 | 1.61 |
| uni1m | 5 | 1.215 | 0.62 | 0.57 | 0.64 |
| uni1m | 50 | 9.341 | 0.41 | 0.74 | 0.74 |
| uni1m | 128 | 42.594 | 0.22 | 0.56 | 0.56 |
| bunny | 5 | 0.531 | 0.61 | 0.63 | 0.68 |
| bunny | 50 | 5.500 | 0.46 | 0.89 | 0.89 |
| bunny | 128 | 28.892 | 0.22 | 0.61 | 0.61 |
| dragon | 5 | 3.947 | 0.63 | 0.53 | 0.62 |
| dragon | 50 | 26.319 | 0.48 | 0.84 | 0.84 |
| dragon | 128 | 138.763 | 0.21 | 0.54 | 0.54 |
| arkR_gowalla | 5 | 107.197 | 0.76 | 1.36 | 1.33 |
| arkR_gowalla | 50 | 279.073 | 0.95 | 2.35 | 2.34 |
| arkR_gowalla | 128 | 807.637 | 0.51 | 1.88 | 1.91 |
| arkR_glove3d | 5 | 50.982 | 0.64 | 1.12 | 1.10 |
| arkR_glove3d | 50 | 673.432 | 0.49 | 1.22 | 1.21 |
| arkR_glove3d | 128 | 2168.900 | 0.32 | 1.18 | 1.20 |
| arkR_manuscript | 5 | 1.552 | 0.70 | 0.41 | 0.55 |
| arkR_manuscript | 50 | 9.537 | 0.51 | 0.80 | 0.80 |
| arkR_manuscript | 128 | 33.152 | 0.35 | 0.81 | 0.82 |

| K | v1 | v2 | v3 0.56 LODO | v3 5.5 LODO | (mean abs ln error)
|---|---|---|---|---|
| 5 | 2.55 | 0.41 | 0.41 | 0.31 |
| 50 | 3.38 | 0.62 | 0.31 | 0.31 |
| 128 | 3.99 | 1.19 | 0.41 | 0.41 |

Without the K term (a1 = 0, a0 fitted), leave one dataset out:

| node | mean abs error ms | mean abs ln error | within 2x | r (ln) |
|---|---|---|---|---|
| 0.56 | 143.4 | 0.44 | 19 of 24 | 0.982 |
| 5.5 | 106.1 | 0.38 | 19 of 24 | 0.984 |

## Predictions
R1, R4, R5 held. R2: error in range, but 22 of 24 is above the predicted 15 to 20. R3 half: the gain is at K 50 and 128; at K 5 the 0.56 form equals v2 and the 5.5 form is better.

## Limits
Node counts are assumed, not measured. K, radius and candidates per query rise together in these cells, so a per K cost cannot be told from other costs that grow with candidates. Candidate counts and times are the same 24 cells that shaped the form. Score on a new dataset before believing it.

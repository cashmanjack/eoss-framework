# F248, F249 and F259 on the corrected comma files (2026-12-03, triton GPU 1, OptiX and plain CUDA, no TTU code)

Predictions: predictions_rtnn_comma_tuning.md, committed first. RT times are device scope (sort or partition + geometry + search, summed over batches), medians of 3; each variant beside an unmodified run, hubs rerun the same day. Every run with lists: points and queries equal the source file; exactness 98.6 to 99.3 percent of sampled queries against a kd tree of the source (coincident points excluded). The stub returns no lists.

## Partitioning (-p 1 -a 0), all cells hubs wins except Porto K 50 and 128 (those stand from results_partition.md)

| cell | hubs ms | RTNN ms | partitioned ms | batches | speedup | partitioned / hubs |
|---|---|---|---|---|---|---|
| 3DRoad K 5 | 34.2 | 34.8 | 36.0 | 2 | 0.97 | 1.05 |
| 3DRoad K 50 | 31.3 | 43.9 | 52.7 | 5 | 0.83 | 1.69 |
| 3DRoad K 128 | 38.4 | 73.7 | 85.8 | 7 | 0.86 | 2.24 |
| bunny K 5 | 28.1 | 33.3 | 27.9 | 1 | 1.20 | 0.99 |
| bunny K 50 | 30.5 | 38.3 | 33.0 | 1 | 1.16 | 1.08 |
| bunny K 128 | 32.8 | 61.1 | 61.0 | 2 | 1.00 | 1.86 |
| Gowalla K 5 | 103.9 | 148.8 | 141.9 | 1 | 1.05 | 1.37 |
| Gowalla K 50 | 114.8 | 321.7 | 346.6 | 3 | 0.93 | 3.02 |
| Gowalla K 128 | 128.9 | 866.6 | 775.7 | 4 | 1.12 | 6.02 |
| Glove 3D K 50 | 160.1 | 736.4 | 186.9 | 14 | 3.94 | 1.17 |
| Glove 3D K 128 | 210.1 | 2310.9 | 411.0 | 18 | 5.62 | 1.96 |

bunny K 5 came out 0.99 of hubs. Repeated 10 interleaved rounds (post hoc): partitioned RTNN median 28.31 ms, hubs 28.22, hubs faster in 9 of 10. A tie, not a flip. Against the table's older hubs value (29.6) it would read as a flip.

## Free callback (stub) and K 5 register heap, the three sets

| cell | hubs ms | RTNN ms | free callback ms | search, stub / real | heap ms | heap search / base | identical lists |
|---|---|---|---|---|---|---|---|
| Gowalla K 5 | 103.9 | 148.8 | 150.9 | 1.02 | 153.2 | 1.01 | 1.0000 |
| Gowalla K 50 | 114.8 | 321.7 | 322.3 | 1.00 | - | - | - |
| Gowalla K 128 | 128.9 | 866.6 | 859.3 | 0.99 | - | - | - |
| Glove 3D K 50 | 160.1 | 736.4 | 736.8 | 1.00 | - | - | - |
| Glove 3D K 128 | 210.1 | 2310.9 | 2332.0 | 1.01 | - | - | - |
| Glove 3D K 5 | 128.3 | 95.0 | 93.8 | 0.98 | 94.1 | 1.05 | 1.0000 |
| Manuscript K 5 | 165.5 | 48.0 | 47.1 | 0.98 | 48.0 | 1.01 | 1.0000 |
| Manuscript K 50 | 215.0 | 55.5 | 55.6 | 1.08 | - | - | - |
| Manuscript K 128 | 256.3 | 78.1 | 78.6 | 1.02 | - | - | - |

## Calibration (F259): the blind pipeline rerun on the three sets

The unchanged frozen script, same directories (new timestamped files; the invalid ones stay). results_blind_cal.md is regenerated. Full runs use the same radii as the checked runs above; the 18 calibration subset runs were checked separately (98.6 to 99.1 percent exact).

| over 24 cells | before (9 invalid) | now |
|---|---|---|
| launch within 2x: uncalibrated | 1 | 2 |
| S 2 percent (primary) | 1 | 2 |
| D 2 percent | 0 | 0 |
| D 10 percent | 10 | 6 |
| L (post hoc) | 18 | 18 |
| winner right: uncalibrated + fixed | 14 | 17 |
| S + fixed (pipeline call) | 14 | 17 |
| D 2 percent | 20 | 19 |
| D 10 percent | 22 | 22 |
| S launch only | 8 | 11 |
| always hubs | 16 | 13 |

## Does "neither tuning, a free callback nor Blackwell spheres change any winner" hold on all 24 cells?

**Not as written.**
- **Tuning:** no winner changes among the cells hubs wins (partitioning on 11 here and Porto K 50, 128 before; bunny K 5 is a tie). The register heap changes none but exists only at K 5. Cells RT wins were not tuned on the hubs side. TrueKNN at K 50 and 128 is not bounded.
- **Free callback:** holds for RTNN on all 24 cells (15 from F249 on good data, 9 here).
- **Blackwell spheres:** never measured on any of the 24 cells. F432 used synthetic uniform and clustered sets on an RTX 5090. This part is not supported, and triton cannot test it.

Partitioning now matters much more than F248 said on Glove 3D: 3.9 and 5.6 times faster, within 1.17 times of hubs at K 50 (not a flip).

## What separates the sets where RT wins from those where it loses

| dataset | rows | local dimension | points with a coincident twin | r50 spread p99/p50 | points in the r99 cube / K (K 50) |
|---|---|---|---|---|---|
| uniform 1M | 1.00 M | 2.9 | 0 % | 1.2 | 3.7 |
| dragon | 3.61 M | 2.2 | 0 % | 1.5 | 3.2 |
| Manuscript | 2.17 M | 2.2 | 0.9 % | 1.1 | 1.5 |
| Porto 1M | 1.00 M | 1.7 | 25 % | 56 | 609 |
| Gowalla | 1.29 M | 1.5 | 4.8 % | 58 | 270 |
| Glove 3D | 1.20 M | 3.0 | 1.7 % | 5.0 | 365 |

Manuscript, dragon and uniform 1M have an almost even density: the distance to the 50th neighbour at the 99th percentile is 1.1 to 1.5 times the median, against 5 to 58 times on Porto, Gowalla and Glove 3D, so the one radius that serves 99 percent of queries holds 1.5 to 3.7 times K points per query on the first three and 270 to 610 times K on the others. The other properties do not separate them: point counts overlap (1.0 to 3.6 million against 1.0 to 1.3), local dimension does not (Glove 3D is 3.0, like uniform; dragon and Manuscript 2.2; Porto and Gowalla 1.5 to 1.7), and duplicates do not (all of Glove 3D's and Manuscript's twins are the 10,000 appended query rows, yet one wins and one loses). This is a description of six sets chosen after the results, not a tested rule, and the candidate ratio follows from our radius rule. It does not cover 3DRoad and bunny, where RT loses with moderate ratios (17 and 7.7) mainly through the fixed 31 ms of query sort and geometry. Measured by dataset_shape.py on every row of each file.

## Predictions scored

- Q1 stub within 0.7 to 1.3 and no flip: HELD.
- Q2 heap identical lists, 0.9 to 1.1, no flip: HELD.
- Q3 partition 0.8 to 3 times faster on Gowalla and Glove 3D, no flip: MISSED (Glove 3D 3.9 and 5.6). No flip held, with bunny K 5 a tie.
- Q4 exact at least 98 percent: HELD.
- Q5 S inside 2x at most 3 of 9 (1), call right at most 6 of 9 (4), D 10 percent right more often (8 of 9): HELD.

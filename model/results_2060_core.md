# RTX 2060 Mobile (SM75): core set results (Phase D), 2026-12-14 night

Predictions: model/predictions_2060.md (committed 6862f5f before any benchmark). Plain CUDA results: model/results_2060_plain.md. Raw files are private (notes/sm75/). Driver 595.112.07 (not validated for TTU; Ada data is on 580).

**No timed result is scored.** The three minute all SM soak at locked clocks (1500 MHz SM, 5410 MHz memory) failed: 87 C (limit 85), thermal slowdown in about half the samples, clock down to 1350 MHz, and a 350 to 380 us gap about every 7 s of unknown cause (F908).

## Completed (no timing)
| Item | Result | Finding |
|---|---|---|
| Traversal resume on SM75 | 17 scenes, all 32 lanes bit exact against OptiX and a CPU closest hit, up to 9 sessions | F909 |
| Build extensions (compact out, twice, remap, sync, SM filter, sleep) | checker, stage 0, one warp stage 1 exact on hit and miss | F910 |
| Memory_2, counter method | see below | F911 |
| Sphere_1 correctness, GAS walk, Memory_5 kernel gates | pass | F912 |
| TTUCCTL encoding, offline | cannot be established for SM75 without guessing; not executed | |

## Memory_2 (refetched share of the second session; two ray pools)
| Rays | Footprint KB (mean) | Pool 1 | Pool 2 |
|---|---|---|---|
| 1 | 3.7 | 0.15 | 0.00 |
| 2 | 8.8 | 0.44 | 0.30 |
| 4 | 10.2 | 0.57 | 0.46 |
| 8 | 23.8 | 0.12 | -0.01 |
| 16 | 43.1 | 0.67 | 0.51 |
| 24 | 47.9 | 0.52 | 0.92 |
| 32 | 88.4 | 1.13 | 0.81 |
| 40 | 121.9 | 1.61 | 1.16 |
| 48 | 160.2 | 1.18 | 1.18 |
| 64 | 223.1 | 0.80 | 0.61 |
| 96 | 387.8 | 1.23 | 0.80 |
| 128 | 625.2 | 0.85 | 0.88 |
| 192 | 626.6 | 0.97 | 0.94 |
| 256 | 844.8 | 0.93 | 0.96 |
| 384 | 876.9 | 1.01 | 1.00 |
| 512 | 867.8 | 1.03 | 1.05 |

Footprint = fills of the single session build above stage 0, in 32 byte sectors. Small footprints are small differences on top of about 13,800 input load fills, so those rows are noisy. Values above 1 (second session fetches more than the single session footprint) are unexplained.

## Predictions
| # | Prediction | Outcome |
|---|---|---|
| 1 (exactness part) | bit exact against OptiX and CPU, p 0.9 | held |
| 1 to 6 (timings), 8 to 10, 11, 12 | | not scored (soak failed) |
| 7 (counter form) | none refetched below 40 KB, above 0.5 by 100 KB | UNSCORED (revisited 2026-12-15, F914; the earlier half score is withdrawn) |

## Memory_2 revisit (2026-12-15, F914): unscored
Five repeats per point, with a single session build that stores the same outputs as the two session build. Fill counts vary up to 2 times between identical runs; the matching denominator changes the medians little; some points stay above 1 in all repeats (unexplained). CPU replay of the entered nodes: 9 KB at 4 rays, 14 KB at 8, 40 to 50 KB at 32, 65 to 70 KB at 48, 115 KB at 96, against single session fills of 13, 18 to 24, 60 to 110, 130 to 190 and 350 to 420 KB (32 byte sectors times fills; the fills include leaf data, the replay does not). The table above shows last night's two pools and must not be read as a capacity curve.

## Soak at 1200 MHz (2026-12-14 night, F913): failed
Power 45.6 W max, 79 C max, no event reasons. Clock between 1200 and 1215 MHz under full load (limit 0.5 percent) and a GPU wide 0.3 to 0.4 ms stall every 7.2 s. No timed result, so the clock adjusted chase and latency expectations were not produced.

## Memory_5 (sibling L1), counts (F919; earlier stops F916, F917, resolved by F918)
| SMs querying | Busiest SM share of traversal L1 sectors | Repeats |
|---|---|---|
| one (SM 0, 1 or 6) | 0.49 to 0.51 | 9 |
| two, pair 0,1 or 2,3 | 0.49 to 0.50 | 4 |
| two, 0,2 or 1,2 | 0.22 to 0.26 | 4 |

SMs 2k and 2k+1 split a query's L1 accesses between their caches, as on Ada. Counts only. Prediction items 5 (pair throughput) and 8 (warm trace cost on the sibling) are timing items and remain unscored.

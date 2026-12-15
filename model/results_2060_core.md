# RTX 2060 Mobile (SM75): core set results (Phase D), 2026-12-14 night

Predictions: model/predictions_2060.md (committed 6862f5f before any benchmark). Plain CUDA results: model/results_2060_plain.md. Raw files are private (notes/sm75/). Driver 595.112.07 (not validated for TTU; Ada data is on 580).

**Timing status.** Two soaks failed (F908 at 1500 MHz: heat; F913 at 1200 MHz: the clock moves one 15 MHz step under full load and a GPU wide stall of 0.3 to 0.4 ms repeats every 7.2 s, cause unknown). Jack's decisions of 2026-12-15 allow latency (light, one warp) tests at the 1200 MHz lock with a clock witness on every launch (accepted: one step under full load; light kernels must read within 0.5 percent of 1200 MHz or the launch is dropped), dropping launches the gap detector flags. Throughput stays blocked. Every timed number below states its clock: **1200 MHz SM lock, memory 5409 MHz, witness 1.1985 to 1.2001 GHz, 67 C peak, 31 W peak, no throttle reasons**.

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

## Latency at the 1200 MHz lock (F921; ttu/bench/sm75/latency_run.py, raw notes/sm75/phaseD/lock1200/lat_20261215T003030)
One warp, 32 identical rays on one triangle; 5 bursts of 59 launches per case (295), cooldown to 65 C before each burst. Cycles are SM cycles of one session; corrected = raw x 1.2 / witness. Launches dropped: gap detector 0, witness off 0.5 percent 0 (of 5,605 counted, plus the first of every burst). A run without the witness kernel gives the same warm time (697 against 697 cycles).
| Scene (nodes entered by the ray) | second trace, warm | first trace, L2 warm (next launch) | first trace after a 32 MB flush |
|---|---|---|---|
| one triangle (1) | 697 | 1,568 | 2,459 |
| grid 16 (1) | 701 | 1,564 | 2,436 |
| grid 144 (2) | 737 | 1,820 | 2,898 |
| grid 2,500 (3) | 830 | 2,133 | 3,474 |
| grid 12,000 (4) | 819 | 2,320 | 3,850 |
| grid 60,000 (10, overlapping siblings; 5 levels) | 857 | 2,387 | 3,907 |
Corrected values differ from raw by at most 1 cycle. Spread of the 10th to 90th percentile: under 1 percent warm for one triangle, up to 5 percent for the biggest grid and for cold runs.

## Predictions scored where the timing is clean (written 6862f5f, unchanged)
| # | Prediction | Result |
|---|---|---|
| 1 | second trace warm 782 (700 to 900), p 0.3; H1 1,300 | 697: just below the range (3 cycles), H0 central 11 percent high, H1 far off: MISSED |
| 1 | across launches, L2 warm 1,470 (1,300 to 1,700) | 1,568: held |
| 1 | cold after a 32 MB flush 2,330 (2,000 to 2,700) | 2,459: held |
| 1 | hit, t, u, v, primitive bit exact | held (every lane of every launch equals OptiX) |
| 2 | per added level 43 cycles (30 to 60) | 1 to 4 nodes: 39 per node on average; the steps are 4, 36, 93 and minus 11 (the third node costs far more than the fourth): held on the mean, not a clean line |
| 2 | scene to depth map (grid 2,500 at 3 to 4, 12,000 at 3 to 5) | 2,500: 3 nodes, 12,000: 4 nodes: held if depth counts nodes, not decided |
| 3 | cold minus L2 warm 860 (700 to 1,100) | 891: held |
Clock adjusted H0 (chase at this lock: L2 236 and DRAM 451 cycles against Ada 290 and 650): second trace 782 unchanged, L2 warm 1,472, cold 2,043. Measured L2 warm 1,568 (7 percent above), cold 2,459 (20 percent above): the unadjusted H0 was closer for cold.
Not scored: items 4 to 6, 8 to 12 (throughput blocked, or not run).

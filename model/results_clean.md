# Clean RTNN: inventory, 24 cells, frozen models, blind tools, matched launches (2026-12-04, triton, RTX 6000 Ada, GPU 1)

Predictions: predictions_clean.md (committed first). Scripts: ttu/bench/Clean_1, ttu/bench/Match_1. Raw (private): local scratch raw/clean and raw/match.

## 1. Which results used which RTNN build
The slow build of F551 was our lane probe tree with the probe switched off. Its probes sit only in the RADIUS mode intersection program.

| build | results (from the run scripts) | effect |
|---|---|---|
| lane probe tree, probe off | F452, F453 (baseline RTNN row); F255, F424 (RTX 4090); F415, F416, F422 (RTX 5090, rebuilt from the same tree; not rechecked there); F418 (likely); F502; F546, F547, F550 (corrected by F551); blind tool defaults and dry runs up to v27. F231, F241, F246 used its probe on purpose | radius mode launches slower (19 to 73 percent on the 12 configurations below); kNN mode unaffected |
| recorder tree of F121 to F127, recorder off | v1's constants 110 and 4.9 (F127, RTX 4070 Ti), which v2 reuses | 1 to 5 percent slower (below) |
| compatibility edits only | F207, F216, F227, F245, F247 to F249, F259, F516, F517; the v2 scores and the v3 fit | clean |

**The CLOVER fair table (F245, F516, F517) did not use probe builds.** The request assumed it had; it was rerun anyway.

## 2. The 24 cells with a freshly built clean RTNN
| dataset | K | hubs table / today | RTNN device: table value | table binary today | clean build | clean/table binary (search) | RTNN/hubs clean | all queries exact | full lists exact | short lists |
|---|---|---|---|---|---|---|---|---|---|---|
| 3DRoad | 5 | 34.1 / 32.6 | 35.9 | 35.9 | 35.9 | 1.005 | 1.10 | 99.040 % | all 430701 | 0.96 % |
| 3DRoad | 50 | 31.3 / 31.3 | 44.5 | 44.9 | 44.5 | 0.988 | 1.42 | 99.178 % | all 431301 | 0.82 % |
| 3DRoad | 128 | 34.5 / 34.5 | 71.9 | 77.6 | 74.3 | 0.936 | 2.15 | 99.305 % | all 431851 | 0.70 % |
| Porto 1M | 5 | 93.0 / 89.8 | 85.5 | 86.0 | 85.6 | 0.989 | 0.95 | 98.583 % | all 985834 | 1.42 % |
| Porto 1M | 50 | 95.9 / 101.9 | 827.2 | 841.2 | 842.7 | 1.002 | 8.27 | 98.748 % | all 987480 | 1.25 % |
| Porto 1M | 128 | 116.5 / 116.8 | 3957.0 | 4023.1 | 4069.5 | 1.011 | 34.83 | 98.906 % | all 989062 | 1.09 % |
| uniform 1M | 5 | 89.6 / 86.6 | 37.5 | 37.4 | 37.2 | 0.980 | 0.43 | 98.877 % | all 988771 | 1.12 % |
| uniform 1M | 50 | 105.8 / 105.0 | 46.3 | 45.3 | 45.4 | 1.001 | 0.43 | 99.209 % | all 992089 | 0.79 % |
| uniform 1M | 128 | 129.8 / 134.7 | 79.0 | 79.5 | 79.9 | 1.004 | 0.59 | 99.096 % | all 990961 | 0.90 % |
| bunny | 5 | 29.6 / 28.3 | 34.8 | 34.4 | 34.4 | 0.999 | 1.21 | 99.014 % | all 358700 | 0.99 % |
| bunny | 50 | 30.8 / 30.7 | 39.3 | 39.2 | 39.4 | 1.002 | 1.28 | 99.112 % | all 359055 | 0.89 % |
| bunny | 128 | 33.1 / 33.1 | 62.0 | 62.2 | 62.7 | 1.014 | 1.89 | 99.083 % | all 358950 | 0.92 % |
| dragon | 5 | 319.6 / 322.5 | 53.4 | 52.5 | 51.5 | 1.002 | 0.16 | 98.784 % | all 3565700 | 1.22 % |
| dragon | 50 | 399.4 / 388.4 | 75.7 | 75.8 | 75.6 | 0.999 | 0.19 | 98.831 % | all 3567415 | 1.17 % |
| dragon | 128 | 496.0 / 497.4 | 181.8 | 181.5 | 182.8 | 1.016 | 0.37 | 98.928 % | all 3570922 | 1.07 % |
| Gowalla | 5 | 104.7 / 104.3 | 151.5 | 150.8 | 152.9 | 1.020 | 1.47 | 98.810 % | all 1275607 | 1.19 % |
| Gowalla | 50 | 112.0 / 112.4 | 324.7 | 331.2 | 327.2 | 0.986 | 2.91 | 98.971 % | all 1277690 | 1.03 % |
| Gowalla | 128 | 135.1 / 136.0 | 843.4 | 900.4 | 897.6 | 0.997 | 6.60 | 98.847 % | all 1276081 | 1.15 % |
| Glove 3D | 5 | 121.6 / 120.0 | 92.3 | 95.1 | 93.3 | 0.968 | 0.78 | 98.898 % | all 1190257 | 1.10 % |
| Glove 3D | 50 | 151.2 / 166.9 | 715.5 | 749.1 | 759.0 | 1.014 | 4.55 | 99.050 % | all 1192080 | 0.95 % |
| Glove 3D | 128 | 206.0 / 203.8 | 2210.9 | 2385.3 | 2406.9 | 1.009 | 11.81 | 98.999 % | all 1191469 | 1.00 % |
| Manuscript | 5 | 164.6 / 166.2 | 47.3 | 48.5 | 49.1 | 1.131 | 0.30 | 99.023 % | all 2144469 | 0.98 % |
| Manuscript | 50 | 214.7 / 205.5 | 55.1 | 55.7 | 56.0 | 1.001 | 0.27 | 98.961 % | all 2143117 | 1.04 % |
| Manuscript | 128 | 265.6 / 254.6 | 77.3 | 79.1 | 79.3 | 1.000 | 0.31 | 98.947 % | all 2142815 | 1.05 % |

clean/table binary search: min 0.936 ('3DRoad', 128), max 1.131 ('Manuscript', 5), outside 0.97 to 1.03: [(('3DRoad', 128), 0.936), (('Glove 3D', 5), 0.968), (('Manuscript', 5), 1.131)]
table binary today / table value (device): 0.978 to 1.079, median 1.008
   outside 0.95 to 1.05: 3DRoad K 128 1.079
   outside 0.95 to 1.05: Gowalla K 128 1.068
   outside 0.95 to 1.05: Glove 3D K 128 1.079
short lists hold every true neighbor inside r in every cell: True
table values             hubs fastest or within 2x: 16 of 24; RTNN faster than hubs on 11; fastest label changes against the table: none; RTNN/hubs flips: none
clean RTNN, table hubs   hubs fastest or within 2x: 16 of 24; RTNN faster than hubs on 11; fastest label changes against the table: none; RTNN/hubs flips: none
clean RTNN, hubs today   hubs fastest or within 2x: 16 of 24; RTNN faster than hubs on 11; fastest label changes against the table: none; RTNN/hubs flips: none
probe build (off) / clean, K 50, search time: {'3DRoad': 1.003, 'Porto 1M': 0.999, 'uniform 1M': 1.001, 'bunny': 1.0, 'dragon': 1.002, 'Gowalla': 1.005, 'Glove 3D': 0.989, 'Manuscript': 1.003}

| model | times | mean abs ln error | within 2x | mean abs error ms |
|---|---|---|---|---|
| v1 | table | 3.307 | 1 of 24 | 380.1 |
| v1 | clean | 3.316 | 1 of 24 | 398.0 |
| v2 | table | 0.739 | 13 of 24 | 211.4 |
| v2 | clean | 0.749 | 12 of 24 | 229.3 |
| v3 (in sample) | table | 0.186 | 24 of 24 | 64.6 |
| v3 (in sample) | clean | 0.189 | 24 of 24 | 63.4 |

clean search / table search: median 1.012, geometric mean 1.010, range 0.734 to 1.153

- No winner changes. hubs fastest or within 2 times stays 16 of 24; RTNN faster than hubs on the same 11 cells.
- Exactness was checked on EVERY query (not a sample): every query with K neighbors inside the radius has an exact list, and every short list holds every true neighbor inside it. Points and queries RTNN built equal the source files. The lists come from one extra run of the same clean binary with its check on.
- Manuscript K 5 is two valued in both binaries (search 1.55 or 1.79 ms), which is its 1.131.

## 3. Frozen models and the 12 fit configurations (nothing refitted)
The model table is above: v1, v2 and v3 move by at most 0.010 in mean absolute ln error. v2 within a factor 2 goes from 13 to 12 of 24.

The 12 RTNN launches v1's constants were fitted on, run here on the RTX 6000 Ada (the fit itself was on the 4070 Ti, so this is a proxy), kernel event medians of 5:

| set | r | order | clean ms | recorder off ms | lane probe off ms | recorder / clean | probe / clean |
|---|---|---|---|---|---|---|---|
| u1e5 | 2 | sorted | 0.0773 | 0.0809 | 0.1001 | 1.047 | 1.295 |
| u1e5 | 2 | unsorted | 0.0993 | 0.1018 | 0.1232 | 1.026 | 1.241 |
| u1e5 | 4 | sorted | 0.2211 | 0.2304 | 0.3366 | 1.042 | 1.522 |
| u1e5 | 4 | unsorted | 0.3261 | 0.3338 | 0.4690 | 1.023 | 1.438 |
| u1e5 | 6 | sorted | 0.3881 | 0.3932 | 0.5923 | 1.013 | 1.526 |
| u1e5 | 6 | unsorted | 0.5571 | 0.5662 | 0.8269 | 1.016 | 1.484 |
| u1e6 | 1 | sorted | 0.4751 | 0.4823 | 0.5672 | 1.015 | 1.194 |
| u1e6 | 1 | unsorted | 0.7178 | 0.7270 | 0.9400 | 1.013 | 1.310 |
| u1e6 | 2 | sorted | 1.7377 | 1.7848 | 2.9932 | 1.027 | 1.723 |
| u1e6 | 2 | unsorted | 3.0217 | 3.0730 | 4.7399 | 1.017 | 1.569 |
| u1e6 | 3 | sorted | 2.8072 | 2.8836 | 4.8671 | 1.027 | 1.734 |
| u1e6 | 3 | unsorted | 4.3181 | 4.3817 | 7.1434 | 1.015 | 1.654 |

How much each frozen model was tuned to slower builds: v1 and v2 carry constants from a build 1 to 5 percent slower (median about 2). v3 none: its two fitted constants come from the 24 cells, timed with clean builds. v1's 575 cycle chain latency was measured with probes on by design (F133); it never binds in these cells.

## 4. Blind tools (RULE.md revision 2.7) and the dry run
Defaults are now clean builds; a build holding probe or recorder code is refused. Dry run u100000_v28 completed.

**The frozen RTNN calibration (CP-RTNN) measures nothing on clean builds here.** Real 0.343 ms, stub 0.360 ms: the stub is slower, so the callback cost clamps to 0 (6.84 cycles per candidate in the last dry run with probe builds). In radius mode the real program ends a ray after K hits and the stub never does, so the stub is called for about twice as many points; with probes in both, the probe cost made the real one larger. Dry run, RTNN row: primary measured / predicted 3.53 (was 2.13), uncalibrated 2.93 (was 4.20).

POST HOC (no prediction), the input of F424 (100,000 points, K 50), real against stub, kernel ms:

| r | clean real | clean stub | stub / real | probe real | probe stub | stub / real |
|---|---|---|---|---|---|---|
| 0.05 | 0.335 | 0.273 | 0.82 | 0.529 | 0.297 | 0.56 |
| 0.025 | 0.099 | 0.083 | 0.84 | 0.133 | 0.091 | 0.68 |

So the callback is 16 to 18 percent of the clean kernel, not 32 to 44. The real minus stub difference of the probe builds is 2.6 to 3.8 times the clean one. F422 and F424 (callback near half the kernel, and the calibrated model fitting within a factor 2) were calibrated on and compared with probe builds: they describe that program, not RTNN. Not rerun on the 4090 or 5090. The calibration procedure is frozen and was NOT changed.

## 5. Matched launch protocol
Every run starts after a 2 s warm up process. First = the program's first launch in its process; warm = median of later launches; medians of 5 processes. "as is" is the protocol to use. "spin" (50 ms of work on all SMs before the first launch) was a bad control: it LOWERS the clock to about 1,900 MHz. MHz is a probe just before the first launch.

| input, order | condition | ours first / warm ms (ratio, MHz) | our OptiX first / warm (ratio, MHz) | RTNN first / warm (ratio, MHz) | RTNN/ours first | RTNN/ours warm |
|---|---|---|---|---|---|---|
| uniform, file | asis | 0.350 / 0.307 (1.14, 2559) | 0.310 / 0.294 (1.06, 2576) | 0.333 / 0.304 (1.09, 2599) | 0.95 | 0.99 |
| uniform, file | spin | 0.405 / 0.306 (1.32, 1923) | 0.361 / 0.318 (1.13, 1906) | 0.382 / 0.361 (1.06, 1927) | 0.94 | 1.18 |
| uniform, file | spinpre | 0.373 / 0.306 (1.22, 1940) | 0.360 / 0.318 (1.13, 1920) | - | - | - |
| uniform, rsort | asis | 0.279 / 0.255 (1.10, 2559) | 0.211 / 0.187 (1.12, 2586) | 0.211 / 0.186 (1.13, 2565) | 0.76 | 0.73 |
| uniform, rsort | spin | 0.281 / 0.255 (1.10, 2554) | 0.264 / 0.244 (1.08, 1906) | 0.261 / 0.240 (1.09, 1923) | 0.93 | 0.94 |
| uniform, rsort | spinpre | 0.253 / 0.255 (0.99, 2588) | 0.214 / 0.194 (1.10, 2489) | - | - | - |
| porto, file | asis | 0.164 / 0.120 (1.37, 2632) | 0.361 / 0.348 (1.04, 2580) | 0.377 / 0.304 (1.24, 2617) | 2.30 | 2.54 |
| porto, file | spin | 0.168 / 0.119 (1.40, 2535) | 0.439 / 0.370 (1.19, 1900) | 0.466 / 0.394 (1.18, 1914) | 2.78 | 3.30 |
| porto, file | spinpre | 0.157 / 0.120 (1.31, 1900) | 0.442 / 0.360 (1.23, 1900) | - | - | - |
| porto, rsort | asis | 0.159 / 0.110 (1.44, 2632) | 0.363 / 0.355 (1.02, 2601) | 0.400 / 0.329 (1.22, 2580) | 2.52 | 3.00 |
| porto, rsort | spin | 0.169 / 0.110 (1.54, 2358) | 0.453 / 0.372 (1.22, 1912) | 0.485 / 0.427 (1.14, 1927) | 2.87 | 3.89 |
| porto, rsort | spinpre | 0.146 / 0.110 (1.32, 2060) | 0.453 / 0.371 (1.22, 1883) | - | - | - |
| gowalla, file | asis | 0.314 / 0.289 (1.08, 2634) | 0.657 / 0.648 (1.01, 2594) | 0.711 / 0.648 (1.10, 2550) | 2.26 | 2.24 |
| gowalla, file | spin | 0.390 / 0.292 (1.34, 1956) | 0.852 / 0.650 (1.31, 1944) | 0.708 / 0.649 (1.09, 2573) | 1.82 | 2.22 |
| gowalla, file | spinpre | 0.362 / 0.292 (1.24, 1923) | 0.855 / 0.648 (1.32, 1904) | - | - | - |
| gowalla, rsort | asis | 0.322 / 0.289 (1.12, 2632) | 0.600 / 0.589 (1.02, 2563) | 0.664 / 0.615 (1.08, 2584) | 2.06 | 2.13 |
| gowalla, rsort | spin | 0.322 / 0.291 (1.11, 2531) | 0.774 / 0.590 (1.31, 1883) | 0.881 / 0.837 (1.05, 1954) | 2.74 | 2.88 |
| gowalla, rsort | spinpre | 0.312 / 0.290 (1.07, 2407) | 0.781 / 0.589 (1.33, 1923) | - | - | - |
| glove, file | asis | 0.201 / 0.158 (1.27, 2632) | 0.262 / 0.228 (1.15, 2598) | 0.265 / 0.222 (1.19, 2571) | 1.32 | 1.41 |
| glove, file | spin | 0.217 / 0.158 (1.37, 2278) | 0.273 / 0.253 (1.08, 2483) | 0.323 / 0.280 (1.15, 1889) | 1.48 | 1.77 |
| glove, file | spinpre | 0.179 / 0.158 (1.13, 2464) | 0.278 / 0.257 (1.08, 2308) | - | - | - |
| glove, rsort | asis | 0.211 / 0.165 (1.28, 2632) | 0.320 / 0.269 (1.19, 2592) | 0.284 / 0.239 (1.19, 2575) | 1.35 | 1.45 |
| glove, rsort | spin | 0.234 / 0.166 (1.41, 2297) | 0.379 / 0.318 (1.19, 1920) | 0.342 / 0.301 (1.14, 1956) | 1.46 | 1.82 |
| glove, rsort | spinpre | 0.188 / 0.165 (1.14, 2489) | 0.386 / 0.310 (1.24, 1916) | - | - | - |

Follow up, designed after the table above (no prediction): our first launch with and without one prior launch of the same kernel (one block, 256 queries), no spin, interleaved.

| input, order | first / warm, as is (MHz) | first / warm after a one block launch (MHz) |
|---|---|---|
| uniform, file | 0.348 / 0.305 = 1.14 (2563) | 0.316 / 0.305 = 1.04 (2573) |
| uniform, rsort | 0.282 / 0.254 = 1.11 (2653) | 0.250 / 0.253 = 0.99 (2598) |
| porto, file | 0.150 / 0.119 = 1.26 (2638) | 0.119 / 0.119 = 1.00 (2588) |
| porto, rsort | 0.144 / 0.110 = 1.32 (2638) | 0.114 / 0.109 = 1.04 (2540) |
| gowalla, file | 0.304 / 0.285 = 1.07 (2626) | 0.270 / 0.286 = 0.95 (2586) |
| gowalla, rsort | 0.312 / 0.288 = 1.08 (2638) | 0.279 / 0.288 = 0.97 (2573) |
| glove, file | 0.191 / 0.158 = 1.21 (2638) | 0.161 / 0.158 = 1.02 (2563) |
| glove, rsort | 0.200 / 0.165 = 1.21 (2638) | 0.170 / 0.165 = 1.03 (2556) |

- **Why our first launch is slower:** a one time cost of the first launch of our kernel in a process, about 0.02 to 0.04 ms. With a prior one block launch, first equals warm (0.95 to 1.04); without it, 1.07 to 1.32. It is not the clock (same MHz in both), and mostly not the data: the prior launch runs only 1 block of the 256 or 1,024. Which part (code upload, per thread memory set up, instruction cache) is not separated.
- The larger gaps reported with F551 (for example Porto 0.23 against 0.125 ms) came from runs with no warm up process, so probably from a low clock. Inferred: those runs recorded no clock.
- **F551's lead over RTNN compared our warm median with RTNN's first launch.** Matched (as is), first | warm: uniform file 0.95 | 0.99, uniform RTNN order 0.76 | 0.73, Porto 2.3 to 2.5 | 2.5 to 3.0, Gowalla 2.1 to 2.3 | 2.1 to 2.2, Glove 3D 1.3 | 1.4. Warm against warm replaces F551's 3.0 to 3.4 (Porto), 2.4 (Gowalla), 1.6 (Glove 3D). The statement that on first launches the lead drops to 1.7 to 1.8 and 1.0 is withdrawn (cold clocks).

## Predictions scored
- A1 clean / table binary 0.97 to 1.03 on all: MISSED on 3 (0.936, 0.968, 1.131).
- A2 table binary today / table value 0.95 to 1.05: MISSED on 3 K 128 cells (1.07 to 1.08).
- A3 no winner changes, 16 of 24: HELD.
- A4 full lists exact, overall 98.5 to 99.4: HELD.
- A5 probe / clean 1.05 to 1.5 on K 50 cells: MISSED (0.99 to 1.005; no probe in the kNN program).
- B1 model errors move under 0.02: HELD. B2 recorder off 1.00 to 1.10: HELD.
- C1 dry run completes: HELD. C2 real time 0.6 to 0.85 of before: HELD (0.71); callback cost within 0.7 to 1.3: MISSED (0).
- D1 first / warm 1.3 to 2.2 ours, 1.3 to 2.5 OptiX, 1.2 to 1.8 RTNN: MISSED (1.07 to 1.44, 1.01 to 1.19, 1.08 to 1.24).
- D2 spin explains it: MISSED (the spin lowered the clock). D3 a prior launch changes under 5 percent: MISSED (it removes the penalty; it was 256 queries, not the 32 predicted). D4 spin leaves warm times: MISSED.

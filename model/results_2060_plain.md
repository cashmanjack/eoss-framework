# RTX 2060 Mobile (SM75): plain CUDA core set results (Phase A), 2026-12-14

Predictions: model/predictions_2060_cache.md (committed 91e4489 before any latency run). Runner: ttu/bench/sm75/phaseA_run.py. Raw files (private): notes/sm75/phaseA/, runs 20261214T205810 (chase) and 20261214T210205 (Cache_1/Cache_2). Plain CUDA only, no TTU instruction. Driver 595.112.07, CUDA 12.8, sm_75 builds. SM clock not locked (no sudo). nvidia-smi sampled every 50 ms around each case (SM clock, memory clock, power, temperature, throttle reasons).

## Configuration
30 SMs (ids 0 to 29), 3 MB L2, 192 bit GDDR6, 64 KB shared memory per SM, 1,024 threads per SM. Ada block placement rule: 0 mismatches over 11 launches (probe_smid, probe_placement).

## Pointer chase (one thread, random cycle over 128 byte lines, median of 10 launches)
| Size | Mode | Cycles per load |
|---|---|---|
| 16, 32, 48 KB | ca | 41.1, 40.5, 40.4 |
| 64 KB | ca | 128.1 (L1 edge) |
| 96 KB | ca | 233.5 |
| 16 KB | cg | 233.6 |
| 16, 64 KB | cross (L1 does not survive a launch) | 233.0, 235.5 |
| 256 KB to 2.5 MB | ca | 233.4 to 237.1 |
| 2.75, 3 MB | ca | 399.0, 395.0 |
| 3.25 to 4 MB | ca | 479.8 to 501.6 |
| 5, 6, 8, 16, 64 MB | ca | 514.1, 524.6, 549.4, 547.7, 554.2 |
| 64 KB, 1 MB | cold (32 MB flush) | 448.3, 465.9 |

## Cache_1 / Cache_2
- l1sect (1 MB): sequential stride 4 / 8 / 16 / 32: 78.7 / 110.0 / 170.3 / 259.8 cycles, the 32 byte sector shape.
- l1cap: L1 40 cycles up to 56 KB at strides 32, 64, 128; edge at 64 KB (strides 32, 64) and 64 to 68 KB (stride 128), L2 level by 72 to 76 KB. Stride 256: L1 up to 128 to 136 KB, so allocation is by 128 byte line.
- l1assoc: 40 cycles for 1 to 128 addresses at every stride from 128 bytes to 1 MB: no way count visible (as on Ada, F202).
- l2assoc (.cg): 233 to 284 cycles for up to 160 addresses at strides 4 KB to 2 MB: no conflict seen.
- l2lat (16,384 lines = 2 MB, .cg, random order): median 276; 87.7 percent of lines at 275 to 300, 11.1 percent at 450 to 500, 1 percent above 625.

## Scored against the predictions
| # | Prediction | Result |
|---|---|---|
| 1 | L1 32 (25 to 45) | 40 to 41: held (range), central low |
| 2 | 32 byte sector | held |
| 3 | edge 40 to 72 KB; 128 byte tag line | 64 to 68 KB: held; held |
| 4 | L2 210 (170 to 300); one mode, 95 percent within 15 percent | 234: held; 88 percent: missed |
| 5 | flat to 0.75 L2; DRAM level by 1.5 L2; ramp earlier than 0.94 L2 | flat to 0.83, DRAM level by 1.08: held, held; ramp start 0.83 to 0.92: not decided |
| 6 | DRAM 500 (380 to 700); cold within 15 percent of the 64 MB value | 480 to 554: held; cold 19 percent below: missed |
| 7 | 32 MB flush leaves no L2 hit (cold within 15 percent of DRAM) | cold clearly at DRAM level (448 vs 234 L2) but 19 percent below 554: missed by the rule as written |
| 8 | SM clock within 10 percent across a run | not measurable: the sampler window includes idle samples (375 to 1,920 MHz) |

## Caveats
- DRAM latency in SM cycles depends on the SM clock (memory clock fixed at 5,410 MHz); the cold launches ran at lower peak SM clocks (1,320 to 1,500 MHz) than the 64 MB chase (up to 1,920 MHz). The per launch clock is not known. Phase D records clock64 against globaltimer in each launch.
- One run per point; no repeat sessions.

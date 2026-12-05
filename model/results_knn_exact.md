# Our growing radius kNN: why it was not exact, the fix, and whole search times (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

~/knn is our own program (F128), not a published one. Predictions: predictions_knn_exact.md. Code: ttu/bench/Knn_3 (as written, corrected, timing), ttu/bench/Knn_2 (the 2026-12-04 comparisons, including the direction and no reset variants). Raw (private): local scratch raw/knnx, raw/knn2.
Inputs, all with K 16 and the ray along +x: **uniform** 262,144 points, queries = points, start radius 0.0125; **Porto** 1,000,000 points, its first 65,536 as queries, start radius 4.29e-6.

## 1. The program as written (OptiX only)
- Unchanged sources (only an AABB kernel file added; without it they do not link): both inputs stop before round 1, OptiX error 7052 (CUDA not initialised) at context creation. **It has no error rate as it runs, because it does not run.**
- It needs three fixes to run: initialise CUDA first, report the hit at t 0 (1e-6 is beyond tmax 1e-16), keep the tree's memory.
- **Its driver never resets the heaps.** It fills them once before the round loop; later rounds reuse them by launch slot, which by then belongs to another query. It also never copies them back, so it returns no lists; the rates below read each query's heap at its last round.

| three fixes, nothing else | uniform (262,144 queries) | Porto (65,536 queries) |
|---|---|---|
| rounds | 3 | 5 |
| **wrong against CPU exact** | **262,138 (all but 6)** | **44,763 (68 %)** |

## 2. With fresh heaps every round, the stop rule still makes it inexact (2026-12-04 runs)
| | uniform (262,144) | Porto (65,536) |
|---|---|---|
| wrong against CPU exact | 19,745 (7.5 %) | 5,456 (8.3 %) |
| answers that change with the ray along +z instead of +x | 2,168 (0.83 %) | 74 (0.11 %) |

- **Why:** a query stops once it has been OFFERED 16 points. A point is offered when its box (half width r) holds the query, so some offered points lie beyond r, and a closer point outside the box is never offered. Which points beyond r come along depends on the tree and the ray direction, so the answers do too.
- **Fix:** stop only when 16 were offered and the 16th distance is at most r. Every point within r is offered, so the 16 nearest are then among them. In ~/knn this is one line in the raygen program (the count is reported as 15 if the 16th is beyond r).

## 3. All three versions with the fix: exact
| wrong against CPU exact (distances, and ids distinct and matching them) | uniform (262,144) | Porto (65,536) |
|---|---|---|
| program (heap in global memory) | 0 | 0 |
| register heap program (F138) | 0 | 0 |
| ours (rehosted kernel, heap in registers) | 0 | 0 |
Lists agree between all three (distances within 1e-6, same ids below the 16th). Rounds: 3 and 11. More queries stay active than under the old rule: uniform 262,144 / 262,144 / 81,894 (old 262,144 / 262,101 / 1,506); Porto 65,536 / 47,964 / 25,875 / 10,997 / 5,167 / 2,533 / 991 / 328 / 103 / 59 / 26.

## 4. Whole search, end to end (ms, K 16, median of 10 warm searches in one process after one discarded, 2 s warm up before each process)
Starts with points and queries loaded and the pipeline built; ends with every query's final list in host memory.

**Uniform: 262,144 points, 262,144 queries**
| | program | register heap program | ours |
|---|---|---|---|
| extra OptiX launch (read the tree's addresses) | none | none | 0.17 |
| CPU point table (with its two transfers) | none | none | 3.29 |
| per round setup and upload | 1.53 | 1.53 | 3.86 |
| search launches | 13.74 | 3.85 | 1.37 |
| download | 3.77 | 4.04 | 7.63 |
| host (stop rule, save lists) | 3.09 | 3.03 | 7.77 |
| **total without tree builds** | **22.21** (21.90 to 22.66) | **12.47** (12.28 to 12.80) | **24.17** (23.47 to 24.78) |
| tree builds (boxes and GAS) | 2.44 | 2.39 | 2.40 |
| **total** | **24.66** | **14.91** | **26.56** |

**Porto: 1,000,000 points, 65,536 queries**
| | program | register heap program | ours |
|---|---|---|---|
| extra OptiX launch | none | none | 0.58 |
| CPU point table | none | none | 58.83 |
| per round setup and upload | 5.44 | 5.44 | 1.44 |
| search launches | 12.95 | 10.12 | 4.27 |
| download | 1.27 | 1.23 | 2.09 |
| host | 1.22 | 1.28 | 3.19 |
| **total without tree builds** | **20.87** (20.82 to 21.89) | **18.01** (17.51 to 18.29) | **70.44** (69.96 to 73.50) |
| tree builds | 18.80 | 20.10 | 20.16 |
| **total** | **39.64** | **38.11** | **90.72** |

Rows are medians per phase, so they need not add exactly to the median totals.

- **End to end ours is the slowest.** Total, program over ours: 0.93 uniform, 0.44 Porto; register heap program over ours: 0.56 and 0.42.
- Search launches alone: program over ours 10.0 and 3.0; register heap over ours 2.8 and 2.4.
- On Porto the CPU point table is 84 % of our time without builds (1,000,000 records, single thread, 11 rounds). On uniform our download, host and setup rows are the cost.
- **What is ours to blame, not the method:** the host code is one unoptimized thread; the table could be built on the GPU; we download 272 bytes per query and use 140. None of that was tried.
- **Changes made to ~/knn for timing:** heaps reset by a device copy of a template; each round's heaps downloaded (the original returns nothing); the stop rule line. Every tree stays allocated in all three.
- One process per version and input. The two OptiX programs repeated within 1 % in a second session.
- Our first timing run showed 430 ms in the extra launch on Porto. That was my harness: the address ray started on a data point and ran the intersection program on a huge number of boxes. The ray now starts outside the data; the first raw file is kept.
- Check of the new build (64 id slots, 68 word records) against the base (512): output words equal on a one warp hit input, a hit input of 4,096 queries and a far input (1.00 sessions per query; with no radius test it is not a pure miss). Compact builds record no session cycles, so cycles were not compared. Stage 0 included a dry run of the new host path (every build, address check and table, no launch); then one 128 query launch; then the searches. Same traversal group as before. No fault.

## 5. Why distances are not all bit identical although the lists match
Both compute dx, dy, dz the same way, then two fused multiply adds, but with x and y swapped. Ours is written as fma(dz, dz, fma(dy, dy, dx * dx)). The program's source says dx*dx + dy*dy + dz*dz and the compiler fused it; its stored bits are reproduced for every entry by fma(dz, dz, fma(dx, dx, dy * dy)) (inferred from the bits, not read from its machine code). Each side's own form reproduces 100 % of its final entries (4,194,304 uniform, 1,048,576 Porto). The two forms round a different square before the first fused step, so they differ by at most 2 units in the last place (uniform, 86.07 % of final entries equal) or 1 (Porto, 99.94 %). That is far smaller than the gaps between neighbours except among ties, so the id lists match. On Porto's first round every order gives the same bits, probably because the differences are so small that their squares are exact; this is why the equal share varied by round (82 to 100 % in the 2026-12-04 comparison).

## 6. Predictions scored
A1 HELD. A3 HELD (exactly). B1 HELD. B2 HELD. C1 HELD. C2: ours 80 to 400 ms on Porto MISSED (70.4); at least 3 times slower HELD (3.4 and 3.9). C3 HELD. C4 search launches within 20 % of the old rule's times: MISSED (36 to 69 % higher, because more queries stay active). E1 HELD.
Not done: 4 candidates per lane in the heap insert (needs new kernel code, check rules and its own gate).

## 7. Earlier results that timed the inexact program
All used the stop rule of section 2 (the 4070 Ti, 4090 and 5090 runs had fresh heaps). They were not rerun and are not edited; each carries a note. Their sizes and chips differ from section 4, so section 4 does not replace them number for number.
- Findings 130, 131, 132, 133, 134, 137, 138, 143, 149, 152, 255, 257, 415, 417, 419, 420, 421, 424, 425, 426, 452, 453, 561, 562; Findings 600 and 601 use the register heap speedup of this program.
- Files: results_callback_term, results_latency_term, results_handoff_term, results_knn_fix_4070ti, results_mva, results_mva2, results_mva3, results_phase10f, results_knn_scale_4090, results_4090_batch6, results_4090_batch7, results_5090_workloads, results_5090_batch6, results_5090_batch7, results_cross_chip_table, results_knn23.
- model/blind/RULE.md row R2 uses 4.02, the speedup of the inexact program. The rule is frozen and was not touched.

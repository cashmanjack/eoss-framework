# Results: sustained TPC sibling rates (2026-12-04, triton, GPU 1). Predictions model/predictions_sus1.md. Driver ttu/bench/Sus_1/run.py (report). Corrects F535
No fault. Every ray of every running block matched OptiX. Raw notes/sus1 (private). Persistent loop kernel, 20 warps per SM, 64 rays per lane, rate = rays over launch time, medians of 3.

## Why F535 differed from F505 and F513
Same measure in both (sum over SMs of solo span over paired span, one session per warp). The sessions differed: F505 and F513 used miss rays of about 100k cycles each, so 20 warps queue on the unit and one session per warp is nearly sustained. F535's sessions lasted a few thousand cycles, so it timed a short burst.

## Sustained (units of one SM)
| rays | sibling pair | pair on two TPCs | F535 burst |
|---|---|---|---|
| par:256:s, identical, miss (the F505 scene) | 1.02 | 2.00 | |
| soup 200k, s = 0 (identical, hit) | 1.30 | 2.01 | 1.37 |
| s = 0.02 | 1.31 | 2.00 | 1.01 |
| s = 0.1 | 1.11 | 2.01 | 0.62 |
| s = 0.4 | 1.07 | 2.00 | 0.84 |
| s = 1 (random) | 1.06 | 2.00 | 0.73 |

- **Divergent sibling pairs are NOT below one SM.** 0.62 to 0.84 was an artifact of the burst measure. F535's pair column is withdrawn; its L1 sector counts stand (counts, not rates). Why the burst measure undershoots was not examined.
- Identical rays: 1.02 on the par:256 scene (long queries; its rays miss), 1.30 on the soup scene (short queries; its rays hit); both are sustained, so the spread among scenes is real. NOTE (2026-12-05, F641, model/sibhit/results.md): this is NOT a hit against miss difference. On one scene misses and hits both give 1.30; the query length (256 triangles on the ray) is what gives about 1.0. The words miss and hit in the table below only describe the two scenes. A reading, NOT tested: with short sessions one SM is not entirely limited by the unit.

## Cause test (structure = two identical copies of the soup; sibling traces the same rays, other rays in the same copy, or the rays moved to the other copy)
| s | arm | rate (one SM, 20 warps = 1) | unit L1 sectors per ray | unit L1 hit rate |
|---|---|---|---|---|
| 1 | one SM, 20 warps | 1.00 | 101 | 0.31 |
| 1 | one SM, 10 warps | 0.81 | 102 | 0.31 |
| 1 | sibling, same rays / other rays / other copy | 1.06 / 1.05 / 1.01 | 100 / 101 / 102 | 0.29 / 0.29 / 0.25 |
| 1 | siblings 10 + 10 warps | 1.15 | 86 | 0.35 |
| 1 | two TPCs | 2.01 | 101 | 0.31 |
| 0.1 | sibling, same / other rays / other copy | 1.09 / 1.09 / 1.06 | 38 / 38 / 41 | 0.87 / 0.86 / 0.80 |

- Sharing the data barely matters: separate data costs 3 to 4 percent of the pair rate and 0.04 to 0.06 of L1 hit rate. The pair's cap near one SM is the same with shared and with separate data.
- The unit's L1 requests per ray do not change between one SM and a pair, so nothing here shows node state being thrashed. Node state has no counter; this is an indirect reading.
- No explanation of a loss is committed: sustained, there is no loss. What caps a pair near one SM is not separated by this test (as in F505, F513).
- At s = 0.1 the second copy's traversal differs from the first's (25 against 38 sectors per ray alone), so the "other copy" arm there is not equal work; s = 1 is.

## Predictions
E2, E4, E5, E7 held. E1 MISSED (1.30 sustained). E3 MISSED (not below 0.9). E6 MISSED (one SM at 10 warps reaches 0.81 to 0.89; 10 + 10 on siblings is above one SM at 20).

## Limits
Launch time includes any imbalance between the two SMs. Loop kernel (a copy of the OptiX group with its own loads and stores per ray), not the single session builds of F505 to F513. One soup size.

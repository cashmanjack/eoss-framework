# F751 extended to uniform 100k, 4M and 16M points (2026-12-30, triton GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_hwsw_3.md (committed first). Same method, code and shape grid as F751 (ttu/bench/HwSw_2; table.py now lists six workloads). Radius search on the OptiX tree, 262,144 queries on uniform points, radius scaled as (262,144 / N)^(1/3) x 0.021 (about 10 neighbors per query). Unit kernel: one or four candidates per lane, plain or persistent, 13 shapes; software walk: two stack variants, plain at block 64 and 128, persistent at the same 13 shapes; best of the grid on both sides by the median of 3 processes of 10 launches. Every launch of every config exact against the CPU lists. Stage gate and one warp hit and miss first. No fault, no hang. Energy: sustained 6 s windows, output cleared, clear measured.

All point rows of the table, one method (ms, software over unit, best against best):
| workload | unit plain best | unit best | software plain best | software best | software / unit | plain / plain | energy, kernel only, software / unit |
|---|---|---|---|---|---|---|---|
| uniform 100,000 points | 0.2827 | **0.2048** (s persistent 8 x 284) | 0.3348 | 0.3348 | **1.63** | 1.18 | 1.69 |
| uniform 262,144 points | 0.2928 | **0.2145** | 0.3469 | 0.3469 | **1.62** | 1.18 | 1.55 |
| uniform 1M points | 0.3092 | **0.2307** | 0.3932 | 0.3917 | **1.70** | 1.27 | 1.48 |
| uniform 4M points | 0.5956 | **0.5305** (q persistent 12 x 142) | 0.7091 | 0.7044 (v1 persistent 16 x 426) | **1.33** | 1.19 | 1.15 |
| uniform 16M points | 1.0696 | **1.0353** (s persistent 12 x 142) | 1.3420 | 1.2099 (v1 persistent 4 x 1136) | **1.17** | 1.25 | 1.10 |
| Porto 1M, 65,536 queries | 0.1139 | **0.0925** | 0.2110 | 0.2110 | **2.28** | 1.85 | 1.54 |
Persistent warps help the unit by 28 percent at 100k, 11 percent at 4M and 3 percent at 16M, and the software walk by 10 percent at 16M only.

## Reading
The unit's lead is flat at 1.6 to 1.7 up to 1M points (the tree still fits the 96 MB L2) and shrinks to 1.33 at 4M and 1.17 at 16M, where both kernels wait on memory and the persistent form gives the unit almost nothing. Energy follows (1.69 down to 1.10, kernel only). So the lead of F751 is not a constant of the unit: it belongs to trees that fit in L2.
## Predictions scored
R1 held. R2: 100k held (0.2048); 4M and 16M MISSED (0.53 and 1.04 against 0.24 to 0.32 and 0.28 to 0.45). R3 MISSED (the ratio falls with N: 1.63, 1.33, 1.17; I said it rises). R4: unit 15 to 30 percent held at 100k only (28), 11 and 3 percent at 4M and 16M MISSED; software walk 0 to 10 percent at 16M held (10), none at 100k held. R5 MISSED at 4M and 16M (1.15, 1.10), held at 100k (1.69 just above the range 1.3 to 1.7).
## Limits
One GPU, one driver; one radius per size (about 10 neighbors); the software walk tuned over 2 stack variants, 2 block sizes and 13 persistent shapes, not exhaustive; energy: one window per side.

# Why the step 1 rehost beats our own OptiX program on clustered data (2026-12-05, tethys, RTX 4090 GPU 1)

Predictions: predictions.md (four parts, each committed before its runs). Driver ttu/bench/Gap_1/run.py. Raw private. No fault, no hang. Stage gate passed for all three builds; every neighbor of every query equal to OptiX; miss case run on all three builds.
Programs: step 1 rehost (fix 3, rescheduled, one candidate per iteration) against our OptiX program (neighbor count in payload), same process, same tree, file query order. Inputs: uniform 262,144 points = queries (r 0.021); Porto 1,000,000 points, 65,536 queries (max 340 neighbors); Gowalla 1,290,969 points, 65,536 queries (max 835). The Porto and Gowalla maxima and counts over 64 equal triton's. No file called fig_rehost was found; sizes are those of ttu/bench/Adapt_1 and Match_1 (the F551 split).

## Cause
Both programs traverse the same tree with similar candidate counts, and memory traffic is close. Our inline loop executes 3.4 to 3.8 times fewer warp instructions, and one warp's serial chain of sessions and candidates finishes 1.75 to 2.4 times sooner. The clustered launches are limited by that per warp latency: warps are very unequal (largest candidate count in a warp about 4 times the mean, against 1.5 on uniform), the heaviest warp alone takes 58 to 87 percent of the launch, and no shared unit is near its peak (L2 at most 49 percent for ours). The large uniform launch is limited instead by something both share (L2 at 64 percent for ours, 80 for OptiX, the busiest unit), so the latency advantage disappears there; with 8,192 uniform queries it returns (1.56).

## Measured
Launch ms, warm, medians of 5 processes (RTX 4090; triton RTX 6000 Ada ratios in brackets, F551 / Adapt_1):
| input | queries | ours | OptiX | ratio |
|---|---|---|---|---|
| uniform | 262,144 | 0.316 | 0.337 | 1.07 [0.73 to 0.93 matched, 1.14 Adapt_1] |
| Porto | 65,536 | 0.159 | 0.338 | 2.13 [2.0 to 2.4] |
| Gowalla | 65,536 | 0.315 | 0.633 | 2.01 [2.0 to 2.4] |

Per query:
| input | nodes (CPU walk, shared tree) | candidates = OptiX intersection calls | our sessions | our active lanes per session | largest session count |
|---|---|---|---|---|---|
| uniform | 15.9 | 22.0 | 19.3 | 21.6 | 42 |
| Porto | 10.8 | 20.0 | 12.0 | 10.2 | 100 |
| Gowalla | 11.7 | 21.4 | 14.4 | 8.8 | 522 |
Active lanes per session = 32 x (sessions summed over a warp / 32 x its largest). OptiX sessions and active lanes per session were not measured (no tool reads them); same unit and tree.

Nsight Compute, one launch (OptiX / ours in brackets):
| input, queries | warp instructions, millions | active threads per warp instruction | L1TEX sectors, millions | L2 sectors, millions | DRAM read MB |
|---|---|---|---|---|---|
| uniform 262,144 | 25.6, 95.8 (3.75) | 18.0, 13.2 | 36.8, 49.1 (1.33) | 29.7, 35.5 (1.20) | 20.0, 13.7 |
| Porto 65,536 | 10.5, 39.9 (3.79) | 7.7, 6.3 | 6.1, 8.7 (1.43) | 4.3, 4.8 (1.11) | 18.7, 22.6 |
| Gowalla 65,536 | 12.6, 43.5 (3.44) | 7.4, 6.4 | 5.4, 7.6 (1.41) | 3.2, 3.3 (1.03) | 11.2, 11.9 |
L1TEX and L2 sectors include the traversal unit's reads.

Heaviest warp alone (32 queries):
| input | ours ms | OptiX ms | ratio | share of the full launch (ours, OptiX) | warp instructions OptiX / ours |
|---|---|---|---|---|---|
| uniform | 0.038 | 0.066 | 1.75 | 12%, 20% | 3.5 |
| Porto | 0.092 | 0.222 | 2.41 | 58%, 65% | 4.4 |
| Gowalla | 0.251 | 0.550 | 2.19 | 80%, 87% | 3.6 |

Launch size (3 processes each; the query list repeated):
| input | queries: ratio |
|---|---|
| uniform | 8,192: 1.56; 32,768: 1.35; 65,536: 1.09; 262,144: 1.06; 524,288: 0.99 |
| Porto | 65,536: 2.14; 131,072: 1.82; 262,144: 1.69; 524,288: 1.67 |
| Gowalla | 65,536: 2.01; 131,072: 1.93; 262,144: 1.74 |

Utilization (average percent of peak; ours, OptiX): uniform 262,144: L2 64, 80; L1TEX 31, 38; SM 9, 21. Porto 524,288: L2 49, 37; L1TEX 23, 17; SM 11, 21. Gowalla 262,144: L2 28, 20; SM 10, 15.

Control, data layout: points written in the tree's record order (so OptiX reads them as contiguously as our record indexed table): ratios 1.05, 2.00, 1.94. OptiX gains 4 to 7 percent on Porto and Gowalla. Not the cause.

## Not shown
- Why OptiX needs the extra instructions: how much is the intersection program path against its loop and ray generation code was not separated (it is OptiX's code).
- That the instructions are what make its chain slower. This is an association: one warp takes about 3.6 times the instructions and 1.8 times the cycles (Gowalla heavy warp: about 1,700 against 3,100 cycles per session of the longest lane). Our CPI is high because of the fixed stall counts, and shortening our stalls earlier gained only 8 to 9 percent (F546).
- The size at which the Porto ratio would reach 1, if any: it stays at 1.67 at 8 times the queries.
- The sweep repeats the same queries, which favors cache reuse. One radius per input, one GPU.
- The triton Nsight Compute runs asked for were not done: this session is on tethys only.

## Predictions scored
Held: G1, G3, G4, G5, G7, G8, T2, T3, U1, U3, U4, W1, W2. Missed: G2 (candidates are about equal, not 5 times), G6 (L2 ratio 1.11 and 1.03), T1 on Porto (58 and 65 percent), T4 for ours on Porto (1.6), U2 (Porto levels off at 1.67).
The cause expected before the runs (more callbacks on clustered data) was wrong.

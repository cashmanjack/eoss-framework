# Results: where the rehosted kernel's time goes (2026-12-04, triton, GPU 1). Predictions model/predictions_prof1.md. Driver ttu/bench/Prof_1/run.py (report)
No fault. Our kernel is the checked timing build, exact against OptiX and the CPU in every timed run. ncu: one profiled launch each, caches and clocks left alone. Nothing was implemented.

## Times
| input | ours ms | harness OptiX ms | ours / OptiX | RTNN search compute ms | under ncu, launch ns/1000: ours / OptiX / RTNN |
|---|---|---|---|---|---|
| C3 (65,536) | 0.121 | 0.087 | 1.39 | 0.188 | 137 / 81 / 83 |
| BIG (262,144) | 0.605 | 0.349 | 1.73 | 0.473 | 675 / 377 / 295 |
F502's ratios reproduce. RTNN's own timer is higher than in F502 (0.139, 0.351), measured here without a warm up; the ncu column compares launches under one tool. RTNN searches with K 50 and its own output buffer.

## Per query (BIG; C3 has the same shape)
| | ours | OptiX | RTNN |
|---|---|---|---|
| active warps per SM | 14.5 | 14.5 | 14.1 |
| thread instructions | 1,815 | 5,107 | 6,489 |
| L1 sectors, load/store pipe | 399 | 129 | 150 |
| L1 sectors, other (RT unit) | 90 | 90 | 34 |
| L2 sectors | 245 | 158 | 71 |
| DRAM sectors | 20 | 5 | 5 |

Warp cycles per query by what the warp was doing (issue stall ratio times warp instructions; the totals reproduce the time ratios, 1.79 under ncu):
| | ours | OptiX | extra |
|---|---|---|---|
| long wait, not on the L1 pipe (includes RT unit results) | 3,940 | 1,320 | 2,620 |
| load/store queue full (lg_throttle) | 2,190 | 0 | 2,190 |
| long wait on the L1 pipe | 5,160 | 3,620 | 1,540 |
| mio throttle | 640 | 200 | 440 |
| issuing and everything else | 480 | 1,800 | -1,320 |
| total | 12,410 | 6,940 | 5,470 |

So: the unit does the same memory work for us and for the harness OptiX launch (90 sectors), we keep as many warps resident and execute about a third of the instructions. We are slow because warps wait, mostly behind our own loads and stores.

## What the loop does per session (from our kernel's code)
14 input words are read again from global memory after EVERY session (4 byte strong loads, each lane's record 384 B apart, so each instruction touches 32 sectors): about 270 of the 399 load/store sectors per query. Per candidate: one 4 byte record load, then three separate 4 byte point loads. Per neighbour: a strong system scope store. Per query the in and out records are 768 B, 200 MB for BIG, more than the L2.

## Proposed fixes, ranked by expected gain (estimates from the table, NOT measured)
1. Do not reload the 14 words from global memory each session: keep them in registers or shared memory (or at least pack them in a few 16 byte loads). Removes about two thirds of our load/store sectors; targets the queue throttle (18 percent of our warp cycles) and part of the L1 waits. Expected: BIG ratio 1.73 toward about 1.25 to 1.4.
2. Candidate test: one 16 byte cached load per point, the record run loaded in one go, point table in record order. Targets the L1 waits that remain. Expected: 5 to 15 percent.
3. Smaller per query state (only the words used), so BIG fits in L2. Expected: a few percent to 10 percent, large inputs only.
4. Neighbour stores weak and packed instead of strong system scope. Expected: small.
5. The extra wait that is not on the L1 pipe (2,620) is not explained. Measure it before changing anything (per session timing without probes, or the session count per warp); lane refill (lane efficiency 0.64 to 0.68) is one idea, untested.
Not worth pursuing from these data: more resident warps (equal already; 4, 8, 16 warps per block time the same) and fewer instructions (we already run fewer).

## Predictions
P1, P5 held. P2 MISSED (same active warps). P3 MISSED (we execute a third of OptiX's thread instructions). P4 MISSED (16 warps per block no faster).

## Limits
Stall shares come from sampled counters and describe correlation: removing one wait usually exposes another, so the gains will not add. The harness OptiX launch counted here is its first in the process. Instruction class counters read zero for OptiX kernels and are omitted. One GPU, two inputs, uniform points.

# kNN rehost with a 16 entry heap in registers: the heap against our program, timing, breakdown (2026-12-04, triton, RTX 6000 Ada, GPU 1)

Predictions: predictions_knn23.md (committed first). Scripts: ttu/bench/Knn_2. Raw (private): local scratch raw/knn2. Ray +x (gate 1).
Inputs: uniform 262,144 (queries = points, r0 0.0125, 3 rounds); Porto 1M, first 65,536 points as queries (r0 4.29e-6, 11 rounds).
"The program" = our growing radius kNN from ~/knn with the three fixes it needs to run and fresh heaps each round; no probe code. "Register heap program" = the same with the F138 any hit program.

## Kernel
build_rtnn.py --knn: the traversal loop unchanged; per candidate a distance and a branch free insert into 16 sorted entries held in R128..R159 (95 instructions: masks from an integer subtract and shift, then selects). 168 registers, 4 warps per block, 12 per SM. check_seq rules K1 to K4. Every build passed the stage gate (injected candidates with repeats and several rounds, heap against a CPU insert).
My first mask instruction (FSET) writes 1.0, not all ones. Stage 0 caught it; no stage 1 build ran with it. The corrected sequence was also emulated from its decoded form against a bubble insert (3,000 random streams, 0 mismatches).

## Our heap against the program, list for list
| | uniform (262,144) | Porto (65,536) |
|---|---|---|
| our heaps against the program's, every round, every query (distances within 1e-6, ids except among ties) | 0 differ | 0 differ |
| active sets and number of rounds | same | same |
| heap distances equal bit for bit | 85.5 to 95.8 % | 82.0 to 100 % |
| register heap program: lists differing from the program | 0 | 0 |

The program's kernel arithmetic differs in the last bits (compiler contraction), hence bit equality below 100 %.

## Timing (all three run the same rounds and produce the same lists)
Search launches only, summed over rounds; warm = median of launches 2 to 9 in one process; median of 3 repetitions; a 2 s warm up before each process.

| | uniform ms | Porto ms |
|---|---|---|
| program (heap in global memory), warm (first launches) | 9.133 (9.194) | 9.459 (10.558) |
| register heap program (F138), warm (first launches) | 2.281 (2.338) | 6.488 (7.715) |
| ours, warm (first launches) | 0.855 (0.934) | 3.134 (3.743) |
| program / ours | 10.68 | 3.02 |
| register heap program / ours | 2.67 | 2.07 |
| program / register heap program | 4.00 | 1.46 |

**Not in these times, for any of the three:** tree builds and anything on the host. **Ours also needs, per round, a point table built on the CPU in the tree's record order and one OptiX launch to read the tree's addresses; neither is timed.** The program needs neither. So this is a search kernel comparison, not a program speedup. Launches are padded to a multiple of 128 queries.

## Breakdown: builds with parts removed (identical traversal, same registers)
| part of our launch time | uniform | Porto |
|---|---|---|
| traversal alone (no inner loop) | 0.641 ms (75 %) | 0.717 ms (23 %) |
| adding point load and distance | +0.131 (15 %) | +0.971 (31 %) |
| adding the heap insert | +0.083 (10 %) | +1.446 (46 %) |

Differences of launch times; they are not additive with cycle shares (F545).

Per round (ms, warm):
```
uniform: search launch time summed over rounds, warm (median of 3 repetitions)
  per round | active | program | register | ours full | dist | none | sessions/query | lane eff
   1 | 262144 | 1.777 | 0.315 | 0.203 | 0.197 | 0.179 | 5.49 | 0.54
   2 | 262101 | 6.537 | 1.503 | 0.450 | 0.422 | 0.369 | 30.38 | 0.71
   3 |   1506 | 0.823 | 0.463 | 0.203 | 0.152 | 0.093 | 94.98 | 0.67
porto: search launch time summed over rounds, warm (median of 3 repetitions)
  per round | active | program | register | ours full | dist | none | sessions/query | lane eff
   1 |  65536 | 1.167 | 0.520 | 0.272 | 0.165 | 0.097 | 11.96 | 0.32
   2 |  42782 | 0.733 | 0.217 | 0.103 | 0.083 | 0.069 | 12.67 | 0.40
   3 |  21945 | 0.561 | 0.258 | 0.136 | 0.090 | 0.059 | 16.06 | 0.36
   4 |   9085 | 0.635 | 0.389 | 0.215 | 0.129 | 0.060 | 14.24 | 0.29
   5 |   4375 | 0.889 | 0.684 | 0.334 | 0.191 | 0.080 | 13.80 | 0.24
   6 |   2118 | 1.094 | 0.881 | 0.452 | 0.229 | 0.080 | 18.04 | 0.22
   7 |    799 | 0.652 | 0.471 | 0.223 | 0.126 | 0.052 | 17.73 | 0.28
   8 |    239 | 1.479 | 1.225 | 0.595 | 0.290 | 0.082 | 23.39 | 0.22
   9 |     75 | 1.366 | 1.267 | 0.557 | 0.250 | 0.082 | 27.34 | 0.11
  10 |     56 | 0.555 | 0.357 | 0.159 | 0.076 | 0.030 | 27.28 | 0.35
  11 |      8 | 0.326 | 0.219 | 0.087 | 0.054 | 0.025 | 39.50 | 0.64
```

## BITTU counts (first 2,048 queries of each round; session counts equal the kernel's own in every round)
```
BITTU uniform round  1 queries  2048 | sessions/query 5.52 (kernel 5.52) | lanes/session 16.9 | with candidates 14.9 | run 1.14 (max 3) | inner iterations/session 1.62, fullness 0.327 | candidates/query 5.5
BITTU uniform round  2 queries  2048 | sessions/query 30.35 (kernel 30.35) | lanes/session 22.9 | with candidates 22.1 | run 1.23 (max 4) | inner iterations/session 2.15, fullness 0.396 | candidates/query 36.0
BITTU uniform round  3 queries  1536 | sessions/query 94.98 (kernel 94.98) | lanes/session 21.5 | with candidates 21.2 | run 1.40 (max 5) | inner iterations/session 2.65, fullness 0.351 | candidates/query 132.0
BITTU porto   round  1 queries  2048 | sessions/query 10.37 (kernel 10.37) | lanes/session 9.4 | with candidates 8.9 | run 1.76 (max 16) | inner iterations/session 3.39, fullness 0.144 | candidates/query 17.3
BITTU porto   round  2 queries  2048 | sessions/query 11.88 (kernel 11.88) | lanes/session 12.0 | with candidates 11.3 | run 1.49 (max 7) | inner iterations/session 2.55, fullness 0.206 | candidates/query 16.7
BITTU porto   round  3 queries  2048 | sessions/query 13.93 (kernel 13.93) | lanes/session 10.5 | with candidates 10.0 | run 1.61 (max 16) | inner iterations/session 2.82, fullness 0.178 | candidates/query 21.4
BITTU porto   round  4 queries  2048 | sessions/query 13.37 (kernel 13.37) | lanes/session 9.6 | with candidates 9.2 | run 1.75 (max 16) | inner iterations/session 3.30, fullness 0.152 | candidates/query 22.3
BITTU porto   round  5 queries  2048 | sessions/query 13.63 (kernel 13.63) | lanes/session 7.4 | with candidates 7.1 | run 2.09 (max 16) | inner iterations/session 3.97, fullness 0.116 | candidates/query 27.1
BITTU porto   round  6 queries  2048 | sessions/query 17.96 (kernel 17.96) | lanes/session 7.0 | with candidates 6.7 | run 2.58 (max 16) | inner iterations/session 5.20, fullness 0.104 | candidates/query 44.6
BITTU porto   round  7 queries   896 | sessions/query 17.73 (kernel 17.73) | lanes/session 8.8 | with candidates 8.4 | run 2.49 (max 16) | inner iterations/session 5.41, fullness 0.121 | candidates/query 42.3
BITTU porto   round  8 queries   256 | sessions/query 23.39 (kernel 23.39) | lanes/session 7.1 | with candidates 6.8 | run 3.09 (max 16) | inner iterations/session 7.23, fullness 0.091 | candidates/query 69.9
BITTU porto   round  9 queries   128 | sessions/query 27.34 (kernel 27.34) | lanes/session 3.4 | with candidates 3.3 | run 4.02 (max 16) | inner iterations/session 7.58, fullness 0.054 | candidates/query 106.5
BITTU porto   round 10 queries   128 | sessions/query 27.28 (kernel 27.28) | lanes/session 11.1 | with candidates 10.8 | run 3.00 (max 15) | inner iterations/session 7.81, fullness 0.129 | candidates/query 79.4
BITTU porto   round 11 queries   128 | sessions/query 39.50 (kernel 39.50) | lanes/session 20.4 | with candidates 19.9 | run 3.24 (max 13) | inner iterations/session 4.97, fullness 0.405 | candidates/query 124.6
```
- Porto's insert and distance cost is high because few lanes work together: 3 to 11 of 32 lanes per session in most rounds, runs up to 16 candidates, and the inner loop 5 to 21 % full. A warp waits for its longest run, and each candidate costs about 95 insert instructions.
- Uniform has short runs (1.1 to 1.4 candidates) and 17 to 23 lanes per session, so traversal dominates.

## Predictions scored (the ones about the heap match, timing and breakdown)
G1 HELD. G2 bit equality at least 99 %: MISSED.
T1 2 to 8 times over the program: MISSED on uniform (10.7), HELD Porto (3.0). T2 over the register heap program 0.7 to 2 uniform: MISSED (2.67); 1 to 3 Porto: HELD (2.07). T3 register heap over program 1.5 to 4: HELD uniform (4.00), MISSED Porto (1.46).
B1 traversal 30 to 60 %: MISSED both (75, 23); distance 10 to 30: HELD uniform, MISSED Porto (31); insert 25 to 55: MISSED uniform (10), HELD Porto (46). B2 counts equal: HELD; 10 to 24 lanes per session: HELD uniform, MISSED Porto.

---
Note 2026-12-05: the growing radius kNN program timed here stops a query once it was offered 16 points and is not exact (F563). Exact timings, on triton at other sizes, are in F565 (model/results_knn_exact.md). These numbers were not rerun or changed.

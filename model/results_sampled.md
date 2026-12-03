# BITTU sampled warp timing: kill test failed at 16 warps (2026-12-03, triton, GPU 1)
Predictions first: model/predictions_sampled.md (0ad6033). Tool: bittu/sample/clone.py; runner run_synth.py; post hoc why.py. check_seq rules S1 to S14. Raw (private): notes/sample1/.
No fault, no hang. Hit and miss results (hit, t, u, v, prim; lane 0 of every warp, all lanes of warp 0 against the CPU) equal the base in every build at 1, 4 and 16 warps.

## How it works
Prologue, a warp uniform dispatch (5 or 7 instructions, one not taken branch for unsampled warps), the base kernel byte for byte, then a clone of it with CS2R clock probes into unused
registers, stored once before EXIT. The TTU group is identical in both copies; each thread runs one. Launch time at 16 warps: sampled 0.0304 to 0.0307 ms against plain 0.0300 to 0.0307 and
clock build 0.0313 to 0.0319. So the overhead part works.

## Gate: sampled / clock build, same warp (needed 0.95 to 1.05 at 16 warps)
| warps | scene | clock build warp time, min / median / max | sampled warp: ratio to same warp / to median warp | last warp: same / median |
|---|---|---|---|---|
| 1 | d1 | 1594 | 0.994 | (one warp) |
| 1 | d2 | 1983 | 0.993 | |
| 1 | d3 | 2215 | 1.005 | |
| 4 | d1 | 2450 / 2555 / 2662 | 1.089 / 1.045 | 1.043 / 1.042 |
| 4 | d2 | 2826 / 2938 / 3045 | 1.082 / 1.041 | 1.041 / 1.041 |
| 4 | d3 | 3069 / 3177 / 3278 | 1.082 / 1.082 | 1.070 / 1.033 |
| 16 | d1 | 3102 / 4484 / 5906 | 0.972 / 1.247 | **1.522** / 1.053 |
| 16 | d2 | 3550 / 4912 / 6472 | 1.006 / 1.278 | **1.449** / 1.086 |
| 16 | d3 | 3904 / 5242 / 6680 | 1.003 / 1.278 | **1.302** / 0.975 |
Miss ray (par:1024:s): 1 warp 1.000; 4 warps 0.996, 0.995; 16 warps same warp 0.999 and 1.001, but median warp 1.315 and 0.685.
**Gate: FAILED** (warp 15 off by 30 to 52 percent in all three depths). Not run, per the kill rule: 32 warps with a TTU instruction (stage 0 only), and the rehosted RTNN search (no sampled RTNN build was made).
The clock build against itself (A/A, same warp, 16 warps): 1.007 to 1.066.

## Why (post hoc, from the same raw files)
1. With several warps a warp's group time is its place in a queue, not a property of the work. At 16 warps (depth 1) the clock build shows four classes of four warps, about 3.3, 4.0, 5.2 and
   5.8 thousand cycles, following the order in which the warps start (warps 12 to 15 first and fastest, 0 to 3 last and slowest). On the long miss ray there are two classes, 207 and 398 thousand.
2. Sampling changes the sampled warp's place. Warp 15, first in the clock build (3102 cycles), reads 4721 when it is the sampled warp, inside the range of later classes; warp 0, already last,
   stays (0.97 to 1.01). At 4 warps the sampled warp reads the time of a later warp of the clock build (depth 1: 2669, near warp 2's 2662, against its own 2450).
3. Likely cause, NOT tested: the sampled warp runs code the others do not (a clock read right before TTUOPEN, a second copy of the code at another address), so it reaches the unit later.
   A change of a few cycles is enough to change places.
4. Even an unperturbed single warp could not meet "within 5 percent" of a typical warp: in the clock build itself, warp times run from 0.69 to 1.32 of the median.
Limit: the truth is also instrumented (every warp reads clocks), so the plain kernel's own queue order is not observable here.

## What this does and does not show
Works: one warp per block (1 warp) within 0.7 percent, results unchanged, launch time unchanged, long sessions within 0.1 percent of the same warp.
Does not work: reading short groups of one warp among 4 or more. One block, one SM, one group shape, hit rays for the gate; many SMs and looping kernels not tested.
Possible next step (not done, needs a decision): change the target. Measure an aggregate that does not depend on queue place (for example first start to last end on the SM, or the mean over
sampled warps of every position across launches), and test whether a sampled build leaves the plain kernel's aggregate unchanged.

## Predictions
1 held (results equal, no fault). 2 held (1 warp within 0.7 percent). 3 MISSED (4 warps up to 8.9 percent). 4 MISSED (gate; I gave 45 percent). 5 MISSED. 6 and 9 not run.
7 MISSED (A/A up to 6.6 percent). 8 held.

## Decision (Jack, 2026-12-03): dropped
No further work on sampled warp timing. Recorded limitation: BITTU timing is one warp only; multi warp time comes from the uninstrumented kernel's clock. clone.py, run_synth.py and check_seq refuse the two-copy build (the "possible next step" above is not taken).

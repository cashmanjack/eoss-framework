# Warp fullness in the rehosted search's distance test, and a design (2026-12-04, triton, GPU 1). Design only, nothing implemented
Predictions model/predictions_occ.md. Driver ttu/bench/Occ_1/run.py. Kernel: F544's fix 3. No fault. Raw on local scratch (private).
Checks: every build passed check_seq; exact against OptiX on all four inputs (no CPU grid: too slow on Porto); the kernel with the test removed runs the same sessions; BITTU's instance count equals the kernel's session count on every input and its runs stayed exact.
Inputs, 65,536 queries: uniform (65,536 points, r 0.03) in file and Morton order; Porto 1M scaled into the unit cube, radius 3e-5 degrees (15 neighbours per query), first 65,536 points as queries, trajectory and Morton order. BITTU on a sample of 128 warps (16 groups of 8).

## How full the warp is
| | uniform file | uniform Morton | Porto trajectory | Porto Morton |
|---|---|---|---|---|
| lanes active per session, of 32 | 20.7 | 21.2 | 10.6 | 16.9 |
| candidates per lane run, mean / p99 / max | 1.2 / 3 / 4 | 1.2 / 3 / 4 | 1.8 / 8 / 16 | 2.2 / 11 / 16 |
| lanes active per inner iteration of the test, of 32 | 11.9 | 12.8 | 5.0 | 7.7 |

## What share of time the test takes (kernel with the test removed, same sessions)
| | uniform file | uniform Morton | Porto trajectory | Porto Morton |
|---|---|---|---|---|
| launch ms with / without | 0.0793 / 0.0801 | 0.0773 / 0.0763 | 0.166 / 0.091 | 0.181 / 0.109 |
| share of launch time | 0 | 0.01 | 0.45 | 0.40 |
| share of mean per lane loop cycles (clock build, fix 2) | 0.04 | 0.06 | 0.20 | 0.19 |
| harness OptiX launch ms | 0.088 | 0.063 | 0.334 | 0.416 |
Uniform: the test costs nothing measurable at launch level (it overlaps the sessions). Porto: launch time is set by the heaviest warps, so the launch share is about twice the mean loop share.

## The most full warps could save
Test share times (1 - fullness), with fullness = candidates / (32 x inner iterations): uniform about 0; Porto trajectory 0.45 x 0.84 = 0.38 of launch time (0.17 with the loop share); Porto Morton 0.40 x 0.76 = 0.30 (0.14). These are upper bounds: they assume the regrouping costs nothing.

## Inner iterations each scheme would need (fraction of now; from the BITTU records)
| scheme | uniform file | uniform Morton | Porto traj | Porto Morton |
|---|---|---|---|---|
| share candidates within one session | 0.71 | 0.74 | 0.33 | 0.37 |
| per warp queue drained inside the loop, by the lanes still traversing | 0.56 | 0.59 | 0.52 | 0.43 |
| per warp queue drained after the loop, by all 32 lanes | 0.38 | 0.41 | 0.16 | 0.25 |
| NO sharing: each lane tests 4 of its run at once | 0.49 | 0.51 | 0.35 | 0.33 |
Queue sizes seen: up to 284 candidates pending in the in loop form; up to 8,868 candidates and 2,139 runs per warp in one query set for the after loop form.

## Where an iteration's time goes
The inner loop is 18 instructions whose fixed stall counts add to 102 cycles; the measured cost is about 80 to 130 cycles per iteration. So most of the test is our own conservative hand schedule, not the load.

## Proposal (estimates, none measured), in order
1. **Reschedule the inner loop** (no new structure; stalls to what the dependencies need). Perhaps 30 to 40 percent of test time: Porto launch -10 to -18 percent. No check_seq change. Risk: a wrong stall gives wrong values, which the exactness gate catches.
2. **Four candidates per iteration, per lane.** Run records are consecutive in the point table: load four 16 byte points, test them with interleaved arithmetic, predicate by the remaining count. Iterations x0.33 to 0.35 on Porto, as good as sharing within a session, with no shuffles, queue or atomics. Porto launch -20 to -25 percent. Needs a check_seq rule change: it allows exactly one neighbour store per iteration (and loads only under one predicate, so the four loads would be unconditional, with the table padded).
3. **Only if 1 and 2 leave enough: a per warp queue drained after the loop** (the form you suggested, moved out of the loop). Each lane appends one run descriptor (record pointer, count) per session to its own list in global memory; after the loop, when all 32 lanes are together, they take candidates 32 at a time (prefix sum of the lanes' counts, binary search for the owner, hit flags written back for the owner to compact). Iterations x0.16 to 0.25 on Porto, but each iteration needs two dependent loads and some 25 more instructions. Porto launch perhaps -13 to -30 percent, about the most of the three and the least certain. Overhead: one store per session with a run (uniform inputs would only pay it: 0 to -10 percent there), up to about 17 KB of descriptors per warp, a changed loop end and new check_seq rules.
A queue drained INSIDE the loop is not recommended: only the lanes still traversing can drain it (10.6 of 32 on Porto trajectory), finished lanes cannot idle in the loop without issuing sessions (the TTU group is never predicated), and it needs shared memory bookkeeping for each owner's neighbour list.
None of these is worth doing for uniform inputs.

## Predictions
O1 held for uniform, MISSED for Porto trajectory (5.0, below 6). O2 held. O3 MISSED (uniform about 0; Porto 40 to 45 percent). O4 MISSED (uniform below 10, Porto trajectory above 30). O5 (net gain under 15 percent) cannot be scored without building; my own estimate for Porto is above it.

## Limits
One radius and one query count per input; Porto normalised (float rounding differs from degrees); 128 warps sampled; the heaviest warps, which set Porto's launch time, may not be in the sample; fullness counts lanes, not time.

## Correction (2026-12-04, F548)
Stage 0 of this study did not complete: it stopped at the third input of the first build and the command hid the exit status, so stage 1 ran without a stage 0 for three of the four builds. The stop was a host comparison bug (inject mode, no CPU reference, capped queries). No fault occurred. With the host fixed all 16 stage 0 cases pass. The numbers above are unchanged.

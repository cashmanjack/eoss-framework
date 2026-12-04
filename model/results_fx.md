# Results: rehosted kernel fixes (2026-12-04, triton, GPU 1). Predictions model/predictions_fx.md, predictions_fx_nocount.md. Driver ttu/bench/Fx_1/run.py
No fault, no hang. check_seq passed on every build with its rules unchanged. For every fix: stage 0 (injected answers) at five geometries, then the smallest launch first; neighbour counts and sets equal to OptiX and the CPU on every query, and equal to the base build in neighbours, sessions per query and lane efficiency, including a query set with no neighbours.
Raw files: /local/scratch/a/cashman3/raw/fx (outside home because of the quota; not in the notes backup).

## Fixes (cumulative; timing build; build_rtnn.py --fix N)
1. The 14 words are copied once into registers the kernel did not use (R20 to R29, R36 to R39) and moved back after each session. Registers declared unchanged (128).
2. Point table indexed by record: one 16 byte L1 allocating load per candidate gives point and primitive id; no record load.
3. One constant record shared by all lanes, 12 words per lane in (was 96), 68 words per lane out (was 96).

## Times (launch ms, median of 3 processes, ratio to the harness OptiX launch of the same process)
| build | C3 (65,536) ms | ratio | BIG (262,144) ms | ratio |
|---|---|---|---|---|
| base | 0.123 | 1.40 | 0.633 | 1.72 |
| fix 1 | 0.089 | 1.01 | 0.449 | 1.21 |
| fix 2 | 0.079 | 0.92 | 0.403 | 1.09 |
| fix 3 | 0.080 | 0.92 | 0.324 | 0.87 |

**The harness OptiX launch is not a clean reference:** its intersection program also counts every candidate (a global read and write that our kernel does not do). Without that counter OptiX takes 0.080 and 0.347 ms, and the ratios are:
| build | C3 | BIG |
|---|---|---|
| base | 1.54 | 1.82 |
| fix 3 | 1.00 | 0.93 |
Fixes 1 and 2 were not timed against this reference. **Use the second table.** The target (within about 1.1 on BIG) is met.
Both programs also keep the neighbour list. The RTNN program was not re timed; its search compute on BIG was 0.47 ms in F542 (K 50, its own output buffer, no warm up), not a like for like comparison.

## What changed in the counters (BIG, warp cycles per query by wait; OptiX of F542, with the counter)
| | base | fix 1 | fix 2 | fix 3 | OptiX |
|---|---|---|---|---|---|
| long wait on the L1 pipe | 5,150 | 2,800 | 1,460 | 1,660 | 3,620 |
| long wait not on the L1 pipe | 3,980 | 2,940 | 2,800 | 2,270 | 1,320 |
| load/store queue full | 2,290 | 2,150 | 2,200 | 510 | 0 |
| mio throttle | 630 | 760 | 1,220 | 920 | 200 |
| load/store L1 sectors per query | 399 | 142 | 76 | 50 | 129 |
| DRAM sectors per query | 20 | 19 | 20 | 7 | 5 |

- **F542's attribution of the full queue was wrong.** Removing the reloads (fix 1) removed 256 sectors per query and a large part of the L1 waits, but the load/store queue stayed full; it emptied with fix 3, which changed the per query records. Why was not tested.
- What remains above OptiX: waits not on the L1 pipe (about 950 more, includes RT unit results), mio throttle, and some queue full time. They fell with the fixes but are not explained. We are at OptiX's time anyway because we wait less on L1 and execute less.

## Predictions
Fix 1 on C3 held; on BIG MISSED (1.21, better than 1.30 to 1.55). Fix 2 and fix 3 on BIG MISSED (better than predicted). "Target not reached" MISSED. Counter cost 6 to 9 percent: held.

## Limits
Uniform random points, K capped at 64 neighbours, one query per lane, timing build only (no clocks in fix 3). Fix 3 stores 68 words per query; a program that needs the other outputs would need them back. Constant words must be equal in all lanes (the host refuses otherwise). One GPU.

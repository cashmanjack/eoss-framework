# Results: Arkade against our rehost with the same timer (2026-12-06, triton, GPU 1 RTX 6000 Ada, driver 580.196.11)
Predictions: predictions_arkade_timing.md (committed first). Workload: uniform 100,000 points (2D), 10,112 queries (the 10,000 + the first 112 points), K 50, R 0.0170908 (F599's); runner ttu/bench/Arkade_2/run.py time2.
## Same timer, same span
CUDA events on the default stream right before the first launch and right after the last launch of the search, one synchronization after the end event, inputs and output buffer on the device, warm. Ours = ttu_one (radius search kernel, timing build fix 3, cap 256) then the plain top 50 kernel, with NO host synchronization between them (F599 had one inside its span). Arkade = its owlLaunch2D (intersection program with the 50 entry heap), its own launch parameter upload included as in any launch. First launch of each process discarded; 10 timed; 3 processes each, interleaved.
| process | ours median (min to max), ms | of which top 50 kernel | Arkade median (min to max), ms |
|---|---|---|---|
| 1 | 0.3457 (0.3448 to 0.3496) | 0.2202 | 0.8090 (0.7885 to 0.8212) |
| 2 | 0.3450 (0.3427 to 0.3477) | 0.2186 | 0.8008 (0.7885 to 0.8131) |
| 3 | 0.3443 (0.3429 to 0.3461) | 0.2181 | 0.8120 (0.7987 to 0.8234) |
| **median of the process medians** | **0.3450** | 0.2186 | **0.8090** |
**Ratio ours over Arkade 0.427** (F599, different timers: 0.42). Removing the host synchronization between the two kernels changed ours by 0.002 ms, so the earlier ratio was not an artifact of it.
## What the two spans still do not share
- Ours is the timing build (clock reads at the start and end of each warp, F544); Arkade's program has no clock reads (CB_OFF set).
- Ours does the radius search (stores ids, 90.6 per query) and then a separate kernel selects 50 of them; Arkade selects inside its intersection program. The work is the same answer, not the same instruction mix.
- The top 50 kernel is 63 percent of ours (0.219 of 0.345 ms); the traversal kernel alone is about 0.13 ms.
## Exactness rerun on the new build (10,112 queries)
Ours against the CPU kd tree, Arkade against the CPU, ours against Arkade: 0 queries differ in counts, distances or id sets in all three. One warp hit and miss queries first (32 of 32 lists non empty, 0 entries for 32 far queries, 0 differences from OptiX); stage gate 3 cases passed; check_seq ALL PASS on both builds.
## Scoring
T1 held (0.345). T2 held (0.809, within 1 percent of the single second launch of F599, 0.820). T3 held (0.427, upper end of 0.36 to 0.43). T4 held (process medians within 1 percent for ours, 1.4 percent for Arkade; min to max within a process 1.4 and 4.4 percent). T5 held.

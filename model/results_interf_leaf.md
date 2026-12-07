# Interference figure data, leaf slot cost against active SMs, inside box extras, pgfew (F675 to F678) (2026-12-06, tethys, RTX 4090 GPU 1)
Predictions: predictions_interf_leaf.md (committed and pushed first, add30ca; the addendum discloses what I had read before writing it). Runners: ttu/bench/Conc_6/conc6.py (groups c4sweep, c4dram, c4thr, c4pg, c4pg2, c4gpc), ttu/bench/LeafSlot_3, ttu/bench/Inside_1; analysis model/interference_light.py, interference_light_plot.py, pgfew_table.py.
Every stage 1 build: check_seq ALL PASS, stagegate.suite (every stage 0 case) first, tiny launches (hit and miss scenes) first, every ray of the last launch against OptiX (Conc_6) or sessions against the CPU walk (LeafSlot_3), hit and miss variant check for the new SM filter build. No fault, no hang, 0 wrong, 0 unstored in every run.
Home quota: at the hard limit during the runs (shared with triton). One raw run file (sib_mem4 r2, 2026-12-06T203607) was written as zeros and is unusable (kept, not used; the run is repeated in the rerun of c4thr). From then on raw output went to /dev/shm (CONC6_RAW, LEAFSLOT4_RAW); tgz of it: /var/tmp/cashman3_raw/f675_raw_20261206.tgz; summaries in notes/tethys/f675.

## Task 1 (F675): the throttle sweep with the light kernel -> model/interference_light.csv (40 arms)
Workload: our TTU kernel, light build, 32 SMs (SMs 0, 2, ..., 62), 20 warps, random rays, soup:100000, beside a stream on the 32 sibling SMs (sib, 4 blocks per SM) or SMs 64 to 127 (hi, 2 per SM); ratio = rate over alone launches within 1 percent of the same SM clock; median of 3 repetitions; alone 1,526 to 1,549 rays/us. Throttles = the old figure's (none, 150 us sleep) plus F229's 800 us on the 1 GB mem stream.
| stream | sib light (old) | hi light (old) |
|---|---|---|
| l2fp 40 MB | 0.099 (0.154) | 0.776 (0.694) |
| 56 MB | 0.065 (0.098) | 0.875 (0.692) |
| 72 MB | 0.065 (0.100) | 0.653 (0.371) |
| 96 MB | 0.070 (0.077) | 0.411 (0.266) |
| 120 MB | 0.060 (0.037) | 0.403 (0.239) |
| 512 MB | 0.030 (0.024) | 0.404 (0.190) |
| 1024 MB | 0.026 (0.024) | 0.387 (0.182) |
| dramfew 256 MB | 0.016 | 0.103 |
| mem 1 GB (plain loads) | 0.016 (0.021) | 0.104 (0.134) |
| l2fp 40 to 1024 MB, 150 us | 0.68, 0.60, 0.54, 0.43, 0.39, 0.34, 0.33 (old within 0.03 of each) | 0.75, 0.64, 0.58, 0.51, 0.46, 0.40, 0.38 (old within 0.04) |
| mem 150 us / 800 us | 0.227 / 0.788 (0.192 / 0.726) | 0.298 / 0.921 (0.257 / 0.792) |
- The old column of the l2fp rows is F254 (ratio to the alone run just before, not clock matched; the mem rows are F654's matched old). Throttled streams (150 us) give the same ratio with either kernel; unthrottled ones differ.
- Unthrottled l2fp streams on the other TPCs hurt random rays LESS than with the old kernel (0.39 to 0.40 against 0.18 to 0.19 on the DRAM sized ones); on siblings the L2 sized ones hurt more (factor 1.0 to 1.6) and the DRAM sized ones about the same or less (0.026 to 0.030 against 0.024).
- Rate under the stream: mem stream 24.2 rays/us (old 23.4), as F654. The l2fp DRAM streams (512, 1024 MB) let 42 to 49 rays/us through (old about 25): not the same limit as the plain mem stream.
- Stream lines in flight (lines/s x load latency): Spearman with the ratio -0.60 (sib, 14 arms), +0.63 (hi). Not one curve, as F254.
Predictions: T1a half held (dramfew and mem rows 0.016 and 0.10; l2fp 512 and 1024 missed: 0.026 to 0.030 and 0.39). T1b held for 4 of 5 L2 sized arms (120 MB rose). T1c held (150 us rows within 0.05; mem rows within 18 percent). T1d held for mem, missed for l2fp DRAM arms. T1e held (-0.60).

## Task 2 (F676): leaf slot cost against active SMs
Workload: uniform 1M points (OptiX box tree, 93,064 nodes), K 5 boxes, +z point queries, 40,960 queries per SM (20 warps, 64 rounds), --nocommit light kernel (no distance test, 16 byte record per ray), SM filter build. One block per active SM. Cycles per ray per SM = launch ms x SM clock (sampled, 2,520 MHz in every run) x active SMs / rays; median of 3 runs of 40 launches; sessions per ray checked against the CPU walk on every run. TPCs: SM 2k and 2k+1 share one.
| set | order | f 0 | f 0.5 | f 1 | slope 0 to 1 | slope 0.5 to 1 |
|---|---|---|---|---|---|---|
| 1 SM (SM 0) | random | 65.8 | 127.4 | 212.8 | 6.8 | 7.9 |
| 1 SM (SM 70) | random | 71.3 | 128.1 | 198.4 | 5.9 | 6.5 |
| 2 siblings (0, 1) | random | 129.6 | 177.5 | 292.4 | 7.5 | 10.6 |
| 2 other TPCs (0, 2) | random | 69.3 | 117.9 | 213.1 | 6.7 | 8.8 |
| 8 SMs, 8 TPCs | random | 67.3 | 117.3 | 200.4 | 6.2 | 7.7 |
| 32 SMs, 32 TPCs | random | 68.3 | 126.7 | 198.0 | 6.0 | 6.6 |
| 128 SMs, 64 TPCs | random | 146.1 | 197.7 | 295.2 | 6.9 | 9.0 |
| 1 SM (SM 0) | Morton | 26.6 | 95.5 | 172.3 | 6.7 | 7.1 |
| 2 siblings | Morton | 40.0 | 146.0 | 271.2 | 10.7 | 11.5 |
| 2 other TPCs | Morton | 27.0 | 95.5 | 172.0 | 6.7 | 7.1 |
| 8 / 32 SMs, one per TPC | Morton | 27.1 / 27.5 | 89.0 / 96.6 | 172.9 / 161.5 | 6.8 / 6.2 | 7.8 / 6.0 |
| 128 SMs | Morton | 47.2 | 147.7 | 254.5 | 9.6 | 9.9 |
- The whole difference between "6.9 cycles on one SM" and "about 10 on all SMs" is the TPC partner. With one SM per TPC the cost per SM does not change from 1 to 32 SMs (Morton f 1: 172, 172, 173, 162; slope 6.2 to 6.8). The moment both SMs of a TPC run (2 siblings, or all 128) it rises to 10.7 and 9.6 per slot (Morton), and the cost of a ray with no slot in reach rises 1.5 to 2 times (Morton 27 to 40 and 47; random 66 to 130 and 146).
- So F653's "151 cycles with nothing in reach against 59 on one SM, memory side" was the sibling too: 32 SMs on 32 TPCs give 68, and two siblings alone give 130. Random order f 0 on all SMs is not memory limited; it is the shared traversal unit.
- At f 1 a sibling pair costs 292 (random) and 271 (Morton) cycles per ray per SM against 213 and 172 alone: 1.37 and 1.57 times; per TPC the pair finishes 2 rays in 292 cycles against 213, i.e. the pair gives 1.46 and 1.27 times one SM (random, Morton).
- SM to SM variation: SM 70 against SM 0 (1 SM) 198 against 213 (7 percent) at f 1.
Predictions: L1 held (65.8, 127.4, 212.8 against 59, 129, 208). L2 held (2 other TPCs within 5 percent). L3 held (sibling 1.37 to 1.57 times, slope 10.6 and 10.7 upper half). L4 held: 8 and 32 SMs within 6 percent of 1 SM, only 128 SMs about 10 (9.0 to 9.9). L5 missed (f 0 random 1 SM 66, 32 SMs 68, 128 SMs 146: not a memory effect). L6 missed (Morton f 0 on 1 SM is 26.6, not 41; the 41 of F653 was 128 SMs, siblings busy).
Limits: one tree, K 5, +z; queries drawn with replacement per block; blocks differ in their query set.

## Task 3 (F677): the 65 extra slots whose decoded box holds the point
Workload: uniform 1M, 40,960 queries (+z), F661's words (notes/tethys/words_uni_full.npz). Reproduced: 6,321 extra slots, 6,256 outside, 65 inside.
- All 65: the slot's NODE is not in the exact CPU walk (0 of 65 visited). In every case the box that excludes the point is the entry of that node in its parent (59 of 65) or of an ancestor one level higher (6); all ancestors above it are visited (65 of 65). The point lies beyond the node box's upper face on z in 62, y in 2, x in 1 (the ray goes +z), all above the box, by 0.0003 to 0.73 of the parent's grid unit (median 0.085).
- Cause: decoded boxes are not nested. 58,136 of 93,063 nodes (62 percent) have children whose decoded boxes stick out of the node's own decoded box (0.0001 to 1.0 parent units, median 0.21; every level). In 64 of the 65 the extra slot's box itself sticks out of its node box (by 0.01 to 0.81 units) and the point is in the sticking part; the 65th has a margin of 0.0003 units (float rounding at the face).
- So the 65 are the same effect as the 6,256 outside slots one level up: the unit enters a node when the point is within about one grid unit outside the node's box (6,015 of the 6,256 outside slots are in nodes the CPU walk visits; 241 are under a node entered by overshoot). An exact CPU test of decoded boxes misses the points that sit in the part of a child that sticks out of its container; the unit takes them. Leaf box overshoot (median 0.18 units) and node box overshoot (median 0.085) have the same range (to 0.96 and 0.73).
- Other: 57 of 65 slots hold 1 primitive; levels 4 to 6 (5 in 41), slot index 0 to 11 (no one index above 11 of 65), node sizes 4 to 12 slots; 9 of the 65 queries also have an outside extra, 63 queries have one inside extra, 1 has two.
Predictions: I1 held, stronger (65 of 65, not 80 percent). I2 held. I3 missed (9 of 65 share a ray with an outside extra, predicted 70 percent). I4 held.

## Task 4 (F678): pgfew on other TPCs
Workload: other TPCs (SMs 64 to 127, 2 blocks per SM unless stated), random rays soup:100000, light kernel on 32 SMs, alone 1,531 rays/us, clock matched, 3 repetitions, 0 wrong. Ratio (stream lines per second, G).
- pgfew (4 MB contiguous, 2 pages per load): 0.68 at 48.4 G lines/s. Sleep 5, 10, 20, 40, 80, 150 us: 0.676 (47.8), 0.689 (39.7), 0.693 (38.5), 0.851 (19.8), 0.925 (12.2), 0.963 (6.2). One block per SM: 0.699 (46.6). The throttled rows follow the duty cycle of a full rate stream: ratio about 1 - 0.32 x (rate / 48), so the loss is a two state effect (stream bursting at full rate), not a rate curve. pgfew on siblings: 0.145 (66.2 G/s), with 20 us sleep 0.453 (37.8).
- pgmany 0.982 (24.5), pgodd 0.985 (24.4), pgfar 0.983 (24.1), pgmany with 20 us sleep 0.985; memcg (DRAM) 0.096 (7.1).
- L2 resident random line streams (l2fp): 4 MB 0.687 (48.6), 8 MB 0.683 (48.8), 16 MB 0.688 (46.8), 32 MB 0.691 (37.0); 64 MB with 1, 2, 4, 8, 16, 32 pages per warp load 0.644, 0.658, 0.639, 0.745, 0.714, 0.752 (35.5, 35.3, 35.2, 31.2, 24.4, 21.2).
- RT on fewer SMs, pgfew / pgmany (paired ratio): 8 SMs 0.792 / 1.000, 16 SMs 0.735 / 1.002, 24 SMs 0.750 / 1.072, 32 SMs 0.739 / 1.066 (pgmany values above 1: RT faster than alone, unexplained, perhaps the clock effect of F229; the stream rate is 68, 60, 54, 48 G/s for pgfew).
Ruled out: (1) the stream's line rate: l2fp64p16 and p32 (24 and 21 G/s) cost 0.71 and 0.75, pgmany and pgfar at 24 G/s cost nothing. (2) The 4 MB hot set: footprints 4 to 64 MB are all alike. (3) Pages per load: 1 to 32 pages per load alike. (4) A throttle or duty effect: the sleeps follow the duty cycle. (5) The number of stream blocks (1 or 2 per SM). (6) Only some RT SMs (a shared GPC or L2 port with the stream SMs): RT on 8 SMs (TPCs 0 to 7) loses 21 percent, on 32 SMs 26 percent. (7) The TLB: pgmany, pgfar and pgodd touch the most pages and are the harmless ones.
What is left: the three harmless streams (pgmany, pgodd, pgfar) are the ones whose lines sit far apart in address (stride 241 lines, 256 lines, 4,096 lines; 1 to 16 GB of buffer); every stream whose lines fill contiguous regions (pgfew, l2fp over 4 to 64 MB) hurts, at every rate and page count tried. An address mapping effect (which L2 slices or DRAM channel groups the lines go to; strided lines may concentrate on a few) fits, but the harmless odd stride pgodd does not fit a power of two slice story, and I did not test any of it. The proposed test (not run): a stride sweep of the same 32,768 lines (stride 1, 2, 4, 16, 64, 256 lines) on other TPCs, and ncu L2 slice counters on a plain kernel with the same addressing.
Predictions: H1 (rate) refuted (pgfew at pgmany's rate is not 0.93: 0.85 at 19.8 G/s average, and bursts); H2 (slice hot spot by the 4 MB set) not supported (4 to 64 MB alike); pgmany, pgodd, pgfar 0.97 to 1.00 held; pgfew 0.60 to 0.75 held; 1 block per SM at least 0.9 missed (0.70). P3 (some RT SMs) refuted, P4 (flat in G) held roughly (0.74 to 0.79). The c4pg2 arms had no written predictions (disclosed in the addendum).

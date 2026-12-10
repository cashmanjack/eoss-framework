# L1Fix_1: F691 to F694 again with the L1 allocating setup loads of F732 (tethys, RTX 4090 GPU 1, 2026-12-09)

Predictions: model/predictions_l1fix_1.md. Code: ttu/bench/L1Fix_1/ (kernels from MortonOpt_1/opt_build.py, kinds basec, indc, seqc). Raw /dev/shm/l1fix/raw (cleared by a reboot).
Light kernel, one ray per lane, closest hit. CUDA event times in ms, median of 3 processes of 5 launches. "old" = the F691 to F694 kernel, "fixed" = the same with the 15 setup words L1 allocating. Old and fixed ran interleaved in one session. Every arm matches OptiX on every ray (0 wrong, 0 ties).

## 8,000,000 triangle soup, 7,574,432 random rays

| pipeline (end to end) | old, 16 warps | fixed, 16 warps | old, 4 warps | fixed, 4 warps | OptiX |
|---|---|---|---|---|---|
| natural order, rays read in place | 10.29 | 10.29 | 10.42 | 10.42 | 10.74 |
| natural order, gathered records | 10.26 | 10.25 | 10.38 | 10.37 | |
| Morton baseline (sort, gather, trace, scatter), 15 bit key | 5.07 | 4.78 | 5.38 | 4.64 | 5.25 |
| indirect 16 bit Morton, hits[ray_idx] | 3.51 | 3.43 | 3.46 | 3.43 | |
| indirect 16 bit Morton, sorted hits with index | 2.99 | 2.94 | 3.11 | 2.58 | |

Trace only:

| trace of | old 16 / 4 | fixed 16 / 4 | cut, best old to best fixed | OptiX |
|---|---|---|---|---|
| gathered sorted rays (baseline) | 2.15 / 2.46 | 1.88 / 1.74 | 19 percent | 1.79 |
| indirect, sorted hits | 2.41 / 2.52 | 2.36 / 2.00 | 17 percent | |
| indirect, hits[ray_idx] | 2.90 / 2.85 | 2.83 / 2.83 | 1 percent | |

- At 16 warps (the F691 setting) the fix does little for the indirect kernels (1 to 2 percent); the gain needs 4 warps per block as well. Why was not looked into.
- Writing hits[ray_idx] gains nothing from either.
- OptiX Morton arm: same sort and gather, optixLaunch of the sorted rays, scatter of OptiX's 32 byte records (1.55 against our 0.99 ms for 16 bytes). Trace 1.79 against our 1.74 (4 warps) and 1.88 (16 warps), so the F694 "1.91 against 2.14" trace gap is gone at 4 warps.

## Rungholt (6,704,264 triangles), 5,730,048 depth 3 bounce rays in camera pixel order

| arm | old, 16 warps | fixed, 16 warps | old, 4 warps | fixed, 4 warps | OptiX |
|---|---|---|---|---|---|
| natural order, rays read in place | 1.34 | 0.79 | 1.37 | 0.85 | 0.87 to 0.88 |
| natural order, gathered records | 1.33 | 0.78 | 1.35 | 0.84 | |
| indirect 16 bit Morton, hits[ray_idx] | 1.69 | 1.32 | 1.75 | 1.29 | |
| indirect 16 bit Morton, sorted hits with index | not run | 1.20 | not run | 1.14 | |
| Morton baseline (sort, gather, trace, scatter) | not run | 2.00 | not run | 1.94 | |

- Natural order: the fix cuts 41 percent (1.34 to 0.79). Ours over OptiX goes from 1.53 to 0.90.
- Sorting still loses on these coherent rays (1.14 at best against 0.79), although the sorted trace itself is now slightly faster than natural (0.74 against 0.79).

## Predictions
Held: P1, P2, P3, P5, P7, P8. Missed: P4 (at 16 warps the indirect trace moved 1 to 2 percent, not 5 to 25), P6 on the soup (4 warps changes the sorted trace by 15 percent).

## Limits
One GPU, two scenes. OptiX's launch writes 32 bytes per ray, our kernel 16. Key bounds for the sort are computed once on the host and not timed. F692 (key width) and F693 (direction keys) were not re run.

## Task 2: warp stalls of the fixed indirect kernel (sorted hits), and ray prefetch strips
Soup, 7,574,432 random rays, indirect 16 bit Morton, sorted hits with index. Predictions: model/predictions_l1fix_2.md.

### Stall samples (ncu per instruction warp stall sampling, one profiled launch each; shares of all samples; stalls.py)
| kernel, warps per block | ncu duration ms | wait on ray index | wait on ray record | entry to the traversal unit (MIO throttle) | wait for traversal results | all else |
|---|---|---|---|---|---|---|
| one ray per lane, 4 | 1.99 | 2.4 | 6.2 | 32.4 | 55.4 | 3.6 |
| one ray per lane, 16 | 2.35 | 1.8 | 4.2 | 16.7 | 69.4 | 7.9 |
| strips of 4, 4 | 2.33 | 0.8 | 5.5 | 24.7 | 64.4 | 4.6 |
| strips of 4 with prefetch, 4 | 2.38 | 0.8 | 4.3 | 25.8 | 64.3 | 4.9 |
| strips of 4, 16 | 2.11 | 0.7 | 5.6 | 18.7 | 70.4 | 4.6 |
| strips of 4 with prefetch, 16 | 2.14 | 0.7 | 3.1 | 19.5 | 71.4 | 5.2 |

By ncu's reason, over the whole kernel: long scoreboard and MIO throttle are 98 and 95 percent or more of all samples (one ray per lane, 4 and 16 warps).

Yes, warps still wait on the indirect ray loads before the traversal group: 8.6 percent of samples (4 warps) and 6.0 percent (16 warps), index and record together. Most samples are the traversal itself or the queue into it.

### Strips and prefetch (CUDA events, ms, median of 3 processes of 5 launches, interleaved; every arm exact)
Each lane traces 2 or 4 sorted rays in turn; round r of a warp holds the 32 rays one warp of the one ray per lane kernel holds. Prefetch: one CCTL.E.PF1 (nvcc's prefetch.global.L1) of ray r + 1, issued behind ray r's loads; indices for the whole strip are loaded once at the start.

| kernel | 4 warps: trace / end to end | 16 warps: trace / end to end |
|---|---|---|
| one ray per lane | 2.01 / 2.59 | 2.36 / 2.94 |
| strips of 2 | 2.15 / 2.73 | 2.17 / 2.76 |
| strips of 2 with prefetch | 2.18 / 2.76 | 2.19 / 2.77 |
| strips of 4 | 2.33 / 2.92 | 2.12 / 2.70 |
| strips of 4 with prefetch | 2.39 / 2.97 | 2.15 / 2.73 |

- Prefetch is 0.6 to 2.2 percent slower on the trace in every pair, although it lowers the ray record wait (strips of 4: 5.6 to 3.1 percent of samples at 16 warps). The time moves to waiting on the traversal unit.
- Nothing beats one ray per lane with 4 warps per block (2.59 end to end).
- The strip builds declare 104 registers (the others 96): at 4 warps per block that allows 4 blocks per SM instead of 5. Compare strips with and without prefetch, not with the one ray kernel, to isolate the prefetch.

Held: T1, T2, T4. Missed: T3 (at 16 warps strips without prefetch are 8 to 10 percent faster in trace than one ray per lane at 16 warps).

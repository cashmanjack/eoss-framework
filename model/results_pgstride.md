# pgfew stride sweep and L2 slice counters (F679) (2026-12-06, tethys, RTX 4090 GPU 1)
Predictions: predictions_pgstride.md (committed and pushed first, 71131f9). New stream type pgstr<S> in setup3.cu (pgfew's line hash over 32,768 lines, line i at i x S lines, ld.global.cg; S x 32,768 x 128 B must fit 1 GB, so S <= 256). Runner: ttu/bench/Conc_6 group c4str; plain kernel and ncu: ttu/bench/Stride_1/strm.cu. Stage 0 gate (every arm with its compute kernel, both scenes) passed before stage 1; every ray of the last launch equals OptiX, 0 wrong, 0 unstored, no fault, no hang. Raw in /dev/shm, tgz /var/tmp/cashman3_raw/f679_raw_20261206.tgz, summaries notes/tethys/f679.

## RT beside the stream (other TPCs, 2 blocks per SM, random rays soup:100000, light kernel on 32 SMs, alone 1,531 rays/us, clock matched, 3 repetitions)
| stride (lines) | span of the 32,768 lines | RT ratio | stream G lines/s |
|---|---|---|---|
| 1 (pgfew) | 4 MB | 0.680 | 48.5 |
| 1 (pgstr1) | 4 MB | 0.684 | 48.3 |
| 2 | 8 MB | 0.683 | 48.1 |
| 4 | 16 MB | 0.680 | 48.1 |
| 8 | 32 MB | 0.742 | 45.4 |
| 16 | 64 MB | 0.981 | 28.5 |
| 32 | 128 MB | 0.986 | 26.3 |
| 64 | 256 MB | 0.986 | 25.1 |
| 128 | 512 MB | 0.986 | 24.8 |
| 241 (pgodd's stride) | 0.96 GB | 0.989 | 24.6 |
| 256 (pgmany) | 1 GB | 0.986 | 24.5 |
pgstr256 equals pgmany (0.986, 24.6), pgstr1 equals pgfew. The change is a step between stride 8 and 16 (1 KB and 2 KB), and it comes with a drop of the stream's own rate from 45 to 28 G lines/s; there is no step in the slices (below).

## ncu on a plain CUDA kernel with the same addressing (256 blocks x 384 threads, all 128 SMs, 50 iterations, GPU 1, device 0 of the profiled process)
ncu 2025.1.1 needed its lock file outside /tmp (TMPDIR set to my scratchpad: /tmp/nsight-compute-lock belongs to another user and the kernel refused to open it). Only my own plain kernel was profiled.
| stride | L2 sectors (all slices) | slice max / avg | slice min / avg | L2 hit rate | DRAM sectors read | kernel ms |
|---|---|---|---|---|---|---|
| 1 | 1.573e8 | 1.004 | 0.993 | 99.92 % | 131,316 | 2 |
| 2 | 1.573e8 | 1.002 | 0.997 | 99.92 | 131,316 | 2 |
| 4 | 1.573e8 | 1.017 | 0.980 | 99.92 | 131,316 | 2 |
| 8 | 1.573e8 | 1.007 | 0.993 | 99.92 | 131,380 | 2 |
| 16 | 1.573e8 | 1.012 | 0.981 | 99.92 | 131,328 | 5 |
| 32 | 1.573e8 | 1.025 | 0.979 | 99.92 | 131,404 | 6 |
| 64 | 1.573e8 | 1.041 | 0.959 | 99.92 | 131,372 | 6 |
| 128 | 1.573e8 | 1.028 | 0.974 | 99.92 | 131,436 | 6 |
| 241 | 1.573e8 | 1.067 | 0.917 | 99.92 | 131,556 | 7 |
| 256 | 1.573e8 | 1.048 | 0.973 | 99.92 | 131,564 | 7 |
(Kernel ms as printed under ncu's gpu__time_duration; unprofiled the plain kernel gives 77, 33 and 27 G lines/s at strides 1, 16 and 256.) Every stride sends the same sectors evenly to all L2 slices (max over average at most 1.07), all of them hit in L2, and requests equal sectors. The L2 side of the stream is the same at every stride; only the time it takes changes, from stride 16 up.

## What this says
- An address mapping onto few L2 slices or channels is ruled out: slice spread and hit rate do not change with the stride.
- What changes is the stream's own speed: strides of 16 lines and more (2 KB, spans of 64 MB and more) cannot be issued faster than 24 to 28 G lines/s (translation reach per SM is my guess, not tested); strides up to 8 run at 45 to 48 G/s and cost RT 0.26 to 0.32. So the harmless streams of F678 (pgmany, pgodd, pgfar) are the slow ones, and for an L2 resident stream the RT loss is a threshold in the stream's steady rate between 28.5 G/s (0.98) and 37 G/s (l2fp32, 0.69, F678).
- CORRECTION to F678: its rule out of the rate hypothesis used the 64 MB l2fp arms (24 and 21 G/s, 0.71 and 0.75). Those streams cover 524,288 lines (64 MB) next to RT's own data in a 72 MB L2, so part of them probably misses to DRAM, and a DRAM stream costs RT far more (F243). I did not measure their hit rate. So they do not contradict a rate threshold for L2 hits. The 4 to 32 MB arms and the strides are consistent with it.
- Not shown: why a threshold (a shared L2 or crossbar request limit near 30 to 40 G sectors/s is the natural reading; RT's own request rate at 32 SMs was not measured), and no steady rate between 28.5 and 37 G/s on the same line set exists in this sweep (stride 8 is 45 G/s, 0.74).

## Predictions
S1 (step, not slope) held in kind, boundary missed (step between 8 and 16, not 16 and 64). S2 held (48 down to 24.5 G/s). S3: the branch "all strides spread evenly over slices" held (max/avg at most 1.07), the 45 percent concentration branch missed; ncu does give slice min, avg and max. S4 held (99.92 percent at every stride). S5 held (241: 0.989).
Rule from the plan: address mapping does not explain it (no change of slice spread with stride).

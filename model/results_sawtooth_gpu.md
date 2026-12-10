# Software Sawtooth Tiled Traversal on the RTX 4090: results (Sawtooth_1 task 2), tethys GPU 1, 2026-12-09

Predictions first: model/predictions_sawtooth_gpu.md. Code: ttu/bench/Sawtooth_1/ (saw_ext.h, saw_build.py, saw_run.py). Raw: /dev/shm/saw/raw (not kept past reboot).

Workload for every number: 8,000,000 triangle soup (seed 99), 7,574,432 random rays (the F448 set), closest hit, RTX 4090. The OptiX answer in this process equals the stored F448 reference on every ray. Our kernel: the light triangle kernel (F721, F722), no IAS, one ray per lane, 16 warps per block (4, 8, 16 tried on natural and Morton; 28 is refused at launch: too many registers). GAS 521 MB (uncompacted). Times are CUDA event times; medians of 3 processes of 5 launches unless marked.

## Headline: the kill test fails
| arm | ms | against natural |
|---|---|---|
| OptiX, natural order | 10.74 | |
| OptiX, rays already in Morton order | 1.91 | |
| ours, natural order | 10.26 | 1.00 |
| ours, rays already in Morton order (trace only) | 2.14 | 4.8x faster |
| ours, Morton end to end (key, sort, gather, trace, scatter back) | 5.06 | 2.0x faster |
| ours, best treelet tiling end to end (d = 1, all rays in one batch, no octants) | 10.74 | 1.05x slower |
| ours, best antipodal sawtooth tiling end to end (d = 1, all rays) | 12.60 | 1.23x slower |
| the same, trace only | 5.07 | 2.0x faster |
| ours, d = 3, all rays, no octants, trace only (best trace of any tiling) | 3.98 | 2.6x faster |

F448 rerun in its own process (OptiX only, same GPU, same day; 3 processes of 5): natural 11.31, Morton end to end 5.52, pinned treelet queues with a free oracle key 4.17.

Rule (1.2 times faster than the better of natural and Morton end to end): failed. The best tiling is 2.1 times slower than Morton end to end.

## Exactness
0 wrong rays and 0 ties against OptiX in every arm: 60 tiling configurations (d 0 to 3, batch 128k, 256k, 512k, 1M, all; octants none, cyclic, antipodal) and the baselines. The kernel's per ray start node: one warp, hit ray and 1,024 triangle miss scene, same result words as the plain light kernel (the light kernel records no session cycles, so cycles were not compared; launch time 0.045 against 0.046 ms on the miss scene). Stage 0 gate passed for both builds before any stage 1 launch. No fault, no hang.

## Breakdown (ms; bin = top level walk and queue append, first pass and re-queue)
| tiling, batch | total | bin | sort | gather | trace | write back | host count read |
|---|---|---|---|---|---|---|---|
| d=1, all, none | 10.74 | 3.13 | 0.25 | 1.93 | 5.07 | 0.28 | 0.09 |
| d=2, all, none | 13.99 | 5.52 | 0.30 | 3.29 | 4.51 | 0.27 | 0.10 |
| d=3, all, none | 20.61 | 10.96 | 0.68 | 4.53 | 3.98 | 0.27 | 0.20 |
| d=1, all, antipodal | 12.60 | 4.12 | 0.25 | 2.78 | 5.08 | 0.27 | 0.09 |
| d=2, all, antipodal | 14.92 | 5.61 | 0.46 | 3.44 | 5.05 | 0.27 | 0.10 |
| d=3, all, antipodal | 23.04 | 11.03 | 0.70 | 4.55 | 6.30 | 0.27 | 0.19 |
| d=2, 256k, antipodal | 33.00 | 7.83 | 3.79 | 1.28 | 17.09 | 0.25 | 2.76 |
| d=3, 256k, none (the model's pick) | 50.75 | 21.27 | 5.39 | 1.81 | 18.15 | 0.25 | 3.88 |
| d=3, 256k, antipodal | 53.40 | 21.25 | 5.84 | 1.84 | 20.31 | 0.25 | 3.89 |
Morton end to end: sort 0.62 (key and sort), gather 1.29, trace 2.14, scatter 1.01.

Treelets entered per ray: 1.10, 1.30, 1.70 at d = 1, 2, 3; passes up to 8, 9, 19.

## What is and is not shown
- Batch size: bigger is always better. Small batches pay many kernels with a barrier each (d=3 at 256k: 365 kernels), and even trace alone is then slower than natural order.
- Octants hurt: antipodal tiling is 7 to 17 percent slower than treelets alone at all rays, and within 1.5 percent of plain cyclic octants. The reverse sweep does nothing measurable here.
- Hardware queue headroom: if binning, sorting, gathering, write back and the count reads were all free, the best tiling would take 3.98 ms: 1.27 times faster than today's Morton end to end (5.06), but 1.9 times SLOWER than the Morton trace (2.14). A hardware queue cannot make this tiling beat a Morton sort that gets the same free support.
- Limits: one scene, one ray set, one GPU. Rays inside a treelet queue keep their input order (the key is the treelet only); sorting by treelet then Morton was not tried and could change the trace time. The binning walk is plain CUDA written once, not tuned. Passes are separate launches with a barrier; persistent queues might remove the small batch penalty but not the trace gap at full batch.

## The Joint DMD model against hardware
It picked d=3 at 256k (50.75 ms here, 4.9 times slower than natural) and ranked 128k to 256k above all rays; hardware wants all rays. It did get two things right: Morton beats every treelet schedule, and octant binning hurts at d = 3. Do not use it to pick batch size.

## Predictions scored
G1 held (0 wrong). G2 held (natural 10.26, Morton trace 2.14, Morton end to end 5.06). G3 held (3.98 against 2.14). G4 held (rule fails). G5 missed (best tiling does not beat natural end to end). G6 held (53 percent of the best tiling is not trace). G7 missed (antipodal is 17, 7, 12 percent slower than none at d = 1, 2, 3). G8 half: d=3 traces faster than d=2 (held), end to end it is slower (missed). G9 held.

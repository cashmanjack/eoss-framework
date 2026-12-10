# MortonOpt_1: attacking the data movement in the Morton pipeline (tethys, RTX 4090 GPU 1, 2026-12-09)

Workload unless said: 8,000,000 triangle soup, 7,574,432 random rays (F448 set), closest hit, light triangle kernel (one ray per lane, 16 warps per block). Times are CUDA event times, median of 3 processes of 5 launches. Every arm matches OptiX on every ray (0 wrong). Predictions: model/predictions_mortonopt_*.md. Code ttu/bench/MortonOpt_1/. Raw /dev/shm/mopt/raw.

## Task 1: indirect indexing (no gather, no scatter)
The sort writes 4 byte ray indices; each lane reads its index and then its ray from the application's own 32 byte ray array (the kernel's four 8 byte loads are aligned pairs of that layout). 15 bit origin Morton key.

| pipeline | total | key + sort | gather | trace | scatter |
|---|---|---|---|---|---|
| F688 pipeline, rerun in this session | 4.90 (5.07 in one of 3 processes) | 0.62 | 1.29 | 2.01 | 0.99 |
| indexed, hits written to hits[idx] | 3.51 | 0.61 | 0 | 2.90 | 0 |
| indexed, hits written in sorted order with idx | 2.99 | 0.58 | 0 | 2.41 | 0 |

- hits[idx]: 1.40 times faster than the F688 pipeline; sorted order output: 1.64 times.
- The random ray reads cost the trace 0.4 ms (2.41 against 2.01 for pre gathered rays), the random 16 byte hit writes another 0.5 ms (2.90 against 2.41).
- Natural order through an identity index: 10.29 ms (ind) and 10.29 (seq) against 10.26 without indirection. OptiX natural 10.74.
- The first kernel build faulted in stage 0: a wait placed directly after a load issued with a 1 cycle stall passes before the scoreboard is set, so the next instruction reads a garbage index. A stall 15 NOP between them fixes it.
- Predictions held: P1 to P5.

## Task 2: radix sort key width (30 bit origin Morton, CUB bits [30-W, 30); W 32 = [0, 32)), indexed
| W (bits) | radix passes (8 bit) | keygen | sort | trace, hits[idx] | total | trace, sorted output | total |
|---|---|---|---|---|---|---|---|
| 12 | 2 | 0.34 | 0.26 | 2.94 | 3.54 | 2.50 | 3.08 |
| 15 | 2 | 0.34 | 0.27 | 2.90 | 3.51 | 2.41 | 2.99 |
| 16 | 2 | 0.34 | 0.27 | 2.89 | 3.50 | 2.40 | 2.99 |
| 20 | 3 | 0.34 | 0.39 | 2.90 | 3.62 | 2.40 | 3.10 |
| 24 | 3 | 0.34 | 0.39 | 2.90 | 3.63 | 2.40 | 3.11 |
| 30 | 4 | 0.34 | 0.51 | 2.90 | 3.75 | 2.40 | 3.22 |
| 32 | 4 | 0.34 | 0.51 | 2.90 | 3.75 | 2.40 | 3.22 |
(keygen of the sorted output variant is 0.32.)

- Best: 16 bits (2 passes). Against the 15 bit key F688 already used, nothing is gained; against a full 30 bit key it saves 0.24 ms (6 to 7 percent).
- The trace stops improving at about 15 bits; 12 bits costs 1.5 percent (hits[idx]) or 4 percent (sorted output) of trace.
- Scored: Q1, Q3, Q4 held; Q2 missed (12 bits is less than 5 percent worse).

## Task 3: origin plus direction keys, indexed, soup (sort width = key width; mo:16 is the 3D reference)
b = origin bits per axis, k = octahedral bits per axis. "Below origin" = direction in the low bits of the key (origin major), "above origin" = direction in the high bits.

| key | bits | keygen | sort | hits[idx]: trace / total | sorted output: trace / total |
|---|---|---|---|---|---|
| 3D origin (mo:16) | 16 | 0.34 | 0.27 | 2.90 / 3.51 | 2.40 / 2.99 |
| octant below origin b=4 | 15 | 0.34 | 0.27 | 2.88 / 3.49 | 2.42 / 3.00 |
| octahedral k=2 below origin b=4 | 16 | 0.34 | 0.27 | 2.88 / 3.49 | 2.41 / 3.00 |
| octahedral k=4 below origin b=4 | 20 | 0.34 | 0.38 | 2.87 / 3.60 | 2.41 / 3.11 |
| octahedral k=4 below origin b=5 | 23 | 0.34 | 0.39 | 2.89 / 3.62 | 2.38 / 3.09 |
| octahedral k=3 below origin b=6 | 24 | 0.34 | 0.39 | 2.84 / 3.57 | 2.40 / 3.10 |
| octant above origin (b=3 to 7) | 12 to 24 | 0.33 | 0.26 to 0.39 | 5.32 to 5.39 / 5.95 to 6.05 | 4.07 to 4.17 / 4.69 to 4.78 |
| octahedral, direction major | 16 to 24 | 0.32 | 0.27 to 0.39 | 7.30 to 12.81 / 7.90 to 13.51 | 5.90 to 11.53 / 6.48 to 12.23 |
| octahedral, five way interleave | 16 to 24 | 0.33 | 0.27 to 0.39 | 3.89 to 4.37 / 4.51 to 5.09 | 2.71 to 4.29 / 3.41 to 4.97 |
(3 processes for the 3D, b=4 octant, k=2 and k=4 b=4/5 rows, mo:16 6; the other rows are single processes.)

- No origin plus direction key is faster than the 3D key by more than noise end to end (3.49 against 3.51; sorted output 3.00 against 2.99). The best trace gain is 2 percent and costs a third radix pass.
- Putting direction above the origin is far worse (2 to 4.5 times the trace).
- Scored: R1 to R4 held.

## Task 4: Rungholt, 5,730,048 depth 3 bounce rays in camera pixel order (F440 set), 6.7 M triangles, indexed kernels
Median of 3 processes; every arm exact (0 wrong, 0 ties). The 6D key is the best of task 3 on the soup (octahedral k=2 below origin b=4); it was not tuned for this scene.

| arm | keygen | sort | trace | total | against our natural |
|---|---|---|---|---|---|
| OptiX, natural order | | | | 0.87 | 0.66 |
| ours, natural, hits[idx] / sorted output | | | 1.33 / 1.32 | 1.33 / 1.32 | 1.00 |
| ours, 6D key, hits[idx] | 0.23 | 0.18 | 1.30 | 1.71 | 1.28x slower |
| ours, 6D key, sorted output | 0.22 | 0.18 | 1.21 | 1.62 | 1.22x slower |
| ours, 3D key, hits[idx] / sorted output | 0.23 / 0.22 | 0.18 | 1.27 / 1.20 | 1.69 / 1.61 | 1.27 / 1.22x slower |

- On coherent rays sorting loses: the trace gets only 2 to 9 percent faster and the key and sort cost 0.40 ms.
- OptiX in natural order is 1.5 times faster than our kernel in natural order here, so against OptiX the sorted pipeline is 1.9 to 2.0 times slower. Why our kernel is slower on this scene was not investigated.
- Scored: S1, S2, S3 held; S4 missed (the sorted trace is slightly faster than natural).

## What is left of the data movement (soup)
F688's pipeline spends 2.9 of its 4.9 to 5.06 ms outside the trace. The indexed sorted output pipeline takes 2.99 ms: 0.58 key and sort, 2.41 trace, against 2.01 ms for tracing already gathered rays. The remaining cost is the key and sort and 0.4 ms of random ray reads (plus 0.5 ms of random hit writes if hits must be in ray order). Origin bounds for the key are computed once on the host and not timed, as in F688. One GPU, two scenes.

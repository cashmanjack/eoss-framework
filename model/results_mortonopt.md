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

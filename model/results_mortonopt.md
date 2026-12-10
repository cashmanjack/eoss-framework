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

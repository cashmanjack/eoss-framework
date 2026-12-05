# Cost of instance levels (2026-12-04, tethys, RTX 4090 GPU 1). Predictions in predictions.md
OptiX only, one triangle, L instance levels of one instance each. ttu/bench/Inst_1, raw /dev/shm/inst, 3 processes, medians. Every lane's hit count and distance right in all 56 cases. Control: a ray that hits through 8 identity levels (128/128) misses through 8 rotated ones (0/128).
"any" = pipeline built for any traversable graph (same flags at every L). "narrow" = the flags a program would use: single GAS at L 0, single level instancing at L 1.
One warp = cycles for one trace of a 32 lane warp, traces run one after another. Saturated = cycles per ray per SM (2^21 threads, 16 traces each, 2.7 GHz).

| rays | flags | L0 | L1 | L2 | L3 | L4 | L8 |
|---|---|---|---|---|---|---|---|
| one warp, hit | any | 3251 | 3282 | 5528 | 7878 | 10008 | 18667 |
| one warp, miss | any | 2946 | 2857 | 5090 | 7230 | 9358 | 17897 |
| one warp, hit | narrow | 3251 | 2157 | | | | |
| one warp, miss | narrow | 2946 | 2002 | | | | |
| saturated, hit | any | 13.9 | 14.0 | 24.1 | 35.3 | 46.6 | 91.6 |
| saturated, miss | any | 9.6 | 8.7 | 18.5 | 30.1 | 41.6 | 87.1 |
| saturated, hit | narrow | 13.9 | 14.8 | | | | |
| saturated, miss | narrow | 9.7 | 8.5 | | | | |
Rotating transforms: within 0.2 percent of identity in every case (not repeated in the table).

- With any graph flags, level 1 costs nothing against no instance. Each level from 2 on adds 2,150 to 2,350 cycles at one warp and 10 to 11.5 cycles per ray per SM saturated.
- A one level scene is 1,100 cycles faster at one warp with the single level flag (2157 against 3282); at saturation the two are within 0.8 cycles.
- Tracing a GAS handle directly is NOT faster than tracing it through one instance (3251 against 2157 narrow). A bare GAS is therefore not a zero instance baseline (compare F5: OptiX adds an instance level of its own).
Predictions: I1 to I5 held. I did not predict the effect of the flags.

## Limits
One instance per level and one triangle, so no choice among instances and no box culling at any level. One launch pattern. Whether levels beyond one run in a software loop was not looked at in the code; the cost step is all that is measured.

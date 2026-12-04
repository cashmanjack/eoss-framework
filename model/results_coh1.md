# Results: L1 traffic against ray coherence (2026-12-04, triton, GPU 1). Predictions model/predictions_coh1.md. Driver ttu/bench/Coh_1/run.py (report)
No fault. Opaque soup of 200,000 triangles, one session per ray, 20 warps (640 rays) per SM, every ray checked against OptiX (all hit). Medians of 3. Raw notes/coh1 (private). L1 peak per SM: 3.88 sectors per cycle (F515, plain kernel).

| spread s | unit L1 sectors per ray | rays per kilocycle, one SM | unit sectors, % of one L1 peak (one SM / each SM of a sibling pair) | sibling pair, SMs | pair on two TPCs, SMs |
|---|---|---|---|---|---|
| 0 (identical) | 0.4 | 39.0 | 0.4 / 0.2 | 1.37 (1.32 to 1.44) | 1.99 |
| 0.003 | 1.1 | 39.8 | 1.2 / 0.5 | 1.06 | 1.95 |
| 0.02 | 2.8 | 28.4 | 2.1 / 0.9 | 1.01 | 2.13 |
| 0.1 | 27 | 10.7 | 8.2 / 2.5 | 0.62 | 2.04 |
| 0.4 | 78 | 6.9 | 15 / 6.0 | 0.84 | 2.23 |
| 1 (independent random) | 98 | 7.1 | 18 / 6.8 | 0.73 | 1.84 |

## Answer
Yes, L1 data bandwidth stays far from the limit where sibling pairs are capped: at most 18 percent of one L1's peak for one SM, and about 14 percent for both SMs of a pair together, with random rays. For divergent rays the pair is not merely capped at one SM, it is slower than one SM alone (0.62 to 0.84). Cause not examined.

## Limits
- Each warp runs ONE session, so a rate is a burst of 640 rays per SM, set by the slowest warps; it is not a long run throughput. Two TPC pairs above 2 (up to 2.35) show the size of that error.
- The busiest L1 totals of the report include our own loads and stores outside the traced span and are not usable here (they exceed 100 percent at s = 0); only the unit's share (all minus load/store and texture pipes) is quoted. Bank reads cannot be split by pipe.
- A narrow private path from the unit to L1 would not show in these counters (as in F515).
- Both SMs of a pair trace the same set of rays (in a different warp order). One scene, one ray generator.

## Predictions
C1, C2, C5 held. C3 MISSED at both ends (1.37 at s = 0; 0.73, not above 1.3, at s = 1). C4 missed narrowly (three levels above 2.05).

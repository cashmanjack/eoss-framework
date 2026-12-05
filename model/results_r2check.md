# R2 as the blind tool measures it (2026-12-05, triton, RTX 6000 Ada, driver 580.196.11, GPU 1)

`blind_primary.py r2check`: ncu sum of GPU time of all optixLaunch kernels, exact builds, K 16, 3 runs each, all at full clock. Predictions: predictions_r2check.md.

| input | original, ms | register heap, ms | ratio | wall clock ratio of F565 |
|---|---|---|---|---|
| uniform, 262,144 points = queries, r0 0.0125, 3 launches | 12.95 | 3.66 | **3.54** | 3.57 |
| Porto, 1,000,000 points, 65,536 queries, r0 4.29e-6, 11 launches | 13.52 | 9.52 | **1.42** | 1.28 |

- Uniform reproduces 3.57 (1 percent lower).
- **Porto does not reproduce 1.28: the tool gives 1.42, 11 percent higher.** The wall clock search launch ratios of the same two programs in today's other sessions are 1.35 (F568 session 1), 1.42 and 1.29 (F570),
  1.36 and 1.41 (F571). So the Porto ratio moves between 1.28 and 1.42 from process to process (mostly the register heap program, 9.6 or 10.1 ms), and F565's 1.28 was at the low end. Why is not measured.
- R-1 HELD. R-2 HELD (1.42 inside 1.22 to 1.45).
- Not tested: the calibrate, predict and score steps of the edited tool (no new dry run), and the tool on the RTX 4090. The blind rule measures R2 with queries = points; Porto here used the first 65,536 points.

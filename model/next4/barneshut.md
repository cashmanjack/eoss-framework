# RT-BarnesHut: global arrays sized to the input (2026-12-04, tethys, RTX 4090). Predictions in predictions.md
Two copies built alike (ttu/bench/BH_size): base = unchanged plus a force dump behind an environment variable; sized = base plus the four arrays grown to the input size. Stock binary run beside them. 7 timed runs each, interleaved, medians, whole process, all at full clock.
| whole process, s | stock | base | sized |
|---|---|---|---|
| 100,000 bodies | 2.770 | 2.766 | 0.805 |
| 1,000,000 bodies | 4.472 | 4.491 | 2.545 |
- Saved 1.96 s at both sizes (3.4 times and 1.8 times faster whole process).
- Forces bit identical to the unchanged build for every body, both sizes, two runs each (all finite and nonzero).
- The force timer is unchanged (0.0075 to 0.008 s and 0.052 s).
- The saving is more than the 1.6 s of filling (F624): the unchanged program also uploads one of the arrays to the GPU at 100,000,000 entries (by source reading; the shares were not timed separately).
Predictions: B1 held, B2 held.

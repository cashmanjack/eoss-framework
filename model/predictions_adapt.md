# Predictions: full exactness, a per launch kernel choice, and a comparison with RTNN under its query order (2026-12-04, before any count, build or run of these)

## Inputs
- uniform: 262,144 points = queries (seed 12), r 0.021, as in results_quad.md.
- Porto: 1M points scaled into the unit cube, r = 3e-5 degrees (scaled), queries = first 65,536 points.
- Gowalla and Glove 3D: arkRc_gowalla.csv and arkRc_glove3d.csv (the corrected comma files), scaled the same way ((p - min) / largest extent, float32), queries = first 65,536 points in file order.
  Radius rule, fixed here: the radius at which the mean number of points within r (self included) of 4,096 queries (every 16th of the 65,536) is 15 (Porto's level), found by bisection.

## Selection rule (fixed here)
Take 1,024 queries evenly spaced over the launch's queries. For each, count the points within r (CPU grid). S = (99th percentile of the counts) / max(median, 1).
**S >= 3: step 2 build (four candidates per iteration). S < 3: step 1 build.**
The threshold 3 is the one F611 fixed for density spread (there on the Kth neighbour distance); it is not tuned on these runs. Uniform and Porto were already
measured (F546, F547), so the rule is not blind on them; Gowalla and Glove 3D are the test. Chosen once per (point set, query set, radius).

## Predictions
- A1: S below 3 on uniform; above 3 on Porto, Gowalla and Glove 3D.
- A2: step 2 against step 1 on Gowalla and Glove 3D: 5 to 25 percent faster in file order.
- A3: the rule picks the faster build on every input and both query orders.
- A4: all neighbours (not only the first 64) match OptiX on every query of every input.
- A5: our queries in RTNN's sorted order: uniform at least 25 percent faster than file order (its file order is random); Porto within 10 percent; Gowalla and Glove 3D 0 to 40 percent faster.
- A6: with RTNN's order on both sides and no neighbor cap on either, our chosen build's launch is at least 1.2 times faster than RTNN's on all four inputs.
- A7: RTNN without a cap (K at least the largest neighbor count) is 1.0 to 2 times slower than RTNN at K 50 on the clustered inputs, within 10 percent on uniform.

## Method
- Exactness uses builds that differ only in the cap and the out record size (--cap); timing uses the 64 cap builds.
- RTNN's order: the launch order RTNN itself used, read from its query dump (RTNN_DUMP), with default sorting (-qs 1 -ps 1), -p 0 -s 0. The sort time is in neither launch time.
- RTNN time = its launch event. Both K 50 and K >= largest count are reported.
- GPU 1; stage 0 through the gate before every stage 1 build; stop at the first fault or hang.

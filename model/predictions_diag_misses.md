# Predictions: why model v1 misses on real data (2026-12-03, tethys; offline analysis plus OptiX recorder runs, no TTU code)

Written and committed before any new count, lane histogram or Mochi analysis of this task.

## What was already known when this was written (so nothing here is blind on times)
- Measured RT times of all 24 cells (model/priorworks/results_fair_table.md, triton) and model v1's misses on them (F250, F259: 0 and 1 of 24 within 2x).
- F116 and F125 (radius mode counts), F220 (radius mode recorder over replay 0.95 to 1.01), F231 and F246 (lane histograms, radius mode and other programs), F166 and F168 to F173 (Mochi).
- Source read today: the fair table runs RTNN with `-sm knn`. Its knn intersection program never reports a hit, so a ray does not end early. Model v1 applies the radius mode rule Ce = K (C + 1) / (S + 1) (F116).

## Setup
- Scope: the RTNN search launch of the 24 cells (v1 predicts no other method of that table) and Mochi.
- Counts: RTNN knn mode, same radii (F245 r99), same launch order (`-p 0 -s 0`, file order), RTX 4090 (tethys). Times: the triton RTX 6000 Ada search times of F245 (median of 3). Counts are assumed not to depend on the chip.
- C = points in the query's Chebyshev ball of radius r (self included), S = Euclidean ball.
- Warp = 32 consecutive launch indices. Occupancy = mean active lanes per intersection callback over 32.

## Predictions
- P1 counts: recorder mean calls per query over replay mean C is in [1.00, 1.15] in at least 20 of 24 cells. Recorder over v1's mean q is at least 3 in at least 18 of 24.
- P2 slowest warp: sum over warps of 32 x warp max over sum of calls is at most 3 in at least 18 of 24. The global chain term (largest q x 575 cycles) binds in at most 2 cells. Replacing mean calls by the warp maximum (one fitted constant each) lowers the leave one dataset out mean |ln error| by less than 0.15, so the slowest warp does not explain the misses.
- P3 occupancy: below 0.75 in at least 16 of 24 cells (v1 has no occupancy term; its 4.9 cycles per candidate were fitted on launches of candidate lane efficiency about 0.78, F125).
- P4 revised model v2a (v1 with only the early stop rule removed: q = 1.10 C + 1, nothing fitted): mean |ln(pred / measured)| at most 1.0 over 24 cells (v1: about 4), at least 10 of 24 within 2x, Pearson r of ln pred against ln measured at least 0.85.
- P5 v2 with the per candidate cost fitted leave one dataset out: at least 16 of 24 within 2x, mean |ln error| at most 0.6.
- M1 Mochi counts: already explained (F166, replay with true leaf counts within 3 percent); the stored recorder data will reproduce that, no new prediction.
- M2 Mochi slowest warp: sum of warp max x 32 over sum of calls is at most 2 in frames 0 and 9; using warp maxima in place of means leaves the model at least 1.5x below the measured span in frames 0 to 4 and 9.
- M3 Mochi occupancy: mean lanes per callback below 16 of 32 in frame 0; scaling the callback part by 1 / occupancy does not close the gap either.

## Decision rules (set now)
- A term "explains the misses" only if it lowers the leave one dataset out mean |ln error| by at least 0.15 over the model without it.
- The frozen model v1 and its files are not edited. v2 is a proposal in new files. Its expected error per cell is the leave one dataset out prediction (v2a, which fits nothing, is reported as is). v2 is developed on known times and is not blind.

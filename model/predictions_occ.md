# Predictions: warp fullness in the rehosted search's distance test (2026-12-04, triton, GPU 1, written before any of these measurements)
Known going in: F544's fix 3 kernel; F503 saw 20 of 32 lanes active per session; lane efficiency 0.64 to 0.68 (sessions) on uniform sets. Design study only, nothing is implemented.
Inputs, 65,536 queries each: uniform (the C3 points, r 0.03) in file order and Morton order; Porto 1M (normalised to the unit cube by one scale, radius 3e-5 degrees, about 15 neighbours per query) with the first 65,536 points as queries, in trajectory order and Morton order.
O1 Mean lanes active per iteration of the distance test, of 32: uniform file order 6 to 12; uniform Morton 8 to 16; Porto trajectory 6 to 16. (50 percent)
O2 Porto is less full than uniform in the same kind of order, because candidate runs vary more. (55 percent)
O3 The test takes 20 to 40 percent of launch time (launch time of the same kernel with the test removed; same sessions). (60 percent)
O4 The most that full warps could save (test share times one minus fullness) is 10 to 30 percent of launch time. (55 percent)
O5 The proposed design's expected net gain, after its overhead, is under 15 percent on every input. (70 percent)

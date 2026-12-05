# kNN rehost: four candidates per lane per inner iteration (2026-12-05, triton, written before the code)

Change (our search kernel only; traversal group unchanged): each inner iteration loads up to 4 consecutive point table entries (each load guarded by its own validity predicate), computes the 4 distances, then
does the 4 heap inserts one after another, in the same order as now. Inputs, K 16, GPU 1 and measure as F568: median of 10 warm end to end searches; base and 4 wide built from the same host binary, run back to back.

Reasoning: the inserts stay serial, and a warp now issues all 4 insert blocks whenever its longest run needs one more iteration, so it issues no fewer insert instructions than before; only the point loads
overlap. Mean candidates per lane run are about 1 to 2.

- H1: heaps equal to the base word for word on the hit and miss inputs; 0 wrong against CPU on both inputs.
- H2: uniform search launches, 4 wide over base: 0.95 to 1.40 (slower or no better).
- H3: Porto search launches, 4 wide over base: 0.85 to 1.20.
- H4: end to end total changes by less than 1 ms on both inputs.

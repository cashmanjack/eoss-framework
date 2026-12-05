# Predictions: blind tool revision 2.11 and the RTNN stub (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before any code change or run)

## Task 1 (tools)
- T1: with float32 coordinates the primary tool's K 50 radius on Porto 1M equals the committed v2 radius to 9 digits; u100000 radius is unchanged within 1e-7 relative.
- T2: preflight passes on both dry run sets, and on the Porto set takes under 5 minutes. A space separated copy with one bad line is refused before any GPU work.
- T3: a merge before push works when origin/main is ahead by an unrelated commit.

## Task 2 (stub about 6 times slower than the real build on Porto)
Reading of the source, not yet tested: the real radius program ends a ray after K = 50 neighbors; the stub returns before it counts, so its rays visit every point in their box (calibration file: 30,427 box points per sampled query against 62 called).
- S1: a real build with the termination removed takes at least as long as the stub (ratio stub over it between 0.7 and 1.0) on the Porto sample.
- S2: that build takes 4 to 10 times the clean real build.
- S3: with the pair (termination removed, stub) the callback cost on Porto is positive, between 0.3 and 30 cycles per box candidate.
- S4: on u100000 (192 box points, 92 called) the pair also gives a positive cost, or one inside the run to run spread; I expect positive.

# Predictions: the Arkade row's missing cost, and RTNN v1-S on Porto (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before any run of this task)

Not blind: both inputs were measured before. Read first: the probe build is the float build (flags FLOATVAR=2; that source branch has no double precision), so F151's double precision cost is not in it.
CPU counts (Porto 1M, the 10,000 query protocol, R 0.0078125): heaviest warp 161, largest lane box count 167,124; all 313 warps have a lane above half of that. The B term (138.98 ms) is 1.1 x 167,124 x 21,000 x 0.09 / 2.5 GHz.
100,000 uniform: largest lane 163, B 0.136 ms, A 0.301 ms, measured 0.80 ms.

Hypotheses (from F220 and F602): on Porto the launch is the latency chain of one warp, and B has two wrong factors (one warp call per candidate; 0.09, a throughput ratio, used as a per call latency ratio).
On uniform the launch is a fixed floor that neither A nor B has.

- A1: Porto, a launch of only warp 161's 32 queries takes at least 0.85 of the 10,000 query launch (560 ms).
- A2: that warp's probe: f0_calls over its largest lane box count is 1.7 to 2.5.
- A3: its launch time x 2.5 GHz over f0_calls is 3,000 to 5,000 cycles per warp call (B assumes 1,890). So measured over B (about 4.0) = (A2 / 1.1) x (A3 / 1,890).
- U1: 100,000 uniform: launches of the first 32, 1,000 and 10,000 protocol queries take 0.65 to 0.9 ms each, the largest under 1.3 times the smallest.
- R1: RTNN K 50 Porto (clean build, radius mode): a launch of 3,200 random queries takes 2 to 8 ms, although v1's form gives about 0.25 ms (its chain term). The 1M query launch was 15.8 ms.

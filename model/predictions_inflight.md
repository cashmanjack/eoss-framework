# Predictions: in flight RT concurrency, warp sweep (F727), written 2026-12-09 before any run

GPU: RTX 6000 Ada GPU 1 (triton). Workload: scene par:64:s (64 triangles, a +z ray enters boxes and hits nothing), one identical miss ray per lane, 32 lanes per warp.
Warps per SM W = 1, 2, 4, 6, 8, 12, 16, 24, 32 on (a) one SM, (b) two sibling SMs of one TPC (same W each), control (c) two SMs of different TPCs.
Two instruments. One shot: all warps released by a barrier, one query per lane, per warp clocks (build --clock --sync --smfilter, up to 32 warps).
Steady state: persistent loop kernel that stores nothing per ray (build --coal --hoist --sumonly, 96 registers, so at most 21 warps; run W up to 16 and 20).

1. BVH: GAS size 8 to 20 KB, in L1.
2. One warp alone: 4,000 to 9,000 cycles per query.
3. Throughput of one SM stops rising (within 10 percent of the maximum) at W = 4 to 8 warps (128 to 256 rays).
4. Two siblings deliver 1.0 to 1.15 times one SM at saturation (one unit per TPC, long queries, F50, F105); their knee is at about half the W per SM.
5. Two SMs in different TPCs deliver 1.9 to 2.0 times one SM.
6. Rays in service at saturation (saturated rate times one warp unloaded latency): 100 to 300 per TPC (F90 measured about 160 on a short query).
7. Beyond the knee latency grows linearly with W; steady state latency equals W x 32 / throughput by construction (derived, not independent).
8. All results exact against OptiX; no fault.

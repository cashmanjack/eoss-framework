# Predictions: L1 traffic against ray coherence (2026-12-04, triton, GPU 1, written before these runs)
Known going in: F515 identical miss rays, under 8 unit sectors per ray, sibling pair about 1.0 SM; F95 about 82 L1 sectors per ray for random rays.
Driver ttu/bench/Coh_1/run.py. Opaque soup of 200,000 triangles, one session per ray, 20 warps (640 rays) per SM, spread s = 0, 0.003, 0.02, 0.1, 0.4, 1 (0 identical, 1 independent random). One SM, sibling pair, pair on two TPCs. Every ray checked against OptiX. L1 peak per SM from F515 (plain kernel, 3.9 sectors per cycle).
C1 Unit sectors per ray rise with spread: under 10 at s = 0, over 40 at s = 1. (75 percent)
C2 The unit's own sector rate stays under 30 percent of one L1's peak at every level and placement. (70 percent)
C3 Sibling pair aggregate: 0.9 to 1.2 SMs at s = 0; rises with spread, above 1.3 SMs at s = 1 (random rays wait on memory, so one unit is less of the limit). (55 percent)
C4 Pair on two TPCs: 1.7 to 2.05 SMs at every level. (70 percent)
C5 Rays per cycle per SM fall by at least 3 times from s = 0 to s = 1. (65 percent)

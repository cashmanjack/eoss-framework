# Predictions: per node and per triangle costs with random rays (2026-12-04, triton, GPU 1, written before these runs)
Known going in (identical rays, F530 to F532): one warp 40.5 (L1) / 301 (L2) / 636 (DRAM) cycles per node, 50.8 per triangle; saturated 0.56 cycles per ray per SM per node and per triangle.
Driver ttu/bench/Cost_3/run.py. (a) the same chains and one node triangle scenes, every lane a different ray visiting the same nodes. (b) 100,000 tiny triangle soup, independent random rays that miss everything: one ray at a time, latency fitted to the nodes and leaf slots that ray enters (counted from the dumped tree); and 32 warps of different rays.
V1 Chains, different rays: per node within 10 percent of identical rays in all three states. (75 percent)
V2 Chains and one node triangle scenes at 32 warps: 0.5 to 0.65 cycles per ray per SM per node and per triangle (the unit does not share work between lanes with identical rays). (60 percent)
V3 One node triangles, one warp: 45 to 57 cycles per triangle. (70 percent)
V4 Soup, one ray, L1 cold: latency linear in entered nodes and leaf slots, R2 at least 0.8; per node coefficient 200 to 450. (45 percent)
V5 Soup, warm (second session): per node 30 to 80. (45 percent)
V6 Soup at 32 warps: more than 1 cycle per node entered per ray per SM (memory, not the unit, limits). (60 percent)

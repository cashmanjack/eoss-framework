# Predictions: BITTU sampled warp timing (2026-12-03, triton GPU 1, written before any GPU run)

Method (bittu/sample/clone.py): one warp of a block branches at kernel start into a clone of the kernel with clock probes (kept in registers, stored once before EXIT);
every other warp takes one not taken branch and runs the base code. TTU group unchanged. check_seq rules S1 to S14 pass on all builds; 12 tampered builds rejected.

Truth: the uninstrumented kernel's own clock = the harness --clock build (every warp reads clocks right before TTUOPEN and right after the wait), same scene, same warp, median of launches 2 to 11.
Setup: setup3 --remap --sync, 64 registers, one block (so one SM) of 1, 4, 16, 32 warps, sampled warp 0 and the last warp, depth 1, 2, 3 hit rays; miss scene par:1024:s for the variant rule.
Note: on the single group the sampled probes are the same two CS2R as the truth's, so this tests whether one warp inside an otherwise unprobed block times like the same warp in the clocked kernel.

Gate (kill rule): at 16 warps, sampled cycles / truth cycles of the same warp within 0.95 to 1.05 in all 6 cases (3 depths x warp 0 and warp 15). If any case fails: stop, report why;
32 warps and the rehosted RTNN search are then not run. Reported beside it, not part of the gate: sampled cycles / median over all truth warps (is one warp representative), and the miss scene.

Predictions
1. Stage 0 and stage 1: no fault, no hang; results (hit, t, u, v, prim) of every warp equal the base in every build, hit and miss (98 percent).
2. 1 warp: sampled / truth within 2 percent at all three depths (85 percent).
3. 4 warps: all 6 cases within 5 percent (65 percent).
4. 16 warps: all 6 cases within 5 percent, the gate passes (45 percent). The risk: the sampled warp is on another code path, so its arrival order at the unit may move.
5. 16 warps: sampled over the median truth warp within 5 percent in all 6 cases (35 percent).
6. 32 warps (if run): all 6 same warp cases within 5 percent (40 percent).
7. Truth against itself (two runs of the clock build, same warp) within 2 percent at 16 warps (75 percent).
8. Launch time of the sampled build within 3 percent of the plain build at 16 warps (75 percent).
9. Rehosted RTNN search (if reached; C1 input, sampled warps' session cycles against the same warps of the full clock build, 16 warps per SM): within 5 percent (55 percent).

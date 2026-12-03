# Results: per test costs (2026-12-03, triton, GPU 1, RTX 6000 Ada). Predictions model/predictions_cost1.md, committed first. Runner ttu/bench/Cost_1/run.py (`fit notes/cost1` reproduces)
One session per ray, no hit, every lane the same ray, one SM; 30 launches, first dropped. Chains: all leaf boxes missed (OptiX's own traversal of each edited tree made no intersection call). No fault.

## Box tests: chains of M = 4, 8, 16 nodes with N = 1 to 12 used slots
| | N = 1 | N = 12 | per extra used slot |
|---|---|---|---|
| latency per node (cycles, 1 warp) | 301.4 | 301.6 | -0.01 (all N within 301.4 to 302.6) |
| rate per node (cycles per ray per SM, 32 warps) | 0.57 | 0.56 | 0.000 |
Intercepts 934 to 947 (latency; F67's 934) and 7.1 to 7.2 (rate).
**A box test has no measurable cost of its own, 1 to 12 children.** The cost is per node visited. What this cannot tell apart: all 12 slots always tested (empty ones too), or tested in parallel with room to spare. So there is no "per box test cost" to fit; the unit of cost is the node. No step in groups of three on missed children (F67 saw that for children that are then entered).

## Triangles: OptiX built par:N:s
- One node, 12 leaf slots, 12 to 59 triangles (40 scenes, only the triangle count varies): **50.8 cycles per triangle latency** (F67: 52), **0.56 cycles per triangle rate** (F194 on the 4090: 0.67).
- All 57 scenes with an exact triangle to leaf count:
  latency 1056 + 127 per node + 126 per leaf slot + 54.6 per triangle (largest residual 11 percent); measured / F67 median 1.02 (0.93 to 1.13).
  rate 4.3 + 3.9 per node + 0.14 per leaf slot + 0.55 per triangle (largest residual 9 percent); measured / F194 median 0.97 (0.92 to 1.29).
- The node coefficient of this scene fit (127 latency, 3.9 rate) does NOT agree with the chain slope (302, 0.56). Node count barely varies and moves with slot count in these scenes, so I trust the chains for the node cost; the disagreement is not resolved.

## Predictions
P1 held (302, lower edge). P2 held (no rise). P3: per node MISSED (0.56, predicted 1 to 2.5), per child held. P4 held. P5 held (0.56, lower edge). P6 held.

## Limits
Identical lanes only (distinct rays cost 4.5 to 5.9 times more, F197). Box tests measured on missed LEAF slots of custom primitive nodes, never on internal slots that miss, and never on hit children. Chains have no stack. Triangle count per leaf assigned by box containment. Rates are for one SM's unit.

**Correction (2026-12-03, model/results_cost2.md):** the chain latency of 302 per node is with L1 cold (one session per launch), NOT with nodes held in node state; warm it is 40.5. The node coefficient of the triangle scene fit (127) has a standard error of 133 and is not a measurement.

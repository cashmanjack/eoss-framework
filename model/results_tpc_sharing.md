# TPC sharing study: results (triton GPU 1, RTX 6000 Ada, driver 580.196.11, 2026-12-02)

Predictions and rules: model/predictions_tpc_sharing.md (each section committed before its test). Own encoder TTU group in every TTU build, check_seq passed on every build, stage 0 first, hit ray and miss ray comparison against the plain own encoder build for each variant. No fault, no hang, no wrong result. Raw files notes/tpcshare/ (private).

| Test | Question | Result | Rule |
|---|---|---|---|
| T1 | Are TPC siblings filled first? | No. 320 launches of 1 to 16 blocks: no two blocks ever shared a TPC; block b on SM 2b | spreads over TPCs first |
| T2 | Shared engine or memory path, 20 warps, 17 KB BVH | sibling pairs 1.15 and 1.04 times one SM; other TPC pairs 1.99 and 2.01 | per TPC limit met |
| T2 | same, 1 warp | sibling 1.89 and 1.91; other TPC 2.00 and 2.01 | little contention |
| T3a | Does SM 0 save after SM 1 warmed the BVH? (17 / 68 / 263 KB) | saved 0.64 / 0.62 / 0.28; other TPC 0.00; second copy 0.00 | saves |
| T3b | One shared BVH against two copies, concurrent | two over shared 0.98 to 1.01 for siblings (68 KB, 516 KB, 1 MB; 1 and 4 warps). Sibling slowdown itself 1.07 at 1 warp, 1.55 to 1.60 at 4 warps; other TPC 1.01 | no difference shown |
| T4 | RT on the sibling against L1 latency, L1 heavy and DRAM victims | victim chunk time 0.997 to 1.000 and probe hit fraction 1.00 (0.999 once) in every case, RT on sibling or other TPC | no effect shown |
| T5 | TTUCCTL | offline: none in dumped traversal code. GPU part not run | see proposal_ttucctl.md |
| T6 | Same against different GPC | span ratios 1.000 / 0.999 (17 KB), 1.000 / 1.000 (1 MB); warm saving 0.000 / 0.000 | no GPC effect shown |

T4 detail: the RT side (one block) was slowed by the DRAM victim: 1.25 (sibling) and 1.21 (other TPC) on the 68 KB BVH, 1.64 and 1.60 on the 4 MB BVH; the lat and l1 victims cost it at most 1.02. So what the DRAM stream costs RT here is mostly chip wide, not private to the TPC.

## Predictions that missed
T2 at 1 warp: one sibling pair gave 1.91 against a range up to 1.9. T4: the l1 victim was predicted to slow by 1.05 to 1.6 on the sibling; it did not slow at all.

## Limits
Identical rays everywhere (all 32 lanes the same ray, BVH walked in one order): nothing here says what divergent rays do. T4 uses one RT block against one victim block; Findings 92 to 101 and 229 to 262 (many SMs, random rays, memory heavy compute) found large interference and are not contradicted. The T4 hit fraction is a latency proxy from individually timed probe loads, not a counter; for the dram victim the probe reads its own small ring, not the stream. T2 cannot tell the traversal unit from the TPC's L1s that feed it. T2's second half (triangles beside custom primitives) was not run: it needs a looping custom primitive kernel that can be pinned to an SM.

## Harness mistakes found on the way (no GPU fault)
The first victim probe used a volatile load, which never hits L1; chunks then exceeded the RT window and the analysis stopped. The variant comparison flagged register 92, which holds the harness input pointer; verified from the raw files and masked.

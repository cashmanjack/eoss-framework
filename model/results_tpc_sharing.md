# TPC sharing study: results (triton GPU 1, RTX 6000 Ada, driver 580.196.11, 2026-12-02)

Predictions and rules: model/predictions_tpc_sharing.md (each section committed before its test). Own encoder TTU group in every TTU build, check_seq passed on every build, stage 0 first, hit ray and miss ray comparison against the plain own encoder build for each variant. No fault, no hang, no wrong result. Raw files notes/tpcshare/ (private).

| Test | Question | Result | Rule |
|---|---|---|---|
| T1 | Are TPC siblings filled first? | No. 320 launches of 1 to 16 blocks: no two blocks ever shared a TPC; block b on SM 2b | spreads over TPCs first |
| T2 | Shared engine or memory path, 20 warps, 17 KB BVH | sibling pairs 1.15 and 1.04 times one SM; other TPC pairs 1.99 and 2.01 | per TPC limit met |
| T2 | same, 1 warp | sibling 1.89 and 1.91; other TPC 2.00 and 2.01 | little contention |
| T3a | Does SM 0 save after SM 1 warmed the BVH? (17 / 68 / 263 KB) | saved 0.64 / 0.62 / 0.28; other TPC 0.00; second copy 0.00 | saves |
| T3b | One shared BVH against two copies, concurrent | two over shared 0.98 to 1.01 for siblings (68 KB, 516 KB, 1 MB; 1 and 4 warps). Sibling slowdown itself 1.07 at 1 warp, 1.55 to 1.60 at 4 warps; other TPC 1.01 | no difference shown |
| T4 | RT on the sibling against L1 latency, L1 heavy and DRAM victims | victim chunk time 0.996 to 1.000 in every case; probe L1 hit fraction: see the correction below | no time effect shown |
| T5 | TTUCCTL on the sibling | offline: none in dumped traversal code. On the sibling it slows the victim and empties its L1, on another TPC it does nothing (table below) | affects non RT work |
| T6 | Same against different GPC | span ratios 1.000 / 0.999 (17 KB), 1.000 / 1.000 (1 MB); warm saving 0.000 / 0.000 | no GPC effect shown |

T4 detail: the RT side (one block) was slowed by the DRAM victim: 1.25 (sibling) and 1.21 (other TPC) on the 68 KB BVH, 1.64 and 1.60 on the 4 MB BVH; the lat and l1 victims cost it at most 1.02. So what the DRAM stream costs RT here is mostly chip wide, not private to the TPC.

## Predictions that missed
T2 at 1 warp: one sibling pair gave 1.91 against a range up to 1.9. T4: the l1 victim was predicted to slow by 1.05 to 1.6 on the sibling; it did not slow at all.

## Limits
Identical rays everywhere (all 32 lanes the same ray, BVH walked in one order): nothing here says what divergent rays do. T4 uses one RT block against one victim block; Findings 92 to 101 and 229 to 262 (many SMs, random rays, memory heavy compute) found large interference and are not contradicted. The hit fraction is a latency proxy from individually timed probe loads of a small ring, not a counter, and says nothing about the dram stream itself. T2 cannot tell the traversal unit from the TPC's L1s that feed it. T2's second half (triangles beside custom primitives) was not run: it needs a looping custom primitive kernel that can be pinned to an SM.

## Harness mistakes found on the way (no GPU fault)
The first victim probe used a volatile load, which never hits L1; chunks then exceeded the RT window and the analysis stopped. The variant comparison flagged register 92, which holds the harness input pointer; verified from the raw files and masked.

## Correction: the first T4 hit fractions (F512)
The probe did not wait for its load, so the l1 and dram hit fractions first reported (1.00) measured nothing; lat timed the previous load of its chain. Fixed, T4 run again (same predictions). Times are unchanged. Probe hit fraction, alone to with RT: lat 1.000 to 1.000 (0.999 once); l1, 68 KB BVH: 0.999 to 0.925 (sibling) and 0.959 (other TPC); l1, 4 MB: 0.999 to 0.987 and 0.995; dram: 0.000 both alone and with RT (the stream evicts the probe ring). By the rule's letter the l1 hit rate is affected at 68 KB on the sibling (drop 0.074), but another TPC drops 0.04 too and the drop shrinks with the longer window, so part of it is not the sibling (a launch effect is possible, not tested). The prediction (at least 0.9) held.

## T5: TTUCCTL.IVALL repeated on SM 1 (sibling) or SM 2 (other TPC), victim on SM 0 (Jack's scoped approval)
One warp, no TTU session, counted loop. Stage 0 (NOP in place of TTUCCTL) first for every pair, then one launch per pair and SM, then the rates; 3 repetitions. No fault, no hang; the session build gave the same hit and miss results after every rate. Chunk time = mean inside the loop window over mean before it.

| Measured period | SM | lat time | lat L1 hit | l1 time | l1 L1 hit |
|---|---|---|---|---|---|
| alone (no loop) | 0 | 1 | 0.9999 | 1 | 0.9994 |
| 130 us | 1 (sibling) | 1.11 | 0.97 | 1.11 | 0.81 |
| 130 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 16 us | 1 | 3.92 | 0.05 | 1.62 | 0.00 |
| 16 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1.0 us | 1 | 4.09 | 0.00 | 2.86 | 0.00 |
| 1.0 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 34 ns (back to back) | 1 | 4.10 | 0.00 | 4.39 | 0.00 |
| 34 ns | 2 | 1.00 | 1.00 | 1.00 | 1.00 |

Stage 0 on either SM at every period: time 1.000 to 1.002, hit at least 0.996. Rule met (sibling at least 1.10 or hit drop at least 0.05, control within 1.05 and 0.02); the low confidence prediction held.
Single TTUCCTL: ran, no fault; its effect cannot be separated, because the launch of the kernel itself lowers the probe hit fraction in the chunks around it, with and without TTUCCTL (stage 0: 0.00 to 0.74).
Limits: each victim's time includes the probe's own refills (a large share for the l1 victim at long periods); 34 ns is the loop period, not a measured cost of TTUCCTL; ordinary data only, store behaviour and other caches not tested; why another TPC is untouched is not examined beyond this.
The first run of the sequence used the broken probe (raw files kept). Its sibling and control pattern was the same; its ratios differ (3.5 and 5.2 for lat at 16 us and 1 us) because the chunk itself changed.

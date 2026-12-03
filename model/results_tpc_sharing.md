# TPC sharing study: results (triton GPU 1, RTX 6000 Ada, driver 580.196.11, 2026-12-02)

Sections F511, F512 (a correction), T7 and T8 are at the end. Predictions and rules: model/predictions_tpc_sharing.md (each section committed before its test). Own encoder TTU group in every TTU build, check_seq passed on every build, stage 0 first, hit ray and miss ray comparison against the plain own encoder build for each variant. No fault, no hang, no wrong result. Raw files notes/tpcshare/ (private).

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

## F511: TTUCCTL on one SM empties the L1 of its TPC sibling

**Claim.** A TTUCCTL.IVALL issued by one SM of a TPC invalidates ordinary (not ray tracing) data in the other SM's L1. A TTUCCTL on an SM of another TPC does not.

**Setup.** Victim: a plain CUDA block on SM 0, either lat (one thread, dependent loads in 16 KB) or l1 (256 threads re reading 32 KB). Aggressor: one warp repeating TTUCCTL with no TTU session, on SM 1 (sibling) or SM 2 (other TPC). Approved by Jack for this test only (CLAUDE.md). Stage 0 (NOP in place of TTUCCTL) first for every rate, then one launch, then 3 repetitions. No fault, no hang; a normal traversal gave the same hit and miss results after every rate.

**Result.** Chunk time relative to the same victim before the loop started, and probe L1 hit fraction.

| Measured period | SM | lat time | lat L1 hit | l1 time | l1 L1 hit |
|---|---|---|---|---|---|
| before the loop | 0 | 1 | 0.9999 | 1 | 0.9994 |
| 130 us | 1 (sibling) | 1.11 | 0.97 | 1.11 | 0.81 |
| 130 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 16 us | 1 | 3.92 | 0.05 | 1.62 | 0.00 |
| 16 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1.0 us | 1 | 4.09 | 0.00 | 2.86 | 0.00 |
| 1.0 us | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 34 ns (back to back) | 1 | 4.10 | 0.00 | 4.39 | 0.00 |
| 34 ns | 2 | 1.00 | 1.00 | 1.00 | 1.00 |

Stage 0 on either SM at every period: time 1.000 to 1.002, hit at least 0.996. The pre set rule (sibling at least 1.10 or hit drop at least 0.05, control within 1.05 and 0.02) is met.

**Limits.** A single TTUCCTL cannot be resolved: launching the kernel itself lowers the probe hit fraction around the launch, with and without TTUCCTL. Each victim's time includes the probe's own refills. 34 ns is the loop period, not the cost of a TTUCCTL. Loads only were tested (no stores, no other caches). Why another TPC is untouched was not examined.

## F512: correction, the first victim probe did not wait for its load

**What was wrong.** The probe read the clock, issued a load, and read the clock again without any instruction that waits for the loaded value (confirmed in the SASS). In lat the next load's address needs the value, so each sample measured the previous load: still meaningful. In l1 and dram nothing waited: every probe looked like a hit.

**What it invalidated.**
1. Finding 508's statement that the probe L1 hit fraction stayed about 1.00 for the L1 heavy and DRAM victims. Those numbers measured nothing. The corresponding cells in the first version of this file and in the first report of the study were wrong too.
2. The scoring of T4's hit fraction prediction for l1 against that data (rescored below: it held).
3. The first TTUCCTL run: its l1 hit fractions (1.0000 even back to back) measured nothing, and its lat time ratios (3.5 at 16 us, 5.2 at 1 us) are superseded by the rerun table above, because the chunk itself changed. Its sibling against control pattern was the same. Raw files are kept.

**What it did not invalidate.** Every chunk time ratio of T4 (rerun: unchanged, 0.996 to 1.000), tests T1, T2, T3 and T6 (no victim probe), the traversal hit and miss checks, and the findings of earlier studies (this victim kernel was new in this study).

**T4 hit fractions, corrected** (before the first RT launch to inside the launches): lat 1.000 to 1.000 (0.999 once). l1 with a 68 KB BVH: 0.999 to 0.925 (RT on the sibling) and 0.959 (RT on another TPC); with 4 MB: 0.987 and 0.995. dram: 0.000 both times (the stream evicts the probe ring). By the rule's letter the l1 hit rate is affected at 68 KB on the sibling (drop 0.074), but another TPC drops 0.04 too and the drop shrinks with the longer window, so only part of it is the sibling; a launch effect is possible and was not tested.

## T7: box heavy against triangle heavy work (F513)

Own encoder single sessions, identical miss rays, each SM its own tree. ring:N: node boxes hold the ray, leaf boxes do not (CPU replay: ring:1024 57 nodes, 13 leaf slots, 112 triangles; ring:2048 131 nodes, 0, 0). par:N:s: triangle heavy (par:128:s 7 nodes, 128 triangles; par:256:s 9, 256). Pairs chosen by the fixed calibration rule (closest solo spans at 20 warps). Aggregate = sum of solo over paired span, in units of one SM.

| Pair | Where | BB | TT | BT | TB |
|---|---|---|---|---|---|
| ring:1024 with par:128 | sibling | 0.90 | 1.02 | 0.94 | 1.05 |
| ring:1024 with par:128 | other TPC | 1.94 | 1.99 | 1.99 | 1.96 |
| ring:2048 with par:256 | sibling | 0.89 | 1.14 | 1.08 | 1.09 |
| ring:2048 with par:256 | other TPC | 1.97 | 1.98 | 2.02 | 1.95 |

Rule: no complementarity shown in either pair (mixed mean within 0.15 of the mean of BB and TT). Predictions missed: mixed 1.2 to 1.8, and BB 1.0 to 1.3 (two box heavy siblings deliver less than one SM; not explained). The first pair's box scene still tests 112 triangles, so the second pair is the cleaner one.

## T8: sibling aggregate against L1 size (F514)

ttu_one under four settings; L1 size from the plain chase with the same attributes. 20 warps, 3 repetitions.

| Scene | L1 | sibling | other TPC | warm saving (check) |
|---|---|---|---|---|
| par:256 (17 KB) | 16 / 48 / 80 / 112 KB | 1.10 / 1.12 / 1.04 / 1.04 | 1.98 to 2.01 | 0.64 at every size |
| par:1024 (68 KB) | 16 / 48 / 80 / 112 KB | 1.01 / 1.15 / 1.04 / 1.04 | 1.99 to 2.00 | 0.22 / 0.62 / 0.62 / 0.62 |
| ring:2048 | 16 / 48 / 80 / 112 KB | 1.03 / 1.03 / 0.89 / 0.90 | 1.95 to 2.01 | not measured |

Rule: no dependence of the sibling limit on L1 capacity shown (largest change 0.14). The settings did reach the traversal (68 KB warm saving falls at 16 KB, as predicted). Some sibling cells at 16 and 48 KB have timer overlap 0.77 to 0.80, at or just under the 0.8 used in T7. ring:2048 alone is 30 percent slower at 16 KB than at 80 KB.

## What T7 and T8 do and do not separate

Across work kind and L1 size, a sibling pair delivers about one SM. That is what one shared per TPC resource gives. **It does not tell the traversal engine from a shared L1 feed**: a single feed would also give no complementarity (box and triangle data both come through the L1s), and T8 varies L1 capacity, not L1 bandwidth. What is ruled out is narrower: box and triangle work running side by side at full rate on two siblings, and a limit that depends on how much L1 there is. A next step that could decide: count the traversal unit's L1 requests per ray with ncu (works for non admins on triton now) for these scenes and compare with the L1's peak rate.

## T9: L1 traffic of the traversal unit, counted with ncu (F515)

Same builds and miss rays as T7, 20 warps per SM (640 identical rays per SM), ttu_one under ncu. Stage 0 first; hit and miss checks clean under ncu, with and without replay; no fault. Traversal traffic = L1TEX total minus the load/store and texture pipes. Stage 0 (no TTU) leaves exactly zero.

Traversal sectors (32 B) per ray, and the sibling or other TPC aggregate of the same runs (units of one SM):

| Arm | ring:1024 with par:128: sectors per ray | aggregate | ring:2048 with par:256: sectors per ray | aggregate |
|---|---|---|---|---|
| solo B | 2.89 | 1 | 2.51 | 1 |
| solo T | 0.94 | 1 | 2.15 | 1 |
| sibling BB | 1.89 | 0.86 | 2.27 | 1.06 (0.91 to 1.07) |
| sibling TT | 0.79 | 1.02 | 2.16 | 1.03 |
| sibling BT, TB | 3.5, 3.1 | 1.03, 0.93 | 6.0, 7.5 | 1.10, 1.05 |
| other TPC BB | 2.89 | 2.00 | 2.54 | 2.02 |
| other TPC TT | 1.00 | 1.98 | 2.18 | 1.98 |
| other TPC BT, TB | 1.94, 1.81 | 2.00, 2.00 | 2.31, 2.31 | 1.99, 2.02 |

- **The traversal unit hardly touches L1 on these rays.** A pair's whole traversal traffic is 0.2 to 1.3 percent of what one L1 can deliver. A ray visits 7 to 131 nodes but costs under 8 sectors. F95 had seen the same for a one triangle BVH.
- **Requests per ray: the unit adds nothing to l1tex__t_requests** (total equals the load/store pipe exactly, in every arm). Its traffic shows in sectors and in tag line accesses (0.2 to 1.8 per ray) only. No metric names the unit. Bank reads have no pipe split, so the unit's share was not separated.
- **L1 load, by the rule.** U (busiest L1, our own loads and stores included, over the traced span): sibling arms 10 to 17 percent, solo and other TPC 17 to 30 percent. Nearly all of it is our harness (including blocks that leave without tracing). All sibling arms are below 50 percent: by the rule fixed beforehand, L1 throughput is unlikely to be what holds the pair to one SM.
- **Peaks.** Plain kernel: 3.9 sectors and 31 bank reads per cycle per L1. Requests use ncu's own peak (12 per cycle, not reached or checked by us). Our harness exceeds the plain kernel's tag access rate (about 115 percent of it), so that rate is not a peak; it did not enter U.
- **Sibling mixed pairs fetch more than other TPC mixed pairs** (1.6 to 3 times), so two different trees in one unit evict each other somewhere. The amounts stay tiny. Sibling BB does not fetch more than other TPC BB.

What this does and does not show. It rules out L1 data and tag throughput as the limit **for identical rays**, as long as L1TEX counts all of the unit's traffic through L1. It does not rule out a narrow path between the unit and the L1s that these counters never show as busy, or another shared stage (ray setup, result return). So "engine" here means the per TPC unit with whatever private path and storage it has. Nothing here speaks to divergent rays: F95 measured 82 L1 sectors per ray on random rays, and the feed could matter there.

Predictions: held for U below 50 percent and for no metric naming the unit. Missed: at least 1 sector per node visited (measured 20 to 100 times less); the same sectors per ray alone and paired (sibling BB pair 0 is 35 percent lower, mixed sibling pairs much higher); "highest U for BB". Not measured: the unit's L1 hit rate (I did not collect the load/store pipe's hit counter, so it cannot be subtracted) and the split between the two L1s of a TPC (the busiest L1 numbers are dominated by our own loads and stores).

Harness history, all before any traversal data and recorded as amendments: the first peak kernel was limited by instruction issue and its first rewrite had its loads hoisted out of the loop; request counters need 5 replay passes, so they were collected last, with ncu kernel replay (5 launches of the same checked kernel).

### Two explanations for box + box falling below one SM (not run)

Seen in F513 (0.89, 0.90) and here for pair 0 (0.86); pair 1 gave 1.06 here with a range from 0.91, so the size of the effect is not stable. Both explanations are guesses.

1. **Cost per requester.** The unit pays for moving between the two SMs' work, or splits a fixed buffer by SM, and long node only traversals feel it most. Test: box scene, warps per SM at 1, 2, 5, 10 on both siblings, against one SM with the same total (2, 4, 10, 20). Supports it: the pair is slower than one SM at equal total warps. Against: equal totals take equal time.
2. **Shared traversal stack or ray storage.** With two SMs resident each ray gets less of it, so deep traversals redo internal node steps; triangle lists need little of it. Test: box scenes with similar node counts but shallow against deep trees (checked by CPU replay), 20 warps, sibling BB. Supports it: the loss grows with the stack depth needed and vanishes for shallow trees. Against: the loss is the same at both depths. L1 sectors need not rise, if the storage is inside the unit.

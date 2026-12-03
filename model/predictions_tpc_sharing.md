# TPC sharing study (triton, GPU 1, driver 580.196.11): predictions and decision rules

Each section is committed before its test is run.

## T1. Default placement (plain CUDA, no TTU)
Launches of g = 1..16 blocks, 32 and 1,024 threads per block, 10 launches each, all blocks resident together.
Prediction: no launch puts two blocks on one TPC (TPC = SM id / 2); block b lands on SM 2b.
Rule: "the scheduler fills TPC siblings first" if every launch with g >= 2 has two blocks on one TPC. "It spreads over TPCs first" if no launch with g <= 16 has two blocks on one TPC. Anything else is reported as mixed, with the table.

## T2. Shared engine or shared memory path (own encoder group; par:256:s, about 17 KB of BVH, identical rays, miss ray)
Sibling pair (SM 0 and 1; also 2 and 3) against other TPC pair (0 and 2; 2 and 4), 1 and 20 warps per SM, 3 repetitions of 5 timed launches. Per SM: first warp start to last warp end (clock64).
Aggregate rate = sum over the two SMs of (alone span / paired span).
Predictions: 20 warps: sibling pairs 1.0 to 1.2, other TPC pairs 1.9 to 2.05. 1 warp: sibling pairs 1.2 to 1.9 (one warp does not saturate the unit), other TPC pairs 1.9 to 2.05.
Rule (20 warps, global timer overlap at least 0.8): sibling aggregate at most 1.3 and other TPC at least 1.8 means a resource private to the TPC limits (not L2 or DRAM, since the BVH stays in node state). It cannot tell the traversal unit from the TPC's own L1s, which feed the unit. Anything else is reported as not decided.
The second half (triangles on one SM, custom primitives on the sibling) is NOT run: a custom primitive query ends at its first candidate and needs a resume loop, and no own encoder looping kernel can be pinned to a chosen SM.
Every variant build: hit ray (tri1) and miss ray (par:1024:s) result registers and cycles against the plain own encoder build, before any measurement. Any difference stops the study.

## T3. Constructive or destructive sharing (own encoder group, identical rays that enter every box and hit nothing)
(a) Warm then trace. One warp. The tracer on SM 0 waits 900 microseconds after the SM filter, then traces once. Arms: alone (cold in the launch); sibling SM 1 traced the same BVH first; SM 2 (other TPC) traced it first; sibling traced first but the tracer uses a second, separately built copy. Scenes par:256:s, par:1024:s (68 KB), par:4096:s (263 KB). Saved = 1 - tracer cycles / alone cycles. The global timer must show the warmer ended before the tracer began.
Predictions, saved: same BVH from the sibling 0.5 to 0.65 (256), 0.45 to 0.65 (1,024), 0.05 to 0.35 (4,096); other TPC at most 0.05; second copy at most 0.05.
Rule: SM 0 "saves" from SM 1's warming if saved is at least 0.2 with the sibling and at most 0.1 with the other TPC and with the second copy.
(b) Concurrent. Both SMs trace at once, same BVH against two separately built copies of it (same shape, different addresses), sibling pair and other TPC pair, scenes par:1024:s, par:8192:s, par:16384:s (about 1 MB), 1 and 4 warps per SM. R = mean paired span with two copies / mean paired span with one shared BVH.
Predictions: other TPC R 0.97 to 1.03; sibling R 1.0 to 1.3 at 1 warp, 0.95 to 1.15 at 4 warps (low confidence).
Rule: constructive if sibling R at least 1.10, destructive for the shared case if R at most 0.91, otherwise no difference shown.

## T4. RT's effect on non RT work (own encoder group, long miss queries on one SM)
Victim: a persistent plain CUDA block on SM 0. lat: one thread, dependent loads in 16 KB (L1 resident). l1: 256 threads re reading one 32 KB window (L1 heavy, no DRAM). dram: 384 threads streaming 1 GB.
RT: one block on SM 1 (sibling) or SM 2 (other TPC): par:1024:s (68 KB, node resident) with 20 warps, or par:65536:s (4 MB) with 4 warps; 30 launches.
Chunk time in SM clocks; "with RT" = chunk entirely inside a launch's global timer window, "alone" = chunk before the first window. L1 hit fraction = probe loads under 150 clocks (a latency proxy; ncu serializes kernels and cannot count hits while both run). The RT side is also timed without the victim.
Predictions, chunk time ratio with/alone: lat: sibling 68 KB 1.00 to 1.15, sibling 4 MB 1.0 to 1.3; l1: sibling 68 KB 1.05 to 1.4, 4 MB 1.1 to 1.6; dram: sibling 68 KB 0.97 to 1.05, 4 MB 1.0 to 1.15; other TPC 0.95 to 1.05 in every case. Hit fraction of lat and l1 stays at least 0.9 everywhere.
Rule: RT affects the non RT kernel if its sibling ratio is at least 1.10 while the other TPC ratio is at most 1.05. Its L1 hit rate is affected if the sibling hit fraction is at least 0.05 below alone.

## T5. TTUCCTL on non RT work: GPU part NOT run (needs approval, see model/proposal_ttucctl.md, prediction and rule there). Offline search done.

## T6. Same GPC against different GPC (own encoder group)
GPC = (SM id / 2) mod 12 (Finding 65), rechecked first with a plain clock64 probe. Same GPC pairs (0, 24), (2, 26); different GPC pairs (0, 2), (0, 4). Measures: (a) par:256:s, 20 warps each; (b) par:16384:s, 4 warps each, one shared BVH; (c) warm then trace (T3a form, par:1024:s): saved fraction of SM 0.
Predictions: (a) and (b) per SM span within 1.00 to 1.03 of alone for both kinds of pair; (c) saved at most 0.05 for both.
Rule: a GPC level effect is shown if same GPC and different GPC differ by more than 0.05 in (a) or (b) span ratio, or 0.1 in saved fraction.

## T5 GPU part (approved by Jack 2026-12-02, scoped exception in CLAUDE.md; form, prediction and rule in model/proposal_ttucctl.md), additions fixed before the run
Chunk time ratio = mean chunk clocks inside the loop's global timer windows / mean before the first window (a median would hide rare disturbed chunks). For the single TTUCCTL no window is long enough: the chunks overlapping it are reported, no ratio claimed. Hit fraction = timed probe loads under 150 clocks.
Pairs (iterations, sleep ns): (1, 0) single; (50, 100000); (500, 10000); (5000, 1000); (150000, 0). The measured period (window / iterations) is reported, not the nominal one.
Stage 0 of every pair runs first, with victims: it is also the control for the loop without TTUCCTL.
The kernel traces no ray, so the hit and miss comparison of a variant does not apply to it; instead the stored input registers are checked, the loop counter must read 0, and after each rate the session build is run on a hit and a miss ray and compared with the first reference.

## Probe fix (2026-12-02, after the first T5 run), predictions and rules unchanged
The victim's timed probe did not wait for its load. lat timed the previous load of its chain (meaningful); the l1 and dram probes measured nothing, so the T4 hit fractions for them were invalid. An instruction now consumes the loaded value before the second clock read. T5 (full sequence, stage 0 first) and T4 are run again; first run raw files are kept.

## T7. Different work on the two SMs: box heavy against triangle heavy (own encoder group, identical miss rays)
Scenes, checked by CPU replay of the OptiX built tree (no TTU): ring:N (new host scene, tiny triangles on a spiral around the ray) has 131 nodes and 0 triangles at N 2,048 and 213 and 0 at 4,096; par:N:s has 256 triangles and 9 nodes at N 256 and 512 and 13 at 512. Custom primitives are not needed and not used.
Calibration (procedure fixed now): solo span at 20 warps for ring:1024/2048/4096 and par:128/256/512 on SM 0; the ring and par scene with the closest spans are the pair B and T (the next closest pair is also run).
Arms, 20 warps per SM, 3 repetitions: solo B, solo T; pairs BB, TT, BT and TB on siblings (SM 0, 1) and on another TPC (SM 0, 2). Aggregate = solo / paired span summed over the two SMs.
Predictions (low confidence): other TPC aggregate at least 1.85 in every arm. Sibling: BB 1.0 to 1.3, TT 1.0 to 1.3, BT and TB 1.2 to 1.8 (box and triangle testers able to work at the same time).
Rule (global timer overlap at least 0.8): "separate box and triangle capacity" if the sibling mixed aggregate (mean of BT and TB) is at least 0.25 above the higher of BB and TT. "No complementarity shown" if it is within 0.15 of their mean. Between those: not decided.
What it can say: complementarity argues for two capacities behind one TPC, which a single shared L1 feed would not give unless the two kinds use very different amounts of it. No complementarity does not tell the engine from the feed.

## T8. Sibling ratio at several L1 sizes (own encoder group)
Settings of ttu_one, L1 size measured with the plain chase under the same attributes: carveout 100 (about 16 KB), carveout 50 (about 48 KB), default (about 80 KB), 1 KB shared memory reserved (about 112 to 128 KB). The attribute is a hint; that ttu_one gets the same split is assumed, and checked indirectly by the warm saving below.
Per setting: sibling (0, 1) and other TPC (0, 2) aggregate against solo with 20 warps, for par:256:s (17 KB), par:1024:s (68 KB), ring:2048 (about 17 KB of nodes fetched); 3 repetitions. Manipulation check: saved fraction of SM 0 after its sibling traced the same BVH (T3a form), par:256:s and par:1024:s.
Predictions: sibling aggregate at most 1.35 at every setting and scene and varying by less than 0.2 across settings; other TPC at least 1.85; the warm saving for 68 KB falls to at most 0.45 at the 16 KB setting (0.62 at default).
Rule: "the sibling limit depends on L1 capacity" if for some scene the sibling aggregate differs by 0.2 or more between settings while the other TPC stays at least 1.85. If the warm saving does not move either, the settings may not have reached the traversal and nothing is concluded. This varies L1 capacity only, not L1 port bandwidth, so a flat result does not rule out a shared feed.
Both: every build variant and every setting gets the hit ray and miss ray comparison against the plain own encoder build first; stop at any difference, fault or hang.

## T9. L1 traffic of the traversal unit on the F513 scenes (ncu, 2026-12-03; written before any run of this test)
Same builds and miss rays as T7, no new TTU code, ttu_one under ncu (one pass, caches and clocks left alone). Scenes: both F513 pairs (ring:1024 with par:128, ring:2048 with par:256), 20 warps per SM. Arms: solo B, solo T (SM 0); sibling BB, TT, BT, TB (SM 0, 1); other TPC BB, TT, BT, TB (SM 0, 2). 3 repetitions.
Counters, per L1 instance: all sectors and requests, LSU pipe, texture pipe, lookup hits, data bank reads. Traversal unit traffic = all minus LSU minus texture (the Memory_4 method), checked against a stage 0 run (no TTU), which should leave almost nothing. Per ray = pair total / rays traced.
Peak: a plain CUDA kernel (no TTU) that only hits L1, on one SM under the same counters, with 1 sector and 4 sectors per request. Peak = the highest sectors, requests and bank reads per SM cycle it reaches per L1. ncu's own peak_sustained values are reported beside it.
Load of an L1 in an arm = its total counts (traversal and LSU together) / the traced span in cycles (our timers, same run) / peak. U = the largest of the sector, request and bank read percentages, on the busiest L1.
Rule, on the sibling pairs, per arm: U below 50 percent: L1 throughput is unlikely to be what holds the pair to one SM's work. U at least 80 percent: L1 feed stays a candidate. Between: not decided.
Predictions (low confidence on the numbers): U below 50 percent in every sibling arm, highest for BB; traversal sectors per ray at least 1 per node visited and the same (within 10 percent) alone and paired; L1 hit rate at least 0.99; the traversal traffic shows in neither the LSU nor the texture pipe; no metric names the traversal unit; each of a sibling pair's two L1s takes 40 to 60 percent of the traversal sectors even with one SM tracing (F57); other TPC pairs load only their own TPC's L1s.
Limits fixed now: a low U rules out the L1 arrays as the limit, not a narrower path between the unit and the L1s that L1TEX counters do not see as full; such a path would be part of the shared per TPC resource and these counters cannot split it from the engine. The span is shorter than the kernel, so counts include traffic outside the span and U errs high.

### T9 amendment (2026-12-03, after the plain kernel calibration, before any run with the traversal unit)
The plain kernel reaches about 3.8 sectors per cycle per L1 (full sector loads) and about 30 bank reads per cycle. Its request rate is the same 0.24 per cycle for every load shape (one warp load per 4.2 cycles), so that is the load instruction path's limit and not an L1 request peak. Therefore: sector and bank read percentages use the plain kernel's peaks as written; the request percentage uses ncu's own peak_sustained for requests, and is weaker evidence (that value is not reached or checked by us; ncu's sector peak_sustained, 16 per cycle, is four times what the plain kernel reached). Counters are split into three one pass groups (sectors; requests; bank reads) so that no kernel is replayed; a run with more than one pass is discarded and stops the test.

### T9 second amendment (2026-12-03, calibration only so far; no run with the traversal unit yet)
The request counters need 5 replay passes even one at a time (the first amendment's three one pass groups were wrong about requests). Order now: (1) one pass groups: sectors; tag line (set) accesses and output wavefronts; bank reads, each with stage 0 and hit and miss checks. (2) Then, separately, requests with ncu kernel replay, which launches the same checked kernel 5 times per profiled launch; stage 0 and the hit and miss check under replay first; stop at any fault, hang or wrong result. One repetition for requests (they are counts). The one pass guard stays for group (1). The rule is unchanged; tag line accesses and wavefronts are reported beside it and do not enter U.

### T9 third note (2026-12-03, calibration only; still no run with the traversal unit)
The plain peak kernel was rewritten: its first form was partly limited by instruction issue (adding a branch lowered its rate), and a leaner form let the compiler hoist the loads out of the loop. The final form (8 load sets chosen by a run time step) reaches about 3.9 sectors per cycle per L1 with 128 bit loads, close to 128 B per cycle. With 32 bit loads it issues a warp load every 2 cycles instead of every 4, so the first amendment's "same request rate for every shape" was wrong. The request percentage still uses ncu's peak_sustained, as amended; the plain kernel's highest request rate (about 0.5 per cycle) is a floor on the real peak and is reported beside it.

# Cross chip table of the headline microbenchmark numbers (2026-11-18, from existing Findings; one new run, Phase 10g)

Chips (5090 column added 2026-11-19 on pc14: RTX 5090, Blackwell SM120, 170 SMs = 85 TPCs assumed, 96 MB L2, F400 to F413; only the core set was measured there, "n m" = not measured): 6000 Ada = RTX 6000 Ada (triton, 142 SMs = 71 TPCs, 96 MB L2); 4070 Ti (io, 60 SMs = 30 TPCs, 48 MB L2); 4090 (tethys, 128 SMs = 64 TPCs, 72 MB L2). "n m" = not measured on that chip, "?" = the Finding text I read does not name the chip. Cycles are SM cycles. Every value is from the Finding named in the last column; nothing was re derived. The 6000 Ada and the 4090 are both AD102, the 4070 Ti is AD104 (so "second chip" is a second part of one family, not a second architecture).

| Group | Metric | 6000 Ada | 4070 Ti | 4090 | 5090 (pc14) | Findings |
|---|---|---|---|---|---|---|
| Cost | L1 hit, L2 hit, DRAM chase (cycles) | 41, 285 to 352 (ramp), n/a | 41, 285, about 655 | 41, 285 to 295 up to 70 MB, 620 | 46, 349, 862 (L2 ramp 386 at 92 to 94 MB, 569 at 96 MB) | F104, F176, F202, F203 |
| Cost | second trace of one ray, 1 / 2 / 3 levels | 780 / 830 / 870 | 782 / 827 / 867 | 782 (1 level; 827, 867 with the sibling run) | 790 (1 level); 841 and 884 at 144 and 2,500 triangles | F25, F104, F176 |
| Cost | one triangle, L2 warm / cold | 1,641 / 2,632 | 1,612 / 2,593 | 1,630 / 2,627 | 1,788 / 3,306 | F104, F176 |
| Cost | regression: 934 + 343 node + 113 leaf + 52 triangle (cold launch) | 934 / 343 / 113 / 52 | n m | n m | n m | F67, F163 |
| Cost | saturated unit: triangle 0.67, node 1.3, leaf slot 0 (cycles) | n m | n m | 0.67 / 1.3 / 0 | n m | F194 |
| Cost | one SM steady rate, short coherent queries (rays per cycle) | n m | 0.10 | 0.143 to 0.148 (core set steady state, F176); 0.100 tri1 (Phase 10g) | 0.158 to 0.162 steady (completion gaps, 20 to 32 warps), 0.091 to 0.104 whole span rate: the same two statistics as the 4090 (0.143 to 0.148 and 0.090 to 0.100), so the 5090 is 7 to 14 percent above on the steady rate (F410; the F407 comparison of 0.104 with 0.14 mixed the statistics) | F105, F176, Phase 10g |
| TPC sharing | sibling pair over one SM, long coherent queries | 1.04 | 1.03 to 1.05 | 1.02 to 1.05 | 1.08 to 1.10 (overlap 80 to 100 percent) | F62, F104, F176 |
| TPC sharing | sibling pair over one SM, short (1 triangle) queries | 1.53 | 1.38 | GAP: first run invalid (overlap 0 of 5 at G 128); per block rate 0.91 of alone only bounds it; open | 1.36 (277 pairs overlapping 90 to 100 percent: 0.0705 per SM against 0.1039 alone; 50 to 90 percent overlap 0.0781) | F105, F27, Phase 10g |
| TPC sharing | other TPC pair | 2.0 | 1.99 to 2.01 | 2.0 | 1.98 to 2.0 | F27, F104, F176 |
| TPC sharing | whole chip, long coherent queries (times one SM) | 70.6 at 71 SMs | 29.8 at 30, 31.1 at 60 | 63.5 at 64 (one per TPC), 64.6 at 128 | 84.6 at 85 (one per TPC), 88.0 at 170 | F62, F104, F176 |
| TPC sharing | whole chip, one triangle queries (times one SM) | n m | 30.0 at 30, 41.3 at 60 | 63.5 at 64; 128 invalid | per SM rate 0.1039 to 0.1041 at G 1 to 85 but only 64 blocks ran at once (sum of rates 85.0 times); G 170 0.072 per SM (120.9 times, 125 at once): not a clean whole GPU number | F105, Phase 10g |
| Handoff | one warp, one custom primitive callback (cycles) | 850 to 900 (about 875) | n m | n m | n m | F49 |
| Handoff | loaded callback latency over alone, four programs | n m | 1.3 to 16 times | n m | n m | F133 |
| Handoff | register heap speedup of the any hit kNN | n m | 4.0 | 4.45 (kernel 4.2 to 4.5; 1.4 to 1.5 times the L2 byte ratio: the original's L2 traffic is 68 to 75 percent writes, F419; predicted 3.98 from byte mix and measured write and read costs, F425) | 3.08 (kernel 3.17; both builds near the L2 request limit, speedup = L2 byte ratio, F415, F417) | F138, F255, F415, F417, F419, F425 |
| Handoff | built in sphere against custom primitive | n m | n m | same cost (SM program, 220 to 245 instructions per sphere); tessellated 20 or 80 triangles no speedup | RTX 5090 (F428): built in sphere in the RT core (0 SM instructions per sphere); one warp 171 against custom 1,309 cycles; saturation 6.0 against 3.05 cycles per ray per SM (identical lanes); random rays 0.33 to 0.41 of an entry only custom primitive; tessellated no speedup (0.8 to 1.2 times); no exit hit | F204, F428 |
| Cost | OptiX stacked triangle scene, one warp slope / saturation slope (cycles per triangle, cycles per ray per SM); one triangle saturation | n m | n m | one triangle 14.4 (F186); stack 68.6 / 1.344 per triangle, N 1 to 4,096, N = 1 13.3 (F430) | 82 / 0.94 per triangle (N 1 to 4,096); one triangle 14.52; near miss tessellated spheres 2.74 and 5.40 against the 4090 4.46 and 7.24; random rays 0.9 to 1.1 of the 4090 (no 2x; F429); like for like with the 4090 stack scene: saturation 1.43 times cheaper, one warp 1.19 times slower (F430) | F186, F204, F429, F430 |
| Handoff | opacity micromap: any hit calls kept at levels 2, 4, 6, 8 | n m | n m | 0.55, 0.14, 0.04, 0.01 | n m | F228 |
| Handoff | partial warp cost per ray, 16 / 8 / 1 lanes over 32 | n m | n m | 1.03 to 1.05 / 1.15 / 5.4 | n m | F230 |
| Handoff | idle lanes cost unit time (1 active lane runs 2.3 times as many warp queries) | 6000 Ada (F44, chip not stated in my excerpt, triton era) | n m | n m | n m | F44 (F230 for the 4090 form) |
| Node state | second session saving, flat up to about 130 KB | 0.53 to 0.64 (0.62 at 68 KB, 0.54 at 132) | node cache half lost near 100 to 115 KB (F104) | 0.58 to 0.63, 0.54 at 132 | 0.60 to 0.70 up to 68 KB (0.65), 0.53 at 132 | F150, F104, F256 |
| Node state | saving at 199 / 263 KB, then 4 MB | 0.23 / 0.23, 0.00 | n m | 0.23 / 0.23, 0.00 | 0.23 / 0.09 (6,144: 0.08, 8,192: 0.04, 4 MB: 0.00) | F150, F256 |
| Node state | TTUCCTL between sessions | removes all, 22 sizes | n m | removes all, 11 sizes | removes all, 11 sizes | F150, F256 |
| Node state | gpu fence on sibling / on own SM / both (68, 132 KB) | 0.26, 0.23 / 0.26, 0.25 / 0.00 | n m | 0.26, 0.22 / 0.26, 0.25 / 0.00 | 0.23, 0.16 / 0.24, 0.24 / 0.00 | F159, F256 |
| Node state | TTUCCTL alone on the sibling SM | 0.00 / 0.00 | n m | 0.00 / 0.00 (GPU 1; GPU 0 the same) | 0.00 / 0.00 | F161, F256 |
| Node state | TTUCCTL on the own SM | 0.00 / 0.00 | n m | 0.00 / 0.00 | 0.00 / 0.00 | F162, F256 |
| Node state | 1 MB own L1 stream against wait only | 0.29, 0.27 against 0.53, 0.42 | n m | 0.27, 0.27 against 0.57, 0.45 | 0.24, 0.26 against 0.49, 0.37 | F174, F256 |
| Caches | L1 about 90 KB falling to about 20 KB with the shared memory reservation | yes (F203) | yes (F104) | yes (F176, F202) | yes (F403: 88 to 124 KB edge, about 20 KB with 98,304 B reserved) | F104, F176, F202, F203 |
| Caches | Memory_1 TTU: second trace, small L1 (20 KB) over big L1 (90 KB), R distinct rays | 1.9 to 2.5 from several paths on, about 1 below (F51) | 1.4 to 3.2 (F104) | n m | 2.35 at 1 ray (ray 0; ray dependent: 1.00 for short paths to 2.9, median 1.18 over 16 rays, F414), 2.58 / 2.35 / 1.91 / 1.70 at 4 / 8 / 16 / 32, then 1.20 / 1.27 / 1.37 at 64 / 128 / 256 (Ada comparison not established, F413 corrected by F414) | F51, F104, F413, F414 |
| Caches | L1 sector 32 B, tag line 128 B, L2 capacity ramp at 72 to 76 MB | repeats the 4090 within a few percent | n m | measured (the ramp is later and wider than modelled, 354 / 451 / 572 cycles at 72 / 74 / 76 MB) | sector 32 B, tag line 128 B (F403); L2 ramp starts at 0.94 of 96 MB, 569 cycles at 96 MB | F202, F203, F176 |
| Request merging | raw lane fetches per merged fetch, RT-BarnesHut | n m | 7.3 (sectors per traversal 3.17 and 4.39 measured) | n m | n m | F135 |
| Request merging | model with held out error (reordering rays) | 0.08 rms log, chip: check F123 | n m | n m | n m | F123 |
| Request merging | knee at about 10 distinct node lines per warp step | n m | n m | located on two new scene sizes, wrong on one regime | n m | F201 |
| Flags and masks | ray flags through our own sequence | n m | n m | cull flags and enforce any hit as OptiX | n m | F190 |
| Flags and masks | instance mask AND ray mask in the unit, zero mask rejected | n m | n m | yes (0F, FF, 01 hit; F0, 10, 00 miss against 0F) | n m | F195, F192 |
| Flags and masks | instance transform from the leaf, 30 launches bit identical | n m | n m | 30 of 30 | n m | F253 |
| Sibling slowdown | stream on siblings, random rays: RT speed against alone | 0.022 | n m | 0.022 (0.135 clock matched, other TPCs 0.147) | n m | F101, F229, F244 |
| Sibling slowdown | coherent rays, siblings against other TPCs | n m | n m | 0.46 against 0.28 | n m | F229 |
| Sibling slowdown | stream footprint 40 MB to 512 MB, siblings, unthrottled | n m | n m | 0.154 to 0.024 | n m | F254 |
| Sibling slowdown | siblings, 64 MB footprint, all L2 hits, 1 / 2 / 4 / 8 / 16 / 32 pages per warp load (RT speed against alone) | n m | n m | 0.203, 0.192, 0.145, 0.121, 0.103, 0.091 | n m | F262 |
| Sibling slowdown | stream hit rate alone by ncu at 40 / 72 / 96 / 120 / 512 / 1,024 MB | n m | n m | 1.00 / 0.98 / 0.60 / 0.49 / 0.22 / 0.23 | n m | F262 |
| Request merging | cost follows distinct node paths: same ray moved by 1e-6 costs the identical lane floor at every D; distinct paths 85 cycles per ray at D 32 | n m | n m | floor 18 and 20.4 (100,000 and 1M triangles), 84 at D 32 | n m | F263, F199 |
| Node state | wait without loads between sessions, 68 / 132 KB, saving after 10 / 70 / 300 us (no wait: 0.62 / 0.54) | n m | n m | 0.57, 0.58, 0.57 / 0.46, 0.46, 0.46 | 70 us only: 0.49, 0.37 | F265 |
| Node state | zero wait with the role block present, saving 68 / 132 KB (control 70 us in the same run) | n m | n m | 0.58 / 0.45 (control 0.58 / 0.46; loss equals the 70 us loss within 0.01) | n m | F265 |
| Node state | 70 us wait loss, F175 (68 / 132 KB) | 0.08 / 0.15 (F175, F256 as quoted) | n m | 0.04 / 0.08 (F265; differs from F256) | n m | F175, F256, F265 |
| Encodings | canonical TTU instructions byte identical SM89 and SM120 | 9 of 10 (TTULD.CLOSE close bit only) | n m | n m | n m | F258 |
| BITTU | decode, 32 instances, counts exact; many warps and IAS group counts exact; timing correction fails with 2 or more warps | yes (1 warp checked group; many warps, IAS) | 4070 Ti (F119, F122) | n m | n m | F260, F261 |
| Blind pipeline | calibrated launch time inside 2x: 1 of 24 cells, winner call 14 of 24 | 24 cells | n m | n m | n m | F259 |
| TPC sharing | short query loop build (same record, compact records), 13 warps per block, rays per SM per cycle at 1 / 64 / 128 blocks, records equal to OptiX | n m | n m | 0.038 / 0.022 / 0.011; whole GPU 96 / 3,493 / 3,609 rays per us; one SM below the 0.06 rule, pair ratio 1.03 reported not scored; CLOSED: 4090 pair rate not measured, F105 stands on its original chips (F264) | n m | F264 |

## What is missing, and what I did about it
Counting the 36 rows: all three chips only for the cost (hits, one triangle, depth), TPC sharing (long queries, other TPC, whole chip) and cache rows; two chips for the node state rows (6000 Ada and 4090, which are the same die, plus F104's coarse 4070 Ti numbers) and the short query pair rows (4070 Ti and 6000 Ada); the callback, flag, mask, micromap, partial warp, sibling DRAM and instance rows are one chip each (mostly the 4090).
Filled on the 4090 this session: F161 (now 0.00 / 0.00 on the 4090, GPU 1) and the 4090 side of F150, F159, F162, F174 (F256) and F138 (F255).
Attempted and NOT filled: the short query sibling pair on the 4090 (Phase 10g): at G 64 63.5 times one SM held its prediction, at G 128 the blocks did not overlap, so the pair number is invalid; the persistent loop tool is memory bound and G 128 stopped at stage 0; no checked build with a small output exists. Open, needs a new checked loop build (my recommendation: build_patch --loop with the output store off, one hit counter per block).
Gaps not tried (cost beyond the plan): callback latency alone (875) on the 4090 and 4070 Ti; the cost regression (F67) on the 4090 and 4070 Ti; the request merging counters (F135) on the 6000 Ada and the 4090 (needs ncu source counters); the sibling DRAM stream on the 4070 Ti; flags and masks on the 4070 Ti and 6000 Ada; node state on the 4070 Ti. Each is one core set style run with predictions first; the callback latency and F67 are the two I would do first because they feed the model.

## Update 2026-11-19: F253 to F265 and the remaining gaps
Added rows for F258 to F265 above (F253 to F257 were already in the table). Counted from the table: 45 rows. F262, F263 and F265 are 4090 only; F259 to F261 are 6000 Ada only (triton); F258 is an encoding fact, not a chip row.
Remaining gaps, each one run on an idle GPU, predictions first:
1. Short query sibling pair on the 4090: the same record loop build ran one warp at stage 1 but its final record store disagrees with OptiX (F264); needs the store code read and one warp rerun, then G 64 and 128. Still the only gap that blocks a paper claim (TPC sharing).
2. 4070 Ti (io): node state rows, flags and masks, sibling DRAM stream, F262 page sweep, F263 node path test, F265 wait sweep, callback latency alone, cost regression F67, Cache_1 and Cache_2 (script ready), L2 points 40 to 56 MB, kNN clock sample.
3. 6000 Ada (triton): F262 to F265 (needs ncu for the hit rate, still admin only), the 4090 only rows F228, F230, F253 and the micromap and partial warp rows.
4. 4090: callback latency alone (875), cost regression F67, request merging counters F135, whole GPU short queries (blocked by gap 1).
5. F262 hit rate beside RT (measured alone), coherent rays in the page sweep.



## Update 2026-11-19 (Phase 10k)
F264: the 4090 short query loop build now gives records identical to OptiX at 1, 64 and 128 blocks (the earlier failure was my runner); one SM 0.038 rays per cycle is below the 0.06 my rule required, so the pair ratio (128 over 64 blocks 1.03 in whole GPU rate) is not scored and the pair claim (TPC sharing) is still open for a build with timing probes. F265: zero wait arm added (loss equals the 70 us loss, so the role block, not the wait). Table now 47 rows; gap 1 above is replaced by: short query pair with timing probes (block placement and overlap).

F264 closed 2026-11-19 (Jack): the 4090 short query pair is not measured (void by the rule); F105 stands on the chips it was measured on; no probed build. Gap 1 above is removed from the open list.


## Update 2026-11-19 (pc14, fourth batch)
5090 column filled for the node state rows (F411), the short query pair and whole chip tri1 rows (F412, with the concurrency caveat: blocks last 3.9 us and did not all overlap), Memory_1 TTU (new row, F413), and the steady rate row corrected (F410: the earlier 0.104 against 0.14 compared a span rate with a completion gap rate). Counted from the table: 46 rows.
| Workloads | model v1 (frozen) measured / predicted: RTNN r 0.05 / 0.025 | triton basis (F250) lower bound | n m | 3.9 / 4.06 scored; 3.09 / 1.98 against the GPU kernel duration (F418); 1.27 / 1.09 with the stub calibrated callback (F424, same input) | 4.01 / 4.27 scored; 3.33 / 2.22 against the GPU kernel duration (F416) | F250, F255, F415, F416, F418, F424 |
| Workloads | model v1: kNN original total, register heap total, TrueKNN 400k, Arkade fixed 100k queries | 6000 Ada: TrueKNN, Arkade as basis | n m | 0.55, 0.50 (wrong kNN basis, F257), 1.07, 3.04 | 0.82, 1.07, 1.01, 0.91 (kNN basis 4070 Ti x 60/170) | F255, F257, F415 |

## Update 2026-11-19 (pc14, fifth batch)
F414: Memory_1 TTU one ray row is ray dependent (1.00 to 2.91, median 1.18), comparison with Ada not established. F415: workloads on the 5090 (2 rows added and the handoff speedup cell). Counted from the table: 48 rows.

## Update 2026-11-19 (pc14, sixth batch)
F416: RTNN scope split on the 5090 (host 0.065, event gap 0.033, kernel 0.479 of 0.577 ms at r 0.05); the 4090 kernel time not measured (estimate 3.3 to 3.4 and 2.2 to 2.5). F417: register heap speedup per round and ncu on the 5090 (no Ada counters). Two cells changed, no rows added: 48 rows.
F418 and F419 (4090, 2026-11-19): RTNN scope split by ncu (kernel 0.590 and 0.115 ms of the scored 0.745 and 0.236) and the register heap per round with ncu (byte ratio the same as the 5090, speedup 1.4 to 1.5 times it). Two cells changed, no rows added: 48 rows.
| Workloads | RTNN callback cost, real minus stub: share of kernel; cb cycles per candidate (form 4.9) | triton real data 7 to 11 percent (F216) | n m | 48 and 42 percent (stub / full kernel 0.48, 0.58); 9.4 to 10.9 (F424); calibrated form inside 2: 1.27, 1.09 | 38 to 49 percent; 9.6 to 10.9 (F422); calibrated form inside 2: 1.46, 1.25 | F216, F422, F424 |
| Caches | L2 sectors per SM cycle, whole chip, 24 MB: read / write / 1:1 copy / 2:1 | n m | n m | 56.7 / 29.4 / 50.7 / 61.6 (F427); write cost 1.93 reads in stream rate; l2rw: per lane sector write 2.5 reads, coalesced 4 B per lane 1.5 (F423) | 82.7 / 41.3 / 66.0 / 91.2 (F421); L2 write cost 2.0 reads in stream rate | F421, F423, F427 |
| Handoff | kNN write share of L2 sectors, original / register heap | n m | n m | 68 to 75 / 27 to 39 percent (F419) | 75 to 83 / 28 to 40 percent (F420) | F419, F420 |

## Update 2026-11-19 (pc14, seventh batch)
F420 to F422: 3 rows added (kNN write share, L2 stream rates, RTNN callback calibration). Counted from the table: 51 rows.
F423 to F425 (4090, session 7, merged after the 5090's F420 to F422; numbers renumbered): the 4090 cells of the L2 stream and RTNN callback rows filled, register heap speedup and RTNN scored cells extended (F424, F425). The method of F425 (byte mix x measured costs) predicts the 4090 within 5 to 11 percent and the 5090 19 percent high. No rows added: 51 rows.
| Caches | L2 write over read cost per sector (plain CUDA, in L2): coalesced 128 B / one sector per lane | n m | n m | 1.5 / 2.5 (F423) | 1.6 / 1.9 (F426; 2.0 for 512 B streams, F421) | F423, F421, F426 |
| Handoff | register heap speedup predicted from byte mix and per sector costs (F425 method), against measured | n m | n m | within 5 to 11 percent | 15 to 30 percent high with the chip's own lane costs (F426); unweighted byte ratio 3 to 9 percent low | F425, F426 |

## Update 2026-11-19 (pc14, eighth batch)
F426: tethys's L2rw benchmark on the 5090, 2 rows added: 53 rows. Register heap thread closed in notes/performance_model.md.

## Update 2026-11-19 (tethys, session 9)
F430: the stack scene on the 4090, the stack row filled (53 rows). The 5090 triangle gain is 1.43 times at saturation, 1.19 times worse one warp.
## Update 2026-11-19 (pc14, tenth batch)
F431 and F432: 2 rows added (inside origin hits of the built in sphere, entry only sphere neighbour search against custom primitives); other chips "n m". Counted from the table: 55 rows.
| Handoff | built in sphere (OptiX 8.1) reports a hit for a ray that starts inside: option variants with a hit | n m | n m | n m | 0 of 56 (F431; the guide says a back face hit) | F431, F428 |
| Workloads | fixed radius search, entry only built in spheres over custom AABB primitives: candidates per query, time (1M queries uniform and clustered, K 5 and 50, device scope with Morton sort) | n m | n m | n m | 0.72 to 0.74 times the candidates, 1.04 to 1.61 times the time (count only 1.33 to 1.98); CLOVER hubs 95, 109, 94, 111 ms, custom 2.2, 38, 18, 275 ms | F432 |

**Marked 2026-12-04 (F555):** the "RTNN callback cost" row and the calibrated RTNN rows from F422 (5090) are probe build results (RTNN with our switched off lane probe), as are the F424 (4090) cells until tethys reruns them with clean builds.

---
Note 2026-12-05: the growing radius kNN program timed here stops a query once it was offered 16 points and is not exact (F563). Exact timings, on triton at other sizes, are in F565 (model/results_knn_exact.md). These numbers were not rerun or changed.

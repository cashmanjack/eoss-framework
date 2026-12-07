# Results: +0x14 low bits on hardware (F685), fast build against default slot occupancy (F686), 2026-12-07, tethys
Predictions: model/predictions_pad_occupancy.md (committed and pushed before any run). Code: ttu/bench/BVH_7/run3.py, setup3 --poke-pad (poke.h poke_plan_pad), ttu/bench/Occ_1 (occdump.cu, occupancy.py).

## Part 1: hardware, RTX 4090 GPU 1, one warp, scene win (3 triangles, 1 node), stage 0 gate 8 cases passed, 9 stage 1 launches started, series STOPPED at the first fault
| edit (bits 0 to 23 of +0x14, bits 24 to 31 unchanged) | ray file | result |
|---|---|---|
| none (control) | miss, hit, 32 ray set | ran; hit tile 32 of 32 lanes hit, set 24 of 32 hit, as before |
| P1 = 0xA5A5A5 | miss (32 lanes, no leaf reached) | ran; result words 32, 33, 44, 45 identical to the control on 32 of 32 lanes (all ones) |
| P1 = 0xA5A5A5 | hit (32 lanes, one leaf) | **FAULT: illegal memory access** in the TTU launch (OptiX reference launch before it was fine: hit, t 2, prim 0). Stopped by the rule |
| P1 set, P2 (all three) | not run | stop at first fault |
- So the unit does NOT ignore bits 0 to 23 of +0x14: with a nonzero pattern, a ray that enters a leaf slot of the node makes the unit read an address it may not. A ray that reaches no leaf is unaffected. Q1 (ignored, 85 percent) is wrong; Q2 (changes or faults, 12 percent) held in its fault form; Q3 (no fault, 96 percent) was wrong.
- Reading: the bits are a real field in the leaf addressing (zero in every OptiX scene we dumped), most likely an offset or count used together with +0x10 or the first reference field. Not decoded; which bits matter is open.
- Analysis note: a lane's whole result block (words 32 to 47) differs between two control runs in separate processes (leftover registers, addresses), so only the result words 32, 33, 44, 45 are compared. run3.py analyze was fixed for that after the run; no result used the old comparison.

## Part 2: fast build against default, CPU, OptiX builds in the dumping process (RTX 4090 GPU 1 used only for the OptiX build, no launch), compacted, walked nodes = header +0x58 in all 6 dumps
Default = ALLOW_COMPACTION; fast = PREFER_FAST_BUILD + ALLOW_COMPACTION. Soups from BVH_7 gen.py (seeds 1 and 2, so node counts differ a little from F680's 8,556); custom points: uniform 262,144, r 0.021, seed 12 (Tile_1 data).
| input | build | nodes | mean filled slots | % nodes with 12 | % nodes with 6 or fewer | depth | refs per leaf slot | GAS bytes |
|---|---|---|---|---|---|---|---|---|
| soup 100k | default | 8,518 | 9.55 | 52.3 | 25.8 | 6 | 1.58 | 4,774,272 |
| soup 100k | fast | 3,617 | 11.81 | 91.3 | 0.0 | 6 | 2.56 | 4,845,440 |
| soup 1M | default | 86,058 | 9.50 | 51.4 | 25.9 | 8 | 1.57 | 47,316,096 |
| soup 1M | fast | 35,419 | 11.79 | 89.8 | 0.0 | 7 | 2.62 | 48,364,288 |
| custom 262,144 | default | 24,718 | 10.14 | 55.0 | 14.2 | 8 | n/a | 5,261,696 |
| custom 262,144 | fast | 18,513 | 11.11 | 75.1 | 5.7 | 7 | n/a | 4,467,328 |
Slot occupancy histogram, percent of nodes (filled slots: share):
- soup 100k default: 5: 15.9, 6: 9.9, 7: 6.8, 8: 4.8, 9: 4.0, 10: 3.4, 11: 2.9, 12: 52.3 (no node under 5). Fast: 9: 3.5, 10: 2.9, 11: 2.4, 12: 91.3.
- soup 1M default: 5: 15.7, 6: 10.2, 7: 7.2, 8: 5.4, 9: 4.0, 10: 3.3, 11: 2.8, 12: 51.4. Fast: 9: 4.0, 10: 3.3, 11: 2.9, 12: 89.8.
- custom default: 3: 1.1, 4: 4.8, 5: 4.2, 6: 4.0, 7: 4.0, 8: 5.5, 9: 6.4, 10: 7.3, 11: 7.5, 12: 55.0. Fast: 4: 0.2, 5: 2.3, 6: 3.2, 7: 3.0, 8: 3.1, 9: 3.8, 10: 4.3, 11: 5.0, 12: 75.1.
By depth (soup 100k default, nodes and mean slots): levels 1 to 3: 12.0; level 4 (1,696 nodes) 11.81; level 5 (5,416) 9.44; level 6 (1,249) 6.61. Fast: levels 1 to 4 about 12; level 5 (1,722) 11.65; level 6 (26) 10.27. The shortfall of the default build is all in the bottom two levels.
Triangle soups, header: default +0x60 (reference capacity) 115,000 for 100,000 triangles (1,150,000 for 1M: the 15 percent split budget), fast build exactly 100,000 (1,000,000): fast build makes no extra split references. Leaf blocks (+0x68): 28,776 default, 34,234 fast on the 100k soup (+19 percent; 283,594 and 342,423 on 1M). Node bytes fall from 1.09 MB to 0.46 MB, leaf bytes rise from 3.68 to 4.38 MB: the GAS ends 1.5 to 2.2 percent LARGER on fast build for triangles, while for custom points it is 15 percent smaller (as F650).

## Predictions scored
- Part 1: Q1 missed (the unit does not ignore the bits), Q2 held in its fault form, Q3 missed.
- O1: held for custom points (18,513 against F650's 18,545; default 24,718 against 24,635), missed for soups (58 to 59 percent fewer nodes, predicted 22 to 30 percent). O2 missed both ways (default 9.5, predicted 10.0 to 10.8; fast 11.8, predicted 11.0 to 11.5). O3: mode at 12 held; default share of full nodes 51 to 52 percent (predicted 35 to 50, just over), fast 90 to 91 percent (predicted 50 to 65, missed); default nodes with 6 or fewer slots 26 percent (predicted 8 to 20, missed), fast 0 percent (under 8, held); shortfall in the lower levels held. O4 held (differences 0.6 and 0.7 slots in the mean). O5: refs per leaf slot +62 and +67 percent on soups (predicted 5 to 14, missed; the default build's count includes the split references); depth held (equal or one less).

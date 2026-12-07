# Predictions: +0x14 low bits on hardware (F685), fast build against default slot occupancy (F686) (2026-12-07, tethys; written before any run of these)

## Part 1, hardware, one warp, GPU 1 (RTX 4090), stage 0 gate first, `timeout -k 2 30`, hit, miss and 32 ray set per case
Scene "win" of F683 (T0, T1, T2, one node, three leaf slots; 32 rays: 8 in T0 and T1, 4 T0 only, 4 T1 only, 8 T2, 8 outside). New option `--poke-pad` writes only word +0x14 of nodes and only bits 0 to 23 (bits 24 to 31 must stay as stored). OptiX reference launch first, edit after it, read back equal.
Edits: P1 bits 0 to 23 = 0xA5A5A5 (mixed pattern), P2 bits 0 to 23 = 0xFFFFFF (all ones).
Comparison: the whole per lane result block (words 32 to 47 of the lane output: hit flags, t, u, v, leaf address and slot words, so primitive ids included) of the edited run against the unedited control run of the same scene and ray file, 32 lanes each; plus the CPU prediction of hit, t, u, v.
- Q1: for both P1 and P2, set, hit and miss rays: every lane's result block is bit identical to the control (the unit ignores bits 0 to 23): 85 percent.
- Q2: some lanes change or fault (the bits are a hint, for example a start offset or a prefetch count): 12 percent. If they change, P2 changes more lanes than P1.
- Q3: no hang, no fault in either: 96 percent.

## Part 2, CPU, OptiX builds made in the dumping process (no launch), fast build (flags PREFER_FAST_BUILD + ALLOW_COMPACTION, compacted) against default (ALLOW_COMPACTION only, compacted)
Inputs: triangle soup 100,000 and 1,000,000 (BVH_7 gen.py, seeds 1 and 2); uniform 262,144 custom points as boxes (Tile_1 data, seed 12, r 0.021, F650's uniform set). A filled slot = a slot that is not "ff 00 00 00" (internal child or leaf slot). Walk from the root (header +0x20), must visit exactly header +0x58 nodes.
- O1: nodes, default: soup 100k 8,556 (F680), soup 1M about 85,000 (80,000 to 90,000), custom 262,144: 24,635 (F650, exact). Fast build 22 to 30 percent fewer: soup 100k 6,000 to 6,700, soup 1M 60,000 to 66,000, custom 262,144 18,545 (F650, exact).
- O2: mean filled slots per node: default 10.0 to 10.8 on soups (custom 10.17, F650); fast build 11.0 to 11.5 (custom 11.13). Gain 0.8 to 1.2 slots.
- O3: occupancy histogram: both have their mode at 12. Share of nodes with all 12 slots filled: default 35 to 50 percent, fast build 50 to 65 percent. Share of nodes with 6 or fewer filled slots: default 8 to 20 percent, fast build under 8 percent. The shortfall in default comes from the lower level (nodes with 1 to 8 leaf slots), not from upper levels.
- O4: the slot occupancy of triangle soups and of custom points differs by under 1 slot in the mean (same builder).
- O5: leaf references per leaf slot higher on fast build by 5 to 14 percent (F650 saw prims per query +5 to +14 percent on custom points). Depth (deepest leaf slot, root = 1): fast build equal or one less than default.

# Joint DMD model of sawtooth tiled traversal (CPU only), Sawtooth_1 task 1, tethys, 2026-12-09

A model, not a measurement. CPU replay of every ray over the OptiX GAS (8,000,000 triangle soup, 7,574,432 random rays, F448; Rungholt 6.7 M triangles, 5,730,048 bounce rays, F440), then a cache model: 64 TPCs, 32 warps resident per TPC, L1 1,040 lines of 128 bytes per TPC, L2 72 MB shared, DMD sampled on 4 TPCs. Replay against the OptiX closest hit: 6 wrong rays of 7.57 M (soup), 2 of 5.73 M (Rungholt). The ray and queue terms of sorted schedules are an analytic cold cost, not replayed. No sort or queue time is in the model. Code: ttu/bench/Sawtooth_1/sawdmd.cpp. Raw: /dev/shm/saw/dmd_*_20261209T185529.json (not kept past reboot).

Joint DMD per ray (lower is better), best batch of each family. B = batch rays.

| schedule | soup | L1 hit | L2 hit of L1 misses | DRAM lines/ray | Rungholt | L1 | L2 | DRAM |
|---|---|---|---|---|---|---|---|---|
| natural order | 20,278 | 0.10 | 0.56 | 8.78 | 1,770 | 0.48 | 0.98 | 0.08 |
| Morton, B 128k | 6,477 | 0.21 | 0.42 | 8.58 | 1,708 | 0.65 | 0.96 | 0.08 |
| treelets d=1, best (soup: sawtooth 128k; Rungholt: sawtooth 128k) | 11,170 | 0.13 | 0.51 | 8.92 | 2,414 | 0.50 | 0.97 | 0.10 |
| treelets d=2, best (soup: no octants 128k; Rungholt: sawtooth 128k) | 10,401 | 0.23 | 0.46 | 8.66 | 2,472 | 0.63 | 0.96 | 0.10 |
| treelets d=3, no octants, 256k (soup) / 128k (Rungholt) | 10,117 | 0.50 | 0.38 | 8.09 | 2,791 | 0.78 | 0.93 | 0.11 |
| oracle: d=3, whole set sorted, hit treelet known | 9,946 | 0.49 | 0.94 | 0.39 | 3,022 | 0.80 | 0.90 | 0.06 |

Culling inflation alpha (node and leaf visits including the top walk, over natural): soup 1.00, 1.04, 1.17 at d = 1, 2, 3; Rungholt 1.00, 1.03, 1.13. Soup: 24.0 visits per ray, 1.30 depth 2 treelets per ray. Rungholt: 11.4 and 1.29.

## Predicted optimum
- Soup: among treelet schedules d* = 3, B* = 256k, no octant binning (10,117, half of natural). d = 3 at 128k is within 1 percent.
- Rungholt: d* = 0. Every treelet schedule is above natural order (best 2,414 against 1,770); node DMD falls with d but ray and queue DMD grow more.
- So the claim "d* = 0 on Rungholt, d* > 0 on the soup" holds against natural order. It does NOT hold as an argument for treelets: on the soup, plain Morton order (d = 0) beats every treelet schedule, including the oracle (6,477).
- Octant binning on the soup helps at d = 1 (sawtooth 11,170 against 17,743 without) and hurts at d = 3 (256k: none 10,117, cyclic 13,188, sawtooth 14,287).

## Against hardware, honestly
F448 (RTX 4090, same soup and rays): natural 11.3 ms, Morton 5.5 ms end to end, pinned treelets with a free oracle key 4.2 ms. The model gets natural against Morton in the right direction. It puts the oracle treelets behind Morton while hardware had them ahead end to end (not a like for like pair: the sort costs differ). Rungholt (F440): natural wins on hardware; the model has natural and Morton almost tied (3.5 percent) and has no sort time. Do not use this model to choose d or B without the hardware numbers of task 2.

## Predictions scored (model/predictions_sawtooth_model.md)
- M1 missed: 1.30 depth 2 treelets per ray (I said 3 to 8), visits 0.91 times natural before the top walk (I said 1.0 to 1.6).
- M2 held for treelet schedules (best d = 3, better than natural), with the caveat that Morton at d = 0 is better still.
- M3 missed: best batch is 128k to 256k, not full.
- M4 held: d* = 0 on Rungholt.
- M5 missed: at d = 3 sawtooth against octant cyclic is -1.5 percent at 128k, +8 percent at 256k, +5 percent at 512k.
- M6 half: Morton is below natural (held); treelet d = 3 has HIGHER node DMD than Morton (7,798 against 5,535 at 128k), missed.

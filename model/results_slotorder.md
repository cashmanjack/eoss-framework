# Slot order timing (2026-12-06, tethys, RTX 4090 GPU 1; predictions: predictions_climb_slotorder.md task 2, committed b54600f before any run)
Code: ttu/rehost/rtnn_reorder.h (C++ port of NodeEntry_1/reorder.py), `--reorder orig|slot|dense|near|rev` in rtnn_host.cu (after every GAS build, every kNN round included, before the tree's addresses and record table are read); driver ttu/bench/Slot_1/run.py. Raw: ~/raw/slot (timestamped).
Orders: orig = OptiX's own tree untouched. slot = CONTROL: same slot order, but nodes and records laid out again in BFS order as every reorder does. dense = most points first. near = nearest the data centre first.
Checks: C++ output byte identical to the Python patch image (1,000 point dump, dense, near, rev). Stage 0 gate (33 kNN cases, 21 with a reorder; 5 + 5 radius cases, 3 reorder ones each) passed on the final binaries before any stage 1 run. Smallest first: one warp hit (594 offered), 128 lane miss ray, one block hit: heap ids and distances equal to orig for every order. Validity check inside the host (each node and record once, parent slots) held for every tree built, including 1M points Porto trees of 11 rounds.

## Candidate sets against OptiX, first 1,024 queries (1,000 is not a lane multiple: 8 blocks x 4 warps), kNN round 1 radius, every offered point stored, same process OptiX reference
| input | order | queries where ours and OptiX differ | sessions per query | OptiX candidates per query |
|---|---|---|---|---|
| uniform 262,144 | orig, slot, dense, near | 0, 0, 0, 0 | 5.459, 5.459, 5.471, 5.464 | 5.44 |
| Porto 1M | orig, slot, dense, near | 0, 0, 0, 0 | 11.209, 11.209, 11.228, 11.229 | 17.49 (43 queries over the 64 cap, equal in both) |

## Exact kNN K 16, end to end (whole search, growing radius), RTX 4090 GPU 1, warm, median of 10 searches, 2 processes per row (order alternated), exact vs CPU: 0 wrong in every run
| input | order | rounds | sessions / query | candidates / query | traversal launches ms (per process) | vs orig | vs slot control |
|---|---|---|---|---|---|---|---|
| uniform 262,144 (queries = points) | orig | 3 | 92.03 | 119.45 | 1.410, 1.415 | | |
| | slot | 3 | 92.03 | 119.45 | 1.490, 1.419 | +3.0% | |
| | dense | 3 | 92.04 | 119.45 | 1.413, 1.404 | -0.3% | -3.2% |
| | near | 3 | 92.05 | 119.45 | 1.519, 1.517 | +7.5% | +4.4% |
| Porto 1M, 65,536 queries | orig | 11 | 36.39 | 61.16 | 4.165, 4.170 | | |
| | slot | 11 | 36.39 | 61.16 | 4.506, 4.505 | +8.1% | |
| | dense | 11 | 36.43 | 61.16 | 4.351, 4.353 | +4.4% | -3.4% |
| | near | 11 | 36.42 | 61.16 | 4.536, 4.531 | +8.8% | +0.6% |
Whole search time (ms, same rows): uniform orig 10.0, 10.1; Porto orig 23.6. A reorder is a host step here (copy the tree down, parse, write back): +80 to +130 ms on uniform, +600 to +880 ms on Porto per search, so every reordered search total is far worse. Not a property of the idea (a device builder would be needed), only of this port.
The first search of each process is discarded. Uniform slot control varies 1.490 against 1.419 between its two processes (5 percent), so the uniform dense and near comparisons against it are uncertain; Porto repeats to 0.03 percent.

## Radius search (F551 sizes, every neighbor stored), warm, median of 10 launches, 3 processes per row, exact vs OptiX on every query (full neighbor lists) and neighbor counts equal to the CPU
| input | order | sessions / query | neighbours / query (CPU) | OptiX candidates / query | ours ms (3 processes) | median vs orig |
|---|---|---|---|---|---|---|
| uniform 262,144, r 0.021 | orig | 19.335 | 10.92 (10.92) | 22.03 | 0.31256, 0.31320, 0.31264 | |
| | slot | 19.335 | 10.92 | 22.03 | 0.31277, 0.31238, 0.31330 | +0.0% |
| | dense | 19.339 | 10.92 | 22.03 | 0.31482, 0.31446, 0.31526 | +0.7% |
| | near | 19.336 | 10.92 | 22.03 | 0.31570, 0.31536, 0.31491 | +0.9% |
| Porto 1M, 65,536 queries, r 4.29e-6 | orig | 11.954 | 15.27 (15.27) | 20.00 | 0.15706, 0.15736, 0.14734 | |
| | slot | 11.954 | 15.27 | 20.00 | 0.15421, 0.15534, 0.15389 | -1.8% |
| | dense | 11.967 | 15.27 | 20.00 | 0.15883, 0.14821, 0.15755 | +0.3% |
| | near | 11.959 | 15.27 | 20.00 | 0.15458, 0.15422, 0.15480 | -1.6% |
Porto launches are 0.15 ms and vary by 7 percent between processes, so differences below that are not resolved.

## Early stop in the kernel (question, not measured)
Our kNN kernel has no early stop: it keeps asking for sessions until the unit says the traversal is over, so slot order only changes WHICH leaves are met first, never how many (sessions and candidates per query above are equal to within 0.1 percent for every order). An exact stop against the current 16th distance needs a lower bound on the distance of every point not yet returned. The unit returns leaf items only; the waiting nodes stay in its state, so the kernel has no box to bound them with. The only sound bound is the round radius (a returned or waiting point has its box around the query, so it can be at any distance from 0 up), and that bound is no better than the host's stop rule. A software bound would need the kernel to read the waiting node boxes from memory (node entries name a node address, F664, F670), a new design, not a small variant. I did not add a variant. Inferred from the design, no run.

## Predictions scored (predictions_climb_slotorder.md)
- T1 (builder machinery scales to 1M point trees, valid for every order): held (60 percent).
- T2 (same candidate set as OptiX, original and reordered): held, 0 of 1,024 queries differ on both inputs, all orders (70 percent).
- T3 (sessions change under 5 percent: held, at most 0.1 percent; time under 5 percent: MISSED, near +7.5 and +8.8 percent, dense Porto +4.4 percent; "near helps by more than 5 percent": did not happen, it is the slowest). Most of that difference is the layout control (slot), not the order: against the control dense is 3.4 percent faster on Porto, near equal (+0.6).
- T4 (radius search changes under 5 percent): held, at most 0.9 percent on uniform, Porto within its 7 percent noise (75 percent).
- T5 (exactness on every reordered tree): held, 0 wrong in every kNN run (85 percent).

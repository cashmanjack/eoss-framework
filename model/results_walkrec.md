# Traversal reconstruction from session words (Task 1) (2026-12-06, tethys, RTX 4090 GPU 1; CPU analysis of captured words)
Predictions: predictions_walkrec.md (738468b). Runners ttu/bench/WalkRec_1 (capture.py, load_raw.py, recon.py). Raw notes/tethys/walkrec/uni.

## What was captured, and the stop
Stage 0 gate (4 cases) passed, hit and miss rays and 32 and 512 query launches ran first. Capture: one warp, 32 queries per launch (setup3 --resume 80 --cands 1), uniform 1M points, K 5 boxes, +z, F649's 40,960 queries.
Chunks 0 to 408 ran (13,088 of 40,960 queries). Chunk 409 died on the host with exit -11 before its output file was written; the GPU was idle and clean afterwards. At that moment the home quota was exceeded (49,708 MB of 49,708 hard limit; 44,750 MB a few minutes later), so a failed write is the likely cause, not shown. Per the stop rule I did not retry the chunk (an automatic permission check also refused the retry). Porto 1M / 65,536 was NOT captured. Capture of the rest needs your go.
An earlier capture started by mistake (its stop and restart left 56 duplicate raw files of chunks 0 to 55; identical content, kept).

## Results, uniform 1M, 13,088 queries (first 409 chunks), 297,199 sessions (22.7 per query)
- Leaf slot sequence from the words (candidate record address mapped to its slot through the DFS record order) equals the CPU walk with exact boxes (slot order, F528) on 11,217 queries (85.7 percent).
- All 1,871 other queries (14.3 percent): the CPU sequence is a subsequence of the words' sequence, i.e. the unit entered extra slots and nothing else differs. No query misses a slot, none has a different order. 2,054 extra slots, 2,030 with the point outside the decoded box (F652's effect), 24 (1.2 percent) with the point inside the box (unexplained). With the extras removed the sequences are equal on every query.
- Listed leaf items in the pending words equal the leaves the unit returned next in 297,199 of 297,199 sessions.
- Nodes: the nodes needed to reach the returned slots (ancestors) come out in the CPU walk's order on every query (follows from the leaf order, not an independent test). They are 193,920 of the CPU walk's 239,289 node reads; the other 45,369 (19.0 percent) are dead ends, not observable from the words (98 of them named in a pending entry).
- NOT reconstructed: the node entries of the pending words. Read with F524's layout (address / 128, cursor) they name valid nodes of this tree, but only 3.4 percent of 336,061 entries are nodes the CPU walk enters, they lie in other parts of the tree (their parent boxes do not hold the point), and the list plus parent climb rule rebuilds the remaining sequence in 9 percent of sessions (list alone 12 percent), 0 queries fully. So F524's reading does not carry over to an OptiX built tree of this size; what those entries are is not known. Bit 31 of the first pending word is set in 94 percent of sessions, so it is not a "climb needed" flag as read.
- Not tried: the pending list of 3 and climb as a CPU model (needs the entry meaning first).

## Predictions
W1 held (85.7 against about 85). W2 held (all differences are extras). W3 held. W4 missed (state not rebuilt). W5 held (dead ends 19 percent).

# Node entry format (follow-up, 2026-12-06, tethys RTX 4090 GPU 1). Predictions: predictions_walkrec.md, "Follow-up" (committed first)
Stage 0 gates passed for every build; one warp; no fault, no hang; raw notes/tethys/walkrec/s* and notes/tethys/travnode.
**A. OptiX built trees of growing size** (uniform N points, box radius 0.0134 (1e6/N)^(1/3), +z, 64 queries, one warp, host driven resume with --cands). Share of node entries (F524 reading: address / 128, cursor) that name a node the exact CPU walk enters, and sessions whose remaining visit order the F524 decode (listed leaves + node entries + parent climb from the last entry) rebuilds exactly:
| N | tree levels (nodes) | node entries | entries in the query's CPU walk | sessions rebuilt exactly (list + climb) | leaf sequence exact |
|---|---|---|---|---|---|
| 100 | 2 | 793 | 100 % | 819 of 822 | 60 of 64 |
| 1,000 | 3 (103) | 1,126 | 67 % | 625 of 1,035 | 57 of 64 |
| 10,000 | 4 (970) | 1,247 | 27 % | 344 of 1,143 | 56 of 64 |
| 100,000 | 5 | 1,380 | 12 % | 191 of 1,222 | 52 of 64 |
| 1,000,000 (13,088 queries) | 6 | 336,061 | 3.4 % | about 9 % | 85.7 % |
So E1 held only for N = 100 (2 levels): the decode degrades smoothly with the number of levels, E2 held. The listed leaf items equal the next returned leaves in every session at every N.
**B. The hand built trees of F520 (Trav_sem), rerun here** (n01, n04, depth2, depth3, wide3, sibs8, nested; 32 single rays each, up to 7 nodes and 3 levels, own GAS patch): the F524 decode rebuilds the remaining visit order exactly in 100 % of 1,017 answers with the climb (list alone: 100 % except wide3, 172 of 229). So F524 reproduces on hand built trees on this GPU.
**C. What I could not find.** On OptiX trees with 3 or more levels many node entries name valid nodes that the point is not in (their parent slot box misses the point by tens of grid units), mostly nodes of the last internal levels, often siblings of the current node (example, N = 1,000: the candidate sits in node 58; the exact walk's pending nodes are 60, 61 and 8; the entries name 58, 59 and 8). Tested and rejected: a constant address shift, lane mixing, the entry being a child block base, entry = node plus its later siblings, other starting points for the climb. Not explained; a hand built tree with the same fan out and OptiX's node layout (children of one node not in slot order, empty slots, the parent slot fields) is the next test.
**Statement on F524 and F534** (plain): F524 (the returned words read as a short list plus a climb through the stored parent slot) holds on hand built trees of up to 3 levels (here and in F524) and on OptiX built trees of 2 levels; it does not hold on OptiX built trees of 3 or more levels. F534's rule (the climb bit appears exactly when more than three nodes wait) was derived on hand built trees only and has NOT been checked on OptiX trees here: with entries that do not match the pending nodes, the count of waiting nodes cannot be read from these words. Treat both as hand built tree results until the rule behind the larger trees is found.

# Full capture (follow-up, 2026-12-06, tethys RTX 4090 GPU 1; stage 0 gate passed, one warp launches of 32 queries, no fault, no hang; chunk 409's earlier crash did not repeat)
Raw notes/tethys/walkrec (chunks 0 to 408), notes/tethys/walkrec_raw_20261206.tgz (rest of uniform and Porto, 60 MB, extracted copy equal to the originals, sha256 equal after copy), words_uni_full.npz, words_porto_full.npz. Quota 45.2 GB before and 45.3 GB after (raw went to /dev/shm first).
| | uniform 1M points, K 5 boxes, +z, F649's 40,960 queries | Porto 1M points, r 4.29e-6, +x, first 65,536 file queries |
|---|---|---|
| sessions per query | 22.7 (930,596) | 12.0 (783,639) |
| leaf slot sequence equal to exact CPU walk | 35,155 (85.83 %) | 65,485 (99.92 %) |
| CPU sequence is a subsequence of the words (extra slots only) | 5,805 queries, 6,321 extra slots (6,256 outside the decoded box, 65 inside) | 13 queries, 13 extra slots (all outside the box) |
| words are a subsequence of the CPU sequence (slots missing) | 0 | 38 queries, 212 slots, ALL with 81 sessions: cut by the host path's 80 round limit |
| other differences (order, other set) | 0 | 0 |
| listed leaf items equal the leaves returned next | 930,596 of 930,596 | 783,604 of 783,639 (the 35 are in the 38 cut queries) |
| CPU node reads that are dead ends (not in the words) | 19.1 % of 750,157 | 5.7 % of 709,954 |
| node entries that name a node of the query's CPU walk | 3.4 % of 1,051,909 | 0.5 % of 736,668 |
| sessions whose remaining order is rebuilt by list + climb | 88,000 of 930,596 (9.4 %), 0 queries | 133,307 of 783,639 (17 %), 15,875 queries |
The uniform words list 889,799 answered slots, the number F652 found. W1 held (85.8 %) for uniform and was beaten for Porto (99.9 against 60 to 80). W2 held. W4 missed (see the node entry section).

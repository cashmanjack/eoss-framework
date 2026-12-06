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

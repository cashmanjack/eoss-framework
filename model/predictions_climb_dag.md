# Predictions: does the stored parent climb explain the shared child (F712) short rays? (2026-12-06, triton, CPU only, written before any new analysis of the share2 and share sessions)
Data: F712 raw runs (notes/dag2: s2_set, share_set, share_one; 32 +x rays, one warp, every session's words logged), GAS dumps of the same process (/dev/shm/dag2). RTX 6000 Ada GPU 1 runs already done; no GPU run in this task.
Why the old model C failed (read in the code, not yet tested): it climbs at EVERY node end in SLOT order and resumes by ordinal. F524/F664 say the unit visits children in DISTANCE order, keeps up to 3 pending entries (nodes with cursor, leaf items), and climbs through the stored parent only when the list is empty and the climb flag is set. In a plain tree both give the same walk, so the 9 rays that equal the edited graph's list say nothing about the climb.
Models to test on the 16 rays crossing both nodes (share2) and the rays of share:
- M1: pure climb at every node end, distance order (C fixed).
- M2: pending list of 3 entries (node entries only), oldest dropped on overflow, climb through stored parent (stored slot, distance order) when the list is empty and the flag is set.
- M3: read the logged sessions directly: for the 3 short rays find the first session where the unit's pending words differ from the edited graph walk, and name the cause (flag, stored parent of the shared node, dropped entry).
Predictions (percent):
- T1 M1 reproduces the record count of all 3 short rays AND the 9 rays equal to A: 10. (it climbs everywhere, so it also shortens rays that the unit did not shorten)
- T2 M2 reproduces the 3 short counts and keeps the other 13 rays: 35.
- T3 M3: in all 3 short rays the first divergence is a climb out of the shared child block into P1 (stored parent), not a drop of the entry: 60.
- T4 "resumes through the one stored parent" explains the 3 short rays as a statement (not as a full model): 65. Explains the 121 session ray of `share`: 35.
- T5 No full model that also predicts which rays climb is found (the flag rule is unknown, F669): 70.

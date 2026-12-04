# Results: the reorder code (2026-12-04, triton, code read only). Predictions model/predictions_ser2.md. Drivers ttu/bench/Trav_ser/run.py, calls.py
One OptiX launch per pipeline on GPU 1 with 256 KB of live code read (one window more than F523). Plus an offline read of the compiled reorder raygen in our own OptiX cache. No TTU code of ours. NVIDIA code stays private.

## What the program side of a reorder is
The compiled reorder raygen is split into states: a setup, four continuation states, and two helpers that PACK the ray's live values before the reorder and RESTORE them after. The pack helper reads the lane id, pairs lanes by lane shuffles and writes 256 bit records to global memory. None of these functions holds a traversal unit instruction (traversal itself is a separate function).

## The live pipeline
- All 81 unit instructions in the reorder pipeline's 256 KB (predicated ones counted) lie in byte identical copies of the 19 slot traversal group (3 copies) or of the 8 slot short sequence (3 copies). No other sequence.
- Its direct calls go to the traversal function (the same instruction sequence as in the other two pipelines) and to math helpers (64 bit division and similar). The one callee only the reorder pipeline has is a 64 bit signed division. The old window's out of range call targets were exactly these.
- 26 calls go through a register and could not be followed.

## Answer
No traversal unit instruction appears in the reorder program's pack, restore or state functions, nor anywhere in the live code except the ordinary traversal sequences. The routine that actually regroups the threads was NOT identified (it is reached through register calls or lives in the scheduler code, which I did not separate out), so "the reorder routine uses no unit instruction" is shown only in this form: whatever it is, if it lies within the 256 KB read it does not use a unit instruction outside the traversal sequences.

## Predictions
Q1 half: the targets are readable, but they are not reorder code. Q2 held for what could be followed. Q3 held for the reorder pipeline (the optixTrace pipeline also holds its known 11 slot sequence).

## Limits
One triangle, one launch; code outside the 256 KB below our module not seen; indirect calls not followed; SM89 triton only.

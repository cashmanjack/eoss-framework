# Results: stale data after a refit (2026-12-04, triton, GPU 1). model/proposal_ttucctl.md Test B. Predictions model/predictions_refit.md
Driver ttu/bench/Cctl_1/refit_run.py. No fault, no hang, no sibling timeout; stage 0 first; both build variants matched the plain two session build on a hit and a miss ray. Raw notes/refit (private).

## Answer
Yes. Without TTUCCTL, a second session in the same kernel returns the OLD answer after the structure was refitted under it: 10 of 10 launches in every arm, writer on the TPC sibling, on another TPC, or on the TTU's own SM; tri1 (moved along z, moved out of the way) and a 144 triangle grid; also when only node words or only leaf words were written. With one TTUCCTL.IVALL by the TTU warp between the sessions, the new answer: 10 of 10 in every arm where the written words can change the answer.

| arm (every writer placement) | no TTUCCTL | TTUCCTL |
|---|---|---|
| control, unchanged bytes rewritten | old | old |
| all changed words | old | new |
| node words only, moved out of the way | old | new (miss, 1,236 cycles) |
| leaf words only, moved out of the way | old | new (miss, 1,537 cycles) |
| leaf words only, moved along z | old | new |
| node words only, moved along z | old | old (this change cannot alter the answer) |
| OptiX's update build between two launches of one process | new (launches 2 to 4) | not needed |

So both node data and triangle data are kept and not refreshed by ordinary stores, even stores by the same SM; TTUCCTL refreshes both. The stale second session costs 782 cycles (warm), the refreshed one about 1,590 (as a cold one, F162).

## What the "refit" is here
The words are exactly those OptiX's update build produced for the moved vertices (header 6, node 2 to 26, leaf section 3 to 32 words; layout unchanged), stored between the two sessions by a plain block. The update build itself was NOT run while the traversal kernel was resident (F87). Between launches it was run for real, and nothing stale was seen.

## Practical reading
A kernel that traces, lets the structure be rewritten (refit or rebuild by its own GPU code) and traces again must issue TTUCCTL in between. With the usual launch per frame, nothing is needed (as tested).

## Predictions
S1 to S7 held.

## Limits
One TTU warp, same ray, about a microsecond between the sessions; whether the old data can be evicted by other traffic or a fence (CCTL.IVALL of ordinary loads, F159) was not tested here. Only the TTU warp's own TTUCCTL; the sibling form (F161) not repeated. Which storage holds the stale data (unit, L1) is not identified. Instance level structures not tested.

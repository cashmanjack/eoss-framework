# F248, F249 and F259 redone on the corrected comma files (2026-12-03, written before any of these runs)

Data: arkRc_*.csv (F516). Builds, flags and radii as the originals. Every run that returns lists is checked: points and queries equal the source file, and 5,000 sampled queries against a kd tree of the source. The stub returns no lists, so it has no exactness check.

Scope added to what was asked, because "no winner changes on all 24 cells" needs it: partitioning also on the other cells that hubs wins now and that F248 never partitioned (3DRoad K 5, 50, 128; bunny K 5, 50, 128; Gowalla K 5). hubs is rerun beside every cell tested. Blackwell spheres cannot be tested here (triton is Ada) and were never run on these 24 cells (F432 used synthetic sets on a 5090).

A flip: the order of hubs against the best RT method (RTNN or TrueKNN) in a cell changes. RT wins 11 cells now, hubs 13.

Predictions:
- Q1 (F249 stub, nine cells): RTNN search time with the free callback between 0.7 and 1.3 of the real build where search is over 5 ms; no flip.
- Q2 (F249 register heap, K 5, three sets): identical distance lists; search 0.9 to 1.1 of base; no flip.
- Q3 (F248 and extension, partitioning): Gowalla K 50 and 128 and Glove 3D K 50 and 128 between 0.8 and 3 times faster, none flips; no flip in the added cells either. 3DRoad K 5 (hubs ahead by about 5 percent) is the one I am least sure of.
- Q4 exactness at least 98 percent (coincident points excluded) wherever lists are returned.
- Q5 (F259 on the three sets): variant S at 2 percent puts at most 3 of 9 cells inside a factor 2; its winner call is right in at most 6 of 9; variant D at 10 percent is right in more cells than S.

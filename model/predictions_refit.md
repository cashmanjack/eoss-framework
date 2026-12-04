# Predictions: stale data after a refit (2026-12-04, triton, GPU 1, written before any timed or TTU run of this test)
Design: model/proposal_ttucctl.md Test B. Driver ttu/bench/Cctl_1/refit_run.py, setup3 --refit / --refit-mode / sibling mode 10.
Offline so far (no TTU run): a refit of tri1 changes 6 header, 2 node and 3 leaf section words; of grid:144, 6, 26 and 32. OptiX answers: t 1.0 before; 1.5 after z + 0.5; miss after x + 10.
The words written between the two sessions are the ones OptiX's update build produced (control: the unchanged bytes). Writer on the TPC sibling, another TPC, or the TTU's own SM. 10 launches per arm. TTUCCTL = one by the TTU warp between the sessions (F162 form).
Reading: second session gives the old answer = stale; the new answer = fresh.
S1 Controls (write unchanged bytes): old answer in every launch. (95 percent)
S2 No TTUCCTL, writer another TPC, all words: stale (old answer) in at least 9 of 10. (75 percent)
S3 Same, writer on the sibling: stale in at least 9 of 10. (60 percent)
S4 Same, writer on the TTU's own SM: stale in at least 9 of 10 (node data held by the unit, which an ordinary store does not reach). (50 percent)
S5 With TTUCCTL: new answer in every launch of every arm. (80 percent)
S6 An OptiX update between two separate launches, no TTUCCTL: new answer. (95 percent)
S7 tri1 moved out of the way, node words only or leaf words only: with TTUCCTL each gives a miss; without it, both give the old hit. (55 percent)
Not run: an OptiX update while our kernel is resident (F87).

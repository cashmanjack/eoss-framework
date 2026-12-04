# Predictions: rescheduled inner loop (step 1 of results_occ.md) (2026-12-04, triton, GPU 1, written before the build exists)
Base: F544 fix 3. Change: only the inner loop of the distance test (build_rtnn.py --sched): stalls taken from nvcc's schedule of the same sequence (arithmetic chain 4, 5 before the predicate set, 13 from a predicate to an instruction guarded by it), independent bookkeeping moved into the gaps.
Fixed stalls of the inner loop: 102 now, about 54 after. check_seq rules unchanged.
Predicted launch time change against the base, same process type, medians of 3:
- Porto trajectory order: 8 to 18 percent faster. Porto Morton order: 6 to 16 percent faster. (60 percent each)
- Uniform 262,144: within 3 percent. (75 percent)
Rule for step 2 (Jack): only if both Porto orders improve by at least 8 percent and uniform does not get worse (taken as: not slower by more than 1 percent).

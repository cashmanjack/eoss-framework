# Results: four candidates per iteration, step 2 (2026-12-04, triton, GPU 1). Prediction model/predictions_quad.md. Driver ttu/bench/Step1/run.py (STEP=2)
build_rtnn.py --fix 3 --sched --quad. New check_seq rules L4q (diff notes/check_seq_quad_20261204b.diff): exactly four neighbour stores, each through its own address pair, data register and predicate; each pair written only by copies of the cursor and of its high word. Five tampered builds are rejected; the builds of fixes 0 to 3 still pass.
Exact: every query's neighbour count, and its set where it has at most 64, equals the harness OptiX launch (uniform also the CPU), including a set with 325 neighbours per query (counts only; the stored first 64 are checked by the stage 0 injected cases).

## Launch ms (medians of 3 processes)
| input | fix 3 | step 1 | step 2 | step 2 vs step 1 | harness OptiX | RTNN launch event, order kept / sorted |
|---|---|---|---|---|---|---|
| uniform 262,144 | 0.325 | 0.323 | 0.355 | +9.4% (slower) | 0.368 | 0.485 / 0.310 |
| Porto, trajectory | 0.166 | 0.152 | 0.121 | -20.3% | 0.342 | 0.228 / 0.228 |
| Porto, Morton | 0.179 | 0.163 | 0.134 | -18.0% | 0.416 | 0.245 / 0.228 |
RTNN runs and caveats as in results_sched4.md (it stops at 50 neighbours). Fix 3 column: the base measured in the step 1 session.

**Step 2 helps only clustered data and costs uniform data 9 percent.** On uniform inputs a run has 1.2 candidates on average, so the three extra loads and tests are wasted. Which build to use depends on the data; no single one is best.

## The stage 0 fault
The first quad build faulted in stage 0 (no traversal unit instructions): an illegal memory access. The copies of the store address high word read R117 one cycle after it was written. Fixed with a wait; stage 0 then passed for every case and stage 1 followed. check_seq did not and cannot see this: it checks no data hazards.

## Predictions
Porto held (20 and 18 percent). Uniform MISSED (predicted within 3 percent).

## Limits
One radius per input. Uniform 262,144 and Porto 65,536 queries. One GPU. The stall counts are taken from nvcc's schedule and from results being exact, not from a documented latency table.

## Correction (2026-12-04, F551)
The RTNN times here come from our instrumented RTNN build. A build without that code is 23 to 53 percent faster, so every comparison with RTNN above overstates our lead. See results_fair.md.

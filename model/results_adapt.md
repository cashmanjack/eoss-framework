# Results: stage gate, full exactness, per launch kernel choice, RTNN under the same query order (2026-12-04, triton, GPU 1)
Predictions model/predictions_adapt.md, committed first (0d70194). Driver ttu/bench/Adapt_1/run.py. Selector ttu/rehost/choose.py. Raw on local scratch (private). No hang. No fault in a stage 1 run.

## 1. Stage gate (ttu/config/stagegate.py)
Both launch wrappers refuse a stage 1 build without a marker for that exact file hash. Only suite() writes a marker: it deletes any old one, runs every stage 0 case itself and writes only if all pass; each stage 0 binary must differ from the stage 1 binary only by NOPs in place of traversal instructions and the round count.
Tested: refused without a marker (both wrappers); wrong twins rejected; a suite with a failing second case wrote nothing.
Not covered: a host binary run by hand. Old hand edited variants with no stage 0 twin are now refused. tethys shares this tree, so its runs are gated too.
The version in commit 0d70194 had a wrong import in the twin check (it could only fail, not pass); fixed before any marker was written.
set -o pipefail added to 90 shell scripts under ttu, bittu and notes; syntax checked, not rerun.

## 2. All neighbors
New option --cap N (builder and host): the neighbor ids stored per query, ours and OptiX. With N above the largest count, the id sets of EVERY query equal OptiX on all four inputs, both query orders, both builds. Largest counts: uniform 29, Porto 340 (2,481 queries over 64), Gowalla 835 (1,711 over 64), Glove 3D 97 (786 over 64). Uniform is also compared with the CPU; the clustered inputs are not.
Stage 0 caught a bug in my host change: the output buffer was still sized 96 words per lane while a cap of 256 needs 260. 2,582 wrong lanes, no fault; the gate wrote no marker. Fixed and every suite rerun.
The cap builds are separate binaries (cap immediate and record size differ from the timed 64 cap builds).

## 3. Kernel choice (spread of in radius counts, 1,024 queries; step 2 if p99 / median >= 3)
| input | spread | pick |
|---|---|---|
| uniform 262,144 | 1.7 | step 1 |
| Porto | 15.0 | step 2 |
| Gowalla | 22.6 | step 2 |
| Glove 3D | 6.7 | step 2 |
Radius for Gowalla and Glove 3D: mean 15 neighbors (rule in the predictions). Gowalla and Glove 3D are the only inputs the rule was not already informed by.

Launch ms, medians of 3 processes; the pick in bold:
| input, order | step 1 | step 2 | step 2 vs step 1 | harness OptiX |
|---|---|---|---|---|
| uniform, file | **0.323** | 0.352 | +9.0% | 0.367 |
| uniform, RTNN | **0.2675** | 0.2673 | -0.1% | 0.244 |
| Porto, file | 0.154 | **0.121** | -21% | 0.342 |
| Porto, RTNN | 0.137 | **0.108** | -21% | 0.350 |
| Gowalla, file | 0.315 | **0.287** | -8.9% | 0.727 |
| Gowalla, RTNN | 0.299 | **0.288** | -3.7% | 0.653 |
| Glove 3D, file | 0.167 | **0.162** | -2.7% | 0.243 |
| Glove 3D, RTNN | 0.181 | **0.169** | -6.7% | 0.293 |
The pick is the faster build in 7 of 8 and a tie in the eighth (uniform in RTNN order). The gain on Gowalla and Glove 3D is small (3 to 9%).
Cost of the estimate: 0.11 to 0.21 s on the CPU (Python, grid over all points), several hundred launches' worth. It only pays if the choice is reused. Chosen once per input from file order.

## 4. Against RTNN, same query order
RTNN's order was read from its own query dump and applied to our queries (a permutation of ours, checked). Sort time is in no number. RTNN = its launch event; K 50 stops a query at 50 neighbors; "all" = K above the largest count.
| input | ours, 64 stored (counts all) | ours, all stored | RTNN K 50 | RTNN all | RTNN all / ours all |
|---|---|---|---|---|---|
| uniform | 0.2675 | same build | 0.319 (1 of 5 runs at full clock) | 0.319 (K 64) | 1.19 |
| Porto | 0.108 | 0.114 | 0.220 | 0.528 | 4.6 |
| Gowalla | 0.288 | 0.305 | 0.564 | 1.02 (2 of 5) | 3.4 |
| Glove 3D | 0.169 | 0.176 | 0.285 | 0.351 (3 of 5) | 2.0 |
Against K 50 (RTNN does less work on the clustered inputs): 1.19, 2.0, 2.0, 1.7.
**The harness OptiX launch beats ours on uniform in RTNN order (0.244 against 0.2675, 1.09 times),** although it also counts candidates. RTNN's own program is not the fastest OptiX form of this search.
RTNN order against file order, chosen build: uniform -17%, Porto -11%, Gowalla +0.5%, Glove 3D +4%.

## Predictions
Held: A1, A4. A3: 7 of 8 and a tie. A2: Gowalla held, Glove 3D MISSED (2.7%). A5 MISSED (uniform 17%, not 25%; Porto 11%; Glove 3D got slower). A6 MISSED on uniform only (1.19, said 1.2). A7: MISSED on Porto (2.4 times), held elsewhere.

## Limits
One radius per input; 65,536 queries (uniform 262,144); one GPU; RTNN runs below full clock are dropped; harness OptiX is not a clean reference; the selector threshold was not varied.

## Correction (2026-12-04, F551)
The RTNN times here come from our instrumented RTNN build. A build without that code is 23 to 53 percent faster, so every comparison with RTNN above overstates our lead. See results_fair.md.

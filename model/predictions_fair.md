# Predictions: fair baselines and a GPU sample for the kernel choice (2026-12-04, before any build or run of these)

## 1. Fair baselines
Inputs as in results_adapt.md (uniform 262,144; Porto, Gowalla, Glove 3D with 65,536 queries), file order and RTNN's query order, every neighbor stored everywhere.
Times (launch, CUDA events):
- ref-pay: our OptiX reference with the radius test of the kernel, no candidate counter, neighbor count in a payload register, all ids stored.
- ref-mem: the same with the count kept in global memory (the harness reference without its candidate counter).
- step 1 and step 2: our kernel, cap builds (all ids stored). Same process, same GAS as the references.
- RTNN: no cap; a build with ONLY build compatibility edits and the launch timer (no probe code). The instrumented build used so far is timed beside it.
Lead over RTNN is split as a product: RTNN / ref-pay (RTNN's own overhead, including its own tree and buffer layout) x ref-pay / step 1 (rehosting) x step 1 / step 2 (the step 2 change).

Predictions:
- B1: ref-pay is 0 to 15 percent faster than ref-mem; both are 5 to 30 percent faster than the counting harness reference.
- B2: ref-pay / step 1 in RTNN order: uniform 0.75 to 0.95 (OptiX wins), Porto 1.8 to 3.0, Gowalla 1.6 to 2.5, Glove 3D 1.1 to 1.7.
- B3: RTNN / ref-pay is 1.2 to 1.8 on every input and order.
- B4: the probe free RTNN is within 10 percent of the instrumented one.
- B5: step 1 / step 2 is as in F550 (not a prediction: uniform at or below 1.0, clustered 1.03 to 1.27).

## 2. Kernel choice from a GPU sample
One OptiX launch of 1,024 queries evenly spaced over the launch's queries, with the existing candidate counting intersection program (no traversal unit code of ours).
Rule, fixed here: S = p99 / max(median, 1) of candidates per sampled query; S >= 3 picks step 2, else step 1 (the threshold of the CPU rule, not tuned).
- C1: same pick as the CPU rule on all four inputs in both orders.
- C2: the sample launch takes under 0.1 ms after the first one; the whole choice (gather, launch, read back, percentiles) under 1 ms.
- C3: the first sample launch of a process costs several times a later one.

# Blind tool dry run 3 (2026-12-05, triton, RTX 6000 Ada, GPU 1, written before any step runs). DRY RUN: both sets were measured before; nothing here is a blind result.

Sets: u100000 (100,000 uniform points) and Porto 1M, queries = points. RTNN and Arkade K 50, TrueKNN and kNN K 16. Rule revisions 2.11 and 2.12. Preflight, then the ten steps.
- E1: preflight passes on both sets; all ten steps complete on both. Most likely failure if any: the primary measure step on Porto (its TrueKNN, Arkade and kNN parts have never run on the full set through the tool).
- E2: u100000: CPU predictions equal the last dry run's (v210) within 0.1 percent; measured RTNN, TrueKNN and Arkade within 10 percent of v210's.
- E3: the v1-S row is valid on both sets (positive callback cost): u100000 d_S between 0 and 5, Porto between 4 and 10. Its prediction is above the uncalibrated v1 prediction.
- E4: Porto: the kNN mode RTNN runs stay below full clock again and are now kept and flagged; v3 (primary) ratio inside 0.5 to 2.
- E5: R2 measured: u100000 3.0 to 3.8; Porto (queries = points) 1.1 to 2.0, so the 3.57 constant misses on Porto.

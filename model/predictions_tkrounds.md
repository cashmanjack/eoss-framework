# Predictions: TrueKNN Porto "20 rounds predicted, 16 run" (2026-12-05, triton, RTX 6000 Ada, GPU 1; written before the rerun)

Already seen in the stored dry run file: the 16 parsed rounds are rounds 5 to 20. Hypothesis: the program ran 20 rounds like the replay; the tool's line parser accepts only radius digits and dots, and the radii of
rounds 1 to 4 (below 1e-4) print in exponent form. So it is not K, size or starting radius.

- K1: one run on Porto 1M (K 16, r0 7.62939e-06) prints 20 RND lines; lines 1 to 4 have exponent radii.
- K2: rounds 1 to 4 add 3 to 20 ms to the 60.8 ms sum (measured/predicted then 0.85 to 1.1 instead of 0.82).
- K3: the calibration is off too (it divides the callback cycles of rounds 5 on by the replay box hits of rounds 1 on). Parsed correctly, cycles per box hit changes by more than 10 %.

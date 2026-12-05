# TrueKNN Porto "20 rounds predicted, 16 run" (2026-12-05, triton, RTX 6000 Ada, GPU 1). Not blind. OptiX only, no fault.

Predictions: predictions_tkrounds.md. Code: ttu/bench/ArkMiss_1/tkrounds.py. Porto 1M, queries = points, K 16, r0 7.62939e-06.

**The program ran 20 rounds, as replayed. The tool dropped rounds 1 to 4**: their radii (below 1e-4) print in exponent form and the parser accepted digits and dots only. Not K, size or starting radius.

| | rounds parsed | GT span sum ms | cycles per replay box hit (calibration sample, 3 runs) |
|---|---|---|---|
| old parser | 16 (5 to 20) | 60.15 | 879.2 to 879.7 |
| all lines | 20 | 73.19 | 842.0 to 842.9 |

(Sum: one full run. Sample: 20,000 points, 18 rounds, 14 parsed before.)
Fixed as rule revision 2.14 (a tool fix), which also refuses a run whose parsed rounds are not 1 to n. Checked on the saved outputs of these runs and on one with a line removed (refused). The calibrate and measure steps were not rerun.
Effect on dry run 3's TrueKNN Porto row (0.82), POST HOC: with the missing 13 ms the measured side is about 73.8 ms against the old prediction 74.5 (about 0.99); the prediction also moves with the calibration (-4 % in cycles per box hit), not recomputed.
The uniform set (all radii above 1e-4) is unaffected.

Predictions: K1 HELD. K2 HELD (13.0 ms). K3 MISSED (4 % change, predicted more than 10 %).

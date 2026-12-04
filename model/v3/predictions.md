# Model v3 with replayed counts: form, freeze rule and predictions (2026-12-04, tethys; committed before any count)

Not blind: shaped on 24 cells whose times are known (F615). v1 and v2 stay as frozen.

Counts: for each of the 24 cells, RTNN's own custom primitive GAS (built by RTNN's dump build at the cell's radius on the RTX 4090, OptiX only, nothing timed) is walked on the CPU for 20,000 sampled query points (seed 15): n = nodes whose box holds the point (root included), l = leaf slots whose box holds it, q = primitives in those slots (what the intersection program is called for).

Form (search launch, ms): T = max(T_thr, T_chain) + T_buf
 T_thr = N x (c x mean(n + l) + (a0 + a1 K) x mean(q)) / (SM x CLK); CLK 2.5e9; N = rows; SM = 142 on triton.
 T_chain = max over sampled queries of (n + l) x 301 / CLK. T_buf as v2.
 c = measured saturated cost per box entered: 0.56 (identical rays) or 5.5 (random rays).
 a0, a1 >= 0 fitted: least mean absolute ln error. Quoted expectation: leave one dataset out. Frozen constants: fit on all 24.
Freeze rule: of c = 0.56 and 5.5, freeze the one with the lower leave one dataset out mean absolute ln error; the other is reported only.

Predictions:
- C1: slot primitive counts sum to the point count in all 24 trees.
- C2: mean q is within 3 percent of the recorder's mean calls per query (2026-12-03, tethys) in all 24 cells.
- C3: q / (n + l) is between 1.5 and 6 in most cells; so the assumed nodes (depth + q / 6) were too low.
- C4: leave one dataset out mean abs ln error 0.30 to 0.42, 21 to 23 of 24 within a factor 2: no real change from F615.
- C5: with c = 5.5 the node term is more than 10 percent of T_thr in most cells; chain binds in none.

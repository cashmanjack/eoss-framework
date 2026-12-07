"""F802 part 2: F800 redone with the measured 5090 base replacing the Ada 110 (nothing else changed, nothing fitted to RTNN). Inputs are the printed values of model/analyze_5090_batch11_base.py (saturation 4,194,304 rays, in kernel span basis) and of model/score_5090_batch11.py (q_mean, q_max, ncu kernel and stub, mean C)."""
SM, CLK, N, CBREF, L = 170, 2.5e9, 100000, 1.0110154, 575.
BASES = [('Ada 110 (as scored, F800)', 110.0), ('B_miss measured 13.53', 13.53), ('line intercept (B_hit 20.42 minus one 4.31 candidate) 16.11', 16.11), ('random 1,024 box scene 52.68 (counts about 2 candidates, so an upper bound for q = 0)', 52.68)]
d = {'0.05': dict(qm=95.86, qx=136, C=93.84, ker=0.2944, stub=0.2206), '0.025': dict(qm=15.34, qx=35, C=13.03, ker=0.0728, stub=0.0603)}
for r, v in d.items():
    cbk = max(0.0, (v['ker'] - v['stub']) * 1e-3 * SM * CLK / (N * 1.10 * v['C']))
    print('r %s: kernel %.4f ms, stub kernel %.4f ms = %.0f cycles per query per SM at the form clock; stub model with measured per candidate 4.31: base+4.31 q' % (r, v['ker'], v['stub'], v['stub'] * 1e-3 * SM * CLK / N))
    for lab, b in BASES:
        for kind, per in (('uncal', 4.9), ('cal', 4.9 + cbk - CBREF), ('uncal, measured 4.31 per candidate too', 4.31)):
            thr = (b + per * v['qm']) * N / (SM * CLK) * 1e3; ch = v['qx'] * L / CLK * 1e3; p = max(thr, ch)
            print('   base %-82s %-40s pred %.4f ms kernel/pred %.2f %s' % (lab, kind, p, v['ker'] / p, 'in' if .5 <= v['ker'] / p <= 2 else 'OUT'))
    for b in (13.53,):
        print('   microbenchmark stub line (13.53 + 4.31 q) = %.0f cycles per query per SM against the RTNN stub kernel %.0f' % (b + 4.31 * v['qm'], v['stub'] * 1e-3 * SM * CLK / N))

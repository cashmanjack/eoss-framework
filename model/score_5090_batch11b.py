"""Correction note for F800 (2026-12-06): does the RTNN form (model v1) take the Blackwell memory latency rescale of F409 (L1 45.8, L2 349.3, DRAM 862 against Ada 41, 290, 650)? CPU only, nothing fitted. Inputs are the printed values of model/score_5090_batch11.py (q_mean, q_max, ncu kernel and stub times)."""
SM, CLK, N, CBREF, L = 170, 2.5e9, 100000, 1.0110154, 575.
d = {'0.05': dict(qm=95.86, qx=136, C=93.84, ker=0.2944, stub=0.2206), '0.025': dict(qm=15.34, qx=35, C=13.03, ker=0.0728, stub=0.0603)}
# F409 ratios: (L2-L1) 1.219, (DRAM-L2) 1.424; DRAM/DRAM 862/650 = 1.326, L2/L2 349.3/290 = 1.205
lo, hi = (349.3 - 45.8) / (290 - 41), (862 - 349.3) / (650 - 290)
for r, v in d.items():
    cbk = max(0.0, (v['ker'] - v['stub']) * 1e-3 * SM * CLK / (N * 1.10 * v['C']))
    for lab, s_chain, s_base in (('as scored (no rescale)', 1, 1), ('chain L x1.219', lo, 1), ('chain L x1.424', hi, 1), ('chain L x1.424 AND base 110 x1.424 (upper bound, base is a rate not a latency)', hi, hi)):
        for kind, c in (('uncal', 4.9), ('cal', 4.9 + cbk - CBREF)):
            thr = (110 * s_base + c * v['qm']) * N / (SM * CLK) * 1e3; ch = v['qx'] * L * s_chain / CLK * 1e3; p = max(thr, ch)
            print('r %s %-72s %-5s pred %.4f (chain %.4f binds %s) kernel/pred %.2f' % (r, lab, kind, p, ch, 'yes' if ch > thr else 'no', v['ker'] / p))

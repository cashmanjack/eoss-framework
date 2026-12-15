"""Summary of mem2_repeat.py: mem2_rep_sum.py OUTDIR. Per (R, seed): median and range over the repeats of the single session fills (c: all outputs, o: reduced outputs),
of the two session fills, and of the refetch share (F2 - D) / D with D from each single session build (same repeat)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Memory_4'))
import ncu_parse  # noqa: E402

K = 'l1tex__m_xbar2l1tex_read_sectors.sum'
w = sys.argv[1]
def v(tag, R, sd, rep):
    p = os.path.join(w, '%s_%d_%d_rep%d.csv' % (tag, R, sd, rep))
    return ncu_parse.rows(p)[-1][K] if os.path.exists(p) else None
def fmt(a): return '%.0f (%.0f..%.0f)' % (np.median(a), min(a), max(a))
print('%3s %4s | %-22s %-22s %-22s | %-18s %-18s' % ('R', 'seed', 'D all outputs', 'D reduced outputs', 'F2 two sessions', 'refetch vs all', 'refetch vs reduced'))
st = {}
for R in (1, 4, 8, 16, 24, 32, 48, 96):
    for sd in (2026, 2027):
        c, o, t, rc, ro = [], [], [], [], []
        for rep in range(20):
            x = [v(g, R, sd, rep) for g in ('s0c', 's1c', 's0o', 's1o', 's0t', 's1t')]
            if None in x: continue
            dc, do, f2 = x[1] - x[0], x[3] - x[2], x[5] - x[4]
            c.append(dc); o.append(do); t.append(f2); rc.append((f2 - dc) / dc); ro.append((f2 - do) / do)
        if c:
            print('%3d %4d | %-22s %-22s %-22s | %.2f (%.2f..%.2f)  %.2f (%.2f..%.2f)   n %d' % (R, sd, fmt(c), fmt(o), fmt(t), np.median(rc), min(rc), max(rc), np.median(ro), min(ro), max(ro), len(c)))

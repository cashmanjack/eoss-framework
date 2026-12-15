"""Summary of a clkgap.cu csv: clock64 and globaltimer against the host clock, split by the globaltimer based ratio; gap period and coverage."""
import csv, sys
import numpy as np
r = list(csv.DictReader(open(sys.argv[1])))
c = lambda k: np.array([float(x[k]) for x in r])
host = c('host1_ns') - c('host0_ns'); cyc = c('cyc_b0'); g = c('gt_ns_b0'); ratio = cyc / g
lowm = ratio < np.median([ratio.min(), ratio.max()])
over = np.median(host - g)
print('launches %d, seconds %.0f' % (len(r), (c('host1_ns')[-1] - c('host0_ns')[0]) / 1e9))
for name, m in (('ratio low', lowm), ('ratio high', ~lowm)):
    if m.any():
        print('  %-10s n %5d | cyc/gt %.5f GHz | cyc/(host - fixed overhead) %.5f GHz | host-gt us median %.1f (p05 %.1f p95 %.1f)' % (
            name, m.sum(), np.median(ratio[m]), np.median(cyc[m] / (host[m] - over)), np.median(host[m] - g[m]) / 1e3, *np.percentile((host - g)[m] / 1e3, [5, 95])))
print('host ms per launch: median %.4f p01 %.4f p99 %.4f ; globaltimer ms median %.4f p01 %.4f p99 %.4f' % (
    np.median(host) / 1e6, *np.percentile(host, [1, 99]) / 1e6, np.median(g) / 1e6, *np.percentile(g, [1, 99]) / 1e6))
gm = c('gap_max_ns'); w = np.where(gm > 100000)[0]
print('launches with a gap > 100 us: %d' % len(w))
if len(w):
    t = (c('host0_ns')[w] - c('host0_ns')[0]) / 1e9
    print('  times s', np.round(t[:12], 2).tolist(), '| period median %.3f s' % (np.median(np.diff(t)) if len(t) > 1 else 0))
    print('  gap us median %.0f (min %.0f max %.0f) | SMs that saw it %s of 30 | end time spread across SMs us, max %.1f' % (
        np.median(gm[w]) / 1e3, gm[w].min() / 1e3, gm[w].max() / 1e3, sorted(set(c('blocks_gap_gt100us')[w].astype(int).tolist())), c('gap_end_spread_ns')[w].max() / 1e3))
    print('  clock64 step across block 0 gap: median %.0f cycles = %.0f us at the median ratio' % (np.median(c('cyc_at_gap')[w]), np.median(c('cyc_at_gap')[w]) / np.median(ratio) / 1e3))
lo, hi = c('ratio_min'), c('ratio_max')
print('per block cyc/gt over launches: min %.5f max %.5f ; launches with max above 1.205: %d, with min below 1.195: %d ; blocks that saw the gap (values) %s' % (lo.min(), hi.max(), (hi > 1.205).sum(), (lo < 1.195).sum(), sorted(set(c('blocks_gap_gt100us').astype(int).tolist()))))

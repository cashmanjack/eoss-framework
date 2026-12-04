"""Fit and score model v3 (predictions.md) from the committed counts and the committed measured times. CPU only. usage: python3 fit.py"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + '/../diag/'
pred = {(p['ds'], p['K']): p for p in json.load(open(R + 'v2_predictions_24.json'))}; C = json.load(open(H + '/counts_24.json'))
meas = {}
for l in open(R + 'results_v2_rescore_24.md'):
    t = [x.strip() for x in l.split('|')]
    if len(t) > 8 and t[2] in ('5', '50', '128') and t[3] != 'not measured': meas[(t[1], int(t[2]))] = float(t[3])
assert len(meas) == 24 and len(C) == 24
SM, CLK = 142, 2.5e9
ds = np.array([c['ds'] for c in C]); K = np.array([c['K'] for c in C], float); N = np.array([c['rows'] for c in C], float)
nl = np.array([c['n_mean'] + c['l_mean'] for c in C]); q = np.array([c['q_mean'] for c in C]); mx = np.array([c['nl_max'] for c in C], float)
buf = np.array([pred[c['ds'], c['K']]['v2']['buf_ms'] for c in C]); m = np.array([meas[c['ds'], c['K']] for c in C])
A0 = np.concatenate([[0], np.geomspace(0.1, 60, 300)]); A1 = np.concatenate([[0], np.geomspace(0.001, 2, 300)])
def model(c, a0, a1):
    thr = N * (c * nl + (a0 + a1 * K) * q) / (SM * CLK) * 1e3; ch = mx * 301 / CLK * 1e3
    return np.maximum(thr, ch) + buf, thr, ch
def fit(c, mask, a1grid=A1):
    best = None
    for a0 in A0:
        y = np.maximum(N * (c * nl + (a0 + a1grid[:, None] * K) * q) / (SM * CLK) * 1e3, mx * 301 / CLK * 1e3) + buf
        e = np.abs(np.log(y[:, mask] / m[mask])).mean(1); i = int(e.argmin())
        if best is None or e[i] < best[0]: best = (e[i], a0, a1grid[i])
    return float(best[1]), float(best[2])
def lodo(c, a1grid=A1):
    y = np.zeros(24); aa = []
    for d in dict.fromkeys(ds):
        a0, a1 = fit(c, ds != d, a1grid); y[ds == d] = model(c, a0, a1)[0][ds == d]; aa.append((a0, a1))
    return y, aa
def stat(y, s=slice(None)):
    e = np.abs(np.log(y[s] / m[s])); return (float(np.abs(y - m)[s].mean()), float(e.mean()), int((e <= np.log(2)).sum()), len(e), float(np.corrcoef(np.log(y[s]), np.log(m[s]))[0, 1]))
row = lambda n, a, y: print('| %s | %s | %.1f | %.3f | %d of %d | %.3f |' % ((n, a) + stat(y)))
v1 = np.array([pred[c['ds'], c['K']]['v1_ms'] for c in C]); v2 = np.array([pred[c['ds'], c['K']]['v2_ms'] for c in C])
print('| model | constants | mean abs error ms | mean abs ln error | within 2x | r (ln) |\n|---|---|---|---|---|---|')
row('v1 (frozen)', '-', v1); row('v2 (frozen)', '-', v2); res = {}
for c in (0.56, 5.5):
    a0, a1 = fit(c, np.ones(24, bool)); y, thr, ch = model(c, a0, a1); l, aa = lodo(c); res[c] = (stat(l)[1], a0, a1, y, l, thr, ch)
    row('v3 c = %g, in sample' % c, 'a0 %.3f, a1 %.4f' % (a0, a1), y)
    row('v3 c = %g, leave one dataset out' % c, 'a0 %.2f to %.2f, a1 %.3f to %.3f' % (min(x[0] for x in aa), max(x[0] for x in aa), min(x[1] for x in aa), max(x[1] for x in aa)), l)
    row('c = %g without K term, leave one dataset out' % c, '-', lodo(c, np.array([0.0]))[0])
pick = min(res, key=lambda c: res[c][0]); _, a0, a1, y, l, thr, ch = res[pick]
print('\nFREEZE: c = %g, a0 = %.4f, a1 = %.5f' % (pick, a0, a1))
for c in res:
    share = c * nl * N / (SM * CLK) * 1e3 / res[c][5]
    print('c = %g: node and leaf slot term share of T_thr median %.3f, max %.3f, above 0.10 in %d cells; chain binds in %d cells' % (c, np.median(share), share.max(), (share > .1).sum(), (res[c][6] > res[c][5]).sum()))
print('q / (n + l): min %.2f, median %.2f, max %.2f; cells in 1.5 to 6: %d of 24' % ((q / nl).min(), np.median(q / nl), (q / nl).max(), ((q / nl >= 1.5) & (q / nl <= 6)).sum()))
print('\n| dataset | K | mean n | mean l | mean q | measured ms | v2 pred/meas | v3 in sample pred/meas | v3 LODO pred/meas |\n|---|---|---|---|---|---|---|---|---|')
for i, c in enumerate(C): print('| %s | %d | %.1f | %.1f | %.1f | %.3f | %.2f | %.2f | %.2f |' % (c['ds'], c['K'], c['n_mean'], c['l_mean'], c['q_mean'], m[i], v2[i] / m[i], y[i] / m[i], l[i] / m[i]))
print('\n| K | v2 | v3 LODO | (mean abs ln error)\n|---|---|---|')
for k in (5, 50, 128): print('| %d | %.2f | %.2f |' % (k, stat(v2, K == k)[1], stat(l, K == k)[1]))

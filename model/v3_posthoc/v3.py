"""Model v3 candidate, post hoc, not frozen (predictions.md). CPU only, from the committed v2 inputs and measured times. usage: python3 v3.py"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = H + '/../diag/'
pred = json.load(open(R + 'v2_predictions_24.json'))
SM, CLK = 142, 2.5e9
# measured search ms: the table of the committed 24 cell rescore
meas = {}
for l in open(R + 'results_v2_rescore_24.md'):
    t = [x.strip() for x in l.split('|')]
    if len(t) > 8 and t[2] in ('5', '50', '128') and t[3] != 'not measured': meas[(t[1], int(t[2]))] = float(t[3])
assert len(meas) == 24
ds = np.array([p['ds'] for p in pred]); K = np.array([p['K'] for p in pred], float); N = np.array([p['rows'] for p in pred], float)
q = np.array([1.10 * p['v2']['mean_C'] + 1 for p in pred]); qmax = np.array([p['v2']['chain_ms'] * 1e-3 * CLK / 575.0 for p in pred])
buf = np.array([p['v2']['buf_ms'] for p in pred]); m = np.array([meas[(p['ds'], p['K'])] for p in pred])
A0 = np.concatenate([[0], np.geomspace(0.1, 60, 140)]); A1 = np.concatenate([[0], np.geomspace(0.001, 2, 140)])
def model(c_node, b, lat, a0, a1):
    depth = np.ceil(np.log(N) / np.log(8)); n = depth + q / b
    thr = N * (n * c_node + q * (a0 + a1 * K)) / (SM * CLK) * 1e3; ch = (depth + qmax / b) * lat / CLK * 1e3
    return np.maximum(thr, ch) + buf, thr, ch, N * n * c_node / (SM * CLK) * 1e3
def fit(c_node, b, lat, mask):
    best = None
    for a0 in A0:
        y = np.array([model(c_node, b, lat, a0, a1)[0] for a1 in A1]); e = np.abs(np.log(y[:, mask] / m[mask])).mean(1); i = int(e.argmin())
        if best is None or e[i] < best[0]: best = (e[i], a0, A1[i])
    return best[1], best[2]
def score(y, mask=slice(None)):
    e = np.abs(np.log(y[mask] / m[mask]))
    return '%.1f | %.2f | %d of %d | %.3f' % (np.abs(y - m)[mask].mean(), e.mean(), (e <= np.log(2)).sum(), len(e), np.corrcoef(np.log(y[mask]), np.log(m[mask]))[0, 1])
print('| model | fitted a0, a1 | mean abs error ms | mean abs ln error | within 2x | r (ln) |\n|---|---|---|---|---|---|')
for n, key in (('v1 (frozen)', 'v1_ms'), ('v2 (frozen)', 'v2_ms')): print('| %s | - | %s |' % (n, score(np.array([p[key] for p in pred]))))
allm = np.ones(24, bool); keep = {}
for c_node in (0.56, 5.5):
    for b, lat in ((6, 301), (3, 301), (12, 301), (6, 40), (6, 636)):
        a0, a1 = fit(c_node, b, lat, allm); y, thr, ch, node = model(c_node, b, lat, a0, a1)
        lodo = np.zeros(24); aa = []
        for d in dict.fromkeys(ds):
            x0, x1 = fit(c_node, b, lat, ds != d); lodo[ds == d] = model(c_node, b, lat, x0, x1)[0][ds == d]; aa.append((x0, x1))
        name = 'v3 node %g, b %d, latency %d' % (c_node, b, lat)
        print('| %s, in sample | %.2f, %.3f | %s |' % (name, a0, a1, score(y)))
        print('| %s, leave one dataset out | a0 %.2f to %.2f, a1 %.3f to %.3f | %s |' % (name, min(a[0] for a in aa), max(a[0] for a in aa), min(a[1] for a in aa), max(a[1] for a in aa), score(lodo)))
        if b == 6 and lat == 301: keep[c_node] = (lodo, (node / thr), int((ch > thr).sum()))
for c, (l, share, nch) in keep.items(): print('\nnode %g: node term share of T_thr median %.3f, max %.3f, cells under 0.10: %d of 24; chain binds in %d cells' % (c, np.median(share), share.max(), (share < .1).sum(), nch))
print('\n| dataset | K | measured ms | v2 pred/meas | v3 (0.56) LODO pred/meas | v3 (5.5) LODO pred/meas |\n|---|---|---|---|---|---|')
for i, p in enumerate(pred): print('| %s | %d | %.3f | %.2f | %.2f | %.2f |' % (p['ds'], p['K'], m[i], p['v2_ms'] / m[i], keep[0.56][0][i] / m[i], keep[5.5][0][i] / m[i]))
v2 = np.array([p['v2_ms'] for p in pred])
print('\n| K | v1 | v2 | v3 0.56 LODO | v3 5.5 LODO | (mean abs ln error)\n|---|---|---|---|---|')
for k in (5, 50, 128):
    s = K == k; f = lambda y: np.abs(np.log(y[s] / m[s])).mean()
    print('| %d | %.2f | %.2f | %.2f | %.2f |' % (k, f(np.array([p['v1_ms'] for p in pred])), f(v2), f(keep[0.56][0]), f(keep[5.5][0])))
# ablation added after the first results (post hoc on post hoc): the same fit without the K term
print('\nWithout the K term (a1 = 0, a0 fitted), leave one dataset out:\n\n| node | mean abs error ms | mean abs ln error | within 2x | r (ln) |\n|---|---|---|---|---|')
A1 = np.array([0.0])
for c in (0.56, 5.5):
    l = np.zeros(24)
    for d in dict.fromkeys(ds):
        x0, x1 = fit(c, 6, 301, ds != d); l[ds == d] = model(c, 6, 301, x0, x1)[0][ds == d]
    print('| %g | %s |' % (c, score(l)))

"""Certificate and fallback counts (predictions_certificate.md). CPU only. Usage: python3 -I certificate.py DATADIR OUT.json"""
import sys, json, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
KS, CS = (5, 50, 128), (1.0, 1.5, 2.0, 3.0)
SETS = (('Porto 1M', 'porto1m.csv'), ('Gowalla', 'arkRc_gowalla.csv'))
P = DK = R99 = None
def one(i):
    q = P[:, i:i+1]; d = np.abs(P - q); cheb = np.maximum(np.maximum(d[0], d[1]), d[2]); e = np.sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2])
    cheb[i] = np.inf; e[i] = np.inf; res = {}
    for K in KS:
        true_d = DK[K][i]; r99 = R99[K]; base = int((cheb <= r99).sum())
        for c in CS:
            R = c * DK[K]; idx = np.flatnonzero(cheb <= R * (1 + 1e-9)); n1 = len(idx); A = B = C = False; D = np.inf
            if n1 >= K:
                kk = idx[np.argpartition(e[idx], K - 1)[:K]]; D = e[kk].max()
                A = bool(R[kk].min() >= D * (1 - 1e-9))
                near = np.flatnonzero(e <= D); B = bool(R[near].min() >= D * (1 - 1e-9))
                if D > 0:
                    s = 2.0 ** np.ceil(np.log2(2 * D)); m = None
                    for a in range(3):
                        cell = np.floor(P[a] / s); lo, hi = np.floor((q[a, 0] - D) / s), np.floor((q[a, 0] + D) / s)
                        ma = (cell >= lo) & (cell <= hi); m = ma if m is None else m & ma
                    m[i] = False; C = bool(R[m].min() >= D * (1 - 1e-9))
                else: C = B
            complete = bool(D <= true_d * (1 + 1e-6))
            fb_own = int((cheb <= D).sum()) if n1 >= K else base
            res['%d_%g' % (K, c)] = (n1, int(complete), int(A), int(B), int(C), fb_own, base, int(n1 >= K and D <= r99 or n1 < K and true_d <= r99))
    return res
if __name__ == '__main__':
    out = {}
    for name, f in SETS:
        p = np.array(open(sys.argv[1] + '/' + f).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32).astype(np.float64)
        d, _ = cKDTree(p).query(p, k=129, workers=-1)
        DK = {K: d[:, K].copy() for K in KS}; P = np.ascontiguousarray(p.T)
        r3 = np.random.default_rng(5).choice(len(p), 3000, replace=False)
        R99 = {K: float(np.quantile(DK[K][r3], 0.99)) for K in KS}
        qs = np.random.default_rng(11).choice(len(p), 5000, replace=False)
        with Pool(20) as pool: rows = pool.map(one, [int(i) for i in qs], chunksize=10)
        out[name] = {'N': len(p), 'zero_dK': {K: float((DK[K] == 0).mean()) for K in KS}, 'cells': {}}
        for key in rows[0]:
            a = np.array([r[key] for r in rows], float); K = int(key.split('_')[0])
            n1, comp, base = a[:, 0], a[:, 1].astype(bool), a[:, 6]
            v = dict(round1_mean=n1.mean() / K, round1_med=float(np.median(n1)) / K, complete_round1=comp.mean(), base_mean=base.mean() / K)
            for j, cert in ((2, 'A'), (3, 'B'), (4, 'C')):
                ok = a[:, j].astype(bool); tot = n1 + np.where(ok, 0, a[:, 5]); tots = n1 + np.where(ok, 0, base)
                v[cert] = dict(passed=ok.mean(), false_of_passed=float((~comp)[ok].mean()) if ok.any() else 0.0, fallback=1 - ok.mean(),
                    total_mean=tot.mean() / K, total_med=float(np.median(tot)) / K, shared_mean=tots.mean() / K, shared_med=float(np.median(tots)) / K,
                    shared_unresolved=float((~ok & ~a[:, 7].astype(bool)).mean()))
            out[name]['cells'][key] = v
            print(name, key, 'r1 %.1f xK base %.0f | A pass %.2f false %.3f | B %.3f | C %.3f | totalB mean %.0f med %.0f | shared C %.0f' % (v['round1_mean'], v['base_mean'], v['A']['passed'], v['A']['false_of_passed'], v['B']['passed'], v['C']['passed'], v['B']['total_mean'], v['B']['total_med'], v['C']['shared_mean']), flush=True)
    json.dump(out, open(sys.argv[2], 'x'), indent=1)

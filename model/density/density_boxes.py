"""Density aware boxes, CPU count only (predictions_density_boxes.md). Usage: python3 -I density_boxes.py DATADIR OUT.json
Each row p gets a box of half side c x d_K(p); a query's candidates are the rows whose box holds it. Brute force over all rows per sampled query."""
import sys, json, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
KS, CS = (5, 50, 128), (1.0, 1.5, 2.0, 3.0)
SETS = (('Porto 1M', 'porto1m.csv'), ('Gowalla', 'arkRc_gowalla.csv'), ('Glove 3D', 'arkRc_glove3d.csv'))
P = DK = R99 = DQ = None
def one(i):
    q = P[:, i:i+1]
    d = np.abs(P - q); cheb = np.maximum(np.maximum(d[0], d[1]), d[2]); e2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2]
    cheb[i] = np.inf; res = {}
    for K in KS:
        near = e2 <= DQ[K][i] ** 2 * (1 + 2e-6)
        for c in CS:
            inbox = cheb <= c * DK[K]; e = inbox & near
            res['%d_%g' % (K, c)] = (int(inbox.sum()), int(e.sum()), int((inbox & (e2 <= (c * DK[K]) ** 2) & near).sum()))
        inbox = cheb <= R99[K]; res['%d_base' % K] = (int(inbox.sum()), int((inbox & near).sum()), int((near & (e2 <= R99[K] ** 2)).sum() - 1))
    return res
if __name__ == '__main__':
    out = {}
    for name, f in SETS:
        p = np.array(open(sys.argv[1] + '/' + f).read().replace(',', ' ').split(), np.float64).reshape(-1, 3).astype(np.float32).astype(np.float64)
        t = cKDTree(p)
        d, _ = t.query(p, k=129, workers=-1)          # column 0 is a row at distance 0 (self or a twin), so column K is the K th nearest other row
        DK = {K: d[:, K].copy() for K in KS}; DQ = DK; P = np.ascontiguousarray(p.T)
        rng = np.random.default_rng(5); r3 = rng.choice(len(p), 3000, replace=False)
        R99 = {K: float(np.quantile(DK[K][r3], 0.99)) for K in KS}
        qs = np.random.default_rng(11).choice(len(p), 5000, replace=False)
        with Pool(20) as pool: rows = pool.map(one, [int(i) for i in qs], chunksize=10)
        out[name] = {'N': len(p), 'r99': R99, 'cells': {}}
        for key in rows[0]:
            a = np.array([r[key] for r in rows]); K = int(key.split('_')[0]); cand = a[:, 0]
            out[name]['cells'][key] = dict(med=float(np.median(cand)) / K, p99=float(np.quantile(cand, 0.99)) / K, mean=float(cand.mean()) / K,
                complete=float(np.mean(a[:, 1] >= K)), complete_sphere=float(np.mean(a[:, 2] >= K)), fallback=float(np.mean(cand < K)))
            print(name, key, out[name]['cells'][key], flush=True)
    json.dump(out, open(sys.argv[2], 'x'), indent=1)
